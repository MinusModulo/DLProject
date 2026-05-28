from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .audio_io import audio_stats, cut_audio, ensure_dir, normalize_peak, read_audio, read_json, write_audio, write_json


VALID_EDIT_MODES = {"none", "sdedit", "repaint", "hybrid", "ilvr"}


def _cat_full_mel(generated_middle, prompt=None, right_prompt=None):
    import torch

    parts = []
    if prompt is not None:
        parts.append(prompt)
    parts.append(generated_middle)
    if right_prompt is not None:
        parts.append(right_prompt)
    return torch.cat(parts, dim=1) if len(parts) > 1 else generated_middle


def repaint_mask(target_len: int, device, dtype, m_min: float = 0.15, alpha: float = 1.0):
    import torch

    s = torch.linspace(0.0, 1.0, target_len, device=device, dtype=dtype)
    mask = m_min + (1.0 - m_min) * torch.sin(math.pi * s).clamp_min(0.0).pow(alpha)
    return mask[None, :, None]


def repaint_temporal_decay(n_timesteps: int, device, dtype, decay_rate: float = 4.0):
    import torch

    steps = torch.arange(n_timesteps, device=device, dtype=dtype)
    progress = steps / max(1, n_timesteps - 1)
    return torch.exp(-float(decay_rate) * progress)


def temporal_downup(x, factor: int = 16):
    import torch.nn.functional as F

    factor = max(1, int(factor))
    if factor <= 1 or x.shape[1] <= 1:
        return x
    y = x.transpose(1, 2)
    pooled = F.avg_pool1d(y, kernel_size=factor, stride=factor, ceil_mode=True)
    restored = F.interpolate(pooled, size=x.shape[1], mode="linear", align_corners=False)
    return restored.transpose(1, 2)


def ilvr_lambda_curve(target_len: int, device, dtype, lambda_max: float = 0.15, lambda_min: float = 0.02, alpha: float = 2.0):
    import torch

    s = torch.linspace(0.0, 1.0, target_len, device=device, dtype=dtype)
    edge_strength = 1.0 - torch.sin(math.pi * s).clamp_min(0.0).pow(alpha)
    return (lambda_min + (lambda_max - lambda_min) * edge_strength)[None, :, None]


def ilvr_temporal_decay_value(t_scalar: float, beta: float = 1.0) -> float:
    return float(max(0.0, 1.0 - float(t_scalar)) ** beta)


def ilvr_refine(
    xt,
    yt,
    t_scalar: float,
    lambda_max: float = 0.15,
    lambda_min: float = 0.02,
    alpha: float = 2.0,
    beta: float = 1.0,
    lowpass_factor: int = 16,
    pull_until_t: float = 0.7,
):
    if float(t_scalar) > pull_until_t:
        return xt
    lam_play = ilvr_lambda_curve(xt.shape[1], xt.device, xt.dtype, lambda_max=lambda_max, lambda_min=lambda_min, alpha=alpha)
    lam_step = ilvr_temporal_decay_value(t_scalar, beta=beta)
    phi_xt = temporal_downup(xt, factor=lowpass_factor)
    phi_yt = temporal_downup(yt, factor=lowpass_factor)
    return xt + lam_play * lam_step * (phi_yt - phi_xt)


def match_init_mel_length(init_mel, target_len: int) -> tuple[Any, dict[str, Any]]:
    import torch

    original_shape = list(init_mel.shape)
    if init_mel.shape[1] > target_len:
        init_mel = init_mel[:, :target_len, :]
        op = "crop"
    elif init_mel.shape[1] < target_len:
        pad = torch.zeros(
            (init_mel.shape[0], target_len - init_mel.shape[1], init_mel.shape[2]),
            dtype=init_mel.dtype,
            device=init_mel.device,
        )
        init_mel = torch.cat([init_mel, pad], dim=1)
        op = "pad"
    else:
        op = "none"
    return init_mel, {"original_shape": original_shape, "matched_shape": list(init_mel.shape), "operation": op}


def split_edge_prompts(init_mel, total_len: int, left_frames: int = 0, right_frames: int = 0):
    init_mel, match_meta = match_init_mel_length(init_mel, total_len)
    left_frames = max(0, min(int(left_frames), init_mel.shape[1] - 1))
    right_frames = max(0, min(int(right_frames), init_mel.shape[1] - left_frames - 1))
    prompt = init_mel[:, :left_frames, :] if left_frames > 0 else None
    right_prompt = init_mel[:, init_mel.shape[1] - right_frames :, :] if right_frames > 0 else None
    middle_start = left_frames
    middle_end = init_mel.shape[1] - right_frames
    middle = init_mel[:, middle_start:middle_end, :]
    return prompt, middle, right_prompt, {
        "enabled": bool(left_frames or right_frames),
        "left_frames": left_frames,
        "right_frames": right_frames,
        "middle_frames": int(middle.shape[1]),
        "total_frames": int(init_mel.shape[1]),
        "match": match_meta,
    }


def _predict_flow(model, xt_input, t, xt_mask, cond, prompt_len: int, target_len: int, cfg: float, rescale_cfg: float):
    import torch

    flow_pred = model.diff_estimator(xt_input, t, xt_mask, cond)
    flow_pred = flow_pred[:, prompt_len : prompt_len + target_len, :]
    if cfg > 0:
        uncond_flow_pred = model.diff_estimator(xt_input, t, xt_mask, torch.zeros_like(cond))
        uncond_flow_pred = uncond_flow_pred[:, prompt_len : prompt_len + target_len, :]
        pos_flow_pred_std = flow_pred.std()
        flow_pred_cfg = flow_pred + cfg * (flow_pred - uncond_flow_pred)
        denom = flow_pred_cfg.std().clamp_min(1e-8)
        rescale_flow_pred = flow_pred_cfg * pos_flow_pred_std / denom
        flow_pred = rescale_cfg * rescale_flow_pred + (1 - rescale_cfg) * flow_pred_cfg
    return flow_pred


def _xt_input(xt, prompt=None, right_prompt=None):
    import torch

    if prompt is not None and right_prompt is not None:
        return torch.cat([prompt, xt, right_prompt], dim=1)
    if prompt is not None:
        return torch.cat([prompt, xt], dim=1)
    if right_prompt is not None:
        return torch.cat([xt, right_prompt], dim=1)
    return xt


def reverse_diffusion_edit(
    model,
    vocal_mel=None,
    prompt=None,
    right_prompt=None,
    x_mask=None,
    prompt_mask=None,
    right_prompt_mask=None,
    target_len=None,
    n_timesteps: int = 10,
    cfg: float = 1.0,
    rescale_cfg: float = 0.75,
    edit_mode: str = "none",
    init_mel=None,
    t_start: float = 0.5,
    m_min: float = 0.15,
    alpha: float = 1.0,
    apply_pull_until_ratio: float = 0.7,
    repaint_decay_rate: float = 4.0,
    ilvr_lambda_max: float = 0.15,
    ilvr_lambda_min: float = 0.02,
    ilvr_alpha: float = 2.0,
    ilvr_beta: float = 1.0,
    ilvr_lowpass_factor: int = 16,
    ilvr_pull_until_t: float = 0.7,
    return_full_mel: bool = False,
    noise_ref=None,
):
    import torch

    edit_mode = edit_mode.lower()
    if edit_mode not in VALID_EDIT_MODES:
        raise ValueError(f"Unsupported edit_mode={edit_mode!r}; expected one of {sorted(VALID_EDIT_MODES)}")
    if edit_mode == "none":
        generated = model.reverse_diffusion(
            vocal_mel=vocal_mel,
            prompt=prompt,
            right_prompt=right_prompt,
            x_mask=x_mask,
            prompt_mask=prompt_mask,
            right_prompt_mask=right_prompt_mask,
            target_len=target_len,
            n_timesteps=n_timesteps,
            cfg=cfg,
            rescale_cfg=rescale_cfg,
        )
        return _cat_full_mel(generated, prompt, right_prompt) if return_full_mel else generated
    if init_mel is None:
        raise ValueError(f"edit_mode={edit_mode} requires init_mel")

    prompt_len = prompt.shape[1] if prompt is not None else 0
    right_prompt_len = right_prompt.shape[1] if right_prompt is not None else 0
    if vocal_mel is not None:
        full_len = vocal_mel.shape[1]
    elif target_len is None:
        full_len = 1000
    else:
        full_len = target_len
    middle_len = full_len - prompt_len - right_prompt_len
    if middle_len <= 0:
        raise ValueError("target generation length must be positive after prompt lengths are subtracted")

    cond = model.vocal_mel_proj(vocal_mel)
    if x_mask is None:
        x_mask = torch.ones(cond.shape[0], middle_len, device=cond.device)
    if prompt_mask is None and prompt is not None:
        prompt_mask = torch.ones(cond.shape[0], prompt_len, device=cond.device)
    if right_prompt_mask is None and right_prompt is not None:
        right_prompt_mask = torch.ones(cond.shape[0], right_prompt_len, device=cond.device)
    if prompt is not None and right_prompt is not None:
        xt_mask = torch.cat([prompt_mask, x_mask, right_prompt_mask], dim=1)
    elif prompt is not None:
        xt_mask = torch.cat([prompt_mask, x_mask], dim=1)
    elif right_prompt is not None:
        xt_mask = torch.cat([x_mask, right_prompt_mask], dim=1)
    else:
        xt_mask = x_mask

    init_mel = init_mel.to(device=cond.device, dtype=cond.dtype)
    init_mel, _ = match_init_mel_length(init_mel, middle_len)
    noise = torch.randn(init_mel.shape, dtype=cond.dtype, device=cond.device)
    if noise_ref is None:
        noise_ref = torch.randn(init_mel.shape, dtype=cond.dtype, device=cond.device)
    else:
        noise_ref = noise_ref.to(device=cond.device, dtype=cond.dtype)
        noise_ref, _ = match_init_mel_length(noise_ref, middle_len)

    sigma = float(getattr(model, "sigma", 1e-5))
    t_start = float(np.clip(t_start, 0.0, 0.999))
    if edit_mode in {"sdedit", "hybrid"}:
        xt = (1.0 - (1.0 - sigma) * t_start) * noise + t_start * init_mel
        start_t = t_start
    else:
        xt = noise
        start_t = 0.0
    h = (1.0 - start_t) / max(1, n_timesteps)
    m_play = repaint_mask(middle_len, cond.device, cond.dtype, m_min=m_min, alpha=alpha) if edit_mode == "repaint" else None
    step_decay = (
        repaint_temporal_decay(n_timesteps, cond.device, cond.dtype, decay_rate=repaint_decay_rate)
        if edit_mode == "repaint"
        else None
    )
    use_repaint = edit_mode == "repaint"
    use_ilvr = edit_mode in {"ilvr", "hybrid"}
    for i in range(n_timesteps):
        t_scalar = start_t + (i + 0.5) * h
        t = t_scalar * torch.ones(init_mel.shape[0], dtype=cond.dtype, device=cond.device)
        xt_input = _xt_input(xt, prompt, right_prompt)
        flow_pred = _predict_flow(model, xt_input, t, xt_mask, cond, prompt_len, middle_len, cfg, rescale_cfg)
        xt = xt + flow_pred * h
        if use_repaint and ((i + 1) / max(1, n_timesteps)) <= apply_pull_until_ratio:
            y_t = (1.0 - (1.0 - sigma) * t_scalar) * noise_ref + t_scalar * init_mel
            pull = (1.0 - m_play) * step_decay[i]
            xt = (1.0 - pull) * xt + pull * y_t
        elif use_ilvr:
            y_t = (1.0 - (1.0 - sigma) * t_scalar) * noise_ref + t_scalar * init_mel
            xt = ilvr_refine(
                xt,
                y_t,
                t_scalar,
                lambda_max=ilvr_lambda_max,
                lambda_min=ilvr_lambda_min,
                alpha=ilvr_alpha,
                beta=ilvr_beta,
                lowpass_factor=ilvr_lowpass_factor,
                pull_until_t=ilvr_pull_until_t,
            )
    return _cat_full_mel(xt, prompt, right_prompt) if return_full_mel else xt


def _mix_instrumental_stems(session_dir: Path, song: str, target_sr: int) -> tuple[np.ndarray, int]:
    stems = []
    for stem in ("drums", "bass", "other"):
        path = session_dir / "separation" / song / f"{stem}.wav"
        if not path.exists():
            raise FileNotFoundError(f"missing instrumental stem: {path}")
        audio, sr = read_audio(path, target_sr=target_sr)
        stems.append(audio)
    length = min(len(x) for x in stems)
    channels = max(x.shape[1] for x in stems)
    aligned = []
    for audio in stems:
        audio = audio[:length]
        if audio.shape[1] == 1 and channels > 1:
            audio = np.repeat(audio, channels, axis=1)
        elif audio.shape[1] != channels:
            audio = audio[:, :channels]
        aligned.append(audio)
    return np.clip(np.sum(aligned, axis=0), -1.0, 1.0).astype(np.float32), target_sr


def build_init_accompaniment_audio(candidate_dir: str | Path, session_dir: str | Path, out_wav: str | Path | None = None, target_sr: int = 24000) -> tuple[Path, dict[str, Any]]:
    candidate_dir = Path(candidate_dir)
    session_dir = Path(session_dir)
    meta = read_json(candidate_dir / "metadata.json", {})
    if not meta:
        raise FileNotFoundError(f"missing candidate metadata: {candidate_dir / 'metadata.json'}")
    a = meta.get("A_phrase", {})
    b = meta.get("B_phrase", {})
    a_start = float(a.get("start", 0.0))
    a_end = float(a.get("end", a_start))
    b_start = float(b.get("start", 0.0))
    b_end = float(b.get("end", b_start))
    gap_seconds = float(meta.get("gap_seconds", 0.0))
    if a_end <= a_start or b_end <= b_start:
        raise ValueError("candidate metadata must include valid A_phrase and B_phrase start/end")
    a_instr, sr = _mix_instrumental_stems(session_dir, "A", target_sr)
    b_instr, _ = _mix_instrumental_stems(session_dir, "B", target_sr)
    a_seg = cut_audio(a_instr, sr, a_start, a_end)
    b_seg = cut_audio(b_instr, sr, b_start, b_end)
    channels = max(a_seg.shape[1], b_seg.shape[1])
    if a_seg.shape[1] != channels:
        a_seg = np.repeat(a_seg, channels, axis=1)
    if b_seg.shape[1] != channels:
        b_seg = np.repeat(b_seg, channels, axis=1)
    gap = np.zeros((int(round(gap_seconds * sr)), channels), dtype=np.float32)
    init_audio = normalize_peak(np.concatenate([a_seg, gap, b_seg], axis=0), 0.95)
    out_path = Path(out_wav) if out_wav is not None else candidate_dir / "edit" / "init_audio.wav"
    write_audio(out_path, init_audio, sr)
    return out_path, {
        "source": "instrumental_stems",
        "sample_rate": sr,
        "A_phrase": {"start": a_start, "end": a_end},
        "B_phrase": {"start": b_start, "end": b_end},
        "gap_seconds": gap_seconds,
        "duration": len(init_audio) / sr,
    }


def audio_to_anyaccomp_mel(audio_path: str | Path, pipeline, return_metadata: bool = False):
    import torch

    from models.codec.melvqgan.melspec import MelSpectrogram

    cfg = pipeline.cfg.preprocess
    audio, sr = read_audio(audio_path, target_sr=int(cfg.sample_rate), mono=True)
    y = torch.tensor(audio[:, 0], dtype=torch.float32, device=pipeline.device).unsqueeze(0)
    mel_fn = MelSpectrogram(
        n_fft=int(cfg.n_fft),
        num_mels=int(cfg.num_mels),
        sampling_rate=int(cfg.sample_rate),
        hop_size=int(cfg.hop_size),
        win_size=int(cfg.win_size),
        fmin=int(cfg.fmin),
        fmax=int(cfg.fmax),
        center=False,
    ).to(pipeline.device)
    with torch.no_grad():
        mel = mel_fn(y).transpose(1, 2)
    raw_stats = {
        "raw_min": float(mel.min().detach().cpu()),
        "raw_max": float(mel.max().detach().cpu()),
        "raw_mean": float(mel.mean().detach().cpu()),
        "raw_std": float(mel.std().detach().cpu()),
    }
    mel_mean = float(getattr(cfg, "mel_mean", 0.0))
    mel_var = float(getattr(cfg, "mel_var", 1.0))
    mel_scale = float(np.sqrt(max(mel_var, 1e-8)))
    mel = (mel - mel_mean) / mel_scale
    meta = {
        **raw_stats,
        "normalization": "(mel - mel_mean) / sqrt(mel_var)",
        "mel_mean": mel_mean,
        "mel_var": mel_var,
        "mel_scale": mel_scale,
        "normalized_min": float(mel.min().detach().cpu()),
        "normalized_max": float(mel.max().detach().cpu()),
        "normalized_mean": float(mel.mean().detach().cpu()),
        "normalized_std": float(mel.std().detach().cpu()),
    }
    return (mel, meta) if return_metadata else mel


def write_mask_debug(mask, out_npy: Path, out_png: Path) -> None:
    ensure_dir(out_npy.parent)
    arr = mask.detach().float().cpu().numpy().reshape(-1)
    np.save(out_npy, arr)
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(6, 2.5))
        plt.plot(arr)
        plt.ylim(0.0, 1.05)
        plt.xlabel("mel frame")
        plt.ylabel("m_play")
        plt.tight_layout()
        plt.savefig(out_png)
        plt.close()
    except Exception:
        pass


def write_temporal_decay_debug(decay, out_npy: Path, out_png: Path) -> None:
    ensure_dir(out_npy.parent)
    arr = decay.detach().float().cpu().numpy().reshape(-1)
    np.save(out_npy, arr)
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(6, 2.5))
        plt.plot(arr)
        plt.ylim(0.0, 1.05)
        plt.xlabel("sampling step")
        plt.ylabel("repaint pull scale")
        plt.tight_layout()
        plt.savefig(out_png)
        plt.close()
    except Exception:
        pass


def write_curve_debug(values, out_npy: Path, out_png: Path, xlabel: str, ylabel: str) -> None:
    ensure_dir(out_npy.parent)
    arr = values.detach().float().cpu().numpy().reshape(-1)
    np.save(out_npy, arr)
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(6, 2.5))
        plt.plot(arr)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(out_png)
        plt.close()
    except Exception:
        pass


def mel_edge_distance(a, b, edge_frames: int = 25) -> dict[str, float]:
    import torch

    n = min(edge_frames, a.shape[1], b.shape[1])
    if n <= 0:
        return {"left": 0.0, "right": 0.0}
    left = torch.mean(torch.abs(a[:, :n, :] - b[:, :n, :])).detach().float().cpu().item()
    right = torch.mean(torch.abs(a[:, -n:, :] - b[:, -n:, :])).detach().float().cpu().item()
    return {"left": float(left), "right": float(right)}


def audio_qa(path: str | Path) -> dict[str, float | bool]:
    audio, sr = read_audio(path, mono=True)
    stats = audio_stats(audio, sr)
    return {
        "peak": stats["peak"],
        "clipping_fraction": stats["clipping_fraction"],
        "rms": stats["rms"],
        "loudness_proxy": stats["loudness_proxy"],
        "mostly_silence": bool(stats["rms"] < 1e-4),
    }


def write_edit_summary(edit_dir: str | Path, summary: dict[str, Any]) -> None:
    write_json(Path(edit_dir) / "edit_summary.json", summary)
