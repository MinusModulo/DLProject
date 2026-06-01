from __future__ import annotations

import contextlib
import os
import random
import sys
from pathlib import Path

import numpy as np

from .audio_io import ensure_dir, normalize_peak, read_audio, read_json, resample_audio, write_audio, write_json
from .anyaccomp_edit import (
    audio_qa,
    audio_to_anyaccomp_mel,
    build_init_accompaniment_audio,
    cfg_schedule_curve,
    freedom_eta_curve,
    freedom_guidance_scale_curve,
    ilvr_free_mask_curve,
    ilvr_lambda_curve,
    repaint_temporal_decay,
    match_init_mel_length,
    mel_edge_distance,
    repaint_mask,
    reverse_diffusion_edit,
    split_edge_prompts,
    write_curve_debug,
    write_edit_summary,
    write_mask_debug,
    write_temporal_decay_debug,
)


def generate_fallback_accompaniment(vocal_path: str | Path, out_wav: str | Path, seed: int = 0) -> dict:
    audio, sr = read_audio(vocal_path)
    n = len(audio)
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(seed)
    root = 55.0 * (2 ** ((seed % 5) / 12))
    bass = 0.13 * np.sin(2 * np.pi * root * t)[:, None]
    pad = 0.06 * np.sin(2 * np.pi * root * 2 * t)[:, None] + 0.04 * np.sin(2 * np.pi * root * 3 * t)[:, None]
    beat = ((np.sin(2 * np.pi * 2.0 * t) > 0.96).astype(np.float32) * 0.10)[:, None]
    noise = rng.normal(0, 0.015, size=(n, 1)).astype(np.float32) * beat
    accomp = bass + pad + noise
    if audio.shape[1] > 1:
        accomp = np.repeat(accomp, audio.shape[1], axis=1)
    write_audio(out_wav, normalize_peak(accomp, 0.75), sr)
    return {"backend": "fallback_synth", "seed": seed, "status": "ok", "note": "AnyAccomp not executed; generated deterministic DSP accompaniment."}


_PIPELINE_CACHE: dict[tuple[str, str], object] = {}


@contextlib.contextmanager
def _pushd(path: Path):
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _anyaccomp_root(explicit: str | Path | None = None) -> Path:
    root = Path(explicit) if explicit else _project_root() / "third_party" / "AnyAccomp"
    return root.resolve()


def _session_dir_for_sample(sample_dir: Path) -> Path:
    for path in [sample_dir, *sample_dir.parents]:
        if (path / "separation" / "A").exists() and (path / "separation" / "B").exists():
            return path
    # Backward-compatible fallback for the standard candidates/cand_x/sample_y layout.
    return sample_dir.parent.parent.parent


def _ensure_anyaccomp_import(root: Path) -> None:
    root_s = str(root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    # AnyAccomp imports a top-level ``models.codec`` package.  The RoFormer
    # separation dependency also uses a top-level ``models`` package, and if it
    # was imported first Python will keep that module in ``sys.modules``.  Clear
    # the conflicting package before loading AnyAccomp so ``models.codec``
    # resolves to ``third_party/AnyAccomp/models``.
    loaded = sys.modules.get("models")
    loaded_file = Path(getattr(loaded, "__file__", "") or "") if loaded is not None else None
    loaded_path = str(loaded_file.resolve()) if loaded_file and str(loaded_file) else ""
    root_path = str(root.resolve())
    if loaded is not None and root_path not in loaded_path:
        for name in list(sys.modules):
            if name == "models" or name.startswith("models."):
                del sys.modules[name]


def _ensure_pretrained_layout(root: Path) -> Path:
    pre = root / "pretrained"
    nested = pre / "pretrained"
    if nested.exists():
        for name in ("vq", "flow_matching", "vocoder"):
            link = pre / name
            target = nested / name
            if target.exists() and not link.exists():
                try:
                    link.symlink_to(target, target_is_directory=True)
                except OSError:
                    import shutil

                    shutil.copytree(target, link)
    required = [pre / "vq", pre / "flow_matching", pre / "vocoder"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing AnyAccomp pretrained directories: " + ", ".join(missing))
    return pre


def _load_pipeline(root: Path, device: str):
    cache_key = (str(root), device)
    if cache_key in _PIPELINE_CACHE:
        return _PIPELINE_CACHE[cache_key]
    _ensure_anyaccomp_import(root)
    _ensure_pretrained_layout(root)
    from anyaccomp.inference_utils import Sing2SongInferencePipeline

    with _pushd(root):
        pipeline = Sing2SongInferencePipeline(
            "./pretrained/flow_matching",
            "./config/flow_matching.json",
            "./pretrained/vocoder",
            "./config/vocoder.json",
            device=device,
        )
        pipeline.sample_rate = 24000
    _PIPELINE_CACHE[cache_key] = pipeline
    return pipeline


def _run_anyaccomp(
    vocal_path: str | Path,
    out_wav: str | Path,
    seed: int,
    root: Path,
    device: str,
    n_timesteps: int,
    cfg: float,
) -> dict:
    import librosa
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    pipeline = _load_pipeline(root, device)
    vocal_audio, _ = librosa.load(str(vocal_path), sr=24000, mono=True)
    vocal_tensor = torch.tensor(vocal_audio, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        vocal_mel = pipeline.encode_vocal(vocal_tensor)
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else contextlib.nullcontext()
        with amp_ctx:
            mel = pipeline.model.reverse_diffusion(vocal_mel=vocal_mel, n_timesteps=n_timesteps, cfg=cfg)
        wav = pipeline._generate_audio(mel.float()).squeeze().detach().cpu().numpy()
    wav = librosa.util.fix_length(data=wav, size=len(vocal_audio)).astype(np.float32)
    write_audio(out_wav, normalize_peak(wav[:, None], 0.95), 24000)
    return {
        "backend": "anyaccomp",
        "status": "ok",
        "seed": seed,
        "device": device,
        "n_timesteps": n_timesteps,
        "cfg": cfg,
        "sample_rate": 24000,
        "anyaccomp_root": str(root),
    }


def _mode_label(mode: str, t_start: float | None = None) -> str:
    if mode == "sdedit" and t_start is not None:
        return f"sdedit_t{int(round(t_start * 100)):03d}"
    return mode


def _run_anyaccomp_edit(
    vocal_path: str | Path,
    sample_dir: Path,
    seed: int,
    root: Path,
    device: str,
    n_timesteps: int,
    cfg: float,
    edit_modes: list[str],
    sdedit_t_starts: list[float],
    repaint_m_min: float,
    repaint_alpha: float,
    apply_pull_until_ratio: float,
    repaint_decay_rate: float,
    ilvr_lambda_max: float,
    ilvr_lambda_min: float,
    ilvr_alpha: float,
    ilvr_beta: float,
    ilvr_lowpass_factor: int,
    ilvr_pull_until_t: float,
    cfg_schedule: str,
    cfg_min: float | None,
    cfg_max: float | None,
    freedom_scale: float,
    freedom_normalize_guidance: bool,
    freedom_eta: float,
    freedom_eta_min: float,
    freedom_eta_schedule: str,
    freedom_guidance_max_ratio: float,
    freedom_energy_weight: float,
    freedom_lowband_energy_weight: float,
    freedom_playback_edge_weight: float,
    freedom_playback_edge_alpha: float,
    freedom_edge_weight: float,
    freedom_beat_weight: float,
    freedom_lowband_onset_weight: float,
    freedom_lowband_bins: int,
    freedom_lowband_onset_factor: int,
    freedom_accent_weight: float,
    freedom_accent_quantile: float,
    freedom_accent_non_target_weight: float,
    freedom_rhythm_weight: float,
    freedom_target_space: str,
    freedom_rhythm_loss: str,
    freedom_rhythm_non_target_weight: float,
    freedom_rhythm_bpm: float,
    freedom_rhythm_bar_offset_seconds: float,
    freedom_rhythm_pattern: str,
    freedom_rhythm_width_frames: float,
    freedom_anti_silence_weight: float,
    freedom_until_t: float,
    freedom_lowband_grad_only: bool,
    freedom_target_stems: list[str] | None,
    left_prompt_seconds: float,
    right_prompt_seconds: float,
) -> dict:
    import librosa
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    edit_dir = ensure_dir(sample_dir / "edit")
    pipeline = _load_pipeline(root, device)
    vocal_audio, _ = librosa.load(str(vocal_path), sr=24000, mono=True)
    vocal_tensor = torch.tensor(vocal_audio, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        vocal_mel = pipeline.encode_vocal(vocal_tensor)

    init_path, init_meta = build_init_accompaniment_audio(sample_dir.parent, _session_dir_for_sample(sample_dir), edit_dir / "init_audio.wav")
    init_mel, init_mel_meta = audio_to_anyaccomp_mel(init_path, pipeline, return_metadata=True)
    init_shape = list(init_mel.shape)
    hop_size = int(pipeline.cfg.preprocess.hop_size)
    sample_rate = int(pipeline.cfg.preprocess.sample_rate)
    left_prompt_frames = int(round(max(0.0, left_prompt_seconds) * sample_rate / hop_size))
    right_prompt_frames = int(round(max(0.0, right_prompt_seconds) * sample_rate / hop_size))
    prompt, init_mel_middle, right_prompt, prompt_meta = split_edge_prompts(
        init_mel,
        int(vocal_mel.shape[1]),
        left_frames=left_prompt_frames,
        right_frames=right_prompt_frames,
    )
    init_match_meta = prompt_meta["match"]
    torch.save(init_mel.detach().cpu(), edit_dir / "init_mel.pt")
    torch.save(init_mel_middle.detach().cpu(), edit_dir / "init_mel_middle.pt")
    freedom_target_mel_middle = init_mel_middle
    freedom_target_meta = {"source": "init_mel_middle", "stem_names": ["drums", "bass", "other"]}
    if freedom_target_stems:
        target_path, target_audio_meta = build_init_accompaniment_audio(
            sample_dir.parent,
            _session_dir_for_sample(sample_dir),
            edit_dir / "freedom_target_audio.wav",
            stem_names=tuple(freedom_target_stems),
        )
        target_mel, target_mel_meta = audio_to_anyaccomp_mel(target_path, pipeline, return_metadata=True)
        _, freedom_target_mel_middle, _, target_prompt_meta = split_edge_prompts(
            target_mel,
            int(vocal_mel.shape[1]),
            left_frames=left_prompt_frames,
            right_frames=right_prompt_frames,
        )
        torch.save(target_mel.detach().cpu(), edit_dir / "freedom_target_mel.pt")
        torch.save(freedom_target_mel_middle.detach().cpu(), edit_dir / "freedom_target_mel_middle.pt")
        freedom_target_meta = {
            "source": str(target_path),
            "audio": target_audio_meta,
            "mel": target_mel_meta,
            "prompt_split": target_prompt_meta,
        }
    init_energy_curve = init_mel_middle.detach().float().abs().mean(dim=-1).squeeze(0)
    write_curve_debug(
        init_energy_curve,
        edit_dir / "freedom_energy_curve.npy",
        edit_dir / "freedom_energy_curve.png",
        "mel frame",
        "init middle energy",
    )
    if prompt is not None:
        torch.save(prompt.detach().cpu(), edit_dir / "left_prompt_mel.pt")
    if right_prompt is not None:
        torch.save(right_prompt.detach().cpu(), edit_dir / "right_prompt_mel.pt")
    noise_ref = torch.randn_like(init_mel_middle)
    torch.save(noise_ref.detach().cpu(), edit_dir / "noise_ref.pt")
    cfg_curve = cfg_schedule_curve(
        n_timesteps,
        init_mel.device,
        init_mel.dtype,
        schedule=cfg_schedule,
        cfg=cfg,
        cfg_min=cfg_min,
        cfg_max=cfg_max,
    )
    write_curve_debug(cfg_curve, edit_dir / "cfg_schedule.npy", edit_dir / "cfg_schedule.png", "sampling step", "cfg")
    freedom_curve = freedom_guidance_scale_curve(
        n_timesteps,
        init_mel.device,
        init_mel.dtype,
        scale=freedom_scale,
        until_t=freedom_until_t,
    )
    eta_curve = freedom_eta_curve(
        n_timesteps,
        init_mel.device,
        init_mel.dtype,
        eta=freedom_eta,
        eta_min=freedom_eta_min,
        schedule=freedom_eta_schedule,
        until_t=freedom_until_t,
    )
    write_curve_debug(
        freedom_curve,
        edit_dir / "freedom_guidance_scale.npy",
        edit_dir / "freedom_guidance_scale.png",
        "sampling step",
        "guidance scale",
    )
    write_curve_debug(
        eta_curve,
        edit_dir / "freedom_eta_curve.npy",
        edit_dir / "freedom_eta_curve.png",
        "sampling step",
        "normalized guidance eta",
    )
    uses_repaint = any(mode.lower() == "repaint" for mode in edit_modes)
    if uses_repaint:
        mask = repaint_mask(init_mel.shape[1], init_mel.device, init_mel.dtype, m_min=repaint_m_min, alpha=repaint_alpha)
        write_mask_debug(mask, edit_dir / "mask_curve.npy", edit_dir / "mask_curve.png")
        temporal_decay = repaint_temporal_decay(n_timesteps, init_mel.device, init_mel.dtype, decay_rate=repaint_decay_rate)
        write_temporal_decay_debug(temporal_decay, edit_dir / "temporal_decay_curve.npy", edit_dir / "temporal_decay_curve.png")
        first_repaint_pull = float(temporal_decay[0].detach().float().cpu()) if len(temporal_decay) else 0.0
        last_repaint_pull = float(temporal_decay[-1].detach().float().cpu()) if len(temporal_decay) else 0.0
    else:
        first_repaint_pull = None
        last_repaint_pull = None
    cand_meta = read_json(sample_dir.parent / "metadata.json", {})
    gap_seconds = float(cand_meta.get("gap_seconds", 0.0) or 0.0)
    a_phrase = cand_meta.get("A_phrase") if isinstance(cand_meta.get("A_phrase"), dict) else {}
    a_duration = float(a_phrase.get("duration", 0.0) or 0.0)
    ilvr_free_start_frame = None
    ilvr_free_end_frame = None
    if gap_seconds > 0.0 and a_duration > 0.0:
        gap_start_middle_seconds = a_duration - float(left_prompt_seconds)
        gap_end_middle_seconds = gap_start_middle_seconds + gap_seconds
        ilvr_free_start_frame = int(round(gap_start_middle_seconds * sample_rate / hop_size))
        ilvr_free_end_frame = int(round(gap_end_middle_seconds * sample_rate / hop_size))
        ilvr_free_start_frame = max(0, min(ilvr_free_start_frame, int(init_mel_middle.shape[1])))
        ilvr_free_end_frame = max(ilvr_free_start_frame, min(ilvr_free_end_frame, int(init_mel_middle.shape[1])))
        if ilvr_free_end_frame <= ilvr_free_start_frame:
            ilvr_free_start_frame = None
            ilvr_free_end_frame = None
    ilvr_free_mask = ilvr_free_mask_curve(
        init_mel_middle.shape[1],
        init_mel.device,
        init_mel.dtype,
        free_start_frame=ilvr_free_start_frame,
        free_end_frame=ilvr_free_end_frame,
        alpha=ilvr_alpha,
    )
    write_curve_debug(ilvr_free_mask, edit_dir / "ilvr_free_mask.npy", edit_dir / "ilvr_free_mask.png", "mel frame", "free mask")
    ilvr_lam = ilvr_lambda_curve(
        init_mel_middle.shape[1],
        init_mel.device,
        init_mel.dtype,
        lambda_max=ilvr_lambda_max,
        lambda_min=ilvr_lambda_min,
        alpha=ilvr_alpha,
        free_start_frame=ilvr_free_start_frame,
        free_end_frame=ilvr_free_end_frame,
    )
    write_curve_debug(ilvr_lam, edit_dir / "ilvr_lambda_curve.npy", edit_dir / "ilvr_lambda_curve.png", "mel frame", "lambda_play")
    import torch

    ilvr_decay = torch.tensor(
        [(max(0.0, 1.0 - ((i + 0.5) / max(1, n_timesteps))) ** ilvr_beta) for i in range(n_timesteps)],
        dtype=init_mel.dtype,
        device=init_mel.device,
    )
    write_curve_debug(ilvr_decay, edit_dir / "ilvr_temporal_decay.npy", edit_dir / "ilvr_temporal_decay.png", "sampling step", "lambda_step")

    requested = []
    for mode in edit_modes:
        mode = mode.lower()
        if mode == "sdedit":
            requested.extend([("sdedit", t) for t in sdedit_t_starts])
        elif mode == "hybrid":
            requested.append(("hybrid", sdedit_t_starts[0] if sdedit_t_starts else 0.2))
        else:
            requested.append((mode, None))
    if not requested:
        requested = [("none", None)]

    summary = {
        "backend": "anyaccomp",
        "status": "ok",
        "seed": seed,
        "device": device,
        "n_timesteps": n_timesteps,
        "cfg": cfg,
        "cfg_schedule": {
            "schedule": cfg_schedule,
            "cfg_min": cfg_min,
            "cfg_max": cfg_max,
            "first": float(cfg_curve[0].detach().float().cpu()) if len(cfg_curve) else float(cfg),
            "last": float(cfg_curve[-1].detach().float().cpu()) if len(cfg_curve) else float(cfg),
        },
        "sample_rate": 24000,
        "anyaccomp_root": str(root),
        "edit_enabled": True,
        "repaint_schedule": {
            "enabled": uses_repaint,
            "spatial_mask": "edge-strong_center-free" if uses_repaint else None,
            "temporal_decay": "exp(-repaint_decay_rate * progress)",
            "repaint_decay_rate": repaint_decay_rate,
            "first_pull_scale": first_repaint_pull,
            "last_pull_scale": last_repaint_pull,
        },
        "ilvr_schedule": {
            "lambda_max": ilvr_lambda_max,
            "lambda_min": ilvr_lambda_min,
            "alpha": ilvr_alpha,
            "beta": ilvr_beta,
            "lowpass_factor": ilvr_lowpass_factor,
            "pull_until_t": ilvr_pull_until_t,
            "free_start_frame": ilvr_free_start_frame,
            "free_end_frame": ilvr_free_end_frame,
            "free_start_seconds_in_middle": (
                ilvr_free_start_frame * hop_size / sample_rate if ilvr_free_start_frame is not None else None
            ),
            "free_end_seconds_in_middle": (
                ilvr_free_end_frame * hop_size / sample_rate if ilvr_free_end_frame is not None else None
            ),
            "gap_seconds": gap_seconds,
            "lambda_curve_min": float(ilvr_lam.min().detach().float().cpu()),
            "lambda_curve_max": float(ilvr_lam.max().detach().float().cpu()),
            "first_lambda_step": float(ilvr_decay[0].detach().float().cpu()) if len(ilvr_decay) else 0.0,
            "last_lambda_step": float(ilvr_decay[-1].detach().float().cpu()) if len(ilvr_decay) else 0.0,
        },
        "freedom_schedule": {
            "scale": freedom_scale,
            "normalize_guidance": freedom_normalize_guidance,
            "eta": freedom_eta,
            "eta_min": freedom_eta_min,
            "eta_schedule": freedom_eta_schedule,
            "guidance_max_ratio": freedom_guidance_max_ratio,
            "energy_weight": freedom_energy_weight,
            "lowband_energy_weight": freedom_lowband_energy_weight,
            "playback_edge_weight": freedom_playback_edge_weight,
            "playback_edge_alpha": freedom_playback_edge_alpha,
            "edge_weight": freedom_edge_weight,
            "beat_weight": freedom_beat_weight,
            "lowband_onset_weight": freedom_lowband_onset_weight,
            "lowband_bins": freedom_lowband_bins,
            "lowband_onset_factor": freedom_lowband_onset_factor,
            "accent_weight": freedom_accent_weight,
            "accent_quantile": freedom_accent_quantile,
            "accent_non_target_weight": freedom_accent_non_target_weight,
            "rhythm_weight": freedom_rhythm_weight,
            "target_space": freedom_target_space,
            "rhythm_loss": freedom_rhythm_loss,
            "rhythm_non_target_weight": freedom_rhythm_non_target_weight,
            "rhythm_bpm": freedom_rhythm_bpm,
            "rhythm_bar_offset_seconds": freedom_rhythm_bar_offset_seconds,
            "rhythm_pattern": freedom_rhythm_pattern,
            "rhythm_width_frames": freedom_rhythm_width_frames,
            "anti_silence_weight": freedom_anti_silence_weight,
            "until_t": freedom_until_t,
            "lowband_grad_only": freedom_lowband_grad_only,
            "target": freedom_target_meta,
            "first_guidance_scale": float(freedom_curve[0].detach().float().cpu()) if len(freedom_curve) else 0.0,
            "last_guidance_scale": float(freedom_curve[-1].detach().float().cpu()) if len(freedom_curve) else 0.0,
            "first_eta": float(eta_curve[0].detach().float().cpu()) if len(eta_curve) else float(freedom_eta),
            "last_eta": float(eta_curve[-1].detach().float().cpu()) if len(eta_curve) else float(freedom_eta),
        },
        "init": init_meta
        | {
            "init_mel_shape": init_shape,
            "init_mel_middle_shape": list(init_mel_middle.shape),
            "target_mel_len": int(vocal_mel.shape[1]),
            "init_mel_match": init_match_meta,
            "init_mel_metadata": init_mel_meta,
        },
        "prompts": prompt_meta | {
            "left_seconds": left_prompt_seconds,
            "right_seconds": right_prompt_seconds,
            "source": "init_mel_edges_from_instrumental_stems",
        },
        "modes": {},
    }
    first_audio: Path | None = None
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else contextlib.nullcontext()
    with torch.no_grad():
        for mode, t_start in requested:
            label = _mode_label(mode, t_start)
            mode_summary = {"mode": mode, "label": label, "t_start": t_start}
            guidance_debug: dict = {"mode": mode, "label": label, "steps": []}
            try:
                with amp_ctx:
                    middle = reverse_diffusion_edit(
                        pipeline.model,
                        vocal_mel=vocal_mel,
                        prompt=prompt,
                        right_prompt=right_prompt,
                        n_timesteps=n_timesteps,
                        cfg=cfg,
                        cfg_schedule=cfg_schedule,
                        cfg_min=cfg_min,
                        cfg_max=cfg_max,
                        edit_mode=mode,
                        init_mel=init_mel_middle,
                        t_start=float(t_start if t_start is not None else 0.5),
                        m_min=repaint_m_min,
                        alpha=repaint_alpha,
                        apply_pull_until_ratio=apply_pull_until_ratio,
                        repaint_decay_rate=repaint_decay_rate,
                        ilvr_lambda_max=ilvr_lambda_max,
                        ilvr_lambda_min=ilvr_lambda_min,
                        ilvr_alpha=ilvr_alpha,
                        ilvr_beta=ilvr_beta,
                        ilvr_lowpass_factor=ilvr_lowpass_factor,
                        ilvr_pull_until_t=ilvr_pull_until_t,
                        ilvr_free_start_frame=ilvr_free_start_frame,
                        ilvr_free_end_frame=ilvr_free_end_frame,
                        freedom_scale=freedom_scale,
                        freedom_normalize_guidance=freedom_normalize_guidance,
                        freedom_eta=freedom_eta,
                        freedom_eta_min=freedom_eta_min,
                        freedom_eta_schedule=freedom_eta_schedule,
                        freedom_guidance_max_ratio=freedom_guidance_max_ratio,
                        freedom_energy_weight=freedom_energy_weight,
                        freedom_lowband_energy_weight=freedom_lowband_energy_weight,
                        freedom_playback_edge_weight=freedom_playback_edge_weight,
                        freedom_playback_edge_alpha=freedom_playback_edge_alpha,
                        freedom_edge_weight=freedom_edge_weight,
                        freedom_beat_weight=freedom_beat_weight,
                        freedom_lowband_onset_weight=freedom_lowband_onset_weight,
                        freedom_lowband_bins=freedom_lowband_bins,
                        freedom_lowband_onset_factor=freedom_lowband_onset_factor,
                        freedom_accent_weight=freedom_accent_weight,
                        freedom_accent_quantile=freedom_accent_quantile,
                        freedom_accent_non_target_weight=freedom_accent_non_target_weight,
                        freedom_rhythm_weight=freedom_rhythm_weight,
                        freedom_target_space=freedom_target_space,
                        freedom_rhythm_loss=freedom_rhythm_loss,
                        freedom_rhythm_non_target_weight=freedom_rhythm_non_target_weight,
                        freedom_rhythm_bpm=freedom_rhythm_bpm,
                        freedom_rhythm_bar_offset_seconds=freedom_rhythm_bar_offset_seconds,
                        freedom_rhythm_pattern=freedom_rhythm_pattern,
                        freedom_rhythm_width_frames=freedom_rhythm_width_frames,
                        freedom_anti_silence_weight=freedom_anti_silence_weight,
                        freedom_until_t=freedom_until_t,
                        freedom_lowband_grad_only=freedom_lowband_grad_only,
                        return_full_mel=False,
                        noise_ref=noise_ref,
                        guidance_debug=guidance_debug,
                        freedom_target_mel=freedom_target_mel_middle,
                    )
                import torch

                debug_steps = guidance_debug.get("steps", [])
                if debug_steps:
                    write_json(edit_dir / f"guidance_debug_{label}.json", guidance_debug)
                    ratio_curve = torch.tensor([float(s["guidance_flow_ratio"]) for s in debug_steps], dtype=torch.float32)
                    raw_ratio_curve = torch.tensor([float(s["raw_guidance_flow_ratio"]) for s in debug_steps], dtype=torch.float32)
                    write_curve_debug(
                        ratio_curve,
                        edit_dir / f"guidance_flow_ratio_{label}.npy",
                        edit_dir / f"guidance_flow_ratio_{label}.png",
                        "guided sampling step",
                        "guidance / flow",
                    )
                    write_curve_debug(
                        raw_ratio_curve,
                        edit_dir / f"raw_guidance_flow_ratio_{label}.npy",
                        edit_dir / f"raw_guidance_flow_ratio_{label}.png",
                        "guided sampling step",
                        "raw guidance / flow",
                    )
                    ratios = [float(s["guidance_flow_ratio"]) for s in debug_steps]
                    raw_ratios = [float(s["raw_guidance_flow_ratio"]) for s in debug_steps]
                    mode_summary["guidance_debug"] = {
                        "path": str(edit_dir / f"guidance_debug_{label}.json"),
                        "steps": len(debug_steps),
                        "mean_guidance_flow_ratio": float(np.mean(ratios)),
                        "max_guidance_flow_ratio": float(np.max(ratios)),
                        "mean_raw_guidance_flow_ratio": float(np.mean(raw_ratios)),
                        "max_raw_guidance_flow_ratio": float(np.max(raw_ratios)),
                    }
                mel_parts = []
                if prompt is not None:
                    mel_parts.append(prompt)
                mel_parts.append(middle)
                if right_prompt is not None:
                    mel_parts.append(right_prompt)
                full_mel = torch.cat(mel_parts, dim=1) if len(mel_parts) > 1 else middle
                torch.save(middle.detach().float().cpu(), edit_dir / f"generated_middle_{label}.pt")
                torch.save(full_mel.detach().float().cpu(), edit_dir / f"generated_full_mel_{label}.pt")
                generated_energy_curve = middle.detach().float().abs().mean(dim=-1).squeeze(0)
                write_curve_debug(
                    generated_energy_curve,
                    edit_dir / f"generated_middle_energy_{label}.npy",
                    edit_dir / f"generated_middle_energy_{label}.png",
                    "mel frame",
                    "generated middle energy",
                )
                wav = pipeline._generate_audio(full_mel.float()).squeeze().detach().cpu().numpy()
                wav = librosa.util.fix_length(data=wav, size=len(vocal_audio)).astype(np.float32)
                audio_path = edit_dir / f"generated_audio_{label}.wav"
                write_audio(audio_path, normalize_peak(wav[:, None], 0.95), 24000)
                final_path = edit_dir / f"final_full_song_{label}.wav"
                write_audio(final_path, normalize_peak(wav[:, None], 0.95), 24000)
                qa = audio_qa(audio_path)
                mode_summary.update(
                    {
                        "status": "ok",
                        "generated_audio": str(audio_path),
                        "final_full_song": str(final_path),
                        "final_full_song_mode": "bridge_only",
                        "mel_shape": list(full_mel.shape),
                        "edge_mel_distance_to_init": mel_edge_distance(full_mel.float(), init_mel.float()),
                        "ghost_vocal_risk": "low_stem_based_init",
                        "qa": qa,
                    }
                )
                if first_audio is None:
                    first_audio = audio_path
            except Exception as exc:
                mode_summary.update({"status": "failed", "reason": str(exc)})
            summary["modes"][label] = mode_summary

    if first_audio is None:
        raise RuntimeError("all AnyAccomp edit modes failed")
    audio, sr = read_audio(first_audio, target_sr=24000)
    write_audio(sample_dir / "accompaniment.wav", audio, sr)
    write_edit_summary(edit_dir, summary)
    return summary


def _prepare_official_condition(vocal_path: str | Path, sample_dir: Path) -> tuple[Path, dict]:
    """Create a 3-30s continuous AnyAccomp condition track.

    The official demo accepts one continuous vocal/instrument clip. Our bridge
    vocal contains an intentional silent gap, so we condition AnyAccomp on
    A_phrase + B_phrase and insert the generated accompaniment gap afterward.
    """
    cand_dir = sample_dir.parent
    a_path = cand_dir / "A_phrase.wav"
    b_path = cand_dir / "B_phrase.wav"
    metadata = read_json(cand_dir / "metadata.json", {})
    if not (a_path.exists() and b_path.exists() and metadata):
        audio, sr = read_audio(vocal_path, target_sr=24000, mono=True)
        duration = len(audio) / sr
        if not 3.0 <= duration <= 30.0:
            raise ValueError(f"AnyAccomp official input duration must be 3-30s; got {duration:.2f}s")
        return Path(vocal_path), {"condition_mode": "direct_vocal", "condition_duration": duration}

    a_audio, sr = read_audio(a_path, target_sr=24000, mono=True)
    b_audio, _ = read_audio(b_path, target_sr=24000, mono=True)
    condition = np.concatenate([a_audio, b_audio], axis=0)
    duration = len(condition) / sr
    if not 3.0 <= duration <= 30.0:
        raise ValueError(
            f"AnyAccomp official input duration must be 3-30s after removing bridge gap; got {duration:.2f}s"
        )
    condition_path = sample_dir / "anyaccomp_input.wav"
    write_audio(condition_path, condition, sr)
    return condition_path, {
        "condition_mode": "gapless_A_plus_B",
        "condition_duration": duration,
        "a_condition_seconds": len(a_audio) / sr,
        "b_condition_seconds": len(b_audio) / sr,
        "gap_seconds_to_restore": float(metadata.get("gap_seconds", 0.0)),
    }


def _restore_bridge_gap(accomp_path: Path, condition_meta: dict) -> None:
    if condition_meta.get("condition_mode") != "gapless_A_plus_B":
        return
    audio, sr = read_audio(accomp_path, target_sr=24000, mono=True)
    a_len = int(round(float(condition_meta["a_condition_seconds"]) * sr))
    gap_len = int(round(float(condition_meta["gap_seconds_to_restore"]) * sr))
    if gap_len <= 0 or a_len <= 0 or a_len >= len(audio):
        return
    left = audio[:a_len]
    right = audio[a_len:]
    if len(left) and len(right):
        tail = left[-min(len(left), gap_len) :]
        head = right[: min(len(right), gap_len)]
        gap = np.zeros((gap_len, audio.shape[1]), dtype=np.float32)
        if len(tail):
            tail = resample_audio(tail, sr, sr)
            n = min(len(tail), gap_len)
            gap[:n] += tail[-n:] * np.linspace(0.35, 0.0, n, dtype=np.float32)[:, None]
        if len(head):
            n = min(len(head), gap_len)
            gap[-n:] += head[:n] * np.linspace(0.0, 0.35, n, dtype=np.float32)[:, None]
    else:
        gap = np.zeros((gap_len, audio.shape[1]), dtype=np.float32)
    write_audio(accomp_path, normalize_peak(np.concatenate([left, gap, right], axis=0), 0.95), sr)


def generate_anyaccomp(
    vocal_path: str | Path,
    sample_dir: str | Path,
    seed: int = 0,
    anyaccomp_root: str | Path | None = None,
    device: str = "cuda",
    n_timesteps: int = 50,
    cfg: float = 3.0,
    fallback_on_error: bool = True,
    edit_modes: list[str] | None = None,
    sdedit_t_starts: list[float] | None = None,
    repaint_m_min: float = 0.15,
    repaint_alpha: float = 1.0,
    apply_pull_until_ratio: float = 0.7,
    repaint_decay_rate: float = 4.0,
    ilvr_lambda_max: float = 0.15,
    ilvr_lambda_min: float = 0.02,
    ilvr_alpha: float = 2.0,
    ilvr_beta: float = 1.0,
    ilvr_lowpass_factor: int = 16,
    ilvr_pull_until_t: float = 0.7,
    cfg_schedule: str = "constant",
    cfg_min: float | None = None,
    cfg_max: float | None = None,
    freedom_scale: float = 0.02,
    freedom_normalize_guidance: bool = False,
    freedom_eta: float = 0.10,
    freedom_eta_min: float = 0.0,
    freedom_eta_schedule: str = "constant",
    freedom_guidance_max_ratio: float = 0.0,
    freedom_energy_weight: float = 1.0,
    freedom_lowband_energy_weight: float = 0.0,
    freedom_playback_edge_weight: float = 0.0,
    freedom_playback_edge_alpha: float = 2.0,
    freedom_edge_weight: float = 0.5,
    freedom_beat_weight: float = 0.0,
    freedom_lowband_onset_weight: float = 0.0,
    freedom_lowband_bins: int = 32,
    freedom_lowband_onset_factor: int = 4,
    freedom_accent_weight: float = 0.0,
    freedom_accent_quantile: float = 0.80,
    freedom_accent_non_target_weight: float = 0.05,
    freedom_rhythm_weight: float = 0.0,
    freedom_target_space: str = "xt",
    freedom_rhythm_loss: str = "mse",
    freedom_rhythm_non_target_weight: float = 0.05,
    freedom_rhythm_bpm: float = 120.0,
    freedom_rhythm_bar_offset_seconds: float = 0.0,
    freedom_rhythm_pattern: str = "0,1,2,3",
    freedom_rhythm_width_frames: float = 1.5,
    freedom_anti_silence_weight: float = 0.1,
    freedom_until_t: float = 0.65,
    freedom_lowband_grad_only: bool = False,
    freedom_target_stems: list[str] | None = None,
    left_prompt_seconds: float = 0.0,
    right_prompt_seconds: float = 0.0,
) -> dict:
    sample_dir = Path(sample_dir)
    ensure_dir(sample_dir)
    out_wav = sample_dir / "accompaniment.wav"
    root = _anyaccomp_root(anyaccomp_root)
    log_path = sample_dir / "anyaccomp_log.txt"
    edit_modes = [m.lower() for m in (edit_modes or ["none"])]
    sdedit_t_starts = sdedit_t_starts or [0.35, 0.50, 0.65]
    try:
        use_prompted_edit_path = (
            left_prompt_seconds > 0.0
            or right_prompt_seconds > 0.0
            or cfg_schedule != "constant"
            or any(mode not in {"none"} for mode in edit_modes)
        )
        if edit_modes == ["none"] and not use_prompted_edit_path:
            condition_path, condition_meta = _prepare_official_condition(vocal_path, sample_dir)
            meta = _run_anyaccomp(condition_path, out_wav, seed, root, device, n_timesteps, cfg)
            _restore_bridge_gap(out_wav, condition_meta)
            meta.update(condition_meta)
            log_path.write_text("AnyAccomp neural accompaniment generated successfully.\n", encoding="utf-8")
        else:
            meta = _run_anyaccomp_edit(
                vocal_path,
                sample_dir,
                seed,
                root,
                device,
                n_timesteps,
                cfg,
                edit_modes,
                sdedit_t_starts,
                repaint_m_min,
                repaint_alpha,
                apply_pull_until_ratio,
                repaint_decay_rate,
                ilvr_lambda_max,
                ilvr_lambda_min,
                ilvr_alpha,
                ilvr_beta,
                ilvr_lowpass_factor,
                ilvr_pull_until_t,
                cfg_schedule,
                cfg_min,
                cfg_max,
                freedom_scale,
                freedom_normalize_guidance,
                freedom_eta,
                freedom_eta_min,
                freedom_eta_schedule,
                freedom_guidance_max_ratio,
                freedom_energy_weight,
                freedom_lowband_energy_weight,
                freedom_playback_edge_weight,
                freedom_playback_edge_alpha,
                freedom_edge_weight,
                freedom_beat_weight,
                freedom_lowband_onset_weight,
                freedom_lowband_bins,
                freedom_lowband_onset_factor,
                freedom_accent_weight,
                freedom_accent_quantile,
                freedom_accent_non_target_weight,
                freedom_rhythm_weight,
                freedom_target_space,
                freedom_rhythm_loss,
                freedom_rhythm_non_target_weight,
                freedom_rhythm_bpm,
                freedom_rhythm_bar_offset_seconds,
                freedom_rhythm_pattern,
                freedom_rhythm_width_frames,
                freedom_anti_silence_weight,
                freedom_until_t,
                freedom_lowband_grad_only,
                freedom_target_stems,
                left_prompt_seconds,
                right_prompt_seconds,
            )
            log_path.write_text("AnyAccomp edit-mode accompaniment generated successfully.\n", encoding="utf-8")
    except Exception as exc:
        if not fallback_on_error:
            write_json(sample_dir / "generation_config.json", {"backend": "anyaccomp", "status": "failed", "reason": str(exc)})
            raise
        meta = generate_fallback_accompaniment(vocal_path, out_wav, seed)
        meta.update({"status": "fallback", "failed_backend": "anyaccomp", "reason": str(exc), "anyaccomp_root": str(root)})
        log_path.write_text(f"AnyAccomp failed; fallback accompaniment used.\nReason: {exc}\n", encoding="utf-8")
    write_json(sample_dir / "generation_config.json", meta)
    return meta
