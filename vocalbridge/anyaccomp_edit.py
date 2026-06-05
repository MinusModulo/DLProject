from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .audio_io import audio_stats, cut_audio, ensure_dir, normalize_peak, read_audio, read_json, write_audio, write_json


VALID_EDIT_MODES = {"none", "sdedit", "repaint", "hybrid", "ilvr", "freedom", "energy_guided", "ilvr_freedom"}
VALID_CFG_SCHEDULES = {"constant", "linear_up", "linear_down", "cosine_down", "two_stage"}
VALID_ETA_SCHEDULES = {"constant", "linear_down", "cosine_down"}
VALID_FREEDOM_TARGET_SPACES = {"xt", "x_hat"}
VALID_RHYTHM_LOSSES = {"mse", "event"}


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


def cfg_schedule_curve(
    n_timesteps: int,
    device,
    dtype,
    schedule: str = "constant",
    cfg: float = 3.0,
    cfg_min: float | None = None,
    cfg_max: float | None = None,
):
    import torch

    schedule = schedule.lower()
    if schedule not in VALID_CFG_SCHEDULES:
        raise ValueError(f"Unsupported cfg_schedule={schedule!r}; expected one of {sorted(VALID_CFG_SCHEDULES)}")
    n = max(1, int(n_timesteps))
    lo = float(cfg if cfg_min is None else cfg_min)
    hi = float(cfg if cfg_max is None else cfg_max)
    if schedule == "constant":
        return torch.full((n,), float(cfg), dtype=dtype, device=device)
    progress = torch.linspace(0.0, 1.0, n, dtype=dtype, device=device)
    if schedule == "linear_up":
        return lo + (hi - lo) * progress
    if schedule == "linear_down":
        return hi + (lo - hi) * progress
    if schedule == "cosine_down":
        return lo + (hi - lo) * 0.5 * (1.0 + torch.cos(math.pi * progress))
    midpoint = n // 2
    curve = torch.full((n,), lo, dtype=dtype, device=device)
    curve[midpoint:] = hi
    return curve


def freedom_guidance_scale_curve(n_timesteps: int, device, dtype, scale: float = 0.02, until_t: float = 0.65):
    import torch

    vals = []
    n = max(1, int(n_timesteps))
    for i in range(n):
        t = (i + 0.5) / n
        vals.append(float(scale) * max(0.0, 1.0 - t) if t <= until_t else 0.0)
    return torch.tensor(vals, dtype=dtype, device=device)


def freedom_eta_curve(
    n_timesteps: int,
    device,
    dtype,
    eta: float = 0.10,
    eta_min: float = 0.0,
    schedule: str = "constant",
    until_t: float = 0.65,
):
    import torch

    schedule = schedule.lower()
    if schedule not in VALID_ETA_SCHEDULES:
        raise ValueError(f"Unsupported freedom_eta_schedule={schedule!r}; expected one of {sorted(VALID_ETA_SCHEDULES)}")
    n = max(1, int(n_timesteps))
    progress = torch.linspace(0.0, 1.0, n, dtype=dtype, device=device)
    if schedule == "constant":
        curve = torch.full((n,), float(eta), dtype=dtype, device=device)
    elif schedule == "linear_down":
        curve = float(eta) + (float(eta_min) - float(eta)) * progress
    else:
        curve = float(eta_min) + (float(eta) - float(eta_min)) * 0.5 * (1.0 + torch.cos(math.pi * progress))
    active = torch.tensor([((i + 0.5) / n) <= float(until_t) for i in range(n)], device=device)
    return torch.where(active, curve, torch.zeros_like(curve))


def temporal_downup(x, factor: int = 16):
    import torch.nn.functional as F

    factor = max(1, int(factor))
    if factor <= 1 or x.shape[1] <= 1:
        return x
    y = x.transpose(1, 2)
    pooled = F.avg_pool1d(y, kernel_size=factor, stride=factor, ceil_mode=True)
    restored = F.interpolate(pooled, size=x.shape[1], mode="linear", align_corners=False)
    return restored.transpose(1, 2)


def _curve_norm(x):
    return (x - x.mean(dim=1, keepdim=True)) / x.std(dim=1, keepdim=True).clamp_min(1e-5)


def _mel_energy(x):
    import torch

    return torch.mean(torch.abs(x.float()), dim=-1, keepdim=True)


def _positive_diff(x):
    import torch

    return torch.relu(x[:, 1:, :] - x[:, :-1, :])


def _playback_edge_weights(length: int, device, dtype, edge_weight: float = 0.0, alpha: float = 2.0):
    import torch

    if length <= 0:
        return torch.ones((1, 0, 1), device=device, dtype=dtype)
    if float(edge_weight) <= 0:
        return torch.ones((1, length, 1), device=device, dtype=dtype)
    s = torch.linspace(0.0, 1.0, length, device=device, dtype=dtype)
    edge = 1.0 - torch.sin(math.pi * s).clamp_min(0.0).pow(float(alpha))
    return (1.0 + float(edge_weight) * edge).view(1, length, 1)


def _weighted_mse(a, b, weights):
    import torch

    return torch.sum((a - b).pow(2) * weights) / weights.sum().clamp_min(1e-8)


def rhythm_target_curve(
    target_len: int,
    device,
    dtype,
    bpm: float,
    bar_offset_seconds: float = 0.0,
    pattern: str = "0,1,3,3.5",
    hop_seconds: float = 0.02,
    width_frames: float = 1.5,
):
    import torch

    beat_seconds = 60.0 / max(float(bpm), 1e-6)
    pulses = []
    for item in str(pattern).split(","):
        item = item.strip()
        if not item:
            continue
        try:
            pulses.append(float(item))
        except ValueError:
            continue
    if not pulses:
        pulses = [0.0, 1.0, 3.0, 3.5]
    times = torch.arange(target_len, device=device, dtype=dtype) * float(hop_seconds)
    target = torch.zeros((target_len,), device=device, dtype=dtype)
    bar_seconds = beat_seconds * 4.0
    start = float(bar_offset_seconds)
    while start > 0:
        start -= bar_seconds
    while start < float(target_len) * float(hop_seconds):
        for pulse in pulses:
            t0 = start + pulse * beat_seconds
            if -0.1 <= t0 <= float(target_len) * float(hop_seconds) + 0.1:
                sigma = max(float(width_frames) * float(hop_seconds), float(hop_seconds))
                target = target + torch.exp(-0.5 * ((times - float(t0)) / sigma) ** 2)
        start += bar_seconds
    return target.clamp_min(0.0).view(1, target_len, 1)


def freedom_energy_loss(
    xt,
    init_mel,
    energy_weight: float = 1.0,
    lowband_energy_weight: float = 0.0,
    playback_edge_weight: float = 0.0,
    playback_edge_alpha: float = 2.0,
    edge_weight: float = 0.5,
    beat_weight: float = 0.0,
    lowband_onset_weight: float = 0.0,
    lowband_bins: int = 32,
    lowband_onset_factor: int = 4,
    accent_weight: float = 0.0,
    accent_quantile: float = 0.80,
    accent_non_target_weight: float = 0.05,
    rhythm_weight: float = 0.0,
    rhythm_loss: str = "mse",
    rhythm_non_target_weight: float = 0.05,
    rhythm_bpm: float = 120.0,
    rhythm_bar_offset_seconds: float = 0.0,
    rhythm_pattern: str = "0,1,3,3.5",
    rhythm_hop_seconds: float = 0.02,
    rhythm_width_frames: float = 1.5,
    anti_silence_weight: float = 0.1,
    lowpass_factor: int = 16,
    edge_frames: int = 24,
):
    import torch
    import torch.nn.functional as F

    rhythm_loss = rhythm_loss.lower()
    if rhythm_loss not in VALID_RHYTHM_LOSSES:
        raise ValueError(f"Unsupported freedom_rhythm_loss={rhythm_loss!r}; expected one of {sorted(VALID_RHYTHM_LOSSES)}")

    init_target = init_mel.detach().to(device=xt.device, dtype=xt.dtype)
    energy = temporal_downup(_mel_energy(xt), factor=lowpass_factor)
    target_energy = temporal_downup(_mel_energy(init_target), factor=lowpass_factor)
    loss = xt.new_tensor(0.0)
    parts: dict[str, float] = {}
    if energy_weight > 0:
        weights = _playback_edge_weights(energy.shape[1], xt.device, xt.dtype, playback_edge_weight, playback_edge_alpha)
        energy_loss = _weighted_mse(_curve_norm(energy), _curve_norm(target_energy), weights)
        loss = loss + float(energy_weight) * energy_loss
        parts["energy"] = float(energy_loss.detach().cpu())
    if lowband_energy_weight > 0:
        bins = max(1, min(int(lowband_bins), xt.shape[-1], init_target.shape[-1]))
        low_energy = temporal_downup(_mel_energy(xt[:, :, :bins]), factor=lowpass_factor)
        target_low_energy = temporal_downup(_mel_energy(init_target[:, :, :bins]), factor=lowpass_factor)
        weights = _playback_edge_weights(low_energy.shape[1], xt.device, xt.dtype, playback_edge_weight, playback_edge_alpha)
        lowband_energy_loss = _weighted_mse(_curve_norm(low_energy), _curve_norm(target_low_energy), weights)
        loss = loss + float(lowband_energy_weight) * lowband_energy_loss
        parts["lowband_energy"] = float(lowband_energy_loss.detach().cpu())
    if edge_weight > 0:
        n = min(max(1, int(edge_frames)), xt.shape[1], init_target.shape[1])
        edge_loss = 0.5 * (F.mse_loss(xt[:, :n, :], init_target[:, :n, :]) + F.mse_loss(xt[:, -n:, :], init_target[:, -n:, :]))
        loss = loss + float(edge_weight) * edge_loss
        parts["edge"] = float(edge_loss.detach().cpu())
    if beat_weight > 0 and xt.shape[1] > 4:
        onset = _curve_norm(_positive_diff(energy))
        target_onset = _curve_norm(_positive_diff(target_energy))
        if onset.shape[1] and target_onset.shape[1]:
            half_shift = max(1, onset.shape[1] // 16)
            downbeat_loss = F.mse_loss(onset, target_onset)
            offbeat_loss = F.mse_loss(onset, torch.roll(target_onset, shifts=half_shift, dims=1))
            beat_loss = torch.minimum(downbeat_loss, offbeat_loss)
            loss = loss + float(beat_weight) * beat_loss
            parts["beat"] = float(beat_loss.detach().cpu())
            parts["beat_phase"] = "offbeat" if float(offbeat_loss.detach().cpu()) < float(downbeat_loss.detach().cpu()) else "downbeat"
    if lowband_onset_weight > 0 and xt.shape[1] > 4:
        bins = max(1, min(int(lowband_bins), xt.shape[-1], init_target.shape[-1]))
        factor = max(1, int(lowband_onset_factor))
        low_energy = temporal_downup(_mel_energy(xt[:, :, :bins]), factor=factor)
        target_low_energy = temporal_downup(_mel_energy(init_target[:, :, :bins]), factor=factor)
        low_onset = _curve_norm(_positive_diff(low_energy))
        target_low_onset = _curve_norm(_positive_diff(target_low_energy))
        if low_onset.shape[1] and target_low_onset.shape[1]:
            weights = _playback_edge_weights(low_onset.shape[1], xt.device, xt.dtype, playback_edge_weight, playback_edge_alpha)
            low_onset_loss = _weighted_mse(low_onset, target_low_onset, weights)
            loss = loss + float(lowband_onset_weight) * low_onset_loss
            parts["lowband_onset"] = float(low_onset_loss.detach().cpu())
    if accent_weight > 0 and xt.shape[1] > 4:
        bins = max(1, min(int(lowband_bins), xt.shape[-1], init_target.shape[-1]))
        factor = max(1, int(lowband_onset_factor))
        low_energy = temporal_downup(_mel_energy(xt[:, :, :bins]), factor=factor)
        target_low_energy = temporal_downup(_mel_energy(init_target[:, :, :bins]), factor=factor)
        raw_low_onset = _positive_diff(low_energy)
        target_low_onset = _positive_diff(target_low_energy).detach()
        if raw_low_onset.shape[1] and target_low_onset.shape[1]:
            q = float(min(max(accent_quantile, 0.0), 0.99))
            thresh = torch.quantile(target_low_onset.float(), q, dim=1, keepdim=True).to(dtype=xt.dtype)
            target_mask = torch.relu(target_low_onset - thresh)
            target_mask = target_mask / target_mask.amax(dim=1, keepdim=True).clamp_min(1e-5)
            onset_pos = raw_low_onset / raw_low_onset.amax(dim=1, keepdim=True).clamp_min(1e-5)
            non_target_mask = (1.0 - target_mask).clamp_min(0.0)
            weights = _playback_edge_weights(raw_low_onset.shape[1], xt.device, xt.dtype, playback_edge_weight, playback_edge_alpha)
            positive_mask = target_mask * weights
            negative_mask = non_target_mask * weights
            positive_loss = torch.sum((1.0 - onset_pos) ** 2 * positive_mask) / positive_mask.sum().clamp_min(1e-5)
            negative_loss = torch.sum(onset_pos * negative_mask) / negative_mask.sum().clamp_min(1e-5)
            accent_loss = positive_loss + float(accent_non_target_weight) * negative_loss
            loss = loss + float(accent_weight) * accent_loss
            parts["accent"] = float(accent_loss.detach().cpu())
            parts["accent_positive"] = float(positive_loss.detach().cpu())
            parts["accent_negative"] = float(negative_loss.detach().cpu())
    if rhythm_weight > 0 and xt.shape[1] > 4:
        bins = max(1, min(int(lowband_bins), xt.shape[-1]))
        factor = max(1, int(lowband_onset_factor))
        low_energy = temporal_downup(_mel_energy(xt[:, :, :bins]), factor=factor)
        raw_low_onset = _positive_diff(low_energy)
        low_onset = _curve_norm(raw_low_onset)
        rhythm_target = rhythm_target_curve(
            low_onset.shape[1],
            xt.device,
            xt.dtype,
            bpm=rhythm_bpm,
            bar_offset_seconds=rhythm_bar_offset_seconds,
            pattern=rhythm_pattern,
            hop_seconds=rhythm_hop_seconds,
            width_frames=rhythm_width_frames,
        )
        if rhythm_loss == "event":
            target_mask = rhythm_target / rhythm_target.amax(dim=1, keepdim=True).clamp_min(1e-5)
            onset_pos = raw_low_onset / raw_low_onset.amax(dim=1, keepdim=True).clamp_min(1e-5)
            non_target_mask = (1.0 - target_mask).clamp_min(0.0)
            positive_loss = torch.sum((1.0 - onset_pos) ** 2 * target_mask) / target_mask.sum().clamp_min(1e-5)
            negative_loss = torch.sum(onset_pos * non_target_mask) / non_target_mask.sum().clamp_min(1e-5)
            rhythm_loss_val = positive_loss + float(rhythm_non_target_weight) * negative_loss
            parts["rhythm_positive"] = float(positive_loss.detach().cpu())
            parts["rhythm_negative"] = float(negative_loss.detach().cpu())
        else:
            rhythm_loss_val = F.mse_loss(low_onset, _curve_norm(rhythm_target))
        loss = loss + float(rhythm_weight) * rhythm_loss_val
        parts["rhythm"] = float(rhythm_loss_val.detach().cpu())
        parts["rhythm_loss"] = rhythm_loss
    if anti_silence_weight > 0:
        target_level = torch.mean(torch.abs(init_target.detach()))
        current_level = torch.mean(torch.abs(xt))
        silence_loss = torch.relu(target_level * 0.35 - current_level).pow(2)
        loss = loss + float(anti_silence_weight) * silence_loss
        parts["anti_silence"] = float(silence_loss.detach().cpu())
    parts["total"] = float(loss.detach().cpu())
    return loss, parts


def ilvr_free_mask_curve(
    target_len: int,
    device,
    dtype,
    free_start_frame: int | None = None,
    free_end_frame: int | None = None,
    alpha: float = 2.0,
):
    import torch

    if target_len <= 0:
        return torch.zeros((1, 0, 1), device=device, dtype=dtype)
    s = torch.linspace(0.0, 1.0, target_len, device=device, dtype=dtype)
    if free_start_frame is None or free_end_frame is None or free_end_frame <= 0 or free_start_frame >= target_len:
        # Legacy center-free prior: most freedom in the middle, least at edges.
        free = torch.sin(math.pi * s).clamp_min(0.0).pow(alpha)
        return free[None, :, None]
    start = max(0, min(int(free_start_frame), target_len))
    end = max(start, min(int(free_end_frame), target_len))
    if end <= start:
        free = torch.sin(math.pi * s).clamp_min(0.0).pow(alpha)
        return free[None, :, None]
    center = 0.5 * (float(start) + float(end - 1))
    denom = max(center, float(target_len - 1) - center, 1.0)
    dist = torch.abs(torch.arange(target_len, device=device, dtype=dtype) - center) / denom
    free = (1.0 - dist.clamp(0.0, 1.0)).pow(alpha)
    free[start:end] = 1.0
    return free[None, :, None]


def ilvr_lambda_curve(
    target_len: int,
    device,
    dtype,
    lambda_max: float = 0.15,
    lambda_min: float = 0.02,
    alpha: float = 2.0,
    free_start_frame: int | None = None,
    free_end_frame: int | None = None,
):
    import torch

    free_mask = ilvr_free_mask_curve(
        target_len,
        device,
        dtype,
        free_start_frame=free_start_frame,
        free_end_frame=free_end_frame,
        alpha=alpha,
    )
    lam = lambda_min + (lambda_max - lambda_min) * (1.0 - free_mask)
    if free_start_frame is not None and free_end_frame is not None:
        start = max(0, min(int(free_start_frame), target_len))
        end = max(start, min(int(free_end_frame), target_len))
        lam[:, start:end, :] = 0.0
    return lam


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
    free_start_frame: int | None = None,
    free_end_frame: int | None = None,
):
    if float(t_scalar) > pull_until_t:
        return xt
    lam_play = ilvr_lambda_curve(
        xt.shape[1],
        xt.device,
        xt.dtype,
        lambda_max=lambda_max,
        lambda_min=lambda_min,
        alpha=alpha,
        free_start_frame=free_start_frame,
        free_end_frame=free_end_frame,
    )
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
    cfg_schedule: str = "constant",
    cfg_min: float | None = None,
    cfg_max: float | None = None,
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
    ilvr_free_start_frame: int | None = None,
    ilvr_free_end_frame: int | None = None,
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
    return_full_mel: bool = False,
    noise_ref=None,
    guidance_debug: dict[str, Any] | None = None,
    freedom_target_mel=None,
):
    import torch

    edit_mode = edit_mode.lower()
    if edit_mode == "energy_guided":
        edit_mode = "freedom"
    if edit_mode not in VALID_EDIT_MODES:
        raise ValueError(f"Unsupported edit_mode={edit_mode!r}; expected one of {sorted(VALID_EDIT_MODES)}")
    cfg_schedule = cfg_schedule.lower()
    if cfg_schedule not in VALID_CFG_SCHEDULES:
        raise ValueError(f"Unsupported cfg_schedule={cfg_schedule!r}; expected one of {sorted(VALID_CFG_SCHEDULES)}")
    freedom_eta_schedule = freedom_eta_schedule.lower()
    if freedom_eta_schedule not in VALID_ETA_SCHEDULES:
        raise ValueError(f"Unsupported freedom_eta_schedule={freedom_eta_schedule!r}; expected one of {sorted(VALID_ETA_SCHEDULES)}")
    freedom_target_space = freedom_target_space.lower()
    if freedom_target_space not in VALID_FREEDOM_TARGET_SPACES:
        raise ValueError(
            f"Unsupported freedom_target_space={freedom_target_space!r}; expected one of {sorted(VALID_FREEDOM_TARGET_SPACES)}"
        )
    freedom_rhythm_loss = freedom_rhythm_loss.lower()
    if freedom_rhythm_loss not in VALID_RHYTHM_LOSSES:
        raise ValueError(f"Unsupported freedom_rhythm_loss={freedom_rhythm_loss!r}; expected one of {sorted(VALID_RHYTHM_LOSSES)}")
    if edit_mode == "none" and cfg_schedule == "constant":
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
    if edit_mode not in {"none"} and init_mel is None:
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

    mel_dim = 128
    if prompt is not None:
        mel_dim = int(prompt.shape[2])
    elif right_prompt is not None:
        mel_dim = int(right_prompt.shape[2])
    elif init_mel is not None:
        mel_dim = int(init_mel.shape[2])
    if init_mel is None:
        init_mel = torch.zeros((cond.shape[0], middle_len, mel_dim), dtype=cond.dtype, device=cond.device)
    else:
        init_mel = init_mel.to(device=cond.device, dtype=cond.dtype)
        init_mel, _ = match_init_mel_length(init_mel, middle_len)
    if freedom_target_mel is None:
        freedom_target_mel = init_mel
    else:
        freedom_target_mel = freedom_target_mel.to(device=cond.device, dtype=cond.dtype)
        freedom_target_mel, _ = match_init_mel_length(freedom_target_mel, middle_len)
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
    cfg_curve = cfg_schedule_curve(
        n_timesteps,
        cond.device,
        cond.dtype,
        schedule=cfg_schedule,
        cfg=cfg,
        cfg_min=cfg_min,
        cfg_max=cfg_max,
    )
    freedom_curve = freedom_guidance_scale_curve(
        n_timesteps,
        cond.device,
        cond.dtype,
        scale=freedom_scale,
        until_t=freedom_until_t,
    )
    eta_curve = freedom_eta_curve(
        n_timesteps,
        cond.device,
        cond.dtype,
        eta=freedom_eta,
        eta_min=freedom_eta_min,
        schedule=freedom_eta_schedule,
        until_t=freedom_until_t,
    )
    use_repaint = edit_mode == "repaint"
    use_ilvr = edit_mode in {"ilvr", "hybrid", "ilvr_freedom"}
    use_freedom = edit_mode in {"freedom", "ilvr_freedom"}

    def _guidance_delta(grad, flow_delta, curve_value, eta_value, step_index: int, t_value: float, target_space: str):
        if freedom_lowband_grad_only:
            grad = grad.clone()
            bins = max(1, min(int(freedom_lowband_bins), grad.shape[-1]))
            grad[:, :, bins:] = 0
        if freedom_normalize_guidance:
            grad_norm = torch.linalg.vector_norm(grad.detach().float()).clamp_min(1e-8).to(device=grad.device, dtype=grad.dtype)
            flow_norm = torch.linalg.vector_norm(flow_delta.detach().float()).to(device=grad.device, dtype=grad.dtype)
            raw_delta = eta_value * flow_norm * grad / grad_norm
        else:
            flow_norm = torch.linalg.vector_norm(flow_delta.detach().float()).to(device=grad.device, dtype=grad.dtype)
            raw_delta = curve_value * grad
        raw_delta_norm = torch.linalg.vector_norm(raw_delta.detach().float()).to(device=grad.device, dtype=grad.dtype)
        flow_norm_safe = flow_norm.clamp_min(1e-8)
        delta = raw_delta
        clamp_scale = torch.ones((), device=grad.device, dtype=grad.dtype)
        max_ratio = float(freedom_guidance_max_ratio)
        if max_ratio > 0:
            max_norm = max_ratio * flow_norm
            clamp_scale = torch.minimum(torch.ones_like(max_norm), max_norm / raw_delta_norm.clamp_min(1e-8))
            delta = raw_delta * clamp_scale
        delta_norm = torch.linalg.vector_norm(delta.detach().float()).to(device=grad.device, dtype=grad.dtype)
        if guidance_debug is not None:
            guidance_debug.setdefault("steps", []).append(
                {
                    "step": int(step_index),
                    "t": float(t_value),
                    "target_space": target_space,
                    "eta": float(eta_value.detach().float().cpu()) if hasattr(eta_value, "detach") else float(eta_value),
                    "scale": float(curve_value.detach().float().cpu()) if hasattr(curve_value, "detach") else float(curve_value),
                    "flow_norm": float(flow_norm.detach().float().cpu()),
                    "raw_delta_norm": float(raw_delta_norm.detach().float().cpu()),
                    "delta_norm": float(delta_norm.detach().float().cpu()),
                    "raw_guidance_flow_ratio": float((raw_delta_norm / flow_norm_safe).detach().float().cpu()),
                    "guidance_flow_ratio": float((delta_norm / flow_norm_safe).detach().float().cpu()),
                    "clamp_scale": float(clamp_scale.detach().float().cpu()),
                    "lowband_grad_only": bool(freedom_lowband_grad_only),
                }
            )
        return delta

    for i in range(n_timesteps):
        t_scalar = start_t + (i + 0.5) * h
        t = t_scalar * torch.ones(init_mel.shape[0], dtype=cond.dtype, device=cond.device)
        guidance_active = (
            float(eta_curve[i].detach().cpu()) > 0.0
            if freedom_normalize_guidance
            else float(freedom_curve[i].detach().cpu()) > 0.0
        )
        if use_freedom and freedom_target_space == "x_hat" and guidance_active:
            with torch.enable_grad():
                x_for_grad = xt.detach().requires_grad_(True)
                xt_input_for_grad = _xt_input(x_for_grad, prompt, right_prompt)
                flow_for_grad = _predict_flow(
                    model,
                    xt_input_for_grad,
                    t,
                    xt_mask,
                    cond,
                    prompt_len,
                    middle_len,
                    float(cfg_curve[i]),
                    rescale_cfg,
                )
                a_t = 1.0 - (1.0 - sigma) * t_scalar
                x_hat = (1.0 - sigma) * x_for_grad + a_t * flow_for_grad
                energy, _ = freedom_energy_loss(
                    x_hat,
                    freedom_target_mel,
                    energy_weight=freedom_energy_weight,
                    lowband_energy_weight=freedom_lowband_energy_weight,
                    playback_edge_weight=freedom_playback_edge_weight,
                    playback_edge_alpha=freedom_playback_edge_alpha,
                    edge_weight=freedom_edge_weight,
                    beat_weight=freedom_beat_weight,
                    lowband_onset_weight=freedom_lowband_onset_weight,
                    lowband_bins=freedom_lowband_bins,
                    lowband_onset_factor=freedom_lowband_onset_factor,
                    accent_weight=freedom_accent_weight,
                    accent_quantile=freedom_accent_quantile,
                    accent_non_target_weight=freedom_accent_non_target_weight,
                    rhythm_weight=freedom_rhythm_weight,
                    rhythm_loss=freedom_rhythm_loss,
                    rhythm_non_target_weight=freedom_rhythm_non_target_weight,
                    rhythm_bpm=freedom_rhythm_bpm,
                    rhythm_bar_offset_seconds=freedom_rhythm_bar_offset_seconds,
                    rhythm_pattern=freedom_rhythm_pattern,
                    rhythm_width_frames=freedom_rhythm_width_frames,
                    anti_silence_weight=freedom_anti_silence_weight,
                    lowpass_factor=ilvr_lowpass_factor,
                )
                grad = torch.autograd.grad(energy, x_for_grad, retain_graph=False, create_graph=False)[0]
                # Use the current model velocity as the reference scale for normalized guidance.
                flow_delta_for_scale = flow_for_grad.detach() * h
                xt = (
                    x_for_grad
                    - _guidance_delta(grad, flow_delta_for_scale, freedom_curve[i], eta_curve[i], i, t_scalar, "x_hat")
                ).detach()
        xt_input = _xt_input(xt, prompt, right_prompt)
        with torch.no_grad():
            flow_pred = _predict_flow(model, xt_input, t, xt_mask, cond, prompt_len, middle_len, float(cfg_curve[i]), rescale_cfg)
        xt = xt + flow_pred * h
        if use_repaint and ((i + 1) / max(1, n_timesteps)) <= apply_pull_until_ratio:
            y_t = (1.0 - (1.0 - sigma) * t_scalar) * noise_ref + t_scalar * init_mel
            pull = (1.0 - m_play) * step_decay[i]
            xt = (1.0 - pull) * xt + pull * y_t
        if use_ilvr:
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
                free_start_frame=ilvr_free_start_frame,
                free_end_frame=ilvr_free_end_frame,
            )
        if use_freedom and freedom_target_space == "xt" and guidance_active:
            with torch.enable_grad():
                x_for_grad = xt.detach().requires_grad_(True)
                energy, _ = freedom_energy_loss(
                    x_for_grad,
                    freedom_target_mel,
                    energy_weight=freedom_energy_weight,
                    lowband_energy_weight=freedom_lowband_energy_weight,
                    playback_edge_weight=freedom_playback_edge_weight,
                    playback_edge_alpha=freedom_playback_edge_alpha,
                    edge_weight=freedom_edge_weight,
                    beat_weight=freedom_beat_weight,
                    lowband_onset_weight=freedom_lowband_onset_weight,
                    lowband_bins=freedom_lowband_bins,
                    lowband_onset_factor=freedom_lowband_onset_factor,
                    accent_weight=freedom_accent_weight,
                    accent_quantile=freedom_accent_quantile,
                    accent_non_target_weight=freedom_accent_non_target_weight,
                    rhythm_weight=freedom_rhythm_weight,
                    rhythm_loss=freedom_rhythm_loss,
                    rhythm_non_target_weight=freedom_rhythm_non_target_weight,
                    rhythm_bpm=freedom_rhythm_bpm,
                    rhythm_bar_offset_seconds=freedom_rhythm_bar_offset_seconds,
                    rhythm_pattern=freedom_rhythm_pattern,
                    rhythm_width_frames=freedom_rhythm_width_frames,
                    anti_silence_weight=freedom_anti_silence_weight,
                    lowpass_factor=ilvr_lowpass_factor,
                )
                grad = torch.autograd.grad(energy, x_for_grad, retain_graph=False, create_graph=False)[0]
                xt = (
                    x_for_grad
                    - _guidance_delta(grad, flow_pred.detach() * h, freedom_curve[i], eta_curve[i], i, t_scalar, "xt")
                ).detach()
    return _cat_full_mel(xt, prompt, right_prompt) if return_full_mel else xt


def _mix_stems(session_dir: Path, song: str, target_sr: int, stem_names: tuple[str, ...]) -> tuple[np.ndarray, int]:
    stems = []
    for stem in stem_names:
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


def _mix_instrumental_stems(session_dir: Path, song: str, target_sr: int) -> tuple[np.ndarray, int]:
    return _mix_stems(session_dir, song, target_sr, ("drums", "bass", "other"))


def build_init_accompaniment_audio(
    candidate_dir: str | Path,
    session_dir: str | Path,
    out_wav: str | Path | None = None,
    target_sr: int = 24000,
    stem_names: tuple[str, ...] = ("drums", "bass", "other"),
) -> tuple[Path, dict[str, Any]]:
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
    a_instr, sr = _mix_stems(session_dir, "A", target_sr, stem_names)
    b_instr, _ = _mix_stems(session_dir, "B", target_sr, stem_names)
    a_seg = cut_audio(a_instr, sr, a_start, a_end)
    b_seg = cut_audio(b_instr, sr, b_start, b_end)
    channels = max(a_seg.shape[1], b_seg.shape[1])
    if a_seg.shape[1] != channels:
        a_seg = np.repeat(a_seg, channels, axis=1)
    if b_seg.shape[1] != channels:
        b_seg = np.repeat(b_seg, channels, axis=1)
    gap = np.zeros((int(round(gap_seconds * sr)), channels), dtype=np.float32)
    drum_guide_used = False
    guide_path = candidate_dir / "transition_drum_guide.wav"
    if guide_path.exists() and len(gap):
        guide, _ = read_audio(guide_path, target_sr=sr)
        if guide.shape[1] != channels:
            guide = np.repeat(guide.mean(axis=1, keepdims=True), channels, axis=1)
        if len(guide) >= len(gap):
            gap = guide[: len(gap)].astype(np.float32)
        else:
            gap[: len(guide)] = guide.astype(np.float32)
        drum_guide_used = True
    init_audio = normalize_peak(np.concatenate([a_seg, gap, b_seg], axis=0), 0.95)
    out_path = Path(out_wav) if out_wav is not None else candidate_dir / "edit" / "init_audio.wav"
    write_audio(out_path, init_audio, sr)
    return out_path, {
        "source": "stems",
        "stem_names": list(stem_names),
        "sample_rate": sr,
        "A_phrase": {"start": a_start, "end": a_end},
        "B_phrase": {"start": b_start, "end": b_end},
        "gap_seconds": gap_seconds,
        "drum_guide_used": drum_guide_used,
        "drum_guide_path": str(guide_path) if drum_guide_used else None,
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
