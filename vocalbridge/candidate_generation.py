from __future__ import annotations

from pathlib import Path

from .anyaccomp_backend import generate_anyaccomp
from .audio_io import ensure_dir, write_json
from .jasco_backend import generate_jasco


def generate_accompaniments(session_dir: str | Path, backend: str = "anyaccomp", samples_per_vocal: int = 4) -> list[Path]:
    return generate_accompaniments_with_options(session_dir, backend=backend, samples_per_vocal=samples_per_vocal)


def generate_accompaniments_with_options(
    session_dir: str | Path,
    backend: str = "anyaccomp",
    samples_per_vocal: int = 4,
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
) -> list[Path]:
    session_dir = Path(session_dir)
    sample_dirs = []
    for cand in sorted((session_dir / "candidates").glob("cand_*")):
        vocal = cand / "stitched_vocal.wav"
        if not vocal.exists():
            write_json(cand / "metadata_generation_failed.json", {"status": "failed", "reason": "missing stitched_vocal.wav"})
            continue
        for i in range(samples_per_vocal):
            sample = ensure_dir(cand / f"sample_{i:02d}")
            if backend == "jasco":
                meta = generate_jasco(vocal, sample, seed=i)
            else:
                meta = generate_anyaccomp(
                    vocal,
                    sample,
                    seed=i,
                    anyaccomp_root=anyaccomp_root,
                    device=device,
                    n_timesteps=n_timesteps,
                    cfg=cfg,
                    fallback_on_error=fallback_on_error,
                    edit_modes=edit_modes,
                    sdedit_t_starts=sdedit_t_starts,
                    repaint_m_min=repaint_m_min,
                    repaint_alpha=repaint_alpha,
                    apply_pull_until_ratio=apply_pull_until_ratio,
                    repaint_decay_rate=repaint_decay_rate,
                    ilvr_lambda_max=ilvr_lambda_max,
                    ilvr_lambda_min=ilvr_lambda_min,
                    ilvr_alpha=ilvr_alpha,
                    ilvr_beta=ilvr_beta,
                    ilvr_lowpass_factor=ilvr_lowpass_factor,
                    ilvr_pull_until_t=ilvr_pull_until_t,
                    cfg_schedule=cfg_schedule,
                    cfg_min=cfg_min,
                    cfg_max=cfg_max,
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
                    freedom_target_stems=freedom_target_stems,
                    left_prompt_seconds=left_prompt_seconds,
                    right_prompt_seconds=right_prompt_seconds,
                )
            write_json(sample / "generation_config.json", meta)
            sample_dirs.append(sample)
    return sample_dirs
