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
                    left_prompt_seconds=left_prompt_seconds,
                    right_prompt_seconds=right_prompt_seconds,
                )
            write_json(sample / "generation_config.json", meta)
            sample_dirs.append(sample)
    return sample_dirs
