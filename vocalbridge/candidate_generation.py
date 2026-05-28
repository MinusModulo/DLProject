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
                )
            write_json(sample / "generation_config.json", meta)
            sample_dirs.append(sample)
    return sample_dirs
