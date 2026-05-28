from __future__ import annotations

from pathlib import Path

from .anyaccomp_backend import generate_fallback_accompaniment
from .audio_io import write_json


def generate_jasco(vocal_path: str | Path, sample_dir: str | Path, model: str = "facebook/jasco-chords-drums-melody-400M", seed: int = 0) -> dict:
    sample_dir = Path(sample_dir)
    meta = generate_fallback_accompaniment(vocal_path, sample_dir / "accompaniment.wav", seed)
    meta.update({"requested_backend": "jasco", "model": model})
    (sample_dir / "prompt.txt").write_text("vocal-preserving pop bridge accompaniment\n", encoding="utf-8")
    write_json(sample_dir / "controls.json", {"model": model, "seed": seed, "fallback": True})
    return meta
