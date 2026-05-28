from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio_io import audio_stats, db_to_gain, ensure_dir, export_mp3, normalize_peak, pad_or_trim, read_audio, write_audio, write_json


def mix_pair(
    vocal_path: str | Path,
    accomp_path: str | Path,
    out_dir: str | Path,
    vocal_gain_db: float = 0.0,
    accomp_gain_db: float = -1.0,
    duck_strength: float = 0.0,
) -> dict:
    out_dir = ensure_dir(out_dir)
    vocal, sr = read_audio(vocal_path)
    accomp, _ = read_audio(accomp_path, target_sr=sr)
    length = max(len(vocal), len(accomp))
    vocal = pad_or_trim(vocal, length)
    accomp = pad_or_trim(accomp, length)
    if accomp.shape[1] != vocal.shape[1]:
        accomp = np.repeat(accomp.mean(axis=1, keepdims=True), vocal.shape[1], axis=1)
    env = np.clip(np.abs(vocal).mean(axis=1, keepdims=True) * 8.0, 0.0, 1.0)
    duck_gain = 1.0 - max(0.0, duck_strength) * env
    fixed_accomp = accomp * db_to_gain(accomp_gain_db) * duck_gain
    mixed = normalize_peak(vocal * db_to_gain(vocal_gain_db) + fixed_accomp, 0.98)
    wav = out_dir / "mixed.wav"
    write_audio(wav, mixed, sr)
    mp3_ok = export_mp3(wav, out_dir / "mixed_preview.mp3")
    qa = audio_stats(mixed, sr)
    qa["vocal_to_accomp_ratio"] = float((np.sqrt(np.mean((vocal * db_to_gain(vocal_gain_db)) ** 2)) + 1e-9) / (np.sqrt(np.mean(fixed_accomp**2)) + 1e-9))
    qa["mp3_preview"] = mp3_ok
    write_json(
        out_dir / "mix_config.json",
        {
            "vocal_gain_db": vocal_gain_db,
            "accomp_gain_db": accomp_gain_db,
            "duck_strength": duck_strength,
            "volume_policy": "fixed_gain_no_vocal_ducking",
        },
    )
    write_json(out_dir / "qa.json", qa)
    return qa


def mix_candidates(session_dir: str | Path) -> list[Path]:
    session_dir = Path(session_dir)
    outputs = []
    for sample in sorted((session_dir / "candidates").glob("cand_*/sample_*")):
        vocal = sample.parent / "stitched_vocal.wav"
        accomp = sample / "accompaniment.wav"
        if vocal.exists() and accomp.exists():
            mix_pair(vocal, accomp, sample)
            outputs.append(sample / "mixed.wav")
    return outputs
