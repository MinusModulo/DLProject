from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio_io import audio_stats, db_to_gain, ensure_dir, export_mp3, normalize_peak, pad_or_trim, read_audio, write_audio, write_json


def _rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0


def endpoint_accomp_gain_db(
    target_left: np.ndarray,
    target_right: np.ndarray,
    source_left: np.ndarray,
    source_right: np.ndarray,
    window_seconds: float = 2.0,
) -> tuple[float, dict]:
    target_left_rms = _rms(target_left)
    target_right_rms = _rms(target_right)
    source_left_rms = _rms(source_left)
    source_right_rms = _rms(source_right)
    target_rms = float(np.mean([target_left_rms, target_right_rms]))
    source_rms = float(np.mean([source_left_rms, source_right_rms]))
    if target_rms <= 1e-6 or source_rms <= 1e-6:
        raise RuntimeError("Cannot auto-align accompaniment volume: endpoint RMS is too low.")
    raw_gain_db = float(20.0 * np.log10(target_rms / source_rms))
    gain_db = float(np.clip(raw_gain_db, -6.0, 6.0))
    return gain_db, {
        "mode": "endpoint_rms_auto",
        "window_seconds": window_seconds,
        "target_left_rms": target_left_rms,
        "target_right_rms": target_right_rms,
        "source_left_rms": source_left_rms,
        "source_right_rms": source_right_rms,
        "target_endpoint_rms": target_rms,
        "source_endpoint_rms": source_rms,
        "raw_gain_db": raw_gain_db,
        "applied_gain_db": gain_db,
        "gain_limit_db": 6.0,
    }


def mix_pair(
    vocal_path: str | Path,
    accomp_path: str | Path,
    out_dir: str | Path,
    vocal_gain_db: float = 0.0,
    accomp_gain_db: float = 0.0,
    duck_strength: float = 0.0,
    volume_alignment: dict | None = None,
) -> dict:
    out_dir = ensure_dir(out_dir)
    vocal, sr = read_audio(vocal_path)
    accomp, _ = read_audio(accomp_path, target_sr=sr)
    length = max(len(vocal), len(accomp))
    vocal = pad_or_trim(vocal, length)
    accomp = pad_or_trim(accomp, length)
    if accomp.shape[1] != vocal.shape[1]:
        accomp = np.repeat(accomp.mean(axis=1, keepdims=True), vocal.shape[1], axis=1)
    if volume_alignment is None:
        volume_alignment = {"mode": "fixed_gain", "applied_gain_db": float(accomp_gain_db)}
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
            "volume_policy": volume_alignment["mode"],
            "volume_alignment": volume_alignment,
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
