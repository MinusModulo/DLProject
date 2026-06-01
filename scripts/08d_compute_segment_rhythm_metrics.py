from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from vocalbridge.audio_io import audio_stats, ensure_dir, read_audio, read_json, write_json
from vocalbridge.rhythm_metrics import _corr, _lowband_onset


def _sample_audio_path(sample_dir: Path) -> Path:
    path = sample_dir / "accompaniment.wav"
    if path.exists():
        return path
    for candidate in sorted((sample_dir / "edit").glob("generated_audio_*.wav")):
        return candidate
    raise FileNotFoundError(f"missing generated accompaniment under {sample_dir}")


def _candidate_meta(sample_dir: Path) -> dict:
    for parent in [sample_dir.parent, *sample_dir.parents]:
        path = parent / "metadata.json"
        if path.exists():
            return read_json(path, {})
    return {}


def _segment_corr(gen_audio, init_audio, sr: int, start: float, end: float, low_bins: int) -> dict:
    i0 = max(0, int(round(start * sr)))
    i1 = min(len(gen_audio), int(round(end * sr)))
    if i1 <= i0:
        return {
            "duration": 0.0,
            "lowband_energy_corr": 0.0,
            "lowband_onset_corr": 0.0,
            "rms": 0.0,
            "clipping_fraction": 0.0,
        }
    gen = gen_audio[i0:i1]
    init = init_audio[i0:i1] if init_audio is not None and len(init_audio) > i0 else np.zeros_like(gen)
    _, gen_energy, gen_onset = _lowband_onset(gen, sr, low_bins=low_bins)
    _, init_energy, init_onset = _lowband_onset(init, sr, low_bins=low_bins)
    stats = audio_stats(gen, sr)
    return {
        "duration": float((i1 - i0) / sr),
        "lowband_energy_corr": _corr(gen_energy, init_energy),
        "lowband_onset_corr": _corr(gen_onset, init_onset),
        "rms": float(stats["rms"]),
        "clipping_fraction": float(stats["clipping_fraction"]),
    }


def compute_segment_metrics(
    sample_dir: str | Path,
    out_dir: str | Path | None = None,
    left_prompt_seconds: float = 2.0,
    right_prompt_seconds: float = 2.0,
    b_start_window_seconds: float = 5.0,
    low_bins: int = 16,
) -> dict:
    sample_dir = Path(sample_dir)
    out_dir = ensure_dir(out_dir or sample_dir / "segment_rhythm_metrics")
    audio_path = _sample_audio_path(sample_dir)
    gen_audio, sr = read_audio(audio_path, target_sr=24000, mono=True)
    init_path = sample_dir / "edit" / "init_audio.wav"
    init_audio = None
    if init_path.exists():
        init_audio, _ = read_audio(init_path, target_sr=sr, mono=True)
    meta = _candidate_meta(sample_dir)
    a_duration = float(meta.get("A_phrase", {}).get("duration", len(gen_audio) / sr * 0.5))
    total_duration = len(gen_audio) / sr
    right_start = max(0.0, total_duration - float(right_prompt_seconds))
    segments = {
        "A_generated": (float(left_prompt_seconds), min(a_duration, right_start)),
        "B_start": (a_duration, min(a_duration + float(b_start_window_seconds), right_start)),
        "B_mid": (min(a_duration + float(b_start_window_seconds), right_start), right_start),
        "right_prompt": (right_start, total_duration),
    }
    result = {
        "sample_dir": str(sample_dir),
        "audio_path": str(audio_path),
        "init_audio": str(init_path) if init_path.exists() else None,
        "a_duration": a_duration,
        "total_duration": total_duration,
        "left_prompt_seconds": float(left_prompt_seconds),
        "right_prompt_seconds": float(right_prompt_seconds),
        "segments": {},
    }
    rows = []
    for name, (start, end) in segments.items():
        metrics = _segment_corr(gen_audio, init_audio, sr, start, end, low_bins)
        metrics.update({"segment": name, "start": float(start), "end": float(end)})
        result["segments"][name] = metrics
        rows.append(metrics)
    write_json(out_dir / "segment_metrics.json", result)
    csv_path = out_dir / "segment_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = ["segment", "start", "end", "duration", "lowband_energy_corr", "lowband_onset_corr", "rms", "clipping_fraction"]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sample-dir", required=True)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--left-prompt-seconds", type=float, default=2.0)
    p.add_argument("--right-prompt-seconds", type=float, default=2.0)
    p.add_argument("--b-start-window-seconds", type=float, default=5.0)
    p.add_argument("--low-bins", type=int, default=16)
    args = p.parse_args()
    result = compute_segment_metrics(
        args.sample_dir,
        args.out_dir,
        left_prompt_seconds=args.left_prompt_seconds,
        right_prompt_seconds=args.right_prompt_seconds,
        b_start_window_seconds=args.b_start_window_seconds,
        low_bins=args.low_bins,
    )
    print(result["segments"])


if __name__ == "__main__":
    main()
