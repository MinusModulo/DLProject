from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .audio_io import audio_stats, ensure_dir, read_audio, read_json, write_json


def _mono(audio: np.ndarray) -> np.ndarray:
    return audio.mean(axis=1) if audio.ndim == 2 else audio.astype(np.float32)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n <= 2:
        return 0.0
    aa = np.asarray(a[:n], dtype=np.float32)
    bb = np.asarray(b[:n], dtype=np.float32)
    if float(np.std(aa)) < 1e-8 or float(np.std(bb)) < 1e-8:
        return 0.0
    return float(np.corrcoef(aa, bb)[0, 1])


def _norm_curve(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    std = float(np.std(x))
    if std < 1e-8:
        return np.zeros_like(x)
    return (x - float(np.mean(x))) / std


def _lowband_onset(audio: np.ndarray, sr: int, n_mels: int = 64, low_bins: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = _mono(audio)
    try:
        import librosa

        hop = max(1, int(round(0.02 * sr)))
        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_fft=max(1024, int(round(0.08 * sr))),
            hop_length=hop,
            n_mels=n_mels,
            power=1.0,
        )
        energy = np.log1p(mel[: max(1, min(low_bins, mel.shape[0]))]).mean(axis=0)
        times = librosa.frames_to_time(np.arange(len(energy)), sr=sr, hop_length=hop)
    except Exception:
        frame = max(1, int(round(0.08 * sr)))
        hop = max(1, int(round(0.02 * sr)))
        if len(y) < frame:
            energy = np.array([float(np.mean(np.abs(y))) if len(y) else 0.0], dtype=np.float32)
            times = np.array([0.0], dtype=np.float32)
        else:
            starts = np.arange(0, len(y) - frame + 1, hop)
            bands = []
            for i in starts:
                spec = np.abs(np.fft.rfft(y[i : i + frame]))
                bands.append(float(np.log1p(spec[: max(1, min(low_bins, len(spec)))]).mean()))
            energy = np.asarray(bands, dtype=np.float32)
            times = (starts + frame * 0.5) / sr
    onset = np.maximum(np.diff(energy, prepend=energy[0]), 0.0).astype(np.float32)
    return times.astype(np.float32), energy.astype(np.float32), onset


def rhythm_target_curve_np(
    times: np.ndarray,
    bpm: float,
    pattern: str = "0,1,2,3",
    bar_offset_seconds: float = 0.0,
    width_seconds: float = 0.03,
) -> np.ndarray:
    beat_seconds = 60.0 / max(float(bpm), 1e-6)
    bar_seconds = beat_seconds * 4.0
    pulses: list[float] = []
    for item in str(pattern).split(","):
        item = item.strip()
        if not item:
            continue
        try:
            pulses.append(float(item))
        except ValueError:
            continue
    if not pulses:
        pulses = [0.0, 1.0, 2.0, 3.0]
    target = np.zeros_like(times, dtype=np.float32)
    start = float(bar_offset_seconds)
    end = float(times[-1]) if len(times) else 0.0
    while start > 0:
        start -= bar_seconds
    sigma = max(float(width_seconds), 1e-3)
    while start <= end + bar_seconds:
        for pulse in pulses:
            t0 = start + pulse * beat_seconds
            target += np.exp(-0.5 * ((times - t0) / sigma) ** 2).astype(np.float32)
        start += bar_seconds
    return target


def _peak_error_seconds(onset: np.ndarray, times: np.ndarray, target: np.ndarray) -> float:
    if len(onset) <= 2 or len(target) <= 2:
        return 0.0
    threshold = float(np.percentile(target, 90))
    target_peaks = times[target >= threshold]
    if len(target_peaks) == 0:
        return 0.0
    onset_threshold = float(np.percentile(onset, 85))
    onset_peaks = times[onset >= onset_threshold]
    if len(onset_peaks) == 0:
        return float(np.mean(np.minimum(np.abs(target_peaks - times[0]), np.abs(target_peaks - times[-1]))))
    return float(np.mean([np.min(np.abs(onset_peaks - t)) for t in target_peaks]))


def _plot_aside(out_png: Path, times: np.ndarray, generated: np.ndarray, init: np.ndarray, target: np.ndarray, title: str) -> None:
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 4))
        plt.plot(times[: len(generated)], _norm_curve(generated), label="generated low-band onset", alpha=0.9)
        if len(init):
            plt.plot(times[: len(init)], _norm_curve(init), label="init low-band onset", alpha=0.7)
        plt.plot(times[: len(target)], _norm_curve(target), label="rhythm target", alpha=0.8)
        plt.xlabel("A-side generated-middle seconds")
        plt.title(title)
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(out_png)
        plt.close()
    except Exception:
        pass


def _sample_audio_path(sample_dir: Path) -> Path:
    path = sample_dir / "accompaniment.wav"
    if path.exists():
        return path
    edit = sample_dir / "edit"
    for candidate in sorted(edit.glob("generated_audio_*.wav")):
        return candidate
    raise FileNotFoundError(f"missing generated accompaniment under {sample_dir}")


def _candidate_a_duration(sample_dir: Path, fallback_total: float) -> float:
    meta = read_json(sample_dir.parent / "metadata.json", {})
    a = meta.get("A_phrase", {}) if isinstance(meta, dict) else {}
    start = float(a.get("start", 0.0))
    end = float(a.get("end", 0.0))
    if end > start:
        return end - start
    return fallback_total * 0.5


def compute_aside_rhythm_metrics(
    sample_dir: str | Path,
    out_dir: str | Path | None = None,
    prompt_seconds: float = 2.0,
    bpm: float = 120.0,
    rhythm_pattern: str = "0,1,2,3",
    bar_offset_seconds: float = 0.0,
    low_bins: int = 16,
) -> dict[str, Any]:
    sample_dir = Path(sample_dir)
    out_dir = ensure_dir(out_dir or sample_dir / "aside_rhythm_metrics")
    audio_path = _sample_audio_path(sample_dir)
    gen_audio, sr = read_audio(audio_path, target_sr=24000, mono=True)
    total_duration = len(gen_audio) / sr
    a_duration = _candidate_a_duration(sample_dir, total_duration)
    start = max(0.0, float(prompt_seconds))
    end = min(float(a_duration), total_duration - max(0.0, float(prompt_seconds)))
    if end <= start:
        end = min(total_duration, start + max(0.5, total_duration * 0.5 - start))
    i0 = int(round(start * sr))
    i1 = int(round(end * sr))
    gen_side = gen_audio[i0:i1]
    times, gen_energy, gen_onset = _lowband_onset(gen_side, sr, low_bins=low_bins)

    init_onset = np.zeros_like(gen_onset)
    init_energy = np.zeros_like(gen_energy)
    init_path = sample_dir / "edit" / "init_audio.wav"
    if init_path.exists():
        init_audio, _ = read_audio(init_path, target_sr=sr, mono=True)
        init_side = init_audio[i0:i1]
        _, init_energy_raw, init_onset_raw = _lowband_onset(init_side, sr, low_bins=low_bins)
        n = min(len(gen_onset), len(init_onset_raw))
        init_onset[:n] = init_onset_raw[:n]
        init_energy[: min(len(init_energy), len(init_energy_raw))] = init_energy_raw[: min(len(init_energy), len(init_energy_raw))]

    target = rhythm_target_curve_np(times, bpm=bpm, pattern=rhythm_pattern, bar_offset_seconds=bar_offset_seconds)
    metrics = {
        "sample_dir": str(sample_dir),
        "generated_audio": str(audio_path),
        "prompt_seconds": float(prompt_seconds),
        "a_side_window": {"start": float(start), "end": float(end), "duration": float(max(0.0, end - start))},
        "bpm": float(bpm),
        "rhythm_pattern": rhythm_pattern,
        "bar_offset_seconds": float(bar_offset_seconds),
        "qa": audio_stats(gen_audio, sr),
        "aside_lowband_onset_corr": _corr(gen_onset, init_onset),
        "aside_lowband_energy_corr": _corr(gen_energy, init_energy),
        "aside_rhythm_target_corr": _corr(gen_onset, target),
        "aside_peak_mean_abs_error_seconds": _peak_error_seconds(gen_onset, times, target),
    }
    write_json(out_dir / "metrics.json", metrics)
    np.save(out_dir / "generated_lowband_onset.npy", gen_onset)
    np.save(out_dir / "init_lowband_onset.npy", init_onset)
    np.save(out_dir / "rhythm_target_curve.npy", target)
    _plot_aside(out_dir / "generated_vs_target_lowband_onset.png", times, gen_onset, init_onset, target, sample_dir.name)
    return metrics


def compute_aside_rhythm_metrics_batch(
    sample_dirs: list[str | Path],
    out_dir: str | Path,
    prompt_seconds: float = 2.0,
    bpm: float = 120.0,
    rhythm_pattern: str = "0,1,2,3",
    bar_offset_seconds: float = 0.0,
    low_bins: int = 16,
) -> list[dict[str, Any]]:
    out_dir = ensure_dir(out_dir)
    rows = []
    for sample in sample_dirs:
        sample = Path(sample)
        label = sample.name
        sample_out = ensure_dir(out_dir / label)
        try:
            row = compute_aside_rhythm_metrics(
                sample,
                sample_out,
                prompt_seconds=prompt_seconds,
                bpm=bpm,
                rhythm_pattern=rhythm_pattern,
                bar_offset_seconds=bar_offset_seconds,
                low_bins=low_bins,
            )
            row["status"] = "ok"
            row["metrics_dir"] = str(sample_out)
        except Exception as exc:
            row = {"sample_dir": str(sample), "status": "failed", "reason": str(exc), "metrics_dir": str(sample_out)}
        rows.append(row)
    csv_path = out_dir / "metrics.csv"
    flat_rows = []
    for row in rows:
        flat_rows.append(
            {
                "sample_dir": row.get("sample_dir", ""),
                "status": row.get("status", ""),
                "aside_lowband_onset_corr": row.get("aside_lowband_onset_corr", 0.0),
                "aside_rhythm_target_corr": row.get("aside_rhythm_target_corr", 0.0),
                "aside_peak_mean_abs_error_seconds": row.get("aside_peak_mean_abs_error_seconds", 0.0),
                "aside_lowband_energy_corr": row.get("aside_lowband_energy_corr", 0.0),
                "rms": row.get("qa", {}).get("rms", 0.0),
                "clipping_fraction": row.get("qa", {}).get("clipping_fraction", 0.0),
                "mostly_silence": bool(row.get("qa", {}).get("rms", 0.0) < 1e-4),
                "metrics_dir": row.get("metrics_dir", ""),
                "reason": row.get("reason", ""),
            }
        )
    if flat_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(flat_rows[0].keys()))
            writer.writeheader()
            writer.writerows(flat_rows)
    write_json(out_dir / "metrics_summary.json", {"rows": rows, "csv": str(csv_path)})
    return rows
