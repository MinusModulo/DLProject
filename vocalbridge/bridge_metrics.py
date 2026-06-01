from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .audio_io import audio_stats, ensure_dir, read_audio, read_json, write_json


def _mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 2:
        return audio.mean(axis=1)
    return audio.astype(np.float32)


def _frame_rms(audio: np.ndarray, sr: int, frame_s: float = 0.10, hop_s: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    y = _mono(audio)
    frame = max(1, int(round(frame_s * sr)))
    hop = max(1, int(round(hop_s * sr)))
    if len(y) < frame:
        rms = np.array([float(np.sqrt(np.mean(y**2))) if len(y) else 0.0], dtype=np.float32)
        return np.array([0.0], dtype=np.float32), rms
    starts = np.arange(0, len(y) - frame + 1, hop)
    vals = [float(np.sqrt(np.mean(y[i : i + frame] ** 2))) for i in starts]
    times = (starts + frame * 0.5) / sr
    return times.astype(np.float32), np.asarray(vals, dtype=np.float32)


def _onset_proxy(env: np.ndarray) -> np.ndarray:
    if len(env) <= 1:
        return np.zeros_like(env)
    diff = np.diff(env, prepend=env[0])
    return np.maximum(diff, 0.0).astype(np.float32)


def _norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    std = float(np.std(x))
    if std < 1e-8:
        return np.zeros_like(x)
    return (x - float(np.mean(x))) / std


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n <= 2:
        return 0.0
    a = np.asarray(a[:n], dtype=np.float32)
    b = np.asarray(b[:n], dtype=np.float32)
    if float(np.std(a)) < 1e-8 or float(np.std(b)) < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _edge_mel_distance_np(a: np.ndarray, b: np.ndarray, sr: int, edge_seconds: float = 2.0) -> dict[str, float]:
    n = min(len(a), len(b), int(round(edge_seconds * sr)))
    if n <= 0:
        return {"left": 0.0, "right": 0.0, "mean": 0.0}
    left = _mel_distance(_mono(a[:n]), _mono(b[:n]), sr)
    right = _mel_distance(_mono(a[-n:]), _mono(b[-n:]), sr)
    return {"left": left, "right": right, "mean": float((left + right) * 0.5)}


def _mel_distance(a: np.ndarray, b: np.ndarray, sr: int) -> float:
    n = min(len(a), len(b))
    if n <= 0:
        return 0.0
    a = a[:n]
    b = b[:n]
    try:
        import librosa

        ma = librosa.feature.melspectrogram(y=a, sr=sr, n_fft=1024, hop_length=256, n_mels=64, power=1.0)
        mb = librosa.feature.melspectrogram(y=b, sr=sr, n_fft=1024, hop_length=256, n_mels=64, power=1.0)
        ma = np.log1p(ma)
        mb = np.log1p(mb)
    except Exception:
        frame = 1024
        hop = 256
        if n < frame:
            return float(np.mean(np.abs(a - b)))
        starts = np.arange(0, n - frame + 1, hop)
        ma = np.stack([np.log1p(np.abs(np.fft.rfft(a[i : i + frame]))) for i in starts], axis=1)
        mb = np.stack([np.log1p(np.abs(np.fft.rfft(b[i : i + frame]))) for i in starts], axis=1)
    m = min(ma.shape[1], mb.shape[1])
    return float(np.mean(np.abs(ma[:, :m] - mb[:, :m]))) if m else 0.0


def _mel_band_curves(audio: np.ndarray, sr: int, n_mels: int = 64) -> dict[str, np.ndarray]:
    y = _mono(audio)
    hop = max(1, int(round(0.02 * sr)))
    try:
        import librosa

        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_fft=max(1024, int(round(0.08 * sr))),
            hop_length=hop,
            n_mels=n_mels,
            power=1.0,
        )
        times = librosa.frames_to_time(np.arange(mel.shape[1]), sr=sr, hop_length=hop)
        logmel = np.log1p(mel)
    except Exception:
        frame = max(1, int(round(0.08 * sr)))
        if len(y) < frame:
            spec = np.abs(np.fft.rfft(y)) if len(y) else np.zeros(1, dtype=np.float32)
            logmel = np.log1p(spec[:n_mels, None])
            times = np.array([0.0], dtype=np.float32)
        else:
            starts = np.arange(0, len(y) - frame + 1, hop)
            cols = []
            for i in starts:
                spec = np.abs(np.fft.rfft(y[i : i + frame]))
                if len(spec) < n_mels:
                    spec = np.pad(spec, (0, n_mels - len(spec)))
                cols.append(np.log1p(spec[:n_mels]))
            logmel = np.asarray(cols, dtype=np.float32).T
            times = (starts + frame * 0.5) / sr
    low_end = max(1, n_mels // 4)
    mid_start = low_end
    mid_end = max(mid_start + 1, n_mels // 2)
    full = logmel.mean(axis=0).astype(np.float32)
    low = logmel[:low_end].mean(axis=0).astype(np.float32)
    mid = logmel[mid_start:mid_end].mean(axis=0).astype(np.float32)
    return {
        "times": times.astype(np.float32),
        "full": full,
        "low": low,
        "mid": mid,
        "low_onset": _onset_proxy(low),
        "full_onset": _onset_proxy(full),
        "mel_mean": np.asarray([float(np.mean(logmel))], dtype=np.float32),
        "mel_std": np.asarray([float(np.std(logmel))], dtype=np.float32),
    }


def _curve_mse(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n <= 0:
        return 0.0
    aa = _norm(a[:n])
    bb = _norm(b[:n])
    return float(np.mean((aa - bb) ** 2))


def _rms_discontinuity(audio: np.ndarray, sr: int, boundary_seconds: list[float], window_s: float = 0.5) -> dict[str, float]:
    y = _mono(audio)
    out: dict[str, float] = {}
    win = int(round(window_s * sr))
    for idx, t in enumerate(boundary_seconds):
        center = int(round(t * sr))
        left = y[max(0, center - win) : center]
        right = y[center : min(len(y), center + win)]
        left_rms = float(np.sqrt(np.mean(left**2))) if len(left) else 0.0
        right_rms = float(np.sqrt(np.mean(right**2))) if len(right) else 0.0
        out[f"boundary_{idx}_left_rms"] = left_rms
        out[f"boundary_{idx}_right_rms"] = right_rms
        out[f"boundary_{idx}_rms_jump"] = float(abs(right_rms - left_rms))
    return out


def _prompt_boundaries(sample_dir: Path, total_duration: float) -> list[float]:
    edit_summary = read_json(sample_dir / "edit" / "edit_summary.json", {})
    prompt_split = edit_summary.get("prompt_split", {}) if isinstance(edit_summary, dict) else {}
    left = float(prompt_split.get("left_seconds", 0.0) or 0.0)
    right = float(prompt_split.get("right_seconds", 0.0) or 0.0)
    if left <= 0 or right <= 0:
        meta = read_json(sample_dir.parent / "metadata.json", {})
        layout = meta.get("prompt_layout", {}) if isinstance(meta, dict) else {}
        left = float(layout.get("left_prompt_seconds", left) or left)
        right = float(layout.get("right_prompt_seconds", right) or right)
    boundaries = []
    if 0 < left < total_duration:
        boundaries.append(left)
    if 0 < right < total_duration and total_duration - right > 0:
        boundaries.append(total_duration - right)
    return boundaries


def _composite_score(metrics: dict[str, Any]) -> float:
    qa = metrics.get("qa", {})
    edge = metrics.get("edge_mel_distance", {})
    health = metrics.get("audio_health", {})
    low_corr = float(metrics.get("energy", {}).get("lowband_corr", 0.0))
    full_corr = float(metrics.get("energy", {}).get("fullband_corr", metrics.get("energy_envelope_correlation", 0.0)))
    edge_jump = float(metrics.get("edge_smoothness", {}).get("mean_rms_jump", 0.0))
    edge_mel = float(edge.get("mean", 0.0))
    beat_error = float(metrics.get("beat_phase_error", {}).get("best_error", 0.0))
    rms = float(qa.get("rms", 0.0))
    silence_penalty = 1.0 if metrics.get("mostly_silence") else 0.0
    clipping_penalty = min(1.0, float(qa.get("clipping_fraction", 0.0)) * 100.0)
    drift_penalty = min(1.0, float(health.get("mel_stats_drift", 0.0)))
    rms_score = min(1.0, rms / 0.12) if rms > 0 else 0.0
    return float(
        0.35 * max(-1.0, min(1.0, full_corr))
        + 0.25 * max(-1.0, min(1.0, low_corr))
        + 0.15 * rms_score
        - 0.60 * edge_jump
        - 0.35 * edge_mel
        - 0.25 * beat_error
        - silence_penalty
        - clipping_penalty
        - 0.25 * drift_penalty
    )


def _beat_phase_error(onset: np.ndarray, times: np.ndarray, beat_times: list[float]) -> dict[str, float]:
    if len(onset) == 0 or len(beat_times) < 2:
        return {"downbeat_error": 0.0, "offbeat_error": 0.0, "best_error": 0.0, "best_phase": "none"}
    threshold = float(np.percentile(onset, 80))
    peaks = times[onset >= threshold]
    if len(peaks) == 0:
        return {"downbeat_error": 0.0, "offbeat_error": 0.0, "best_error": 0.0, "best_phase": "none"}
    beats = np.asarray(beat_times, dtype=np.float32)
    beat_period = float(np.median(np.diff(beats))) if len(beats) > 1 else 0.5
    offbeats = beats + beat_period * 0.5

    def mean_dist(grid: np.ndarray) -> float:
        vals = []
        for t in peaks:
            vals.append(float(np.min(np.abs(grid - t))))
        return float(np.mean(vals)) if vals else 0.0

    down = mean_dist(beats)
    off = mean_dist(offbeats)
    if off < down:
        return {"downbeat_error": down, "offbeat_error": off, "best_error": off, "best_phase": "offbeat"}
    return {"downbeat_error": down, "offbeat_error": off, "best_error": down, "best_phase": "downbeat"}


def _plot_curves(out_png: Path, curves: dict[str, tuple[np.ndarray, np.ndarray]], title: str) -> None:
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(9, 3))
        for label, (x, y) in curves.items():
            if len(x) and len(y):
                plt.plot(x[: len(y)], y, label=label, alpha=0.9)
        plt.title(title)
        plt.xlabel("seconds")
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(out_png)
        plt.close()
    except Exception:
        pass


def compute_bridge_metrics(
    sample_dir: str | Path,
    out_dir: str | Path | None = None,
    beat_times: list[float] | None = None,
) -> dict[str, Any]:
    sample_dir = Path(sample_dir)
    cand_dir = sample_dir.parent
    out_dir = ensure_dir(out_dir or sample_dir / "bridge_metrics")
    generated = sample_dir / "accompaniment.wav"
    init = sample_dir / "edit" / "init_audio.wav"
    vocal = cand_dir / "stitched_vocal.wav"
    if not generated.exists():
        generated = sample_dir / "edit" / "generated_audio_none.wav"
    if not generated.exists():
        raise FileNotFoundError(f"missing generated audio in {sample_dir}")

    gen_audio, sr = read_audio(generated, target_sr=24000, mono=True)
    metrics: dict[str, Any] = {
        "sample_dir": str(sample_dir),
        "generated_audio": str(generated),
        "qa": audio_stats(gen_audio, sr),
    }
    t_gen, e_gen = _frame_rms(gen_audio, sr)
    onset_gen = _onset_proxy(e_gen)
    gen_bands = _mel_band_curves(gen_audio, sr)
    metrics["generated_rms_mean"] = float(np.mean(e_gen)) if len(e_gen) else 0.0
    metrics["generated_rms_std"] = float(np.std(e_gen)) if len(e_gen) else 0.0
    metrics["mostly_silence"] = bool(metrics["qa"]["rms"] < 1e-4)
    metrics["audio_health"] = {
        "mel_mean": float(gen_bands["mel_mean"][0]),
        "mel_std": float(gen_bands["mel_std"][0]),
        "mel_stats_drift": 0.0,
    }

    curves = {"generated_energy": (t_gen, e_gen), "generated_onset": (t_gen, onset_gen)}

    if init.exists():
        init_audio, _ = read_audio(init, target_sr=sr, mono=True)
        _, e_init = _frame_rms(init_audio, sr)
        init_bands = _mel_band_curves(init_audio, sr)
        metrics["edge_mel_distance"] = _edge_mel_distance_np(gen_audio, init_audio, sr)
        metrics["energy_envelope_correlation"] = _corr(e_gen, e_init)
        metrics["energy"] = {
            "fullband_corr": _corr(gen_bands["full"], init_bands["full"]),
            "lowband_corr": _corr(gen_bands["low"], init_bands["low"]),
            "midband_corr": _corr(gen_bands["mid"], init_bands["mid"]),
            "fullband_mse": _curve_mse(gen_bands["full"], init_bands["full"]),
            "lowband_mse": _curve_mse(gen_bands["low"], init_bands["low"]),
            "midband_mse": _curve_mse(gen_bands["mid"], init_bands["mid"]),
            "lowband_onset_corr": _corr(gen_bands["low_onset"], init_bands["low_onset"]),
            "fullband_onset_corr": _corr(gen_bands["full_onset"], init_bands["full_onset"]),
        }
        init_mean = float(init_bands["mel_mean"][0])
        init_std = float(init_bands["mel_std"][0])
        metrics["audio_health"]["init_mel_mean"] = init_mean
        metrics["audio_health"]["init_mel_std"] = init_std
        metrics["audio_health"]["mel_stats_drift"] = float(
            abs(metrics["audio_health"]["mel_mean"] - init_mean) / (abs(init_mean) + 1e-6)
            + abs(metrics["audio_health"]["mel_std"] - init_std) / (abs(init_std) + 1e-6)
        )
        curves["init_energy"] = (t_gen[: len(e_init)], e_init)
        curves["generated_lowband_energy"] = (gen_bands["times"], gen_bands["low"])
        curves["init_lowband_energy"] = (init_bands["times"], init_bands["low"])
    else:
        metrics["edge_mel_distance"] = {"left": 0.0, "right": 0.0, "mean": 0.0}
        metrics["energy_envelope_correlation"] = 0.0
        metrics["energy"] = {
            "fullband_corr": 0.0,
            "lowband_corr": 0.0,
            "midband_corr": 0.0,
            "fullband_mse": 0.0,
            "lowband_mse": 0.0,
            "midband_mse": 0.0,
            "lowband_onset_corr": 0.0,
            "fullband_onset_corr": 0.0,
        }

    if vocal.exists():
        vocal_audio, _ = read_audio(vocal, target_sr=sr, mono=True)
        _, e_vocal = _frame_rms(vocal_audio, sr)
        metrics["vocal_accomp_onset_correlation"] = _corr(onset_gen, _onset_proxy(e_vocal))
        curves["vocal_energy"] = (t_gen[: len(e_vocal)], e_vocal)
        duration = len(vocal_audio) / sr
        boundaries = _prompt_boundaries(sample_dir, duration)
        if not boundaries:
            boundaries = [duration * 0.5]
        metrics["rms_discontinuity"] = _rms_discontinuity(gen_audio, sr, boundaries)
        jumps = [v for k, v in metrics["rms_discontinuity"].items() if k.endswith("_rms_jump")]
        metrics["edge_smoothness"] = {
            "boundaries_seconds": boundaries,
            "mean_rms_jump": float(np.mean(jumps)) if jumps else 0.0,
            "max_rms_jump": float(np.max(jumps)) if jumps else 0.0,
        }
    else:
        metrics["vocal_accomp_onset_correlation"] = 0.0
        metrics["rms_discontinuity"] = {}
        metrics["edge_smoothness"] = {"boundaries_seconds": [], "mean_rms_jump": 0.0, "max_rms_jump": 0.0}

    metrics["beat_phase_error"] = _beat_phase_error(onset_gen, t_gen, beat_times or [])
    metrics["composite_score"] = _composite_score(metrics)
    write_json(out_dir / "metrics.json", metrics)
    _plot_curves(out_dir / "energy.png", {k: v for k, v in curves.items() if "energy" in k}, "Bridge energy envelopes")
    _plot_curves(
        out_dir / "lowband_energy.png",
        {k: v for k, v in curves.items() if "lowband_energy" in k},
        "Bridge lowband energy envelopes",
    )
    _plot_curves(out_dir / "onset.png", {"generated_onset": (t_gen, onset_gen)}, "Generated onset proxy")
    return metrics


def compute_session_bridge_metrics(session_dir: str | Path, out_dir: str | Path | None = None) -> list[dict[str, Any]]:
    session_dir = Path(session_dir)
    out_dir = ensure_dir(out_dir or session_dir / "bridge_metrics")
    beat_times = []
    beat_json = session_dir / "beat" / "A_beats.json"
    if beat_json.exists():
        import json

        beat_times = [float(t) for t in json.loads(beat_json.read_text(encoding="utf-8")).get("beat_times", [])]
    rows = []
    for sample in sorted((session_dir / "candidates").glob("cand_*/sample*")):
        if not sample.is_dir():
            continue
        sample_out = ensure_dir(out_dir / f"{sample.parent.name}_{sample.name}")
        try:
            row = compute_bridge_metrics(sample, sample_out, beat_times=beat_times)
            row["metrics_dir"] = str(sample_out)
            rows.append(row)
        except Exception as exc:
            rows.append({"sample_dir": str(sample), "status": "failed", "reason": str(exc)})
    csv_path = out_dir / "metrics.csv"
    flat_rows = []
    for row in rows:
        flat_rows.append(
            {
                "sample_dir": row.get("sample_dir", ""),
                "status": row.get("status", "ok"),
                "rms": row.get("qa", {}).get("rms", 0.0),
                "clipping_fraction": row.get("qa", {}).get("clipping_fraction", 0.0),
                "mostly_silence": row.get("mostly_silence", False),
                "edge_mel_mean": row.get("edge_mel_distance", {}).get("mean", 0.0),
                "energy_corr": row.get("energy_envelope_correlation", 0.0),
                "fullband_energy_corr": row.get("energy", {}).get("fullband_corr", 0.0),
                "lowband_energy_corr": row.get("energy", {}).get("lowband_corr", 0.0),
                "lowband_onset_corr": row.get("energy", {}).get("lowband_onset_corr", 0.0),
                "energy_mse": row.get("energy", {}).get("fullband_mse", 0.0),
                "lowband_energy_mse": row.get("energy", {}).get("lowband_mse", 0.0),
                "edge_rms_jump": row.get("edge_smoothness", {}).get("mean_rms_jump", 0.0),
                "mel_stats_drift": row.get("audio_health", {}).get("mel_stats_drift", 0.0),
                "onset_corr": row.get("vocal_accomp_onset_correlation", 0.0),
                "beat_best_error": row.get("beat_phase_error", {}).get("best_error", 0.0),
                "beat_best_phase": row.get("beat_phase_error", {}).get("best_phase", "none"),
                "composite_score": row.get("composite_score", 0.0),
                "metrics_dir": row.get("metrics_dir", ""),
                "reason": row.get("reason", ""),
            }
        )
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(flat_rows[0].keys()) if flat_rows else ["sample_dir"])
        writer.writeheader()
        writer.writerows(flat_rows)
    write_json(out_dir / "metrics_summary.json", {"rows": rows, "csv": str(csv_path)})
    return rows
