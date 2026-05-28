from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from .audio_io import audio_stats, db_to_gain, ensure_dir, normalize_peak, read_audio, write_audio, write_json


VERSION_NAMES = ("raw", "highpass", "gate", "mild_denoise", "selected")


def _mono(audio: np.ndarray) -> np.ndarray:
    return audio.mean(axis=1) if audio.ndim == 2 else audio


def _moving_average(values: np.ndarray, size: int) -> np.ndarray:
    size = max(1, int(size))
    if size <= 1 or len(values) == 0:
        return values.astype(np.float32)
    kernel = np.ones(size, dtype=np.float32) / size
    return np.convolve(values, kernel, mode="same").astype(np.float32)


def _activity_envelope(audio: np.ndarray, sr: int, frame_s: float = 0.04, hop_s: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    mono = _mono(audio)
    frame = max(1, int(round(frame_s * sr)))
    hop = max(1, int(round(hop_s * sr)))
    if len(mono) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    rms = []
    centers = []
    for start in range(0, len(mono), hop):
        seg = mono[start : min(len(mono), start + frame)]
        if len(seg) == 0:
            continue
        rms.append(float(np.sqrt(np.mean(seg**2))))
        centers.append((start + len(seg) * 0.5) / sr)
    env = _moving_average(np.asarray(rms, dtype=np.float32), max(3, int(round(0.16 / hop_s))))
    return np.asarray(centers, dtype=np.float32), env


def _masks_from_envelope(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    _, env = _activity_envelope(audio, sr)
    mono = _mono(audio)
    if len(env) == 0 or len(mono) == 0:
        empty = np.zeros(len(mono), dtype=bool)
        return empty, empty, np.zeros(len(mono), dtype=np.float32), {"activity_low": 0.0, "activity_high": 0.0}
    low = float(np.percentile(env, 30))
    high = float(np.percentile(env, 70))
    floor = max(1e-5, float(np.median(env)) * 0.25)
    silent_thr = max(floor, low)
    vocal_thr = max(silent_thr * 1.8, high)
    frame_idx = np.linspace(0, len(env) - 1, len(mono), dtype=np.float32)
    sample_env = np.interp(frame_idx, np.arange(len(env), dtype=np.float32), env).astype(np.float32)
    silent = sample_env <= silent_thr
    vocal = sample_env >= vocal_thr
    if np.mean(silent) < 0.05:
        silent = sample_env <= float(np.percentile(sample_env, 15))
    if np.mean(vocal) < 0.05:
        vocal = sample_env >= float(np.percentile(sample_env, 85))
    return silent, vocal, sample_env, {"activity_low": silent_thr, "activity_high": vocal_thr}


def _band_ratio(audio: np.ndarray, sr: int, lo: float | None = None, hi: float | None = None) -> float:
    mono = _mono(audio)
    if len(mono) < 4:
        return 0.0
    n = min(len(mono), int(sr * 20.0))
    mono = mono[:n]
    window = np.hanning(len(mono)).astype(np.float32)
    spec = np.abs(np.fft.rfft(mono * window)) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
    total = float(np.sum(spec) + 1e-12)
    mask = np.ones_like(freqs, dtype=bool)
    if lo is not None:
        mask &= freqs >= lo
    if hi is not None:
        mask &= freqs <= hi
    return float(np.sum(spec[mask]) / total)


def _cleanup_metrics(audio: np.ndarray, sr: int) -> dict:
    silent, vocal, _, thresholds = _masks_from_envelope(audio, sr)
    mono = _mono(audio)
    silent_rms = float(np.sqrt(np.mean(mono[silent] ** 2))) if np.any(silent) else 0.0
    vocal_rms = float(np.sqrt(np.mean(mono[vocal] ** 2))) if np.any(vocal) else float(np.sqrt(np.mean(mono**2))) if len(mono) else 0.0
    stats = audio_stats(audio, sr)
    stats.update(
        {
            "silent_region_rms": silent_rms,
            "vocal_region_rms": vocal_rms,
            "silent_to_vocal_ratio": float(silent_rms / (vocal_rms + 1e-9)),
            "low_freq_leakage_ratio": _band_ratio(audio, sr, hi=120.0),
            "high_freq_artifact_ratio": _band_ratio(audio, sr, lo=9000.0),
            **thresholds,
        }
    )
    return stats


def _highpass(audio: np.ndarray, sr: int, cutoff: float) -> tuple[np.ndarray, str]:
    try:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(3, cutoff / (sr * 0.5), btype="highpass", output="sos")
        return sosfiltfilt(sos, audio, axis=0).astype(np.float32), "scipy_butter_sosfiltfilt"
    except Exception:
        win = max(3, int(round(sr / max(cutoff, 1.0))))
        low = np.vstack([_moving_average(audio[:, c], win) for c in range(audio.shape[1])]).T
        return (audio - low).astype(np.float32), "moving_average_subtraction"


def _soft_gate(audio: np.ndarray, sr: int, reduction_db: float) -> np.ndarray:
    _, _, env, thresholds = _masks_from_envelope(audio, sr)
    if len(env) == 0:
        return audio.astype(np.float32)
    low = thresholds["activity_low"]
    high = max(thresholds["activity_high"], low + 1e-6)
    amount = np.clip((env - low) / (high - low), 0.0, 1.0)
    amount = _moving_average(amount, max(3, int(round(0.08 * sr))))
    min_gain = db_to_gain(-abs(reduction_db))
    gain = min_gain + (1.0 - min_gain) * amount
    return (audio * gain[:, None]).astype(np.float32)


def _spectral_denoise(audio: np.ndarray, sr: int) -> tuple[np.ndarray, str]:
    silent, _, _, _ = _masks_from_envelope(audio, sr)
    mono = _mono(audio)
    if len(mono) < 2048 or np.mean(silent) < 0.03:
        return audio.astype(np.float32), "skipped_no_reliable_silent_region"
    try:
        from scipy.signal import istft, stft

        out = []
        for channel in range(audio.shape[1]):
            x = audio[:, channel]
            noise = x[silent]
            if len(noise) < 2048:
                out.append(x)
                continue
            _, _, zn = stft(noise, fs=sr, nperseg=1024, noverlap=768, boundary=None)
            noise_mag = np.percentile(np.abs(zn), 60, axis=1, keepdims=True)
            _, _, z = stft(x, fs=sr, nperseg=1024, noverlap=768)
            mag = np.abs(z)
            phase = np.exp(1j * np.angle(z))
            reduced = np.maximum(mag - 0.45 * noise_mag, mag * 0.70)
            _, y = istft(reduced * phase, fs=sr, nperseg=1024, noverlap=768)
            if len(y) < len(x):
                y = np.pad(y, (0, len(x) - len(y)))
            out.append(y[: len(x)])
        return np.stack(out, axis=1).astype(np.float32), "scipy_stft_spectral_subtraction"
    except Exception:
        return audio.astype(np.float32), "skipped_scipy_unavailable"


def _should_use_denoise(gated_metrics: dict, denoise_metrics: dict) -> bool:
    if denoise_metrics["clipping_fraction"] > 0.0:
        return False
    vocal_loss = denoise_metrics["vocal_region_rms"] / (gated_metrics["vocal_region_rms"] + 1e-9)
    artifact_growth = denoise_metrics["high_freq_artifact_ratio"] / (gated_metrics["high_freq_artifact_ratio"] + 1e-9)
    silent_ratio_improved = denoise_metrics["silent_to_vocal_ratio"] <= gated_metrics["silent_to_vocal_ratio"] * 0.98
    silent_rms_improved = denoise_metrics["silent_region_rms"] <= gated_metrics["silent_region_rms"] * 0.98
    return vocal_loss >= 0.88 and artifact_growth <= 1.25 and (silent_ratio_improved or silent_rms_improved)


def _write_debug_plots(output_dir: Path, raw: np.ndarray, selected: np.ndarray, sr: int) -> dict:
    status = {"enabled": False, "error": ""}
    try:
        import matplotlib.pyplot as plt

        status["enabled"] = True
        raw_mono = _mono(raw)
        selected_mono = _mono(selected)
        step = max(1, len(raw_mono) // 20000)
        t = np.arange(0, len(raw_mono), step) / sr
        plt.figure(figsize=(10, 3))
        plt.plot(t, raw_mono[::step], linewidth=0.5, label="raw", alpha=0.7)
        plt.plot(t, selected_mono[::step], linewidth=0.5, label="selected", alpha=0.7)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "waveform.png")
        plt.close()

        centers, env = _activity_envelope(selected, sr)
        plt.figure(figsize=(10, 3))
        plt.plot(centers, env, linewidth=0.8)
        plt.tight_layout()
        plt.savefig(output_dir / "activity_envelope.png")
        plt.close()

        plt.figure(figsize=(10, 4))
        plt.subplot(2, 1, 1)
        plt.specgram(raw_mono, Fs=sr, NFFT=1024, noverlap=768)
        plt.ylabel("raw")
        plt.subplot(2, 1, 2)
        plt.specgram(selected_mono, Fs=sr, NFFT=1024, noverlap=768)
        plt.ylabel("selected")
        plt.tight_layout()
        plt.savefig(output_dir / "spectrogram_before_after.png")
        plt.close()
    except Exception as exc:
        status["error"] = str(exc)
    return status


def cleanup_vocal(
    vocal_path: str | Path,
    output_dir: str | Path,
    highpass_hz: float = 90.0,
    gate_reduction_db: float = 18.0,
    denoise_mode: str = "auto",
) -> dict:
    output_dir = ensure_dir(output_dir)
    vocal_path = Path(vocal_path)
    audio, sr = read_audio(vocal_path)
    raw = audio.astype(np.float32)
    highpass, highpass_backend = _highpass(raw, sr, highpass_hz)
    gate = _soft_gate(highpass, sr, gate_reduction_db)
    gate = normalize_peak(gate, 0.89)

    raw_metrics = _cleanup_metrics(raw, sr)
    highpass_metrics = _cleanup_metrics(highpass, sr)
    gate_metrics = _cleanup_metrics(gate, sr)

    denoise_mode = denoise_mode.lower()
    should_try_denoise = denoise_mode == "on" or (
        denoise_mode == "auto" and gate_metrics["silent_to_vocal_ratio"] > 0.12
    )
    if should_try_denoise:
        mild_denoise, denoise_backend = _spectral_denoise(gate, sr)
        mild_denoise = normalize_peak(mild_denoise, 0.89)
    else:
        mild_denoise = gate.copy()
        denoise_backend = "skipped_by_mode_or_low_noise"
    denoise_metrics = _cleanup_metrics(mild_denoise, sr)

    if denoise_mode == "on":
        selected_name = "mild_denoise"
    elif denoise_mode == "off":
        selected_name = "gate"
    else:
        selected_name = "mild_denoise" if _should_use_denoise(gate_metrics, denoise_metrics) else "gate"
    selected = mild_denoise if selected_name == "mild_denoise" else gate
    selected = normalize_peak(selected, 0.89)
    selected_metrics = _cleanup_metrics(selected, sr)

    versions = {
        "raw": raw,
        "highpass": highpass,
        "gate": gate,
        "mild_denoise": mild_denoise,
        "selected": selected,
    }
    paths = {}
    for name, data in versions.items():
        path = output_dir / f"{name}.wav"
        write_audio(path, data, sr)
        paths[name] = str(path)

    plot_status = _write_debug_plots(output_dir, raw, selected, sr)
    metrics = {
        "raw": raw_metrics,
        "highpass": highpass_metrics,
        "gate": gate_metrics,
        "mild_denoise": denoise_metrics,
        "selected": selected_metrics,
    }
    payload = {
        **paths,
        "input": str(vocal_path),
        "sample_rate": sr,
        "selected_version": selected_name,
        "processing": {
            "highpass_hz": highpass_hz,
            "highpass_backend": highpass_backend,
            "gate_reduction_db": gate_reduction_db,
            "denoise_mode": denoise_mode,
            "denoise_backend": denoise_backend,
            "peak_normalize_target": 0.89,
        },
        "qa": metrics,
        "plot_status": plot_status,
    }
    write_json(output_dir / "metadata.json", payload)
    return payload


def cleanup_session_vocals(
    session_dir: str | Path,
    highpass_hz: float = 90.0,
    gate_reduction_db: float = 18.0,
    denoise_mode: str = "auto",
) -> dict:
    session_dir = Path(session_dir)
    cleanup_root = ensure_dir(session_dir / "cleanup")
    report = {"status": "ok", "songs": {}}
    failures = []
    for song in ("A", "B"):
        source = session_dir / "separation" / song / "vocals.wav"
        out = cleanup_root / song
        if not source.exists():
            failure = {"status": "failed", "reason": "missing_input_vocals", "input": str(source)}
            ensure_dir(out)
            write_json(out / "metadata.json", failure)
            report["songs"][song] = failure
            failures.append(song)
            continue
        report["songs"][song] = cleanup_vocal(
            source,
            out,
            highpass_hz=highpass_hz,
            gate_reduction_db=gate_reduction_db,
            denoise_mode=denoise_mode,
        )
    if failures:
        report["status"] = "failed"
        report["failed_songs"] = failures
    write_json(cleanup_root / "qa_vocal_cleanup.json", report)
    return report


def cleaned_vocal_path(session_dir: str | Path, song: str) -> Path:
    session_dir = Path(session_dir)
    cleaned = session_dir / "cleanup" / song / "selected.wav"
    if cleaned.exists():
        return cleaned
    return session_dir / "separation" / song / "vocals.wav"


def copy_selected_to(path: str | Path, destination: str | Path) -> None:
    path = Path(path)
    destination = Path(destination)
    ensure_dir(destination.parent)
    shutil.copy2(path, destination)
