from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..audio_io import audio_stats, read_audio


@dataclass
class AudioContext:
    audio: np.ndarray
    sr: int
    mono: np.ndarray
    duration: float
    env_times: np.ndarray
    env: np.ndarray
    active_thr: float
    high_env_thr: float
    low_env_thr: float
    beats: np.ndarray
    bpm: float


def rms_env(mono: np.ndarray, sr: int, frame_s: float = 0.06, hop_s: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    frame = max(1, int(round(sr * frame_s)))
    hop = max(1, int(round(sr * hop_s)))
    vals = []
    for i in range(0, len(mono), hop):
        seg = mono[i : i + frame]
        vals.append(float(np.sqrt(np.mean(seg**2))) if len(seg) else 0.0)
    env = np.asarray(vals, dtype=np.float32)
    if len(env) >= 7:
        env = np.convolve(env, np.ones(7, dtype=np.float32) / 7.0, mode="same")
    times = np.arange(len(env), dtype=np.float32) * hop_s
    return times, env


def env_at(ctx: AudioContext, t: float) -> float:
    if len(ctx.env) == 0:
        return 0.0
    return float(np.interp(float(t), ctx.env_times, ctx.env))


def segment_stats(ctx: AudioContext, start: float, end: float) -> dict[str, float]:
    start = max(0.0, float(start))
    end = min(ctx.duration, float(end))
    if end <= start:
        return {"rms": 0.0, "activity": 0.0, "duration": 0.0, "peak": 0.0}
    i0 = max(0, int(round(start * ctx.sr)))
    i1 = min(len(ctx.mono), int(round(end * ctx.sr)))
    seg = ctx.mono[i0:i1]
    if len(seg) == 0:
        return {"rms": 0.0, "activity": 0.0, "duration": 0.0, "peak": 0.0}
    rms = float(np.sqrt(np.mean(seg**2)))
    return {
        "rms": rms,
        "activity": float(np.mean(np.abs(seg) > ctx.active_thr)),
        "duration": float(end - start),
        "peak": float(np.max(np.abs(seg))),
    }


def nearest_distance(values: np.ndarray, t: float) -> float:
    if len(values) == 0:
        return 999.0
    return float(np.min(np.abs(values - float(t))))


def estimate_beats(mono: np.ndarray, sr: int, duration: float) -> tuple[np.ndarray, float]:
    try:
        import scipy.signal

        if not hasattr(scipy.signal, "hann"):
            scipy.signal.hann = scipy.signal.windows.hann
        import librosa

        y = mono.astype(np.float32)
        tempo, frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
        tempo_f = float(np.ravel(tempo)[0])
        times = librosa.frames_to_time(frames, sr=sr)
        if len(times) >= 4 and 40.0 <= tempo_f <= 240.0:
            return np.asarray(times, dtype=np.float32), tempo_f
    except Exception:
        pass
    bpm = 120.0
    return np.arange(0.0, duration, 60.0 / bpm, dtype=np.float32), bpm


def load_audio_context(path: str | Path) -> AudioContext:
    audio, sr = read_audio(path, mono=True)
    mono = audio[:, 0]
    duration = audio_stats(audio, sr)["duration"]
    env_times, env = rms_env(mono, sr)
    abs_mono = np.abs(mono)
    active_thr = max(0.004, float(np.percentile(abs_mono, 65)) if len(abs_mono) else 0.004)
    high_env_thr = max(0.006, float(np.percentile(env, 72)) if len(env) else 0.006)
    low_env_thr = max(0.002, float(np.percentile(env, 25)) if len(env) else 0.002)
    beats, bpm = estimate_beats(mono, sr, duration)
    return AudioContext(audio, sr, mono, duration, env_times, env, active_thr, high_env_thr, low_env_thr, beats, bpm)


def is_active_vocal(ctx: AudioContext, t: float) -> bool:
    return env_at(ctx, t) >= ctx.high_env_thr


def local_min_score(ctx: AudioContext, t: float, radius: float = 0.30) -> float:
    if len(ctx.env) == 0:
        return 0.0
    mask = (ctx.env_times >= t - radius) & (ctx.env_times <= t + radius)
    if not np.any(mask):
        return 0.0
    local = ctx.env[mask]
    val = env_at(ctx, t)
    denom = float(np.max(local) - np.min(local) + 1e-8)
    return float(np.clip((np.max(local) - val) / denom, 0.0, 1.0))


def compute_handcrafted_features(ctx: AudioContext, t: float, role: str) -> dict[str, float]:
    t = float(t)
    before_long = segment_stats(ctx, t - 8.0, t)
    after_long = segment_stats(ctx, t, t + 8.0)
    before_short = segment_stats(ctx, t - 0.5, t)
    after_short = segment_stats(ctx, t, t + 0.5)
    before_pause = segment_stats(ctx, t - 0.35, t)
    after_pause = segment_stats(ctx, t, t + 0.35)
    activity_at = env_at(ctx, t)
    beat_dist = nearest_distance(ctx.beats, t)
    beat_period = 60.0 / max(ctx.bpm, 1e-6)
    beat_phase = 0.0
    if len(ctx.beats):
        nearest_idx = int(np.argmin(np.abs(ctx.beats - t)))
        beat_phase = float((t - ctx.beats[nearest_idx]) / max(beat_period, 1e-6))
    is_a = 1.0 if role == "A_out" else 0.0
    is_b = 1.0 if role == "B_in" else 0.0
    # Directional heuristics are features, not hard-coded final scores.
    a_direction = before_long["activity"] - after_short["activity"]
    b_direction = after_long["activity"] - before_short["activity"]
    return {
        "role_A_out": is_a,
        "role_B_in": is_b,
        "time_norm": t / max(ctx.duration, 1e-6),
        "activity_at": activity_at,
        "active_vocal": float(activity_at >= ctx.high_env_thr),
        "local_min_score": local_min_score(ctx, t),
        "before8_activity": before_long["activity"],
        "after8_activity": after_long["activity"],
        "before05_activity": before_short["activity"],
        "after05_activity": after_short["activity"],
        "pause_before_activity": before_pause["activity"],
        "pause_after_activity": after_pause["activity"],
        "before8_rms": before_long["rms"],
        "after8_rms": after_long["rms"],
        "before05_rms": before_short["rms"],
        "after05_rms": after_short["rms"],
        "rms_drop_after": before_short["rms"] - after_short["rms"],
        "rms_rise_after": after_short["rms"] - before_short["rms"],
        "a_direction_score_raw": a_direction,
        "b_direction_score_raw": b_direction,
        "role_direction_score_raw": a_direction if role == "A_out" else b_direction,
        "distance_to_beat": beat_dist,
        "beat_closeness": max(0.0, 1.0 - beat_dist / max(beat_period * 0.5, 1e-6)),
        "beat_phase": beat_phase,
        "bpm_norm": ctx.bpm / 180.0,
        "near_start": float(t < 30.0),
        "near_end": float(t > ctx.duration - 30.0),
        "basic_pitch_available": 0.0,
        "inside_active_note": 0.0,
        "section_role_score": 0.0,
    }


def embedding_backend_status(backends: list[str]) -> dict[str, Any]:
    started = time.perf_counter()
    status: dict[str, Any] = {"requested": backends, "selected": "none", "available": {}, "elapsed_seconds": 0.0}
    for backend in backends:
        if backend == "none":
            status["available"]["none"] = True
            continue
        mod_name = "muq" if backend == "muq" else "MERT"
        ok = importlib.util.find_spec(mod_name) is not None
        status["available"][backend] = ok
        if ok and status["selected"] == "none":
            status["selected"] = backend
    status["elapsed_seconds"] = float(time.perf_counter() - started)
    if status["selected"] == "none":
        status["reason"] = "MERT/MuQ python packages are unavailable; using handcrafted-only features."
    else:
        status["reason"] = "Embedding package detected, but dataset4 check keeps embeddings disabled unless explicitly implemented."
    return status
