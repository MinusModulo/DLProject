from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio_io import cut_audio, ensure_dir, normalize_peak, read_audio, read_json, write_audio, write_json


def _beat_times(session_dir: Path, song: str) -> list[float]:
    payload = read_json(session_dir / "beat" / f"{song}_beats.json", {})
    return [float(t) for t in payload.get("beat_times", [])]


def _nearest_beat(beats: list[float], target: float) -> float:
    if not beats:
        return float(target)
    arr = np.asarray(beats, dtype=np.float32)
    return float(arr[int(np.argmin(np.abs(arr - target)))])


def _read_drums(session_dir: Path, song: str, target_sr: int) -> tuple[np.ndarray, int]:
    path = session_dir / "separation" / song / "drums.wav"
    if not path.exists():
        raise FileNotFoundError(f"missing drums stem: {path}")
    return read_audio(path, target_sr=target_sr)


def _match_channels(audio: np.ndarray, channels: int) -> np.ndarray:
    if audio.shape[1] == channels:
        return audio
    if audio.shape[1] == 1 and channels > 1:
        return np.repeat(audio, channels, axis=1)
    return audio[:, :channels]


def _hit(audio: np.ndarray, sr: int, beat_time: float, channels: int, pre_s: float = 0.055, post_s: float = 0.32) -> np.ndarray:
    start = max(0.0, beat_time - pre_s)
    end = beat_time + post_s
    hit = _match_channels(cut_audio(audio, sr, start, end), channels)
    if len(hit) == 0:
        return np.zeros((1, channels), dtype=np.float32)
    fade_len = min(len(hit) // 2, max(1, int(sr * 0.018)))
    if fade_len > 1:
        hit = hit.copy()
        hit[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)[:, None]
        hit[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)[:, None]
    return hit.astype(np.float32)


def _overlay(dst: np.ndarray, src: np.ndarray, start: int) -> None:
    if start >= len(dst):
        return
    src_start = 0
    if start < 0:
        src_start = -start
        start = 0
    n = min(len(src) - src_start, len(dst) - start)
    if n > 0:
        dst[start : start + n] += src[src_start : src_start + n]


def build_transition_drum_guide(
    session_dir: str | Path,
    candidate_dir: str | Path,
    a_cut_time: float,
    b_cut_time: float,
    a_phrase_seconds: float,
    b_phrase_seconds: float,
    gap_seconds: float,
    transition_bpm: float,
    gap_beats: int,
    target_sr: int,
    channels: int,
) -> dict:
    session = Path(session_dir)
    candidate = ensure_dir(candidate_dir)
    gap_len = int(round(max(0.0, gap_seconds) * target_sr))
    full_len = int(round(max(0.0, a_phrase_seconds + gap_seconds + b_phrase_seconds) * target_sr))
    transition = np.zeros((gap_len, channels), dtype=np.float32)
    full = np.zeros((full_len, channels), dtype=np.float32)

    meta = {
        "status": "ok",
        "source": "drums_stems_plus_detected_beat_grid",
        "gap_seconds": float(gap_seconds),
        "gap_beats": int(gap_beats),
        "transition_bpm": float(transition_bpm),
        "sample_rate": int(target_sr),
        "events": [],
    }
    if gap_len <= 0 or gap_beats <= 0:
        write_audio(candidate / "transition_drum_guide.wav", transition, target_sr)
        write_audio(candidate / "drum_guide.wav", full, target_sr)
        write_json(candidate / "drum_guide.json", meta | {"status": "empty_gap"})
        return meta

    try:
        a_drums, sr = _read_drums(session, "A", target_sr)
        b_drums, _ = _read_drums(session, "B", target_sr)
        a_drums = _match_channels(a_drums, channels)
        b_drums = _match_channels(b_drums, channels)
        a_beats = _beat_times(session, "A")
        b_beats = _beat_times(session, "B")
        beat_s = 60.0 / max(float(transition_bpm), 1e-6)
        event_count = max(1, int(gap_beats))
        for i in range(event_count):
            pos_s = min(float(gap_seconds), i * beat_s)
            pos = int(round(pos_s * target_sr))
            a_ref = _nearest_beat(a_beats, float(a_cut_time) - (event_count - i) * beat_s)
            b_ref = _nearest_beat(b_beats, float(b_cut_time) + i * beat_s)
            a_hit = _hit(a_drums, sr, a_ref, channels)
            b_hit = _hit(b_drums, sr, b_ref, channels)
            n = max(len(a_hit), len(b_hit))
            if len(a_hit) < n:
                a_hit = np.pad(a_hit, ((0, n - len(a_hit)), (0, 0)))
            if len(b_hit) < n:
                b_hit = np.pad(b_hit, ((0, n - len(b_hit)), (0, 0)))
            w = (i + 1) / (event_count + 1)
            hit = (1.0 - w) * a_hit + w * b_hit
            _overlay(transition, hit, pos - int(round(0.055 * target_sr)))
            meta["events"].append({"gap_beat_index": i, "gap_time": pos_s, "A_source_beat": a_ref, "B_source_beat": b_ref, "B_blend": float(w)})
        if np.max(np.abs(transition)) > 1e-6:
            transition = normalize_peak(transition, 0.42)
    except Exception as exc:
        meta.update({"status": "failed", "reason": str(exc)})
        transition = np.zeros((gap_len, channels), dtype=np.float32)

    a_len = int(round(max(0.0, a_phrase_seconds) * target_sr))
    if len(full) >= a_len + len(transition):
        full[a_len : a_len + len(transition)] = transition
    write_audio(candidate / "transition_drum_guide.wav", transition, target_sr)
    write_audio(candidate / "drum_guide.wav", full, target_sr)
    write_json(candidate / "drum_guide.json", meta)
    return meta
