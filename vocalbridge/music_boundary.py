from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio_io import audio_stats, ensure_dir, read_audio, read_json, write_json
from .vocal_cleanup import cleaned_vocal_path


def _source_audio(session_dir: Path, song_id: str) -> Path:
    beat_ref = session_dir / "beat" / f"{song_id}_instrumental_for_beat.wav"
    if beat_ref.exists():
        return beat_ref
    full = session_dir / "input" / f"{song_id}_normalized.wav"
    if full.exists():
        return full
    return session_dir / "cleanup" / song_id / "selected.wav"


def _rms_series(audio: np.ndarray, sr: int, hop_s: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    hop = max(1, int(sr * hop_s))
    vals = [float(np.sqrt(np.mean(mono[i : i + hop] ** 2))) for i in range(0, len(mono), hop)]
    times = np.arange(len(vals), dtype=np.float32) * hop_s
    return times, np.asarray(vals, dtype=np.float32)


def _value_at(times: np.ndarray, values: np.ndarray, time_s: float) -> float:
    if len(values) == 0:
        return 0.0
    return float(np.interp(time_s, times, values))


def _window_mean(times: np.ndarray, values: np.ndarray, start: float, end: float) -> float:
    if len(values) == 0:
        return 0.0
    mask = (times >= start) & (times <= end)
    if not np.any(mask):
        return _value_at(times, values, (start + end) * 0.5)
    return float(np.mean(values[mask]))


def _vocal_content_score(session_dir: Path, song_id: str, role: str, time_s: float) -> float:
    try:
        vocal_path = cleaned_vocal_path(session_dir, song_id)
        audio, sr = read_audio(vocal_path, mono=True)
        duration = audio_stats(audio, sr)["duration"]
        times, rms = _rms_series(audio, sr, hop_s=0.25)
        if role == "A_out":
            start, end = max(0.0, time_s - 16.0), time_s
        else:
            start, end = time_s, min(duration, time_s + 16.0)
        if end - start < 4.0:
            return 0.0
        seg_mean = _window_mean(times, rms, start, end)
        global_hi = float(np.percentile(rms, 70)) if len(rms) else 0.0
        global_lo = float(np.percentile(rms, 30)) if len(rms) else 0.0
        denom = max(global_hi - global_lo, 1e-6)
        return float(np.clip((seg_mean - global_lo) / denom, 0.0, 1.0))
    except Exception:
        return 0.5


def _write_plot(audio_path: Path, out_png: Path, candidates: list[dict], title: str) -> None:
    try:
        import matplotlib.pyplot as plt

        audio, sr = read_audio(audio_path, mono=True)
        times, rms = _rms_series(audio, sr, hop_s=0.1)
        plt.figure(figsize=(10, 3))
        plt.plot(times, rms, linewidth=0.8, color="0.25")
        for cand in candidates:
            plt.axvline(cand["time"], color="tab:green", alpha=0.45 + 0.4 * cand.get("score", 0.0), linewidth=0.8)
        plt.title(title)
        plt.xlabel("seconds")
        plt.tight_layout()
        plt.savefig(out_png)
        plt.close()
    except Exception:
        pass


def propose_music_boundaries(
    session_dir: str | Path,
    song_id: str,
    role: str,
    max_candidates: int = 20,
) -> list[dict]:
    session_dir = Path(session_dir)
    song_id = song_id.upper()
    out = ensure_dir(session_dir / "music_boundary")
    beats = read_json(session_dir / "beat" / f"{song_id}_beats.json", {})
    down = read_json(session_dir / "beat" / f"{song_id}_downbeats.json", {})
    downbeat_times = [float(t) for t in down.get("downbeat_times", [])]
    if not downbeat_times:
        downbeat_times = [float(t) for t in beats.get("beat_times", [])[::4]]
    audio_path = _source_audio(session_dir, song_id)
    audio, sr = read_audio(audio_path, mono=True)
    duration = audio_stats(audio, sr)["duration"]
    times, rms = _rms_series(audio, sr)
    novelty = np.maximum(0.0, np.diff(rms, prepend=rms[0] if len(rms) else 0.0))
    novelty_norm = novelty / (float(np.max(novelty)) + 1e-9) if len(novelty) else novelty
    candidates = []
    for i, t in enumerate(downbeat_times):
        if t < 1.0 or t > duration - 1.0:
            continue
        before = _window_mean(times, rms, max(0.0, t - 4.0), t)
        after = _window_mean(times, rms, t, min(duration, t + 4.0))
        local = _value_at(times, rms, t)
        novelty_score = _value_at(times, novelty_norm, t)
        if role == "A_out":
            position_score = float(np.clip(t / max(duration, 1e-6), 0.0, 1.0))
            energy_shape = float(np.clip((before - after) / (max(before, after, 1e-6)) * 0.5 + 0.5, 0.0, 1.0))
        else:
            position_score = float(np.clip(1.0 - t / max(duration, 1e-6), 0.0, 1.0))
            energy_shape = float(np.clip((after - before) / (max(before, after, 1e-6)) * 0.5 + 0.5, 0.0, 1.0))
        vocal_score = _vocal_content_score(session_dir, song_id, role, t)
        score = 0.26 * position_score + 0.24 * energy_shape + 0.20 * novelty_score + 0.30 * vocal_score
        candidates.append(
            {
                "id": f"{song_id}_bar_{len(candidates):03d}",
                "song_id": song_id,
                "role": role,
                "time": float(t),
                "bar_index": int(i),
                "beat_phase": 0.0,
                "is_downbeat": True,
                "local_energy": local,
                "energy_before": before,
                "energy_after": after,
                "energy_shape_score": energy_shape,
                "novelty_score": float(novelty_score),
                "position_score": position_score,
                "vocal_content_score": vocal_score,
                "score": float(score),
            }
        )
    candidates = sorted(candidates, key=lambda c: c["score"], reverse=True)[:max_candidates]
    payload = {
        "song_id": song_id,
        "role": role,
        "source_audio": str(audio_path),
        "beat_backend": beats.get("backend"),
        "bpm": beats.get("bpm"),
        "candidates": candidates,
    }
    write_json(out / f"{song_id}_bar_candidates.json", payload)
    _write_plot(audio_path, out / f"{song_id}_boundary_plot.png", candidates, f"{song_id} music boundary candidates")
    return candidates


def propose_session_music_boundaries(session_dir: str | Path, max_candidates: int = 20) -> dict:
    return {
        "A": propose_music_boundaries(session_dir, "A", "A_out", max_candidates=max_candidates),
        "B": propose_music_boundaries(session_dir, "B", "B_in", max_candidates=max_candidates),
    }
