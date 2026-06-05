from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio_io import audio_stats, ensure_dir, read_audio, read_json, write_json
from .cut_debug_plot import write_cut_debug_plot
from .vocal_cleanup import cleaned_vocal_path


def _rms_env(mono: np.ndarray, sr: int, frame_s: float = 0.10, hop_s: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    frame = max(1, int(sr * frame_s))
    hop = max(1, int(sr * hop_s))
    vals = [float(np.sqrt(np.mean(mono[i : i + frame] ** 2))) for i in range(0, len(mono), hop)]
    times = np.arange(len(vals), dtype=np.float32) * hop_s
    vals = np.asarray(vals, dtype=np.float32)
    if len(vals) > 5:
        vals = np.convolve(vals, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    return times, vals


def _env_at(times: np.ndarray, env: np.ndarray, t: float) -> float:
    if len(env) == 0:
        return 0.0
    return float(np.interp(t, times, env))


def _nearest_distance(values: list[float], t: float) -> float | None:
    if not values:
        return None
    return float(np.min(np.abs(np.asarray(values, dtype=np.float32) - t)))


def _inside_note(notes: list[dict], t: float, margin: float = 0.08) -> bool:
    return any(float(n["start"]) + margin < t < float(n["end"]) - margin for n in notes)


def _note_points(notes: list[dict], key: str) -> list[float]:
    return [float(n[key]) for n in notes if key in n]


def _phrase_content(mono: np.ndarray, sr: int, start: float, end: float, notes: list[dict], active_thr: float) -> dict:
    i0 = max(0, int(round(start * sr)))
    i1 = min(len(mono), int(round(end * sr)))
    seg = mono[i0:i1]
    duration = max(0.0, end - start)
    if len(seg) == 0:
        return {"vocal_activity_ratio": 0.0, "non_silent_duration": 0.0, "num_notes": 0, "mean_pitch_confidence": 0.0, "median_energy": 0.0, "noise_score": 1.0}
    active = np.abs(seg) > active_thr
    phrase_notes = [n for n in notes if float(n.get("end", 0.0)) >= start and float(n.get("start", 0.0)) <= end]
    confs = [float(n.get("confidence", n.get("velocity", 0.0))) for n in phrase_notes]
    quiet = seg[np.abs(seg) <= active_thr]
    noise = float(np.sqrt(np.mean(quiet**2))) if len(quiet) else 0.0
    med = float(np.median(np.abs(seg))) if len(seg) else 0.0
    return {
        "vocal_activity_ratio": float(np.mean(active)),
        "non_silent_duration": float(np.mean(active) * duration),
        "num_notes": len(phrase_notes),
        "mean_pitch_confidence": float(np.mean(confs)) if confs else 0.0,
        "median_energy": med,
        "noise_score": float(np.clip(noise / (med + 1e-6), 0.0, 1.0)),
    }


def _nearest_beat(beats: list[float], t: float) -> float:
    dist = _nearest_distance(beats, t)
    return 999.0 if dist is None else dist


def _nearest_beat_time(beats: list[float], t: float) -> float:
    if not beats:
        return float(t)
    arr = np.asarray(beats, dtype=np.float32)
    return float(arr[int(np.argmin(np.abs(arr - t)))])


def _candidate_times(role: str, bar_time: float, bar_seconds: float, times: np.ndarray, env: np.ndarray, notes: list[dict]) -> list[float]:
    start = bar_time - 2.0 * bar_seconds
    end = bar_time + 2.0 * bar_seconds
    mask = (times >= start) & (times <= end)
    env_points = times[mask]
    if role == "A_out":
        points = _note_points(notes, "end")
    else:
        points = _note_points(notes, "start")
    points = [p for p in points if start <= p <= end]
    if len(env_points):
        valley_idx = np.argsort(env[mask])[:8]
        points.extend(float(env_points[i]) for i in valley_idx)
    points.append(bar_time)
    return sorted(set(round(float(p), 3) for p in points if p >= 0.0))


def select_vocal_cutpoints(session_dir: str | Path, song_id: str, role: str, search_bars: int = 2) -> dict:
    session_dir = Path(session_dir)
    song_id = song_id.upper()
    out = ensure_dir(session_dir / "cut")
    vocal_path = cleaned_vocal_path(session_dir, song_id)
    used_uncleaned = "cleanup" not in vocal_path.parts
    audio, sr = read_audio(vocal_path, mono=True)
    mono = audio[:, 0]
    duration = audio_stats(audio, sr)["duration"]
    times, env = _rms_env(mono, sr)
    abs_mono = np.abs(mono)
    if len(abs_mono):
        rms = float(np.sqrt(np.mean(mono**2)))
        p60 = float(np.percentile(abs_mono, 60))
        p90 = float(np.percentile(abs_mono, 90))
        sample_activity_thr = max(1e-6, min(max(p60, rms * 0.35), max(p90 * 0.55, 1e-6)))
    else:
        sample_activity_thr = 1e-6
    high_thr = max(float(np.percentile(env, 85)) if len(env) else 1e-6, 1e-6)
    min_activity_ratio = 0.025
    min_non_silent_duration = 0.25
    notes_payload = read_json(session_dir / "melody" / f"{song_id}_basic_pitch_notes.json", {})
    notes = notes_payload.get("notes", [])
    basic_pitch_available = bool(notes) and notes_payload.get("backend") == "basic_pitch"
    timing_notes = notes if basic_pitch_available else []
    bars = read_json(session_dir / "music_boundary" / f"{song_id}_bar_candidates.json", {}).get("candidates", [])
    beats_payload = read_json(session_dir / "beat" / f"{song_id}_beats.json", {})
    beats = [float(t) for t in beats_payload.get("beat_times", [])]
    bpm = float(beats_payload.get("bpm") or 120.0)
    bar_seconds = 4.0 * 60.0 / max(bpm, 1e-6)
    results = []
    accepted = []
    for bar in bars:
        bar_time = float(bar["time"])
        best = None
        attempts = _candidate_times(role, bar_time, bar_seconds, times, env, timing_notes)
        for cut_time in attempts:
            if cut_time < 0.5 or cut_time > duration - 0.5:
                continue
            phrase_start = max(0.0, cut_time - 12.0) if role == "A_out" else cut_time
            phrase_end = cut_time if role == "A_out" else min(duration, cut_time + 12.0)
            phrase_duration = phrase_end - phrase_start
            content = _phrase_content(mono, sr, phrase_start, phrase_end, timing_notes, sample_activity_thr)
            inside_note = _inside_note(timing_notes, cut_time)
            activity = _env_at(times, env, cut_time)
            inside_vocal = activity >= high_thr
            pause_start = cut_time if role == "A_out" else max(0.0, cut_time - 0.8)
            pause_end = min(duration, cut_time + 0.8) if role == "A_out" else cut_time
            pause_content = _phrase_content(mono, sr, pause_start, pause_end, [], sample_activity_thr)
            reason = ""
            if content["vocal_activity_ratio"] < min_activity_ratio or content["non_silent_duration"] < min_non_silent_duration:
                reason = "no_vocal_content_near_beat"
            elif phrase_duration < 4.0:
                reason = "phrase_too_short"
            elif phrase_duration > 16.0:
                reason = "phrase_too_long"
            elif basic_pitch_available and content["num_notes"] < 3:
                reason = "too_few_notes"
            elif inside_note:
                reason = "inside_active_note"
            elif inside_vocal:
                reason = "inside_active_vocal"
            if reason:
                continue
            note_key = "end" if role == "A_out" else "start"
            note_dist = _nearest_distance(_note_points(timing_notes, note_key), cut_time)
            beat_dist = _nearest_beat(beats, cut_time)
            score = (
                0.28 * bar.get("score", 0.0)
                + 0.24 * min(1.0, content["vocal_activity_ratio"])
                + 0.18 * max(0.0, 1.0 - beat_dist / max(0.5, 60.0 / max(bpm, 1e-6)))
                + 0.16 * max(0.0, 1.0 - abs(cut_time - bar_time) / max(bar_seconds * search_bars, 1e-6))
                + 0.14 * max(0.0, 1.0 - activity / (high_thr + 1e-9))
            )
            cand = {
                "id": f"{song_id}_cut_{len(accepted):03d}",
                "song": song_id,
                "role": role,
                "status": "accepted",
                "bar_candidate_id": bar["id"],
                "bar_time": bar_time,
                "cut_time": float(cut_time),
                "cut_type": "phrase_end" if role == "A_out" else "phrase_start",
                "distance_to_bar": abs(cut_time - bar_time),
                "distance_to_nearest_beat": beat_dist,
                "distance_to_note_offset": note_dist if note_key == "end" else None,
                "distance_to_note_onset": note_dist if note_key == "start" else None,
                "vocal_activity_at_cut": activity,
                "inside_active_note": False,
                "inside_active_vocal": False,
                "pause_after": pause_content["non_silent_duration"] if role == "A_out" else None,
                "pause_before": pause_content["non_silent_duration"] if role == "B_in" else None,
                "phrase_start": float(phrase_start),
                "phrase_end": float(phrase_end),
                "phrase_duration": float(phrase_duration),
                "phrase_content": content,
                "score": float(score),
            }
            if best is None or cand["score"] > best["score"]:
                best = cand
        if best is None:
            results.append(
                {
                    "song": song_id,
                    "role": role,
                    "status": "rejected",
                    "bar_candidate_id": bar["id"],
                    "bar_time": bar_time,
                    "reason": "no_valid_vocal_boundary_near_beat",
                    "searched_window": [max(0.0, bar_time - search_bars * bar_seconds), min(duration, bar_time + search_bars * bar_seconds)],
                    "nearest_vocal_activity": _env_at(times, env, bar_time),
                }
            )
        else:
            accepted.append(best)
            results.append(best)
    if not accepted:
        backup_points = _note_points(timing_notes, "end" if role == "A_out" else "start")
        if role == "A_out":
            backup_points = sorted(backup_points, reverse=True)
        else:
            backup_points = sorted(backup_points)
        if not backup_points and len(times):
            if role == "A_out":
                backup_points = sorted([float(t) for t in times[env <= np.percentile(env, 35)]], reverse=True)
            else:
                backup_points = sorted([float(t) for t in times[env <= np.percentile(env, 35)]])
        if len(times):
            ranked_phrase_points = []
            step = max(1, len(times) // 256)
            for point in times[::step]:
                cut_time = float(point)
                if cut_time < 0.5 or cut_time > duration - 0.5:
                    continue
                phrase_start = max(0.0, cut_time - 12.0) if role == "A_out" else cut_time
                phrase_end = cut_time if role == "A_out" else min(duration, cut_time + 12.0)
                phrase_duration = phrase_end - phrase_start
                if phrase_duration < 4.0 or phrase_duration > 16.0:
                    continue
                content = _phrase_content(mono, sr, phrase_start, phrase_end, timing_notes, sample_activity_thr)
                content_score = content["non_silent_duration"] + 0.25 * content["vocal_activity_ratio"] * phrase_duration
                quiet_score = max(0.0, 1.0 - _env_at(times, env, cut_time) / (high_thr + 1e-9))
                ranked_phrase_points.append((content_score, quiet_score, cut_time))
            ranked_phrase_points = sorted(ranked_phrase_points, key=lambda item: (item[0], item[1]), reverse=True)
            backup_points.extend(point for _, _, point in ranked_phrase_points[:64])
            if role == "A_out":
                backup_points = sorted(set(round(float(p), 3) for p in backup_points), reverse=True)
            else:
                backup_points = sorted(set(round(float(p), 3) for p in backup_points))
        for point in backup_points[:48]:
            cut_time = float(point)
            if cut_time < 0.5 or cut_time > duration - 0.5:
                continue
            phrase_start = max(0.0, cut_time - 12.0) if role == "A_out" else cut_time
            phrase_end = cut_time if role == "A_out" else min(duration, cut_time + 12.0)
            phrase_duration = phrase_end - phrase_start
            content = _phrase_content(mono, sr, phrase_start, phrase_end, timing_notes, sample_activity_thr)
            if phrase_duration < 4.0 or phrase_duration > 16.0:
                reason = "phrase_duration_out_of_range"
            elif content["vocal_activity_ratio"] < min_activity_ratio or content["non_silent_duration"] < min_non_silent_duration:
                reason = "no_vocal_content_near_beat"
            elif basic_pitch_available and content["num_notes"] < 3:
                reason = "too_few_notes"
            elif _inside_note(timing_notes, cut_time):
                reason = "inside_active_note"
            else:
                reason = ""
            if reason:
                results.append(
                    {
                        "song": song_id,
                        "role": role,
                        "status": "rejected",
                        "bar_candidate_id": "vocal_boundary_backup",
                        "bar_time": _nearest_beat_time(beats, cut_time),
                        "reason": reason,
                        "searched_window": [max(0.0, cut_time - search_bars * bar_seconds), min(duration, cut_time + search_bars * bar_seconds)],
                        "nearest_vocal_activity": _env_at(times, env, cut_time),
                    }
                )
                continue
            beat_time = _nearest_beat_time(beats, cut_time)
            note_key = "end" if role == "A_out" else "start"
            note_dist = _nearest_distance(_note_points(timing_notes, note_key), cut_time)
            beat_dist = abs(cut_time - beat_time)
            activity = _env_at(times, env, cut_time)
            cand = {
                "id": f"{song_id}_cut_{len(accepted):03d}",
                "song": song_id,
                "role": role,
                "status": "accepted",
                "bar_candidate_id": "vocal_boundary_backup",
                "bar_time": beat_time,
                "cut_time": cut_time,
                "cut_type": "phrase_end" if role == "A_out" else "phrase_start",
                "distance_to_bar": abs(cut_time - beat_time),
                "distance_to_nearest_beat": beat_dist,
                "distance_to_note_offset": note_dist if note_key == "end" else None,
                "distance_to_note_onset": note_dist if note_key == "start" else None,
                "vocal_activity_at_cut": activity,
                "inside_active_note": False,
                "inside_active_vocal": False,
                "pause_after": 0.0 if role == "A_out" else None,
                "pause_before": 0.0 if role == "B_in" else None,
                "phrase_start": float(phrase_start),
                "phrase_end": float(phrase_end),
                "phrase_duration": float(phrase_duration),
                "phrase_content": content,
                "score": float(
                    0.34 * min(1.0, content["vocal_activity_ratio"])
                    + 0.24 * max(0.0, 1.0 - beat_dist / max(0.5, 60.0 / max(bpm, 1e-6)))
                    + 0.22 * (1.0 if note_dist is not None and note_dist < 0.12 else 0.5)
                    + 0.20 * max(0.0, 1.0 - activity / (high_thr + 1e-9))
                ),
            }
            accepted.append(cand)
            results.append(cand)
            if len(accepted) >= 8:
                break
    accepted = sorted(accepted, key=lambda c: c["score"], reverse=True)[:8]
    payload = {
        "song": song_id,
        "role": role,
        "basic_pitch_available": basic_pitch_available,
        "used_uncleaned_vocal": used_uncleaned,
        "vocal_path": str(vocal_path),
        "candidates": results,
    }
    selected_payload = {"song": song_id, "role": role, "candidates": accepted}
    write_json(out / f"{song_id}_vocal_cut_candidates.json", payload)
    write_json(out / f"{song_id}_selected_cuts.json", selected_payload)
    write_cut_debug_plot(session_dir, song_id)
    return payload


def select_session_vocal_cutpoints(session_dir: str | Path) -> dict:
    return {
        "A": select_vocal_cutpoints(session_dir, "A", "A_out"),
        "B": select_vocal_cutpoints(session_dir, "B", "B_in"),
    }
