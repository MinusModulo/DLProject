from __future__ import annotations

import collections
import collections.abc
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .audio_io import audio_stats, ensure_dir, read_audio, read_json, write_json
from .vocal_cleanup import cleaned_vocal_path


def _patch_legacy_audio_deps() -> None:
    for name in ("MutableSequence", "MutableMapping", "MutableSet", "Sequence", "Mapping", "Set", "Iterable"):
        if not hasattr(collections, name) and hasattr(collections.abc, name):
            setattr(collections, name, getattr(collections.abc, name))
    for name, value in {"float": float, "int": int, "complex": complex, "bool": bool, "object": object}.items():
        if not hasattr(np, name):
            setattr(np, name, value)
    try:
        import torch
        import typing

        if not hasattr(torch.cuda, "_device_t"):
            torch.cuda._device_t = typing.Union[torch.device, int, str, None]
    except Exception:
        pass
    try:
        import natten.functional as nf

        nf.natten1dqkrpb = lambda q, k, rpb, kernel_size, dilation: nf.na1d_qk(q, k, kernel_size, dilation, rpb=rpb)
        nf.natten1dav = lambda attn, v, kernel_size, dilation: nf.na1d_av(attn, v, kernel_size, dilation)
        nf.natten2dqkrpb = lambda q, k, rpb, kernel_size, dilation: nf.na2d_qk(q, k, kernel_size, dilation, rpb=rpb)
        nf.natten2dav = lambda attn, v, kernel_size, dilation: nf.na2d_av(attn, v, kernel_size, dilation)
    except Exception:
        pass


def _rms_env(mono: np.ndarray, sr: int, frame_s: float = 0.064, hop_s: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    frame = max(1, int(sr * frame_s))
    hop = max(1, int(sr * hop_s))
    vals = [float(np.sqrt(np.mean(mono[i : i + frame] ** 2))) for i in range(0, len(mono), hop)]
    env = np.asarray(vals, dtype=np.float32)
    if len(env) >= 11:
        env = np.convolve(env, np.ones(11, dtype=np.float32) / 11.0, mode="same")
    lo, hi = np.percentile(env, [12, 90]) if len(env) else (0.0, 1.0)
    env = np.clip((env - lo) / max(float(hi - lo), 1e-8), 0.0, 1.0)
    times = np.arange(len(env), dtype=np.float32) * hop_s
    return times, env.astype(np.float32)


def _mean_range(times: np.ndarray, values: np.ndarray, start: float, end: float, default: float = 0.0) -> float:
    mask = (times >= start) & (times < end)
    return float(np.mean(values[mask])) if np.any(mask) else default


def _frac_range(times: np.ndarray, cond: np.ndarray, start: float, end: float, default: float = 0.0) -> float:
    mask = (times >= start) & (times < end)
    return float(np.mean(cond[mask])) if np.any(mask) else default


def _nearest_distance(values: list[float], t: float) -> float:
    if not values:
        return 999.0
    arr = np.asarray(values, dtype=np.float32)
    return float(np.min(np.abs(arr - t)))


def _nearest_time(values: list[float], t: float) -> float:
    if not values:
        return float(t)
    arr = np.asarray(values, dtype=np.float32)
    return float(arr[int(np.argmin(np.abs(arr - t)))])


def _probe_vocal_safe_boundary(raw: float, duration: float, times: np.ndarray, env: np.ndarray, min_t: float, max_t: float) -> tuple[float, dict[str, Any]]:
    active = env >= 0.18
    low = env <= 0.14
    lo = max(min_t, raw - 2.5, 0.15)
    hi = min(max_t, raw + 2.5, duration - 0.05)
    if hi <= lo:
        return float(np.clip(raw, min_t, max_t)), {"raw": raw, "reason": "empty_search_window"}

    best: dict[str, Any] | None = None
    for t in np.arange(lo, hi + 1e-9, 0.02):
        before_active = _frac_range(times, active, t - 1.20, t - 0.12)
        after_low = _frac_range(times, low, t + 0.08, t + 0.95)
        before_low = _frac_range(times, low, t - 0.90, t - 0.08)
        after_active = _frac_range(times, active, t + 0.05, t + 0.95)
        fall = max(0.0, _mean_range(times, env, t - 0.90, t - 0.12) - _mean_range(times, env, t + 0.08, t + 0.95))
        rise = max(0.0, _mean_range(times, env, t + 0.08, t + 0.80) - _mean_range(times, env, t - 0.80, t - 0.08))
        safety = 0.45 * after_low + 0.35 * before_low + 0.20 * (1.0 - _mean_range(times, env, t - 0.12, t + 0.12))
        edge = max(before_active + 0.70 * fall, after_active + 0.70 * rise)
        score = 0.58 * safety + 0.32 * edge - 0.04 * abs(float(t) - raw)
        item = {
            "raw": float(raw),
            "candidate": float(t),
            "score": float(score),
            "safety": float(safety),
            "edge": float(edge),
            "search": [float(lo), float(hi)],
        }
        if best is None or score > float(best["score"]):
            best = item
    chosen = float(best["candidate"] if best else raw)
    return float(np.clip(chosen, min_t, max_t)), (best or {"raw": float(raw)})


def _beat_grid_from_logits(logits: Any, cfg: Any) -> dict[str, Any]:
    from scipy.signal import find_peaks
    import torch

    beat_prob = torch.sigmoid(logits.logits_beat[0]).detach().cpu().numpy().astype(float)
    down_prob = torch.sigmoid(logits.logits_downbeat[0]).detach().cpu().numpy().astype(float)
    min_dist = int(max(18, getattr(cfg, "min_hops_per_beat", 24)))
    threshold = max(0.06, min(float(getattr(cfg, "best_threshold_beat", 0.19)), float(np.percentile(beat_prob, 72))))
    peaks, _ = find_peaks(beat_prob, height=threshold, distance=min_dist, prominence=0.015)
    if len(peaks) < 12:
        threshold = max(0.04, float(np.percentile(beat_prob, 62)))
        peaks, _ = find_peaks(beat_prob, height=threshold, distance=min_dist, prominence=0.008)
    peaks = np.asarray(peaks, dtype=int)
    down_scores = down_prob[peaks] if len(peaks) else np.asarray([], dtype=float)
    if len(peaks) >= 4:
        phase_scores = [float(np.mean(down_scores[i::4]) + 0.08 * np.percentile(down_scores[i::4], 85)) for i in range(4)]
        phase = int(np.argmax(phase_scores))
    else:
        phase = 0
    beats = (peaks.astype(float) * float(cfg.hop_size) / float(cfg.sample_rate)).tolist()
    beat_positions = [int(((i - phase) % 4) + 1) for i in range(len(peaks))]
    return {
        "beats": [float(x) for x in beats],
        "downbeats": [float(beats[i]) for i, pos in enumerate(beat_positions) if pos == 1],
        "beat_positions": beat_positions,
        "beats_per_bar": 4,
        "beat_height_threshold": float(threshold),
        "downbeat_phase_offset": int(phase),
    }


def _run_allinone(session_dir: Path, model_name: str, cache_dir: str | Path | None, device: str | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    _patch_legacy_audio_deps()
    import torch
    from allin1.models import load_pretrained_model
    from allin1.postprocessing.functional import postprocess_functional_structure
    from allin1.spectrogram import extract_spectrograms

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    stem_dirs = [session_dir / "separation" / song for song in ("A", "B")]
    for stem_dir in stem_dirs:
        missing = [name for name in ("bass.wav", "drums.wav", "other.wav", "vocals.wav") if not (stem_dir / name).exists()]
        if missing:
            raise FileNotFoundError(f"Missing All-In-One stem files under {stem_dir}: {missing}")

    spec_paths = extract_spectrograms(stem_dirs, ensure_dir(session_dir / "structure" / "spec"), multiprocess=False)
    try:
        model = load_pretrained_model(model_name, cache_dir=cache_dir, device=device)
        loaded_model = model_name
    except Exception:
        secondary_model = "harmonix-fold2"
        model = load_pretrained_model(secondary_model, cache_dir=cache_dir, device=device)
        loaded_model = secondary_model

    raw: list[dict[str, Any]] = []
    metrical: dict[str, Any] = {"model": loaded_model, "tracks": {}}
    with torch.no_grad():
        for song, spec_path in zip(("A", "B"), spec_paths):
            spec = torch.from_numpy(np.load(spec_path)).unsqueeze(0).to(device)
            logits = model(spec)
            segments = postprocess_functional_structure(logits, model.cfg)
            raw.append({"song": song, "segments": [asdict(seg) for seg in segments]})
            metrical["tracks"][song] = _beat_grid_from_logits(logits, model.cfg)
    return raw, metrical


def _calibrated_segments(session_dir: Path, raw: list[dict[str, Any]], metrical: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    results: list[dict[str, Any]] = []
    debug: list[dict[str, Any]] = []
    for track in raw:
        song = str(track["song"]).upper()
        vocal_path = cleaned_vocal_path(session_dir, song)
        vocal, sr = read_audio(vocal_path, mono=True)
        mono = vocal[:, 0]
        duration = audio_stats(vocal, sr)["duration"]
        times, env = _rms_env(mono, sr)
        raw_segments = track.get("segments", [])
        if not raw_segments:
            results.append({"song": song, "segments": []})
            continue

        raw_bounds = [float(raw_segments[0]["start"])] + [float(seg["end"]) for seg in raw_segments]
        bounds = [raw_bounds[0]]
        for idx in range(1, len(raw_bounds) - 1):
            min_t = bounds[-1] + 1.0
            max_t = raw_bounds[idx + 1] - 1.0
            calibrated, dbg = _probe_vocal_safe_boundary(raw_bounds[idx], duration, times, env, min_t, max_t)
            bounds.append(calibrated)
            debug.append({"song": song, "boundary_index": idx, "raw": raw_bounds[idx], "calibrated": calibrated, "shift": calibrated - raw_bounds[idx], **dbg})
        bounds.append(raw_bounds[-1])

        segments = []
        for idx, seg in enumerate(raw_segments):
            start = max(0.0, min(duration, bounds[idx]))
            end = max(start, min(duration, bounds[idx + 1]))
            beat_grid = metrical.get("tracks", {}).get(song, {})
            beats = [float(x) for x in beat_grid.get("beats", [])]
            segments.append(
                {
                    "song": song,
                    "index": idx,
                    "label": str(seg.get("label", "")),
                    "raw_start": float(seg.get("start", start)),
                    "raw_end": float(seg.get("end", end)),
                    "start": float(start),
                    "end": float(end),
                    "duration": float(end - start),
                    "nearest_start_beat": _nearest_time(beats, start),
                    "nearest_end_beat": _nearest_time(beats, end),
                }
            )
        results.append({"song": song, "source": str(vocal_path), "segments": segments})
    return results, debug


def _cut_score(segment: dict[str, Any], cut_time: float, beats: list[float], role: str) -> float:
    beat_dist = _nearest_distance(beats, cut_time)
    beat_score = max(0.0, 1.0 - beat_dist / 0.35)
    duration = float(segment["duration"])
    duration_score = float(np.clip((duration - 3.0) / 9.0, 0.0, 1.0))
    position = float(segment["end"] if role == "A_out" else segment["start"])
    position_score = 0.5
    if segment.get("track_duration"):
        ratio = position / max(float(segment["track_duration"]), 1e-6)
        position_score = ratio if role == "A_out" else 1.0 - ratio
    return float(0.45 * duration_score + 0.35 * beat_score + 0.20 * position_score)


def _cuts_from_segments(
    session_dir: Path,
    calibrated: list[dict[str, Any]],
    metrical: dict[str, Any],
    max_candidates: int,
    min_phrase_seconds: float,
    max_phrase_seconds: float,
) -> dict[str, list[dict[str, Any]]]:
    selected: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
    for track in calibrated:
        song = str(track["song"]).upper()
        role = "A_out" if song == "A" else "B_in"
        beats = [float(x) for x in metrical.get("tracks", {}).get(song, {}).get("beats", [])]
        candidates = []
        for segment in track.get("segments", []):
            duration = float(segment["duration"])
            if duration < min_phrase_seconds:
                continue
            cut_time = float(segment["end"] if role == "A_out" else segment["start"])
            if role == "A_out":
                phrase_start = max(float(segment["start"]), cut_time - max_phrase_seconds)
                phrase_end = cut_time
            else:
                phrase_start = cut_time
                phrase_end = min(float(segment["end"]), cut_time + max_phrase_seconds)
            phrase_duration = phrase_end - phrase_start
            if phrase_duration < min_phrase_seconds:
                continue
            beat_time = _nearest_time(beats, cut_time)
            beat_dist = abs(beat_time - cut_time)
            cand = {
                "id": f"{song}_structure_{len(candidates):03d}",
                "song": song,
                "role": role,
                "status": "accepted",
                "selector": "structure",
                "structure_index": int(segment["index"]),
                "structure_label": segment.get("label", ""),
                "bar_candidate_id": f"{song}_structure_{segment['index']:03d}",
                "bar_time": float(beat_time),
                "cut_time": float(cut_time),
                "cut_type": "phrase_end" if role == "A_out" else "phrase_start",
                "distance_to_bar": float(beat_dist),
                "distance_to_nearest_beat": float(beat_dist),
                "phrase_start": float(phrase_start),
                "phrase_end": float(phrase_end),
                "phrase_duration": float(phrase_duration),
                "phrase_content": {"structure_label": segment.get("label", ""), "structure_duration": duration},
            }
            cand["score"] = _cut_score(segment, cut_time, beats, role)
            candidates.append(cand)
        selected[song] = sorted(candidates, key=lambda item: item["score"], reverse=True)[:max_candidates]
    return selected


def select_session_structure_cutpoints(
    session_dir: str | Path,
    model_name: str = "harmonix-all",
    cache_dir: str | Path | None = None,
    device: str | None = None,
    max_candidates: int = 64,
    min_phrase_seconds: float = 4.0,
    max_phrase_seconds: float = 16.0,
) -> dict[str, Any]:
    session = Path(session_dir)
    structure_dir = ensure_dir(session / "structure")
    raw, metrical = _run_allinone(session, model_name=model_name, cache_dir=cache_dir, device=device)
    calibrated, boundary_debug = _calibrated_segments(session, raw, metrical)
    cuts = _cuts_from_segments(session, calibrated, metrical, max_candidates, min_phrase_seconds, max_phrase_seconds)

    write_json(structure_dir / "raw_structure_segments.json", raw)
    write_json(structure_dir / "metrical_beats.json", metrical)
    write_json(structure_dir / "calibrated_structure_segments.json", calibrated)
    write_json(structure_dir / "vocal_boundary_debug.json", boundary_debug)
    cut_dir = ensure_dir(session / "cut")
    for song in ("A", "B"):
        payload = {"song": song, "role": "A_out" if song == "A" else "B_in", "selector": "structure", "candidates": cuts[song]}
        write_json(cut_dir / f"{song}_selected_cuts.json", payload)
        write_json(cut_dir / f"{song}_vocal_cut_candidates.json", payload)
    return {"raw": raw, "metrical": metrical, "calibrated": calibrated, "boundary_debug": boundary_debug, "cuts": cuts}
