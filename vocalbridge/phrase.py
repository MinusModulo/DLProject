from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio_io import audio_stats, ensure_dir, read_audio, read_json, write_json


def _activity_ratio(seg: np.ndarray) -> float:
    if len(seg) == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(seg**2)))
    return float(np.mean(np.abs(seg) > max(0.01, rms * 0.45)))


def _instrumental_reference(session_dir: Path, song: str, sr: int) -> np.ndarray | None:
    stems = []
    for stem in ("drums", "bass", "other"):
        path = session_dir / "separation" / song / f"{stem}.wav"
        if path.exists():
            audio, _ = read_audio(path, target_sr=sr, mono=True)
            stems.append(audio[:, 0])
    if not stems:
        return None
    n = min(len(s) for s in stems)
    power = np.zeros(n, dtype=np.float32)
    for stem in stems:
        power += stem[:n] ** 2
    return np.sqrt(power).astype(np.float32)


def _frame_vocal_score(vocal: np.ndarray, inst: np.ndarray | None) -> tuple[float, float, float]:
    rms = float(np.sqrt(np.mean(vocal**2))) if len(vocal) else 0.0
    activity = _activity_ratio(vocal)
    if inst is None or len(inst) == 0:
        ratio = 1.0 if rms > 0.02 else 0.0
    else:
        inst_rms = float(np.sqrt(np.mean(inst[: len(vocal)] ** 2))) if len(inst) else 0.0
        ratio = rms / (inst_rms + 1e-8)
    return rms, activity, ratio


def _is_stable_vocal_frame(vocal: np.ndarray, inst: np.ndarray | None) -> bool:
    rms, activity, ratio = _frame_vocal_score(vocal, inst)
    return rms >= 0.025 and activity >= 0.12 and ratio >= 0.22


def _refine_to_vocal_boundaries(
    mono: np.ndarray,
    inst: np.ndarray | None,
    sr: int,
    start: float,
    end: float,
    song: str,
    min_duration: float,
    max_duration: float,
) -> tuple[float, float, dict]:
    original = {"original_start": start, "original_end": end}
    frame_s = 0.25
    frame_n = max(1, int(frame_s * sr))
    desired = min(max_duration, max(min_duration, end - start))

    if song == "B":
        search_end = min(end, start + 6.0)
        found = None
        t = start
        while t + frame_s <= search_end:
            i0 = int(round(t * sr))
            i1 = min(len(mono), i0 + frame_n)
            inst_frame = inst[i0:i1] if inst is not None and i0 < len(inst) else None
            if _is_stable_vocal_frame(mono[i0:i1], inst_frame):
                found = t
                break
            t += frame_s
        if found is not None:
            start = found
            end = min(len(mono) / sr, start + desired)
            original.update({"vocal_onset_seconds": found, "onset_refined": abs(found - original["original_start"]) > 1e-6})
        else:
            original.update({"vocal_onset_seconds": None, "onset_refined": False})
    else:
        search_start = max(start, end - 6.0)
        found_end = None
        t = end - frame_s
        while t >= search_start:
            i0 = max(0, int(round(t * sr)))
            i1 = min(len(mono), i0 + frame_n)
            inst_frame = inst[i0:i1] if inst is not None and i0 < len(inst) else None
            if _is_stable_vocal_frame(mono[i0:i1], inst_frame):
                found_end = min(len(mono) / sr, t + frame_s)
                break
            t -= frame_s
        if found_end is not None:
            end = found_end
            start = max(0.0, end - desired)
            original.update({"vocal_offset_seconds": found_end, "offset_refined": abs(found_end - original["original_end"]) > 1e-6})
        else:
            original.update({"vocal_offset_seconds": None, "offset_refined": False})
    return start, end, original


def select_phrase_candidates(
    vocal_path: str | Path,
    song: str,
    session_dir: str | Path,
    top: int = 4,
    min_duration: float = 4.0,
    max_duration: float = 12.0,
) -> list[dict]:
    session_dir = Path(session_dir)
    out = ensure_dir(session_dir / "cue")
    audio, sr = read_audio(vocal_path, mono=True)
    inst = _instrumental_reference(session_dir, song, sr)
    dur = audio_stats(audio, sr)["duration"]
    notes = read_json(session_dir / "melody" / f"{song}_basic_pitch_notes.json", {}).get("notes", [])
    cue = read_json(out / f"{song}_cue_detr_candidates.json", {}).get("candidates", [])
    spans = []
    if notes:
        starts = [n["start"] for n in notes]
        ends = [n["end"] for n in notes]
        note_start = max(0.0, min(starts))
        note_end = min(dur, max(ends))
        if note_end - note_start > max_duration:
            if song == "A":
                note_start = max(0.0, note_end - max_duration)
            else:
                note_end = min(dur, note_start + max_duration)
        spans.append((note_start, note_end, ["melody_boundary"]))
    for cue_point in cue:
        cue_time = float(cue_point.get("time", 0.0))
        if song == "A":
            cue_start = max(0.0, cue_time - max_duration)
            cue_end = min(dur, cue_time)
        else:
            cue_start = max(0.0, cue_time)
            cue_end = min(dur, cue_time + max_duration)
        if cue_end - cue_start >= min_duration:
            source = "cue_detr" if cue_point.get("source") == "cue_detr" else "cue_energy"
            spans.append((cue_start, cue_end, [source]))
    window = min(10.0, max(min_duration, dur * 0.08))
    hop = max(1.0, window / 4.0)
    for s in np.arange(0.0, max(0.0, dur - window) + 0.001, hop):
        spans.append((float(s), float(min(dur, s + window)), ["vocal_activity"]))
    candidates = []
    seen = set()
    for i, (start, end, sources) in enumerate(spans):
        if end - start < min_duration:
            continue
        if end - start > max_duration:
            if song == "A":
                start = max(0.0, end - max_duration)
            else:
                end = min(dur, start + max_duration)
        start, end, boundary_meta = _refine_to_vocal_boundaries(
            audio[:, 0],
            inst,
            sr,
            start,
            end,
            song,
            min_duration=min_duration,
            max_duration=max_duration,
        )
        if end - start < min_duration:
            continue
        key = (round(start, 2), round(end, 2))
        if key in seen:
            continue
        seen.add(key)
        seg = audio[int(start * sr) : int(end * sr), 0]
        rms = float(np.sqrt(np.mean(seg**2))) if len(seg) else 0.0
        edge_seconds = min(2.0, max(0.5, (end - start) * 0.2))
        edge_n = max(1, int(edge_seconds * sr))
        start_activity = _activity_ratio(seg[:edge_n])
        end_activity = _activity_ratio(seg[-edge_n:])
        leading_silence = 0.0
        if len(seg):
            frame_n = max(1, int(0.25 * sr))
            for offset in range(0, len(seg), frame_n):
                frame = seg[offset : offset + frame_n]
                if _activity_ratio(frame) >= 0.08:
                    break
                leading_silence = min((offset + len(frame)) / sr, end - start)
        candidates.append({
            "id": f"{song}_phrase_{len(candidates):03d}",
            "start": start,
            "end": end,
            "duration": end - start,
            "source": sources,
            "confidence": min(1.0, rms * 14.0 + 0.25),
            "vocal_activity_ratio": _activity_ratio(seg),
            "start_activity_ratio": start_activity,
            "end_activity_ratio": end_activity,
            "leading_silence_seconds": leading_silence,
            **boundary_meta,
            "melody_confidence": float(read_json(session_dir / "melody" / f"{song}_basic_pitch_notes.json", {}).get("mean_confidence", 0.0)),
        })
    non_silent = [
        c
        for c in candidates
        if c["vocal_activity_ratio"] >= 0.12
        and c["confidence"] >= 0.32
        and c["leading_silence_seconds"] <= 0.5
        and (c["start_activity_ratio"] >= 0.18 if song == "B" else True)
        and (c["end_activity_ratio"] >= 0.08 if song == "A" else True)
        and (c.get("vocal_onset_seconds") is not None if song == "B" else True)
        and (c.get("vocal_offset_seconds") is not None if song == "A" else True)
    ]
    if not non_silent:
        non_silent = sorted(candidates, key=lambda c: (c["vocal_activity_ratio"], c["confidence"]), reverse=True)[: max(top, 1)]
    if song == "A":
        # Prefer the latest usable vocal phrases, not literal song tail silence.
        candidates = sorted(non_silent, key=lambda c: (c["end"], c["vocal_activity_ratio"], c["confidence"]), reverse=True)[:top]
    else:
        # Prefer the first usable vocal entries, skipping instrumental intros.
        candidates = sorted(non_silent, key=lambda c: (c["start"], -c["vocal_activity_ratio"], -c["confidence"]))[:top]
    write_json(out / f"{song}_phrase_candidates.json", {"song": song, "candidates": candidates})
    return candidates
