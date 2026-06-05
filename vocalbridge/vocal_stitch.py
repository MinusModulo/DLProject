from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio_io import cut_audio, ensure_dir, fade, read_audio, read_json, write_audio, write_json
from .drum_guide import build_transition_drum_guide
from .vocal_cleanup import cleaned_vocal_path


def _beat_aligned_gap_seconds(segment_seconds: float, bpm: float, extra_beats: int = 0) -> float:
    beat_seconds = 60.0 / bpm
    if beat_seconds <= 0:
        return 0.0
    remainder = segment_seconds % beat_seconds
    align_pad = 0.0 if remainder < 1e-3 or beat_seconds - remainder < 1e-3 else beat_seconds - remainder
    return align_pad + max(0, extra_beats) * beat_seconds


def _click_track(length: int, sr: int, bpm: float, start_seconds: float = 0.0) -> np.ndarray:
    audio = np.zeros((length, 1), dtype=np.float32)
    beat_s = 60.0 / max(bpm, 1e-6)
    click_len = max(1, int(sr * 0.025))
    t = start_seconds
    while int(t * sr) < length:
        i = int(t * sr)
        n = min(click_len, length - i)
        if n > 0:
            audio[i : i + n, 0] += np.linspace(0.7, 0.0, n, dtype=np.float32)
        t += beat_s
    return audio


def _mono(audio: np.ndarray) -> np.ndarray:
    return audio[:, 0] if audio.shape[1] == 1 else np.mean(audio, axis=1)


def _activity_edges(audio: np.ndarray, sr: int, start: float, end: float, frame_s: float = 0.05) -> dict:
    duration = max(0.0, float(end) - float(start))
    i0 = max(0, int(round(float(start) * sr)))
    i1 = min(len(audio), int(round(float(end) * sr)))
    seg = _mono(audio[i0:i1]) if i1 > i0 else np.zeros(0, dtype=np.float32)
    if len(seg) == 0 or duration <= 0.0:
        return {
            "first_active_seconds": None,
            "last_active_seconds": None,
            "leading_silence_seconds": duration,
            "trailing_silence_seconds": duration,
            "active_threshold": 0.0,
        }
    frame = max(1, int(round(sr * frame_s)))
    rms_vals = np.asarray(
        [float(np.sqrt(np.mean(seg[i : i + frame] ** 2))) for i in range(0, len(seg), frame)],
        dtype=np.float32,
    )
    abs_seg = np.abs(seg)
    rms = float(np.sqrt(np.mean(seg**2)))
    threshold = max(1e-6, min(float(np.percentile(abs_seg, 65)), max(rms * 0.35, 1e-6)))
    active = rms_vals > threshold
    min_run = max(1, int(round(0.12 / frame_s)))
    if len(active) >= min_run:
        active = np.convolve(active.astype(np.int32), np.ones(min_run, dtype=np.int32), mode="same") >= min_run
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return {
            "first_active_seconds": None,
            "last_active_seconds": None,
            "leading_silence_seconds": duration,
            "trailing_silence_seconds": duration,
            "active_threshold": float(threshold),
        }
    first = min(duration, float(idx[0]) * frame_s)
    last = min(duration, float(idx[-1] + 1) * frame_s)
    return {
        "first_active_seconds": first,
        "last_active_seconds": last,
        "leading_silence_seconds": max(0.0, first),
        "trailing_silence_seconds": max(0.0, duration - last),
        "active_threshold": float(threshold),
    }


def _refine_phrase_edge(
    audio: np.ndarray,
    sr: int,
    start: float,
    end: float,
    role: str,
    *,
    notes: list[dict] | None = None,
    max_tail_extension_s: float = 0.80,
    release_s: float = 0.10,
    sustained_release_s: float = 0.18,
    b_preroll_s: float = 0.08,
) -> tuple[np.ndarray, dict]:
    song_duration = len(audio) / sr
    original_start = max(0.0, float(start))
    original_end = min(song_duration, float(end))
    if role == "A":
        search_end = min(song_duration, original_end + max_tail_extension_s)
        search_edges = _activity_edges(audio, sr, original_start, search_end)
        sustained_note_end = None
        for note in notes or []:
            note_start = float(note.get("start", 0.0))
            note_end = float(note.get("end", 0.0))
            if note_start <= original_end + 0.08 and note_end > original_end + 0.35:
                sustained_note_end = max(float(sustained_note_end or 0.0), note_end)
        long_tail = sustained_note_end is not None
        if search_edges["last_active_seconds"] is None:
            refined_start, refined_end = original_start, original_end
        elif long_tail:
            active_end_abs = original_start + float(search_edges["last_active_seconds"])
            if sustained_note_end is not None:
                active_end_abs = max(active_end_abs, min(search_end, sustained_note_end))
            refined_start = original_start
            refined_end = min(search_end, max(active_end_abs + sustained_release_s, original_end + release_s))
        else:
            active_end_abs = original_start + float(search_edges["last_active_seconds"])
            refined_start = original_start
            if active_end_abs < original_end:
                refined_end = min(original_end, max(active_end_abs + release_s, original_start + 0.5))
            else:
                refined_end = min(search_end, original_end + release_s)
    else:
        search_start = max(0.0, original_start - 0.50)
        search_edges = _activity_edges(audio, sr, search_start, original_end)
        if search_edges["first_active_seconds"] is None:
            refined_start, refined_end = original_start, original_end
        else:
            active_start_abs = search_start + float(search_edges["first_active_seconds"])
            refined_start = max(search_start, active_start_abs - b_preroll_s)
            refined_end = original_end
            if refined_end - refined_start < min(4.0, original_end - search_start):
                refined_start = max(search_start, refined_end - min(4.0, original_end - search_start))
    refined_start = max(0.0, min(refined_start, song_duration))
    refined_end = max(refined_start, min(refined_end, song_duration))
    seg = fade(cut_audio(audio, sr, refined_start, refined_end), sr, fade_seconds=0.06)
    final_edges = _activity_edges(audio, sr, refined_start, refined_end)
    return seg, {
        "start": float(refined_start),
        "end": float(refined_end),
        "duration": float(len(seg) / sr),
        "original_start": float(original_start),
        "original_end": float(original_end),
        "edge_refinement": {
            **final_edges,
            "role": role,
            "max_tail_extension_seconds": max_tail_extension_s if role == "A" else 0.0,
            "release_seconds": release_s if role == "A" else 0.0,
            "sustained_release_seconds": sustained_release_s if role == "A" else 0.0,
            "sustained_note_end": sustained_note_end if role == "A" else None,
            "long_tail_detected": bool(long_tail) if role == "A" else False,
            "b_preroll_seconds": b_preroll_s if role == "B" else 0.0,
        },
    }


def _vocal_edge_gap(a_phrase: dict, b_phrase: dict, target_s: float = 0.25, max_gap_s: float = 0.50) -> dict:
    a_edge = a_phrase.get("edge_refinement", {})
    b_edge = b_phrase.get("edge_refinement", {})
    a_tail = float(a_edge.get("trailing_silence_seconds", 0.0) or 0.0)
    b_lead = float(b_edge.get("leading_silence_seconds", 0.0) or 0.0)
    explicit_gap = float(np.clip(target_s - a_tail - b_lead, 0.0, max_gap_s))
    return {
        "gap_mode": "vocal_edge_dynamic",
        "gap_seconds": explicit_gap,
        "target_vocal_gap_seconds": float(target_s),
        "estimated_vocal_gap_seconds": float(a_tail + explicit_gap + b_lead),
        "A_trailing_silence_seconds": a_tail,
        "B_leading_silence_seconds": b_lead,
    }


def _stitch_cut_pairs(session_dir: Path) -> list[Path]:
    pairs = read_json(session_dir / "phrase_pairs" / "selected_cut_pairs.json", [])
    if not pairs:
        return []
    a_source = cleaned_vocal_path(session_dir, "A")
    b_source = cleaned_vocal_path(session_dir, "B")
    a_audio, sr = read_audio(a_source)
    b_audio, _ = read_audio(b_source, target_sr=sr)
    a_beats = read_json(session_dir / "beat" / "A_beats.json", {})
    b_beats = read_json(session_dir / "beat" / "B_beats.json", {})
    a_notes = read_json(session_dir / "melody" / "A_basic_pitch_notes.json", {}).get("notes", [])
    bpm_a = float(a_beats.get("bpm") or 120.0)
    cand_paths = []
    for idx, pair in enumerate(pairs):
        cand = ensure_dir(session_dir / "candidates" / f"cand_{idx:03d}")
        a = pair["A_cut"]
        b = pair["B_cut"]
        transition_bpm = float(pair.get("recommended_transition_bpm") or bpm_a or 120.0)
        beat_seconds = 60.0 / max(transition_bpm, 1e-6)
        a_seg, a_phrase = _refine_phrase_edge(a_audio, sr, a["phrase_start"], a["cut_time"], "A", notes=a_notes)
        b_seg, b_phrase = _refine_phrase_edge(b_audio, sr, b["cut_time"], b["phrase_end"], "B")
        if pair.get("recommended_gap_mode") == "fixed_beats":
            gap_beats = max(0.0, float(pair.get("recommended_gap_beats", 0)))
            gap_seconds = gap_beats * beat_seconds
            gap_info = {
                "gap_mode": "fixed_beats",
                "gap_seconds": gap_seconds,
                "target_vocal_gap_seconds": None,
                "estimated_vocal_gap_seconds": None,
                "A_trailing_silence_seconds": a_phrase["edge_refinement"]["trailing_silence_seconds"],
                "B_leading_silence_seconds": b_phrase["edge_refinement"]["leading_silence_seconds"],
            }
        else:
            gap_info = _vocal_edge_gap(a_phrase, b_phrase)
            gap_seconds = float(gap_info["gap_seconds"])
            gap_beats = gap_seconds / max(beat_seconds, 1e-6)
        gap_bars = gap_seconds / max(4.0 * beat_seconds, 1e-6)
        channels = a_audio.shape[1]
        gap = np.zeros((int(round(sr * gap_seconds)), channels), dtype=np.float32)
        stitched = np.concatenate([a_seg, gap, b_seg], axis=0)
        drum_guide = build_transition_drum_guide(
            session_dir,
            cand,
            a_cut_time=float(a["cut_time"]),
            b_cut_time=float(b["cut_time"]),
            a_phrase_seconds=len(a_seg) / sr,
            b_phrase_seconds=len(b_seg) / sr,
            gap_seconds=gap_seconds,
            transition_bpm=transition_bpm,
            gap_beats=gap_beats,
            target_sr=sr,
            channels=channels,
        )
        click = _click_track(len(stitched), sr, bpm_a)
        if channels > 1:
            click = np.repeat(click, channels, axis=1)
        write_audio(cand / "A_phrase.wav", a_seg, sr)
        write_audio(cand / "B_phrase.wav", b_seg, sr)
        write_audio(cand / "stitched_vocal.wav", stitched, sr)
        write_audio(cand / "click_track.wav", click, sr)
        beat_grid = {
            "A_bpm": a_beats.get("bpm"),
            "B_bpm": b_beats.get("bpm"),
            "transition_bpm": transition_bpm,
            "tempo_alignment": pair.get("tempo_alignment", {}),
            "gap_bars": gap_bars,
            "gap_beats": gap_beats,
            "gap_seconds": gap_seconds,
            **gap_info,
            "beat_seconds": beat_seconds,
            "A_beat_backend": a_beats.get("backend"),
            "B_beat_backend": b_beats.get("backend"),
        }
        write_json(cand / "beat_grid.json", beat_grid)
        write_json(
            cand / "metadata.json",
            {
                "status": "stitched",
                "cut_pair_mode": True,
                "pair_id": pair.get("pair_id"),
                "pair_score": pair["score"],
                "pair_score_breakdown": pair.get("breakdown", {}),
                "A_cut_id": pair.get("A_cut_id"),
                "B_cut_id": pair.get("B_cut_id"),
                "A_bar_time": a.get("bar_time"),
                "B_bar_time": b.get("bar_time"),
                "A_cut_time": a.get("cut_time"),
                "B_cut_time": b.get("cut_time"),
                "A_phrase": {**a_phrase, "phrase_content": a.get("phrase_content", {})},
                "B_phrase": {**b_phrase, "phrase_content": b.get("phrase_content", {})},
                "distance_to_beat": {"A": a.get("distance_to_nearest_beat"), "B": b.get("distance_to_nearest_beat")},
                "gap_bars": gap_bars,
                "gap_beats": gap_beats,
                "gap_seconds": gap_seconds,
                **gap_info,
                "beat_aligned": gap_info["gap_mode"] == "fixed_beats",
                "target_bpm": transition_bpm,
                "pitch_shift_B": pair.get("recommended_pitch_shift_B", 0),
                "stretch_ratio_B": pair.get("recommended_stretch_ratio_B", 1.0),
                "tempo_alignment": pair.get("tempo_alignment", {}),
                "drum_guide": drum_guide,
                "vocal_sources": {"A": str(a_source), "B": str(b_source)},
                "rejected_candidates": {
                    "A": str(session_dir / "cut" / "A_vocal_cut_candidates.json"),
                    "B": str(session_dir / "cut" / "B_vocal_cut_candidates.json"),
                },
            },
        )
        cand_paths.append(cand)
    return cand_paths


def stitch_vocals(session_dir: str | Path, gap_beats: tuple[int, ...] = (0,), bpm: float = 120.0) -> list[Path]:
    session_dir = Path(session_dir)
    cut_pair_paths = _stitch_cut_pairs(session_dir)
    if cut_pair_paths:
        return cut_pair_paths
    pairs = read_json(session_dir / "phrase_pairs" / "selected_pairs.json", [])
    a_source = cleaned_vocal_path(session_dir, "A")
    b_source = cleaned_vocal_path(session_dir, "B")
    a_audio, sr = read_audio(a_source)
    b_audio, b_sr = read_audio(b_source, target_sr=sr)
    cand_paths = []
    idx = 0
    for pair in pairs:
        for beats in gap_beats:
            cand = ensure_dir(session_dir / "candidates" / f"cand_{idx:03d}")
            a = pair["A_phrase"]
            b = pair["B_phrase"]
            a_seg = fade(cut_audio(a_audio, sr, a["start"], a["end"]), sr)
            b_seg = fade(cut_audio(b_audio, sr, b["start"], b["end"]), sr)
            gap_seconds = _beat_aligned_gap_seconds(len(a_seg) / sr, bpm, extra_beats=beats)
            gap = np.zeros((int(sr * gap_seconds), a_audio.shape[1]), dtype=np.float32)
            stitched = np.concatenate([a_seg, gap, b_seg], axis=0)
            write_audio(cand / "A_phrase.wav", a_seg, sr)
            write_audio(cand / "B_phrase.wav", b_seg, sr)
            write_audio(cand / "stitched_vocal.wav", stitched, sr)
            write_json(cand / "metadata.json", {
                "status": "stitched",
                "pair_score": pair["score"],
                "A_phrase": {"start": a["start"], "end": a["end"]},
                "B_phrase": {"start": b["start"], "end": b["end"]},
                "gap_seconds": gap_seconds,
                "gap_beats": beats,
                "beat_aligned": True,
                "target_bpm": bpm,
                "pitch_shift_B": 0,
                "stretch_ratio_B": 1.0,
                "vocal_sources": {"A": str(a_source), "B": str(b_source)},
            })
            cand_paths.append(cand)
            idx += 1
    return cand_paths
