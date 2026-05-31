from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio_io import cut_audio, ensure_dir, fade, read_audio, read_json, write_audio, write_json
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
    bpm_a = float(a_beats.get("bpm") or 120.0)
    cand_paths = []
    for idx, pair in enumerate(pairs):
        cand = ensure_dir(session_dir / "candidates" / f"cand_{idx:03d}")
        a = pair["A_cut"]
        b = pair["B_cut"]
        transition_bpm = float(pair.get("recommended_transition_bpm") or bpm_a or 120.0)
        beat_seconds = 60.0 / max(transition_bpm, 1e-6)
        if "recommended_gap_beats" in pair:
            gap_beats = max(0, int(pair.get("recommended_gap_beats", 4)))
        else:
            gap_beats = max(0, int(round(float(pair.get("recommended_gap_bars", 1)) * 4)))
        gap_bars = gap_beats / 4.0
        gap_seconds = gap_beats * beat_seconds
        a_seg = fade(cut_audio(a_audio, sr, a["phrase_start"], a["cut_time"]), sr)
        b_seg = fade(cut_audio(b_audio, sr, b["cut_time"], b["phrase_end"]), sr)
        channels = a_audio.shape[1]
        gap = np.zeros((int(round(sr * gap_seconds)), channels), dtype=np.float32)
        stitched = np.concatenate([a_seg, gap, b_seg], axis=0)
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
                "A_phrase": {"start": a["phrase_start"], "end": a["cut_time"], "phrase_content": a.get("phrase_content", {})},
                "B_phrase": {"start": b["cut_time"], "end": b["phrase_end"], "phrase_content": b.get("phrase_content", {})},
                "distance_to_beat": {"A": a.get("distance_to_nearest_beat"), "B": b.get("distance_to_nearest_beat")},
                "gap_bars": gap_bars,
                "gap_beats": gap_beats,
                "gap_seconds": gap_seconds,
                "beat_aligned": True,
                "target_bpm": transition_bpm,
                "pitch_shift_B": pair.get("recommended_pitch_shift_B", 0),
                "stretch_ratio_B": pair.get("recommended_stretch_ratio_B", 1.0),
                "tempo_alignment": pair.get("tempo_alignment", {}),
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
