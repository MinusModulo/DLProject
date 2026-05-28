from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .audio_io import cut_audio, ensure_dir, read_audio, read_json, write_json
from .vocal_cleanup import cleaned_vocal_path


def _energy(path: Path, start: float, end: float) -> float:
    audio, sr = read_audio(path, mono=True)
    seg = cut_audio(audio, sr, start, end)
    return float(np.sqrt(np.mean(seg[:, 0] ** 2))) if len(seg) else 0.0


def _mean_pitch(notes: list[dict], start: float, end: float) -> float | None:
    vals = [float(n["pitch"]) for n in notes if float(n.get("end", 0)) >= start and float(n.get("start", 0)) <= end]
    return float(np.mean(vals)) if vals else None


def _chroma_score(session_dir: Path, a: dict, b: dict) -> float:
    try:
        import librosa

        vals = []
        for song, cut in (("A", a), ("B", b)):
            audio, sr = read_audio(cleaned_vocal_path(session_dir, song), mono=True)
            seg = cut_audio(audio, sr, cut["phrase_start"], cut["phrase_end"])[:, 0]
            if len(seg) < sr:
                return 0.5
            chroma = librosa.feature.chroma_stft(y=seg.astype(np.float32), sr=sr)
            vals.append(np.mean(chroma, axis=1))
        denom = float(np.linalg.norm(vals[0]) * np.linalg.norm(vals[1]) + 1e-9)
        return float(np.clip(np.dot(vals[0], vals[1]) / denom, 0.0, 1.0))
    except Exception:
        return 0.5


def _tempo_alignment(bpm_a: float, bpm_b: float) -> dict:
    best = None
    for multiplier in (0.5, 1.0, 2.0):
        adjusted_b = bpm_b * multiplier
        diff = abs(bpm_a - adjusted_b) / max(bpm_a, adjusted_b, 1e-6)
        item = {
            "score": max(0.0, 1.0 - diff),
            "b_multiplier": multiplier,
            "bpm_a": bpm_a,
            "bpm_b": bpm_b,
            "aligned_bpm_b": adjusted_b,
            "transition_bpm": float((bpm_a + adjusted_b) * 0.5),
            "stretch_ratio_B": float(bpm_a / max(adjusted_b, 1e-6)),
            "relative_diff": float(diff),
        }
        if best is None or item["score"] > best["score"]:
            best = item
    return best or {"score": 0.0, "b_multiplier": 1.0, "transition_bpm": bpm_a or 120.0, "stretch_ratio_B": 1.0, "relative_diff": 1.0}


def score_cut_pairs(session_dir: str | Path, top_k: int = 5) -> dict:
    session_dir = Path(session_dir)
    out = ensure_dir(session_dir / "phrase_pairs")
    a_cuts = [c for c in read_json(session_dir / "cut" / "A_selected_cuts.json", {}).get("candidates", []) if c.get("status") == "accepted"]
    b_cuts = [c for c in read_json(session_dir / "cut" / "B_selected_cuts.json", {}).get("candidates", []) if c.get("status") == "accepted"]
    a_beats = read_json(session_dir / "beat" / "A_beats.json", {})
    b_beats = read_json(session_dir / "beat" / "B_beats.json", {})
    a_notes = read_json(session_dir / "melody" / "A_basic_pitch_notes.json", {}).get("notes", [])
    b_notes = read_json(session_dir / "melody" / "B_basic_pitch_notes.json", {}).get("notes", [])
    bpm_a = float(a_beats.get("bpm") or 120.0)
    bpm_b = float(b_beats.get("bpm") or 120.0)
    rows = []
    tempo_info = _tempo_alignment(bpm_a, bpm_b)
    for a in a_cuts:
        for b in b_cuts:
            beat = max(0.0, 1.0 - (a.get("distance_to_nearest_beat", 999.0) + b.get("distance_to_nearest_beat", 999.0)) / 1.0)
            tempo = float(tempo_info["score"])
            pa = _mean_pitch(a_notes, max(a["phrase_start"], a["cut_time"] - 4.0), a["cut_time"])
            pb = _mean_pitch(b_notes, b["cut_time"], min(b["phrase_end"], b["cut_time"] + 4.0))
            melody = 0.5 if pa is None or pb is None else max(0.0, 1.0 - abs(pa - pb) / 18.0)
            ea = _energy(cleaned_vocal_path(session_dir, "A"), a["phrase_start"], a["phrase_end"])
            eb = _energy(cleaned_vocal_path(session_dir, "B"), b["phrase_start"], b["phrase_end"])
            energy = max(0.0, 1.0 - abs(ea - eb) / max(ea, eb, 1e-6))
            vocal_boundary = (float(a.get("score", 0.0)) + float(b.get("score", 0.0))) * 0.5
            key = _chroma_score(session_dir, a, b)
            embedding = 0.5
            score = 0.18 * beat + 0.16 * tempo + 0.12 * key + 0.16 * melody + 0.14 * energy + 0.22 * vocal_boundary + 0.02 * embedding
            pair = {
                "pair_id": f"pair_{len(rows):03d}",
                "A_cut_id": a["id"],
                "B_cut_id": b["id"],
                "A_cut": a,
                "B_cut": b,
                "score": float(score),
                "breakdown": {
                    "beat": float(beat),
                    "tempo": float(tempo),
                    "key": float(key),
                    "melody": float(melody),
                    "energy": float(energy),
                    "vocal_boundary": float(vocal_boundary),
                    "embedding": float(embedding),
                },
                "tempo_alignment": tempo_info,
                "recommended_gap_bars": 1,
                "recommended_transition_bpm": float(tempo_info["transition_bpm"]),
                "recommended_stretch_ratio_B": float(tempo_info["stretch_ratio_B"]),
                "recommended_pitch_shift_B": 0,
            }
            rows.append(pair)
    rows = sorted(rows, key=lambda r: r["score"], reverse=True)
    selected = rows[:top_k]
    with (out / "cut_pair_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        fieldnames = ["pair_id", "A_cut_id", "B_cut_id", "score", "beat", "tempo", "key", "melody", "energy", "vocal_boundary", "embedding", "recommended_gap_bars", "recommended_stretch_ratio_B", "recommended_pitch_shift_B"]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "pair_id": row["pair_id"],
                    "A_cut_id": row["A_cut_id"],
                    "B_cut_id": row["B_cut_id"],
                    "score": row["score"],
                    **row["breakdown"],
                    "recommended_gap_bars": row["recommended_gap_bars"],
                    "recommended_stretch_ratio_B": row["recommended_stretch_ratio_B"],
                    "recommended_pitch_shift_B": row["recommended_pitch_shift_B"],
                }
            )
    payload = {"pairs": rows, "selected_pairs": selected}
    write_json(out / "selected_cut_pairs.json", selected)
    write_json(out / "cut_pair_scores.json", payload)
    return payload
