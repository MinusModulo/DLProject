from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .audio_io import cut_audio, ensure_dir, read_audio, read_json, write_json


def _energy(path: Path, start: float, end: float) -> float:
    audio, sr = read_audio(path, mono=True)
    seg = cut_audio(audio, sr, start, end)
    return float(np.sqrt(np.mean(seg[:, 0] ** 2))) if len(seg) else 0.0


def _mean_pitch(notes: list[dict], start: float, end: float) -> float:
    vals = [n["pitch"] for n in notes if n["end"] >= start and n["start"] <= end]
    return float(np.mean(vals)) if vals else 60.0


def score_phrase_pairs(session_dir: str | Path, top_n: int = 3) -> list[dict]:
    session_dir = Path(session_dir)
    out = ensure_dir(session_dir / "phrase_pairs")
    a_cands = read_json(session_dir / "cue" / "A_phrase_candidates.json", {}).get("candidates", [])
    b_cands = read_json(session_dir / "cue" / "B_phrase_candidates.json", {}).get("candidates", [])
    a_notes = read_json(session_dir / "melody" / "A_basic_pitch_notes.json", {}).get("notes", [])
    b_notes = read_json(session_dir / "melody" / "B_basic_pitch_notes.json", {}).get("notes", [])
    rows = []
    for a in a_cands:
        for b in b_cands:
            if a.get("vocal_activity_ratio", 0.0) < 0.12 or b.get("vocal_activity_ratio", 0.0) < 0.12:
                rows.append({
                    "A_id": a["id"],
                    "B_id": b["id"],
                    "A_phrase": a,
                    "B_phrase": b,
                    "score": -1.0,
                    "breakdown": {"melody": 0.0, "energy": 0.0, "duration": 0.0, "clap": 0.0, "artifact_penalty": 1.0},
                    "rejected": True,
                    "reason": "low_vocal_activity",
                })
                continue
            if a.get("end_activity_ratio", 1.0) < 0.08 or b.get("start_activity_ratio", 1.0) < 0.08 or b.get("leading_silence_seconds", 0.0) > 1.0:
                rows.append({
                    "A_id": a["id"],
                    "B_id": b["id"],
                    "A_phrase": a,
                    "B_phrase": b,
                    "score": -1.0,
                    "breakdown": {"melody": 0.0, "energy": 0.0, "duration": 0.0, "clap": 0.0, "artifact_penalty": 1.0},
                    "rejected": True,
                    "reason": "bad_vocal_boundary_activity",
                })
                continue
            ea = _energy(session_dir / "separation" / "A" / "vocals.wav", a["start"], a["end"])
            eb = _energy(session_dir / "separation" / "B" / "vocals.wav", b["start"], b["end"])
            pa = _mean_pitch(a_notes, a["start"], a["end"])
            pb = _mean_pitch(b_notes, b["start"], b["end"])
            melody = max(0.0, 1.0 - abs(pa - pb) / 12.0)
            energy = max(0.0, 1.0 - abs(ea - eb) / max(ea, eb, 1e-6))
            duration = max(0.0, 1.0 - abs(a["duration"] - b["duration"]) / max(a["duration"], b["duration"], 1e-6))
            activity = (a["vocal_activity_ratio"] + b["vocal_activity_ratio"]) / 2
            score = 0.34 * melody + 0.24 * energy + 0.14 * duration + 0.18 * activity + 0.1 * ((a["confidence"] + b["confidence"]) / 2)
            rows.append({"A_id": a["id"], "B_id": b["id"], "A_phrase": a, "B_phrase": b, "score": float(score), "breakdown": {"melody": melody, "energy": energy, "duration": duration, "activity": activity, "clap": 0.0}})
    rows = sorted(rows, key=lambda r: r["score"], reverse=True)
    write_json(out / "all_pairs.json", rows)
    selected = [r for r in rows if not r.get("rejected") and r["score"] > 0][:top_n]
    write_json(out / "selected_pairs.json", selected)
    with (out / "pair_score_table.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["A_id", "B_id", "score", "melody", "energy", "duration", "activity", "clap", "artifact_penalty", "rejected", "reason"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"A_id": row["A_id"], "B_id": row["B_id"], "score": row["score"], **row["breakdown"], "rejected": row.get("rejected", False), "reason": row.get("reason", "")})
    return selected
