from __future__ import annotations

import csv
from pathlib import Path

from .audio_io import ensure_dir, read_json, write_json


def rank_candidates(session_dir: str | Path) -> dict:
    session_dir = Path(session_dir)
    out = ensure_dir(session_dir / "ranking")
    rows = []
    for sample in sorted((session_dir / "candidates").glob("cand_*/sample_*")):
        qa = read_json(sample / "qa.json", {})
        if not qa:
            continue
        clipping_penalty = min(1.0, qa.get("clipping_fraction", 0.0) * 200)
        silence_penalty = 1.0 if qa.get("rms", 0.0) < 0.005 else 0.0
        loudness = max(0.0, 1.0 - abs(qa.get("loudness_proxy", -18.0) + 16.0) / 24.0)
        gap = min(1.0, qa.get("rms", 0.0) * 12.0)
        cand_meta = read_json(sample.parent / "metadata.json", {})
        pair_score = float(cand_meta.get("pair_score", 0.0)) if cand_meta.get("cut_pair_mode") else 0.0
        score = (
            0.45 * pair_score
            + 0.20 * loudness
            + 0.20 * gap
            + 0.15 * min(1.0, qa.get("vocal_to_accomp_ratio", 1.0) / 4.0)
            - clipping_penalty
            - silence_penalty
        )
        mixed_rel = (sample / "mixed.wav").relative_to(session_dir)
        rows.append({"candidate": str(sample.relative_to(session_dir)), "path": str(mixed_rel), "score": float(score), "pair_score": pair_score, "clipping_penalty": clipping_penalty, "loudness": loudness, "gap_fill_score": gap})
    rows = sorted(rows, key=lambda r: r["score"], reverse=True)
    with (out / "all_candidate_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["candidate", "path", "score", "pair_score", "clipping_penalty", "loudness", "gap_fill_score"])
        writer.writeheader()
        writer.writerows(rows)
    if not rows:
        best_payload = {
            "status": "failed",
            "reason": "no_mixed_candidates",
            "best_candidate_path": "",
            "score": None,
            "breakdown": {},
        }
        write_json(out / "best_candidate.json", best_payload)
        raise RuntimeError(f"No mixed candidate files found under {session_dir / 'candidates'}")
    best = rows[0]
    best_payload = {"status": "ok", "best_candidate_path": best.get("path", ""), "score": best.get("score"), "breakdown": best}
    write_json(out / "best_candidate.json", best_payload)
    return best_payload
