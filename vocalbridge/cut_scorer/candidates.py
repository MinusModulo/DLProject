from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .features import AudioContext, is_active_vocal


POSITIVE_JITTERS = (-0.05, 0.0, 0.05)
OFFSET_NEGATIVES = (-2.0, -1.5, -1.0, -0.75, -0.5, -0.3, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)


def _add_candidate(
    rows: list[dict[str, Any]],
    seen: set[tuple[str, float, int]],
    base: dict[str, Any],
    t: float,
    label: int,
    source: str,
    active: bool,
    quality: float | None = None,
) -> None:
    t = round(float(t), 3)
    key = (base["query_id"], t, int(label))
    if key in seen:
        return
    seen.add(key)
    rows.append(
        {
            "candidate_id": f"{base['query_id']}_{len(rows):04d}",
            "query_id": base["query_id"],
            "song_id": base["song_id"],
            "role": base["role"],
            "time": t,
            "label": int(label),
            "quality": float(quality if quality is not None else (1.0 if label else 0.0)),
            "source": source,
            "label_time": float(base["label_time"]),
            "distance_to_label": abs(t - float(base["label_time"])),
            "active_vocal_at_candidate": bool(active),
            "vocal_path": base["vocal_path"],
            "session_dir": base["session_dir"],
            "side": base["side"],
        }
    )


def _grid_candidates(label_time: float, duration: float) -> list[float]:
    start = max(0.5, label_time - 12.0)
    end = min(duration - 0.5, label_time + 12.0)
    return [float(t) for t in np.arange(start, end + 1e-6, 0.5)]


def _activity_candidates(ctx: AudioContext, label_time: float, high: bool, limit: int = 18) -> list[float]:
    if len(ctx.env) == 0:
        return []
    mask = (ctx.env_times >= label_time - 12.0) & (ctx.env_times <= label_time + 12.0)
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        return []
    vals = ctx.env[idxs]
    order = np.argsort(vals)
    if high:
        order = order[::-1]
    picked = []
    for idx in idxs[order]:
        t = float(ctx.env_times[idx])
        if abs(t - label_time) < 0.25:
            continue
        if all(abs(t - p) >= 0.25 for p in picked):
            picked.append(t)
        if len(picked) >= limit:
            break
    return picked


def generate_query_candidates(label: dict[str, Any], ctx: AudioContext) -> list[dict[str, Any]]:
    base = {
        "song_id": label["song_id"],
        "role": label["role"],
        "label_time": float(label["time"]),
        "query_id": f"{label['song_id']}_{label['role']}",
        "vocal_path": label["vocal_path"],
        "session_dir": label["session_dir"],
        "side": label["side"],
    }
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, float, int]] = set()
    label_time = float(label["time"])

    for jitter in POSITIVE_JITTERS:
        t = label_time + jitter
        if t < 0.5 or t > ctx.duration - 0.5:
            continue
        active = is_active_vocal(ctx, t)
        # Keep the human label even if it is energetic; discard jitter positives
        # that drift into active vocal regions.
        if abs(jitter) > 1e-9 and active:
            continue
        is_exact = abs(jitter) < 1e-9
        _add_candidate(
            rows,
            seen,
            base,
            t,
            1,
            "positive_label" if is_exact else "positive_jitter_005",
            active,
            quality=1.0 if is_exact else 0.8,
        )

    for offset in OFFSET_NEGATIVES:
        t = label_time + offset
        if t < 0.5 or t > ctx.duration - 0.5:
            continue
        active = is_active_vocal(ctx, t)
        if active:
            continue
        _add_candidate(rows, seen, base, t, 0, "offset_hard_negative_nonactive", active)

    for t in _grid_candidates(label_time, ctx.duration):
        if abs(t - label_time) <= 0.12:
            continue
        active = is_active_vocal(ctx, t)
        source = "grid_negative_active" if active else "grid_negative_nonactive"
        _add_candidate(rows, seen, base, t, 0, source, active)

    for t in _activity_candidates(ctx, label_time, high=True):
        if abs(t - label_time) > 0.12:
            _add_candidate(rows, seen, base, t, 0, "active_vocal_middle_negative", True)
    for t in _activity_candidates(ctx, label_time, high=False):
        if abs(t - label_time) > 0.12:
            _add_candidate(rows, seen, base, t, 0, "silence_low_content_negative", False)

    return sorted(rows, key=lambda r: (r["label"], -r["distance_to_label"], r["time"]))


def flatten_labels(annotations: dict[str, Any]) -> list[dict[str, Any]]:
    labels = []
    for song in annotations.get("songs", []):
        for cut in song.get("cuts", []):
            labels.append(cut)
    return labels
