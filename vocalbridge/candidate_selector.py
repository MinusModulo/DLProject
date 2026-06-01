from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .audio_io import ensure_dir, read_json, write_json


def _read_metrics_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def select_candidates(
    session_dir: str | Path,
    strategy: str = "first",
    metrics_csv: str | Path | None = None,
    top_k: int = 1,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Select generated candidates without changing the main pipeline.

    `strategy="first"` is the required conservative fallback: use the first
    mixed sample found. `strategy="composite"` ranks rows from bridge metrics.
    Future selectors can plug into this API without touching generation.
    """

    session_dir = Path(session_dir)
    out_dir = ensure_dir(out_dir or session_dir / "selection")
    strategy = strategy.lower()
    rows: list[dict[str, Any]] = []
    if metrics_csv is None:
        metrics_csv = session_dir / "bridge_metrics" / "metrics.csv"
    else:
        metrics_csv = Path(metrics_csv)
    metrics_csv = Path(metrics_csv)
    if not metrics_csv.is_absolute() and not str(metrics_csv).startswith(str(session_dir)):
        metrics_csv = session_dir / metrics_csv

    if strategy == "composite":
        metric_rows = _read_metrics_csv(metrics_csv)
        rows = sorted(
            metric_rows,
            key=lambda r: (
                _as_float(r.get("composite_score")),
                -_as_float(r.get("clipping_fraction")),
                -float(str(r.get("mostly_silence", "False")).lower() in {"true", "1", "yes"}),
            ),
            reverse=True,
        )
    else:
        for sample in sorted((session_dir / "candidates").glob("cand_*/sample_*")):
            mixed = sample / "mixed_preview.mp3"
            if not mixed.exists():
                mixed = sample / "mixed.wav"
            if mixed.exists():
                rows.append(
                    {
                        "sample_dir": str(sample),
                        "mixed_path": str(mixed),
                        "strategy_score": 0.0,
                        "status": "ok",
                    }
                )
        if not rows:
            for mixed in sorted(session_dir.glob("*/*/mixed_transition.mp3")):
                rows.append(
                    {
                        "sample_dir": str(mixed.parent),
                        "mixed_path": str(mixed),
                        "strategy_score": 0.0,
                        "status": "ok",
                    }
                )

    selected = rows[: max(1, int(top_k))]
    payload = {
        "strategy": strategy,
        "metrics_csv": str(metrics_csv),
        "top_k": int(top_k),
        "selected": selected,
        "best": selected[0] if selected else {},
    }
    write_json(out_dir / "selected_candidates.json", payload)
    return payload


def select_first_candidate(session_dir: str | Path) -> dict[str, Any]:
    return select_candidates(session_dir, strategy="first", top_k=1)
