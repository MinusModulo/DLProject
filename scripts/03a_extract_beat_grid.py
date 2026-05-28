from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from vocalbridge.beat_grid import SUPPORTED_BACKENDS, beat_grid_qa, extract_beat_grid


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--backend", default="auto", choices=["beat_this", "beatnet", "essentia", "librosa", "auto"])
    args = p.parse_args()

    session = Path(args.session)
    backend_order = SUPPORTED_BACKENDS if args.backend == "auto" else (args.backend,)
    summaries = []
    for song in ("A", "B"):
        summaries.append(extract_beat_grid(str(session), song, backend_order=backend_order))
    beat_grid_qa(session, summaries)


if __name__ == "__main__":
    main()
