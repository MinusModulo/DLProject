from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from vocalbridge.compatibility import score_phrase_pairs
from vocalbridge.phrase import select_phrase_candidates
from vocalbridge.vocal_cleanup import cleaned_vocal_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--score-pairs", action="store_true")
    args = p.parse_args()
    session = Path(args.session)
    for song in ("A", "B"):
        select_phrase_candidates(cleaned_vocal_path(session, song), song, session)
    score_phrase_pairs(session)


if __name__ == "__main__":
    main()
