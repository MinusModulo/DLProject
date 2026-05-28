from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from vocalbridge.melody import extract_melody, melody_qa
from vocalbridge.vocal_cleanup import cleaned_vocal_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--method", default="auto")
    args = p.parse_args()
    session = Path(args.session)
    for song in ("A", "B"):
        extract_melody(cleaned_vocal_path(session, song), song, session, method=args.method)
    melody_qa(session)


if __name__ == "__main__":
    main()
