from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from vocalbridge.separation import separate_song, separation_qa


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--model", default="mel_band_roformer_4stems_large")
    args = p.parse_args()
    session = Path(args.session)
    for song in ("A", "B"):
        separate_song(session / "input" / f"{song}_normalized.wav", session / "separation" / song, model=args.model)
    separation_qa(session)


if __name__ == "__main__":
    main()
