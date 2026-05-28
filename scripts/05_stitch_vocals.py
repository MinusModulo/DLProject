from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from vocalbridge.vocal_stitch import stitch_vocals


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--bpm", type=float, default=120.0)
    p.add_argument("--gap-beats", type=int, nargs="+", default=[4])
    args = p.parse_args()
    stitch_vocals(args.session, gap_beats=tuple(args.gap_beats), bpm=args.bpm)


if __name__ == "__main__":
    main()
