from __future__ import annotations

import argparse
import time
from pathlib import Path

import _bootstrap  # noqa: F401
from vocalbridge.pipeline import run_pipeline


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--song-a", default=str(Path.home() / "Downloads" / "dd.mp3"))
    p.add_argument("--song-b", default=str(Path.home() / "Downloads" / "md.mp3"))
    p.add_argument("--session", default="")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--backend", default="anyaccomp", choices=["anyaccomp", "jasco", "fallback"])
    p.add_argument("--samples-per-vocal", type=int, default=4)
    args = p.parse_args()
    session = args.session or f"outputs/sessions/demo_{time.strftime('%Y%m%d_%H%M%S')}"
    best = run_pipeline(args.song_a, args.song_b, session, samples_per_vocal=args.samples_per_vocal, backend=args.backend)
    print(f"session: {session}")
    print(f"best: {best}")


if __name__ == "__main__":
    main()
