from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from vocalbridge.cue import detect_cues


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--backend", default="cue_detr", choices=["cue_detr", "energy_fallback"])
    p.add_argument("--checkpoint", default="disco-eth/cue-detr")
    p.add_argument("--sensitivity", type=float, default=0.9)
    p.add_argument("--radius-frames", type=int, default=16)
    args = p.parse_args()
    session = Path(args.session)
    for song in ("A", "B"):
        detect_cues(
            session / "input" / f"{song}_normalized.wav",
            song,
            session,
            backend=args.backend,
            checkpoint=args.checkpoint,
            sensitivity=args.sensitivity,
            radius_frames=args.radius_frames,
        )


if __name__ == "__main__":
    main()
