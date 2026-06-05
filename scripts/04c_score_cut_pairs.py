from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from vocalbridge.pairwise_cut_scorer import score_cut_pairs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--mode", default="compatibility", choices=["compatibility", "energy_flow", "low_to_high", "low_to_low", "balanced"])
    p.add_argument("--gap-beats", type=int, default=None)
    p.add_argument("--context-window-seconds", type=float, default=4.0)
    args = p.parse_args()
    score_cut_pairs(
        args.session,
        top_k=args.top_k,
        mode=args.mode,
        gap_beats=args.gap_beats,
        context_window_seconds=args.context_window_seconds,
    )


if __name__ == "__main__":
    main()
