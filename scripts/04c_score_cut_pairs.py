from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from vocalbridge.pairwise_cut_scorer import score_cut_pairs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args()
    score_cut_pairs(args.session, top_k=args.top_k)


if __name__ == "__main__":
    main()
