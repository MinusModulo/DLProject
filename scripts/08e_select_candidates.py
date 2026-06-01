from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from vocalbridge.candidate_selector import select_candidates


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--strategy", default="first", choices=["first", "composite"])
    p.add_argument("--metrics-csv", default=None)
    p.add_argument("--top-k", type=int, default=1)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()
    payload = select_candidates(
        args.session,
        strategy=args.strategy,
        metrics_csv=args.metrics_csv,
        top_k=args.top_k,
        out_dir=args.out_dir,
    )
    print(payload["best"])


if __name__ == "__main__":
    main()
