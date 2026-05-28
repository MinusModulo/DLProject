from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from vocalbridge.ranker import rank_candidates


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args()
    print(rank_candidates(args.session))


if __name__ == "__main__":
    main()
