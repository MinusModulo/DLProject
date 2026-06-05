from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from vocalbridge.cut_scorer import run_dataset4_overfit_check


def main() -> None:
    p = argparse.ArgumentParser(description="Run the four-song cut scorer overfit feasibility check.")
    p.add_argument("--out", default="outputs/experiments/cut_scorer_dataset4_overfit_check")
    p.add_argument("--epochs", type=int, default=1500)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--embedding-backend", default="auto", choices=["auto", "none", "mert", "muq"])
    args = p.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    summary = run_dataset4_overfit_check(
        repo_root=repo_root,
        out_dir=args.out,
        epochs=args.epochs,
        lr=args.lr,
        hidden=args.hidden,
        seed=args.seed,
        embedding_backend=args.embedding_backend,
    )
    print(f"wrote {Path(args.out) / 'REPORT.md'}")
    print(summary["metrics"])


if __name__ == "__main__":
    main()
