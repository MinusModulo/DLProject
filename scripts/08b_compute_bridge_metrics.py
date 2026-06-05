from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from vocalbridge.bridge_metrics import compute_session_bridge_metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()
    rows = compute_session_bridge_metrics(args.session, args.out_dir)
    print(f"computed bridge metrics for {len(rows)} samples")


if __name__ == "__main__":
    main()
