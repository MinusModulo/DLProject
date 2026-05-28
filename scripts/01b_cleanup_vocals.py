from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from vocalbridge.vocal_cleanup import cleanup_session_vocals


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--highpass-hz", type=float, default=90.0)
    p.add_argument("--gate-reduction-db", type=float, default=18.0)
    p.add_argument("--denoise-mode", default="auto", choices=["auto", "on", "off"])
    args = p.parse_args()
    report = cleanup_session_vocals(
        Path(args.session),
        highpass_hz=args.highpass_hz,
        gate_reduction_db=args.gate_reduction_db,
        denoise_mode=args.denoise_mode,
    )
    if report.get("status") != "ok":
        print(f"vocal cleanup failed: {report.get('failed_songs', [])}", file=sys.stderr)
        raise SystemExit(1)
    print(f"wrote {Path(args.session) / 'cleanup' / 'qa_vocal_cleanup.json'}")


if __name__ == "__main__":
    main()
