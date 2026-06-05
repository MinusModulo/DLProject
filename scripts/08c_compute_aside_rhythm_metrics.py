from __future__ import annotations

import argparse
import glob
from pathlib import Path

import _bootstrap  # noqa: F401
from vocalbridge.rhythm_metrics import compute_aside_rhythm_metrics, compute_aside_rhythm_metrics_batch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sample-dir", action="append", default=[])
    p.add_argument("--glob", default=None, help="Glob pattern for sample dirs, for example 'outputs/.../X*/sample_00'.")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--prompt-seconds", type=float, default=2.0)
    p.add_argument("--bpm", type=float, default=120.0)
    p.add_argument("--rhythm-pattern", default="0,1,2,3")
    p.add_argument("--bar-offset-seconds", type=float, default=0.0)
    p.add_argument("--low-bins", type=int, default=16)
    args = p.parse_args()

    sample_dirs = [Path(x) for x in args.sample_dir]
    if args.glob:
        sample_dirs.extend(Path(x) for x in sorted(glob.glob(args.glob)))
    if not sample_dirs:
        raise SystemExit("provide --sample-dir or --glob")

    if len(sample_dirs) == 1 and args.out_dir is None:
        row = compute_aside_rhythm_metrics(
            sample_dirs[0],
            prompt_seconds=args.prompt_seconds,
            bpm=args.bpm,
            rhythm_pattern=args.rhythm_pattern,
            bar_offset_seconds=args.bar_offset_seconds,
            low_bins=args.low_bins,
        )
        print(row)
        return

    out_dir = args.out_dir or Path(sample_dirs[0]).parent / "aside_rhythm_metrics"
    rows = compute_aside_rhythm_metrics_batch(
        sample_dirs,
        out_dir,
        prompt_seconds=args.prompt_seconds,
        bpm=args.bpm,
        rhythm_pattern=args.rhythm_pattern,
        bar_offset_seconds=args.bar_offset_seconds,
        low_bins=args.low_bins,
    )
    print(f"computed A-side rhythm metrics for {len(rows)} samples")


if __name__ == "__main__":
    main()
