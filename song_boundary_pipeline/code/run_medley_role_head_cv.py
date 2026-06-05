from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any


def annotated_song_ids(data_dir: Path) -> list[str]:
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    return sorted(item["song_id"] for item in manifest["items"] if item.get("has_annotation"))


def make_folds(ids: list[str], k: int, seed: int) -> list[list[str]]:
    rng = random.Random(seed)
    shuffled = list(ids)
    rng.shuffle(shuffled)
    folds = [[] for _ in range(k)]
    for i, sid in enumerate(shuffled):
        folds[i % k].append(sid)
    return [sorted(fold) for fold in folds]


def f1_from_counts(tp: int, pred_count: int, gt_count: int) -> tuple[float, float, float]:
    precision = tp / max(1, pred_count)
    recall = tp / max(1, gt_count)
    f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
    return precision, recall, f1


def aggregate_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    channels: dict[str, Any] = {}
    mean_f1s = []
    mean_ps = []
    mean_rs = []
    for channel in ("entry", "exit"):
        pred = sum(int(r["test"][channel]["pred_count"]) for r in reports)
        gt = sum(int(r["test"][channel]["gt_count"]) for r in reports)
        matched = sum(int(r["test"][channel]["matched"]) for r in reports)
        p, rec, f = f1_from_counts(matched, pred, gt)
        channels[channel] = {
            "precision": p,
            "recall": rec,
            "f1": f,
            "pred_count": pred,
            "gt_count": gt,
            "matched": matched,
        }
        mean_ps.append(p)
        mean_rs.append(rec)
        mean_f1s.append(f)
    return {
        "mean_channel_precision": sum(mean_ps) / len(mean_ps),
        "mean_channel_recall": sum(mean_rs) / len(mean_rs),
        "mean_channel_f1": sum(mean_f1s) / len(mean_f1s),
        "entry": channels["entry"],
        "exit": channels["exit"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/medley_cuts_wav")
    parser.add_argument("--cache-dir", default="cache/medley_cuts_wav_mir_025")
    parser.add_argument("--base-checkpoint", default="runs/lightconv_v10/best.pt")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-script", default="code/train_medley_role_head_v10.py")
    parser.add_argument("--selection-objective", choices=["f1", "recall"], default="f1")
    parser.add_argument("--train-base", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    ids = annotated_song_ids(data_dir)
    folds = make_folds(ids, args.folds, args.seed)
    (out_root / "cv_splits.json").write_text(
        json.dumps({"seed": args.seed, "folds": [{"fold": i, "test_song_ids": fold} for i, fold in enumerate(folds)]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    reports: list[dict[str, Any]] = []
    for i, test_ids in enumerate(folds):
        run_dir = out_root / f"fold_{i:02d}"
        report_path = run_dir / "final_report.json"
        if args.resume and report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            reports.append(report)
            print(json.dumps({"fold": i, "status": "reused", "test": report["test"]}, ensure_ascii=False), flush=True)
        else:
            cmd = [
                sys.executable,
                args.train_script,
                "--data-dir",
                args.data_dir,
                "--cache-dir",
                args.cache_dir,
                "--base-checkpoint",
                args.base_checkpoint,
                "--run-dir",
                str(run_dir),
                "--test-song-ids",
                ",".join(test_ids),
                "--epochs",
                str(args.epochs),
                "--eval-every",
                "5",
                "--batch-size",
                "2",
                "--eval-batch-size",
                "2",
                "--selection-objective",
                args.selection_objective,
                "--seed",
                str(args.seed + i),
                "--device",
                args.device,
            ]
            if args.train_base:
                cmd.append("--train-base")
            print(json.dumps({"fold": i, "test_song_ids": test_ids, "cmd": cmd}, ensure_ascii=False), flush=True)
            subprocess.run(cmd, check=True)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            reports.append(report)
        print(
            json.dumps(
                {
                    "completed_folds": i + 1,
                    "fold_test": report["test"],
                    "aggregate_test": aggregate_reports(reports),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    summary = {
        "data_dir": args.data_dir,
        "cache_dir": args.cache_dir,
        "base_checkpoint": args.base_checkpoint,
        "train_base": args.train_base,
        "folds": args.folds,
        "epochs": args.epochs,
        "seed": args.seed,
        "num_annotated": len(ids),
        "selection_objective": args.selection_objective,
        "fold_reports": [
            {
                "fold": i,
                "test_song_ids": folds[i],
                "report_path": str(out_root / f"fold_{i:02d}" / "final_report.json"),
                "test": reports[i]["test"],
            }
            for i in range(len(reports))
        ],
        "aggregate_test": aggregate_reports(reports),
        "fold_mean_channel_f1_avg": sum(r["test"]["mean_channel_f1"] for r in reports) / max(1, len(reports)),
    }
    (out_root / "cv_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"cv_summary": summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
