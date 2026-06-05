from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from v10_sequence_utils import match_f1
from v10_training_utils import collect_rows, pick_peaks_with_offsets


def score_rows_recall(rows: list[dict[str, Any]], tol: float, grid_mode: str, precision_floor: float) -> dict[str, Any]:
    if grid_mode == "full":
        thresholds = np.round(np.arange(0.06, 0.86, 0.04), 3)
        min_gaps = [6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
        min_times = [3.0, 5.0, 8.0, 10.0, 11.0, 12.0]
        max_peaks_values = [10, 11, 12, 14, 16, 18, 20]
    else:
        thresholds = np.round(np.arange(0.10, 0.82, 0.06), 3)
        min_gaps = [8.0, 10.0, 12.0, 14.0, 16.0]
        min_times = [5.0, 8.0, 10.0, 11.0, 12.0]
        max_peaks_values = [10, 11, 12, 14, 16, 18]

    best_valid: dict[str, Any] | None = None
    best_unconstrained: dict[str, Any] | None = None
    for threshold in thresholds:
        for min_gap in min_gaps:
            for min_time in min_times:
                for max_peaks in max_peaks_values:
                    p_list, r_list, f_list, counts = [], [], [], []
                    for row in rows:
                        pred = pick_peaks_with_offsets(
                            row["scores"],
                            row["offsets"],
                            row["hop"],
                            min_gap,
                            float(threshold),
                            min_time,
                            int(max_peaks),
                            row["duration"],
                        )
                        p, r, f = match_f1(pred, row["gt"], tol)
                        p_list.append(p)
                        r_list.append(r)
                        f_list.append(f)
                        counts.append(len(pred))
                    rec = {
                        "threshold": float(threshold),
                        "min_gap": float(min_gap),
                        "min_time": float(min_time),
                        "max_peaks": int(max_peaks),
                        f"precision_{tol}": float(np.mean(p_list)),
                        f"recall_{tol}": float(np.mean(r_list)),
                        f"f1_{tol}": float(np.mean(f_list)),
                        "pred_count_mean": float(np.mean(counts)),
                    }
                    valid_score = (rec[f"recall_{tol}"], rec[f"f1_{tol}"], rec[f"precision_{tol}"])
                    unconstrained_score = (rec[f"f1_{tol}"], rec[f"recall_{tol}"], rec[f"precision_{tol}"])
                    if rec[f"precision_{tol}"] >= precision_floor:
                        if best_valid is None or valid_score > best_valid["_score"]:
                            best_valid = {**rec, "_score": valid_score, "met_precision_floor": True}
                    if best_unconstrained is None or unconstrained_score > best_unconstrained["_score"]:
                        best_unconstrained = {**rec, "_score": unconstrained_score, "met_precision_floor": False}
    best = best_valid if best_valid is not None else best_unconstrained
    assert best is not None
    best.pop("_score", None)
    return best


@torch.no_grad()
def evaluate_recall(
    model,
    loader: DataLoader,
    device: torch.device,
    loss_args: dict[str, float],
    grid_mode: str,
    precision_floor: float,
) -> dict[str, Any]:
    rows, loss, struct_acc = collect_rows(model, loader, device, loss_args)
    best1 = score_rows_recall(rows, tol=1.0, grid_mode=grid_mode, precision_floor=precision_floor)
    best3 = score_rows_recall(rows, tol=3.0, grid_mode="coarse", precision_floor=precision_floor)
    examples = []
    for row in rows[:8]:
        pred = pick_peaks_with_offsets(
            row["scores"],
            row["offsets"],
            row["hop"],
            best1["min_gap"],
            best1["threshold"],
            best1["min_time"],
            best1["max_peaks"],
            row["duration"],
        )
        examples.append({"gt": row["gt"], "pred": pred, "duration": row["duration"]})
    return {
        "loss": loss,
        "struct_acc": struct_acc,
        **best1,
        "f1_3.0_at_grid": best3["f1_3.0"],
        "precision_3.0_at_grid": best3["precision_3.0"],
        "recall_3.0_at_grid": best3["recall_3.0"],
        "met_precision_floor_3.0": best3["met_precision_floor"],
        "examples": examples,
    }
