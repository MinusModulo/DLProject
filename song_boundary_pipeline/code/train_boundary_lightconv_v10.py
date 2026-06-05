from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from v10_augmentation import AugmentedOffsetFeatureDataset
from v10_recall_selection import evaluate_recall, score_rows_recall
from v10_training_utils import (
    STRUCT_CLASSES,
    OffsetFeatureDataset,
    collect_rows,
    collate,
    evaluate,
    multiscale_ssm_features,
    pick_peaks_with_offsets,
    score_rows,
    total_loss,
)


class DepthwiseDilatedBlock(nn.Module):
    def __init__(self, hidden: int, dilation: int, dropout: float, kernel_size: int = 7, expansion: int = 2):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        inner = hidden * expansion
        self.norm = nn.LayerNorm(hidden)
        self.depthwise = nn.Conv1d(
            hidden,
            hidden,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=hidden,
        )
        self.pointwise = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(hidden, inner, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(inner, hidden, kernel_size=1),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x).transpose(1, 2)
        h = self.depthwise(h)
        h = self.pointwise(h).transpose(1, 2)
        return (residual + h) * mask.unsqueeze(-1)


class LightConvOffsetBoundary(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: int = 128,
        dropout: float = 0.24,
        offset_radius: float = 1.0,
        dilations: list[int] | None = None,
        input_windows: list[int] | None = None,
        hidden_windows: list[int] | None = None,
        num_structs: int = len(STRUCT_CLASSES),
    ):
        super().__init__()
        self.input_windows = input_windows or [4, 8, 16, 32]
        self.hidden_windows = hidden_windows or [8, 16, 32]
        self.offset_radius = float(offset_radius)
        dilations = dilations or [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32]

        in_ssm = 2 * len(self.input_windows)
        hid_ssm = 2 * len(self.hidden_windows)
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim + in_ssm, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([DepthwiseDilatedBlock(hidden, dilation, dropout) for dilation in dilations])
        self.final_norm = nn.LayerNorm(hidden)
        self.hidden_ssm_proj = nn.Sequential(nn.Linear(hid_ssm, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, hidden))
        self.struct_head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_structs),
        )
        self.struct_delta_proj = nn.Sequential(nn.Linear(num_structs, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, hidden))
        head_in = hidden * 3
        self.boundary_head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.offset_head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_ssm = multiscale_ssm_features(x, mask, self.input_windows)
        h = self.input_proj(torch.cat([x, input_ssm], dim=-1)) * mask.unsqueeze(-1)
        for block in self.blocks:
            h = block(h, mask)
        h = self.final_norm(h) * mask.unsqueeze(-1)

        hidden_ssm = self.hidden_ssm_proj(multiscale_ssm_features(h, mask, self.hidden_windows))
        context = torch.cat([h, hidden_ssm], dim=-1)
        struct_logits = self.struct_head(context)
        struct_probs = torch.softmax(struct_logits, dim=-1)
        struct_delta = torch.zeros_like(struct_probs)
        struct_delta[:, 1:] = (struct_probs[:, 1:] - struct_probs[:, :-1]).abs()
        struct_delta_h = self.struct_delta_proj(struct_delta)
        head_context = torch.cat([h, hidden_ssm, struct_delta_h], dim=-1)

        boundary_logits = self.boundary_head(head_context).squeeze(-1).masked_fill(~mask, -20.0)
        offset = torch.tanh(self.offset_head(head_context).squeeze(-1)) * self.offset_radius
        offset = offset.masked_fill(~mask, 0.0)
        return boundary_logits, offset, struct_logits


def split_indices(n_items: int, split_seed: int) -> tuple[list[int], list[int]]:
    if n_items < 2:
        raise ValueError("at least two feature items are required for a train/validation split")
    rng = random.Random(split_seed)
    idx = list(range(n_items))
    rng.shuffle(idx)
    if n_items >= 60:
        n_val = max(30, len(idx) // 5)
    else:
        n_val = max(1, len(idx) // 5)
    n_val = min(n_val, n_items - 1)
    return idx[n_val:], idx[:n_val]


def summarize_rows(rows: list[dict[str, Any]], tol: float, params: dict[str, Any]) -> dict[str, Any]:
    p_list, r_list, f_list, counts = [], [], [], []
    total_pred = 0
    total_gt = 0
    total_tp = 0
    for row in rows:
        pred = pick_peaks_with_offsets(
            row["scores"],
            row["offsets"],
            float(row["hop"]),
            float(params["min_gap"]),
            float(params["threshold"]),
            float(params["min_time"]),
            int(params["max_peaks"]),
            float(row["duration"]),
        )
        gt = row["gt"]
        used: set[int] = set()
        tp = 0
        for p in pred:
            best = None
            best_dist = tol + 1.0
            for j, g in enumerate(gt):
                if j in used:
                    continue
                dist = abs(float(p) - float(g))
                if dist <= tol and dist < best_dist:
                    best = j
                    best_dist = dist
            if best is not None:
                used.add(best)
                tp += 1
        precision = tp / max(1, len(pred))
        recall = tp / max(1, len(gt))
        f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
        p_list.append(precision)
        r_list.append(recall)
        f_list.append(f1)
        counts.append(len(pred))
        total_pred += len(pred)
        total_gt += len(gt)
        total_tp += tp
    micro_p = total_tp / max(1, total_pred)
    micro_r = total_tp / max(1, total_gt)
    micro_f1 = 2.0 * micro_p * micro_r / max(1e-9, micro_p + micro_r)
    return {
        "macro_precision": float(np.mean(p_list)),
        "macro_recall": float(np.mean(r_list)),
        "macro_f1": float(np.mean(f_list)),
        "micro_precision": float(micro_p),
        "micro_recall": float(micro_r),
        "micro_f1": float(micro_f1),
        "pred_count_mean": float(np.mean(counts)),
        "pred_count_total": int(total_pred),
        "gt_count_total": int(total_gt),
        "matched_total": int(total_tp),
    }


def build_model_from_checkpoint(checkpoint: dict[str, Any]) -> LightConvOffsetBoundary:
    args = checkpoint.get("args", {})
    return LightConvOffsetBoundary(
        in_dim=int(checkpoint["in_dim"]),
        hidden=int(args.get("hidden", 128)),
        dropout=float(args.get("dropout", 0.24)),
        offset_radius=float(args.get("offset_radius", 1.0)),
    )


def loss_args_from_namespace(args: argparse.Namespace) -> dict[str, float]:
    return {
        "count_weight": args.count_weight,
        "focal_gamma": args.focal_gamma,
        "rank_weight": args.rank_weight,
        "struct_weight": args.struct_weight,
        "offset_weight": args.offset_weight,
    }


def write_checkpoint_report(
    checkpoint_path: Path,
    feature_dir: Path,
    out_path: Path,
    batch_size: int,
    split_seed: int,
    grid_mode: str,
    precision_floor: float,
    device: torch.device,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model_from_checkpoint(checkpoint)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    manifest = json.loads((feature_dir / "manifest.json").read_text(encoding="utf-8"))
    train_idx, val_idx = split_indices(len(manifest), split_seed)
    offset_radius = float(checkpoint.get("args", {}).get("offset_radius", 1.0))
    loss_args = checkpoint.get("loss_args", {})
    train_loader = DataLoader(
        OffsetFeatureDataset(manifest, train_idx, offset_radius),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        OffsetFeatureDataset(manifest, val_idx, offset_radius),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    train_rows, train_loss, train_struct_acc = collect_rows(model, train_loader, device, loss_args)
    val_rows, val_loss, val_struct_acc = collect_rows(model, val_loader, device, loss_args)

    selections: dict[str, Any] = {}
    for selection in ("f1", "recall"):
        tolerances: dict[str, Any] = {}
        for tol in (1.0, 3.0):
            if selection == "recall":
                best = score_rows_recall(val_rows, tol=tol, grid_mode=grid_mode, precision_floor=precision_floor)
                params = {k: best[k] for k in ["threshold", "min_gap", "min_time", "max_peaks"]}
            else:
                best = score_rows(val_rows, tol=tol, grid_mode=grid_mode)
                params = {k: best[k] for k in ["threshold", "min_gap", "min_time", "max_peaks"]}
            key = str(tol)
            tolerances[key] = {
                "params": params,
                "train": summarize_rows(train_rows, tol, params),
                "val": summarize_rows(val_rows, tol, params),
            }
        selections[selection] = {"tolerances": tolerances}

    report = {
        "method": "lightconv_v10_depthwise_dilated",
        "checkpoint": str(checkpoint_path),
        "feature_dir": str(feature_dir),
        "device": str(device),
        "split_seed": split_seed,
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "train_struct_acc": train_struct_acc,
        "val_struct_acc": val_struct_acc,
        "param_count": int(checkpoint.get("param_count", 0)),
        "checkpoint_metrics": checkpoint.get("metrics", {}),
        "selections": selections,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-dir", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.24)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--weight-decay", type=float, default=4e-3)
    parser.add_argument("--count-weight", type=float, default=0.035)
    parser.add_argument("--focal-gamma", type=float, default=1.45)
    parser.add_argument("--rank-weight", type=float, default=0.03)
    parser.add_argument("--struct-weight", type=float, default=0.035)
    parser.add_argument("--offset-weight", type=float, default=0.18)
    parser.add_argument("--offset-radius", type=float, default=1.0)
    parser.add_argument("--noise-std", type=float, default=0.04)
    parser.add_argument("--time-mask-prob", type=float, default=0.55)
    parser.add_argument("--time-mask-max", type=int, default=48)
    parser.add_argument("--freq-mask-prob", type=float, default=0.45)
    parser.add_argument("--freq-mask-max", type=int, default=8)
    parser.add_argument("--channel-drop-prob", type=float, default=0.04)
    parser.add_argument("--gain-std", type=float, default=0.08)
    parser.add_argument("--shift-prob", type=float, default=0.45)
    parser.add_argument("--shift-max-frames", type=int, default=8)
    parser.add_argument("--selection-objective", choices=["f1", "recall"], default="f1")
    parser.add_argument("--recall-min-precision", type=float, default=0.46)
    parser.add_argument("--seed", type=int, default=150)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--grid-mode", choices=["coarse", "full"], default="coarse")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--eval-checkpoint")
    parser.add_argument("--eval-out")
    args = parser.parse_args()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    feature_dir = Path(args.feature_dir)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_checkpoint:
        out_path = Path(args.eval_out) if args.eval_out else run_dir / "final_report.json"
        report = write_checkpoint_report(
            checkpoint_path=Path(args.eval_checkpoint),
            feature_dir=feature_dir,
            out_path=out_path,
            batch_size=args.batch_size,
            split_seed=args.split_seed,
            grid_mode=args.grid_mode,
            precision_floor=args.recall_min_precision,
            device=device,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    random.seed(args.split_seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    manifest = json.loads((feature_dir / "manifest.json").read_text(encoding="utf-8"))
    train_idx, val_idx = split_indices(len(manifest), args.split_seed)
    sample = torch.load(manifest[0]["path"], map_location="cpu", weights_only=False)
    in_dim = int(sample["x"].shape[1])
    hop = float(sample["hop_seconds"])
    random.seed(args.seed)

    model = LightConvOffsetBoundary(
        in_dim=in_dim,
        hidden=args.hidden,
        dropout=args.dropout,
        offset_radius=args.offset_radius,
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_args = loss_args_from_namespace(args)

    train_loader = DataLoader(
        AugmentedOffsetFeatureDataset(
            manifest,
            train_idx,
            args.offset_radius,
            noise_std=args.noise_std,
            time_mask_prob=args.time_mask_prob,
            time_mask_max=args.time_mask_max,
            freq_mask_prob=args.freq_mask_prob,
            freq_mask_max=args.freq_mask_max,
            channel_drop_prob=args.channel_drop_prob,
            gain_std=args.gain_std,
            shift_prob=args.shift_prob,
            shift_max_frames=args.shift_max_frames,
        ),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        OffsetFeatureDataset(manifest, val_idx, args.offset_radius),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    best_score: tuple[float, float, float] | None = None
    history: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y, seg_y, offset_y, offset_mask, mask, _, _, _ in train_loader:
            x = x.to(device)
            y = y.to(device)
            seg_y = seg_y.to(device)
            offset_y = offset_y.to(device)
            offset_mask = offset_mask.to(device)
            mask = mask.to(device)
            opt.zero_grad(set_to_none=True)
            boundary_logits, offsets, struct_logits = model(x, mask)
            loss = total_loss(boundary_logits, offsets, struct_logits, y, seg_y, offset_y, offset_mask, mask, loss_args)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        scheduler.step()

        if args.selection_objective == "recall":
            metrics = evaluate_recall(model, val_loader, device, loss_args, args.grid_mode, args.recall_min_precision)
            score = (float(metrics["recall_1.0"]), float(metrics["f1_1.0"]), float(metrics["precision_1.0"]))
        else:
            metrics = evaluate(model, val_loader, device, loss_args, args.grid_mode)
            score = (float(metrics["f1_1.0"]), float(metrics["recall_1.0"]), float(metrics["precision_1.0"]))

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "hop": hop,
            "lr": float(scheduler.get_last_lr()[0]),
            "param_count": int(param_count),
            **metrics,
        }
        history.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "examples"}, ensure_ascii=False), flush=True)
        if best_score is None or score > best_score:
            best_score = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "in_dim": in_dim,
                    "hop": hop,
                    "metrics": metrics,
                    "loss_args": loss_args,
                    "model_class": "LightConvOffsetBoundary",
                    "struct_classes": STRUCT_CLASSES,
                    "param_count": int(param_count),
                    "selection_objective": args.selection_objective,
                },
                run_dir / "best.pt",
            )
            (run_dir / "best_examples.json").write_text(json.dumps(metrics["examples"], ensure_ascii=False, indent=2), encoding="utf-8")
        (run_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    torch.save(
        {
            "model": model.state_dict(),
            "args": vars(args),
            "in_dim": in_dim,
            "hop": hop,
            "loss_args": loss_args,
            "param_count": int(param_count),
        },
        run_dir / "last.pt",
    )
    write_checkpoint_report(
        checkpoint_path=run_dir / "best.pt",
        feature_dir=feature_dir,
        out_path=run_dir / "final_report.json",
        batch_size=args.batch_size,
        split_seed=args.split_seed,
        grid_mode=args.grid_mode,
        precision_floor=args.recall_min_precision,
        device=device,
    )


if __name__ == "__main__":
    main()
