from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from audio_features import extract_features, fmt_time
from v10_sequence_utils import multiscale_ssm_features
from train_boundary_lightconv_v10 import LightConvOffsetBoundary


ROLE_TO_VEC = {
    "entry": (1.0, 0.0),
    "exit": (0.0, 1.0),
    "both": (1.0, 1.0),
}


class LightConvMedleyRoleBoundary(LightConvOffsetBoundary):
    def __init__(self, *args, role_dropout: float = 0.20, **kwargs):
        super().__init__(*args, **kwargs)
        hidden = int(kwargs.get("hidden", 128))
        head_in = hidden * 3
        self.role_head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, hidden),
            nn.GELU(),
            nn.Dropout(role_dropout),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        role_logits = self.role_head(head_context).masked_fill(~mask.unsqueeze(-1), -20.0)
        return boundary_logits, offset, struct_logits, role_logits


def load_base_model(checkpoint_path: Path, device: torch.device, role_dropout: float) -> tuple[LightConvMedleyRoleBoundary, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    args = checkpoint.get("args", {})
    model_class = str(checkpoint.get("model_class", ""))
    if model_class != "LightConvOffsetBoundary":
        found = model_class or "<missing>"
        raise RuntimeError(f"expected final v10 LightConvOffsetBoundary checkpoint, got {found}")
    model = LightConvMedleyRoleBoundary(
        in_dim=int(checkpoint["in_dim"]),
        hidden=int(args.get("hidden", 128)),
        dropout=float(args.get("dropout", 0.24)),
        offset_radius=float(args.get("offset_radius", 1.0)),
        role_dropout=role_dropout,
    )
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
    allowed_missing = [name for name in missing if name.startswith("role_head.")]
    if len(allowed_missing) != len(missing) or unexpected:
        raise RuntimeError(f"checkpoint mismatch missing={missing} unexpected={unexpected}")
    model.to(device)
    return model, checkpoint


def load_medley_items(data_dir: Path) -> list[dict[str, Any]]:
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    items = []
    for item in manifest["items"]:
        if not item.get("has_annotation"):
            continue
        ann_path = data_dir / item["remote_annotation"]
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        audio_path = data_dir / item["remote_audio"]
        items.append(
            {
                "song_id": item["song_id"],
                "title": item["title"],
                "audio": str(audio_path),
                "annotation": str(ann_path),
                "cuts": ann.get("cuts", []),
            }
        )
    return items


def prepare_cache(data_dir: Path, cache_dir: Path, hop_seconds: float, refresh: bool = False) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    items = load_medley_items(data_dir)
    manifest = []
    for item in items:
        out_path = cache_dir / f"{item['song_id']}.pt"
        if refresh or not out_path.exists():
            x, duration = extract_features(Path(item["audio"]), hop_seconds)
            torch.save(
                {
                    "song_id": item["song_id"],
                    "title": item["title"],
                    "audio": item["audio"],
                    "x": torch.from_numpy(x.astype(np.float32)),
                    "duration": float(duration),
                    "hop_seconds": float(hop_seconds),
                    "cuts": item["cuts"],
                },
                out_path,
            )
        manifest.append({"song_id": item["song_id"], "path": str(out_path)})
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def make_role_targets(cuts: list[dict[str, Any]], n_frames: int, hop: float, sigma: float) -> torch.Tensor:
    targets = torch.zeros(n_frames, 2, dtype=torch.float32)
    times = torch.arange(n_frames, dtype=torch.float32) * float(hop)
    for cut in cuts:
        role = str(cut.get("role", "")).lower()
        if role not in ROLE_TO_VEC:
            continue
        t = float(cut["time"])
        bump = torch.exp(-0.5 * ((times - t) / max(sigma, 1e-4)) ** 2)
        vec = ROLE_TO_VEC[role]
        for ch, value in enumerate(vec):
            if value > 0:
                targets[:, ch] = torch.maximum(targets[:, ch], bump)
    return targets.clamp(0.0, 1.0)


class MedleyRoleDataset(Dataset):
    def __init__(self, manifest: list[dict[str, Any]], song_ids: list[str], sigma: float):
        wanted = set(song_ids)
        self.items = [item for item in manifest if item["song_id"] in wanted]
        self.sigma = sigma

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.items[idx]
        data = torch.load(item["path"], map_location="cpu", weights_only=False)
        x = data["x"].float()
        hop = float(data["hop_seconds"])
        targets = make_role_targets(data.get("cuts", []), x.shape[0], hop, self.sigma)
        return {
            "song_id": data["song_id"],
            "title": data["title"],
            "audio": data["audio"],
            "x": x,
            "targets": targets,
            "cuts": data.get("cuts", []),
            "duration": float(data["duration"]),
            "hop": hop,
        }


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = torch.tensor([item["x"].shape[0] for item in batch], dtype=torch.long)
    max_len = int(lengths.max())
    feat_dim = batch[0]["x"].shape[1]
    x = torch.zeros(len(batch), max_len, feat_dim)
    targets = torch.zeros(len(batch), max_len, 2)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for i, item in enumerate(batch):
        n = item["x"].shape[0]
        x[i, :n] = item["x"]
        targets[i, :n] = item["targets"]
        mask[i, :n] = True
    return {
        "x": x,
        "targets": targets,
        "mask": mask,
        "lengths": lengths,
        "meta": batch,
    }


def role_loss(role_logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid_logits = role_logits[mask]
    valid_targets = targets[mask]
    pos = valid_targets.mean(dim=0).clamp_min(1e-4)
    pos_weight = ((1.0 - pos) / pos).clamp(1.0, 100.0).to(role_logits.device)
    bce = F.binary_cross_entropy_with_logits(valid_logits, valid_targets, pos_weight=pos_weight)
    probs = torch.sigmoid(role_logits)
    dice_terms = []
    for ch in range(2):
        p = probs[..., ch][mask]
        y = targets[..., ch][mask]
        inter = (p * y).sum()
        denom = (p + y).sum().clamp_min(1e-6)
        dice_terms.append(1.0 - (2.0 * inter + 1.0) / (denom + 1.0))
    return bce + 0.25 * torch.stack(dice_terms).mean()


def target_times(cuts: list[dict[str, Any]], channel: str) -> list[float]:
    out = []
    for cut in cuts:
        role = str(cut.get("role", "")).lower()
        if channel == "entry" and role in {"entry", "both"}:
            out.append(float(cut["time"]))
        if channel == "exit" and role in {"exit", "both"}:
            out.append(float(cut["time"]))
    return sorted(out)


def match_count(pred: list[float], gt: list[float], tol: float) -> int:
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
    return tp


def f1_from_counts(tp: int, pred_count: int, gt_count: int) -> tuple[float, float, float]:
    precision = tp / max(1, pred_count)
    recall = tp / max(1, gt_count)
    f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
    return precision, recall, f1


def pick_peaks(scores: np.ndarray, hop: float, threshold: float, min_gap: float, min_time: float, max_peaks: int) -> list[tuple[float, float]]:
    valid = np.arange(len(scores), dtype=np.int64)
    valid = valid[valid * hop >= min_time]
    candidates = valid[scores[valid] >= threshold]
    order = sorted(candidates, key=lambda i: float(scores[i]), reverse=True)
    chosen: list[int] = []
    min_frames = max(1, int(round(min_gap / hop)))
    for idx in order:
        if all(abs(int(idx) - prev) >= min_frames for prev in chosen):
            chosen.append(int(idx))
            if max_peaks > 0 and len(chosen) >= max_peaks:
                break
    return [(round(float(i) * hop, 2), float(scores[i])) for i in sorted(chosen)]


@torch.no_grad()
def collect_song_outputs(model: LightConvMedleyRoleBoundary, dataset: MedleyRoleDataset, device: torch.device, batch_size: int) -> list[dict[str, Any]]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    model.eval()
    rows = []
    for batch in loader:
        x = batch["x"].to(device)
        mask = batch["mask"].to(device)
        _boundary_logits, _offsets, _struct_logits, role_logits = model(x, mask)
        probs = torch.sigmoid(role_logits).detach().cpu().numpy()
        masks = batch["mask"].cpu().numpy()
        for i, meta in enumerate(batch["meta"]):
            n = int(masks[i].sum())
            rows.append(
                {
                    "song_id": meta["song_id"],
                    "title": meta["title"],
                    "audio": meta["audio"],
                    "duration": meta["duration"],
                    "hop": meta["hop"],
                    "cuts": meta["cuts"],
                    "entry_scores": probs[i, :n, 0],
                    "exit_scores": probs[i, :n, 1],
                }
            )
    return rows


def predictions_for_row(row: dict[str, Any], params: dict[str, Any]) -> dict[str, list[tuple[float, float]]]:
    return {
        "entry": pick_peaks(
            row["entry_scores"],
            float(row["hop"]),
            float(params["entry_threshold"]),
            float(params["min_gap"]),
            float(params["min_time"]),
            int(params["max_peaks"]),
        ),
        "exit": pick_peaks(
            row["exit_scores"],
            float(row["hop"]),
            float(params["exit_threshold"]),
            float(params["min_gap"]),
            float(params["min_time"]),
            int(params["max_peaks"]),
        ),
    }


def summarize_outputs(rows: list[dict[str, Any]], params: dict[str, Any], tol: float) -> dict[str, Any]:
    channel_stats: dict[str, Any] = {}
    macro_f1s = []
    recalls = []
    precisions = []
    for channel in ("entry", "exit"):
        total_tp = total_pred = total_gt = 0
        song_f1 = []
        for row in rows:
            preds = [time for time, _score in predictions_for_row(row, params)[channel]]
            gt = target_times(row["cuts"], channel)
            tp = match_count(preds, gt, tol)
            p, r, f = f1_from_counts(tp, len(preds), len(gt))
            song_f1.append(f)
            total_tp += tp
            total_pred += len(preds)
            total_gt += len(gt)
        p, r, f = f1_from_counts(total_tp, total_pred, total_gt)
        channel_stats[channel] = {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "macro_song_f1": float(np.mean(song_f1) if song_f1 else 0.0),
            "pred_count": int(total_pred),
            "gt_count": int(total_gt),
            "matched": int(total_tp),
        }
        macro_f1s.append(f)
        recalls.append(r)
        precisions.append(p)
    return {
        "mean_channel_f1": float(np.mean(macro_f1s)),
        "mean_channel_precision": float(np.mean(precisions)),
        "mean_channel_recall": float(np.mean(recalls)),
        "entry": channel_stats["entry"],
        "exit": channel_stats["exit"],
    }


def grid_search_params(rows: list[dict[str, Any]], tol: float, objective: str, min_channel_precision: float) -> dict[str, Any]:
    best = None
    best_unconstrained = None
    if objective == "recall":
        thresholds = np.round(np.arange(0.05, 0.91, 0.05), 3)
        min_gaps = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
        max_peaks_values = [4, 6, 8, 10, 12, 16, 24]
    else:
        thresholds = np.round(np.arange(0.20, 0.91, 0.05), 3)
        min_gaps = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
        max_peaks_values = [4, 6, 8, 10, 12]
    for entry_threshold in thresholds:
        for exit_threshold in thresholds:
            for min_gap in min_gaps:
                for max_peaks in max_peaks_values:
                    params = {
                        "entry_threshold": float(entry_threshold),
                        "exit_threshold": float(exit_threshold),
                        "min_gap": float(min_gap),
                        "min_time": 0.0,
                        "max_peaks": int(max_peaks),
                    }
                    summary = summarize_outputs(rows, params, tol)
                    if objective == "recall":
                        pred_count = summary["entry"]["pred_count"] + summary["exit"]["pred_count"]
                        passes_precision = (
                            summary["entry"]["precision"] >= min_channel_precision
                            and summary["exit"]["precision"] >= min_channel_precision
                        )
                        if passes_precision:
                            score = (
                                summary["mean_channel_recall"],
                                summary["entry"]["recall"],
                                summary["exit"]["recall"],
                                pred_count,
                                summary["mean_channel_precision"],
                            )
                        else:
                            score = None
                        unconstrained_score = (
                            summary["mean_channel_f1"],
                            summary["mean_channel_precision"],
                            summary["mean_channel_recall"],
                        )
                        if best_unconstrained is None or unconstrained_score > best_unconstrained["score"]:
                            best_unconstrained = {"score": unconstrained_score, "params": params, "summary": summary}
                    else:
                        score = (summary["mean_channel_f1"], summary["entry"]["f1"], summary["exit"]["f1"])
                    if score is not None and (best is None or score > best["score"]):
                        best = {"score": score, "params": params, "summary": summary}
    if best is None:
        best = best_unconstrained
    assert best is not None
    return best


def merged_prediction_items(row: dict[str, Any], params: dict[str, Any], merge_window: float) -> list[dict[str, Any]]:
    channel_preds = predictions_for_row(row, params)
    events = []
    for role, preds in channel_preds.items():
        for time, score in preds:
            events.append({"time": time, "role": role, "score": score})
    events.sort(key=lambda item: item["time"])
    groups: list[list[dict[str, Any]]] = []
    for event in events:
        if groups and abs(event["time"] - np.mean([x["time"] for x in groups[-1]])) <= merge_window:
            groups[-1].append(event)
        else:
            groups.append([event])
    out = []
    for group in groups:
        roles = {x["role"] for x in group}
        role = "both" if roles == {"entry", "exit"} else next(iter(roles))
        entry_score = max([x["score"] for x in group if x["role"] == "entry"] or [0.0])
        exit_score = max([x["score"] for x in group if x["role"] == "exit"] or [0.0])
        weights = np.asarray([max(x["score"], 1e-4) for x in group], dtype=np.float32)
        times = np.asarray([x["time"] for x in group], dtype=np.float32)
        time = float((times * weights).sum() / weights.sum())
        out.append(
            {
                "time": round(time, 2),
                "time_text": fmt_time(time),
                "role": role,
                "entry_score": float(entry_score),
                "exit_score": float(exit_score),
            }
        )
    return sorted(out, key=lambda item: item["time"])


def save_predictions(rows: list[dict[str, Any]], params: dict[str, Any], out_dir: Path, merge_window: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        obj = {
            "song_id": row["song_id"],
            "title": row["title"],
            "audio": row["audio"],
            "duration": row["duration"],
            "postprocess": params,
            "predictions": merged_prediction_items(row, params, merge_window),
            "ground_truth_cuts": [
                {
                    "time": float(cut["time"]),
                    "time_text": fmt_time(float(cut["time"])),
                    "role": cut.get("role"),
                    "section": cut.get("section"),
                    "quality": cut.get("quality"),
                    "note": cut.get("note", ""),
                }
                for cut in row["cuts"]
            ],
        }
        (out_dir / f"{row['song_id']}.medley_roles.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/medley_cuts_wav")
    parser.add_argument("--cache-dir", default="cache/medley_cuts_wav_mir_025")
    parser.add_argument("--base-checkpoint", default="runs/lightconv_v10/best.pt")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--test-song-ids", default="song_22,song_24")
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument("--lr-base", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--label-sigma", type=float, default=0.45)
    parser.add_argument("--role-dropout", type=float, default=0.20)
    parser.add_argument("--hop-seconds", type=float, default=0.25)
    parser.add_argument("--match-tol", type=float, default=1.0)
    parser.add_argument("--merge-window", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--selection-objective", choices=["f1", "recall"], default="f1")
    parser.add_argument("--recall-min-channel-precision", type=float, default=0.45)
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--train-base", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = prepare_cache(Path(args.data_dir), Path(args.cache_dir), args.hop_seconds, refresh=args.refresh_cache)
    test_ids = [item.strip() for item in args.test_song_ids.split(",") if item.strip()]
    all_ids = [item["song_id"] for item in manifest]
    train_ids = [sid for sid in all_ids if sid not in set(test_ids)]
    train_ds = MedleyRoleDataset(manifest, train_ids, args.label_sigma)
    test_ds = MedleyRoleDataset(manifest, test_ids, args.label_sigma)

    model, base_checkpoint = load_base_model(Path(args.base_checkpoint), device, args.role_dropout)
    if not args.train_base:
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("role_head.")
    head_params = [p for name, p in model.named_parameters() if name.startswith("role_head.") and p.requires_grad]
    base_params = [p for name, p in model.named_parameters() if not name.startswith("role_head.") and p.requires_grad]
    param_groups = [{"params": head_params, "lr": args.lr_head}]
    if base_params:
        param_groups.append({"params": base_params, "lr": args.lr_base})
    opt = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    history = []
    best_score = None
    best_params = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            x = batch["x"].to(device)
            targets = batch["targets"].to(device)
            mask = batch["mask"].to(device)
            opt.zero_grad(set_to_none=True)
            _boundary_logits, _offsets, _struct_logits, role_logits = model(x, mask)
            loss = role_loss(role_logits, targets, mask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        row = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            train_rows = collect_song_outputs(model, train_ds, device, args.eval_batch_size)
            test_rows = collect_song_outputs(model, test_ds, device, args.eval_batch_size)
            picked = grid_search_params(train_rows, args.match_tol, args.selection_objective, args.recall_min_channel_precision)
            params = picked["params"]
            train_summary = picked["summary"]
            test_summary = summarize_outputs(test_rows, params, args.match_tol)
            row.update(
                {
                    "train_mean_f1": train_summary["mean_channel_f1"],
                    "train_mean_precision": train_summary["mean_channel_precision"],
                    "train_mean_recall": train_summary["mean_channel_recall"],
                    "train_entry_f1": train_summary["entry"]["f1"],
                    "train_entry_precision": train_summary["entry"]["precision"],
                    "train_entry_recall": train_summary["entry"]["recall"],
                    "train_exit_f1": train_summary["exit"]["f1"],
                    "train_exit_precision": train_summary["exit"]["precision"],
                    "train_exit_recall": train_summary["exit"]["recall"],
                    "test_mean_f1": test_summary["mean_channel_f1"],
                    "test_mean_precision": test_summary["mean_channel_precision"],
                    "test_mean_recall": test_summary["mean_channel_recall"],
                    "test_entry_f1": test_summary["entry"]["f1"],
                    "test_entry_precision": test_summary["entry"]["precision"],
                    "test_entry_recall": test_summary["entry"]["recall"],
                    "test_exit_f1": test_summary["exit"]["f1"],
                    "test_exit_precision": test_summary["exit"]["precision"],
                    "test_exit_recall": test_summary["exit"]["recall"],
                    "entry_threshold": params["entry_threshold"],
                    "exit_threshold": params["exit_threshold"],
                    "min_gap": params["min_gap"],
                    "max_peaks": params["max_peaks"],
                }
            )
            if best_score is None or picked["score"] > best_score:
                best_score = picked["score"]
                best_params = params
                torch.save(
                    {
                        "model": model.state_dict(),
                        "args": vars(args),
                        "in_dim": int(base_checkpoint["in_dim"]),
                        "base_checkpoint": str(args.base_checkpoint),
                        "postprocess": params,
                        "train_summary": train_summary,
                        "test_summary": test_summary,
                        "model_class": type(model).__name__,
                    },
                    run_dir / "best.pt",
                )
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        (run_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    if best_params is None:
        train_rows = collect_song_outputs(model, train_ds, device, args.eval_batch_size)
        best_params = grid_search_params(
            train_rows,
            args.match_tol,
            args.selection_objective,
            args.recall_min_channel_precision,
        )["params"]
        torch.save({"model": model.state_dict(), "args": vars(args), "postprocess": best_params}, run_dir / "best.pt")

    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    train_rows = collect_song_outputs(model, train_ds, device, args.eval_batch_size)
    test_rows = collect_song_outputs(model, test_ds, device, args.eval_batch_size)
    params = checkpoint.get("postprocess", best_params)
    report = {
        "data_dir": str(args.data_dir),
        "cache_dir": str(args.cache_dir),
        "base_checkpoint": str(args.base_checkpoint),
        "device": str(device),
        "train_song_ids": train_ids,
        "test_song_ids": test_ids,
        "role_encoding": {"entry": [1, 0], "exit": [0, 1], "both": [1, 1]},
        "role_model_class": type(model).__name__,
        "postprocess": params,
        "train": summarize_outputs(train_rows, params, args.match_tol),
        "test": summarize_outputs(test_rows, params, args.match_tol),
    }
    (run_dir / "final_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    save_predictions(train_rows, params, run_dir / "predictions" / "train", args.merge_window)
    save_predictions(test_rows, params, run_dir / "predictions" / "test", args.merge_window)
    torch.save({"model": model.state_dict(), "args": vars(args), "postprocess": params}, run_dir / "last.pt")
    print(json.dumps({"final_report": report}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
