from __future__ import annotations

import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from v10_sequence_utils import match_f1, multiscale_ssm_features


STRUCT_CLASSES = ["other", "intro", "verse", "prechorus", "chorus", "bridge", "interlude", "ending"]
STRUCT_TO_ID = {name: i for i, name in enumerate(STRUCT_CLASSES)}


def coarse_structure(name: str) -> int:
    s = re.sub(r"[^a-z]+", "", name.lower())
    if "prechorus" in s or "orechorus" in s:
        return STRUCT_TO_ID["prechorus"]
    if "postchorus" in s or "chorus" in s:
        return STRUCT_TO_ID["chorus"]
    if "reintro" in s or "intro" in s:
        return STRUCT_TO_ID["intro"]
    if "verse" in s:
        return STRUCT_TO_ID["verse"]
    if "bridge" in s:
        return STRUCT_TO_ID["bridge"]
    if "interlude" in s:
        return STRUCT_TO_ID["interlude"]
    if "ending" in s or "outro" in s:
        return STRUCT_TO_ID["ending"]
    return STRUCT_TO_ID["other"]


def make_segment_targets(label: list[dict[str, Any]], n_frames: int, hop: float) -> torch.Tensor:
    y = torch.full((n_frames,), STRUCT_TO_ID["other"], dtype=torch.long)
    for seg in label:
        start = max(0, int(round(float(seg["onset_time"]) / 100.0 / hop)))
        end = min(n_frames, int(round(float(seg["offset_time"]) / 100.0 / hop)))
        if end > start:
            y[start:end] = coarse_structure(str(seg.get("structure", "")))
    return y


def make_offset_targets(boundaries: list[float], n_frames: int, hop: float, radius: float) -> tuple[torch.Tensor, torch.Tensor]:
    times = torch.arange(n_frames, dtype=torch.float32) * float(hop)
    if not boundaries:
        return torch.zeros(n_frames, dtype=torch.float32), torch.zeros(n_frames, dtype=torch.bool)
    b = torch.tensor(boundaries, dtype=torch.float32)
    dist = b[None, :] - times[:, None]
    nearest_idx = dist.abs().argmin(dim=1)
    offsets = dist[torch.arange(n_frames), nearest_idx]
    near = offsets.abs() <= float(radius)
    return offsets.clamp(-float(radius), float(radius)), near


class OffsetFeatureDataset(Dataset):
    def __init__(self, manifest: list[dict[str, Any]], indices: list[int], offset_radius: float):
        self.items = [manifest[i] for i in indices]
        self.offset_radius = offset_radius

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        data = torch.load(item["path"], map_location="cpu", weights_only=False)
        x = data["x"].float()
        hop = float(data["hop_seconds"])
        seg_y = make_segment_targets(data.get("label", []), x.shape[0], hop)
        offset_y, offset_mask = make_offset_targets(data["boundaries"], x.shape[0], hop, self.offset_radius)
        return (
            x,
            data["y"].float(),
            seg_y,
            offset_y,
            offset_mask,
            data["boundaries"],
            float(data["duration"]),
            hop,
        )


def collate(batch):
    lengths = torch.tensor([b[0].shape[0] for b in batch], dtype=torch.long)
    feat_dim = batch[0][0].shape[1]
    max_len = int(lengths.max())
    x = torch.zeros(len(batch), max_len, feat_dim)
    y = torch.zeros(len(batch), max_len)
    seg_y = torch.full((len(batch), max_len), -100, dtype=torch.long)
    offset_y = torch.zeros(len(batch), max_len)
    offset_mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    boundaries, durations, hops = [], [], []
    for i, (xi, yi, si, oi, omi, bi, di, hi) in enumerate(batch):
        n = xi.shape[0]
        x[i, :n] = xi
        y[i, :n] = yi
        seg_y[i, :n] = si
        offset_y[i, :n] = oi
        offset_mask[i, :n] = omi
        mask[i, :n] = True
        boundaries.append(bi)
        durations.append(di)
        hops.append(hi)
    return x, y, seg_y, offset_y, offset_mask, mask, boundaries, durations, hops


def boundary_loss(logits, targets, mask, count_weight: float, focal_gamma: float, rank_weight: float):
    probs = torch.sigmoid(logits)
    valid_targets = targets[mask]
    pos = valid_targets.mean().clamp(min=1e-4)
    pos_weight = ((1.0 - pos) / pos).clamp(1.0, 120.0)
    bce = F.binary_cross_entropy_with_logits(logits[mask], targets[mask], pos_weight=pos_weight, reduction="none")
    p_t = probs[mask] * targets[mask] + (1.0 - probs[mask]) * (1.0 - targets[mask])
    focal = ((1.0 - p_t).clamp_min(0.0) ** focal_gamma * bce).mean()

    inter = ((probs * targets) * mask).sum()
    denom = ((probs + targets) * mask).sum().clamp_min(1e-6)
    dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)

    pred_mass = (probs * mask).sum(dim=1)
    target_mass = (targets * mask).sum(dim=1)
    count = F.smooth_l1_loss(torch.log1p(pred_mass), torch.log1p(target_mass))

    rank_terms = []
    for i in range(logits.shape[0]):
        valid = mask[i]
        pos_scores = logits[i][valid & (targets[i] >= 0.40)]
        near_neg_scores = logits[i][valid & (targets[i] > 0.02) & (targets[i] < 0.20)]
        far_neg_scores = logits[i][valid & (targets[i] <= 0.02)]
        if len(pos_scores) == 0 or (len(near_neg_scores) == 0 and len(far_neg_scores) == 0):
            continue
        neg_scores = torch.cat([near_neg_scores, far_neg_scores], dim=0)
        k = min(len(pos_scores), len(neg_scores), 32)
        hard_neg = torch.topk(neg_scores, k=k).values
        pos_ref = torch.topk(pos_scores, k=k, largest=False).values
        rank_terms.append(F.relu(1.0 + hard_neg - pos_ref).mean())
    rank = torch.stack(rank_terms).mean() if rank_terms else logits.new_tensor(0.0)
    return focal + 0.35 * dice + count_weight * count + rank_weight * rank


def total_loss(
    boundary_logits,
    offsets,
    struct_logits,
    targets,
    seg_targets,
    offset_targets,
    offset_mask,
    mask,
    loss_args,
):
    b_loss = boundary_loss(
        boundary_logits,
        targets,
        mask,
        count_weight=loss_args["count_weight"],
        focal_gamma=loss_args["focal_gamma"],
        rank_weight=loss_args["rank_weight"],
    )
    s_loss = F.cross_entropy(
        struct_logits.reshape(-1, struct_logits.shape[-1]),
        seg_targets.reshape(-1),
        ignore_index=-100,
        label_smoothing=0.03,
    )
    valid_offset = offset_mask & mask
    if valid_offset.any():
        weights = targets[valid_offset].clamp_min(0.05).sqrt()
        raw = F.smooth_l1_loss(offsets[valid_offset], offset_targets[valid_offset], beta=0.15, reduction="none")
        o_loss = (raw * weights).sum() / weights.sum().clamp_min(1e-6)
    else:
        o_loss = boundary_logits.new_tensor(0.0)
    return b_loss + loss_args["struct_weight"] * s_loss + loss_args["offset_weight"] * o_loss


def pick_peaks_with_offsets(
    scores: np.ndarray,
    offsets: np.ndarray,
    hop: float,
    min_gap: float,
    threshold: float,
    min_time: float,
    max_peaks: int,
    duration: float,
) -> list[float]:
    valid = np.arange(len(scores))
    valid = valid[valid * hop >= min_time]
    candidates = valid[scores[valid] >= threshold]
    if len(candidates) == 0:
        fallback_n = max_peaks if max_peaks > 0 else 10
        candidates = valid[np.argsort(scores[valid])[-fallback_n:]]
    order = sorted(candidates, key=lambda i: float(scores[i]), reverse=True)
    chosen: list[tuple[int, float]] = []
    min_frames = max(1, int(round(min_gap / hop)))
    for idx in order:
        if all(abs(int(idx) - j) >= min_frames for j, _ in chosen):
            time = float(idx) * hop + float(offsets[idx])
            time = min(max(time, 0.0), duration)
            chosen.append((int(idx), time))
            if max_peaks > 0 and len(chosen) >= max_peaks:
                break
    return sorted(round(t, 2) for _, t in chosen)


def score_rows(rows, tol: float, grid_mode: str):
    if grid_mode == "full":
        thresholds = np.round(np.arange(0.08, 0.91, 0.04), 3)
        min_gaps = [6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
        min_times = [0.0, 3.0, 5.0, 8.0, 10.0, 11.0, 12.0]
        max_peaks_values = [0, 7, 8, 9, 10, 11, 12, 13, 14, 16]
    else:
        thresholds = np.round(np.arange(0.18, 0.86, 0.08), 3)
        min_gaps = [8.0, 10.0, 12.0, 14.0, 16.0]
        min_times = [5.0, 8.0, 10.0, 11.0, 12.0]
        max_peaks_values = [8, 9, 10, 11, 12, 14]

    best = None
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
                            threshold,
                            min_time,
                            max_peaks,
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
                    if best is None or (rec[f"f1_{tol}"], rec[f"precision_{tol}"]) > (
                        best[f"f1_{tol}"],
                        best[f"precision_{tol}"],
                    ):
                        best = rec
    return best


@torch.no_grad()
def collect_rows(model, loader, device, loss_args):
    model.eval()
    rows, losses, seg_acc = [], [], []
    for x, y, seg_y, offset_y, offset_mask, mask, boundaries, durations, hops in loader:
        x = x.to(device)
        y = y.to(device)
        seg_y = seg_y.to(device)
        offset_y = offset_y.to(device)
        offset_mask = offset_mask.to(device)
        mask = mask.to(device)
        boundary_logits, offsets, struct_logits = model(x, mask)
        losses.append(float(total_loss(boundary_logits, offsets, struct_logits, y, seg_y, offset_y, offset_mask, mask, loss_args).item()))
        valid = seg_y != -100
        seg_acc.append(float((struct_logits.argmax(dim=-1)[valid] == seg_y[valid]).float().mean().item()))
        probs = torch.sigmoid(boundary_logits).cpu().numpy()
        offs = offsets.cpu().numpy()
        masks = mask.cpu().numpy()
        for i in range(len(boundaries)):
            n = int(masks[i].sum())
            rows.append(
                {
                    "scores": probs[i, :n],
                    "offsets": offs[i, :n],
                    "gt": boundaries[i],
                    "duration": float(durations[i]),
                    "hop": float(hops[i]),
                }
            )
    return rows, float(np.mean(losses)), float(np.mean(seg_acc))


@torch.no_grad()
def evaluate(model, loader, device, loss_args, grid_mode: str):
    rows, loss, seg_acc = collect_rows(model, loader, device, loss_args)
    best1 = score_rows(rows, tol=1.0, grid_mode=grid_mode)
    best3 = score_rows(rows, tol=3.0, grid_mode="coarse")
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
    return {"loss": loss, "struct_acc": seg_acc, **best1, "f1_3.0_at_grid": best3["f1_3.0"], "examples": examples}
