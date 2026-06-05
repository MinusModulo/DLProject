from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _shift_time(x: torch.Tensor, shift: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    if shift > 0:
        out[:, shift:] = x[:, :-shift]
    elif shift < 0:
        out[:, :shift] = x[:, -shift:]
    else:
        out = x
    return out


def multiscale_ssm_features(x: torch.Tensor, mask: torch.Tensor, windows: list[int]) -> torch.Tensor:
    """Return lightweight novelty features: cosine change and energy change per window."""
    masked = x * mask.unsqueeze(-1).to(x.dtype)
    feats = []
    for window in windows:
        kernel = max(1, int(window))
        smooth = F.avg_pool1d(
            masked.transpose(1, 2),
            kernel_size=2 * kernel + 1,
            stride=1,
            padding=kernel,
        ).transpose(1, 2)
        left = _shift_time(smooth, kernel)
        right = _shift_time(smooth, -kernel)
        novelty = 1.0 - F.cosine_similarity(left, right, dim=-1, eps=1e-6)
        energy = (right.norm(dim=-1) - left.norm(dim=-1)).abs()
        feats.extend([novelty, energy])
    return torch.stack(feats, dim=-1) * mask.unsqueeze(-1).to(x.dtype)


def pick_peaks(
    scores: np.ndarray,
    hop: float,
    min_gap: float,
    threshold: float,
    min_time: float,
    max_peaks: int,
) -> list[float]:
    valid = np.arange(len(scores), dtype=np.int64)
    valid = valid[valid * hop >= min_time]
    candidates = valid[scores[valid] >= threshold]
    if len(candidates) == 0:
        fallback_n = max_peaks if max_peaks > 0 else min(10, len(valid))
        candidates = valid[np.argsort(scores[valid])[-fallback_n:]]
    order = sorted(candidates, key=lambda i: float(scores[i]), reverse=True)
    min_frames = max(1, int(round(min_gap / hop)))
    chosen: list[int] = []
    for idx in order:
        if all(abs(int(idx) - prev) >= min_frames for prev in chosen):
            chosen.append(int(idx))
            if max_peaks > 0 and len(chosen) >= max_peaks:
                break
    return sorted(round(float(i) * hop, 2) for i in chosen)


def match_f1(pred: list[float], gt: list[float], tol: float) -> tuple[float, float, float]:
    used: set[int] = set()
    tp = 0
    for p in pred:
        best_idx = None
        best_dist = float(tol) + 1.0
        for idx, g in enumerate(gt):
            if idx in used:
                continue
            dist = abs(float(p) - float(g))
            if dist <= tol and dist < best_dist:
                best_idx = idx
                best_dist = dist
        if best_idx is not None:
            used.add(best_idx)
            tp += 1
    precision = tp / max(1, len(pred))
    recall = tp / max(1, len(gt))
    f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
    return precision, recall, f1
