from __future__ import annotations

import torch
import torch.nn.functional as F


def _offsets(kernel_size: int, dilation: int) -> list[int]:
    radius = int(kernel_size) // 2
    return [int(i * dilation) for i in range(-radius, radius + 1)]


def natten1dqkrpb(q, k, rpb, kernel_size: int, dilation: int):
    offsets = _offsets(kernel_size, dilation)
    pad = max(abs(o) for o in offsets) if offsets else 0
    kp = F.pad(k, (0, 0, pad, pad), mode="replicate")
    chunks = []
    for off in offsets:
        start = pad + off
        neigh = kp[:, :, start : start + q.shape[2], :]
        score = (q * neigh).sum(dim=-1)
        if rpb is not None:
            idx = int(kernel_size) - 1 + int(off // max(1, dilation))
            idx = max(0, min(int(rpb.shape[-1]) - 1, idx))
            score = score + rpb[:, idx][None, :, None]
        chunks.append(score)
    return torch.stack(chunks, dim=-1)


_natten1dqkrpb_impl = natten1dqkrpb


def natten1dav(attn, v, kernel_size: int, dilation: int):
    offsets = _offsets(kernel_size, dilation)
    pad = max(abs(o) for o in offsets) if offsets else 0
    vp = F.pad(v, (0, 0, pad, pad), mode="replicate")
    out = torch.zeros_like(v)
    for idx, off in enumerate(offsets):
        start = pad + off
        neigh = vp[:, :, start : start + v.shape[2], :]
        out = out + attn[..., idx].unsqueeze(-1) * neigh
    return out


_natten1dav_impl = natten1dav


def na1d_qk(q, k, kernel_size: int, dilation: int, rpb=None):
    return _natten1dqkrpb_impl(q, k, rpb, kernel_size, dilation)


def na1d_av(attn, v, kernel_size: int, dilation: int):
    return _natten1dav_impl(attn, v, kernel_size, dilation)


def natten2dqkrpb(q, k, rpb, kernel_size: int, dilation: int):
    offsets = _offsets(kernel_size, dilation)
    pad = max(abs(o) for o in offsets) if offsets else 0
    kp = F.pad(k, (0, 0, pad, pad, pad, pad), mode="replicate")
    chunks = []
    for oy in offsets:
        for ox in offsets:
            y0 = pad + oy
            x0 = pad + ox
            neigh = kp[:, :, y0 : y0 + q.shape[2], x0 : x0 + q.shape[3], :]
            score = (q * neigh).sum(dim=-1)
            if rpb is not None:
                iy = int(kernel_size) - 1 + int(oy // max(1, dilation))
                ix = int(kernel_size) - 1 + int(ox // max(1, dilation))
                iy = max(0, min(int(rpb.shape[-2]) - 1, iy))
                ix = max(0, min(int(rpb.shape[-1]) - 1, ix))
                score = score + rpb[:, iy, ix][None, :, None, None]
            chunks.append(score)
    return torch.stack(chunks, dim=-1)


_natten2dqkrpb_impl = natten2dqkrpb


def natten2dav(attn, v, kernel_size: int, dilation: int):
    offsets = _offsets(kernel_size, dilation)
    pad = max(abs(o) for o in offsets) if offsets else 0
    vp = F.pad(v, (0, 0, pad, pad, pad, pad), mode="replicate")
    out = torch.zeros_like(v)
    idx = 0
    for oy in offsets:
        for ox in offsets:
            y0 = pad + oy
            x0 = pad + ox
            neigh = vp[:, :, y0 : y0 + v.shape[2], x0 : x0 + v.shape[3], :]
            out = out + attn[..., idx].unsqueeze(-1) * neigh
            idx += 1
    return out


_natten2dav_impl = natten2dav


def na2d_qk(q, k, kernel_size: int, dilation: int, rpb=None):
    return _natten2dqkrpb_impl(q, k, rpb, kernel_size, dilation)


def na2d_av(attn, v, kernel_size: int, dilation: int):
    return _natten2dav_impl(attn, v, kernel_size, dilation)
