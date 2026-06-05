from __future__ import annotations

import random

import torch

from v10_training_utils import OffsetFeatureDataset


class AugmentedOffsetFeatureDataset(OffsetFeatureDataset):
    def __init__(
        self,
        manifest: list[dict],
        indices: list[int],
        offset_radius: float,
        noise_std: float,
        time_mask_prob: float,
        time_mask_max: int,
        freq_mask_prob: float,
        freq_mask_max: int,
        channel_drop_prob: float,
        gain_std: float,
        shift_prob: float,
        shift_max_frames: int,
    ):
        super().__init__(manifest, indices, offset_radius)
        self.noise_std = noise_std
        self.time_mask_prob = time_mask_prob
        self.time_mask_max = time_mask_max
        self.freq_mask_prob = freq_mask_prob
        self.freq_mask_max = freq_mask_max
        self.channel_drop_prob = channel_drop_prob
        self.gain_std = gain_std
        self.shift_prob = shift_prob
        self.shift_max_frames = shift_max_frames

    def _shift(self, tensors: tuple[torch.Tensor, ...], shift: int) -> tuple[torch.Tensor, ...]:
        if shift == 0:
            return tensors
        out = []
        for t in tensors:
            y = torch.zeros_like(t)
            if shift > 0:
                y[shift:] = t[:-shift]
            else:
                y[:shift] = t[-shift:]
            out.append(y)
        return tuple(out)

    def __getitem__(self, idx):
        x, y, seg_y, offset_y, offset_mask, boundaries, duration, hop = super().__getitem__(idx)

        if random.random() < self.shift_prob and self.shift_max_frames > 0:
            shift = random.randint(-self.shift_max_frames, self.shift_max_frames)
            x, y, offset_y, offset_mask_f = self._shift((x, y, offset_y, offset_mask.float()), shift)
            offset_mask = offset_mask_f.bool()
            seg_y, = self._shift((seg_y,), shift)

        if self.gain_std > 0:
            x = x * float(torch.empty(1).normal_(1.0, self.gain_std).clamp(0.75, 1.25))
        if self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std

        if random.random() < self.time_mask_prob and self.time_mask_max > 0:
            width = random.randint(4, min(self.time_mask_max, max(4, x.shape[0] // 8)))
            start = random.randint(0, max(0, x.shape[0] - width))
            x[start : start + width] = 0.0

        if random.random() < self.freq_mask_prob and self.freq_mask_max > 0:
            width = random.randint(1, min(self.freq_mask_max, x.shape[1]))
            start = random.randint(0, max(0, x.shape[1] - width))
            x[:, start : start + width] = 0.0

        if self.channel_drop_prob > 0:
            keep = torch.rand(x.shape[1]) > self.channel_drop_prob
            if keep.any():
                x = x * keep.to(x.dtype).unsqueeze(0)

        return x, y, seg_y, offset_y, offset_mask, boundaries, duration, hop
