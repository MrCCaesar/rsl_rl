# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Trust-conditioned attention over aligned depth and proprioceptive tokens."""

from __future__ import annotations

import torch
from torch import nn


def masked_image(depth: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    """Replace rejected pixels before any convolution."""
    mask = visible.reshape(-1, 5, 5).repeat_interleave(11, 1).repeat_interleave(17, 2)
    return depth.masked_fill(~mask, -1.0)


class TrustFusion(nn.Module):
    """One visual clock tick. Hidden state belongs to the caller."""

    def __init__(self, width: int = 57, mlp_fusion: bool = False) -> None:
        """Initialize the model and its buffers."""
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(1, 4, 5, padding=2), nn.ELU(), nn.Conv2d(4, 8, 3, padding=1), nn.ELU(), nn.AvgPool2d((11, 17))
        )
        self.project = nn.Linear(8, 8)
        self.trust = nn.Embedding(2, 8)
        self.position = nn.Linear(2, 8)
        centers = (torch.arange(5) + 0.5) / 5
        self.register_buffer("centers", torch.cartesian_prod(centers, centers))
        self.motion = nn.Sequential(nn.Linear(width * 5, 32), nn.ELU(), nn.Linear(32, 64), nn.ELU())
        if mlp_fusion:
            self.mixer = nn.Sequential(nn.Linear(33 * 8 + 26, 128), nn.ELU(), nn.Linear(128, 32))
        else:
            self.mixer = None
            self.query = nn.Sequential(nn.Linear(34, 32), nn.ELU(), nn.Linear(32, 8))
            self.attention = nn.MultiheadAttention(8, 4, batch_first=True)
            self.project_out = nn.Linear(8, 32)
        self.gru = nn.GRU(32, 128, batch_first=True)
        self.output = nn.Sequential(nn.Linear(128, 32), nn.Tanh())

    def forward(
        self,
        depth: torch.Tensor,
        history: torch.Tensor,
        visible: torch.Tensor,
        rejected: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compute the output for the supplied batch."""
        visible = visible & ~rejected.reshape(-1, 1)
        image = masked_image(depth, visible)
        visual = self.vision(image[:, None]).flatten(2).transpose(1, 2)
        visual = self.project(visual) + self.trust(visible.long()) + self.position(self.centers)
        motion = self.motion(history.flatten(1)).reshape(-1, 8, 8)
        flags = torch.cat((~rejected.reshape(-1, 1), visible), 1)
        keys = torch.cat((visual, motion), 1)
        if self.mixer is not None:
            features = self.mixer(torch.cat((keys.flatten(1), flags), 1))[:, None]
            attention = None
        else:
            query = self.query(torch.cat((motion.mean(1), flags), 1))
            padding = torch.nn.functional.pad(~visible, (0, 8), value=False)
            fused, weights = self.attention(
                query[:, None], keys, keys, key_padding_mask=padding, average_attn_weights=False
            )
            features = self.project_out(fused)
            attention = weights[:, :, 0]
        out, hidden = self.gru(features, hidden)
        return self.output(out[:, 0]), hidden, attention


class MaskSchedule:
    """Reserve fixed clear, blocked and partially blocked groups across episodes."""

    def __init__(self, n: int, device: str) -> None:
        """Initialize the model and its buffers."""
        self.group = torch.randperm(n, device=device) * 4 // n
        self.local = torch.ones(n, 25, dtype=torch.bool, device=device)
        self.ticks = 0

    def sample(self, terrain: torch.Tensor, enabled: bool) -> torch.Tensor:
        """Apply the training-only gap exemption after masking."""
        if not enabled:
            return torch.ones_like(self.local)
        if self.ticks % 30 == 0:
            ranks = torch.rand(self.local.shape, device=self.local.device).argsort(1)
            count = torch.randint(2, 16, (len(terrain), 1), device=self.local.device)
            self.local.copy_(ranks >= count)
        self.ticks += 1
        group = self.group[:, None]
        return (group == 0) | ((group >= 2) & self.local) | (terrain.reshape(-1, 1) == 2)
