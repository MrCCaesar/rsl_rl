# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Depth autoencoder and spatially indexed calibration for TrustLoco."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import nn


class DepthAE(nn.Module):
    """Clean-depth reconstruction with a 32-dimensional bottleneck."""

    def __init__(self) -> None:
        """Initialize the model and its buffers."""
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 5, padding=2),
            nn.ELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(2),
        )
        size = 64 * 13 * 21
        self.decoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(size, 32),
            nn.Linear(32, size),
            nn.Unflatten(1, (64, 13, 21)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ELU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1),
        )

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        """Compute the output for the supplied batch."""
        result = self.decoder(self.encoder(depth[:, None]))
        return functional.interpolate(result, (55, 85), mode="bilinear", align_corners=False)[:, 0]

    def features(self, depth: torch.Tensor) -> torch.Tensor:
        """Extract normalized position-specific descriptors."""
        x = functional.avg_pool2d(self.encoder(depth[:, None]), 3, 1, 1)
        x = functional.adaptive_avg_pool2d(x, (5, 5)).flatten(2).transpose(1, 2)
        return functional.normalize(x, dim=-1)


def errors(reconstruction: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """Return reconstruction and finite-difference errors per image."""
    residual = reconstruction - depth
    mse = residual.square().mean((1, 2))
    gradient = sum(residual.diff(dim=d).square().mean((1, 2)) for d in (1, 2)) * 0.5
    return torch.stack((mse, gradient), 1)


PREPROCESS = "axial-2m-crop2-bicubic-55x85-v1"


def coreset(features: torch.Tensor, candidates: int = 50000, size: int = 5000) -> torch.Tensor:
    """Select original flattened feature indices by farthest-first traversal."""
    flat = features.reshape(-1, 64)
    if not 0 < size <= candidates <= len(flat):
        raise ValueError("Invalid bank size")
    rng = torch.Generator().manual_seed(0)
    pool = torch.randperm(len(flat), generator=rng)[:candidates].to(flat.device)
    projection = torch.randn(64, 32, generator=torch.Generator().manual_seed(0)).to(flat.device) / 32**0.5
    projected = flat[pool] @ projection
    best = torch.full((candidates,), float("inf"), device=flat.device)
    selected = torch.empty(size, dtype=torch.long, device=flat.device)
    index = torch.randint(candidates, (), generator=rng, device="cpu").to(flat.device)
    for i in range(size):
        selected[i] = index
        best = torch.minimum(best, (projected - projected[index]).square().sum(1))
        best[index] = -1
        index = best.argmax()
    return pool[selected]


def patch_distance(features: torch.Tensor, bank: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Search only the reference vectors belonging to the same patch."""
    distances = []
    for i in range(25):
        candidates = bank[positions == i]
        if len(candidates) == 0:
            raise ValueError(f"Empty bank at position {i}")
        distances.append(torch.cdist(features[:, i], candidates, compute_mode="donot_use_mm_for_euclid_dist").amin(1))
    return torch.stack(distances, 1)


@torch.no_grad()
def calibrate(
    ae: DepthAE,
    bank: torch.Tensor,
    held: torch.Tensor,
    blocked: torch.Tensor,
    digest: str,
    source: str,
    candidates: int = 50000,
    size: int = 5000,
) -> dict:
    """Fit thresholds from clean held-out descriptors and fully occluded images."""
    if not source or not digest or len(blocked) == 0 or blocked.shape[1:] != (55, 85):
        raise ValueError("Missing occlusion data or provenance")
    ids = coreset(bank, candidates, size)
    vectors = bank.reshape(-1, 64)[ids]
    distances = patch_distance(held, vectors, ids % 25)
    local = torch.quantile(distances, 0.995, dim=0) * 1.05
    global_limits = torch.cat([errors(ae(x), x) for x in blocked.split(128)]).mean(0)
    return dict(
        ae=ae.state_dict(),
        bank=vectors,
        indices=ids,
        positions=ids % 25,
        local=local,
        limits=global_limits,
        checkpoint=digest,
        source=source,
        preprocess=PREPROCESS,
        seed=0,
    )


class VisualTrust(nn.Module):
    """Apply position-specific distance tests and independent whole-frame gates."""

    def __init__(self, bundle: dict, digest: str, filtered: bool = False) -> None:
        """Validate a calibration bundle against the requested policy checkpoint."""
        super().__init__()
        if bundle["checkpoint"] != digest or bundle["preprocess"] != PREPROCESS or not bundle["source"]:
            raise ValueError("Mismatched calibration provenance")
        if bundle["local"].shape != (25,) or bundle["limits"].shape != (2,):
            raise ValueError("Invalid threshold dimensions")
        thresholds = torch.cat((bundle["local"], bundle["limits"]))
        if not torch.isfinite(thresholds).all() or (thresholds <= 0).any():
            raise ValueError("Invalid thresholds")
        positions = bundle["positions"]
        if not torch.equal(positions, bundle["indices"] % 25) or positions.unique().numel() != 25:
            raise ValueError("Invalid memory positions")
        if bundle["bank"].shape != (len(positions), 64) or not torch.isfinite(bundle["bank"]).all():
            raise ValueError("Invalid reference bank")
        self.ae = DepthAE()
        self.ae.load_state_dict(bundle["ae"])
        self.ae.requires_grad_(False)
        self.filtered = filtered
        for key in ("bank", "positions", "local", "limits"):
            self.register_buffer(key, bundle[key])
        self.register_buffer("score", torch.empty(0), persistent=False)

    def reset(self, dones: torch.Tensor) -> None:
        """Forget previous gate scores at an episode boundary."""
        if self.score.numel():
            self.score[dones.bool().flatten()] = 1

    def gate(self, values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Reject strict threshold violations, immediately or with the reference filter."""
        valid = valid & values.isfinite().all(1)
        accepted = (values <= self.limits).all(1) & valid
        if not self.filtered:
            return ~accepted
        if len(self.score) != len(accepted):
            self.score = torch.ones_like(accepted, dtype=values.dtype)
        self.score.mul_(0.87).add_(accepted, alpha=0.13)
        return (self.score <= 0.5) | ~valid

    @torch.no_grad()
    def forward(self, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return visible patches and the separate global rejection indicator."""
        valid = depth.isfinite().flatten(1).all(1)
        safe = depth.masked_fill(~valid[:, None, None], 0.0)
        rejected = self.gate(errors(self.ae(safe), safe), valid)
        distance = patch_distance(self.ae.features(safe), self.bank, self.positions)
        return (distance <= self.local) & ~rejected[:, None], rejected
