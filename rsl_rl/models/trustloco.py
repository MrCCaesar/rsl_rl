# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Teacher encoders, shared action head and standalone student policy."""

from __future__ import annotations

import torch
from tensordict import TensorDict
from torch import nn

from rsl_rl.models.mlp_model import MLPModel


def split_policy(policy: torch.Tensor, width: int = 55) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the current frame and ten strictly earlier frames in chronological order."""
    if policy.ndim != 2 or policy.shape[1] != 11 * width:
        raise ValueError(f"Expected 11 frames of width {width}, got {policy.shape}")
    frames = policy.reshape(-1, 11, width)
    return frames[:, -1], frames[:, :-1]


def encoder(dims: list[int], output: nn.Module | None = None) -> nn.Sequential:
    """Build an ELU stack with an optional output activation."""
    layers = []
    for i, (left, right) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
        layers.append(nn.Linear(left, right))
        if i < len(dims) - 2:
            layers.append(nn.ELU())
    if output is not None:
        layers.append(output)
    return nn.Sequential(*layers)


class History(nn.Module):
    """Encode exactly ten prior control frames."""

    def __init__(self, width: int) -> None:
        """Initialize the model and its buffers."""
        super().__init__()
        self.input = encoder([width, 30], nn.ELU())
        self.temporal = nn.Sequential(
            nn.Conv1d(30, 20, 4, 2), nn.ELU(), nn.Conv1d(20, 10, 2), nn.ELU(), nn.Flatten(), nn.Linear(30, 20), nn.ELU()
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Compute the output for the supplied batch."""
        return self.temporal(self.input(history).transpose(1, 2))


class TrustLocoActor(MLPModel):
    """Re-evaluate only teacher features that were generated on this control step."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialize the model and its buffers."""
        super().__init__(*args, **kwargs)
        self.scan = encoder([176, 128, 64, 32], nn.Tanh())
        self.priv = encoder([41, 64, 20], nn.ELU())

        self.kl_samples: list[torch.Tensor] = []

    def get_kl_divergence(
        self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Retain the minibatch means computed by adaptive PPO."""
        kl = super().get_kl_divergence(old_params, new_params)
        self.kl_samples.append(kl.detach().mean())
        return kl

    def _get_latent_dim(self) -> int:
        return self.obs_dim + 32 + 3 + 20

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Keep sampled student features fixed during shuffled PPO replay."""
        teacher = ~obs["role_s"].flatten()
        fresh = teacher & obs["frame_new"].flatten()
        z = obs["z_used"].detach().clone()
        b = obs["b_student"].detach().clone()
        if fresh.any() and self.scan[0].weight.requires_grad:
            z[fresh] = self.scan(obs["scan"][fresh])
        if teacher.any():
            b[teacher] = self.priv(obs["priv"][teacher])
        return torch.cat((obs["current"], z, obs["v_hat"].detach(), b), 1)


class Student(nn.Module):
    """Deterministic policy with explicit GRU and feature hold state."""

    def __init__(self, head: nn.Module, modules: nn.ModuleDict, width: int) -> None:
        """Initialize the model and its buffers."""
        super().__init__()
        self.head = head
        self.history = modules["history"]
        self.estimator = modules["estimator"]
        self.fusion = modules["fusion"]
        self.width = width

    def initial_state(self, policy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Create empty hidden state and terrain hold values."""
        n = len(policy)
        return policy.new_zeros(1, n, 128), policy.new_zeros(n, 32)

    @staticmethod
    def reset(state: tuple[torch.Tensor, torch.Tensor], dones: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Clear only the rows whose episodes ended."""
        keep = ~dones.bool().reshape(-1, 1)
        return state[0] * keep, state[1] * keep

    def forward(
        self,
        policy: torch.Tensor,
        depth: torch.Tensor,
        visible: torch.Tensor,
        rejected: torch.Tensor,
        frame_new: bool,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
        """Compute the output for the supplied batch."""
        current, history = split_policy(policy, self.width)
        hidden, z = state
        attention = None
        if frame_new:
            z, hidden, attention = self.fusion(depth, history[:, -5:], visible, rejected, hidden)
        features = torch.cat((current, z, self.estimator(current), self.history(history)), 1)
        return self.head(features), (hidden, z), attention

    def as_jit(self) -> None:
        """Reject the generic flat MLP export path."""
        raise NotImplementedError("Export requires explicit recurrent state and independent visual calibration")

    as_onnx = as_jit
