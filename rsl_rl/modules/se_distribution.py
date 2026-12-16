# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Mirror-compatible policy distributions."""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Any

from rsl_rl.modules.distribution import GaussianDistribution, SquashedGaussianDistribution
from rsl_rl.modules.mirror import MirrorSpec
from rsl_rl.modules.se_mlp import _representatives


class SEGaussianDistribution(GaussianDistribution):
    """Diagonal Gaussian with a shared scale per action orbit."""

    def __init__(self, output_dim: int, action_spec: MirrorSpec, **kwargs: Any) -> None:
        """Tie mirrored standard deviations without applying the action signs."""
        if len(action_spec) != output_dim:
            raise ValueError("Action mirror width must match the number of actions.")
        reps, slots = _representatives(MirrorSpec(action_spec.permutation, (1,) * output_dim))
        super().__init__(len(reps), **kwargs)
        self.output_dim = output_dim
        self.register_buffer("slots", torch.tensor(slots), persistent=False)

    def update(self, mlp_output: torch.Tensor) -> None:
        """Expand each shared scale into its action coordinates."""
        if self.std_type == "scalar":
            std = self.std_param.clamp(*self.std_range)
        else:
            std = self.log_std_param.clamp(*self.log_std_range).exp()
        self._distribution = torch.distributions.Normal(mlp_output, std.index_select(0, self.slots))


class SESquashedGaussianDistribution(SquashedGaussianDistribution):
    """Squashed Gaussian with mirror-compatible affine action bounds."""

    def __init__(self, output_dim: int, action_spec: MirrorSpec, **kwargs: Any) -> None:
        """Check that action scaling and offsets commute with reflection."""
        super().__init__(output_dim, **kwargs)
        if len(action_spec) != output_dim:
            raise ValueError("Action mirror width must match the number of actions.")
        scale = self.range_scale.expand(output_dim)
        offset = self.range_offset.expand(output_dim)
        if (
            not torch.isfinite(scale).all()
            or not torch.isfinite(offset).all()
            or (scale <= 0).any()
            or not torch.equal(scale, scale[list(action_spec.permutation)])
            or not torch.equal(offset, action_spec.apply(offset))
        ):
            raise ValueError("Action range must be finite, increasing and compatible with the action mirror.")
        self.action_spec = action_spec

    @torch.no_grad()
    def init_mlp_weights(self, mlp: nn.Module) -> None:
        """Apply SAC scale-head initialization to the independent parameters."""
        if self.init_std is None:
            return
        layer = mlp.output_layer
        if layer.transpose:
            layer.weight[:, self.output_dim :].zero_()
        else:
            layer.weight[self.output_dim // 2 :].zero_()
        first = len(_representatives(self.action_spec)[0])
        layer.bias[first:].fill_(self._initial_scale_bias(self.init_std))
