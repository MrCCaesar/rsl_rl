# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Weight sharing for mirror-equivariant affine maps."""

from __future__ import annotations

import copy
import math
import torch
import torch.nn as nn
from collections.abc import Iterator, Sequence

from rsl_rl.modules._se_pair_ops import TRITON_AVAILABLE, _PairNorm, _PairProduct, _PairTransform
from rsl_rl.modules.mirror import MirrorSpec
from rsl_rl.modules.mlp import ResidualMLP, _ResidualBlock
from rsl_rl.modules.se_execution import CudaExecution, SequentialExecution
from rsl_rl.utils import resolve_nn_activation


class SELinear(nn.Module):
    """Affine map with adjacent mirror pairs on its input or output axis."""

    __constants__ = ("transpose",)

    def __init__(self, input_spec: MirrorSpec, output_spec: MirrorSpec, bias: bool = True) -> None:
        """Store one independent row or column per pair and one bias per orbit."""
        super().__init__()
        n, m = len(input_spec), len(output_spec)
        if not n or not m:
            raise ValueError("SELinear requires non-empty input and output representations.")
        self.paired_input = input_spec.is_paired()
        self.transpose = not output_spec.is_paired()
        if self.transpose and not self.paired_input:
            raise ValueError("SELinear requires paired hidden features on at least one side.")
        paired_dim, other = (n, output_spec) if self.transpose else (m, input_spec)
        self.register_buffer("indices", torch.tensor(other.permutation), persistent=False)
        self.register_buffer("signs", torch.tensor(other.signs, dtype=torch.get_default_dtype()), persistent=False)
        self.weight = nn.Parameter(torch.empty(paired_dim // 2, len(other)))
        bias_dim = m // 2
        if bias and self.transpose:
            bias_dim, slots = output_spec.orbit_slots()
            self.register_buffer("bias_indices", torch.tensor(slots), persistent=False)
            signs = torch.where(self.indices < torch.arange(m), self.signs, 1.0)
            self.register_buffer("bias_signs", signs, persistent=False)
        self.bias = nn.Parameter(torch.empty(bias_dim)) if bias else None
        bound = n**-0.5
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def expanded(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Materialize differentiable weights in standard linear-layer layout."""
        if self.paired_input and not self.transpose:
            reflected = self.weight.unflatten(1, (-1, 2)).flip(-1).flatten(1)
        else:
            reflected = self.weight.index_select(1, self.indices) * self.signs
        weight = torch.stack((self.weight, reflected), dim=1).flatten(0, 1)
        bias = self.bias
        if self.transpose:
            weight = weight.t()
            if bias is not None:
                bias = nn.functional.pad(bias, (0, 1)).index_select(0, self.bias_indices) * self.bias_signs
        elif bias is not None:
            bias = bias.repeat_interleave(2)
        return weight, bias

    @torch.no_grad()
    def init_scale_head(self, action_dim: int, bias: float) -> None:
        """Initialize the unsigned scale outputs following the signed action means."""
        if self.bias is None:
            raise ValueError("Scale head initialization requires a bias.")
        if self.transpose:
            self.weight[:, action_dim:].zero_()
            self.bias.index_fill_(0, self.bias_indices[action_dim:], bias)
        else:
            self.weight[action_dim // 2 :].zero_()
            self.bias[action_dim // 2 :].fill_(bias)

    @torch.no_grad()
    def normalize_rows(self) -> None:
        """Normalize expanded rows without constructing the full weight matrix."""
        if self.transpose:
            squared = self.weight.square().sum(dim=0)
            norms = (squared + squared.index_select(0, self.indices)).sqrt()
            self.weight.div_(norms.clamp_min_(1e-8))
        else:
            self.weight.copy_(nn.functional.normalize(self.weight, dim=1, eps=1e-8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the expanded map."""
        return nn.functional.linear(x, *self.expanded())

    @torch.no_grad()
    def materialize(self) -> nn.Linear:
        """Copy the expanded parameters into a standard inference layer."""
        weight, bias = self.expanded()
        layer = nn.Linear(
            weight.size(1), weight.size(0), bias=bias is not None, device=weight.device, dtype=weight.dtype
        )
        layer.weight.copy_(weight)
        if bias is not None:
            layer.bias.copy_(bias)
        return layer


class SEMLP(SequentialExecution, nn.Sequential):
    """Mirror-equivariant MLP with paired hidden features."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int | Sequence[int],
        *,
        input_spec: MirrorSpec,
        output_spec: MirrorSpec,
        hidden_dims: Sequence[int] = (256, 256, 256),
        activation: str = "elu",
    ) -> None:
        """Build equivariant hidden layers and a signed or invariant readout."""
        if input_dim != len(input_spec) or (
            output_dim if isinstance(output_dim, int) else math.prod(output_dim)
        ) != len(output_spec):
            raise ValueError("Mirror specification does not match the network dimensions.")
        if not hidden_dims:
            raise ValueError("SEMLP requires at least one paired hidden layer.")
        layers = []
        current = input_spec
        for width in hidden_dims:
            hidden = MirrorSpec.paired(input_dim if width == -1 else width)
            layers.extend([SELinear(current, hidden), resolve_nn_activation(activation)])
            current = hidden
        layers.append(SELinear(current, output_spec))
        if not isinstance(output_dim, int):
            layers.append(nn.Unflatten(-1, tuple(output_dim)))
        super().__init__(*layers)

    @property
    def output_layer(self) -> SELinear:
        """The final affine map."""
        return next(layer for layer in reversed(list(self)) if isinstance(layer, SELinear))

    def _inference_weights(self) -> tuple[torch.Tensor, ...]:
        return tuple(t for layer in self if isinstance(layer, SELinear) for t in layer.expanded())

    def _inference(self, weights: tuple[torch.Tensor, ...], x: torch.Tensor) -> torch.Tensor:
        it = iter(weights)
        for layer in self:
            x = nn.functional.linear(x, next(it), next(it)) if isinstance(layer, SELinear) else layer(x)
        return x


class SEBatchNorm1d(nn.BatchNorm1d):
    """Batch normalization with the moments of the batch and its reflection."""

    def __init__(self, spec: MirrorSpec, momentum: float = 0.01) -> None:
        """Share scales and reflect offsets according to the feature signs."""
        super().__init__(len(spec), momentum=momentum)
        self.register_buffer("indices", torch.tensor(spec.permutation), persistent=False)
        self.register_buffer("signs", torch.tensor(spec.signs, dtype=torch.get_default_dtype()), persistent=False)

    def _affine(self) -> tuple[torch.Tensor, torch.Tensor]:
        scale = (self.weight + self.weight.index_select(0, self.indices)) * 0.5
        offset = (self.bias + self.signs * self.bias.index_select(0, self.indices)) * 0.5
        return scale, offset

    def _stats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            not self.training
            and torch.is_grad_enabled()
            and (x.requires_grad or self.weight.requires_grad or self.bias.requires_grad)
        ):
            return self.running_mean.clone(), self.running_var.clone()
        return self.running_mean, self.running_var

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize a matrix of features without duplicating the samples."""
        if x.ndim != 2:
            raise ValueError("SEBatchNorm1d expects a batch of feature vectors.")
        scale, offset = self._affine()
        if not self.training:
            mean, var = self._stats(x)
            return nn.functional.batch_norm(x, mean, var, scale, offset, False, eps=self.eps)
        values = x.to(self.running_mean.dtype)
        var, mean = torch.var_mean(values, dim=0, correction=0)
        other = mean.index_select(0, self.indices) * self.signs
        var = (var + var.index_select(0, self.indices)) * 0.5 + ((mean - other) * 0.5).square()
        mean = (mean + other) * 0.5
        with torch.no_grad():
            self.num_batches_tracked.add_(1)
            self.running_mean.lerp_(mean, self.momentum)
            count = 2 * x.shape[0]
            self.running_var.lerp_(var * (count / (count - 1)), self.momentum)
        return ((values - mean) * (scale * torch.rsqrt(var + self.eps)) + offset).to(x.dtype)

    @torch.no_grad()
    def materialize(self) -> nn.BatchNorm1d:
        """Freeze the affine constraints into a regular inference layer."""
        layer = nn.BatchNorm1d(
            self.num_features, eps=self.eps, momentum=self.momentum, device=self.weight.device, dtype=self.weight.dtype
        )
        layer.load_state_dict(self.state_dict())
        scale, offset = self._affine()
        layer.weight.copy_(scale)
        layer.bias.copy_(offset)
        return layer.eval()


class SERMSNorm(nn.RMSNorm):
    """RMS normalization with equal scale on adjacent mirror partners."""

    def __init__(self, width: int) -> None:
        """Initialize the final normalization of a paired hidden stream."""
        if width <= 0 or width % 2:
            raise ValueError("SERMSNorm requires a positive even width.")
        super().__init__(width, eps=1e-6)

    def _scale(self) -> torch.Tensor:
        return self.weight.reshape(-1, 2).mean(-1).repeat_interleave(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the shared scale to both members of each pair."""
        return nn.functional.rms_norm(x, self.normalized_shape, self._scale(), self.eps)

    @torch.no_grad()
    def materialize(self) -> nn.RMSNorm:
        """Export a standard RMS normalization layer."""
        layer = nn.RMSNorm(self.normalized_shape, eps=self.eps, device=self.weight.device, dtype=self.weight.dtype)
        layer.weight.copy_(self._scale())
        return layer


class ResidualSEMLP(CudaExecution, ResidualMLP):
    """FlashSAC residual MLP with constrained affine maps and normalization."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int | tuple[int, ...] | list[int],
        *,
        input_spec: MirrorSpec,
        output_spec: MirrorSpec,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        expansion: int = 4,
        batch_norm_momentum: float = 0.01,
    ) -> None:
        """Build the residual network with mirror-equivariant layers."""
        nn.Module.__init__(self)
        self.output_shape = (output_dim,) if isinstance(output_dim, int) else tuple(output_dim)
        if not self.output_shape or len(input_spec) != input_dim or len(output_spec) != math.prod(self.output_shape):
            raise ValueError("ResidualSEMLP mirror dimensions must match the input and output.")
        hidden = MirrorSpec.paired(hidden_dim)
        wide = MirrorSpec.paired(hidden_dim * expansion)

        self.input_norm = SEBatchNorm1d(input_spec, batch_norm_momentum)
        self.input_layer = SELinear(input_spec, hidden, bias=False)
        self.blocks = nn.ModuleList([
            _ResidualBlock(
                SELinear(hidden, wide, bias=False),
                SEBatchNorm1d(wide, batch_norm_momentum),
                SELinear(wide, hidden, bias=False),
                SEBatchNorm1d(hidden, batch_norm_momentum),
            )
            for _ in range(num_blocks)
        ])
        self.output_norm = SERMSNorm(hidden_dim)
        self.output_layer = SELinear(hidden, output_spec)

        for layer in self.modules():
            if isinstance(layer, SELinear):
                nn.init.orthogonal_(layer.weight)
        nn.init.zeros_(self.output_layer.bias)
        self.normalize_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the residual network with fixed-shape CUDA replay when available."""
        fallback = (
            not TRITON_AVAILABLE
            or not x.is_cuda
            or torch.compiler.is_compiling()
            or torch.is_autocast_enabled()
            or x.dtype != torch.float32
            or self.input_layer.weight.dtype != x.dtype
            or torch.cuda.current_device() != x.device.index
            or not 0 < math.prod(x.shape[:-1]) <= 8192
            or any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks for m in self.modules())
        )
        return self._execute(x, fallback=fallback)

    def _eager(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x)

    def _replay_state(self) -> tuple:
        return tuple(
            (
                m.training,
                m.momentum,
                m.eps,
                m.running_mean.data_ptr(),
                m.running_var.data_ptr(),
                m.num_batches_tracked.data_ptr(),
            )
            for m in self.modules()
            if isinstance(m, SEBatchNorm1d)
        )

    def _block_weights(self) -> Iterator[torch.Tensor]:
        """Diagonalize each mirrored 2x2 weight block into two independent half-width maps."""
        for block in self.blocks:
            for layer in (block.linear1, block.linear2):
                yield _PairTransform.apply(layer.weight, True, 0.5).view(2, layer.weight.size(0), -1)

    def _residual(self, x: torch.Tensor, weights: Iterator[torch.Tensor]) -> torch.Tensor:
        def stage(x: torch.Tensor, norm: SEBatchNorm1d) -> torch.Tensor:
            y = _PairProduct.apply(x, next(weights))
            return _PairNorm.apply(y, norm.weight, norm.bias, norm, norm._stats(y))

        batch = x.size(0)
        x = _PairTransform.apply(x, True, 1.0).view(2, batch, -1).transpose(1, 2)
        for block in self.blocks:
            x = x + stage(stage(x, block.norm1), block.norm2)
        return _PairTransform.apply(x.transpose(1, 2), False, 0.5).view(batch, -1)

    def _capture_forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape[:-1]
        x = self.input_layer(self.input_norm(x.flatten(0, -2)))
        x = self._residual(x, self._block_weights())
        return self.output_layer(self.output_norm(x)).unflatten(-1, self.output_shape).unflatten(0, shape)

    def _inference_weights(self) -> tuple[torch.Tensor, ...]:
        if self.input_norm.training:
            return ()
        return (
            *self.input_norm._affine(),
            self.input_layer.expanded()[0],
            *self._block_weights(),
            self.output_norm._scale(),
            *self.output_layer.expanded(),
        )

    def _inference(self, weights: tuple[torch.Tensor, ...], x: torch.Tensor) -> torch.Tensor:
        if not weights:
            return self._capture_forward(x)
        shape = x.shape[:-1]
        norm = self.input_norm
        x = nn.functional.batch_norm(
            x.flatten(0, -2), norm.running_mean, norm.running_var, weights[0], weights[1], eps=norm.eps
        )
        x = self._residual(nn.functional.linear(x, weights[2]), iter(weights[3:-3]))
        x = nn.functional.rms_norm(x, self.output_norm.normalized_shape, weights[-3], self.output_norm.eps)
        return nn.functional.linear(x, weights[-2], weights[-1]).unflatten(-1, self.output_shape).unflatten(0, shape)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        """Project independent weights using the row norms of the expanded maps."""
        super().normalize_parameters()
        for layer in self.modules():
            if isinstance(layer, SELinear):
                layer.normalize_rows()

    def materialize(self) -> ResidualMLP:
        """Keep skip connections when exporting a deterministic actor."""
        model = ResidualMLP.__new__(ResidualMLP)
        model.__setstate__(copy.deepcopy(self.__getstate__()))
        for name, layer in list(model.named_modules()):
            if isinstance(layer, (SELinear, SEBatchNorm1d, SERMSNorm)):
                model.set_submodule(name, layer.materialize())
        return model.eval()
