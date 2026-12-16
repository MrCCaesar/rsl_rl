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
from typing import Any

from rsl_rl.modules.mirror import MirrorSpec
from rsl_rl.modules.mlp import ResidualMLP
from rsl_rl.modules.se_execution import CudaExecution, SequentialExecution
from rsl_rl.utils import resolve_nn_activation

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def _representatives(spec: MirrorSpec) -> tuple[list[int], list[int]]:
    unique = [i for i, j in enumerate(spec.permutation) if i < j or (i == j and spec.signs[i] == 1)]
    slots = {j: i for i, j in enumerate(unique)}
    return unique, [slots.get(min(i, j), len(unique)) for i, j in enumerate(spec.permutation)]


class SELinear(nn.Module):
    """Affine map with adjacent mirror pairs on its input or output axis."""

    def __init__(self, input_spec: MirrorSpec, output_spec: MirrorSpec, bias: bool = True) -> None:
        """Store one independent row or column per pair and one bias per orbit."""
        super().__init__()
        n, m = len(input_spec), len(output_spec)
        if not n or not m:
            raise ValueError("SELinear requires non-empty input and output representations.")
        self.paired_input = n % 2 == 0 and input_spec == MirrorSpec.paired(n)
        self.transpose = m % 2 != 0 or output_spec != MirrorSpec.paired(m)
        if self.transpose and not self.paired_input:
            raise ValueError("SELinear requires paired hidden features on at least one side.")
        other = output_spec if self.transpose else input_spec
        self.register_buffer("indices", torch.tensor(other.permutation), persistent=False)
        self.register_buffer("signs", torch.Tensor(other.signs), persistent=False)
        self.weight = nn.Parameter(torch.empty((n if self.transpose else m) // 2, len(other)))
        reps, slots = _representatives(output_spec)
        self.bias = nn.Parameter(torch.empty(len(reps))) if bias else None
        self.register_buffer("bias_indices", torch.tensor(slots), persistent=False)
        self.register_buffer(
            "bias_signs",
            torch.Tensor([
                s if i > j else 1 for i, (j, s) in enumerate(zip(output_spec.permutation, output_spec.signs))
            ]),
            persistent=False,
        )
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
        if self.bias is None:
            return weight.t() if self.transpose else weight, None
        if not self.transpose:
            return weight, self.bias.repeat_interleave(2)
        bias = nn.functional.pad(self.bias, (0, 1)).index_select(0, self.bias_indices) * self.bias_signs
        return weight.t(), bias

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


if triton is not None:

    @triton.jit
    def _pair_kernel(
        x: tl.tensor, y: tl.tensor, n: int, interleaved: tl.constexpr, scale: tl.constexpr, block: tl.constexpr
    ) -> None:
        """Convert between adjacent mirror pairs and separate sum and difference matrices."""
        idx = tl.program_id(0) * block + tl.arange(0, block)
        mask = idx < n
        a = tl.load(x + (idx * 2 if interleaved else idx), mask, 0.0)
        b = tl.load(x + (idx * 2 + 1 if interleaved else idx + n), mask, 0.0)
        tl.store(y + (idx * 2 if not interleaved else idx), (a + b) * scale, mask)
        tl.store(y + (idx * 2 + 1 if not interleaved else idx + n), (a - b) * scale, mask)

    @triton.jit
    def _pair_norm(
        x: tl.tensor,
        w: tl.tensor,
        b: tl.tensor,
        y: tl.tensor,
        mean: tl.tensor,
        var: tl.tensor,
        grad: tl.tensor,
        dw: tl.tensor,
        db: tl.tensor,
        n: int,
        h: int,
        momentum: float,
        eps: float,
        training: tl.constexpr,
        block: tl.constexpr,
    ) -> None:
        """Fuse shared batch normalization and ReLU for one mirror pair over the entire batch.

        The two channels before normalization are s+d and s-d. Their pooled mean is mean(s)
        and their pooled variance is var(s)+mean(d**2). Return the sum and difference of
        the rectified channels so the next linear map can process each independently.
        """
        i = tl.program_id(0)
        j = tl.arange(0, block)
        mask = j < n
        offset = i * n + j
        s = tl.load(x + offset, mask, 0.0)
        d = tl.load(x + h * n + offset, mask, 0.0)
        pair = 2 * i
        gamma = (tl.load(w + pair) + tl.load(w + pair + 1)) * 0.5
        beta = (tl.load(b + pair) + tl.load(b + pair + 1)) * 0.5
        if training:
            mu = tl.sum(s, 0) / n
            s = tl.where(mask, s - mu, 0.0)
            variance = tl.sum(s * s + d * d, 0) / n
            if grad is None:
                m = tl.load(mean + pair)
                v = tl.load(var + pair)
                m = m + momentum * (mu - m)
                v = v + momentum * (variance * (2 * n) / (2 * n - 1) - v)
                tl.store(mean + pair, m)
                tl.store(mean + pair + 1, m)
                tl.store(var + pair, v)
                tl.store(var + pair + 1, v)
        else:
            s = s - tl.load(mean + pair)
            variance = tl.load(var + pair)
        inv = tl.rsqrt(variance + eps)
        left = (s + d) * inv * gamma + beta
        right = (s - d) * inv * gamma + beta
        if grad is None:
            left = tl.maximum(left, 0.0)
            right = tl.maximum(right, 0.0)
            out_s = left + right
            out_d = left - right
        else:
            gs = tl.load(grad + offset, mask, 0.0)
            gd = tl.load(grad + h * n + offset, mask, 0.0)
            gl = tl.where(left > 0, gs + gd, 0.0)
            gr = tl.where(right > 0, gs - gd, 0.0)
            gs = gl + gr
            gd = gl - gr
            g_beta = tl.sum(gs, 0)
            g_gamma = tl.sum(gs * s + gd * d, 0) * inv
            tl.store(dw + pair, 0.5 * g_gamma)
            tl.store(dw + pair + 1, 0.5 * g_gamma)
            tl.store(db + pair, 0.5 * g_beta)
            tl.store(db + pair + 1, 0.5 * g_beta)
            if training:
                gs = gs - (g_beta + s * inv * g_gamma) / n
                gd = gd - d * inv * g_gamma / n
            out_s = gs * gamma * inv
            out_d = gd * gamma * inv
        tl.store(y + offset, out_s, mask)
        tl.store(y + h * n + offset, out_d, mask)


class _PairNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor,
        norm: SEBatchNorm1d,
        stats: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        _, h, n = x.shape
        mean, var = (None, None) if norm.training else stats
        ctx.save_for_backward(x, w, b, mean, var)
        ctx.args = (n, h, norm.momentum, norm.eps, norm.training, triton.next_power_of_2(n))
        if norm.training:
            norm.num_batches_tracked.add_(1)
        y = torch.empty_like(x)
        _pair_norm[h,](x, w, b, y, *stats, None, None, None, *ctx.args)
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple:
        x, w, b, mean, var = ctx.saved_tensors
        dx, dw, db = torch.empty_like(x), torch.empty_like(w), torch.empty_like(b)
        _pair_norm[x.size(1),](x, w, b, dx, mean, var, dy.contiguous(), dw, db, *ctx.args)
        return dx, dw, db, None, None


class _PairProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        y = x.new_empty((2, w.size(1), x.size(2)))
        for i in range(2):
            torch.mm(w[i], x[i], out=y[i])
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple:
        x, w = ctx.saved_tensors
        dw = torch.stack([dy[i].mm(x[i].t()) for i in range(2)])
        return torch.bmm(w.transpose(1, 2), dy), dw


class _PairTransform(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, interleaved: bool, scale: float) -> torch.Tensor:
        ctx.settings = (not interleaved, scale)
        n = x.numel() // 2
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        _pair_kernel[triton.cdiv(n, 512),](x.contiguous(), y, n, interleaved, scale, 512)
        return y

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple:
        return _PairTransform.apply(grad, *ctx.settings), None, None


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
        """Preserve the residual layout and replace every feature transform."""
        width = output_dim if isinstance(output_dim, int) else math.prod(output_dim)
        if len(input_spec) != input_dim or len(output_spec) != width:
            raise ValueError("ResidualSEMLP mirror dimensions must match the input and output.")
        hidden = MirrorSpec.paired(hidden_dim)
        wide = MirrorSpec.paired(hidden_dim * expansion)
        super().__init__(input_dim, output_dim, hidden_dim, num_blocks, expansion, batch_norm_momentum)
        self.input_norm = SEBatchNorm1d(input_spec, batch_norm_momentum)
        self.input_layer = SELinear(input_spec, hidden, bias=False)
        for block in self.blocks:
            block.linear1 = SELinear(hidden, wide, bias=False)
            block.norm1 = SEBatchNorm1d(wide, batch_norm_momentum)
            block.linear2 = SELinear(wide, hidden, bias=False)
            block.norm2 = SEBatchNorm1d(hidden, batch_norm_momentum)
        self.output_norm = SERMSNorm(hidden_dim)
        self.output_layer = SELinear(hidden, output_spec)
        for layer in self.modules():
            if isinstance(layer, SELinear):
                nn.init.orthogonal_(layer.weight)
        nn.init.zeros_(self.output_layer.bias)
        self.normalize_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the residual network with fixed-shape CUDA replay when available."""
        if (
            triton is None
            or not x.is_cuda
            or torch.compiler.is_compiling()
            or torch.is_autocast_enabled()
            or x.dtype != torch.float32
            or self.input_layer.weight.dtype != x.dtype
            or torch.cuda.current_device() != x.device.index
            or not 0 < math.prod(x.shape[:-1]) <= 8192
            or any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks for m in self.modules())
        ):
            return super().forward(x)
        return self._execute(x)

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
                if layer.transpose:
                    column_norms_sq = layer.weight.square().sum(dim=0)
                    row_norms = (column_norms_sq + column_norms_sq.index_select(0, layer.indices)).sqrt()
                    layer.weight.div_(row_norms.clamp_min_(1e-8))
                else:
                    layer.weight.copy_(nn.functional.normalize(layer.weight, dim=1, eps=1e-8))

    def materialize(self) -> ResidualMLP:
        """Keep skip connections when exporting a deterministic actor."""
        model = ResidualMLP.__new__(ResidualMLP)
        model.__setstate__(copy.deepcopy(self.__getstate__()))
        for name, layer in list(model.named_modules()):
            if isinstance(layer, (SELinear, SEBatchNorm1d, SERMSNorm)):
                model.set_submodule(name, layer.materialize())
        return model.eval()
