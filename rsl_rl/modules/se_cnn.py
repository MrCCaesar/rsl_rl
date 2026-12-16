# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Horizontally equivariant convolutional encoders."""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Any

from rsl_rl.modules.cnn import CNN
from rsl_rl.modules.mirror import MirrorSpec
from rsl_rl.modules.se_execution import SequentialExecution


class _CheckWidth(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.width = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(-1) != self.width:
            raise ValueError(f"SECNN expected input width {self.width}, got {x.size(-1)}")
        return x


class _MirrorConv(nn.Module):
    def __init__(self, conv: nn.Conv2d, input_width: int | None) -> None:
        super().__init__()
        self.weight = nn.Parameter(conv.weight[::2].detach().clone())
        self.bias = nn.Parameter(conv.bias[::2].detach().clone())
        self.stride = conv.stride
        self.padding = conv.padding
        self.padding_mode = conv.padding_mode
        self.dilation = conv.dilation
        self.check_width = _CheckWidth(input_width) if input_width is not None else None

    def expanded(self) -> tuple[torch.Tensor, torch.Tensor]:
        reflected = self.weight.flip(-1)
        if self.check_width is None:
            reflected = reflected.unflatten(1, (-1, 2)).flip(2).flatten(1, 2)
        return torch.stack((self.weight, reflected), 1).flatten(0, 1), self.bias.repeat_interleave(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convolve(x, *self.expanded())

    def convolve(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        if self.check_width is not None:
            x = self.check_width(x)
        padding = self.padding
        if self.padding_mode != "zeros":
            h, w = padding
            x = nn.functional.pad(x, (w, w, h, h), mode=self.padding_mode)
            padding = (0, 0)
        return nn.functional.conv2d(x, weight, bias, self.stride, padding, self.dilation)

    @torch.no_grad()
    def materialize(self) -> nn.Module:
        weight, bias = self.expanded()
        layer = nn.Conv2d(
            weight.size(1),
            weight.size(0),
            weight.shape[2:],
            self.stride,
            self.padding,
            self.dilation,
            padding_mode=self.padding_mode,
            device=weight.device,
            dtype=weight.dtype,
        )
        layer.weight.copy_(weight)
        layer.bias.copy_(bias)
        return nn.Sequential(self.check_width, layer) if self.check_width is not None else layer


class SECNN(SequentialExecution, CNN):
    """Lift horizontally mirrored images into pairs of reflected feature maps."""

    def __init__(
        self,
        input_dim: tuple[int, int],
        input_channels: int,
        output_channels: list[int] | tuple[int, ...],
        kernel_size: int | list[int] | tuple[int, ...],
        stride: int | list[int] | tuple[int, ...] = 1,
        **kwargs: Any,
    ) -> None:
        """Validate the horizontal sampling grid at every downsampling step."""
        if not output_channels or any(c <= 0 or c % 2 for c in output_channels):
            raise ValueError("SECNN requires positive even output channels.")
        super().__init__(input_dim, input_channels, output_channels, kernel_size, stride, **kwargs)
        width = input_dim[1]
        first = True
        for idx, layer in enumerate(self):
            if isinstance(layer, nn.Conv2d):
                k, s, p, d = layer.kernel_size[1], layer.stride[1], layer.padding[1], layer.dilation[1]
                self[idx] = _MirrorConv(layer, width if first else None)
                first = False
            elif isinstance(layer, nn.MaxPool2d):
                k, s, p, d = layer.kernel_size, layer.stride, layer.padding, layer.dilation
            elif isinstance(layer, (nn.AdaptiveMaxPool2d, nn.AdaptiveAvgPool2d)):
                width = 1
                continue
            elif isinstance(layer, (nn.BatchNorm2d, nn.LayerNorm)):
                raise ValueError("SECNN requires norm='none' to preserve shared channel statistics.")
            else:
                continue
            span = width + 2 * p - d * (k - 1) - 1
            if span < 0 or span % s:
                raise ValueError(
                    f"SECNN layer {idx}: misaligned mirror grid for width={width}, kernel={k}, "
                    f"stride={s}, padding={p}, dilation={d}"
                )
            width = span // s + 1
        channels = output_channels[-1]
        self.output_spec = MirrorSpec.paired(channels)
        if self.output_channels is None:
            permutation = torch.arange(self.output_dim).reshape(channels // 2, 2, -1, width).flip((1, 3)).flatten()
            self.output_spec = MirrorSpec(tuple(permutation.tolist()), (1,) * len(permutation))

    def _inference_weights(self) -> tuple[torch.Tensor, ...]:
        return tuple(
            t.contiguous(memory_format=torch.channels_last) if t.ndim == 4 else t
            for layer in self
            if isinstance(layer, _MirrorConv)
            for t in layer.expanded()
        )

    def _inference(self, weights: tuple[torch.Tensor, ...], x: torch.Tensor) -> torch.Tensor:
        it = iter(weights)
        for layer in self:
            x = layer.convolve(x, next(it), next(it)) if isinstance(layer, _MirrorConv) else layer(x)
        return x
