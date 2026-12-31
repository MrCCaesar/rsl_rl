# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Triton transforms and autograd operators for paired residual blocks."""

from __future__ import annotations

import torch
from typing import Any

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


TRITON_AVAILABLE = triton is not None

if TRITON_AVAILABLE:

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
        norm: torch.nn.BatchNorm1d,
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
