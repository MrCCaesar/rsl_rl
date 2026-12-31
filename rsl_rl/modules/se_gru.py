# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Mirror-equivariant GRU gates."""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.mirror import MirrorSpec
from rsl_rl.modules.se_execution import CudaExecution, Tensors
from rsl_rl.modules.se_mlp import SELinear


class SEGRU(CudaExecution, nn.Module):
    """Time-major GRU sharing parameters across mirror pairs in all three gates."""

    def __init__(self, input_spec: MirrorSpec, hidden_size: int = 256, num_layers: int = 1) -> None:
        """Build input and hidden projections in PyTorch gate order."""
        super().__init__()
        if num_layers < 1:
            raise ValueError("SEGRU requires at least one layer.")
        self.input_size = len(input_spec)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        hidden = MirrorSpec.paired(hidden_size)
        gates = hidden.repeat(3)
        self.inputs = nn.ModuleList(SELinear(input_spec if i == 0 else hidden, gates) for i in range(num_layers))
        self.recurrent = nn.ModuleList(SELinear(hidden, gates) for _ in range(num_layers))

    def _weights(self) -> list[torch.Tensor]:
        weights = []
        for x, h in zip(self.inputs, self.recurrent):
            wi, bi = x.expanded()
            wh, bh = h.expanded()
            weights.extend((wi, wh, bi, bh))
        return weights

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Process a sequence and return outputs and final hidden state."""
        if x.ndim != 3 or x.size(-1) != self.input_size:
            raise ValueError("Expected SEGRU input with shape [time, batch, input_size].")
        if h is not None and h.shape != (self.num_layers, x.size(1), self.hidden_size):
            raise ValueError("Expected SEGRU hidden state with shape [layers, batch, hidden_size].")
        return self._execute(x) if h is None else self._execute(x, h)

    def _execute_cuda(self, args: Tensors, grad_enabled: bool) -> torch.Tensor | Tensors:
        if not grad_enabled:
            return self._gru_inference(*args)
        if not self.training:
            return self._eager(*args)
        return super()._execute_cuda(args, grad_enabled)

    def _eager(self, x: torch.Tensor, h: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if h is None:
            h = x.new_zeros(self.num_layers, x.size(1), self.hidden_size)
        return self._run_gru(x, h, self._weights(), self.training)

    def _run_gru(
        self, x: torch.Tensor, h: torch.Tensor, weights: list[torch.Tensor], training: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch._VF.gru(x, h.contiguous(), weights, True, self.num_layers, 0.0, training, False, False)

    @torch.no_grad()
    def materialize(self) -> nn.GRU:
        """Create a standard GRU for deployment."""
        weights = self._weights()
        gru = nn.GRU(
            self.input_size, self.hidden_size, self.num_layers, device=weights[0].device, dtype=weights[0].dtype
        )
        for param, weight in zip(gru.parameters(), weights):
            param.copy_(weight)
        return gru

    def _gru_inference(self, x: torch.Tensor, h: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        params = tuple(self.parameters())
        if any(p.is_inference() for p in params):
            return self._eager(x, h)
        key = (torch.cuda.current_stream().cuda_stream, tuple((p._version, p.data_ptr()) for p in params))
        previous, weights, zero = self.__dict__.get("_dense", (None, None, None))
        if previous != key:
            weights = self._weights()
            if torch.backends.cudnn.is_acceptable(weights[0]) and torch._use_cudnn_rnn_flatten_weight():
                from torch.backends.cudnn.rnn import get_cudnn_mode

                torch._cudnn_rnn_flatten_weight(
                    weights,
                    4,
                    self.input_size,
                    get_cudnn_mode("GRU"),
                    self.hidden_size,
                    0,
                    self.num_layers,
                    False,
                    False,
                )
            self._dense = (key, weights, None)
            zero = None
        if h is None:
            if zero is None or zero.size(1) != x.size(1):
                zero = x.new_zeros(self.num_layers, x.size(1), self.hidden_size)
                self._dense = (key, weights, zero)
            h = zero
        return self._run_gru(x, h, weights, training=False)
