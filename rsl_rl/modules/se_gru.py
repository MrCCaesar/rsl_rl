"""Mirror-equivariant GRU gates."""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.mirror import MirrorSpec
from rsl_rl.modules.se_mlp import SELinear


class SEGRU(nn.Module):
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
        shape = (self.num_layers, x.size(1), self.hidden_size)
        if h is None:
            h = x.new_zeros(shape)
        elif h.shape != shape:
            raise ValueError(f"Expected SEGRU hidden state with shape {shape}.")
        return torch._VF.gru(
            x, h.contiguous(), self._weights(), True, self.num_layers, 0.0, self.training, False, False
        )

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
