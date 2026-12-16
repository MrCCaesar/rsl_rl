"""Weight sharing for mirror-equivariant affine maps."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from collections.abc import Sequence

from rsl_rl.modules.mirror import MirrorSpec
from rsl_rl.modules.se_execution import SequentialExecution
from rsl_rl.utils import resolve_nn_activation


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
        """Return the final affine map."""
        return next(layer for layer in reversed(list(self)) if isinstance(layer, SELinear))

    def _inference_weights(self) -> tuple[torch.Tensor, ...]:
        return tuple(t for layer in self if isinstance(layer, SELinear) for t in layer.expanded())

    def _inference(self, weights: tuple[torch.Tensor, ...], x: torch.Tensor) -> torch.Tensor:
        it = iter(weights)
        for layer in self:
            x = nn.functional.linear(x, next(it), next(it)) if isinstance(layer, SELinear) else layer(x)
        return x
