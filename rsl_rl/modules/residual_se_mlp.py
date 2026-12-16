"""Mirror-equivariant residual networks for FlashSAC."""

from __future__ import annotations

import copy
import math
import torch
import torch.nn as nn

from rsl_rl.modules.mirror import MirrorSpec
from rsl_rl.modules.mlp import ResidualMLP
from rsl_rl.modules.se_mlp import SELinear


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize a matrix of features without duplicating the samples."""
        if x.ndim != 2:
            raise ValueError("SEBatchNorm1d expects a batch of feature vectors.")
        scale, offset = self._affine()
        if not self.training:
            return nn.functional.batch_norm(x, self.running_mean, self.running_var, scale, offset, False, eps=self.eps)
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


class ResidualSEMLP(ResidualMLP):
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

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        """Project independent weights using the row norms of the expanded maps."""
        super().normalize_parameters()
        for layer in self.modules():
            if isinstance(layer, SELinear):
                if layer.transpose:
                    layer.weight.copy_(nn.functional.normalize(layer.weight, dim=0, eps=1e-8) * math.sqrt(0.5))
                else:
                    layer.weight.copy_(nn.functional.normalize(layer.weight, dim=1, eps=1e-8))

    def materialize(self) -> ResidualMLP:
        """Keep skip connections when exporting a deterministic actor."""
        model = copy.deepcopy(self)
        for name, layer in list(model.named_modules()):
            if isinstance(layer, (SELinear, SEBatchNorm1d, SERMSNorm)):
                model.set_submodule(name, layer.materialize())
        return model.eval()
