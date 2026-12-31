# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Left-right reflections of vector observations and actions."""

from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class MirrorSpec:
    """A signed permutation that is its own inverse."""

    permutation: tuple[int, ...]
    signs: tuple[int, ...]

    def __post_init__(self) -> None:
        """Validate signed involution and dimensions."""
        object.__setattr__(self, "permutation", tuple(self.permutation))
        object.__setattr__(self, "signs", tuple(self.signs))
        p, s = self.permutation, self.signs
        if len(p) != len(s) or any(type(j) is not int or j < 0 or j >= len(p) for j in p):
            raise ValueError("Mirror indices and signs must have equal size and indices must be in range.")
        if any(p[j] != i or s[i] not in (-1, 1) or s[i] != s[j] for i, j in enumerate(p)):
            raise ValueError("A signed permutation must restore the input after two reflections.")

    def __len__(self) -> int:
        """Return the vector width."""
        return len(self.permutation)

    @classmethod
    def signed_permutation(cls, permutation: Sequence[int], signs: Sequence[int]) -> MirrorSpec:
        """Build a reflection from a serialized vector configuration."""
        return cls(tuple(permutation), tuple(signs))

    @classmethod
    def identity(cls, size: int) -> MirrorSpec:
        """Leave all coordinates unchanged."""
        if size < 0:
            raise ValueError("Mirror size must be nonnegative.")
        return cls(tuple(range(size)), (1,) * size)

    @classmethod
    def paired(cls, size: int) -> MirrorSpec:
        """Exchange adjacent coordinates of an even-width representation."""
        if size <= 0 or size % 2:
            raise ValueError(f"Paired features require a positive even width, got {size}.")
        return cls(tuple(i ^ 1 for i in range(size)), (1,) * size)

    def is_paired(self) -> bool:
        """Return whether the mirror swaps adjacent coordinates without sign changes."""
        return bool(self.permutation) and all(
            j == (i ^ 1) and self.signs[i] == 1 for i, j in enumerate(self.permutation)
        )

    def unsigned(self) -> MirrorSpec:
        """Keep the permutation and discard sign changes for nonnegative scales."""
        return MirrorSpec(self.permutation, (1,) * len(self))

    def orbit_slots(self) -> tuple[int, list[int]]:
        """Return the free parameter count and slot per coordinate, reserving slot count for forced zeros."""
        slots = {}
        for i, j in enumerate(self.permutation):
            if i < j or (i == j and self.signs[i] == 1):
                slots[i] = len(slots)
        count = len(slots)
        return count, [slots.get(min(i, j), count) for i, j in enumerate(self.permutation)]

    @classmethod
    def concat(cls, *parts: MirrorSpec) -> MirrorSpec:
        """Combine independent reflections in concatenation order."""
        indices = []
        signs = []
        for part in parts:
            offset = len(indices)
            indices.extend(offset + j for j in part.permutation)
            signs.extend(part.signs)
        return cls(tuple(indices), tuple(signs))

    def repeat(self, frames: int) -> MirrorSpec:
        """Repeat the reflection within each frame of a flattened history."""
        if frames <= 0:
            raise ValueError("Frame count must be positive.")
        return self.concat(*([self] * frames))

    def to_dict(self) -> dict[str, list[int]]:
        """Return a configuration containing plain lists."""
        return {"permutation": list(self.permutation), "signs": list(self.signs)}

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Mirror the last axis of a tensor."""
        if x.size(-1) != len(self):
            raise ValueError("Mirror size does not match tensor width.")
        return x[..., list(self.permutation)] * x.new_tensor(self.signs)
