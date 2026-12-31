# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Carry incomplete eight-frame windows across PPO updates."""

from __future__ import annotations

import torch
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass
class Frame:
    """Immutable-by-convention snapshot at one visual tick."""

    depth: torch.Tensor
    history: torch.Tensor
    visible: torch.Tensor
    rejected: torch.Tensor
    scan: torch.Tensor
    reset: torch.Tensor
    number: int


class DepthSequence:
    """Separate reconstruction and temporal training cursors."""

    def __init__(self) -> None:
        """Initialize the model and its buffers."""
        self.frames = []
        self.starts = []
        self.ae_cursor = 0
        self.number = 0

    def append(
        self, obs: dict[str, torch.Tensor], visible: torch.Tensor, reset: torch.Tensor, hidden: torch.Tensor
    ) -> None:
        """Keep an independent snapshot even if the environment overwrites all tensors."""
        with torch.inference_mode(False), torch.no_grad():
            if len(self.frames) % 8 == 0:
                self.starts.append(hidden.clone())
            self.frames.append(
                Frame(
                    obs["depth"].clone(),
                    obs["history"].reshape(len(visible), 10, -1)[:, -5:].clone(),
                    visible.clone(),
                    ~visible.any(1),
                    obs["scan"].clone(),
                    reset.clone(),
                    self.number,
                )
            )
            self.number += 1

    def new_frames(self) -> list[Frame]:
        """Consume each clean frame once for reconstruction."""
        result = self.frames[self.ae_cursor :]
        self.ae_cursor = len(self.frames)
        return result

    def windows(self) -> Iterator[tuple[list[Frame], torch.Tensor]]:
        """Consume complete windows while retaining the next initial state."""
        while len(self.frames) >= 8:
            yield self.frames[:8], self.starts.pop(0)
            self.frames = self.frames[8:]
            self.ae_cursor -= 8

    def clear(self) -> None:
        """Discard all samples when the environment restarts."""
        self.__init__()
