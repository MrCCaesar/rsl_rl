# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Spatial bank and global rejection invariants."""

import torch

import pytest

from rsl_rl.modules.visual_trust import PREPROCESS, DepthAE, VisualTrust, calibrate, patch_distance


def _bundle() -> dict:
    return dict(
        checkpoint="test",
        preprocess=PREPROCESS,
        source="synthetic",
        indices=torch.arange(25),
        bank=torch.eye(64)[:25],
        positions=torch.arange(25),
        local=torch.full((25,), 2.0),
        limits=torch.ones(2),
        ae=DepthAE().state_dict(),
    )


def test_position_and_limits() -> None:
    """Prevent matching unrelated patch positions and reject malformed metadata."""
    bundle = _bundle()
    bank = bundle["bank"]
    distance = patch_distance(bank.roll(1, 0)[None], bank, bundle["positions"])
    assert (distance > 1).all()
    with pytest.raises(ValueError):
        VisualTrust(bundle, "another")
    with pytest.raises(ValueError):
        patch_distance(bank[None], bank[:-1], bundle["positions"][:-1])
    detector = VisualTrust(bundle, "test")
    values = torch.tensor([[1.0, 1.0], [1.1, 0.0], [0.0, 1.1]])
    assert detector.gate(values, torch.ones(3, dtype=torch.bool)).tolist() == [False, True, True]
    visible, blocked = detector(torch.full((1, 55, 85), float("nan")))
    assert not visible.any() and blocked.all()


def test_filtered_gate() -> None:
    """Reject after five consecutive violations and reset only finished rows."""
    detector = VisualTrust(_bundle(), "test", filtered=True)
    for i in range(5):
        result = detector.gate(torch.full((2, 2), 2.0), torch.ones(2, dtype=torch.bool))
        assert result.tolist() == [i == 4] * 2
    detector.reset(torch.tensor([1, 0]))
    assert detector.score[0] == 1 and detector.score[1] < 0.5


def test_small_calibration() -> None:
    """Fit a tiny bank without claiming a physical calibration."""
    model = DepthAE()
    clean = torch.rand(6, 55, 85) - 0.5
    features = model.features(clean)
    bundle = calibrate(model, features[:3], features[3:], torch.full_like(clean, 0.5), "test", "synthetic", 75, 75)
    gate = VisualTrust(bundle, "test")
    assert gate(clean)[0].shape == (6, 25)
