# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the pixel mask, attention mask, and recurrent state."""

import torch

from rsl_rl.modules.trust_fusion import MaskSchedule, TrustFusion


def test_masked_pixels_and_state() -> None:
    """Rejected pixels cannot influence adjacent tokens or leak through attention."""
    net = TrustFusion().double()
    depth = torch.rand(2, 55, 85, dtype=torch.double, requires_grad=True)
    hist = torch.randn(2, 5, 55, dtype=torch.double)
    visible = torch.ones(2, 25, dtype=torch.bool)
    visible[0, 0] = False
    visible[1] = False
    blocked = ~visible.any(1)
    hidden = torch.zeros(1, 2, 128, dtype=torch.double)
    z, h, w = net(depth, hist, visible, blocked, hidden)
    altered = depth.detach().clone()
    altered[0, :11, :17] = 100
    altered[1] = float("nan")
    torch.testing.assert_close(net(altered, hist, visible, blocked, hidden)[0], z)
    torch.testing.assert_close(w[1, :, 25:].sum(1), torch.ones(4, dtype=w.dtype))
    assert w.shape == (2, 4, 33) and not w[1, :, :25].any() and not w[0, :, 0].any()
    z.sum().backward()
    assert not depth.grad[1].any() and not depth.grad[0, :11, :17].any()
    direction = torch.randn_like(depth)
    delta = direction * 1e-5
    numeric = (
        net(depth + delta, hist, visible, blocked, hidden)[0] - net(depth - delta, hist, visible, blocked, hidden)[0]
    ).sum() / 2e-5
    torch.testing.assert_close(numeric, (depth.grad * direction).sum(), atol=1e-7, rtol=1e-4)
    h[:, 0] = 0
    torch.testing.assert_close(net(depth, hist, visible, blocked, h)[0][0], z[0])


def test_occlusion_groups() -> None:
    """Local blocks persist for thirty images. Gap overrides even a fully masked group."""
    masks = MaskSchedule(40, "cpu")
    terrain = torch.zeros(40, 1, dtype=torch.long)
    assert masks.sample(terrain, False).all()
    first = masks.sample(terrain, True)
    assert first[masks.group == 0].all() and not first[masks.group == 1].any()
    local = (~first[masks.group >= 2]).sum(1)
    assert ((local >= 2) & (local <= 15)).all()
    for _ in range(29):
        assert torch.equal(masks.sample(terrain, True), first)
    assert not torch.equal(masks.sample(terrain, True), first)
    assert masks.sample(terrain + 2, True).all()


def test_mlp_ablation() -> None:
    """Keep identical masked inputs and temporal state without inventing attention weights."""
    model = TrustFusion(mlp_fusion=True)
    inputs = (
        torch.randn(2, 5, 55),
        torch.zeros(2, 25, dtype=torch.bool),
        torch.ones(2, dtype=torch.bool),
        torch.zeros(1, 2, 128),
    )
    result, _, weights = model(torch.randn(2, 55, 85), *inputs)
    torch.testing.assert_close(result, model(torch.zeros(2, 55, 85), *inputs)[0])
    assert weights is None
    result.sum().backward()
    assert model.mixer[0].weight.grad.norm() > 0
