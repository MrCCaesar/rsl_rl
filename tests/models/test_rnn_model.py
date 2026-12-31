# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the RNNModel."""

from __future__ import annotations

import pathlib
import tempfile
import torch
from tensordict import TensorDict

import onnx
import pytest

from rsl_rl.models import RNNModel
from rsl_rl.modules import ResidualMLP
from tests.conftest import make_obs

NUM_ENVS = 4
OBS_DIM = 8
NUM_ACTIONS = 4


def _make_rnn_model(rnn_type: str = "gru", **kwargs: object) -> tuple[RNNModel, TensorDict]:
    """Create an RNNModel and matching observations."""
    obs = make_obs(NUM_ENVS, OBS_DIM)
    obs_groups = {"actor": ["policy"]}
    defaults = dict(
        hidden_dims=[32, 32],
        activation="elu",
        rnn_type=rnn_type,
        rnn_hidden_dim=16,
        rnn_num_layers=1,
    )
    defaults.update(kwargs)
    model = RNNModel(obs, obs_groups, "actor", NUM_ACTIONS, **defaults)
    return model, obs


def test_custom_network_forward_and_export() -> None:
    """A custom network consumes recurrent features, propagates gradients, and supports deterministic export."""
    model, obs = _make_rnn_model(network_cfg={"class_name": "ResidualMLP", "hidden_dim": 8, "num_blocks": 1})
    assert isinstance(model.mlp, ResidualMLP)
    outputs = model(obs)
    assert outputs.shape == (NUM_ENVS, NUM_ACTIONS)
    outputs.square().mean().backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in model.rnn.parameters())

    model.eval()
    model.reset()
    expected = model(obs[:1]).detach()
    exported = torch.jit.script(model.as_jit())
    exported.reset()
    torch.testing.assert_close(exported(obs["policy"][:1]), expected)


class TestHiddenStateReset:
    """Tests for hidden state reset behavior on done environments."""

    @pytest.mark.parametrize("rnn_type", ["gru", "lstm"])
    def test_reset_done_env_zeros_its_state(self, rnn_type: str) -> None:
        """reset(dones) should zero the hidden state of done envs, preserving others."""
        model, obs = _make_rnn_model(rnn_type=rnn_type)

        model(obs)
        assert model.get_hidden_state() is not None

        if rnn_type == "lstm":
            h_before, _c_before = model.get_hidden_state()
            h1_before = h_before[:, 1, :].clone()
        else:
            h_before = model.get_hidden_state()
            h1_before = h_before[:, 1, :].clone()

        dones = torch.zeros(NUM_ENVS)
        dones[0] = 1.0
        model.reset(dones)

        if rnn_type == "lstm":
            h_after, c_after = model.get_hidden_state()
            assert torch.all(h_after[:, 0, :] == 0)
            assert torch.all(c_after[:, 0, :] == 0)
            assert torch.allclose(h_after[:, 1, :], h1_before)
        else:
            h_after = model.get_hidden_state()
            assert torch.all(h_after[:, 0, :] == 0)
            assert torch.allclose(h_after[:, 1, :], h1_before)

    @pytest.mark.parametrize("rnn_type", ["gru", "lstm"])
    def test_full_reset_clears_all_state(self, rnn_type: str) -> None:
        """reset() without arguments should clear the hidden state entirely."""
        model, obs = _make_rnn_model(rnn_type=rnn_type)
        model(obs)
        assert model.get_hidden_state() is not None

        model.reset()
        assert model.get_hidden_state() is None


class TestHiddenStateDetach:
    """Tests for hidden state detach (TBPTT support)."""

    @pytest.mark.parametrize("rnn_type", ["gru", "lstm"])
    def test_detach_breaks_gradient(self, rnn_type: str) -> None:
        """After detach_hidden_state(), the hidden state should not require grad."""
        model, obs = _make_rnn_model(rnn_type=rnn_type)
        model(obs)

        model.detach_hidden_state()

        state = model.get_hidden_state()
        if rnn_type == "lstm":
            assert not state[0].requires_grad
            assert not state[1].requires_grad
        else:
            assert not state.requires_grad

    @pytest.mark.parametrize("rnn_type", ["gru", "lstm"])
    def test_detach_preserves_values(self, rnn_type: str) -> None:
        """Detaching should not change the hidden state values."""
        model, obs = _make_rnn_model(rnn_type=rnn_type)
        model(obs)

        state = model.get_hidden_state()
        if rnn_type == "lstm":
            h_before = state[0].clone()
            c_before = state[1].clone()
        else:
            h_before = state.clone()

        model.detach_hidden_state()

        state_after = model.get_hidden_state()
        if rnn_type == "lstm":
            assert torch.allclose(state_after[0], h_before)
            assert torch.allclose(state_after[1], c_before)
        else:
            assert torch.allclose(state_after, h_before)


class TestSequentialConsistency:
    """Tests that hidden state accumulates context over sequential steps."""

    @pytest.mark.parametrize("rnn_type", ["gru", "lstm"])
    def test_hidden_state_accumulates_context(self, rnn_type: str) -> None:
        """Running multiple steps should change the output compared to a fresh model."""
        model, obs = _make_rnn_model(rnn_type=rnn_type)

        output_fresh = model(obs).detach().clone()
        model.reset()

        for _ in range(3):
            model(obs)
        output_with_context = model(obs).detach()

        assert not torch.allclose(output_fresh, output_with_context, atol=1e-6), (
            "Output should differ after accumulating hidden state context"
        )

    @pytest.mark.parametrize("rnn_type", ["gru", "lstm"])
    def test_reset_restores_fresh_behavior(self, rnn_type: str) -> None:
        """After reset(), output should match a fresh start."""
        model, obs = _make_rnn_model(rnn_type=rnn_type)

        output_fresh = model(obs).detach().clone()

        for _ in range(5):
            model(obs)

        model.reset()
        output_after_reset = model(obs).detach()

        assert torch.allclose(output_fresh, output_after_reset, atol=1e-6), (
            "Output after reset should match fresh output"
        )


class TestRNNModelJITExport:
    """Tests for JIT export fidelity of RNN models."""

    @pytest.mark.parametrize("rnn_type", ["gru", "lstm"])
    def test_jit_export_model(self, rnn_type: str) -> None:
        """JIT export of an RNN model should produce deterministic outputs matching the original."""
        obs = make_obs(1, OBS_DIM)
        model = RNNModel(
            obs,
            {"actor": ["policy"]},
            "actor",
            NUM_ACTIONS,
            hidden_dims=[32, 32],
            activation="elu",
            rnn_type=rnn_type,
            rnn_hidden_dim=16,
            rnn_num_layers=1,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        )
        model.eval()

        original_output = model(obs, stochastic_output=False).detach()

        jit_model = torch.jit.script(model.as_jit())
        jit_model.reset()
        obs_concat = torch.cat([obs[g] for g in model.obs_groups], dim=-1)
        jit_output = jit_model(obs_concat)

        assert torch.allclose(original_output, jit_output, atol=1e-5), f"JIT stochastic export mismatch for {rnn_type}"

    @pytest.mark.parametrize("rnn_type", ["gru", "lstm"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_jit_export_sequential_consistency(self, tmp_path: pathlib.Path, rnn_type: str, dtype: torch.dtype) -> None:
        """JIT model should accumulate hidden state across steps, matching original multi-step behavior."""
        obs = make_obs(1, OBS_DIM)
        model = RNNModel(
            obs,
            {"actor": ["policy"]},
            "actor",
            NUM_ACTIONS,
            hidden_dims=[32, 32],
            activation="elu",
            rnn_type=rnn_type,
            rnn_hidden_dim=16,
            rnn_num_layers=1,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        )
        model.to(dtype=dtype).eval()
        obs = obs.to(dtype=dtype)

        jit_model = torch.jit.script(model.as_jit())
        path = tmp_path / "policy.pt"
        torch.jit.save(jit_model, path)
        jit_model = torch.jit.load(path)
        jit_model.reset()
        obs_concat = torch.cat([obs[g] for g in model.obs_groups], dim=-1)

        for _ in range(3):
            original_out = model(obs, stochastic_output=False).detach()
            jit_out = jit_model(obs_concat)

            assert torch.allclose(original_out, jit_out, atol=1e-5), f"JIT sequential mismatch for {rnn_type}"

        model.reset()
        jit_model.reset()
        original_out = model(obs, stochastic_output=False).detach()
        jit_out = jit_model(obs_concat)
        assert torch.allclose(original_out, jit_out, atol=1e-5), f"JIT reset mismatch for {rnn_type}"


@pytest.mark.filterwarnings("ignore:.*legacy TorchScript.*:DeprecationWarning")
@pytest.mark.filterwarnings("ignore:.*will be removed.*:DeprecationWarning")
@pytest.mark.filterwarnings("ignore::torch.jit.TracerWarning")
@pytest.mark.filterwarnings("ignore::UserWarning:torch.onnx")
class TestRNNModelONNXExport:
    """Tests for ONNX export fidelity of RNN models."""

    @pytest.mark.parametrize("rnn_type", ["gru", "lstm"])
    def test_onnx_export_model(self, rnn_type: str) -> None:
        """ONNX-exported RNN model should be a valid ONNX graph with correct I/O names."""
        obs = make_obs(1, OBS_DIM)
        model = RNNModel(
            obs,
            {"actor": ["policy"]},
            "actor",
            NUM_ACTIONS,
            hidden_dims=[32, 32],
            activation="elu",
            rnn_type=rnn_type,
            rnn_hidden_dim=16,
            rnn_num_layers=1,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        )
        model.eval()

        onnx_model = model.as_onnx()
        onnx_model.eval()
        assert len(onnx_model(*onnx_model.get_dummy_inputs())) == len(onnx_model.output_names)

        with tempfile.NamedTemporaryFile(suffix=".onnx") as f:
            torch.onnx.export(
                onnx_model,
                onnx_model.get_dummy_inputs(),
                f.name,
                export_params=True,
                opset_version=18,
                input_names=onnx_model.input_names,
                output_names=onnx_model.output_names,
            )
            loaded = onnx.load(f.name)
            onnx.checker.check_model(loaded)

            assert [i.name for i in loaded.graph.input] == onnx_model.input_names
            assert [o.name for o in loaded.graph.output] == onnx_model.output_names


def test_se_gru_construction() -> None:
    """Build the paired core without initializing a temporary GRU."""
    from unittest.mock import patch

    from rsl_rl.models import SEGRUModel
    from rsl_rl.modules import SEGRU, MirrorSpec

    obs = make_obs(NUM_ENVS, OBS_DIM)
    cfg = {"observations": {"policy": MirrorSpec.paired(OBS_DIM)}}
    with patch.object(torch.nn.GRU, "reset_parameters", side_effect=AssertionError("Unexpected ordinary GRU")):
        model = SEGRUModel(
            obs, {"critic": ["policy"]}, "critic", 1, equivariance_cfg=cfg, rnn_hidden_dim=8, rnn_num_layers=2
        )
    assert isinstance(model.rnn.rnn, SEGRU)
    assert model.rnn.rnn.num_layers == 2


@torch.no_grad()
def test_se_gru_export_state() -> None:
    """Compare recurrent policy outputs and state across steps and after reset."""
    from rsl_rl.models import SEGRUModel
    from rsl_rl.modules import MirrorSpec

    obs = make_obs(1, OBS_DIM)
    cfg = {"observations": {"policy": MirrorSpec.paired(OBS_DIM)}, "actions": MirrorSpec.paired(NUM_ACTIONS)}
    model = SEGRUModel(
        obs, {"actor": ["policy"]}, "actor", NUM_ACTIONS, equivariance_cfg=cfg, rnn_hidden_dim=16, hidden_dims=[8]
    ).eval()
    scripted = torch.jit.script(model.as_jit())
    first = model(obs)
    torch.testing.assert_close(scripted(obs["policy"]), first)
    hidden = model.get_hidden_state()
    next_obs = make_obs(1, OBS_DIM)
    second = model(next_obs)
    torch.testing.assert_close(scripted(next_obs["policy"]), second)
    torch.testing.assert_close(model.as_onnx()(next_obs["policy"], hidden), (second, model.get_hidden_state()))
    scripted.reset()
    torch.testing.assert_close(scripted(obs["policy"]), first)


def test_se_gru_nonzero_state() -> None:
    """Compare full reflected sequences and final states with a materialized GRU."""
    from rsl_rl.modules import SEGRU, MirrorSpec

    spec = MirrorSpec.signed_permutation([1, 0, 2], [-1, -1, -1])
    hidden = MirrorSpec.paired(6)
    gru = SEGRU(spec, 6, 2).double()
    x = torch.randn(5, 4, 3, dtype=torch.float64)
    h = torch.randn(2, 4, 6, dtype=torch.float64)
    result = gru(x, h)
    torch.testing.assert_close(
        gru(spec.apply(x), hidden.apply(h)), tuple(hidden.apply(y) for y in result), atol=1e-10, rtol=1e-10
    )
    torch.testing.assert_close(gru.materialize()(x, h), result, atol=1e-10, rtol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
def test_se_cuda_gru_modes_and_cache() -> None:
    """Keep gradient mode separate from eval and release packed weights for outer capture."""
    from rsl_rl.modules import SEGRU, MirrorSpec
    from rsl_rl.utils import CudaGraphCallable

    gru = SEGRU(MirrorSpec.paired(4), 8).cuda().eval()
    x = torch.randn(4, 3, 4, device="cuda")
    gru(x)
    assert "_training_cache" not in vars(gru) and "_dense" not in vars(gru)

    with torch.no_grad():
        gru.train()(x)
        _, weights, zero = gru._dense
        assert zero is not None
        gru.eval()(x)
        assert gru._dense[1] is weights and gru._dense[2] is zero
        gru(x[:, :2])
        assert gru._dense[1] is weights and gru._dense[2].size(1) == 2
        with CudaGraphCallable.capture_scope():
            gru(x)
        assert "_dense" not in vars(gru)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
def test_se_cuda_gru_replay() -> None:
    """Preserve both output derivatives and refresh packed weights after updates."""
    from rsl_rl.modules import SEGRU, MirrorSpec

    gru = SEGRU(MirrorSpec.paired(4), 8).cuda()
    x = torch.randn(4, 3, 4, device="cuda", requires_grad=True)
    h = torch.randn(1, 3, 8, device="cuda", requires_grad=True)
    for _ in range(5):
        with torch.no_grad():
            gru(x, h)
        gru(x, h)[0].sum().backward()
    assert gru._training_cache.graph is not None
    with torch.no_grad():
        next(gru.parameters()).add_(0.1)
        torch.testing.assert_close(gru(x, h), gru._eager(x, h))
    inputs = (x, h, *gru.parameters())
    y, last = gru(x, h)
    actual = torch.autograd.grad(y.square().mean() + last.sum(), inputs)
    y, last = gru._eager(x, h)
    expected = torch.autograd.grad(y.square().mean() + last.sum(), inputs)
    torch.testing.assert_close(actual, expected)
