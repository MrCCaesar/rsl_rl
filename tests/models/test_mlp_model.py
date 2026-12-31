# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the MLPModel."""

from __future__ import annotations

import tempfile
import torch
from tensordict import TensorDict

import onnx
import pytest

from rsl_rl.models import MLPModel, QMLPModel
from tests.conftest import make_obs

NUM_ENVS = 4
OBS_DIM = 8
NUM_ACTIONS = 4
OBS_GROUPS = {"actor": ["policy"], "critic": ["policy"]}


def _make_mlp_model(stochastic: bool = False, obs_set: str = "actor", **kwargs: object) -> tuple[MLPModel, TensorDict]:
    """Create an MLPModel and matching observations for testing."""
    obs = make_obs(NUM_ENVS, OBS_DIM)
    defaults: dict[str, object] = {"hidden_dims": [32, 32], "activation": "elu"}
    if stochastic:
        defaults["distribution_cfg"] = {
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        }
    defaults.update(kwargs)
    output_dim = NUM_ACTIONS if stochastic else 1
    model = MLPModel(obs, OBS_GROUPS, obs_set, output_dim, **defaults)
    return model, obs


class TestMLPModelModes:
    """Tests for stochastic vs. deterministic forward pass behavior."""

    def test_deterministic_returns_mean(self) -> None:
        """forward() should return the distribution mean."""
        actor, obs = _make_mlp_model(stochastic=True)
        actor.eval()

        det_output = actor(obs)

        actor(obs, stochastic_output=True)
        mean_output = actor.output_mean

        assert torch.allclose(det_output, mean_output, atol=1e-6)

    def test_stochastic_differs_from_deterministic(self) -> None:
        """Stochastic samples should not exactly equal the mean (with overwhelming probability)."""
        actor, obs = _make_mlp_model(stochastic=True)

        torch.manual_seed(42)
        stochastic_output = actor(obs, stochastic_output=True)
        det_output = actor(obs, stochastic_output=False)

        assert not torch.allclose(stochastic_output, det_output, atol=1e-6), (
            "Stochastic output should differ from deterministic mean"
        )

    def test_no_distribution_returns_raw_mlp(self) -> None:
        """Without distribution_cfg, forward should return raw MLP output."""
        critic, obs = _make_mlp_model(stochastic=False, obs_set="critic")

        output = critic(obs)
        latent = critic.get_latent(obs)
        expected = critic.mlp(latent)
        assert torch.allclose(output, expected)


class TestMLPModelNormalization:
    """Tests for observation normalization integration."""

    def test_normalization_changes_output(self) -> None:
        """A model with obs_normalization should produce different outputs after normalization stats update."""
        model, obs = _make_mlp_model(stochastic=False, obs_set="critic", obs_normalization=True)
        model.train()

        output_before = model(obs).detach().clone()

        shifted_obs = make_obs(NUM_ENVS, OBS_DIM)
        shifted_obs["policy"] = shifted_obs["policy"] + 100.0
        for _ in range(50):
            model.update_normalization(shifted_obs)

        output_after = model(obs).detach()
        assert not torch.allclose(output_before, output_after, atol=1e-3), (
            "Output should change after normalization stats update"
        )


class TestObsGroupConcatenation:
    """Tests for observation group concatenation order."""

    def test_concatenation_order_is_preserved(self) -> None:
        """get_latent should concatenate obs groups in the declared order."""
        obs = TensorDict(
            {
                "group_a": torch.ones(2, 3),
                "group_b": torch.ones(2, 4) * 2,
            },
            batch_size=[2],
        )
        obs_groups = {"actor": ["group_a", "group_b"], "critic": ["group_a"]}
        model = MLPModel(obs, obs_groups, "actor", 1, hidden_dims=[8])

        latent = model.get_latent(obs)
        assert torch.allclose(latent[:, :3], torch.ones(2, 3))
        assert torch.allclose(latent[:, 3:], torch.ones(2, 4) * 2)

    def test_reversed_order_gives_different_latent(self) -> None:
        """Swapping the obs group order should change the latent representation."""
        obs = TensorDict(
            {
                "group_a": torch.ones(2, 3),
                "group_b": torch.ones(2, 3) * 5,
            },
            batch_size=[2],
        )

        model_ab = MLPModel(obs, {"actor": ["group_a", "group_b"]}, "actor", 1, hidden_dims=[8])
        model_ba = MLPModel(obs, {"actor": ["group_b", "group_a"]}, "actor", 1, hidden_dims=[8])

        latent_ab = model_ab.get_latent(obs)
        latent_ba = model_ba.get_latent(obs)

        assert not torch.allclose(latent_ab, latent_ba), "Different obs group orders should produce different latents"


class TestMLPModelExport:
    """Tests for JIT export fidelity."""

    def test_jit_export_model(self) -> None:
        """JIT-exported model should produce deterministic outputs matching the original."""
        actor, obs = _make_mlp_model(stochastic=True)
        actor.eval()

        original_output = actor(obs).detach()

        jit_model = torch.jit.script(actor.as_jit())
        obs_concat = torch.cat([obs[g] for g in actor.obs_groups], dim=-1)
        jit_output = jit_model(obs_concat)

        assert torch.allclose(original_output, jit_output, atol=1e-5), "JIT stochastic export should match original"

    def test_jit_export_with_normalization(self) -> None:
        """JIT export should preserve trained normalization statistics."""
        model, obs = _make_mlp_model(stochastic=True, obs_normalization=True)
        model.train()

        for _ in range(50):
            shifted_obs = TensorDict(
                {"policy": torch.randn(NUM_ENVS, OBS_DIM) + 5.0},
                batch_size=[NUM_ENVS],
            )
            model.update_normalization(shifted_obs)

        model.eval()
        jit_model = torch.jit.script(model.as_jit())

        obs_concat = torch.cat([obs[g] for g in model.obs_groups], dim=-1)
        original_output = model(obs)
        jit_output = jit_model(obs_concat)

        assert torch.allclose(original_output, jit_output, atol=1e-5)

    @pytest.mark.filterwarnings("ignore:.*legacy TorchScript.*:DeprecationWarning")
    @pytest.mark.filterwarnings("ignore:.*will be removed.*:DeprecationWarning")
    def test_onnx_export_model(self) -> None:
        """ONNX-exported MLP model should be a valid ONNX graph with correct I/O names."""
        actor, _obs = _make_mlp_model(stochastic=True)
        actor.eval()

        onnx_model = actor.as_onnx()
        onnx_model.eval()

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

            assert [i.name for i in loaded.graph.input] == ["obs"]
            assert [o.name for o in loaded.graph.output] == ["actions"]

    @pytest.mark.filterwarnings("ignore:.*legacy TorchScript.*:DeprecationWarning")
    @pytest.mark.filterwarnings("ignore:.*will be removed.*:DeprecationWarning")
    def test_onnx_export_with_normalization(self) -> None:
        """ONNX export should produce a valid graph when obs normalization is enabled."""
        model, _obs = _make_mlp_model(stochastic=True, obs_normalization=True)
        model.train()

        for _ in range(50):
            shifted_obs = TensorDict(
                {"policy": torch.randn(NUM_ENVS, OBS_DIM) + 5.0},
                batch_size=[NUM_ENVS],
            )
            model.update_normalization(shifted_obs)

        model.eval()
        onnx_model = model.as_onnx()
        onnx_model.eval()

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


@pytest.mark.parametrize("export_method", ["as_jit", "as_onnx"])
def test_q_model_export_is_not_supported(export_method: str) -> None:
    """Q models reject export because critics are not exported."""
    obs = make_obs(NUM_ENVS, OBS_DIM)
    model = QMLPModel(obs, OBS_GROUPS, "critic", 1, NUM_ACTIONS, hidden_dims=[16])
    with pytest.raises(NotImplementedError, match="critics are not exported"):
        getattr(model, export_method)()


@pytest.mark.parametrize("distribution", ["HeteroscedasticGaussianDistribution", "BetaDistribution"])
@pytest.mark.parametrize("network", [None, "ResidualMLP"])
def test_composed_network_distribution_initialization(distribution: str, network: str | None) -> None:
    """Every supported head initializes through the shared output projection interface."""
    obs = make_obs(NUM_ENVS, OBS_DIM)
    network_cfg = {"class_name": network, "hidden_dim": 16, "num_blocks": 1} if network else None
    model = MLPModel(
        obs,
        OBS_GROUPS,
        "actor",
        NUM_ACTIONS,
        hidden_dims=[16],
        distribution_cfg={"class_name": distribution},
        network_cfg=network_cfg,
    )
    outputs = model(obs, stochastic_output=True)
    assert outputs.shape == (NUM_ENVS, NUM_ACTIONS)
    assert torch.isfinite(outputs).all()
    torch.jit.script(model.eval().as_jit())


def test_mirror_history_and_validation() -> None:
    """Preserve time order and reject invalid mirror rules."""
    from rsl_rl.modules import MirrorSpec

    frame = MirrorSpec.concat(MirrorSpec.paired(2), MirrorSpec.signed_permutation([0], [-1]))
    assert not frame.is_paired()
    assert frame.orbit_slots() == (1, [0, 0, 1])
    assert frame.unsigned().orbit_slots() == (2, [0, 0, 1])
    history = frame.repeat(2)
    x = torch.arange(6)
    assert history.apply(x).tolist() == [1, 0, -2, 4, 3, -5]
    assert torch.equal(history.apply(history.apply(x)), x)
    assert MirrorSpec.signed_permutation(**history.to_dict()) == history
    with pytest.raises(ValueError):
        MirrorSpec.signed_permutation([1, 0], [-1, 1])
    with pytest.raises(ValueError):
        MirrorSpec.signed_permutation([0, 0], [1, 1])
    with pytest.raises(ValueError):
        MirrorSpec.paired(3)


def test_se_linear_script() -> None:
    """Script the shared layer directly without materializing a dense layer."""
    from rsl_rl.modules import MirrorSpec, SELinear

    layer = SELinear(MirrorSpec.identity(3), MirrorSpec.paired(4))
    x = torch.randn(5, 3)
    torch.testing.assert_close(torch.jit.script(layer)(x), layer(x), atol=0, rtol=0)


def test_se_linear_scale_head_requires_bias() -> None:
    """Reject a missing bias before changing any scale weights."""
    from rsl_rl.modules import MirrorSpec, SELinear

    layer = SELinear(MirrorSpec.paired(6), MirrorSpec.paired(4), bias=False)
    before = layer.weight.detach().clone()
    with pytest.raises(ValueError, match="bias"):
        layer.init_scale_head(2, 0.5)
    assert torch.equal(layer.weight, before)


def test_se_mlp_survives_optimizer_step() -> None:
    """Check the output sign, invariant bias and gradients in double precision."""
    from rsl_rl.modules import SEMLP, MirrorSpec

    spec = MirrorSpec.signed_permutation([1, 0, 2, 3], [-1, -1, -1, 1])
    model = SEMLP(4, 4, input_spec=spec, output_spec=spec, hidden_dims=[8, 6]).double()
    x = torch.randn(5, 4, dtype=torch.float64)
    optimizer = torch.optim.Adam(model.parameters())
    model(x).square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    optimizer.step()
    torch.testing.assert_close(model(spec.apply(x)), spec.apply(model(x)), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("role", ["critic", "value"])
def test_se_group_order_and_privileged_values(role: str) -> None:
    """Combine differently transformed groups in configured order."""
    from rsl_rl.models import SEMLPModel
    from rsl_rl.modules import MirrorSpec

    obs = make_obs(4, 8)
    obs["privileged"] = torch.randn(4, 1)
    groups = {role: ["privileged", "policy"]}
    rules = {"policy": MirrorSpec.paired(8), "privileged": MirrorSpec.signed_permutation([0], [-1])}
    model = SEMLPModel(obs, groups, role, 1, equivariance_cfg={"observations": rules}, hidden_dims=[8])
    mirrored = obs.clone()
    for key, rule in rules.items():
        mirrored[key] = rule.apply(obs[key])
    torch.testing.assert_close(model(obs), model(mirrored), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("role", ["student", "teacher", "policy"])
def test_se_deterministic_actions(role: str) -> None:
    """Apply the action mirror to deterministic policies."""
    from rsl_rl.models import SEMLPModel
    from rsl_rl.modules import MirrorSpec

    obs = make_obs(4, 8)
    policy, actions = MirrorSpec.paired(8), MirrorSpec.paired(2)
    cfg = {"observations": {"policy": policy}, "actions": actions}
    model = SEMLPModel(obs, {role: ["policy"]}, role, 2, equivariance_cfg=cfg, hidden_dims=[8])
    mirrored = obs.clone()
    mirrored["policy"] = policy.apply(obs["policy"])
    torch.testing.assert_close(model(mirrored), actions.apply(model(obs)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
def test_se_cuda_replay_multiple_forwards() -> None:
    """Keep outputs, saved activations and returned gradients independent across calls."""
    import copy

    from rsl_rl.modules import SEMLP, MirrorSpec

    spec = MirrorSpec.signed_permutation([1, 0, 2, 3], [-1, -1, -1, 1])
    model = SEMLP(4, 4, input_spec=spec, output_spec=spec, hidden_dims=[16]).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    x = torch.randn(8, 4, device="cuda", requires_grad=True)
    with torch.inference_mode():
        for _ in range(5):
            model(x)
    for _ in range(3):
        model(x).sum().backward()
    for _ in range(2):
        optimizer.zero_grad()
        y = torch.randn_like(x, requires_grad=True)
        first = model(x)
        second = model(y)
        inputs = (x, y, *model.parameters())
        actual = torch.autograd.grad(first.square().sum() + second.sum(), inputs)
        expected = torch.autograd.grad(model._eager(x).square().sum() + model._eager(y).sum(), inputs)
        torch.testing.assert_close(actual, expected)
        for p, g in zip(model.parameters(), actual[2:]):
            p.grad = g
        optimizer.step()
        with torch.no_grad():
            torch.testing.assert_close(model(x), model._eager(x))
    with torch.no_grad():
        torch.testing.assert_close(copy.deepcopy(model)(x), model._eager(x))
        torch.testing.assert_close(model(x[:2]), model._eager(x[:2]))


def _warm_se_mlp() -> tuple[torch.nn.Module, torch.Tensor]:
    from rsl_rl.modules import SEMLP, MirrorSpec

    spec = MirrorSpec.paired(4)
    model = SEMLP(4, 4, input_spec=spec, output_spec=spec, hidden_dims=[16]).cuda()
    x = torch.randn(8, 4, device="cuda")
    for _ in range(4):
        model(x).sum().backward()
        with torch.no_grad():
            model(x)
    return model, x


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
@pytest.mark.parametrize("warmup", [0, 1, None])
def test_se_external_capture_releases_graphs(warmup: int | None) -> None:
    """Drop both internal graphs when an outer graph takes over."""
    import weakref

    from rsl_rl.utils import CudaGraphCallable

    model, x = _warm_se_mlp()
    training = weakref.ref(model._training_cache.graph)
    inference = weakref.ref(model._inference_cache.graph)
    with torch.no_grad():
        if warmup is None:
            graph = torch.cuda.CUDAGraph()
            with CudaGraphCallable.capture_scope(), torch.cuda.graph(graph):
                output = model(x)
            x.add_(1)
            graph.replay()
        else:
            outer = CudaGraphCallable(lambda arg: {"y": model(arg)}, "cuda", num_warmup=warmup)
            outer(x)
            outer(x)
            assert outer.graph is not None
            x.add_(1)
            output = outer(x)["y"]
        assert training() is None and inference() is None
        torch.testing.assert_close(output, model._eager(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
def test_se_compile_releases_graphs() -> None:
    """Release existing graphs on nested SE modules when switching to compilation."""
    import weakref

    from rsl_rl.utils import compile_model

    layer, _ = _warm_se_mlp()
    training = weakref.ref(layer._training_cache.graph)
    inference = weakref.ref(layer._inference_cache.graph)
    compile_model(torch.nn.Sequential(layer), "default")
    assert training() is None and inference() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
def test_residual_se_outer_graph_eval_gradient() -> None:
    """Keep the eval gradient when the same outer graph updates BatchNorm before backward."""
    import copy

    from rsl_rl.modules import MirrorSpec, ResidualSEMLP
    from rsl_rl.utils import CudaGraphCallable

    pytest.importorskip("triton")
    torch.manual_seed(42)
    spec = MirrorSpec.paired(4)
    model = (
        ResidualSEMLP(4, 4, input_spec=spec, output_spec=spec, hidden_dim=16, num_blocks=1, batch_norm_momentum=0.5)
        .cuda()
        .requires_grad_(False)
    )
    reference = copy.deepcopy(model).eval()

    def step(x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = x.detach().requires_grad_(True)
        loss = model.eval()(z).square().mean()
        with torch.no_grad():
            model.train()(5 * x + 10)
        return {"grad": torch.autograd.grad(loss, z)[0]}

    outer = CudaGraphCallable(step, "cuda", num_warmup=1)
    for _ in range(3):
        x = torch.randn(32, 4, device="cuda", requires_grad=True)
        reference.load_state_dict(model.state_dict())
        (expected,) = torch.autograd.grad(reference._eager(x).square().mean(), x)
        torch.testing.assert_close(outer(x.detach())["grad"], expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
@pytest.mark.parametrize("autocast", [False, True])
@torch.no_grad()
def test_residual_se_capture_fallback(autocast: bool) -> None:
    """Release a cached residual graph even when the outer graph needs the eager path."""
    import weakref

    from rsl_rl.modules import MirrorSpec, ResidualSEMLP
    from rsl_rl.utils import CudaGraphCallable

    pytest.importorskip("triton")
    spec = MirrorSpec.paired(4)
    model = ResidualSEMLP(4, 4, input_spec=spec, output_spec=spec, hidden_dim=16, num_blocks=1).cuda().eval()
    x = torch.randn(8193, 4, device="cuda")
    for _ in range(4):
        model(x[:8192])
    cached = weakref.ref(model._inference_cache.graph)
    outer = CudaGraphCallable(lambda arg: {"y": model(arg)}, "cuda", num_warmup=1)
    with torch.autocast("cuda", enabled=autocast):
        arg = x[:32] if autocast else x
        outer(arg)
        assert cached() is None
        torch.testing.assert_close(outer(arg)["y"], model._eager(arg))
    model(x[:8192])
    assert "_inference_cache" not in vars(model)


def test_residual_se_mlp_initializes_only_shared_weights() -> None:
    """Apply orthogonal initialization once per shared weight without constructing ordinary linear layers."""
    from unittest.mock import patch

    from rsl_rl.modules import MirrorSpec, ResidualSEMLP, SELinear

    spec = MirrorSpec.paired(4)
    with (
        patch.object(torch.nn.Linear, "reset_parameters", side_effect=AssertionError("Unexpected dense layer")),
        patch.object(torch.nn.init, "orthogonal_", wraps=torch.nn.init.orthogonal_) as orthogonal,
    ):
        model = ResidualSEMLP(4, 4, input_spec=spec, output_spec=spec, hidden_dim=8, num_blocks=1)

    weights = [layer.weight for layer in model.modules() if isinstance(layer, SELinear)]
    assert [id(call.args[0]) for call in orthogonal.call_args_list] == [id(weight) for weight in weights]


def test_residual_se_mlp_projection() -> None:
    """Project expanded rows and retain symmetry with signed inputs and outputs."""
    from rsl_rl.modules import MirrorSpec, ResidualSEMLP, SELinear

    spec = MirrorSpec.signed_permutation([1, 0, 2, 3], [-1, -1, -1, 1])
    model = ResidualSEMLP(4, 4, input_spec=spec, output_spec=spec, hidden_dim=8).double()
    assert model.input_layer.bias is None
    optimizer = torch.optim.Adam(model.parameters())
    x = torch.randn(32, 4, dtype=torch.float64) + torch.arange(4)
    model(x).square().sum().backward()
    optimizer.step()
    with torch.no_grad():
        model.output_layer.weight[:, 0].mul_(2)
        expected = torch.nn.functional.normalize(model.output_layer.expanded()[0], dim=1, eps=1e-8)
    model.normalize_parameters()
    torch.testing.assert_close(model.output_layer.expanded()[0], expected)
    for layer in model.modules():
        if isinstance(layer, SELinear):
            weights, _ = layer.expanded()
            torch.testing.assert_close(weights.norm(dim=1), torch.ones_like(weights[:, 0]))
    model.eval()
    torch.testing.assert_close(model(spec.apply(x)), spec.apply(model(x)), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(model.materialize()(x), model(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
def test_residual_se_cuda_replay() -> None:
    """Compare replay gradients and running statistics with the expanded residual network."""
    import copy

    from rsl_rl.modules import MirrorSpec, ResidualMLP, ResidualSEMLP

    pytest.importorskip("triton")
    torch.manual_seed(42)
    spec = MirrorSpec.signed_permutation([1, 0, 2, 3], [-1, -1, -1, 1])
    model = ResidualSEMLP(4, (2, 2), input_spec=spec, output_spec=spec, hidden_dim=16, num_blocks=1).cuda()
    reference = copy.deepcopy(model)
    x = torch.randn(3, 7, 4, device="cuda", requires_grad=True)
    for _ in range(4):
        model(x)
        ResidualMLP.forward(reference, x)
    loss = model(x).square().mean() + model(x + 1).mean()
    expected = ResidualMLP.forward(reference, x).square().mean() + ResidualMLP.forward(reference, x + 1).mean()
    torch.testing.assert_close(loss, expected)
    model.eval()
    pending = model(x).sum()
    grads = torch.autograd.grad(loss, (x, *model.parameters()))
    target = torch.autograd.grad(expected, (x, *reference.parameters()))
    torch.testing.assert_close(grads, target, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(model.state_dict(), reference.state_dict())
    reference.eval()
    expected = ResidualMLP.forward(reference, x).sum()
    torch.testing.assert_close(torch.autograd.grad(pending, x), torch.autograd.grad(expected, x))
    loss = sum(model(x).square().mean() for _ in range(4))
    assert model._training_cache.graph is not None
    expected = 4 * ResidualMLP.forward(reference, x).square().mean()
    grads = torch.autograd.grad(loss, (x, *model.parameters()))
    target = torch.autograd.grad(expected, (x, *reference.parameters()))
    torch.testing.assert_close(grads, target, atol=1e-5, rtol=1e-5)
    loss = model(x).sum()
    with torch.no_grad():
        model.train()(5 * x + 10)
    model.eval()
    torch.testing.assert_close(model(x), model._eager(x), atol=1e-5, rtol=1e-5)
    model.train()
    (first,) = torch.autograd.grad(loss, x, retain_graph=True)
    (grad,) = torch.autograd.grad(loss, x, create_graph=True)
    (ref_grad,) = torch.autograd.grad(ResidualMLP.forward(reference, x).sum(), x, create_graph=True)
    torch.testing.assert_close(first, ref_grad)
    torch.testing.assert_close(grad, ref_grad)
    torch.testing.assert_close(torch.autograd.grad(grad.sum(), x), torch.autograd.grad(ref_grad.sum(), x))
    model.eval()
    with torch.no_grad():
        for _ in range(4):
            model(x)
        model.blocks[0].linear1.weight.mul_(0.5)
        torch.testing.assert_close(model(x), model.materialize()(x), atol=1e-5, rtol=1e-5)
        model.train()
        for _ in range(5):
            model(x)
        assert model.blocks[0].norm1.num_batches_tracked.item() == 12
