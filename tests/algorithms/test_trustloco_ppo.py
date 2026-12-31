# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""TrustLoco observation, gradient and checkpoint invariants."""

import torch
from tensordict import TensorDict
from types import SimpleNamespace

import pytest

from rsl_rl.algorithms.trustloco_ppo import TrustLocoPPO, critic_inputs, student_count
from rsl_rl.models.trustloco import split_policy


def _build() -> tuple[TrustLocoPPO, TensorDict]:
    torch.manual_seed(5)
    obs = TensorDict(
        {k: torch.randn(4, d) for k, d in {"policy": 605, "scan": 176, "velocity": 3, "priv": 41}.items()}, [4]
    )
    obs.update(
        dict(
            depth=torch.rand(4, 55, 85) - 0.5,
            frame_new=torch.ones(4, 1, dtype=torch.bool),
            terrain_id=torch.arange(4).view(-1, 1),
        )
    )
    cfg = dict(
        num_steps_per_env=24,
        multi_gpu=None,
        obs_groups={"actor": ["current"], "critic": ["current", "scan", "velocity", "priv", "history"]},
        actor=dict(
            class_name="rsl_rl.models.trustloco:TrustLocoActor",
            hidden_dims=[32],
            activation="elu",
            distribution_cfg=dict(class_name="GaussianDistribution", init_std=1.0),
        ),
        critic=dict(class_name="MLPModel", hidden_dims=[32], activation="elu"),
        algorithm=dict(
            class_name="rsl_rl.algorithms.trustloco_ppo:TrustLocoPPO", num_learning_epochs=1, num_mini_batches=2
        ),
    )
    return TrustLocoPPO.construct_algorithm(obs, SimpleNamespace(num_envs=4, num_actions=16), cfg, "cpu"), obs


def test_order_and_sizes() -> None:
    """The current frame appears only once and is excluded from both history encoders."""
    alg, obs = _build()
    obs["policy"] = torch.arange(4 * 605).reshape(4, 605).float()
    data = critic_inputs(obs)
    torch.testing.assert_close(data["current"], obs["policy"][:, -55:])
    torch.testing.assert_close(data["history"], obs["policy"][:, :-55])
    assert alg.critic.get_latent(data).shape == (4, 825)
    assert alg.actor.mlp[0].in_features == 110
    assert alg.aux["fusion"].motion[0].in_features == 275
    assert "depth" not in alg.storage.observations.keys(include_nested=False)
    assert [student_count(k, 4, 3000, 5000) for k in (2999, 3000, 4000, 5000)] == [0, 0, 2, 4]
    with pytest.raises(ValueError):
        split_policy(obs["policy"][:, :550])
    with pytest.raises(ValueError):
        split_policy(torch.zeros(4, 627))
    state = alg.save()
    state["trustloco"]["window"] = (11, 57, "oldest_first", "repeat_first")
    with pytest.raises(ValueError, match="Incompatible policy window"):
        alg.load(state)


@pytest.mark.parametrize(("k", "fresh"), [(0, True), (4000, True), (4000, False), (5000, True), (7000, True)])
def test_replay_and_gradients(k: int, fresh: bool) -> None:
    """Shuffled replay reproduces behavior probabilities without privileged velocity leakage."""
    alg, obs = _build()
    alg.k = k
    obs["frame_new"].fill_(fresh)
    actions = alg.act(obs).clone()
    snapshot = alg.transition.observations
    old = alg.transition.actions_log_prob.clone()
    obs["policy"].zero_()
    ids = torch.tensor([3, 1, 2, 0])
    shuffled = snapshot[ids]
    shuffled["velocity"].fill_(50.0)
    alg.actor(shuffled, stochastic_output=True)
    logp = alg.actor.get_output_log_prob(actions[ids])
    torch.testing.assert_close((logp - old[ids]).exp(), torch.ones_like(logp))
    logp.sum().backward()
    assert (alg.actor.scan[0].weight.grad is not None) == (fresh and k < 5000)
    assert (alg.actor.priv[0].weight.grad is not None) == (k < 5000)
    assert all(p.grad is None for p in alg.aux.parameters())
    assert all(p.grad is None for p in alg.critic.parameters())
    if k == 5000:
        student = alg.get_policy()
        policy = torch.cat((snapshot["history"], snapshot["current"]), 1)
        state = student.initial_state(policy)
        mean, state, _ = student(
            policy, obs["depth"], torch.ones(4, 25, dtype=torch.bool), torch.zeros(4, dtype=torch.bool), True, state
        )
        torch.testing.assert_close(mean, alg.actor(snapshot))
        assert not student.reset(state, torch.tensor([1, 0, 0, 0]))[0][:, 0].any()


def test_visual_windows_and_resume() -> None:
    """Five plus five frames train one eight-frame window and preserve a two-frame tail."""
    alg, obs = _build()
    alg.k = 6999
    frozen = alg.actor.scan[0].weight.clone()
    param_ids = [
        id(p)
        for opt in [alg.optimizer, *alg.optimizers.values()]
        for group in opt.param_groups
        for p in group["params"]
    ]
    assert len(set(param_ids)) == len(param_ids)
    for rollout in range(2):
        with torch.inference_mode():
            for i in range(24):
                obs["frame_new"].fill_((rollout * 24 + i) % 5 == 0)
                alg.act(obs)
                dones = torch.tensor([i in (1, 3), False, False, False])
                trunc = torch.tensor([i == 1, False, False, False])
                bootstrap = alg.gamma * alg.transition.values[:, 0] * trunc
                alg.process_env_step(obs, torch.zeros(4), dones, {"time_outs": trunc})
                torch.testing.assert_close(alg.storage.rewards[i, :, 0], bootstrap)
            if rollout == 0:
                assert alg.sequence.frames[1].reset.tolist() == [True, False, False, False]
                torch.testing.assert_close(alg.sequence.frames[0].history.flatten(1), obs["policy"][:, 275:550])
            h = alg.hidden.clone()
            alg.compute_returns(obs)
            torch.testing.assert_close(alg.hidden, h)
        losses, stats = alg.update()
        assert stats["Trust/ae_frames"] == 5 and stats["Trust/remainder"] == [5, 2][rollout]
        assert ("terrain" in losses) == bool(rollout)
        assert all(torch.isfinite(torch.tensor(list(losses.values()))))
        for key in ("history", "estimator", "ae", *(["fusion"] if rollout else [])):
            assert stats[f"Grad/{key}"] > 0
    torch.testing.assert_close(frozen, alg.actor.scan[0].weight)
    alg.load(alg.save())
    assert alg.k == 7001 and not alg.actor.scan[0].weight.requires_grad
    assert not alg.sequence.frames and not alg.hidden.any() and alg.pending.all()
