# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single-device on-policy TrustLoco training."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from tensordict import TensorDict
from torch import nn

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.models.trustloco import History, Student, TrustLocoActor, encoder, split_policy
from rsl_rl.modules.trust_fusion import MaskSchedule, TrustFusion
from rsl_rl.modules.visual_trust import DepthAE
from rsl_rl.storage.depth_sequence import DepthSequence, Frame
from rsl_rl.storage.rollout_storage import RolloutStorage


def critic_inputs(obs: TensorDict, width: int = 57) -> TensorDict:
    """Pack only the five value inputs without advancing the camera."""
    current, history = split_policy(obs["policy"], width)
    return TensorDict(
        dict(current=current, history=history.flatten(1), scan=obs["scan"], velocity=obs["velocity"], priv=obs["priv"]),
        batch_size=[len(current)],
    )


def student_count(k: int, n: int, start: int, end: int) -> int:
    """Count whole environments assigned to the student."""
    return round(n * max(0.0, min(1.0, (k - start) / (end - start))))


class TrustLocoPPO(PPO):
    """PPO owns the teacher and shared head. Each auxiliary module owns one optimizer."""

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> TrustLocoPPO:
        """Resolve the runner configuration against a compact rollout schema."""
        if cfg.get("multi_gpu") or cfg["algorithm"].get("use_mixed_precision"):
            raise ValueError("TrustLoco requires single-device FP32 training")
        width = cfg["algorithm"].get("frame_width", 57)
        sizes = {
            "scan": (176,),
            "velocity": (3,),
            "priv": (41,),
            "depth": (55, 85),
            "frame_new": (1,),
            "terrain_id": (1,),
        }
        for name, shape in sizes.items():
            if obs[name].shape != (env.num_envs, *shape):
                raise ValueError(f"Invalid {name} shape: {obs[name].shape}")
        if cfg["obs_groups"]["critic"] != ["current", "scan", "velocity", "priv", "history"]:
            raise ValueError("Invalid TrustLoco critic order")
        sample = critic_inputs(obs, width)
        sample["role_s"] = sample["frame_new"] = obs["frame_new"].bool()
        for name, size in (("z_used", 32), ("v_hat", 3), ("b_student", 20)):
            sample[name] = sample["current"].new_zeros(env.num_envs, size)
        return PPO.construct_algorithm(sample, env, cfg, device)

    def __init__(
        self,
        actor: TrustLocoActor,
        critic: MLPModel,
        storage: RolloutStorage,
        *,
        frame_width: int = 57,
        student_start: int = 3000,
        student_end: int = 5000,
        mask_start: int = 7000,
        mlp_fusion: bool = False,
        **kwargs: object,
    ) -> None:
        """Initialize the model and its buffers."""
        super().__init__(actor, critic, storage, **kwargs)
        if not 0 <= student_start < student_end <= mask_start:
            raise ValueError("Invalid curriculum boundaries")
        self.width = frame_width
        self.schedule_steps = (student_start, student_end, mask_start)
        self.k = 0
        self.aux = nn.ModuleDict(
            dict(
                history=History(self.width),
                estimator=encoder([self.width, 128, 64, 3]),
                fusion=TrustFusion(self.width, mlp_fusion),
                ae=DepthAE(),
            )
        ).to(self.device)
        rates = dict(history=2e-4, estimator=1e-4, fusion=1e-3, ae=1e-4)
        self.optimizers = {key: torch.optim.Adam(model.parameters(), lr=rates[key]) for key, model in self.aux.items()}
        self.sequence = DepthSequence()
        n = storage.num_envs
        self.masks = MaskSchedule(n, self.device)
        self.env_ids = torch.arange(n, device=self.device)
        self.hidden = torch.zeros(1, n, 128, device=self.device)
        self.teacher = torch.zeros(n, 32, device=self.device)
        self.student = torch.zeros_like(self.teacher)
        self.pending = torch.ones(n, dtype=torch.bool, device=self.device)
        self.stats = {}
        self.visibility = torch.zeros(4, 4, device=self.device)

    @torch.no_grad()
    def act(self, obs: TensorDict) -> torch.Tensor:
        """Snapshot behavior features and advance both roles on a fresh image."""
        start, end, mask_start = self.schedule_steps
        self.actor.scan.requires_grad_(self.k < end)
        sample = critic_inputs(obs, self.width)
        history = sample["history"].reshape(-1, 10, self.width)
        role = self.env_ids < student_count(self.k, len(self.env_ids), start, end)
        fresh = obs["frame_new"].bool()
        if fresh.any():
            if not fresh.all():
                raise ValueError("The visual clock must be shared across environments")
            visible = self.masks.sample(obs["terrain_id"], self.k >= mask_start)
            frame = {**sample, "depth": obs["depth"]}
            self.sequence.append(frame, visible, self.pending, self.hidden)
            self.teacher.copy_(self.actor.scan(sample["scan"]))
            student, hidden, _ = self.aux["fusion"](
                obs["depth"], history[:, -5:], visible, ~visible.any(1), self.hidden
            )
            self.student.copy_(student)
            self.hidden.copy_(hidden)
            self.pending.zero_()
            measurements = torch.stack(
                (
                    visible.float().mean(1),
                    (~visible.any(1)).float(),
                    role.float(),
                    torch.ones_like(role, dtype=torch.float32),
                ),
                1,
            )
            self.visibility.index_add_(0, obs["terrain_id"].flatten(), measurements)
        sample.update(
            dict(
                role_s=role[:, None],
                frame_new=fresh,
                z_used=torch.where(role[:, None], self.student, self.teacher),
                b_student=self.aux["history"](history),
                v_hat=self.aux["estimator"](sample["current"]),
            )
        )
        return super().act(sample.clone())

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict
    ) -> dict[str, torch.Tensor]:
        """Store the transition and invalidate both feature holds on reset."""
        result = super().process_env_step(obs, rewards, dones, extras)
        done = dones.bool().flatten()
        self.pending |= done
        self.hidden[:, done] = 0
        self.student[done] = 0
        self.teacher[done] = 0
        return result

    def compute_returns(self, obs: TensorDict) -> None:
        """Bootstrap from the final critic observation only."""
        super().compute_returns(critic_inputs(obs, self.width))

    def _step(self, key: str, loss: torch.Tensor | None = None) -> None:
        optim = self.optimizers[key]
        if loss is not None:
            optim.zero_grad(set_to_none=True)
            loss.backward()
        norm = nn.utils.clip_grad_norm_(self.aux[key].parameters(), self.max_grad_norm, error_if_nonfinite=True)
        self.stats[f"Grad/{key}"] = norm.item()
        optim.step()

    def _train_ae(self, depth: torch.Tensor) -> float:
        self.optimizers["ae"].zero_grad(set_to_none=True)
        total = 0.0
        for batch in depth.split(512):
            loss = functional.mse_loss(self.aux["ae"](batch), batch) * len(batch) / len(depth)
            loss.backward()
            total += loss.item()
        self._step("ae")
        return total

    def _train_fusion(self, frames: list[Frame], initial: torch.Tensor) -> float:
        losses = []
        for _ in range(2):
            for ids in torch.randperm(self.storage.num_envs, device=self.device).chunk(16):
                hidden = initial[:, ids]
                loss = 0.0
                for frame in frames:
                    hidden = hidden.masked_fill(frame.reset[ids][None, :, None], 0.0)
                    z, hidden, _ = self.aux["fusion"](
                        frame.depth[ids], frame.history[ids], frame.visible[ids], frame.rejected[ids], hidden
                    )
                    with torch.no_grad():
                        target = self.actor.scan(frame.scan[ids])
                    loss = loss + (z - target).square().sum(1).mean() / len(frames)
                self._step("fusion", loss)
                losses.append(loss.item())
        return sum(losses) / len(losses)

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        """Update PPO before computing stopped auxiliary targets."""
        batch = self.storage.observations.flatten(0, 1)
        losses, stats = super().update()
        self.optimizer.zero_grad(set_to_none=True)
        v_total = b_total = 0.0
        for _ in range(self.num_learning_epochs):
            for ids in torch.randperm(len(batch), device=self.device).tensor_split(self.num_mini_batches):
                x = batch[ids]
                velocity = functional.mse_loss(self.aux["estimator"](x["current"]), x["velocity"])
                self._step("estimator", velocity)
                with torch.no_grad():
                    target = self.actor.priv(x["priv"])
                context = self.aux["history"](x["history"].reshape(-1, 10, self.width))
                error = (context - target).square().sum(1).mean()
                self._step("history", error)
                v_total += velocity.item()
                b_total += error.item()
        denom = self.num_learning_epochs * self.num_mini_batches
        losses.update(velocity=v_total / denom, context=b_total / denom)
        ae = [self._train_ae(f.depth) for f in self.sequence.new_frames()]
        fusion = [self._train_fusion(frames, initial) for frames, initial in self.sequence.windows()]
        if ae:
            losses["reconstruction"] = sum(ae) / len(ae)
        if fusion:
            losses["terrain"] = sum(fusion) / len(fusion)
        if self.actor.kl_samples:
            stats["Trust/mean_kl"] = torch.stack(self.actor.kl_samples).mean().item()
            self.actor.kl_samples.clear()
        if ae:
            counts = self.visibility[:, 3]
            stats["Trust/visible"] = (self.visibility[:, 0].sum() / counts.sum()).item()
            stats["Trust/fully_masked"] = (self.visibility[:, 1].sum() / counts.sum()).item()
            for kind, (visibility, _, students, n) in enumerate(self.visibility.tolist()):
                if n:
                    stats[f"Trust/visible_{kind}"] = visibility / n
                    stats[f"Trust/students_{kind}"] = students / n
            self.visibility.zero_()
        stats.update(self.stats)
        stats["Trust/students"] = batch["role_s"].float().mean().item()
        stats["Trust/scan_fraction"] = (~batch["role_s"] & batch["frame_new"]).float().mean().item()
        stats["Trust/ae_frames"] = len(ae)
        stats["Trust/windows"] = len(fusion)
        stats["Trust/remainder"] = len(self.sequence.frames)
        self.stats = {}
        self.k += 1
        self.actor.scan.requires_grad_(self.k < self.schedule_steps[1])
        return losses, stats

    def train_mode(self) -> None:
        """Enable training on the main and auxiliary modules."""
        super().train_mode()
        self.aux.train()

    def eval_mode(self) -> None:
        """Switch all modules to evaluation mode."""
        super().eval_mode()
        self.aux.eval()

    def get_policy(self) -> Student:
        """Expose only deterministic student components."""
        return Student(self.actor.mlp, self.aux, self.width).eval()

    def get_default_load_cfg(self) -> dict:
        """Restore auxiliary parameters alongside the primary policy."""
        return {**super().get_default_load_cfg(), "aux": True}

    def save(self) -> dict:
        """Serialize the curriculum, networks, optimizers and random streams."""
        state = super().save()
        state["trustloco"] = dict(
            aux=self.aux.state_dict(),
            optimizers={k: o.state_dict() for k, o in self.optimizers.items()},
            completed=self.k,
            schedule=self.schedule_steps,
            mlp_fusion=self.aux["fusion"].mixer is not None,
            window=(11, self.width, "oldest_first", "repeat_first"),
            scan_frozen=self.k >= self.schedule_steps[1],
            group=self.masks.group,
            local=self.masks.local,
            ticks=self.masks.ticks,
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(self.device) if torch.device(self.device).type == "cuda" else None,
        )
        return state

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        """Resume at a fresh episode boundary without stale visual history."""
        cfg = self.get_default_load_cfg() if load_cfg is None else load_cfg
        state = loaded_dict["trustloco"]
        if state["window"] != (11, self.width, "oldest_first", "repeat_first"):
            raise ValueError("Incompatible policy window")
        if state.get("mlp_fusion", False) != (self.aux["fusion"].mixer is not None):
            raise ValueError("Checkpoint and fusion architecture disagree")
        if cfg.get("iteration") and state["schedule"] != self.schedule_steps:
            raise ValueError("Incompatible curriculum")
        resume = super().load(loaded_dict, cfg, strict)
        if cfg.get("aux", True):
            self.aux.load_state_dict(state["aux"], strict=strict)
            if cfg.get("optimizer"):
                for key, optim in self.optimizers.items():
                    optim.load_state_dict(state["optimizers"][key])
        if resume:
            self.k = state["completed"]
            self.actor.scan.requires_grad_(self.k < self.schedule_steps[1])
            self.masks.group.copy_(state["group"])
            self.masks.local.copy_(state["local"])
            self.masks.ticks = state["ticks"]
            torch.set_rng_state(state["rng"].cpu())
            if state["cuda_rng"] is not None and torch.device(self.device).type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"].cpu(), self.device)
        self.sequence.clear()
        self.hidden.zero_()
        self.pending.fill_(True)
        self.student.zero_()
        self.teacher.zero_()
        return resume
