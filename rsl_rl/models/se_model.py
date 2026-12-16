# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configurable mirror-equivariant policy and value models."""

from __future__ import annotations

import copy
import torch.nn as nn
from tensordict import TensorDict
from typing import Any

from rsl_rl.models.cnn_model import CNNModel, QCNNModel
from rsl_rl.models.mlp_model import MLPModel, QMLPModel
from rsl_rl.models.rnn_model import RNNModel
from rsl_rl.modules import (
    SECNN,
    SEGRU,
    SEMLP,
    GaussianDistribution,
    MirrorSpec,
    ResidualSEMLP,
    SEEmpiricalNormalization,
    SEGaussianDistribution,
    SESquashedGaussianDistribution,
    SquashedGaussianDistribution,
)
from rsl_rl.utils import resolve_class


def _vector(rule: dict | MirrorSpec, width: int, key: str) -> MirrorSpec:
    if not isinstance(rule, MirrorSpec) and (not isinstance(rule, dict) or set(rule) != {"permutation", "signs"}):
        raise ValueError(f"Expected a signed permutation for {key}.")
    spec = rule if isinstance(rule, MirrorSpec) else MirrorSpec.signed_permutation(**rule)
    if len(spec) != width:
        raise ValueError(f"Mirror width for {key} is {len(spec)}, expected {width}.")
    return spec


def _encoders(
    obs: TensorDict, keys: list[str], rules: dict, cnn_cfg: dict | None, cnns: nn.ModuleDict | None
) -> nn.ModuleDict:
    if not keys or (cnns is not None and set(cnns) != set(keys)):
        raise ValueError("SECNNModel requires matching image groups.")
    encoders = nn.ModuleDict()
    for key in keys:
        if rules.get(key) != {"flip": "horizontal"}:
            raise ValueError(f"Expected a horizontal image mirror for {key}.")
        if cnns is not None:
            if not isinstance(cnns[key], SECNN):
                raise ValueError("Only SECNN encoders can be shared with SECNNModel.")
            encoders[key] = cnns[key]
        else:
            if not cnn_cfg:
                raise ValueError("SECNNModel requires cnn_cfg when encoders are not shared.")
            shape = obs[key].shape
            cfg = cnn_cfg[key] if all(isinstance(v, dict) for v in cnn_cfg.values()) else cnn_cfg
            encoders[key] = SECNN(shape[2:], shape[1], **cfg)
    return encoders


def _standard_network(network: nn.Sequential | ResidualSEMLP) -> nn.Module:
    if isinstance(network, ResidualSEMLP):
        return network.materialize()
    return nn.Sequential(*(m.materialize() if hasattr(m, "materialize") else m for m in network))


class _SEModel:
    """Adapt model construction while retaining the existing training interfaces."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        action_dim: int | None = None,
        *,
        equivariance_cfg: dict,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the mirror representation in the same order as get_latent."""
        network_cfg = kwargs.pop("network_cfg", None)
        keys = obs_groups[obs_set]
        rules = equivariance_cfg["observations"]
        missing = set(keys) - rules.keys()
        if missing:
            raise ValueError(f"Missing mirror rules for {sorted(missing)}.")
        vectors = MirrorSpec.concat(*(_vector(rules[k], obs[k].shape[-1], k) for k in keys if obs[k].ndim == 2))
        latent = vectors
        if isinstance(self, CNNModel):
            images = [k for k in keys if obs[k].ndim == 4]
            cnns = _encoders(obs, images, rules, kwargs.pop("cnn_cfg", None), kwargs.get("cnns"))
            kwargs["cnns"] = cnns
            latent = MirrorSpec.concat(vectors, *(cnns[k].output_spec for k in images))
        if isinstance(self, RNNModel):
            if kwargs.setdefault("rnn_type", "gru").lower() != "gru":
                raise ValueError("SEGRUModel only supports GRU.")
            latent = MirrorSpec.paired(kwargs.get("rnn_hidden_dim", 256))
        output = MirrorSpec.identity(output_dim)
        if isinstance(self, (QMLPModel, QCNNModel)):
            if action_dim is None or distribution_cfg is not None:
                raise ValueError("SE Q models require action_dim and no distribution.")
            kwargs["action_dim"] = action_dim
            latent = MirrorSpec.concat(latent, _vector(equivariance_cfg.get("actions", {}), action_dim, "actions"))
        elif action_dim is not None:
            raise ValueError("Only Q models accept action_dim.")
        elif (
            distribution_cfg is not None
            or obs_set in ("actor", "student", "teacher")
            or (obs_set != "critic" and "actions" in equivariance_cfg)
        ):
            output = _vector(equivariance_cfg.get("actions", {}), output_dim, "actions")
            if distribution_cfg is not None:
                dist, params = resolve_class(distribution_cfg)
                params["action_spec"] = output
                if dist in (GaussianDistribution, SEGaussianDistribution):
                    dist = SEGaussianDistribution
                elif dist in (SquashedGaussianDistribution, SESquashedGaussianDistribution):
                    dist = SESquashedGaussianDistribution
                    output = MirrorSpec.concat(output, MirrorSpec(output.permutation, (1,) * output_dim))
                else:
                    raise ValueError("SE actors require a Gaussian or squashed Gaussian distribution.")
                distribution_cfg = {"class_name": dist, **params}
        if network_cfg is None:
            network = {"class_name": SEMLP, "hidden_dims": hidden_dims, "activation": activation}
        else:
            cls, params = resolve_class(network_cfg)
            if cls is not ResidualSEMLP or not isinstance(self, (SEMLPModel, QSEMLPModel)):
                raise ValueError("Only SEMLPModel and QSEMLPModel support network_cfg with ResidualSEMLP.")
            network = {"class_name": cls, **params}
        network.update(input_spec=latent, output_spec=output)
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            obs_normalization=obs_normalization,
            network_cfg=network,
            distribution_cfg=distribution_cfg,
            **kwargs,
        )
        if obs_normalization and len(vectors):
            self.obs_normalizer = SEEmpiricalNormalization(vectors)
        if isinstance(self, RNNModel):
            self.rnn.rnn = SEGRU(vectors, self.latent_dim, kwargs.get("rnn_num_layers", 1))

    def _export(self, onnx: bool) -> nn.Module:
        model = copy.copy(self)
        model._modules = self._modules.copy()
        model.mlp = _standard_network(self.mlp)
        if isinstance(self, CNNModel):
            model.cnns = nn.ModuleDict({k: _standard_network(v) for k, v in self.cnns.items()})
        if isinstance(self, RNNModel):
            model.rnn = copy.copy(self.rnn)
            model.rnn._modules = self.rnn._modules.copy()
            model.rnn.rnn = self.rnn.rnn.materialize()
        parent = super(_SEModel, model)
        return parent.as_onnx() if onnx else parent.as_jit()

    def as_jit(self) -> nn.Module:
        """Export a deterministic policy with standard PyTorch operators."""
        return self._export(False)

    def as_onnx(self) -> nn.Module:
        """Build the standard ONNX wrapper with expanded weights."""
        return self._export(True)


class SEMLPModel(_SEModel, MLPModel):
    """Mirror-equivariant vector actor or invariant state value."""


class QSEMLPModel(_SEModel, QMLPModel):
    """Invariant vector action value."""


class SECNNModel(_SEModel, CNNModel):
    """Mirror-equivariant visual actor or invariant state value."""


class QSECNNModel(_SEModel, QCNNModel):
    """Invariant visual action value."""


class SEGRUModel(_SEModel, RNNModel):
    """Recurrent actor or state value with a mirror-paired hidden state."""
