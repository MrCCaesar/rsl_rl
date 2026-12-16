# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CUDA replay for the deterministic, fixed-shape portions of mirror-equivariant networks."""

from __future__ import annotations

import copy
import torch
from collections.abc import Callable, Generator
from contextlib import contextmanager
from threading import local
from typing import Any

from rsl_rl.utils import CudaGraphCallable

Tensor = torch.Tensor
Tensors = tuple[Tensor, ...]
_capture_streams = local()
_CACHE_KEYS = ("_training_cache", "_inference_cache", "_dense")


@contextmanager
def _record(graph: torch.cuda.CUDAGraph) -> Generator[None, None, None]:
    graph.capture_begin(capture_error_mode="thread_local")
    try:
        yield
    finally:
        graph.capture_end()


@contextmanager
def _side_stream() -> Generator[None, None, None]:
    caller = torch.cuda.current_stream()
    streams = _capture_streams.__dict__
    if caller.device not in streams:
        streams[caller.device] = torch.cuda.Stream(device=caller.device)
    stream = streams[caller.device]
    stream.wait_stream(caller)
    try:
        with torch.cuda.stream(stream):
            yield
    finally:
        caller.wait_stream(stream)


def _tuple(output: Tensor | Tensors) -> Tensors:
    return output if isinstance(output, tuple) else (output,)


@contextmanager
def _preserve_stats(model: Any) -> Generator[None, None, None]:
    """Discard running-stat updates from warmup and backward recomputation."""
    stats = [
        (buf, buf.clone())
        for layer in model.modules()
        if isinstance(layer, torch.nn.BatchNorm1d) and layer.training and layer.track_running_stats
        for buf in (layer.running_mean, layer.running_var, layer.num_batches_tracked)
    ]
    try:
        yield
    finally:
        for buf, saved in stats:
            buf.copy_(saved)


class _Training:
    """Capture the forward and vector-Jacobian product separately for arbitrary loss functions."""

    def __init__(self, model: Any, args: Tensors, params: Tensors) -> None:
        self.inputs = tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in args)
        self.generation = 0
        self.forward = torch.cuda.CUDAGraph()
        self.backward = torch.cuda.CUDAGraph()
        aliases = {id(p): p.detach().requires_grad_(p.requires_grad) for p in params}
        aliases.update({id(b): b for b in model.buffers()})
        self.eval_stats = [
            (buf, buf.clone())
            for layer in model.modules()
            if isinstance(layer, torch.nn.BatchNorm1d) and not layer.training and layer.track_running_stats
            for buf in (layer.running_mean, layer.running_var)
        ]
        aliases.update({id(buf): private for buf, private in self.eval_stats})
        self.model = copy.deepcopy(model, aliases)
        fn = self.model._capture_forward
        surface = self.inputs + tuple(aliases[id(p)] for p in params)
        wrt = tuple(x for x in surface if x.requires_grad)
        with _side_stream(), _preserve_stats(self.model):
            warm = _tuple(fn(*self.inputs))
            self.seeds = tuple(torch.zeros_like(t) for t in warm)
            torch.autograd.grad(warm, wrt, self.seeds)
            with _record(self.forward):
                outputs = _tuple(fn(*self.inputs))
            with _record(self.backward):
                grads = iter(torch.autograd.grad(outputs, wrt, self.seeds))
            self.outputs = tuple(o.detach() for o in outputs)
            self.derivatives = tuple(next(grads) if x.requires_grad else None for x in surface)
        self.inputs = tuple(x.detach() for x in self.inputs)
        for captured, original in zip(self.model.modules(), model.modules()):
            captured._parameters.update(original._parameters)

    def load_stats(self, stats: Tensors) -> None:
        for (_, private), value in zip(self.eval_stats, stats):
            private.copy_(value)

    def run(self, args: Tensors) -> None:
        for dst, src in zip(self.inputs, args):
            dst.copy_(src)
        self.generation += 1
        self.forward.replay()


class _Replay(torch.autograd.Function):
    """Return independent tensors and restore activations for out-of-order backward calls."""

    @staticmethod
    def forward(ctx: Any, graph: _Training, *args: Tensor) -> Tensors:
        ctx.graph = graph
        stats = tuple(buf.clone() for buf, _ in graph.eval_stats)
        ctx.save_for_backward(*stats, *args)
        graph.load_stats(stats)
        graph.run(args)
        ctx.generation = graph.generation
        return tuple(t.clone() for t in graph.outputs)

    @staticmethod
    def backward(ctx: Any, *grads: Tensor) -> tuple:
        graph = ctx.graph
        saved = ctx.saved_tensors
        n_stats = len(graph.eval_stats)
        args = saved[n_stats:]
        if ctx.generation != graph.generation:
            graph.load_stats(saved[:n_stats])
        if torch.is_grad_enabled():
            graph.generation += 1
            n = len(graph.inputs)
            inputs = tuple(x.clone() for x in args[:n])
            with _preserve_stats(graph.model):
                outputs = graph.model._eager(*inputs)
            wrt = [arg for arg in (*inputs, *args[n:]) if arg.requires_grad]
            derivatives = iter(torch.autograd.grad(outputs, wrt, grads, create_graph=True))
            return (None, *(next(derivatives) if arg.requires_grad else None for arg in args))
        if ctx.generation != graph.generation:
            with _preserve_stats(graph.model):
                graph.run(args)
        for dst, src in zip(graph.seeds, grads):
            dst.copy_(src)
        graph.backward.replay()
        graph.generation += 1
        return (None, *(d.clone() if d is not None else None for d in graph.derivatives))


class _Inference:
    """Replay dense layers with fixed storage, refreshing weights on optimizer updates."""

    def __init__(self, model: Any, args: Tensors, versions: tuple[int, ...]) -> None:
        self.weights = model._inference_weights()
        self.versions = versions
        self.inputs = tuple(x.detach().clone() for x in args)
        self.graph = torch.cuda.CUDAGraph()
        with _side_stream(), _preserve_stats(model):
            model._inference(self.weights, *self.inputs)
            with _record(self.graph):
                self.output = model._inference(self.weights, *self.inputs)

    def run(self, model: Any, args: Tensors, versions: tuple[int, ...]) -> Tensor:
        if versions != self.versions:
            for old, new in zip(self.weights, model._inference_weights()):
                old.copy_(new)
            self.versions = versions
        for dst, src in zip(self.inputs, args):
            dst.copy_(src)
        self.graph.replay()
        return self.output.clone()


class _Execution:
    """Keep at most one shape per mode and never serialize process-local CUDA resources."""

    def __init__(self) -> None:
        self.key: tuple | None = None
        self.count = 0
        self.graph: _Training | _Inference | None = None

    def call(self, model: Any, args: Tensors, training: bool) -> Tensor | Tensors:
        params = model._replay_parameters()
        if any(p.is_inference() or p._backward_hooks for p in params):
            return model._eager(*args)
        if training and not any(t.requires_grad for t in params + args):
            return model._eager(*args)
        key = (
            tuple((t.shape, t.requires_grad) for t in args),
            tuple((p.data_ptr(), p.requires_grad) for p in params),
            torch.cuda.current_stream().cuda_stream,
            model.training,
            model._replay_state(),
        )
        if self.key != key:
            self.key = key
            self.count = 0
            self.graph = None
        if self.count < 3:
            self.count += 1
            return model._eager(*args)
        if training:
            if self.graph is None:
                self.graph = _Training(model, args, params)
            out = _Replay.apply(self.graph, *args, *params)
            return out[0] if len(out) == 1 else out
        versions = tuple(p._version for p in params)
        if self.graph is None:
            with torch.inference_mode(False), torch.no_grad():
                self.graph = _Inference(model, args, versions)
        return self.graph.run(model, args, versions)


class CudaExecution:
    """Use eager PyTorch for dynamic execution and when an outer graph owns capture."""

    def __getstate__(self) -> dict:
        """Omit derived weights and CUDA graph handles from copies and checkpoints."""
        state = super().__getstate__()
        for key in (*_CACHE_KEYS, "_external_capture"):
            state.pop(key, None)
        return state

    def _clear_cache(self) -> None:
        for key in _CACHE_KEYS:
            self.__dict__.pop(key, None)

    def _apply(self, fn: Callable, recurse: bool = True) -> Any:
        self._clear_cache()
        return super()._apply(fn, recurse)

    def _capture_forward(self, *args: Tensor) -> Tensor | Tensors:
        return self._eager(*args)

    def _replay_state(self) -> tuple:
        return ()

    def _replay_parameters(self) -> Tensors:
        return tuple(self.parameters())

    def _execute(self, *args: Tensor, fallback: bool = False) -> Tensor | Tensors:
        x = args[0]
        if not x.is_cuda or torch.compiler.is_compiling():
            return self._eager(*args)
        scope = CudaGraphCallable.current_scope.get()
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing or scope is not None:
            if scope is not None and any(key in self.__dict__ for key in _CACHE_KEYS):
                scope.callback(self._clear_cache)
            if capturing:
                self._external_capture = True
            return self._eager(*args) if fallback else self._capture_forward(*args)
        if self.__dict__.get("_external_capture", False):
            self._clear_cache()
            return self._eager(*args)
        if (
            fallback
            or torch.is_autocast_enabled()
            or torch.cuda.current_device() != x.device.index
            or torch.distributed.is_initialized()
            or torch.jit.is_tracing()
            or torch.is_anomaly_enabled()
            or torch._C._are_functorch_transforms_active()
            or any(t.dtype != torch.float32 or t.device != x.device for t in args)
            or any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks for m in self._modules.values())
        ):
            return self._eager(*args)
        training = torch.is_grad_enabled()
        if hasattr(self, "_gru_inference"):
            if not training:
                return self._gru_inference(*args)
            if not self.training:
                return self._eager(*args)
        attr = "_training_cache" if training else "_inference_cache"
        state = self.__dict__.get(attr)
        if state is None:
            state = _Execution()
            setattr(self, attr, state)
        return state.call(self, args, training)


class SequentialExecution(CudaExecution):
    """Execute cascades of deterministic SE layers with direct parameter access."""

    def _replay_parameters(self) -> Tensors:
        return tuple(p for layer in self._modules.values() for p in layer._parameters.values() if p is not None)

    def _eager(self, x: Tensor) -> Tensor:
        return super().forward(x)

    def forward(self, x: Tensor) -> Tensor:
        """Evaluate the network, reusing fixed-shape CUDA work when available."""
        return self._execute(x)
