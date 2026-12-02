"""Test matrix of optimizers and learning rate schedulers: optimizer × scheduler × backend.

A `ParameterNode` w is trained by `FunctionBasedTrainer` on the least
squares loss |A w - b|² in Float64. The weights after the steps are
compared with the update rules of the optimizer and scheduler written in
NumPy (the formulas of `torch.optim`, without weight decay), so the
reference does not depend on any backend. L-BFGS is compared with the
exact minimum after enough steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS

from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.config import dtypes as qd
from qewton.optim import SGD, Adam, LBFGS, OptimizationPhase
from qewton.optim.trainer.function_trainer import FunctionBasedTrainer
from qewton.optim.trainer.optimizers.schedulers import CosineAnnealingLR, ExponentialLR, StepLR

A = np.array([[2.0, 1.0], [1.0, 3.0], [0.5, -1.0]])
b = np.array([1.0, -2.0, 0.5])
W0 = np.array([0.3, -0.7])
LR = 0.05
STEPS = 12


def gradient(w):
    return 2 * A.T @ (A @ w - b)


@dataclass
class Rule:
    """A Qewton optimizer (built for a backend) with its arguments and the
    NumPy update `step(w, g, lr, state) -> w`."""

    optimizer: Callable
    args: dict
    step: Callable | None
    lr: float = LR


def _adam(w, g, lr, state, beta1=0.9, beta2=0.999, eps=1e-8):
    t = state["t"] = state.get("t", 0) + 1
    state["m"] = beta1 * state.get("m", 0) + (1 - beta1) * g
    state["v"] = beta2 * state.get("v", 0) + (1 - beta2) * g * g
    m_hat = state["m"] / (1 - beta1**t)
    v_hat = state["v"] / (1 - beta2**t)
    return w - lr * m_hat / (np.sqrt(v_hat) + eps)


def _sgd(momentum):
    def step(w, g, lr, state):
        if momentum:
            state["buffer"] = g if "buffer" not in state else momentum * state["buffer"] + g
            g = state["buffer"]
        return w - lr * g

    return step


OPTIMIZERS = {
    "adam": Rule(Adam, {}, _adam),
    "sgd": Rule(SGD, {}, _sgd(0.0)),
    "sgd_momentum": Rule(SGD, {"momentum": 0.9}, _sgd(0.9)),
    "lbfgs": Rule(LBFGS, {}, None, lr=1.0),
}

#: name -> (Qewton scheduler factory for a backend, lr after k completed steps), None for none.
SCHEDULERS = {
    "none": (None, lambda k: LR),
    "step": (lambda backend: StepLR(step_size=4, gamma=0.5, backend=backend), lambda k: LR * 0.5 ** (k // 4)),
    "exponential": (lambda backend: ExponentialLR(gamma=0.9, backend=backend), lambda k: LR * 0.9**k),
    "cosine": (lambda backend: CosineAnnealingLR(T_max=STEPS, eta_min=0.001, backend=backend),
               lambda k: 0.001 + (LR - 0.001) * (1 + math.cos(math.pi * k / STEPS)) / 2),
}

EXCLUDED = {("lbfgs", scheduler): "L-BFGS is compared with the minimum only" for scheduler in SCHEDULERS if scheduler != "none"}

#: (backend name, optimizer, scheduler) -> reason; strict xfail until fixed.
KNOWN_DEFECTS: dict[tuple[str, str, str], str] = {}


def _train(backend, rule, scheduler, steps, tmp_path):
    node = ParameterNode((2,), initial_value=backend.build_tensor(W0.copy(), dtype=qd.Float64), backend=backend)
    node.setup()
    a, target = backend.build_tensor(A, dtype=qd.Float64), backend.build_tensor(b, dtype=qd.Float64)

    def loss(step, state):
        return backend.math.sum((backend.math.matmul(a, node()) - target) ** 2)

    phase = OptimizationPhase(
        rule.optimizer(backend=backend), rule.lr, steps, optimizer_args=rule.args,
        lr_scheduler=scheduler(backend) if scheduler is not None else None,
    )
    trainer = FunctionBasedTrainer(phase, [loss], [node], enable_logging=False, save_path=str(tmp_path))
    trainer.run()
    return np.asarray(backend.to_numpy(node()))


def _cells():
    for optimizer in OPTIMIZERS:
        for scheduler in SCHEDULERS:
            marks = ()
            if (optimizer, scheduler) in EXCLUDED:
                marks = pytest.mark.skip(reason=EXCLUDED[(optimizer, scheduler)])
            yield pytest.param(optimizer, scheduler, id=f"{optimizer}-{scheduler}", marks=marks)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("optimizer, scheduler", list(_cells()))
def test_optimizer(backend, optimizer, scheduler, tmp_path, request):
    reason = KNOWN_DEFECTS.get((backend.__name__, optimizer, scheduler))
    if reason is not None:
        request.applymarker(pytest.mark.xfail(strict=True, reason=reason))
    rule = OPTIMIZERS[optimizer]
    factory, lr_at = SCHEDULERS[scheduler]

    if rule.step is None:
        result = _train(backend, rule, factory, 20, tmp_path)
        np.testing.assert_allclose(result, np.linalg.lstsq(A, b, rcond=None)[0], rtol=1e-6, atol=1e-8)
        return

    result = _train(backend, rule, factory, STEPS, tmp_path)
    w, state = W0.copy(), {}
    for k in range(STEPS):
        w = rule.step(w, gradient(w), lr_at(k), state)
    np.testing.assert_allclose(result, w, rtol=1e-10, atol=1e-12)
