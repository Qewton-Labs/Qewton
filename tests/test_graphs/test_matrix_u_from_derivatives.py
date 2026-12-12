"""Test matrix of u handed back by derivatives: operator × mode × use of u × backend.

A derivative in a mode that evaluates the steps from x to u again
(`GradBackend.replays`) computes u on the way, also in the inner pass of a
second derivative, and hands it to the graph (`DifferentiatedFunction`),
which uses it in place of the u it computed before. Each cell traces
u = sin(x w) with a derivative of u and u³ in the result, u³ computed
before or after the derivative, and checks:

- the derivative hands u back exactly where `HANDS_BACK` expects it;
- the result and its gradient with respect to the weights w are the same
  as without the handback.
"""

from __future__ import annotations

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS, DL_KNOWN

from qewton.algorithms.building_blocks.linear import FunctionalLinear
from qewton.algorithms.building_blocks.math import Sin
from qewton.backends import use_backend
from qewton.backends.grad import FIRST_ORDER_MODES, SECOND_ORDER_MODES, DifferentiatedFunction
from qewton.backends.grad import DifferentiationMode as M
from qewton.config import dtypes as qd
from qewton.graphs.control_nodes.graph_node import FromFunctionNode

#: operator -> (one component of it from u and x in a mode, its modes)
OPERATORS = {
    "gradient": (lambda u, x, mode: u.gradient(x, mode)[..., 0:1], FIRST_ORDER_MODES),
    "laplacian": (lambda u, x, mode: u.laplacian(x, mode), SECOND_ORDER_MODES),
    "hessian": (lambda u, x, mode: u.hessian(x, mode)[..., 0, 1:2], SECOND_ORDER_MODES),
}

#: whether u³ is traced before or after the derivative
USES = {
    "u_after": lambda derivative, u: derivative() + u**3,
    "u_before": lambda derivative, u: u**3 + derivative(),
}

#: backend name -> the modes in which a derivative hands u back
HANDS_BACK = {
    "TorchBackend": {M.FORWARD, M.FORWARD_OVER_REVERSE},
    "JaxBackend": {*FIRST_ORDER_MODES, *SECOND_ORDER_MODES},
    "TensorflowBackend": {*FIRST_ORDER_MODES, *SECOND_ORDER_MODES},
}


def _cells():
    for op, (_, modes) in OPERATORS.items():
        for mode in modes:
            for use in USES:
                yield pytest.param(op, mode, use, id=f"{op}-{mode.name.lower()}-{use}")


def _value_and_weight_gradient(backend, op, mode, use):
    """The result and its gradient with respect to w (cotangent of ones),
    as NumPy arrays."""
    with use_backend(backend):
        linear = FunctionalLinear(bias=False)

    def traced(x, w):
        u = Sin()(linear(x, w))
        return USES[use](lambda: OPERATORS[op][0](u, x, mode), u)

    node = FromFunctionNode(traced, backend=backend)
    rng = np.random.default_rng(0)
    x = backend.build_tensor(rng.normal(size=(5, 2)), dtype=qd.Float64)
    w = backend.grad.track(backend.build_tensor(rng.normal(size=(2, 1)), dtype=qd.Float64))
    # torch: autograd on the value at hand; JAX, TF: the function again
    value, pullback = backend.grad.vjp(lambda w: node(x, w), w, node(x, w))
    gradient = pullback(backend.math.ones_like(value))
    return np.asarray(backend.to_numpy(value)), np.asarray(backend.to_numpy(gradient))


def test_every_deep_learning_backend_has_expected_modes():
    assert DL_KNOWN == set(HANDS_BACK)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("op, mode, use", list(_cells()))
def test_u_from_derivative(backend, op, mode, use, monkeypatch):
    handed_back = []
    keep = DifferentiatedFunction.computed

    def recording(function, u):
        handed_back.append(u)
        keep(function, u)

    monkeypatch.setattr(DifferentiatedFunction, "computed", recording)
    with_handback = _value_and_weight_gradient(backend, op, mode, use)
    assert bool(handed_back) == (mode in HANDS_BACK[backend.__name__])

    monkeypatch.setattr(DifferentiatedFunction, "computed", lambda function, u: None)
    without = _value_and_weight_gradient(backend, op, mode, use)
    for a, b in zip(with_handback, without):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
