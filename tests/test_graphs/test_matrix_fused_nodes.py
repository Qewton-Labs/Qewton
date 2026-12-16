"""Test matrix of fused GraphNodes: node case × check × backend.

A `FusedGraphNode` runs a fused implementation that must compute the same
as its inner graph, its decomposition. Each case is run fused and with
`fused = False`; checks:

- `forward`: the outputs;
- `vjp`, `jvp`: reverse- and forward-mode derivatives with respect to each
  input;
- `in_graph`: inside a graph the fused node is one step, and the values
  equal those of the graph running the inner steps;
- `switched_unplanned`: a graph planned with the node fused computes the
  same after `fused` is switched off, before it plans anew.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS

from qewton.algorithms.building_blocks.linear import FunctionalLinear
from qewton.backends import use_backend
from qewton.config import dtypes as qd
from qewton.graphs.control_nodes.graph_node import FromFunctionNode, FusedGraphNode


@dataclass
class Case:
    """`build()` gives the node (inside `use_backend`), `inputs(rng)` its
    NumPy inputs in port order."""

    build: Callable[[], FusedGraphNode]
    inputs: Callable[[np.random.Generator], tuple]


CASES = {
    "linear": Case(
        lambda: FunctionalLinear(),
        lambda rng: (rng.normal(size=(5, 3)), rng.normal(size=(3, 4)), rng.normal(size=(4,))),
    ),
    "linear-batched-input": Case(
        lambda: FunctionalLinear(),
        lambda rng: (rng.normal(size=(2, 5, 3)), rng.normal(size=(3, 4)), rng.normal(size=(4,))),
    ),
    "linear-batched-weight": Case(
        lambda: FunctionalLinear(),
        lambda rng: (rng.normal(size=(2, 5, 3)), rng.normal(size=(2, 3, 4)), rng.normal(size=(4,))),
    ),
    "linear-without-bias": Case(
        lambda: FunctionalLinear(bias=False),
        lambda rng: (rng.normal(size=(5, 3)), rng.normal(size=(3, 4))),
    ),
}

CHECKS = ["forward", "vjp", "jvp", "in_graph", "switched_unplanned"]


def _setup(backend, name):
    with use_backend(backend):
        node = CASES[name].build()
    inputs = [backend.build_tensor(v, dtype=qd.Float64) for v in CASES[name].inputs(np.random.default_rng(0))]
    return node, inputs


def _both_ways(node, compute):
    """`compute()` with the node fused and decomposed, as NumPy arrays."""
    results = []
    for fused in (True, False):
        node.fused = fused
        results.append([np.asarray(node.backend.to_numpy(v)) for v in compute()])
    node.fused = True
    return results


def _derivatives(backend, node, inputs, mode):
    """The derivatives of the output with respect to each input, along a
    cotangent (vjp) or tangent (jvp) of ones."""
    results = []
    for i, value in enumerate(inputs):
        def f(v, i=i):
            return node(*inputs[:i], v, *inputs[i + 1:])

        if mode == "vjp":
            u, pullback = backend.grad.vjp(f, value)
            results.append(pullback(backend.math.ones_like(u)))
        else:
            results.append(backend.grad.jvp(f, value, backend.math.ones_like(value))[1])
    return results


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize("name", CASES)
def test_fused_node(backend, name, check):
    node, inputs = _setup(backend, name)
    if check == "forward":
        fused, decomposed = _both_ways(node, lambda: [node(*inputs)])
    elif check in ("vjp", "jvp"):
        fused, decomposed = _both_ways(node, lambda: _derivatives(backend, node, inputs, check))
    else:
        calls = {2: lambda x, w: node(x, w), 3: lambda x, w, b: node(x, w, b)}
        traced = FromFunctionNode(calls[len(inputs)], backend=backend)
        graph = traced.inner_graph
        if check == "switched_unplanned":
            graph.setup()
            fused = [np.asarray(backend.to_numpy(traced(*inputs)))]
            node.fused = False
            decomposed = [np.asarray(backend.to_numpy(traced(*inputs)))]
            node.fused = True
        else:

            def run():
                graph.setup()  # plans anew for the current `fused`
                return [traced(*inputs)]

            fused, decomposed = _both_ways(node, run)
            graph.setup()
            assert [s.node for s in graph.plan.steps] == [node]
            node.fused = False
            graph.setup()
            assert [s.node for s in graph.plan.steps] == node.inner_graph.sorted_nodes
            node.fused = True
    for f, d in zip(fused, decomposed):
        np.testing.assert_allclose(f, d, rtol=1e-12, atol=1e-12)
