"""Initial values of parameters: keyed by their path in the outermost graph
planned with them (`ParameterNode`), drawn by an `Initializer`.

- KEYED_CASES: pairs of graphs in which a model must get the same initial
  values (built in another order, with other models around it), or other
  ones (another seed).
- INITIALIZERS: the spread of each initializer against its formula.
- DEFAULT_BY_ACTIVATION: the default weights of an FCN's layers by the
  activation after them.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS, DL_BACKENDS

from qewton.algorithms.building_blocks.activation_functions import GELU, ReLU, Sigmoid, Tanh
from qewton.algorithms.building_blocks.creation import Identity
from qewton.algorithms.building_blocks.initializers import (
    Constant, Fans, HeNormal, HeUniform, LeCunNormal, Normal, Ones, Uniform, XavierNormal,
    XavierUniform, Zeros,
)
from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.algorithms.dl_models.fcn import FCN
from qewton.backends import set_seed
from qewton.config import dtypes as qd
from qewton.graphs.control_nodes.graph_node import GraphNode
from qewton.graphs.graphs import Graph


def _values(node) -> dict[str, np.ndarray]:
    """The values of the parameters inside `node`, by their path of names."""
    found = {}

    def collect(graph, path):
        occurrences = {}
        for inner in graph.sorted_nodes:
            name = "/".join(path + (inner.name,))
            occurrences[name] = occurrences.get(name, -1) + 1
            name = f"{name}#{occurrences[name]}"
            if isinstance(inner, GraphNode):
                collect(inner._graph, (name,))
            elif isinstance(inner, ParameterNode):
                found[name] = inner.backend.to_numpy(inner.forward())

    collect(node._graph, ())
    return found


def _graph(backend, models: list[str], seed: int = 1, order=None) -> dict[str, GraphNode]:
    """A graph of an input feeding FCNs named `models`, built in `order`
    (indices into `models`), set up with `seed`."""
    order = order or range(len(models))
    built = {models[i]: FCN(2, 6, 1, 2, name=models[i], backend=backend) for i in order}
    source = Identity(backend=backend)
    graph = Graph()
    for name in models:
        graph.connect(source, built[name])
    graph.seed(seed)
    graph.setup()
    return built


#: (case, first graph, second graph, the model compared, whether equal)
KEYED_CASES = [
    ("built in another order", dict(models=["branch", "trunk"]), dict(models=["branch", "trunk"], order=[1, 0]),
     "trunk", True),
    ("another model around", dict(models=["trunk"]), dict(models=["branch", "trunk"]), "trunk", True),
    ("another seed", dict(models=["trunk"]), dict(models=["trunk"], seed=2), "trunk", False),
]


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("case, first, second, model, equal", KEYED_CASES, ids=[c[0] for c in KEYED_CASES])
def test_initial_values_follow_the_path(backend, case, first, second, model, equal):
    a = _values(_graph(backend, **first)[model])
    b = _values(_graph(backend, **second)[model])
    assert a.keys() == b.keys()
    same = all(np.array_equal(a[k], b[k]) for k in a)
    assert same == equal


@pytest.mark.skipif(len(DL_BACKENDS) < 2, reason="needs two deep learning backends to compare")
def test_portable_initial_values_are_the_same_in_every_backend():
    set_seed(0, portable=True)
    try:
        values = [_values(_graph(backend, ["trunk"])["trunk"]) for backend in DL_BACKENDS]
    finally:
        set_seed(0, portable=False)
    for other in values[1:]:
        for key in values[0]:
            np.testing.assert_allclose(other[key], values[0][key], rtol=1e-6)


def test_seeding_after_planning_draws_from_the_new_seed():
    backend = DL_BACKENDS[0]
    seeded = _values(_graph(backend, ["trunk"], seed=5)["trunk"])
    model = FCN(2, 6, 1, 2, name="trunk", backend=backend)
    graph = Graph()
    graph.connect(Identity(backend=backend), model)
    graph.seed(1)
    graph.plan  # keys the parameters, draws none
    graph.seed(5)
    graph.setup()
    later = _values(model)
    assert all(np.array_equal(seeded[k], later[k]) for k in seeded)


SHAPE = (400, 300)
FAN_IN, FAN_OUT = 300, 400  # the default fans of an (out, in) matrix

#: (initializer, expected mean, expected std)
INITIALIZERS = [
    (Zeros(), 0.0, 0.0),
    (Ones(), 1.0, 0.0),
    (Constant(0.5), 0.5, 0.0),
    (Normal(std=0.2, mean=1.0), 1.0, 0.2),
    (Uniform(-1.0, 3.0), 1.0, 4.0 / math.sqrt(12)),
    (XavierNormal(gain=2.0), 0.0, 2.0 * math.sqrt(2.0 / (FAN_IN + FAN_OUT))),
    (XavierUniform(), 0.0, math.sqrt(2.0 / (FAN_IN + FAN_OUT))),
    (HeNormal(), 0.0, math.sqrt(2.0 / FAN_IN)),
    (HeUniform(), 0.0, math.sqrt(2.0 / FAN_IN)),
    (LeCunNormal(), 0.0, math.sqrt(1.0 / FAN_IN)),
]


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("init, mean, std", INITIALIZERS, ids=[type(c[0]).__name__ for c in INITIALIZERS])
def test_initializers_draw_their_spread(backend, init, mean, std):
    set_seed(0)
    node = ParameterNode(SHAPE, init=init, backend=backend)
    node.setup()
    values = backend.to_numpy(node.forward())
    assert values.shape == SHAPE
    assert values.mean() == pytest.approx(mean, abs=0.01 + 0.02 * std)
    assert values.std() == pytest.approx(std, rel=0.03, abs=1e-12)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_complex_parameters_draw_complex_values(backend):
    node = ParameterNode((4, 3), init=Normal(), dtype=qd.Complex64, backend=backend)
    node.setup()
    assert np.iscomplexobj(backend.to_numpy(node.forward()))


def test_fans_count_the_receptive_field():
    assert Fans().of((8, 4, 3, 3)) == (36, 72)
    assert Fans(inputs=0, outputs=1).of((5, 7)) == (5, 7)
    assert Fans().of((5,)) == (1, 1)


#: (activation, initializer of the hidden layers)
DEFAULT_BY_ACTIVATION = [
    (Tanh, XavierNormal(gain=5 / 3)),
    (ReLU, HeNormal()),
    (GELU, HeNormal()),
    (Sigmoid, XavierNormal()),
]


@pytest.mark.parametrize("activation, hidden", DEFAULT_BY_ACTIVATION, ids=[c[0].__name__ for c in DEFAULT_BY_ACTIVATION])
def test_layers_are_initialized_by_the_activation_after_them(activation, hidden):
    backend = DL_BACKENDS[0]
    model = FCN(2, 6, 1, 2, activation=activation, backend=backend)
    layers = [node for node in model._graph.sorted_nodes if hasattr(node, "weight")]
    assert [layer.weight.init for layer in layers] == [hidden, hidden, XavierNormal()]
    assert all(layer.bias.init == Zeros() for layer in layers)


def test_a_given_initializer_applies_to_every_layer():
    backend = DL_BACKENDS[0]
    model = FCN(2, 6, 1, 2, weight_init=LeCunNormal(), backend=backend)
    layers = [node for node in model._graph.sorted_nodes if hasattr(node, "weight")]
    assert all(layer.weight.init == LeCunNormal() for layer in layers)
