"""Test matrix of the keys of runs (PLAN D11): case × backend.

`Noise` multiplies its input with normal numbers (a `RANDOM` node that
runs in compiled regions); `RandomUniformSampler` samples points (a random
data node). In a graph they draw from keys of the graph's seed:

- `same-seed`: graphs of the same seed draw the same numbers, of another
  seed others;
- `runs-differ`: consecutive runs draw other numbers, compiled runs the
  same as eager ones (no key compiled in as a constant);
- `independent`: another random node does not change a node's numbers;
- `replay`: evaluating the steps again (as derivatives do) draws the
  numbers of the run;
- `sampler`: a random sampler draws by the seed and anew per run;
- `save-load`: a loaded graph continues with the numbers of the next run;
- `keyed`: outside a graph, `random.keyed(key)` gives the same draws for
  the same key.

In portable mode, graphs of the same seed draw the same numbers in every
backend (`test_portable_graphs_draw_the_same_in_every_backend`).
"""

from __future__ import annotations

import numpy as np
import pytest
from backend_registry import BACKEND_PARAMS, DL_BACKENDS

from qewton.backends import TensorType, resolve_backend, set_seed, use_backend
from qewton.config import dtypes as qd
from qewton.config.data_configurations import DataConfiguration
from qewton.config.saving.callables import load, save
from qewton.config.variables import Variable
from qewton.data.dataloaders.sampler.random_sampler import RandomUniformSampler
from qewton.geometries.continuous.domains_1d.interval import Interval
from qewton.graphs.graphs import Graph
from qewton.graphs.node_properties import DEFAULT_PROPERTIES, NodeProperty
from qewton.graphs.nodes import Node, OutputPort

X = np.linspace(1.0, 2.0, 6).reshape(-1, 1)


class Values(Node):
    def __init__(self, value=None, **kwargs):
        super().__init__(name="values", backend=resolve_backend(value) if value is not None else None, **kwargs)
        self.value = value
        self._output_ports = [OutputPort(DataConfiguration.of_value(value), node=self, name="out")]

    def forward(self):
        return self.value


class Noise(Node):
    properties = DEFAULT_PROPERTIES | {NodeProperty.RANDOM}

    def forward(self, x: TensorType) -> TensorType:
        return x * self.backend.random.normal(tuple(int(n) for n in x.shape))


def _numpy(backend, value):
    return np.asarray(backend.to_numpy(value), np.float64)


def _graph(backend, seed=1, names=("a",)):
    """values -> Noise per name; returns the graph and the nodes by name."""
    with use_backend(backend):
        values = Values(backend.build_tensor(X, qd.Float32))
        nodes = {name: Noise(name=name) for name in names}
    graph = Graph()
    for node in nodes.values():
        graph.connect(values.output_ports[0], node.input_ports[0])
    graph.setup()
    graph.seed(seed)
    nodes["values"] = values
    return graph, nodes


def _draw(backend, graph, node, compiled=False):
    graph.run(compiled=compiled, keep=[node.output_ports[0]] if compiled else None)
    return _numpy(backend, graph.value_of(node.output_ports[0]))


def same_seed(backend):
    first, second, other = _graph(backend), _graph(backend), _graph(backend, seed=2)
    a = _draw(backend, first[0], first[1]["a"])
    np.testing.assert_array_equal(_draw(backend, second[0], second[1]["a"]), a)
    assert not np.allclose(_draw(backend, other[0], other[1]["a"]), a)


def runs_differ(backend):
    eager, compiled = _graph(backend), _graph(backend)
    first = _draw(backend, eager[0], eager[1]["a"])
    second = _draw(backend, eager[0], eager[1]["a"])
    assert not np.allclose(first, second)
    np.testing.assert_allclose(_draw(backend, compiled[0], compiled[1]["a"], compiled=True), first, rtol=1e-6)
    np.testing.assert_allclose(_draw(backend, compiled[0], compiled[1]["a"], compiled=True), second, rtol=1e-6)


def independent(backend):
    alone, together = _graph(backend), _graph(backend, names=("b", "a", "c"))
    np.testing.assert_array_equal(_draw(backend, together[0], together[1]["a"]),
                                  _draw(backend, alone[0], alone[1]["a"]))


def replay(backend):
    graph, nodes = _graph(backend)
    graph.run()
    values = dict(graph._values)
    x, out = ((), nodes["values"].output_ports[0]), ((), nodes["a"].output_ports[0])
    replayed = graph.plan.between(x, out).replay(dict(values), graph.mode)
    np.testing.assert_array_equal(_numpy(backend, replayed[out]), _numpy(backend, values[out]))


def _sampler_graph(backend, seed):
    with use_backend(backend):
        sampler = RandomUniformSampler(Interval(Variable("t", 1), 0, 1, backend=backend), n_points=5,
                                       backend=backend)
    graph = Graph()
    graph.add_node(sampler)
    graph.setup()
    graph.seed(seed)
    return graph, sampler


def sampler(backend):
    graph, node = _sampler_graph(backend, 1)
    again, again_node = _sampler_graph(backend, 1)
    first = _draw(backend, graph, node)
    np.testing.assert_array_equal(_draw(backend, again, again_node), first)
    assert not np.allclose(_draw(backend, graph, node), first)


def save_load(backend, tmp_path):
    graph, node = _sampler_graph(backend, 3)
    _draw(backend, graph, node)
    save(graph, tmp_path / "graph", replace=True)
    expected = _draw(backend, graph, node)
    loaded = load(tmp_path / "graph")
    loaded_node = next(iter(loaded.nodes))
    np.testing.assert_array_equal(_draw(backend, loaded, loaded_node), expected)


def keyed(backend):
    random = backend.random
    key = random.fold_in(random.key(5), 1)

    def draw():
        with random.keyed(key):
            return np.concatenate([_numpy(backend, random.uniform((3,))).ravel(),
                                   _numpy(backend, random.normal((2, 2))).ravel()])

    first = draw()
    random.uniform((4,))  # the global generator moves on
    np.testing.assert_array_equal(draw(), first)
    with random.keyed(random.fold_in(key, 2)):
        assert not np.allclose(_numpy(backend, random.uniform((3,))), first[:3])


CASES = {
    "same-seed": same_seed,
    "runs-differ": runs_differ,
    "independent": independent,
    "replay": replay,
    "sampler": sampler,
    "save-load": save_load,
    "keyed": keyed,
}


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("case", CASES)
def test_random_keys(backend, case, tmp_path):
    check = CASES[case]
    if check is save_load:
        check(backend, tmp_path)
    else:
        check(backend)


def test_portable_graphs_draw_the_same_in_every_backend():
    set_seed(0, portable=True)
    try:
        draws = []
        for param in BACKEND_PARAMS:
            backend = param.values[0]
            if backend is None:
                continue
            graph, nodes = _graph(backend, seed=4, names=("b", "a"))
            first = _draw(backend, graph, nodes["a"])
            draws.append(np.concatenate([first, _draw(backend, graph, nodes["a"], compiled=True)]))
    finally:
        set_seed(0, portable=False)
    assert len(draws) > 1
    for other in draws[1:]:
        np.testing.assert_allclose(other, draws[0], rtol=1e-6)


def test_portable_initial_weights_are_the_same_in_every_backend():
    set_seed(0, portable=True)
    try:
        weights = [backend.to_numpy(backend.param.initialize((3, 4))) for backend in DL_BACKENDS]
    finally:
        set_seed(0, portable=False)
    assert len(weights) > 1
    for other in weights[1:]:
        np.testing.assert_allclose(other, weights[0], rtol=1e-6)
