"""`Vectorized`: a node run over members at once, against a loop over the
members of the plain node.

- CASES: nodes × which inputs carry the members × own or shared
  parameters; each run in every backend, eager and compiled, compared in
  its outputs and in the gradient of their sum with respect to the
  stacked parameters.
- Keys: member m draws what the plain node draws with m folded in, so
  members differ and the values do not depend on the members around.
- Configurations: the member axis leads the outer ports, inside one member.
- Nodes that can not run vectorized are refused.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import Annotated, Any

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS, DL_BACKENDS

from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.algorithms.building_blocks.vectorized import Vectorized
from qewton.algorithms.dl_models.fcn import FCN
from qewton.backends import use_backend
from qewton.backends.optim import Compilation
from qewton.config import dtypes as qd
from qewton.config.axes import AxesDim, BatchAxes, FeatureAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.config.variables import Variable
from qewton.graphs.control_nodes.graph_node import FromFunctionNode
from qewton.graphs.graphs import Graph
from qewton.graphs.nodes import Node

MEMBERS = 3
POINTS = 5
RNG = np.random.default_rng(0)


def _fcn(backend):
    return FCN(2, 8, 1, 1, name="model", backend=backend)


def _pinn_residual(backend):
    """The residual of -Δu = 1 of an FCN: derivatives inside each member."""
    X, U = Variable("x", 2), Variable("u", 1)
    with use_backend(backend):
        model = FCN(X, 8, U, 1, name="model", backend=backend)

    def residual(x):
        u = model(x)
        return u.laplacian(x) + 1.0

    return FromFunctionNode(residual, name="residual", backend=backend)


def _solver(backend):
    """Ten steps of gradient descent on a·u = b: a solver of backend
    operations, its coefficients a and b given per member."""

    def solve(a, b):
        u = b * 0.0
        for _ in range(10):
            u = u - 0.1 * (a * u - b)
        return u

    return FromFunctionNode(solve, name="solver", backend=backend)


#: (case, node factory, inputs (shape per member, whether per member), own parameters)
CASES = [
    ("ensemble", _fcn, [((POINTS, 2), False)], True),
    ("inputs and parameters per member", _fcn, [((POINTS, 2), True)], True),
    ("shared parameters", _fcn, [((POINTS, 2), True)], False),
    ("pinn residual", _pinn_residual, [((POINTS, 2), False)], True),
    ("solver of coefficients", _solver, [((POINTS, 1), True), ((POINTS, 1), True)], False),
]


class _Source(Node):
    """Outputs a fixed tensor: batch axes and one feature axis."""

    def __init__(self, value, backend):
        self.value = value
        self.shape = tuple(backend.math.shape(value))
        super().__init__("source", backend=backend)

    def config(self) -> DataConfiguration:
        *batch, features = self.shape
        return DataConfiguration(*(BatchAxes(AxesDim(n)) for n in batch), FeatureAxes(shape=(features,)))

    def forward(self) -> Annotated[Any, _Source.config]:
        return self.value


def _inputs(backend, inputs):
    values = []
    for shape, per_member in inputs:
        full = RNG.uniform(0.5, 1.5, size=((MEMBERS,) if per_member else ()) + shape)
        values.append(backend.build_tensor(full, dtype=qd.Float32))
    return values


def _graph(backend, factory, inputs, own_parameters):
    """A graph feeding `Vectorized(factory())` from sources holding `inputs`;
    (graph, vectorized node, sources, values)."""
    node = factory(backend)
    per_member = [port for port, (_, each) in zip(node.input_ports, inputs) if each]
    vectorized = Vectorized(node, MEMBERS, per_member=per_member, own_parameters=own_parameters, backend=backend)
    values = _inputs(backend, inputs)
    sources = [_Source(v, backend) for v in values]
    graph = Graph()
    for source, port in zip(sources, vectorized.input_ports):
        graph.connect(source.output_ports[0], port)
    graph.seed(3)
    graph.setup()
    return graph, vectorized, values


def _loop(backend, vectorized, values, own_parameters):
    """The outputs of the plain node, member by member."""
    parameters = vectorized._parameters() if own_parameters else []
    stacked = [p.forward() for p in parameters]
    outs = []
    for m in range(MEMBERS):
        member_inputs = [v[m] if port in vectorized.per_member else v
                         for v, port in zip(values, vectorized.node.input_ports)]
        with ExitStack() as bound:
            for parameter, value in zip(parameters, stacked):
                bound.enter_context(parameter.bound_to(value[m]))
            outs.append(backend.to_numpy(vectorized.node.forward(*member_inputs)))
    return np.stack(outs)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("case, factory, inputs, own_parameters", CASES, ids=[c[0] for c in CASES])
def test_vectorized_equals_a_loop_over_members(case, factory, inputs, own_parameters, backend, compiled):
    graph, vectorized, values = _graph(backend, factory, inputs, own_parameters)
    graph.run(compiled=compiled)
    result = backend.to_numpy(graph.value_of(vectorized.output_ports[0]))
    expected = _loop(backend, vectorized, values, own_parameters)
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("case, factory, inputs, own_parameters",
                         [c for c in CASES if c[3]], ids=[c[0] for c in CASES if c[3]])
def test_gradients_with_respect_to_stacked_parameters_are_those_per_member(case, factory, inputs, own_parameters,
                                                                           backend):
    graph, vectorized, values = _graph(backend, factory, inputs, own_parameters)
    parameters = vectorized._parameters()
    stacked = [p.forward() for p in parameters]
    first = parameters[0]
    m = backend.math

    def total(value, inner):
        with ExitStack() as bound:
            bound.enter_context(first.bound_to(value))
            return m.sum(inner())

    gradient = backend.grad.vjp(lambda w: total(w, lambda: vectorized.forward(*values)), stacked[0])
    gradient = backend.to_numpy(gradient[1](m.ones_like(gradient[0])))
    for member in range(MEMBERS):
        member_inputs = [v[member] if port in vectorized.per_member else v
                         for v, port in zip(values, vectorized.node.input_ports)]
        with ExitStack() as bound:
            for parameter, value in zip(parameters[1:], stacked[1:]):
                bound.enter_context(parameter.bound_to(value[member]))
            single = backend.grad.vjp(
                lambda w: total(w, lambda: vectorized.node.forward(*member_inputs)), stacked[0][member])
            expected = backend.to_numpy(single[1](m.ones_like(single[0])))
        np.testing.assert_allclose(gradient[member], expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_members_draw_their_own_initial_values(backend):
    _, alone, _ = _graph(backend, _fcn, [((POINTS, 2), False)], True)
    stacked = [backend.to_numpy(p.forward()) for p in alone._parameters()]
    weights = [s for s in stacked if s.ndim == 3][0]
    assert weights.shape[0] == MEMBERS
    assert len({w.tobytes() for w in weights}) == MEMBERS


def test_the_member_axis_leads_outside_and_is_absent_inside():
    backend = DL_BACKENDS[0]
    graph, vectorized, _ = _graph(backend, _fcn, [((POINTS, 2), False)], True)
    outside = graph.config_of(vectorized.output_ports[0])
    inside = graph.config_of(vectorized.node.output_ports[0], within=(vectorized,))
    assert isinstance(outside.axes[0], BatchAxes) and outside.axes[0].shape[0].size == MEMBERS
    assert len(outside.axes) == len(inside.axes) + 1


def test_a_node_with_state_is_refused():
    from qewton.algorithms.building_blocks.conv import BatchNorm1D

    backend = DL_BACKENDS[0]
    with pytest.raises(ValueError, match="can not run vectorized"):
        Vectorized(BatchNorm1D(4, backend=backend), MEMBERS, backend=backend)


@pytest.mark.parametrize("compilation", list(Compilation), ids=[c.value for c in Compilation])
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_an_ensemble_of_pinns_trains(backend, compilation, tmp_path):
    """An ensemble of PINNs for -Δu = 1, the residual inside each member,
    trains with the usual trainer: the loss falls, the members stay apart."""
    from qewton.constraints import PINNConstraint
    from qewton.data.dataloaders.sampler.random_sampler import RandomUniformSampler
    from qewton.geometries.continuous.domains_2d.rectangle import Rectangle
    from qewton.optim import Adam, EvaluationPhase, GraphBasedTrainer, OptimizationPhase

    X = Variable("x", 2)
    residual = _pinn_residual(backend)
    with use_backend(backend):
        ensemble = Vectorized(residual, MEMBERS, backend=backend)
        constraint = PINNConstraint(ensemble, backend=backend)
        sampler = RandomUniformSampler(Rectangle(X, [0.0, 0.0], 1.0, 1.0), n_points=64)
    graph = Graph()
    graph.connect(sampler.get_output_port(X), constraint.input_ports[0])

    def loss_after(steps):
        trainer = GraphBasedTrainer([OptimizationPhase(Adam(backend=backend), 1e-2, steps)], [graph], [constraint],
                                    device="cpu", enable_logging=False, compile=compilation, save_path=str(tmp_path))
        trainer.run(show_progress=False)
        return float(trainer.train_state.losses[EvaluationPhase.TRAIN][constraint.name])

    first = loss_after(1)
    assert loss_after(40) < 0.5 * first
    weights = [backend.to_numpy(p.forward()) for p in ensemble._parameters()]
    assert all(w.shape[0] == MEMBERS for w in weights)
    assert len({w.tobytes() for w in weights[0]}) == MEMBERS



@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_values_inside_are_those_of_the_members_after_a_run(backend):
    """After an uncompiled run the values inside (e.g. inner activations a
    frontend shows) are readable, the members along the leading axis; a
    compiled run refuses them."""
    graph, vectorized, values = _graph(backend, _fcn, [((POINTS, 2), False)], True)
    model = vectorized.node
    graph.run()
    output = backend.to_numpy(graph.value_of(model.output_ports[0], (vectorized,)))
    np.testing.assert_array_equal(output, backend.to_numpy(graph.value_of(vectorized.output_ports[0])))
    hidden = [node for node in model.inner_graph.sorted_nodes if node.input_ports][0].output_ports[0]
    value = backend.to_numpy(graph.value_of(hidden, (vectorized, model)))
    assert value.shape[0] == MEMBERS and len({v.tobytes() for v in value}) == MEMBERS
    shared = backend.to_numpy(graph.value_of(model.input_ports[0], (vectorized,)))
    np.testing.assert_array_equal(shared, backend.to_numpy(values[0]))
    graph.run(compiled=True)
    with pytest.raises(ValueError, match="compiled"):
        graph.value_of(model.output_ports[0], (vectorized,))


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_member_taken_out_computes_what_it_computed_inside(backend):
    graph, vectorized, values = _graph(backend, _fcn, [((POINTS, 2), False)], True)
    graph.run()
    together = backend.to_numpy(graph.value_of(vectorized.output_ports[0]))
    for m in range(MEMBERS):
        alone = vectorized.member(m)
        np.testing.assert_allclose(backend.to_numpy(alone.forward(values[0])), together[m], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_saved_ensemble_loads_with_its_members(backend, tmp_path):
    from qewton.config.saving.callables import load, save
    from qewton.data.dataloaders.sampler.grid_sampler import GridSampler
    from qewton.geometries.continuous.domains_2d.rectangle import Rectangle

    X, U = Variable("x", 2), Variable("u", 1)
    with use_backend(backend):
        ensemble = Vectorized(FCN(X, 8, U, 1, name="model", backend=backend), MEMBERS, backend=backend)
        sampler = GridSampler(Rectangle(X, [0.0, 0.0], 1.0, 1.0), n_points=16)
    graph = Graph()
    graph.connect(sampler.get_output_port(X), ensemble.input_ports[0])
    graph.seed(2)
    graph.setup()
    graph.run()
    save(graph, tmp_path / "ensemble")
    loaded = load(tmp_path / "ensemble")
    loaded.setup()
    loaded.run()
    again = [node for node in loaded.nodes if isinstance(node, Vectorized)][0]
    np.testing.assert_array_equal(backend.to_numpy(loaded.value_of(again.output_ports[0])),
                                  backend.to_numpy(graph.value_of(ensemble.output_ports[0])))
