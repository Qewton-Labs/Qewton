"""Test matrix of transfers between devices (graphs P3 to P6): graph ×
placement of its nodes × backend × compilation.

`GRAPHS` builds the graphs, `PLACED` lists placements of their nodes with
the transfers the plan inserts for them. Values, derivatives and trained
parameters are those of the same graph on the CPU. `ERRORS` lists the
placements that do not run. `LISTED` gives the transfers a graph lists with
both ends; a trainer reports them once.
"""

import functools
import logging

import numpy as np
import pytest
import torch
from backend_registry import DL_BACKEND_PARAMS

import qewton
from qewton.algorithms.building_blocks.math import Sin
from qewton.algorithms.building_blocks.state import StateNode
from qewton.backends import resolve_backend, use_backend
from qewton.backends.profile import Component
from qewton.config.axes import FeatureAxes
from qewton.config.devices import DataParallel, cpu, cuda
from qewton.geometries import Rectangle
from qewton.graphs.control_nodes.graph_node import FromFunctionNode, nodes_inside
from qewton.graphs.nodes import Node, OutputPort
from qewton.graphs.plan import DerivativeStep
from qewton.graphs.transfers import Transferred
from qewton.optim import Adam, Compilation, GraphBasedTrainer, OptimizationPhase
from qewton.optim.base import EvaluationPhase

G0, G1 = cuda(0), cuda(1)
X, H, U = qewton.Variable("x", 2), qewton.Variable("h", 2), qewton.Variable("u", 1)
N = 16


def _fcn(inputs, outputs, name):
    return qewton.FCN(in_neurons=inputs, hidden_neurons=8, out_neurons=outputs, n_hidden_layers=1, name=name)


def _chain(backend):
    """data -> first -> middle (a sine) -> last -> fit <- data."""
    rng = np.random.default_rng(0)
    values = [backend.build_tensor(rng.normal(size=(N, w)).astype(np.float32), qewton.Float32, cpu) for w in (2, 1)]
    configs = [qewton.DataConfiguration(qewton.BatchAxes(N), FeatureAxes(v)) for v in (X, U)]
    data = qewton.DataLoader(qewton.ArrayLikeDataSet(values, configs), batch_size=8, shuffle_seed=0, name="data")
    first, middle, last = _fcn(X, H, "first"), Sin(name="middle"), _fcn(H, U, "last")
    fit = qewton.MSEConstraint(name="fit")
    graph = qewton.Graph()
    graph.connect(data.output_ports[0], first.input_ports[0])
    graph.connect(first.output_ports[0], middle.input_ports[0])
    graph.connect(middle.output_ports[0], last.input_ports[0])
    graph.connect(last.output_ports[0], fit.input_1)
    graph.connect(data.output_ports[1], fit.input_2)
    return graph, fit


def _pinn(backend, residual):
    sampler = qewton.GridSampler(Rectangle(X, [0.0, 0.0], 1.0, 1.0), n_points=N, name="points")
    model = _fcn(X, U, "model")
    pipeline = qewton.PINNPipeline(sampler, [model], residual=residual)
    return pipeline, pipeline.constraint


def _laplacian(backend):
    def residual(u: U, x: X):
        return u.laplacian(x) + u

    return _pinn(backend, residual)


def _source(backend):
    """A residual that computes with the points themselves, too."""

    def residual(u: U, x: X):
        return u.laplacian(x) + (x * x).norm()

    return _pinn(backend, residual)


GRAPHS = {"chain": _chain, "laplacian": _laplacian, "source": _source}

#: name -> (graph, placement by node name (None: all nodes; a node not listed is
#: never placed), the transfers as (node inside the graph, device), devices needed)
PLACED = {
    "one device": ("chain", {None: G0}, []),
    "data on the host": ("chain", {None: G0, "data": cpu}, [("data", G0), ("data", G0)]),
    "never placed after a model on the GPU": (
        "chain", {"first": G0, "last": G0, "fit": G0}, [("data", G0), ("data", G0)],
    ),
    "a solver on the CPU": ("chain", {None: G0, "middle": cpu}, [("first", cpu), ("middle", G0)]),
    "a solver on another GPU": ("chain", {None: G0, "middle": G1}, [("first", G1), ("middle", G0)]),
    "split over two GPUs": (
        "chain", {None: G0, "last": G1, "fit": G1}, [("middle", G1), ("data", G1)],
    ),
    "a new sampler": ("laplacian", {"model": G0}, [("points", G0)]),
    "a new sampler, the rest placed": ("laplacian", {None: G0, "points": cpu}, [("points", G0)]),
    "a loss on another device": ("chain", {None: G0, "fit": cpu}, [("last", cpu), ("data", cpu)]),
    "points read twice": ("source", {None: G0, "points": cpu}, [("points", G0)]),
}


def _needs(devices):
    needed = max((d.index + 1 for d in devices if d != cpu), default=0)
    if torch.cuda.device_count() < needed:
        pytest.skip(f"needs {needed} GPUs")


def _set_up(backend, name):
    graph, loss = GRAPHS[name](backend)
    graph.seed(0)
    graph.setup()  # on the CPU: the same parameters whatever the placement
    return graph, loss


def _place(graph, placement):
    for node in graph.nodes:
        device = placement.get(node.name, placement.get(None))
        if device is not None:
            node.to(device)


def _outer(place):
    path, copy = place
    return (path[0] if path else copy.port.node).name


def _numpy(backend, value):
    return np.asarray(backend.to_numpy(value))


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("case", PLACED)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_run_transfers_and_gives_the_values_of_one_device(backend, case, compiled):
    name, placement, transfers = PLACED[case]
    _needs(placement.values())
    with use_backend(backend):
        expected, loss = _set_up(backend, name)
        expected.to(cpu)
        graph, placed_loss = _set_up(backend, name)
        _place(graph, placement)
        found = [(_outer(t.outputs[0]), t.placement) for t in graph.plan.transfers]
        assert sorted(found, key=str) == sorted(transfers, key=str)
        for mode in (EvaluationPhase.TRAIN, EvaluationPhase.VALIDATION)[: 1 if name == "chain" else 2]:
            for _ in range(2):
                expected.run(mode, compiled=compiled)
                graph.run(mode, compiled=compiled)
                np.testing.assert_allclose(
                    _numpy(backend, graph.value_of(placed_loss.output_ports[0])),
                    _numpy(backend, expected.value_of(loss.output_ports[0])), rtol=1e-4,
                )
        for step in graph.plan.evaluations:
            for place in step.outputs:
                value = graph._values.get(place)
                if step.placement is not None and isinstance(value, backend.default_dtype):
                    assert backend.device_of(value) == step.placement, step.node.name


def _trained(backend, name, placement, compilation, save_path):
    graph, loss = _set_up(backend, name)
    _place(graph, placement)
    before = {node: node.placement for node in nodes_inside(graph.nodes)}
    trainer = GraphBasedTrainer(
        [OptimizationPhase(optimizer=Adam(), lr=0.01, max_iterations=3)], [graph], [loss],
        save_path=str(save_path), enable_logging=False, compile=compilation,
    )
    trainer.run(show_progress=False)
    assert {node: node.placement for node in nodes_inside(graph.nodes)} == before
    for group, value in zip(trainer.trainable_parameters, trainer.trainable_parameters.values(), strict=True):
        assert backend.device_of(value) == (group.node.device or cpu)
    return [_numpy(backend, value) for value in trainer.trainable_parameters.values()]


#: The placements no training is compared with: why.
UNTRAINED = {"a new sampler": "its residual is not placed and reads values on two devices, an error (`ERRORS`)"}


@pytest.mark.slow
@pytest.mark.parametrize("compilation", Compilation)
@pytest.mark.parametrize("case", [case for case in PLACED if case not in UNTRAINED])
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_training_across_devices_gives_the_parameters_of_one_device(backend, case, compilation, tmp_path):
    name, placement, _ = PLACED[case]
    _needs(placement.values())
    # data and points are moved ahead of the step, which then has one device
    over_devices = len({d for node, d in placement.items() if node not in ("data", "points")}) > 1
    with use_backend(backend):
        train = functools.partial(_trained, backend, name, placement, compilation, tmp_path / "placed")
        if case == "split over two GPUs":
            with pytest.raises(ValueError, match="parameters to train lie on several devices"):
                train()
            return
        if over_devices and compilation is Compilation.STEP and not backend.optim.steps_over_devices:
            with pytest.raises(ValueError, match="for one device only.*Compilation.REGIONS"):
                train()
            return
        expected = _trained(backend, name, {None: cpu}, Compilation.NONE, tmp_path / "one")
        for value, on_one in zip(train(), expected, strict=True):
            np.testing.assert_allclose(value, on_one, rtol=2e-3, atol=2e-5)


#: name -> (graph, placement, what the graph lists: the node of the value, the
#: nodes that read it, the devices)
LISTED = {
    "one device": ("chain", {None: G0}, []),
    "a node on the CPU": (
        "chain", {None: G0, "middle": cpu},
        [("first", {"middle"}, "cuda:0 → cpu"), ("middle", {"last"}, "cpu → cuda:0")],
    ),
    "read by a residual and a derivative": (
        "source", {None: G0, "points": cpu}, [("points", {"model", "constraint"}, "cpu → cuda:0")],
    ),
}


@pytest.mark.parametrize("case", LISTED)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_graph_lists_its_transfers_with_both_ends(backend, case):
    name, placement, expected = LISTED[case]
    _needs(placement.values())
    with use_backend(backend):
        graph, loss = _set_up(backend, name)
        _place(graph, placement)

        def outer(place):
            node = (place[0] or (place[1].node,))[0]
            return "constraint" if node is loss and name != "chain" else node.name

        found = [((t.sources[0][0] or (t.port.node,))[0].name, {outer(r) for r in t.readers}, str(t).split(": ", 1)[1])
                 for t in graph.transfers]
        assert found == expected
        for transfer in graph.transfers:
            assert transfer.port.name in str(transfer) and all(port.name in str(transfer) for _, port in transfer.readers)


@pytest.mark.parametrize("case", ["one device", "a solver on the CPU"])
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_training_reports_its_transfers_once(backend, case, tmp_path, caplog):
    name, placement, _ = PLACED[case]
    _needs([G0])
    with use_backend(backend), caplog.at_level(logging.WARNING, logger="qewton"):
        _trained(backend, name, placement, Compilation.NONE, tmp_path)
    messages = [r.getMessage() for r in caplog.records if "copies values between devices" in r.getMessage()]
    assert len(messages) == (case != "one device")
    assert all("cuda:0 → cpu" in m and "cpu → cuda:0" in m for m in messages)


#: name -> (graph, placement, the error of a run)
ERRORS = {
    "a model never placed after data on the GPU": (
        "chain", {"data": G0, "middle": G0}, "is not placed and its inputs lie on different devices",
    ),
    "inputs on two devices": ("source", {"model": G0}, "is not placed and its inputs lie on different devices"),
    "over ranks and one device": (
        "chain", {None: cpu, "middle": DataParallel([cpu, cpu])}, "from or to a placement over several ranks",
    ),
}


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("case", ERRORS)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_placements_that_do_not_run_raise_when_run(backend, case, compiled):
    name, placement, message = ERRORS[case]
    _needs(d for d in placement.values() if not isinstance(d, DataParallel))
    with use_backend(backend):
        graph, _ = _set_up(backend, name)
        _place(graph, placement)
        graph.setup()  # no error: it may still be placed
        with pytest.raises(ValueError, match=message):
            graph.run(compiled=compiled)
        graph.to(cpu)
        graph.run(compiled=compiled)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_step_before_a_misplaced_one_runs(backend):
    _needs([G0])
    with use_backend(backend):
        graph, _ = _set_up(backend, "source")
        model = next(node for node in graph.nodes if node.name == "model")
        model.to(G0)
        graph.run(until=model)
        assert backend.device_of(graph.value_of(model.output_ports[0])) == G0


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_the_plan_follows_the_placements(backend):
    _needs([G0])
    with use_backend(backend):
        graph, _ = _set_up(backend, "chain")
        graph.to(cpu)
        plan = graph.plan
        other, _ = _set_up(backend, "chain")
        other.to(G0)
        assert graph.plan is plan  # nothing of it was placed
        middle = next(node for node in graph.nodes if node.name == "middle")
        middle.to(G0)
        assert len(graph.plan.transfers) == 2
        assert {t.scope.component for t in graph.plan.transfers} == {Component.TRANSFER}
        middle.to(cpu)
        assert graph.plan.transfers == ()


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_reported_nodes_are_those_of_the_graph(backend):
    _needs([G0])
    with use_backend(backend):
        graph, _ = _set_up(backend, "chain")
        _place(graph, PLACED["a solver on the CPU"][1])
        seen = []
        graph.run(on_node_done=seen.append)
        assert seen == graph.sorted_nodes


class Values(Node):
    """A source of a fixed value."""

    def __init__(self, value):
        super().__init__(name="values", backend=resolve_backend(value))
        self.value = value
        self._output_ports = [OutputPort(qewton.DataConfiguration.of_value(value), node=self, name="out")]

    def forward(self):
        return self.value


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_new_state_returns_to_the_device_of_its_node(backend, compiled):
    from qewton.algorithms.building_blocks.conv import FunctionalBatchNorm

    _needs([G0])
    states = []
    with use_backend(backend):
        for device in (cpu, G0):
            values = np.random.default_rng(0).normal(size=(4, 3, 5)).astype(np.float32)
            x = Values(backend.build_tensor(values, qewton.Float32, cpu))
            mean = StateNode(backend.build_tensor(np.zeros(3), qewton.Float32, cpu), name="mean")
            var = StateNode(backend.build_tensor(np.ones(3), qewton.Float32, cpu), name="var")
            norm = FunctionalBatchNorm(dim=1)
            graph = qewton.Graph()
            ports = {port.name: port for port in norm.input_ports}
            graph.connect(x.output_ports[0], norm.input_ports[0])
            graph.connect(mean.output_ports[0], ports["running_mean"])
            graph.connect(var.output_ports[0], ports["running_var"])
            graph.setup()
            graph.to(cpu)
            norm.to(device)
            for _ in range(2):
                graph.run(EvaluationPhase.TRAIN, compiled=compiled)
                assert {backend.device_of(node.value) for node in (mean, var)} == {cpu}
            states.append([_numpy(backend, node.value) for node in (mean, var)])
    for on_cpu, across in zip(*states):
        np.testing.assert_allclose(across, on_cpu, rtol=1e-5, atol=1e-6)


#: name -> (u of two sines and x, the divergence of u, whether the
#: derivative is with respect to the copy of x on the GPU)
DERIVATIVES = {
    "all of u from the copy": (
        lambda gpu, _, x: gpu(x), lambda x: np.cos(x).sum(-1), True,
    ),
    "a part of u from x itself": (
        lambda gpu, host, x: gpu(x) + host(x), lambda x: 2 * np.cos(x).sum(-1), False,
    ),
}


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("case", DERIVATIVES)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_derivative_misses_no_part_that_reads_x_elsewhere(backend, case, compiled):
    _needs([G0])
    u_of, expected, at_the_copy = DERIVATIVES[case]
    with use_backend(backend):
        on_gpu, on_host = Sin(name="gpu"), Sin(name="host")
        points = qewton.GridSampler(Rectangle(X, [0.0, 0.0], 1.0, 1.0), n_points=N)
        node = FromFunctionNode(lambda x: u_of(on_gpu, on_host, x).div(x))
        graph = qewton.Graph()
        graph.connect(points.output_ports[0], node.input_ports[0])
        graph.setup()
        graph.to(cpu)
        on_gpu.to(G0)
        derivative = next(step for step in graph.plan.evaluations if isinstance(step, DerivativeStep))
        assert isinstance(derivative.x[1], Transferred) == at_the_copy
        graph.run(compiled=compiled)
        x = _numpy(backend, graph.value_of(points.output_ports[0]))
        result = _numpy(backend, graph.value_of(node.output_ports[0]))
        np.testing.assert_allclose(result.reshape(-1), expected(x).reshape(-1), rtol=1e-4)
