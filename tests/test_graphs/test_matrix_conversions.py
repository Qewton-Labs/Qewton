"""Test matrix of edges between backends (graphs P12, P13): graph with nodes
computing in NumPy × backend × device × compilation.

`GRAPHS` builds graphs whose nodes marked as host nodes compute in the given
backend: NumPy, or that of the graph, which gives the expected values and
trained parameters. `REFUSED` lists the graphs that do not connect, run or
train with the error of each. `KEPT` lists what is done with a graph that
keeps its converting edges.
"""

import copy

import numpy as np
import pytest
import torch
from backend_registry import DL_BACKEND_PARAMS, DL_BACKENDS
from host_nodes import Cubic, NoRule, Square

import qewton
from qewton.backends import use_backend
from qewton.backends.numpy.base import NumPyBackend
from qewton.config.axes import FeatureAxes
from qewton.config.devices import cpu, cuda
from qewton.config.errors import DataConfigMismatchError
from qewton.config.saving import loading
from qewton.config.saving.callables import load, save
from qewton.graphs.control_nodes.graph_node import FromFunctionNode
from qewton.optim import Adam, Compilation, GraphBasedTrainer, OptimizationPhase
from qewton.optim.base import EvaluationPhase

X, H, U = qewton.Variable("x", 2), qewton.Variable("h", 2), qewton.Variable("u", 1)
N = 20
DEVICES = [cpu, cuda(0)]


def _fcn(inputs, outputs, name):
    return qewton.FCN(in_neurons=inputs, hidden_neurons=8, out_neurons=outputs, n_hidden_layers=1, name=name)


def _data(backend):
    rng = np.random.default_rng(0)
    values = [backend.build_tensor(rng.normal(size=(N, w)).astype(np.float32), qewton.Float32, cpu) for w in (2, 1)]
    configs = [qewton.DataConfiguration(qewton.BatchAxes(N), FeatureAxes(v)) for v in (X, U)]
    # the last batch of an epoch has 4 samples, not the 8 matched
    return qewton.DataLoader(
        qewton.ArrayLikeDataSet(values, configs), batch_size=8, drop_last=False, shuffle_seed=0, name="data"
    )


def _through(*kinds):
    """data -> first -> the host nodes in a row -> last -> fit <- data."""

    def build(backend, host):
        data, first, last = _data(backend), _fcn(X, H, "first"), _fcn(H, U, "last")
        fit = qewton.MSEConstraint(name="fit")
        graph = qewton.Graph()
        graph.connect(data.output_ports[0], first.input_ports[0])
        before = first
        for i, kind in enumerate(kinds):
            node = kind(host, name=f"host {i}")
            graph.connect(before.output_ports[0], node.input_ports[0], convert=True)
            before = node
        graph.connect(before.output_ports[0], last.input_ports[0], convert=True)
        graph.connect(last.output_ports[0], fit.input_1)
        graph.connect(data.output_ports[1], fit.input_2)
        return graph, fit

    return build


def _at_the_input(backend, host):
    """A host node on the data, which no gradient reaches."""
    data, node, last = _data(backend), NoRule(host, name="host 0"), _fcn(X, U, "last")
    fit = qewton.MSEConstraint(name="fit")
    graph = qewton.Graph()
    graph.connect(data.output_ports[0], node.input_ports[0], convert=True)
    graph.connect(node.output_ports[0], last.input_ports[0], convert=True)
    graph.connect(last.output_ports[0], fit.input_1)
    graph.connect(data.output_ports[1], fit.input_2)
    return graph, fit


def _between(backend, host):
    """Two host nodes with a node of the backend between them; both are read twice."""
    data, first, last = _data(backend), _fcn(X, H, "first"), _fcn(H, U, "last")
    fit, cubic, square = qewton.MSEConstraint(name="fit"), Cubic(host, "host 0"), Square(host, "host 1")
    graph = qewton.Graph()
    with graph.tracker(0, convert=True):
        x, target = data()
        h = first(x)
        c = cubic(h)
        fit(last(square(c) + c * h), target)
    return graph, fit


def _laplacian(backend, host, kind=Cubic):
    """The Laplacian of a model with a host node after it, fitted."""
    data, model, node = _data(backend), _fcn(X, U, "model"), kind(host, name="host 0")
    laplacian = FromFunctionNode(lambda x: node(model(x)).laplacian(x), name="laplacian", convert=True)
    fit = qewton.MSEConstraint(name="fit")
    graph = qewton.Graph()
    graph.connect(data.output_ports[0], laplacian.input_ports[0])
    graph.connect(laplacian.output_ports[0], fit.input_1)
    graph.connect(data.output_ports[1], fit.input_2)
    return graph, fit


GRAPHS = {
    "one": _through(Cubic),
    "two in a row": _through(Cubic, Square),
    "three in a row": _through(Square, Cubic, Square),
    "at the input": _at_the_input,
    "between nodes of the backend": _between,
    "a derivative through it": _laplacian,
}


def _needs(device):
    if device != cpu and torch.cuda.device_count() < 1:
        pytest.skip("needs a GPU")


def _set_up(backend, name, host, device=cpu):
    graph, loss = GRAPHS[name](backend, host)
    graph.seed(0)
    graph.setup()
    graph.to(device)
    return graph, loss


def _host_nodes(graph):
    return [step.node for step in graph.plan.evaluations if step.node.name.startswith("host")]


def _numpy(backend, value):
    return np.asarray(backend.to_numpy(value))


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_run_gives_the_values_of_one_backend(backend, name, device, compiled):
    _needs(device)
    with use_backend(backend):
        expected, expected_loss = _set_up(backend, name, backend)
        graph, loss = _set_up(backend, name, NumPyBackend, device)
        for step in range(3):  # the third batch is a smaller one
            expected.run(EvaluationPhase.TRAIN, step=step)
            graph.run(EvaluationPhase.TRAIN, step=step, compiled=compiled)
            np.testing.assert_allclose(
                _numpy(backend, graph.value_of(loss.output_ports[0])),
                _numpy(backend, expected.value_of(expected_loss.output_ports[0])), rtol=2e-4,
            )
        for node in _host_nodes(graph):
            assert node.device == cpu
            within = next(s.outputs[0][0] for s in graph.plan.evaluations if s.node is node)
            assert isinstance(graph.value_of(node.output_ports[0], within), np.ndarray)


def _trained(backend, name, host, device, compilation, save_path):
    graph, loss = _set_up(backend, name, host)
    trainer = GraphBasedTrainer(
        [OptimizationPhase(optimizer=Adam(), lr=0.01, max_iterations=4)], [graph], [loss],
        device=device, save_path=str(save_path), enable_logging=False, compile=compilation,
    )
    trainer.run(show_progress=False)
    return [_numpy(backend, value) for value in trainer.trainable_parameters.values()], graph


@pytest.mark.slow
@pytest.mark.parametrize("compilation", Compilation)
@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_training_gives_the_parameters_of_one_backend(backend, name, device, compilation, tmp_path):
    _needs(device)
    with use_backend(backend):
        expected, _ = _trained(backend, name, backend, cpu, Compilation.NONE, tmp_path / "one")
        found, _ = _trained(backend, name, NumPyBackend, device, compilation, tmp_path / "host")
    for value, on_one in zip(found, expected, strict=True):
        np.testing.assert_allclose(value, on_one, rtol=2e-3, atol=2e-5)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_training_step_calls_a_host_node_once(backend, tmp_path):
    with use_backend(backend):
        graph, loss = _set_up(backend, "one", NumPyBackend)
        node = _host_nodes(graph)[0]
        node.calls = 0
        trainer = GraphBasedTrainer(
            [OptimizationPhase(optimizer=Adam(), lr=0.01, max_iterations=4)], [graph], [loss],
            device=cpu, save_path=str(tmp_path), enable_logging=False, compile=Compilation.NONE,
        )
        trainer.run(show_progress=False)
    assert node.calls == 4  # its value is at hand for the gradient


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_the_transfers_name_the_backends_and_only_the_ends_of_a_row(backend):
    with use_backend(backend):
        graph, _ = _set_up(backend, "three in a row", NumPyBackend)
    own = backend.__name__.removesuffix("Backend").lower()
    assert [str(t).split(": ", 1)[1] for t in graph.transfers] == [
        f"{own} · cpu → numpy · cpu", f"numpy · cpu → {own} · cpu",
    ]


def _pairs():
    for first in DL_BACKENDS:
        for second in DL_BACKENDS:
            if first is not second:
                yield pytest.param(first, second, id=f"{first.__name__}-{second.__name__}")


def _two_backends(first, second):
    with use_backend(first):
        data, model = _data(first), _fcn(X, H, "first")
        fit_target = data.output_ports[1]
    with use_backend(second):
        last, fit = _fcn(H, U, "last"), qewton.MSEConstraint(name="fit")
    graph = qewton.Graph()
    graph.connect(data.output_ports[0], model.input_ports[0])
    graph.connect(model.output_ports[0], last.input_ports[0], convert=True)
    graph.connect(last.output_ports[0], fit.input_1)
    graph.connect(fit_target, fit.input_2, convert=True)
    graph.seed(0)
    graph.setup()
    return graph, model, last, fit


@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("first, second", _pairs())
def test_a_graph_of_two_deep_learning_backends_runs_but_does_not_train_the_first(first, second, device, tmp_path):
    _needs(device)
    graph, model, last, fit = _two_backends(first, second)
    graph.to(device)
    for compiled in (False, True):
        graph.run(EvaluationPhase.TRAIN, step=0, compiled=compiled)
        made = graph.value_of(model.output_ports[0])
        assert isinstance(made, first.default_dtype)
        read = graph._values[graph.plan.transfers[0].outputs[0]]
        assert isinstance(read, second.default_dtype) and second.device_of(read) == device
        np.testing.assert_allclose(_numpy(second, read), _numpy(first, made), rtol=1e-6)
    with pytest.raises(ValueError, match="gradients do not pass between deep learning backends|but the parameters are of"):
        GraphBasedTrainer(
            [OptimizationPhase(optimizer=Adam(), lr=0.01, max_iterations=1)], [graph], [fit],
            device=device, save_path=str(tmp_path), enable_logging=False,
        ).run(show_progress=False)


def _train(backend, graph, loss, path):
    GraphBasedTrainer(
        [OptimizationPhase(optimizer=Adam(), lr=0.01, max_iterations=1)], [graph], [loss],
        device=cpu, save_path=str(path), enable_logging=False,
    ).run(show_progress=False)


def _without_the_flag(backend, path):
    qewton.Graph().connect(_fcn(X, H, "first").output_ports[0], Cubic(NumPyBackend).input_ports[0])


def _tracked_without_the_flag(backend, path):
    data, first, node = _data(backend), _fcn(X, H, "first"), Cubic(NumPyBackend)
    with qewton.Graph().tracker(0):
        node(first(data()[0]))


def _training_through_no_rule(backend, path):
    graph, loss = _through(NoRule)(backend, NumPyBackend)
    graph.seed(0)
    _train(backend, graph, loss, path)


def _laplacian_of_one_rule(backend, path):
    """`Square` computes its rule in NumPy: no second derivative."""
    graph, _ = _laplacian(backend, NumPyBackend, Square)
    graph.setup()
    graph.run()


#: name -> (what is done, the error, its message)
REFUSED = {
    "no flag": (_without_the_flag, DataConfigMismatchError, r"convert=True"),
    "no flag when tracked": (_tracked_without_the_flag, DataConfigMismatchError, r"tracker\(convert=True\)"),
    "training through a node without a rule": (_training_through_no_rule, ValueError, "cannot train .*give it a rule"),
    "a second derivative of a rule in NumPy": (_laplacian_of_one_rule, Exception, "Give a node as `vjp`"),
}


@pytest.mark.parametrize("case", REFUSED)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_what_does_not_convert_raises(backend, case, tmp_path):
    action, error, message = REFUSED[case]
    with use_backend(backend), pytest.raises(error, match=message):
        action(backend, tmp_path)


def _saved(graph, path):
    save(graph, str(path / "graph.qew"))
    with pytest.MonkeyPatch.context() as patch:  # those of the tests
        patch.setattr(loading, "ALLOWED_MODULE_PREFIXES", ("qewton.", "host_nodes"))
        return load(str(path / "graph.qew"))


def _with_another_node(graph, path):
    graph.replace_node(_host_nodes(graph)[0], Cubic(NumPyBackend, name="host 0"))
    return graph


#: name -> what is done with the graph
KEPT = {
    "deepcopy": lambda graph, path: copy.deepcopy(graph),
    "duplicate": lambda graph, path: graph.duplicate(),
    "saved and loaded": _saved,
    "node replaced": _with_another_node,
}


@pytest.mark.parametrize("case", KEPT)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_graph_keeps_its_converting_edges(backend, case, tmp_path):
    with use_backend(backend):
        graph, _ = _set_up(backend, "one", NumPyBackend)
        listed = [str(t).split(": ", 1)[1] for t in graph.transfers]
        other = KEPT[case](graph, tmp_path)
        if case != "saved and loaded":  # the data are not saved
            other.run(EvaluationPhase.TRAIN, step=0)
        assert [str(t).split(": ", 1)[1] for t in other.transfers] == listed and len(listed) == 2
