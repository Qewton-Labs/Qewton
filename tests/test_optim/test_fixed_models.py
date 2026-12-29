"""Training next to a fixed model (`fix_node_state` of a GraphNode): the
parameters inside it, at any depth, keep their values, and a batch
normalization its running statistics, with which it normalizes in training
too."""

import numpy as np
import pytest
from backend_registry import DL_BACKENDS

from qewton.algorithms import FCN
from qewton.algorithms.building_blocks.conv import BatchNorm1D
from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.backends import use_backend
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes, GeometryAxes
from qewton.config.saving.callables import load, save
from qewton.config.variables import Variable
from qewton.constraints import MSEConstraint
from qewton.data import ArrayLikeDataSet, DataLoader
from qewton.graphs import Graph
from qewton.graphs.control_nodes.graph_node import GraphNode
from qewton.graphs.nodes import NodeState
from qewton.optim import Adam, Compilation, EvaluationPhase, GraphBasedTrainer, OptimizationPhase

X, H, U = Variable("x", 1), Variable("h", 3), Variable("u", 1)
TRAIN, PREDICT = EvaluationPhase.TRAIN, EvaluationPhase.PREDICT
#: 8 samples of 3 features on 5 points.
SAMPLES = np.random.default_rng(0).normal(1.0, 2.0, (8, 3, 5)).astype("float32")


def _wrapped(network: GraphNode) -> GraphNode:
    graph = Graph()
    graph.add_node(network)
    return GraphNode(graph, network.input_ports, network.output_ports, backend=network.backend)


def _parameter_nodes(model: GraphNode) -> list[ParameterNode]:
    """The ParameterNodes inside `model`, fixed or not."""
    found = []
    for node in sorted(model.inner_graph.nodes, key=lambda node: node.node_id):
        if isinstance(node, ParameterNode):
            found.append(node)
        elif isinstance(node, GraphNode):
            found.extend(_parameter_nodes(node))
    return found


def _values(model: GraphNode) -> list[np.ndarray]:
    return [np.array(node.backend.to_numpy(node.forward())) for node in _parameter_nodes(model)]


@pytest.mark.parametrize("wrap", [lambda model: model, _wrapped], ids=["model", "inside-a-graph-node"])
@pytest.mark.parametrize("backend", DL_BACKENDS, ids=lambda backend: backend.__name__)
def test_a_fixed_model_keeps_its_parameters(backend, wrap):
    with use_backend(backend):
        loader = DataLoader(
            ArrayLikeDataSet(
                [backend.build_tensor(np.random.rand(8, 1).astype("float32")) for _ in range(2)],
                [DataConfiguration(BatchAxes(8), FeatureAxes(v)) for v in (X, U)],
            ),
            4,
        )
        fixed, trained = wrap(FCN(X, 4, H, 1)), FCN(H, 4, U, 1)
        constraint, graph = MSEConstraint(), Graph()
        graph.connect(loader.output_ports[0], fixed.input_ports[0])
        graph.connect(fixed, trained)
        graph.connect(trained.output_ports[0], constraint.input_ports[0])
        graph.connect(loader.output_ports[1], constraint.input_ports[1])
        graph.setup()
        fixed.fix_node_state()
        before = _values(fixed), _values(trained)
        GraphBasedTrainer(OptimizationPhase(Adam(), 0.01, 3), [graph], [constraint]).run(
            show_progress=False
        )
    assert len(before[0]) == 4
    assert all(np.array_equal(a, b) for a, b in zip(before[0], _values(fixed), strict=True))
    assert not all(np.array_equal(a, b) for a, b in zip(before[1], _values(trained), strict=True))


def test_a_model_not_built_yet_is_not_fixed():
    model = FCN(X, 4, U, 1)
    with pytest.warns(UserWarning, match="not initialized"):
        model.fix_node_state()
    assert model.state == NodeState.UNINITIALIZED
    assert all(node.state != NodeState.FIXED for node in _parameter_nodes(model))


def _norms(backend) -> tuple[Graph, BatchNorm1D, BatchNorm1D, MSEConstraint]:
    """data -> norm -> other norm -> fit <- data, set up."""
    values = [backend.build_tensor(SAMPLES), backend.build_tensor(SAMPLES[::-1].copy())]
    config = lambda: DataConfiguration(BatchAxes(8), FeatureAxes(shape=(3,)), GeometryAxes(shape=(5,)))  # noqa: E731
    loader = DataLoader(ArrayLikeDataSet(values, [config(), config()]), 4, shuffle_seed=0)
    norm, other = (BatchNorm1D(3, weight=True, bias=True, name=name) for name in ("norm", "other"))
    fit, graph = MSEConstraint(), Graph()
    graph.connect(loader.output_ports[0], norm.input_ports[0])
    graph.connect(norm, other)
    graph.connect(other.output_ports[0], fit.input_ports[0])
    graph.connect(loader.output_ports[1], fit.input_ports[1])
    graph.setup()
    return graph, norm, other, fit


def _statistics(norm: BatchNorm1D) -> list[np.ndarray]:
    return [np.array(norm.backend.to_numpy(node.value)) for node in (norm.running_mean, norm.running_var)]


def _same(first: list[np.ndarray], second: list[np.ndarray]) -> bool:
    return all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))


def _output(graph: Graph, norm: BatchNorm1D, mode: EvaluationPhase, compiled: bool = False) -> np.ndarray:
    graph.run(mode, step=0, compiled=compiled, keep=[norm.output] if compiled else None)
    return np.array(norm.backend.to_numpy(graph.value_of(norm.output)))


@pytest.mark.parametrize("compile", list(Compilation), ids=lambda compile: compile.name)
@pytest.mark.parametrize("backend", DL_BACKENDS, ids=lambda backend: backend.__name__)
def test_a_fixed_batch_norm_is_the_same_after_a_training(backend, compile):
    with use_backend(backend):
        graph, norm, other, fit = _norms(backend)
        graph.run(TRAIN)  # statistics other than the initial ones
        norm.fix_node_state()
        before = _statistics(norm) + _values(norm), _statistics(other), _values(other)
        output = _output(graph, norm, PREDICT)
        GraphBasedTrainer(OptimizationPhase(Adam(), 0.01, 3), [graph], [fit], compile=compile).run(show_progress=False)
        assert _same(before[0], _statistics(norm) + _values(norm))
        np.testing.assert_array_equal(_output(graph, norm, PREDICT), output)
    assert not _same(before[1], _statistics(other))
    assert not _same(before[2], _values(other))


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("backend", DL_BACKENDS, ids=lambda backend: backend.__name__)
def test_a_batch_norm_fixed_after_a_run_uses_its_statistics(backend, compiled):
    """Also where the run before compiled it as it computes in training."""
    with use_backend(backend):
        graph, norm, _, _ = _norms(backend)
        in_training = _output(graph, norm, TRAIN, compiled)
        norm.fix_node_state()
        before = _statistics(norm)
        output = _output(graph, norm, TRAIN, compiled)
        assert _same(before, _statistics(norm))
        x = np.array(backend.to_numpy(graph.value_of(norm.input)))
    mean, var = (values[None, :, None] for values in before)
    np.testing.assert_allclose(output, (x - mean) / np.sqrt(var + norm.eps), rtol=1e-4, atol=1e-5)
    assert not np.allclose(output, in_training, atol=1e-2)


@pytest.mark.parametrize("backend", DL_BACKENDS, ids=lambda backend: backend.__name__)
def test_a_batch_norm_with_fixed_parameters_only_follows_the_data(backend):
    with use_backend(backend):
        graph, norm, _, _ = _norms(backend)
        norm.weight_node.fix_node_state()
        norm.bias_node.fix_node_state()
        before = _statistics(norm)
        graph.run(TRAIN)
    assert not _same(before, _statistics(norm))


def test_a_loaded_batch_norm_is_still_fixed(tmp_path):
    backend = DL_BACKENDS[0]
    with use_backend(backend):
        model = _wrapped(BatchNorm1D(3))
        model.setup()
        model.fix_node_state()
        save(model, str(tmp_path / "model.qew"))
        loaded = load(str(tmp_path / "model.qew"))
        norm = next(node for node in loaded.inner_graph.nodes if isinstance(node, BatchNorm1D))
        before = _statistics(norm)
        loaded.set_mode(TRAIN)
        loaded(backend.build_tensor(SAMPLES))
    assert _same(before, _statistics(norm))
