"""Training next to a fixed model (`fix_node_state` of a GraphNode): the
parameters inside it, at any depth, keep their values."""

import numpy as np
import pytest
from backend_registry import DL_BACKENDS

from qewton.algorithms import FCN
from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.backends import use_backend
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes
from qewton.config.variables import Variable
from qewton.constraints import MSEConstraint
from qewton.data import ArrayLikeDataSet, DataLoader
from qewton.graphs import Graph
from qewton.graphs.control_nodes.graph_node import GraphNode
from qewton.graphs.nodes import NodeState
from qewton.optim import Adam, GraphBasedTrainer, OptimizationPhase

X, H, U = Variable("x", 1), Variable("h", 3), Variable("u", 1)


def _wrapped(network: FCN) -> GraphNode:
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
