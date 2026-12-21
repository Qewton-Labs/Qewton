"""What nodes declare about themselves: `Node.properties`.

Every class that declares properties of its own is listed in DECLARED, so
that a new declaration is a deliberate change of this table. Containers
(GraphNodes) take their properties from their inner nodes.
"""

from __future__ import annotations

import importlib
import pkgutil

import pytest

import qewton
from qewton.algorithms.building_blocks.conv import FunctionalBatchNorm
from qewton.algorithms.dl_models.fcn import FCN
from qewton.graphs.control_nodes.graph_node import GraphNode
from qewton.graphs.control_nodes.wrapper_node import FunctionWrappingNode
from qewton.graphs.graphs import Graph
from qewton.graphs.node_properties import DEFAULT_PROPERTIES, NodeProperty
from qewton.graphs.nodes import Node

TRACEABLE, REPLAYABLE, STATEFUL = NodeProperty.TRACEABLE, NodeProperty.REPLAYABLE, NodeProperty.STATEFUL
REVERSE_ONLY, RANDOM = NodeProperty.REVERSE_ONLY, NodeProperty.RANDOM
DIFFERENTIATES_INPUTS = NodeProperty.DIFFERENTIATES_INPUTS

#: Class name -> the properties of its instances by default; "inner" for a
#: container, "mode" where they depend on the mode of the node.
DECLARED = {
    "Node": {TRACEABLE, REPLAYABLE},
    "DataNode": {STATEFUL},
    "RandomUniformSampler": {STATEFUL, RANDOM},
    "PlotNode": set(),
    "FunctionWrappingNode": set(),
    "AutogradResidual": {DIFFERENTIATES_INPUTS},
    "FunctionalBatchNorm": {TRACEABLE, REPLAYABLE, STATEFUL},
    "CustomDerivative": {TRACEABLE, REPLAYABLE, REVERSE_ONLY},
    "GraphNode": "inner",
}


def _node_classes() -> set[type]:
    for module in pkgutil.walk_packages(qewton.__path__, "qewton."):
        if ".backends." in module.name:
            continue
        try:
            importlib.import_module(module.name)
        except (ModuleNotFoundError, OSError):
            pass  # needs an optional dependency (e.g. gmsh, or its system libraries); its classes are unusable here
    found, todo = set(), [Node]
    while todo:
        cls = todo.pop()
        for sub in cls.__subclasses__():
            if sub.__module__.startswith("qewton.") and sub not in found:
                found.add(sub)
                todo.append(sub)
    return found | {Node}


def _declared(cls):
    declared = vars(cls)["properties"]
    if isinstance(declared, property):
        return "inner" if issubclass(cls, GraphNode) else "mode"
    return set(declared)


def test_the_classes_declaring_properties_are_listed():
    declared = {cls.__name__: _declared(cls) for cls in _node_classes() if "properties" in vars(cls)}
    assert declared == DECLARED


def _graph_node_with(*nodes) -> GraphNode:
    graph = Graph()
    for node in nodes:
        graph.add_node(node)
    return GraphNode(graph, input_ports=[], output_ports=[])


@pytest.mark.parametrize(
    "inner, expected",
    [
        ([], DEFAULT_PROPERTIES),
        ([FunctionWrappingNode(lambda x: x)], frozenset()),
        ([FunctionalBatchNorm(dim=1)], frozenset({TRACEABLE, REPLAYABLE, STATEFUL})),
    ],
    ids=["empty", "with_wrapped_function", "with_batch_norm"],
)
def test_a_graph_node_takes_its_properties_from_its_inner_nodes(inner, expected):
    assert _graph_node_with(*inner).properties == expected


def test_a_model_is_traceable_and_replayable():
    model = FCN(in_neurons=2, hidden_neurons=4, out_neurons=1, n_hidden_layers=1)
    model.setup()
    assert model.properties == DEFAULT_PROPERTIES


def test_batch_norm_is_replayable_in_every_mode():
    """Its state is an explicit input and output (graphs DECISIONS), so running it again
    on the same inputs gives the same result."""
    node = FunctionalBatchNorm(dim=1)
    for training in (True, False):
        node.training = training
        assert REPLAYABLE in node.properties