"""How nodes may be executed: `traceable`, `replayable`, `stateful`.

Every class that declares a trait of its own is listed in DECLARED with
the values its instances have by default, so that a new declaration is a
deliberate change of this table. Containers (GraphNodes) derive their
traits from their inner nodes.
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
from qewton.graphs.nodes import Node

TRAITS = ("traceable", "replayable", "stateful")

#: Class name -> (traceable, replayable, stateful) of its instances by
#: default; "inner" where a container derives them from its inner nodes,
#: "mode" where they depend on the mode of the node.
DECLARED = {
    "Node": (True, True, False),
    "DataNode": (False, False, True),
    "PlotNode": (False, False, False),
    "FunctionWrappingNode": (False, False, False),
    "FunctionalBatchNorm": (True, "mode", True),
    "GraphNode": ("inner", "inner", "inner"),
}


def _node_classes() -> set[type]:
    for module in pkgutil.walk_packages(qewton.__path__, "qewton."):
        if ".backends." in module.name:
            continue
        try:
            importlib.import_module(module.name)
        except ModuleNotFoundError:
            pass  # needs an optional dependency (e.g. gmsh); its classes are unusable here
    found, todo = set(), [Node]
    while todo:
        cls = todo.pop()
        for sub in cls.__subclasses__():
            if sub.__module__.startswith("qewton.") and sub not in found:
                found.add(sub)
                todo.append(sub)
    return found | {Node}


def _declared(cls) -> tuple | None:
    own = [name for name in TRAITS if name in vars(cls)]
    if not own:
        return None
    values = []
    for name in TRAITS:
        value = next(vars(c)[name] for c in cls.__mro__ if name in vars(c))
        values.append(value if isinstance(value, bool) else ("inner" if issubclass(cls, GraphNode) else "mode"))
    return tuple(values)


def test_the_classes_declaring_traits_are_listed():
    declared = {cls.__name__: _declared(cls) for cls in _node_classes() if _declared(cls) is not None}
    assert declared == DECLARED


def _graph_node_with(*nodes) -> GraphNode:
    graph = Graph()
    for node in nodes:
        graph.add_node(node)
    return GraphNode(graph, input_ports=[], output_ports=[])


@pytest.mark.parametrize(
    "inner, expected",
    [
        ([], (True, True, False)),
        ([FunctionWrappingNode(lambda x: x)], (False, False, False)),
    ],
    ids=["empty", "with_wrapped_function"],
)
def test_a_graph_node_derives_its_traits_from_its_inner_nodes(inner, expected):
    node = _graph_node_with(*inner)
    assert (node.traceable, node.replayable, node.stateful) == expected


def test_a_model_is_traceable_and_replayable():
    model = FCN(in_neurons=2, hidden_neurons=4, out_neurons=1, n_hidden_layers=1)
    model.setup()
    assert (model.traceable, model.replayable, model.stateful) == (True, True, False)


def test_batch_norm_is_replayable_outside_training_only():
    node = FunctionalBatchNorm(dim=1)
    node.training = True
    assert not node.replayable
    node.training = False
    assert node.replayable
