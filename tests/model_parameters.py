"""The parameters of a model in an order given by its structure, the same in
every backend and build (the order of `trainable_parameters` may differ)."""

from __future__ import annotations

from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.algorithms.building_blocks.state import StateNode


def parameter_nodes(node) -> list[ParameterNode]:
    """See :func:`structured_nodes`."""
    return structured_nodes(node, ParameterNode)


def state_nodes(node) -> list[StateNode]:
    """See :func:`structured_nodes`."""
    return structured_nodes(node, StateNode)


def structured_nodes(node, kind: type) -> list:
    """The nodes of `kind` inside a GraphNode in an order given by the
    structure, the same in every backend and build: nodes of a graph by
    their depth (longest path from its sources), class, dimensions and name; inside
    GraphNodes recursively. Raises if two nodes are indistinguishable."""
    graph = node.inner_graph
    depth: dict = {}

    def depth_of(n):
        if n not in depth:
            predecessors = [e.from_port.node for e in graph.incoming_edges[n] if not e.connects_to_outside]
            depth[n] = 1 + max((depth_of(p) for p in predecessors), default=-1)
        return depth[n]

    def key(n):
        if isinstance(n, ParameterNode):
            shape = tuple(n.trainable_parameters.parameters.shape)
        elif isinstance(n, StateNode):
            shape = tuple(n.value.shape)
        else:
            shape = ()
        return (depth_of(n), type(n).__name__, -len(shape), n.name, shape)

    ordered = sorted(graph.sorted_nodes, key=key)
    keys = [key(n) for n in ordered]
    assert len(set(keys)) == len(keys), f"indistinguishable nodes in {node.name}: {keys}"
    found = []
    for n in ordered:
        if isinstance(n, kind):
            found.append(n)
        elif getattr(n, "inner_graph", None) is not None:
            found.extend(structured_nodes(n, kind))
    return found
