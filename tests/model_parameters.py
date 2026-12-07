"""The parameters of a model in an order given by its structure, the same in
every backend and build (the order of `trainable_parameters` may differ)."""

from __future__ import annotations

from qewton.algorithms.building_blocks.parameters import ParameterNode


def parameter_nodes(node) -> list[ParameterNode]:
    """The ParameterNodes inside a GraphNode in an order given by the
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
        shape = tuple(n.trainable_parameters.parameters.shape) if isinstance(n, ParameterNode) else ()
        return (depth_of(n), type(n).__name__, -len(shape), n.name, shape)

    ordered = sorted(graph.sorted_nodes, key=key)
    keys = [key(n) for n in ordered]
    assert len(set(keys)) == len(keys), f"indistinguishable nodes in {node.name}: {keys}"
    found = []
    for n in ordered:
        if isinstance(n, ParameterNode):
            found.append(n)
        elif getattr(n, "inner_graph", None) is not None:
            found.extend(parameter_nodes(n))
    return found
