"""The nodes of a graph, in the order they were created."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, MutableSet
from typing import TYPE_CHECKING

from qewton.config.saving.saving import Serializable, Transient

if TYPE_CHECKING:
    from qewton.graphs.nodes import Node


class NodeSet(MutableSet, Serializable):
    """A set of nodes that iterates in the order of their `node_id`, the
    order they were created in.

    What follows from the order of the nodes is then the same in every
    run, in every process holding a copy and after loading, however the
    graph was put together: the order of the trainable parameters (and
    with it the rounding of an optimizer that sums over all of them, such
    as L-BFGS), of the states and of initializing.
    """

    #: The nodes in order; made anew after a change.
    _ordered = Transient(None)

    def __init__(self, nodes: Iterable[Node] = ()):
        self._nodes: dict[Node, None] = dict.fromkeys(nodes)

    def __contains__(self, node: object) -> bool:
        return node in self._nodes

    def __iter__(self) -> Iterator[Node]:
        if self._ordered is None:
            self._ordered = sorted(self._nodes, key=lambda node: node.node_id)
        return iter(self._ordered)

    def __len__(self) -> int:
        return len(self._nodes)

    def add(self, value: Node) -> None:
        if value not in self._nodes:
            self._nodes[value] = None
            self._ordered = None

    def discard(self, value: Node) -> None:
        if value in self._nodes:
            del self._nodes[value]
            self._ordered = None

    def update(self, *others: Iterable[Node]) -> None:
        for other in others:
            for node in other:
                self.add(node)

    def copy(self) -> NodeSet:
        return NodeSet(self._nodes)

    def __repr__(self) -> str:
        return f"NodeSet({list(self)!r})"


def nodes_inside(nodes: Iterable[Node]) -> list[Node]:
    """`nodes` and every node inside their GraphNodes, at any depth."""
    from qewton.graphs.control_nodes.graph_node import GraphNode

    found, todo = [], list(nodes)
    while todo:
        node = todo.pop()
        found.append(node)
        if isinstance(node, GraphNode):
            todo.extend(node.inner_graph.nodes)
    return found
