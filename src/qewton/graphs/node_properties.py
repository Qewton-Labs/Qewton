"""What nodes declare about themselves."""

from __future__ import annotations

from collections.abc import Iterable
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qewton.graphs.nodes import Node


class NodeProperty(Enum):
    """A property a node declares about itself, in `Node.properties`.

    A GraphNode has a property by the properties of its inner nodes: some
    (e.g. `TRACEABLE`) only if every inner node has it, others (e.g.
    `STATEFUL`) if any inner node has it.
    """

    #: `forward` may run inside a compiled function (`jax.jit`,
    #: `tf.function`): no Python decisions on values, no conversion of values
    #: to Python or NumPy, no other library.
    TRACEABLE = ("traceable", True)
    #: `forward` may run again on the same inputs, giving the same result and
    #: having no effect (derivatives replay the steps between two values).
    REPLAYABLE = ("replayable", True)
    #: Running changes a state of the node (e.g. statistics, a position in
    #: the data).
    STATEFUL = ("stateful", False)
    #: The node differentiates its outputs with respect to its inputs itself
    #: (e.g. a residual using a library's autograd), so its inputs are
    #: prepared for differentiation.
    DIFFERENTIATES_INPUTS = ("differentiates inputs", False)
    #: Derivatives through the node run in reverse mode only (its own rule,
    #: `CustomDerivative`); derivatives in `AUTO` mode choose reverse modes.
    REVERSE_ONLY = ("reverse only", False)
    #: Running draws random numbers (e.g. a random sampler): in a graph it
    #: draws from a key of its own, derived from the key of the run and
    #: its place in the graph, so it draws the same numbers again in a
    #: replay and independently of other nodes.
    RANDOM = ("random", False)

    def __init__(self, label: str, needs_every_inner_node: bool) -> None:
        self.label = label
        self.needs_every_inner_node = needs_every_inner_node

    def of_container(self, inner_nodes: Iterable[Node]) -> bool:
        """Whether a container of `inner_nodes` has this property."""
        has = [self in node.properties for node in inner_nodes]
        return all(has) if self.needs_every_inner_node else any(has)


#: The properties of a node that declares none of its own.
DEFAULT_PROPERTIES = frozenset({NodeProperty.TRACEABLE, NodeProperty.REPLAYABLE})
