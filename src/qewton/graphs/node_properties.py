"""What nodes declare about themselves."""

from __future__ import annotations

from collections.abc import Iterable
from enum import Enum


class NodeProperty(Enum):
    """A property a node declares about itself, in `Node.properties` (in
    every mode) and `Node.properties_in` (in one mode).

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
    #: The node mixes values along every position it declares as
    #: `BatchAxes` (e.g. batch normalization in training), against the axis
    #: convention that elements under batch axes are computed on their own
    #: (config README, "What a node computes along its axes").
    MIXES_BATCH = ("mixes batch", False)

    def __init__(self, label: str, needs_every_inner_node: bool) -> None:
        self.label = label
        self.needs_every_inner_node = needs_every_inner_node

    def of_container(self, inner_properties: Iterable[frozenset[NodeProperty]]) -> bool:
        """Whether a container of inner nodes with `inner_properties` (one
        set per inner node) has this property."""
        has = [self in properties for properties in inner_properties]
        return all(has) if self.needs_every_inner_node else any(has)


#: The properties of a node that declares none of its own.
DEFAULT_PROPERTIES = frozenset({NodeProperty.TRACEABLE, NodeProperty.REPLAYABLE})
