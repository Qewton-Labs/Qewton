"""The evaluation steps of a graph and how they are run."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from qewton.graphs.nodes import InputPort, Node, Port
from qewton.optim.base import EvaluationPhase

#: A port at a path of GraphNodes, `(path, port)`: where a value lives in a
#: graph, once per place of its node.
Place = tuple[tuple, Port]


@dataclass(frozen=True, eq=False)
class Step:
    """One evaluation of a node at its place in a graph.

    Attributes:
        node: The node that is run.
        sources: For each input port of the node, the place whose value it
            reads (an output that computes it, or an unconnected input).
        outputs: For each output port of the node, the place of its value.
        owner: The node of the graph the step belongs to: the node itself,
            or the outermost GraphNode containing it.
    """

    node: Node
    sources: tuple[Place, ...]
    outputs: tuple[Place, ...]
    owner: Node


class Plan:
    """The evaluation steps of a graph in order, the inner graphs of its
    GraphNodes inserted at their places.

    A plan evaluates its steps as a function of given values: it reads them,
    computes the outputs of every step and returns all values, without
    storing anything in the graph or its nodes.

    Args:
        steps: The steps in the order they are run.
    """

    def __init__(self, steps: Iterable[Step]) -> None:
        self.steps: tuple[Step, ...] = tuple(steps)

    def of(self, owners: set[Node]) -> Plan:
        """The steps that belong to `owners`, in order."""
        return Plan(step for step in self.steps if step.owner in owners)

    def evaluate(
        self,
        given: Mapping[Place, Any],
        mode: EvaluationPhase,
        on_node_done: Callable[[Node, dict[Place, Any]], None] | None = None,
    ) -> dict[Place, Any]:
        """Run the steps on the given values.

        Args:
            given: Values of places known before the run, e.g. of the inputs
                of a graph or of the last run.
            mode: The evaluation phase every node is set to.
            on_node_done: Called with each owner and the values so far after
                the owner's last step.

        Returns:
            dict: `given` and the value of every output of the steps.
        """
        values = dict(given)
        last_step = {id(step.owner): index for index, step in enumerate(self.steps)}
        for index, step in enumerate(self.steps):
            step.node.set_mode(mode)
            result = step.node(*[value_at(values, place) for place in step.sources])
            if len(step.outputs) == 1:
                values[step.outputs[0]] = result
            elif step.outputs:
                values.update(zip(step.outputs, result))
            if on_node_done is not None and last_step[id(step.owner)] == index:
                on_node_done(step.owner, values)
        return values


def value_at(values: Mapping[Place, Any], place: Place) -> Any:
    """The value of `place`; an unconnected input gives its default."""
    if place in values:
        return values[place]
    port = place[1]
    return port.default if isinstance(port, InputPort) else None
