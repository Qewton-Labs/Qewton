"""The evaluation steps of a graph and how they are run."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from qewton.backends.grad import DifferentiationMode
from qewton.config import dtypes as qd
from qewton.graphs.node_properties import NodeProperty
from qewton.graphs.nodes import InputPort, Node, Port
from qewton.optim.base import EvaluationPhase

if TYPE_CHECKING:
    from qewton.algorithms.building_blocks.derivatives import DifferentialOperator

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


@dataclass(frozen=True, eq=False)
class DerivativeStep(Step):
    """A step of a differential operator: it differentiates the value at `u`
    with respect to the value at `x`, through the steps between them.

    Attributes:
        node: The differential operator.
        x: The place of the value it differentiates with respect to.
        u: The place of the value it differentiates.
        path: The steps between `x` and `u`: those that depend on `x` and
            that `u` depends on, in order.
        differentiation: The mode it differentiates in (never `AUTO`).
    """

    node: DifferentialOperator
    x: Place
    u: Place
    path: Plan
    differentiation: DifferentiationMode


class Plan:
    """The evaluation steps of a graph in order, the inner graphs of its
    GraphNodes inserted at their places.

    A plan evaluates its steps as a function of given values: it reads them,
    computes the outputs of every step and returns all values, without
    storing anything in the graph or its nodes. Places that are
    differentiated with respect to (`tracked`) are prepared by the backend
    once their value is there.

    Args:
        steps: The steps in the order they are run.
        tracked: Places whose values are prepared for differentiation, with
            the backend that prepares them.
    """

    def __init__(self, steps: Iterable[Step], tracked: Mapping[Place, type] | None = None) -> None:
        self.steps: tuple[Step, ...] = tuple(steps)
        self.tracked: dict[Place, type] = dict(tracked or {})

    def of(self, owners: set[Node]) -> Plan:
        """The steps that belong to `owners`, in order."""
        return Plan((step for step in self.steps if step.owner in owners), self.tracked)

    def between(self, x: Place, u: Place) -> Plan:
        """The steps that depend on the value at `x` and that the value at
        `u` depends on, in order."""
        reach, forward = {x}, []
        for step in self.steps:
            if any(source in reach for source in step.sources):
                reach.update(step.outputs)
                forward.append(step)
        needed, path = {u}, []
        for step in reversed(forward):
            if any(output in needed for output in step.outputs):
                needed.update(step.sources)
                path.append(step)
        return Plan(reversed(path))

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
        for place in self.tracked.keys() & values.keys():
            values[place] = self.tracked[place].grad.track(values[place])
        last_step = {id(step.owner): index for index, step in enumerate(self.steps)}
        for index, step in enumerate(self.steps):
            self._run(step, values, mode, replaying=False)
            if on_node_done is not None and last_step[id(step.owner)] == index:
                on_node_done(step.owner, values)
        return values

    def replay(self, values: dict[Place, Any], mode: EvaluationPhase) -> dict[Place, Any]:
        """Run the steps again on `values` (changed in place) as a function of
        them: nothing is prepared for differentiation, and derivatives on the
        way differentiate their own functions."""
        for step in self.steps:
            self._run(step, values, mode, replaying=True)
        return values

    def _run(self, step: Step, values: dict[Place, Any], mode: EvaluationPhase, replaying: bool) -> None:
        step.node.set_mode(mode)
        if isinstance(step, DerivativeStep):
            result = _differentiate(step, values, mode, replaying)
        else:
            result = step.node(*[value_at(values, place) for place in step.sources])
        outputs = (result,) if len(step.outputs) == 1 else (result if step.outputs else ())
        for place, value in zip(step.outputs, outputs):
            if not replaying and place in self.tracked:
                value = self.tracked[place].grad.track(value)
            values[place] = value


def _differentiate(step: DerivativeStep, values: dict[Place, Any], mode: EvaluationPhase, replaying: bool):
    """The result of a derivative step: its node differentiates the function
    x -> u of its path, with u at hand outside a replay."""

    def u_of(x):
        local = dict(values)
        local[step.x] = x
        return step.path.replay(local, mode)[step.u] if step.u != step.x else x

    node = step.node
    others = [
        value_at(values, place)
        for port, place in zip(node.input_ports, step.sources)
        if port is not node.u_port and port is not node.x_port
    ]
    u = None if replaying else value_at(values, step.u)
    return node.differentiate(
        u_of, u, value_at(values, step.x), *others, differentiation=step.differentiation
    )


def value_at(values: Mapping[Place, Any], place: Place) -> Any:
    """The value of `place`; an unconnected input gives its default."""
    if place in values:
        return values[place]
    port = place[1]
    return port.default if isinstance(port, InputPort) else None


def plan_steps(steps: Iterable[Step], config_of: Callable[[Place], Any]) -> Plan:
    """The plan of `steps`: each step of a differential operator becomes a
    `DerivativeStep` with its path and mode, and the values it
    differentiates with respect to, like the inputs of nodes that
    differentiate their inputs themselves, are tracked.

    Args:
        steps: The steps in order.
        config_of: The matched data configuration of a place (or None).

    Raises:
        ValueError: If a derivative's u does not depend on its x; if its mode
            evaluates the path again and a node on it is not `REPLAYABLE`;
            if x is not of a floating dtype; if a node differentiating its
            inputs itself uses a backend that cannot differentiate values.
    """
    from qewton.algorithms.building_blocks.derivatives import DifferentialOperator

    planned: list[Step] = []
    tracked: dict[Place, type] = {}
    for step in steps:
        node = step.node
        if NodeProperty.DIFFERENTIATES_INPUTS in node.properties:
            _check_differentiates_values(node)
            tracked.update({place: node.backend for place in step.sources})
        if isinstance(node, DifferentialOperator):
            step = _derivative_step(step, Plan(planned), config_of)
            tracked[step.x] = node.backend
        planned.append(step)
    return Plan(planned, tracked)


def _derivative_step(step: Step, earlier: Plan, config_of: Callable[[Place], Any]) -> DerivativeStep:
    node = step.node
    sources = dict(zip(node.input_ports, step.sources))
    x, u = sources[node.x_port], sources[node.u_port]
    path = earlier.between(x, u)
    if not path.steps and u != x:
        raise ValueError(
            f"{node.name} differentiates {u[1].name} of {u[1].node.name}, which does not depend "
            f"on {x[1].name} of {x[1].node.name}; connect the value computed from it."
        )
    _check_floating(node, config_of(x))
    mode = node.resolved_mode(_components(config_of(x)), _components(config_of(u)))
    if node.backend.grad.replays(mode):
        fixed = [s.node.name for s in path.steps if NodeProperty.REPLAYABLE not in s.node.properties]
        if fixed:
            raise ValueError(
                f"{node.name} differentiates in {mode.name} mode, which evaluates the steps between "
                f"x and u again, but {fixed} cannot run again; use a mode that does not, or another backend."
            )
    return DerivativeStep(step.node, step.sources, step.outputs, step.owner,
                          x=x, u=u, path=path, differentiation=mode)


def _components(config: Any) -> int | None:
    """The number of feature components of a configuration, None if unknown."""
    features = None if config is None else config.feature_axes
    if features is None:
        return None
    sizes = [dim.size for dim in features.shape]
    return math.prod(sizes) if all(isinstance(size, int) for size in sizes) else None


def _check_floating(node: Node, config: Any) -> None:
    element_dtype = None if config is None else config.element_dtype
    if any(element_dtype is dtype for dtype in _NOT_FLOATING):
        raise ValueError(f"{node.name} differentiates with respect to {element_dtype.__name__} values; "
                         "derivatives need floating values.")


def _check_differentiates_values(node: Node) -> None:
    if node.backend.grad.replays(DifferentiationMode.REVERSE):
        raise ValueError(
            f"{node.name} differentiates its inputs itself, which {node.backend.__name__} cannot do "
            "on values; express the derivatives with differential operators in the graph."
        )


_NOT_FLOATING = (qd.Bool, qd.Int8, qd.Int16, qd.Int32, qd.Int64, qd.UInt8, qd.UInt16, qd.UInt32, qd.UInt64)
