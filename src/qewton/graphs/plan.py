"""The evaluation steps of a graph and how they are run."""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable, Iterable, Mapping
import contextlib
import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from qewton.backends.base import ComputingBackend
from qewton.backends.grad import DifferentiatedFunction, DifferentiationMode
from qewton.backends.profile import Component, Scope
from qewton.config import dtypes as qd
from qewton.graphs.node_properties import NodeProperty
from qewton.config.devices import DataParallel, Device
from qewton.graphs.nodes import InputPort, Node, Port
from qewton.graphs.transfers import Placements, Transfer
from qewton.optim.base import EvaluationPhase

if TYPE_CHECKING:
    from qewton.graphs.splits import Splits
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
        states: For each output carrying the new value of a state (see
            :class:`~qewton.graphs.nodes.Updates`), its place and the
            StateNode it updates.
        random: For a `RANDOM` node, the number its key is folded in from
            the key of the run (from its place in the graph); else None.
        inputs: For a node that runs inside a compiled step from its step
            inputs (:attr:`~qewton.graphs.nodes.Node.runs_in_step`), the
            place of their values; else None.
        placement: Where the node computes: its placement, or that of its
            inputs if it was never placed; None if neither is known.
        problem: Why the step cannot run with the placements of the nodes
            (raised by a run); else None.
    """

    node: Node
    sources: tuple[Place, ...]
    outputs: tuple[Place, ...]
    owner: Node
    states: tuple[tuple[Place, Node], ...] = field(default=(), kw_only=True)
    random: int | None = field(default=None, kw_only=True)
    inputs: Place | None = field(default=None, kw_only=True)
    placement: Device | DataParallel | None = field(default=None, kw_only=True)
    problem: str | None = field(default=None, kw_only=True)
    #: The scope the step runs in: its node's component (a plain forward
    #: step that of its owner, e.g. a step inside a constraint is
    #: constraint work), labeled by the node inside its owner
    #: (``fcn#3>linear#7``; the node alone where it is its own owner).
    scope: Scope = field(init=False, repr=False)

    def __post_init__(self) -> None:
        label = self.node.scope_label
        if self.owner is not self.node:
            label = f"{self.owner.scope_label}>{label}"
        component = self.node.component
        if component is Component.FORWARD:
            component = self.owner.component
        object.__setattr__(self, "scope", Scope(component, label))

    @property
    def properties(self) -> frozenset[NodeProperty]:
        """What its node declares about itself."""
        return self.node.properties

    def scoped(self) -> contextlib.AbstractContextManager:
        """The context the step runs in: its `scope` in its backend's
        profiler; none for a node that computes in no backend."""
        backend = self.node.backend
        if issubclass(backend, ComputingBackend):
            return backend.profile.scope(self.scope)
        return contextlib.nullcontext()


@dataclass(frozen=True)
class RunKey:
    """Where the key of a run lives for the random steps of one backend:
    `(( ), RunKey(backend))` is a place of the plan's values."""

    backend: type


@dataclass(frozen=True)
class NodeInputs:
    """Where the step inputs of a node live (see
    :meth:`~qewton.graphs.nodes.Node.step_inputs`): `(path, NodeInputs(node))`
    is a place of the plan's values, holding `(fixed, varying)`."""

    node: Node


def run_key_place(backend: type) -> Place:
    """The place of the key of a run for the random steps of `backend`."""
    return ((), RunKey(backend))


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


@dataclass(frozen=True, eq=False)
class Region:
    """Consecutive steps of a plan that run together: compiled as one
    function by their backend if every node is `TRACEABLE` (on one device),
    else one by one.

    Attributes:
        steps: The steps in order.
        compiled: Whether the steps run as one compiled function.
        backend: The backend that compiles them (None if not compiled).
        reads: The places the steps read that are computed before the
            region, including those derivatives read when they evaluate
            their paths again.
        writes: The places the steps compute, in order.
        differentiated: Whether values of the region are differentiated
            with respect to values (by a derivative step in it, or because
            its steps are on the path of one, or a node in it differentiates
            its inputs), so its derivatives are differentiated again in
            training.
    """

    steps: tuple[Step | Transfer, ...]
    compiled: bool
    backend: type | None
    reads: tuple[Place, ...]
    writes: tuple[Place, ...]
    differentiated: bool


class Plan:
    """The evaluation steps of a graph in order, the inner graphs of its
    GraphNodes inserted at their places.

    A plan evaluates its steps as a function of given values: it reads them,
    computes the outputs of every step and returns the values, without
    storing anything in the graph or its nodes. Places that are
    differentiated with respect to (`tracked`) are prepared by the backend
    once their value is there. The steps are grouped into regions
    (`regions`); in a compiled evaluation a region of traceable steps runs
    as one function compiled by its backend, which returns only the values
    read after it and those to keep. In a run over several ranks a step
    that combines across them runs apart, between the compiled regions:
    its communication runs eagerly, so no compiled region communicates.
    Where nodes compute on different devices, transfers copy the values
    between them, also between the compiled regions, each of one device.

    Args:
        steps: The steps in the order they are run.
        tracked: Places whose values are prepared for differentiation, with
            the backend that prepares them.
    """

    def __init__(self, steps: Iterable[Step | Transfer], tracked: Mapping[Place, type] | None = None) -> None:
        self.steps: tuple[Step | Transfer, ...] = tuple(steps)
        #: The steps that copy a value to another device.
        self.transfers: tuple[Transfer, ...] = tuple(s for s in self.steps if isinstance(s, Transfer))
        #: The steps that evaluate a node: all others.
        self.evaluations: tuple[Step, ...] = tuple(s for s in self.steps if not isinstance(s, Transfer))
        self.tracked: dict[Place, type] = dict(tracked or {})
        #: The steps grouped into regions, in order: maximal runs of
        #: `TRACEABLE` steps (compiled) and the other steps between them.
        self.regions: list[Region] = _regions_of(self.steps)
        #: The backends of the random steps, which read a key of the run, in
        #: order of their names (the order their keys are made in).
        self.random_backends: tuple[type, ...] = tuple(sorted(
            {step.node.backend for step in self.evaluations if step.random is not None}, key=lambda b: b.__name__
        ))
        #: For each StateNode the steps change, the place of its last new
        #: value: assigned to it after a run.
        self.state_updates: dict[Node, Place] = {
            state: place for step in self.steps for place, state in step.states
        }
        #: By the steps running apart, the regions and for each the places
        #: the regions after it read.
        self._layouts: dict[frozenset[Step], tuple[list[Region], list[frozenset[Place]]]] = {
            frozenset(): (self.regions, _read_after(self.regions))
        }
        self._compiled: dict[tuple[Region, EvaluationPhase, tuple[Place, ...]], Callable] = {}
        # of the evaluation running (`evaluate`)
        self._splits: Splits | None = None
        self._parts: dict[frozenset[Node], Plan] = {}

    def assign_states(self, values: Mapping[Place, Any]) -> None:
        """Assign each StateNode the steps change its last new value in
        `values`."""
        for state, place in self.state_updates.items():
            state.assign(values[place])

    def of(self, owners: set[Node]) -> Plan:
        """The steps that belong to `owners` and the transfers they need, in
        order; the same plan for the same owners, with its compiled
        functions."""
        key = frozenset(owners)
        if key not in self._parts:
            chosen = {step for step in self.evaluations if step.owner in key}
            needed = {place for step in chosen for place in _places_read(step)}
            needed.update(place for step in chosen for place, _ in step.states)
            chosen.update(step for step in self.transfers if step.outputs[0] in needed)
            self._parts[key] = Plan((step for step in self.steps if step in chosen), self.tracked)
        return self._parts[key]

    @property
    def spans_devices(self) -> bool:
        """Whether its steps compute on more than one device."""
        return bool(self.transfers) or len({s.placement for s in self.steps if s.placement is not None}) > 1

    def check_placements(self) -> None:
        """Raise if a step cannot run with the placements of the nodes.

        Raises:
            ValueError: If a node never placed has inputs on different
                devices; if a value would have to be transferred from or to
                a placement over several ranks; if a node differentiating
                its inputs itself would get a copy of one that others do not
                depend on alone.
        """
        for step in self.steps:
            if step.problem is not None:
                raise ValueError(step.problem)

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

    def split(self, bound: set[Node]) -> tuple[Plan, Plan]:
        """The steps that prepare the inputs of a function of the plan on
        the host, and the steps of the function.

        The host runs the steps without inputs, except those of `bound`
        (nodes whose values the function binds, e.g. parameters and
        states) and those of nodes that run inside the step from their step
        inputs (`runs_in_step`, e.g. a DataLoader with its data on its
        device), and the steps that are not `TRACEABLE` and read only
        values the host computes (e.g. samplers fed by samplers, transfers
        of data to the device of the model). A node whose values are
        transferred runs on the host, too, so the function computes on one
        device if only its data lies on another. Their values are inputs of
        the function, not constants of it.

        Args:
            bound: Nodes whose steps belong to the function although they
                have no inputs.

        Returns:
            tuple: The host steps and the function steps, each in order.
        """
        host, function, on_host = [], [], set()
        nodes = {step: step.node for step in self.evaluations}
        transferred = {step.sources[0] for step in self.transfers}
        for step in self.steps:
            if nodes.get(step) in bound:
                function.append(step)
            elif _sourceless(step) and step.node.runs_in_step and transferred.isdisjoint(step.outputs):
                path = step.outputs[0][0] if step.outputs else ()
                function.append(dataclasses.replace(step, inputs=(path, NodeInputs(step.node))))
            elif _sourceless(step) or (
                NodeProperty.TRACEABLE not in step.properties
                and not isinstance(step, DerivativeStep)
                and all(source in on_host or isinstance(source[1], InputPort) for source in step.sources)
            ):
                host.append(step)
                on_host.update(step.outputs)
            else:
                function.append(step)
        return Plan(host), Plan(function, self.tracked)

    def untraceable(self) -> Node | None:
        """The first node that keeps the plan from running as one compiled
        function: a step that is not `TRACEABLE` (and does not run from its
        step inputs), or one of a second computing backend; None if there is
        none."""
        backends = set()
        for step in self.evaluations:
            if NodeProperty.TRACEABLE not in step.node.properties and step.inputs is None:
                return step.node
            if issubclass(step.node.backend, ComputingBackend):
                backends.add(step.node.backend)
                if len(backends) > 1:
                    return step.node
        return None

    def reads_from_outside(self) -> tuple[Place, ...]:
        """The places the steps read that none of them computes, in order
        of first reading (inputs of a function of the plan)."""
        return _read_from_outside(self.steps)

    def evaluate(
        self,
        given: Mapping[Place, Any],
        mode: EvaluationPhase,
        on_node_done: Callable[[Node, dict[Place, Any]], None] | None = None,
        compiled: bool = False,
        keep: Iterable[Place] | None = None,
        step: int | None = None,
        splits: Splits | None = None,
    ) -> dict[Place, Any]:
        """Run the steps on the given values.

        Args:
            given: Values of places known before the run, e.g. of the inputs
                of a graph or of the last run.
            mode: The evaluation phase every node is set to.
            on_node_done: Called with each owner and the values so far after
                the owner's last step; the steps then run one by one.
            compiled: Whether regions of traceable steps run as functions
                compiled by their backend.
            keep: In a compiled evaluation, the places whose values are
                returned besides those read by later steps; None returns all.
            step: The step of the run in its phase, set on every node
                during the run (:meth:`~qewton.graphs.nodes.Node.set_step`).
            splits: In a run over several ranks, what its nodes do with the
                divided samples: sources draw their part from keys of their
                rank, reductions combine across the ranks (see
                :class:`~qewton.graphs.splits.Splits`).

        Returns:
            dict: `given` and the value of every output of the steps; in a
                compiled evaluation with `keep`, without the outputs of
                compiled regions that are neither read later nor kept.

        Raises:
            ValueError: If the placements of the nodes do not allow the run
                (:meth:`check_placements`).
        """
        self.check_placements()
        for plan_step in self.evaluations:
            plan_step.node.set_step(step)
        try:
            self._splits = splits
            return self._evaluate(dict(given), mode, on_node_done, compiled, keep)
        finally:
            for plan_step in self.evaluations:
                plan_step.node.set_step(None)

    def _evaluate(self, values, mode, on_node_done, compiled, keep) -> dict[Place, Any]:
        for place in self.tracked.keys() & values.keys():
            values[place] = self.tracked[place].grad.track(values[place])
        if on_node_done is not None or not compiled:
            last_step = {step.owner: step for step in self.evaluations}
            finished = {step: owner for owner, step in last_step.items()}
            for step in self.steps:
                self._run(step, values, mode, replaying=False)
                if on_node_done is not None and step in finished:
                    on_node_done(finished[step], values)
            return values
        kept = None if keep is None else self._kept(keep)
        regions, read_after = self._layout()
        for region, after in zip(regions, read_after):
            if not region.compiled:
                for step in region.steps:
                    self._run(step, values, mode, replaying=False)
                continue
            returned = region.writes if kept is None else self._returned(region, after, kept)
            function = self._compiled_function(region, mode, returned)
            outputs = function([value_at(values, place) for place in region.reads])
            for place in region.writes:
                values.pop(place, None)  # no value of an earlier run stays
            values.update(zip(returned, outputs))
        return values

    def unkept(self, keep: Iterable[Place]) -> frozenset[Place]:
        """The places a compiled evaluation with `keep` returns no value for:
        outputs of compiled regions that are neither read later nor kept
        (in the regions of the last evaluation)."""
        kept = self._kept(keep)
        return frozenset(
            place
            for region, after in zip(*self._layout())
            if region.compiled
            for place in region.writes
            if place not in self._returned(region, after, kept)
        )

    def _layout(self) -> tuple[list[Region], list[frozenset[Place]]]:
        """The regions of the evaluation (with the steps combining across
        ranks apart) and for each the places the regions after it read."""
        apart = frozenset(step for step in self.evaluations if self._combination(step) is not None)
        if apart not in self._layouts:
            regions = _regions_of(self.steps, apart)
            self._layouts[apart] = (regions, _read_after(regions))
        return self._layouts[apart]

    def _combination(self, step: Step):
        """How the outputs of `step` combine across the ranks of the
        evaluation (:class:`~qewton.graphs.splits.Combining`); None if they
        do not."""
        if self._splits is None or not step.outputs:
            return None
        return self._splits.combining.get((step.outputs[0][0], step.node))

    def _kept(self, keep: Iterable[Place]) -> frozenset[Place]:
        """`keep` and the new values of states, which are assigned after a
        run."""
        return frozenset(keep) | frozenset(self.state_updates.values())

    @staticmethod
    def _returned(region: Region, read_after: frozenset[Place], kept: frozenset[Place]) -> tuple[Place, ...]:
        """The places compiled `region` returns: those read after it
        (`read_after`) and those `kept`."""
        needed = read_after | kept
        return tuple(place for place in region.writes if place in needed)

    def _compiled_function(
        self, region: Region, mode: EvaluationPhase, returned: tuple[Place, ...]
    ) -> Callable[[list], list]:
        """The region as a function from the values it reads to those it
        returns, compiled by its backend once per evaluation phase and
        returned places."""
        key = (region, mode, returned)
        if key not in self._compiled:

            def run(inputs: list) -> list:
                local = dict(zip(region.reads, inputs))
                for step in region.steps:
                    self._run(step, local, mode, replaying=False)
                return [local[place] for place in returned]

            self._compiled[key] = region.backend.compile(run, region.differentiated)
        return self._compiled[key]

    def replay(self, values: dict[Place, Any], mode: EvaluationPhase) -> dict[Place, Any]:
        """Run the steps again on `values` (changed in place) as a function of
        them: nothing is prepared for differentiation, and derivatives on the
        way differentiate their own functions."""
        for step in self.steps:
            self._run(step, values, mode, replaying=True)
        return values

    def _run(self, step: Step | Transfer, values: dict[Place, Any], mode: EvaluationPhase, replaying: bool) -> None:
        if isinstance(step, Transfer):
            with step.scoped():
                copy = step.copied(value_at(values, step.sources[0]))
            self._store(step.outputs[0], copy, values, replaying)
            return
        step.node.set_mode(mode)
        with step.scoped():
            if isinstance(step, DerivativeStep):
                result = _differentiate(step, values, mode, replaying)
            else:
                divided = self._splits is not None and step.outputs and (step.outputs[0][0], step.node) in self._splits.sources
                result = _call(step, values, divided)
        outputs = (result,) if len(step.outputs) == 1 else (result if step.outputs else ())
        combining = self._combination(step)
        if combining is not None and not replaying:
            backend = step.node.backend
            count = backend.math.shape(value_at(values, step.sources[combining.input]))[combining.axis]
            outputs = tuple(combining.combination.combine(value, backend, count) for value in outputs)
        for place, value in zip(step.outputs, outputs):
            self._store(place, value, values, replaying)

    def _store(self, place: Place, value: Any, values: dict[Place, Any], replaying: bool) -> None:
        """Put `value` at `place` of `values`, prepared for differentiation
        if it is differentiated with respect to."""
        if not replaying and place in self.tracked:
            value = self.tracked[place].grad.track(value)
        values[place] = value


def _call(step: Step, values: dict[Place, Any], divided: bool = False) -> Any:
    """The result of the node of `step`; a random node draws from its key
    (if the run has a key), with the rank folded in for a source providing
    its part of the samples (`divided`)."""
    inputs = [value_at(values, place) for place in step.sources]
    key = None if step.random is None else values.get(run_key_place(step.node.backend))
    if key is None:
        return _run_node(step, values, inputs)
    backend = step.node.backend
    key = backend.random.fold_in(key, step.random)
    if divided:
        key = backend.random.fold_in(key, backend.parallel.rank())
    with backend.random.keyed(key):
        return _run_node(step, values, inputs)


def _run_node(step: Step, values: dict[Place, Any], inputs: list) -> Any:
    """The node of `step` called on `inputs`, or from its step inputs."""
    if step.inputs is None:
        return step.node(*inputs)
    fixed, varying = values[step.inputs]
    return step.node.forward_in_step(fixed, varying)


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
    function = DifferentiatedFunction(u_of)
    result = node.differentiate(function, u, value_at(values, step.x), *others, differentiation=step.differentiation)
    if not replaying and function.u is not None and step.u != step.x and node.backend.grad.replays(step.differentiation):
        # the steps before computed u too: later steps read this one, so a
        # compiled step needs only one of them (a single path to differentiate)
        values[step.u] = function.u
    return result


def _regions_of(steps: tuple[Step, ...], apart: frozenset[Step] = frozenset()) -> list[Region]:
    """The regions of `steps`. Steps without inputs (e.g. of parameters)
    come first and are never compiled: their values change between runs
    without any input changing, so they are inputs of compiled regions,
    not constants of them. For the same reason the steps of GraphNodes
    running as one step with such nodes inside are not compiled. A
    compiled region computes on one device. The steps `apart` run
    uncompiled, each in a region of its own."""
    compilable = lambda step: _compilable(step) and step not in apart  # noqa: E731
    sourceless = [step for step in steps if _sourceless(step)]
    groups: list[list[Step]] = [sourceless] if sourceless else []
    for step in steps:
        if _sourceless(step):
            continue
        if (
            groups and step not in apart and groups[-1][0] not in apart
            and compilable(groups[-1][0]) == compilable(step)
            and not (compilable(step) and _on_different_devices(groups[-1], step))
        ):
            groups[-1].append(step)
        else:
            groups.append([step])
    differentiated = _differentiated_steps(steps)
    return [_region(tuple(group), differentiated, compilable) for group in groups]


def _on_different_devices(group: list[Step], step: Step) -> bool:
    """Whether `step` is known to compute on another device than `group`."""
    if step.placement is None:
        return False
    return any(other.placement not in (None, step.placement) for other in group)


def _read_after(regions: list[Region]) -> list[frozenset[Place]]:
    """For each of `regions`, the places the regions after it read."""
    read: set[Place] = set()
    read_after = []
    for region in reversed(regions):
        read_after.append(frozenset(read))
        read.update(region.reads)
    return read_after[::-1]


def _sourceless(step: Step | Transfer) -> bool:
    return not step.sources and not isinstance(step, DerivativeStep)


def _compilable(step: Step | Transfer) -> bool:
    return (
        NodeProperty.TRACEABLE in step.properties
        and not _sourceless(step)
        and not _holds_sourceless(step.node)
    )


def _holds_sourceless(node: Node) -> bool:
    """Whether `node` is a GraphNode running as one step with nodes without
    inputs inside (e.g. its parameters), at any depth."""
    from qewton.graphs.control_nodes.graph_node import GraphNode

    return isinstance(node, GraphNode) and not node.runs_inner_steps and _has_sourceless(node.inner_graph)


def _has_sourceless(graph) -> bool:
    """Whether `graph` has nodes without inputs, also inside its GraphNodes."""
    from qewton.graphs.control_nodes.graph_node import GraphNode

    return any(
        not inner.input_ports or isinstance(inner, GraphNode) and _has_sourceless(inner.inner_graph)
        for inner in graph.nodes
    )


def _differentiated_steps(steps: tuple[Step, ...]) -> set[Step]:
    """The steps whose values are differentiated with respect to
    values: derivative steps, the steps on their paths, the steps of nodes
    differentiating their inputs and the steps those inputs depend on."""
    found: set[Step] = set()
    producer = {place: step for step in steps for place in step.outputs}
    for step in steps:
        if isinstance(step, DerivativeStep):
            found.add(step)
            found.update(step.path.steps)
        elif NodeProperty.DIFFERENTIATES_INPUTS in step.properties:
            todo = [step]
            while todo:
                current = todo.pop()
                if current not in found:
                    found.add(current)
                    todo.extend(producer[s] for s in current.sources if s in producer)
    return found


def _region(steps: tuple[Step, ...], differentiated: set[Step], compilable: Callable[[Step], bool]) -> Region:
    # compiled: traceable steps with inputs, of one backend
    compiled = compilable(steps[0])
    if compiled:
        backends = {step.node.backend for step in steps if issubclass(step.node.backend, ComputingBackend)}
        compiled = len(backends) == 1
    return Region(
        steps,
        compiled,
        next(iter(backends)) if compiled else None,
        _read_from_outside(steps),
        tuple(place for step in steps for place in step.outputs),
        differentiated=any(step in differentiated for step in steps),
    )


def _read_from_outside(steps: tuple[Step, ...]) -> tuple[Place, ...]:
    """The places `steps` read that none of them computes, in order of
    first reading."""
    written = {place for step in steps for place in step.outputs}
    return tuple({place: None for step in steps for place in _places_read(step) if place not in written})


def _places_read(step: Step) -> list[Place]:
    """The places `step` reads, and for a derivative those its path reads
    when it is evaluated again."""
    places = list(step.sources)
    if step.inputs is not None:
        places.append(step.inputs)
    if step.random is not None:
        places.append(run_key_place(step.node.backend))
    if isinstance(step, DerivativeStep):
        places += [step.x, step.u]
        for path_step in step.path.steps:
            places += _places_read(path_step)
    return places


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
    differentiate their inputs themselves, are tracked. Where the
    placements of the nodes differ, transfers are inserted
    (:class:`~qewton.graphs.transfers.Placements`); placements that do not
    allow a run are no error here but of the run (`Plan.check_placements`),
    as a graph may be planned before it is placed.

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

    planned: list[Step | Transfer] = []
    placements = Placements()
    tracked: dict[Place, type] = {}
    latest: dict[Place, Place] = {}  # place of a StateNode -> its latest value
    names: dict[str, int] = {}  # place name of a random node -> how often it occurred
    for step in steps:
        step = _with_states(step, latest)
        step = _with_random_number(step, names)
        node = step.node
        if isinstance(node, DifferentialOperator):
            step = _derivative_step(step, Plan(planned), config_of)
            tracked[step.x] = node.backend
            # it computes where x lies, from the values at x and u themselves
            before, step, after = placements.placed(step, placements.of(step.x), (step.x, step.u))
        else:
            declared = step.sources
            before, step, after = placements.placed(step)
        planned += before
        if NodeProperty.DIFFERENTIATES_INPUTS in node.properties:
            _check_differentiates_values(node)
            tracked.update({place: node.backend for place in step.sources})
            step = _checked_copies(step, declared, Plan(planned))
        planned += [step, *after]
    return Plan(planned, tracked)


def _checked_copies(step: Step, declared: tuple[Place, ...], earlier: Plan) -> Step:
    """`step`, whose node differentiates its inputs with respect to each
    other, with a problem if it reads a copy of one of `declared` and another
    input depends on that one not through the copy alone: the derivative with
    respect to the copy would miss a part."""
    for place, copy in zip(declared, step.sources):
        if place == copy:
            continue
        for u in step.sources:
            if u != copy and earlier.between(place, u).steps and _place_read(earlier, place, u)[0] != copy:
                return dataclasses.replace(step, problem=(
                    f"{step.node.name} differentiates with respect to {place[1].name} of {place[1].node.name}, "
                    f"which lies on another device and is read there, too. Place the nodes between them alike."
                ))
    return step


def _place_read(earlier: Plan, x: Place, u: Place) -> tuple[Place, Plan]:
    """Where the value at `x` is read on the way to `u`, with the steps from
    there to `u`: at its copy on another device if everything on the way
    reads that one, else at `x` itself."""
    path = earlier.between(x, u)
    readers = [step for step in path.steps if x in step.sources]
    if len(readers) == 1 and isinstance(readers[0], Transfer):
        return _place_read(earlier, readers[0].outputs[0], u)
    return x, path


def _with_random_number(step: Step, names: dict[str, int]) -> Step:
    """`step` with the number of its random node: from the names of the
    GraphNodes around it and its own (the n-th node of the same name gets
    its own), so a graph built again gives its nodes the same numbers."""
    if NodeProperty.RANDOM not in step.node.properties:
        return step
    places = step.outputs or step.sources
    path = places[0][0] if places else ()
    name = "/".join([n.name for n in path] + [step.node.name])
    occurrence = names.get(name, 0)
    names[name] = occurrence + 1
    return dataclasses.replace(step, random=zlib.crc32(f"{name}#{occurrence}".encode()) & 0x7FFFFFFF)


def _with_states(step: Step, latest: dict[Place, Place]) -> Step:
    """`step` reading the latest value of every state it reads, with the
    states its outputs update (`latest` is updated)."""
    from qewton.algorithms.building_blocks.state import StateNode

    sources = tuple(latest.get(place, place) for place in step.sources)
    by_input = {port.name: place for port, place in zip(step.node.input_ports, step.sources)}
    states = []
    for port, place in zip(step.node.output_ports, step.outputs):
        name = port.updates
        if name is None:
            continue
        state_place = by_input.get(name)
        if state_place is None or not isinstance(state_place[1].node, StateNode):
            raise ValueError(
                f"{port.name} of {step.node.name} updates {name!r}, which must be connected "
                f"to a StateNode."
            )
        latest[state_place] = place
        states.append((place, state_place[1].node))
    if sources == step.sources and not states:
        return step
    return dataclasses.replace(step, sources=sources, states=tuple(states))


def _derivative_step(step: Step, earlier: Plan, config_of: Callable[[Place], Any]) -> DerivativeStep:
    node = step.node
    sources = dict(zip(node.input_ports, step.sources))
    x, u = sources[node.x_port], sources[node.u_port]
    _check_floating(node, config_of(x))
    x_components = _components(config_of(x))
    declared, (x, path) = x, _place_read(earlier, x, u)
    if not path.steps and u != x:
        raise ValueError(
            f"{node.name} differentiates {u[1].name} of {u[1].node.name}, which does not depend "
            f"on {declared[1].name} of {declared[1].node.name}; connect the value computed from it."
        )
    mode = node.resolved_mode(x_components, _components(config_of(u)))
    mode = _reverse_if_needed(node, path, mode)
    if node.backend.grad.replays(mode):
        fixed = [s.node.name for s in path.evaluations if NodeProperty.REPLAYABLE not in s.properties]
        if fixed:
            raise ValueError(
                f"{node.name} differentiates in {mode.name} mode, which evaluates the steps between "
                f"x and u again, but {fixed} cannot run again; use a mode that does not, or another backend."
            )
    read = tuple(x if place == declared else place for place in step.sources)
    return DerivativeStep(step.node, read, step.outputs, step.owner,
                          x=x, u=u, path=path, differentiation=mode)


def _reverse_if_needed(node: Node, path: Plan, mode: DifferentiationMode) -> DifferentiationMode:
    """`mode`, or its reverse counterpart in `AUTO` mode if a step on the
    path is `REVERSE_ONLY`.

    Raises:
        ValueError: If the node's own mode runs forwards through such a step.
    """
    reverse = (DifferentiationMode.REVERSE, DifferentiationMode.REVERSE_OVER_REVERSE)
    reverse_only = [s.node.name for s in path.evaluations if NodeProperty.REVERSE_ONLY in s.node.properties]
    if not reverse_only or mode in reverse:
        return mode
    if node.differentiation is DifferentiationMode.AUTO:
        return reverse[node.order - 1]
    raise ValueError(
        f"{node.name} differentiates in {mode.name} mode, but {reverse_only} have derivative rules "
        "for reverse mode only; use a reverse mode or AUTO."
    )


def _components(config: Any) -> int | None:
    """The number of feature components of a configuration, None if unknown."""
    features = None if config is None else config.feature_axes
    if features is None:
        return None
    sizes = [dim.size for dim in features.shape]
    return math.prod(sizes) if all(isinstance(size, int) for size in sizes) else None


def _check_floating(node: Node, config: Any) -> None:
    element_dtype = None if config is None else config.element_dtype
    if qd.is_not_floating(element_dtype):
        raise ValueError(f"{node.name} differentiates with respect to {element_dtype.__name__} values; "
                         "derivatives need floating values.")


def _check_differentiates_values(node: Node) -> None:
    if node.backend.grad.replays(DifferentiationMode.REVERSE):
        raise ValueError(
            f"{node.name} differentiates its inputs itself, which {node.backend.__name__} cannot do "
            "on values; express the derivatives with differential operators in the graph."
        )
