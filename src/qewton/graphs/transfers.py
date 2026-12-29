"""Where the values of a plan lie, and the transfers between devices."""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from qewton.backends.base import ComputingBackend
from qewton.backends.moving import on_device
from qewton.backends.profile import Component, Scope
from qewton.backends.selection import backend_of
from qewton.config.devices import DataParallel, Device
from qewton.graphs.node_properties import NodeProperty
from qewton.graphs.nodes import Node, OutputPort

if TYPE_CHECKING:
    from qewton.graphs.plan import Place, Step


@dataclass(frozen=True)
class Transferred:
    """The value of `port` on `device`, to which it is transferred:
    `(path, Transferred(port, device))` is a place of the plan's values."""

    port: OutputPort
    device: Device


@dataclass(frozen=True, eq=False)
class Transfer:
    """A step of a plan that copies a value to another device, where all
    steps computing there read it. It belongs to no node: the plan inserts it
    where the placements of nodes differ (:class:`Placements`).

    Attributes:
        sources: The place of the value, alone in a tuple as in a
            :class:`~qewton.graphs.plan.Step`.
        outputs: The place of the copy (:class:`Transferred`), alone in a
            tuple.
        origin: The device the value lies on.
        placement: The device it is copied to.
        readers: The input ports that read the copy, as places; for the new
            value of a state, the port of its StateNode.
    """

    sources: tuple[Place]
    outputs: tuple[Place]
    origin: Device
    placement: Device
    readers: list[Place] = field(default_factory=list)
    scope: Scope = field(init=False, repr=False)

    # As a step without a node: it draws nothing, updates no state, and can
    # be evaluated again, but not inside a function compiled for one device.
    properties = frozenset({NodeProperty.REPLAYABLE})
    states = ()
    random = None
    inputs = None
    problem = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "scope", Scope(Component.TRANSFER, self.port.node.scope_label))

    @property
    def port(self) -> OutputPort:
        """The port whose value is copied."""
        port = self.sources[0][1]
        return port.port if isinstance(port, Transferred) else port

    def __str__(self) -> str:
        read_by = ", ".join(map(_name, self.readers))
        return f"{_name((self.sources[0][0], self.port))} → {read_by}: {self.origin} → {self.placement}"

    def scoped(self) -> contextlib.AbstractContextManager:
        """The context the step runs in, as
        :meth:`~qewton.graphs.plan.Step.scoped`."""
        backend = self.port.node.backend
        if issubclass(backend, ComputingBackend):
            return backend.profile.scope(self.scope)
        return contextlib.nullcontext()

    def copied(self, value: Any) -> Any:
        """`value` on the device of the transfer. A tensor is copied
        differentiably; another object holding tensors (e.g. a mesh) as a
        copy of its own, the original staying where it is."""
        if isinstance(value, (list, tuple)):
            return type(value)(self.copied(item) for item in value)
        backend = backend_of(value)
        if backend is not None:
            return backend.to(value, self.placement)
        return None if value is None else on_device(value, self.placement)


class Placements:
    """Where the values of the steps planned so far lie.

    A node computes on its placement and expects its inputs there; a node
    never placed computes where its inputs lie. Where the two ends of an
    edge differ, the value is transferred, once per device. Where a value
    lies that no step computes (e.g. an input from outside) or that a node
    never placed makes without inputs is not known; it is read as it is.
    """

    def __init__(self) -> None:
        self._of: dict[Place, Device | DataParallel] = {}
        self._copies: dict[tuple[Place, Device], Transfer] = {}
        self._made_at: dict[Place, Transfer] = {}

    def of(self, place: Place) -> Device | DataParallel | None:
        """The placement of the value at `place`; None if not known."""
        return self._of.get(place)

    def placed(
        self, step: Step, at: Device | DataParallel | None = None, read_in_place: Iterable[Place] = ()
    ) -> tuple[list[Transfer], Step, list[Transfer]]:
        """`step` with its placement, reading its inputs there, and the
        transfers before it (of its inputs) and after it (of new values of
        states to the device of their StateNode).

        Args:
            step: The step.
            at: Where it computes; None is the placement of its node.
            read_in_place: Sources it reads where they are.
        """
        computes_on = at or placement_of(step.node)
        elsewhere = [place for place in step.sources if place not in read_in_place and self.of(place) is not None]
        if computes_on is None:
            found = {self.of(place): place for place in elsewhere}
            if len(found) > 1:
                where = ", ".join(f"{_name(place)} on {placement}" for placement, place in found.items())
                problem = (
                    f"{step.node.name} is not placed and its inputs lie on different devices ({where}). "
                    "Say where it computes with its `to`, or place the whole graph with `Graph.to`."
                )
                return [], dataclasses.replace(step, problem=problem), []
            computes_on = next(iter(found), None)
        before: list[Transfer] = []
        sources = {place: place for place in step.sources}
        problem = None
        for place in elsewhere:
            origin = self.of(place)
            if origin == computes_on:
                continue
            if origin.world > 1 or computes_on.world > 1:
                problem = _over_ranks(_name(place), origin, step.node.name, computes_on)
                continue
            sources[place] = self._copy(place, computes_on, before)
        for output in step.outputs:
            if computes_on is not None:
                self._of[output] = computes_on
        after: list[Transfer] = []
        states = []
        for place, state in step.states:
            target = placement_of(state)
            if computes_on is not None and target is not None and target != computes_on:
                if target.world > 1 or computes_on.world > 1:
                    problem = _over_ranks(_name(place), computes_on, state.name, target)
                else:
                    place = self._copy(place, target, after)
                    self._made_at[place].readers.append(((), state.output_ports[0]))
            states.append((place, state))
        path = step.outputs[0][0] if step.outputs else ()
        for port, place in zip(step.node.input_ports, (sources[place] for place in step.sources)):
            if place in self._made_at:
                self._made_at[place].readers.append((path, port))
        step = dataclasses.replace(
            step, sources=tuple(sources[place] for place in step.sources), states=tuple(states),
            placement=computes_on, problem=problem,
        )
        return before, step, after

    def _copy(self, place: Place, device: Device, transfers: list[Transfer]) -> Place:
        """The place of the copy of the value at `place` on `device`; adds
        its transfer to `transfers` if it is the first to read it there."""
        if (place, device) not in self._copies:
            path, port = place
            copy = (path, Transferred(port, device))
            transfer = Transfer((place,), (copy,), self._of[place], device)
            self._copies[place, device] = self._made_at[copy] = transfer
            self._of[copy] = device
            transfers.append(transfer)
        return self._copies[place, device].outputs[0]


def placement_of(node: Node) -> Device | DataParallel | None:
    """The placement of `node`; over one rank, the device of the rank."""
    placement = node.placement
    return placement if placement is None or placement.world > 1 else placement.local_device


def _name(place: Place) -> str:
    path, port = place
    return "/".join([*(node.name for node in path), port.node.name, port.name])


def _over_ranks(value: str, origin, reader: str, target) -> str:
    return (
        f"{value} lies on {origin}, but {reader} computes on {target}: values are transferred between "
        "single devices only, not from or to a placement over several ranks. Place both alike."
    )
