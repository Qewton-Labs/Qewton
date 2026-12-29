"""Where the values of a plan lie, and the transfers between devices and backends."""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from qewton.backends.base import Backend, ComputingBackend, DeepLearningBackend
from qewton.backends.moving import converted, on_device
from qewton.backends.profile import Component, Scope
from qewton.backends.selection import backend_of
from qewton.config.devices import DataParallel, Device, cpu
from qewton.graphs.node_properties import NodeProperty
from qewton.graphs.nodes import Node, OutputPort

if TYPE_CHECKING:
    from qewton.graphs.plan import Place, Step


@dataclass(frozen=True)
class Transferred:
    """The value of `port` on `device` as a value of `backend`, to which it
    is transferred: `(path, Transferred(port, device, backend))` is a place of
    the plan's values. A `device` of None is that of the values it is
    computed from, which is not known."""

    port: OutputPort
    device: Device | None
    backend: type[Backend]


def port_place(place: Place) -> Place:
    """The place of the port whose value is at `place`, also of a value
    transferred."""
    path, port = place
    return path, port.port if isinstance(port, Transferred) else port


@dataclass(frozen=True, eq=False)
class CalledFrom:
    """Where a step on the host (e.g. a node of the NumPy backend) is called
    from: it reads values computed by a deep learning backend, which
    differentiates through it.

    Attributes:
        backend: That backend.
        placement: Where its values lie that the step reads first; its
            results are given there.
        sources: For each input port of the step, the place whose value
            stands for the array in the backend: the value the array is
            converted from; for a result of another such step, its value in
            the backend; the place of the array itself if it depends on no
            value of the backend.
        config_of: The matched data configuration of a place (or None).
    """

    backend: type[DeepLearningBackend]
    placement: Device | DataParallel | None
    sources: tuple[Place, ...]
    config_of: Callable[[Place], Any]

    @property
    def device(self) -> Device | None:
        """The device of its placement in this process."""
        return None if self.placement is None else self.placement.local_device

    def in_backend(self, place: Place) -> Place:
        """The place in the backend of a result of the step at `place`."""
        path, port = place
        return path, Transferred(port, self.device, self.backend)


@dataclass(frozen=True, eq=False)
class Transfer:
    """A step of a plan that copies a value to another device, converts it to
    another backend, or both; all steps computing there read the result. It
    belongs to no node: the plan inserts it where the placements or the
    backends of nodes differ (:class:`Placements`).

    Attributes:
        sources: The place of the value, alone in a tuple as in a
            :class:`~qewton.graphs.plan.Step`.
        outputs: The place of the copy (:class:`Transferred`), alone in a
            tuple.
        origin: The device the value lies on; None if not known.
        placement: The device it is copied to; None is where it lies.
        origin_backend: The backend of the value.
        backend: The backend of the copy.
        readers: The input ports that read the copy, as places; for the new
            value of a state, the port of its StateNode.
    """

    sources: tuple[Place]
    outputs: tuple[Place]
    origin: Device | None
    placement: Device | None
    origin_backend: type[Backend]
    backend: type[Backend]
    readers: list[Place] = field(default_factory=list)
    scope: Scope = field(init=False, repr=False)

    # As a step without a node: it draws nothing, updates no state, and can
    # be evaluated again, but not inside a function compiled for one device.
    properties = frozenset({NodeProperty.REPLAYABLE})
    states = ()
    random = None
    inputs = None
    problem = None
    called_from = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "scope", Scope(Component.TRANSFER, self.port.node.scope_label))

    @property
    def port(self) -> OutputPort:
        """The port whose value is copied."""
        return port_place(self.sources[0])[1]

    @property
    def converts(self) -> bool:
        """Whether it changes the backend of the value."""
        return self.origin_backend is not self.backend

    def __str__(self) -> str:
        read_by = ", ".join(map(_name, self.readers))
        ends = [(self.origin_backend, self.origin), (self.backend, self.placement)]
        origin, target = (_end(backend if self.converts else None, device) for backend, device in ends)
        return f"{_name(port_place(self.sources[0]))} → {read_by}: {origin} → {target}"

    def scoped(self) -> contextlib.AbstractContextManager:
        """The context the step runs in, as
        :meth:`~qewton.graphs.plan.Step.scoped`: in the profiler of the
        backend that computes on GPUs, if one does."""
        backend = self.backend if self.origin_backend.on_host else self.origin_backend
        if issubclass(backend, ComputingBackend):
            return backend.profile.scope(self.scope)
        return contextlib.nullcontext()

    def copied(self, value: Any) -> Any:
        """`value` on the device and in the backend of the transfer. A tensor
        is copied differentiably, but not into another backend; another
        object holding tensors (e.g. a mesh) as a copy of its own, the
        original staying where it is."""
        if isinstance(value, (list, tuple)):
            return type(value)(self.copied(item) for item in value)
        backend = backend_of(value)
        if backend is not None:
            if self.converts:
                return converted(backend.constant(value), self.backend, self.placement or backend.device_of(value))
            return value if self.placement is None else backend.to(value, self.placement)
        if value is None or self.placement is None and not self.converts:
            return value
        return on_device(value, self.placement, self.backend if self.converts else None)


class Placements:
    """Where the values of the steps planned so far lie, and in which backend.

    A node computes on its placement, in its backend, and expects its inputs
    there; a node never placed computes where its inputs lie, one without
    inputs (e.g. a parameter) or of a backend computing on the host only
    (NumPy) on the CPU. Where the two ends of an edge differ, the value is
    transferred, once per device and backend. Where a value lies that no step
    computes (e.g. an input from outside) is not known; it is read as it is.

    A step on the host that depends on values of one deep learning backend is
    called from it (:class:`CalledFrom`), so that gradients pass through it.

    Args:
        config_of: The matched data configuration of a place (or None).
    """

    def __init__(self, config_of: Callable[[Place], Any] = lambda place: None) -> None:
        self._config_of = config_of
        self._of: dict[Place, Device | DataParallel] = {}
        self._backends: dict[Place, type[Backend]] = {}
        self._called: dict[Place, CalledFrom] = {}
        self._made_at: dict[Place, Transfer] = {}

    def of(self, place: Place) -> Device | DataParallel | None:
        """The placement of the value at `place`; None if not known."""
        return self._of.get(place)

    def backend_of(self, place: Place) -> type[Backend] | None:
        """The backend of the value at `place`: that of the step that makes
        it; of a value no step makes, that of the node it is given to. None
        if neither says."""
        if place in self._backends:
            return self._backends[place]
        backend = port_place(place)[1].node.backend
        return None if backend is Backend else backend

    def _foreign(self, place: Place, backend: type[Backend]) -> bool:
        """Whether the value at `place` is of another backend than `backend`."""
        return backend is not Backend and self.backend_of(place) not in (None, backend)

    def read_in(self, place: Place, backend: type[Backend]) -> tuple[list[Transfer], Place]:
        """Where a step of `backend` reads the value at `place`, wherever it
        lies, and the transfers that takes."""
        transfers: list[Transfer] = []
        if self._foreign(place, backend):
            called = self._called.get(place)
            here = called.placement if called is not None and called.backend is backend else self.of(place)
            place = self._copy(place, here, backend, transfers)
        return transfers, place

    def given_to(self, port: OutputPort, place: Place) -> tuple[list[Transfer], Place]:
        """As :meth:`read_in`, for `port` outside the graph that carries the
        value at `place`."""
        transfers, place = self.read_in(place, port.node.backend)
        for transfer in transfers:
            transfer.readers.append(((), port))
        return transfers, place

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
        backend = step.node.backend
        read = [place for place in step.sources if place not in read_in_place]
        computes_on = at or placement_of(step.node)
        if computes_on is None:
            found = self._where_inputs_lie(read, backend)
            if len(found) > 1:
                where = ", ".join(f"{_name(place)} on {placement}" for placement, place in found.items())
                problem = (
                    f"{step.node.name} is not placed and its inputs lie on different devices ({where}). "
                    "Say where it computes with its `to`, or place the whole graph with `Graph.to`."
                )
                return [], dataclasses.replace(step, problem=problem), []
            computes_on = next(iter(found), None if step.sources else cpu)
        called = self._called_from(step)
        before: list[Transfer] = []
        sources = {place: place for place in step.sources}
        problem = None
        for place in read:
            origin, foreign = self.of(place), self._foreign(place, backend)
            if not foreign and origin in (None, computes_on):
                continue
            if _over_several(origin, computes_on):
                problem = _over_ranks(_name(place), origin, step.node.name, computes_on)
                continue
            sources[place] = self._copy(place, computes_on, backend, before)
        own = backend if backend is not Backend else self._common_backend(step.sources)
        for output in step.outputs:
            if computes_on is not None:
                self._of[output] = computes_on
            if own is not None:
                self._backends[output] = own
            if called is not None:
                self._called[output] = called
        after: list[Transfer] = []
        states = []
        for place, state in step.states:
            target = placement_of(state)
            foreign = self._foreign(place, state.backend)
            if foreign or computes_on is not None and target is not None and target != computes_on:
                if _over_several(computes_on, target):
                    problem = _over_ranks(_name(place), computes_on, state.name, target)
                else:
                    place = self._copy(place, target, state.backend, after)
                    self._made_at[place].readers.append(((), state.output_ports[0]))
            states.append((place, state))
        path = step.outputs[0][0] if step.outputs else ()
        for port, place in zip(step.node.input_ports, (sources[place] for place in step.sources)):
            while place in self._made_at:  # also what it was copied from
                self._made_at[place].readers.append((path, port))
                place = self._made_at[place].sources[0]
        step = dataclasses.replace(
            step, sources=tuple(sources[place] for place in step.sources), states=tuple(states),
            placement=computes_on, problem=problem, called_from=called,
        )
        return before, step, after

    def _where_inputs_lie(self, places: list[Place], backend: type[Backend]) -> dict[Device | DataParallel, Place]:
        """The placements a node of `backend` never placed may compute on,
        each with an input that lies there: those of its inputs. A result of
        the host counts only if there is no other, as lying where it was
        called from."""
        known = {self.of(place): place for place in places if self.of(place) is not None}
        if backend.on_host:
            ranks = {placement: place for placement, place in known.items() if placement.world > 1}
            return ranks or {cpu: None}
        found = {self.of(p): p for p in places if self.of(p) is not None and not self._foreign(p, backend)}
        if found:
            return found
        for place in places:
            called = self._called.get(place)
            if called is not None and called.backend is backend:
                return {} if called.placement is None else {called.placement: place}
        return known

    def _common_backend(self, places: Iterable[Place]) -> type[Backend] | None:
        backends = {self.backend_of(place) for place in places} - {None}
        return backends.pop() if len(backends) == 1 else None

    def _called_from(self, step: Step) -> CalledFrom | None:
        """What `step` is called from: the one deep learning backend its
        inputs depend on. None for a step not on the host, one without such an
        input or with several, one that draws random numbers and one that
        updates states: it computes on its own, and no gradient passes."""
        if not step.node.backend.on_host or step.random is not None or step.states:
            return None
        found: dict[Place, tuple] = {}
        for place in step.sources:
            backend, called = self.backend_of(place), self._called.get(place)
            if called is not None:
                found[place] = (called.backend, called.placement, called.in_backend(place))
            elif backend is not None and issubclass(backend, DeepLearningBackend):
                found[place] = (backend, self.of(place), place)
        if len({backend for backend, _, _ in found.values()}) != 1:
            return None
        backend, placement, _ = next(iter(found.values()))
        sources = tuple(found[place][2] if place in found else place for place in step.sources)
        return CalledFrom(backend, placement, sources, self._config_of)

    def _copy(
        self, place: Place, placement: Device | DataParallel | None, backend: type[Backend], transfers: list[Transfer]
    ) -> Place:
        """The place of the copy of the value at `place` in `backend` where
        `placement` computes; adds its transfer to `transfers` if it is the
        first to read it there. A result of the host is given to the backend
        it was called from where that backend's values lie, and copied on
        from there."""
        own = self.backend_of(place) or backend
        if backend is Backend:
            backend = own
        called = self._called.get(place)
        if called is not None and called.backend is backend:
            if placement is None:
                placement = called.placement
            if _device_in(placement, backend) != called.device:
                place = self._copied(place, called.placement, backend, own, transfers)
                own = backend
        return self._copied(place, placement, backend, own, transfers)

    def _copied(self, place: Place, placement, backend: type[Backend], own: type[Backend], transfers) -> Place:
        path, port = port_place(place)
        copy = (path, Transferred(port, _device_in(placement, backend), backend))
        if copy != place and copy not in self._made_at:
            transfer = Transfer((place,), (copy,), _device_in(self.of(place), own), copy[1].device, own, backend)
            self._made_at[copy] = transfer
            self._backends[copy] = backend
            if placement is not None:
                self._of[copy] = placement
            transfers.append(transfer)
        return copy


def placement_of(node: Node) -> Device | DataParallel | None:
    """The placement of `node`; over one rank, the device of the rank. A node
    of a backend computing on the host only is on the CPU."""
    placement = node.placement
    if placement is None or placement.world > 1:
        return placement
    return node.device


def _device_in(placement: Device | DataParallel | None, backend: type[Backend]) -> Device | None:
    """The device of this process on which values of `backend` lie where
    `placement` computes."""
    if backend.on_host:
        return cpu
    return None if placement is None else placement.local_device


def _over_several(first, second) -> bool:
    """Whether a value would be transferred from or to a placement over
    several ranks that is not the other end's."""
    return first is not None and second is not None and first != second and (first.world > 1 or second.world > 1)


def _name(place: Place) -> str:
    path, port = port_place(place)
    return "/".join([*(node.name for node in path), port.node.name, port.name])


def _end(backend: type[Backend] | None, device: Device | None) -> str:
    """An end of a transfer as text; its backend if that changes."""
    parts = [] if backend is None else [backend.__name__.removesuffix("Backend").lower()]
    return " · ".join([*parts, *([] if device is None else [str(device)])])


def _over_ranks(value: str, origin, reader: str, target) -> str:
    return (
        f"{value} lies on {origin}, but {reader} computes on {target}: values are transferred between "
        "single devices only, not from or to a placement over several ranks. Place both alike."
    )
