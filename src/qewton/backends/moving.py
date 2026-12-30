"""Moving objects to another device or backend (`Node.to`, `Graph.to`,
`Geometry.to`, `ArrayLikeDataSet.to`).

A class marks the attributes that hold its data with `BackendData`, where
it declares their types::

    class StateNode(Node[TensorType]):
        initial_value: BackendData[TensorType]
        _value: BackendData[TensorType]

A move converts exactly these attributes; subclasses inherit the marks.
An attribute may hold a tensor, lists, tuples, dicts and sets of them,
or an object that moves itself: one with a `to` method (a node, a graph,
a geometry, a data set) or with marked attributes of its own. Each object
moves once per move, also when several others hold it, and each tensor
too: a tensor held in two places stays one tensor. A data set shared by
two data loaders moves to another backend with the first, and the second
no longer matches it (`DataConfigMismatchError` when its graph matches
again). A class whose data cannot be marked so extends its move
(`Node._moved_with`).

A move to another device keeps every object in its backend. A move to
another backend keeps every tensor on its device unless a device is
given. Data of a backend that computes on the host only (NumPy) stays on the
CPU whatever the device of the move. A tensor moved to another backend shares the memory of the old one
where the target can compute on its device and the old one is dense
(DLPack, without a copy; e.g. from torch to JAX on the same GPU): a
change of the old tensor in place, e.g. one still held outside the moved
objects, changes the moved one. A parameter is copied (`ParameterNode`),
as optimizers write it in place. Otherwise the data goes through the
host.

Afterwards no tensor may be left behind in the moved objects: one of the
old backend, or one not on the device of the move, in an attribute not
marked raises, naming where, so a mark cannot be forgotten silently.

Every move to another backend counts (`moves`): a graph matches its
configurations again when such moves happened since it matched last, so
the nodes moved show in every graph they are part of.

Each class also reads its marks for the memory its data takes
(`memory_of`).
"""

from __future__ import annotations

import copy
import functools
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import Annotated, Any, get_args, get_origin

from qewton.backends.base import Backend
from qewton.backends.selection import backend_of
from qewton.config.devices import DataParallel, Device, device_named

_moves = 0
_placings = 0
_current: ContextVar[Move | None] = ContextVar("move", default=None)

#: Values a move passes unchanged without looking into them.
_ATOMIC = (type(None), bool, int, float, complex, str, bytes, type, Enum, Device)


class _Moves:
    """The mark of `BackendData` in an `Annotated` type."""

    def __repr__(self) -> str:
        return "BackendData"


_MARK = _Moves()


class BackendData:
    """`BackendData[T]` marks an attribute of type `T` as data of the
    object, held in its backend and on its device, which moves with it
    (see the module). For type checkers it is `T`."""

    def __class_getitem__(cls, item: Any) -> Any:
        return Annotated[item, _MARK]


_MARKED_STRING = re.compile(r"^\s*(?:[\w]+\.)*BackendData\[")


def _is_marked(annotation: Any) -> bool:
    if isinstance(annotation, str):  # postponed (`from __future__ import annotations`)
        return bool(_MARKED_STRING.match(annotation))
    forward = getattr(annotation, "__forward_arg__", None)
    if isinstance(forward, str):
        return bool(_MARKED_STRING.match(forward))
    return get_origin(annotation) is Annotated and any(m is _MARK for m in get_args(annotation)[1:])


def _own_annotations(cls: type) -> dict[str, Any]:
    """The annotations of `cls` itself, unevaluated where they cannot be
    evaluated."""
    try:
        import annotationlib  # Python 3.14
    except ImportError:
        annotations = cls.__dict__.get("__annotations__", {})
        return dict(annotations) if isinstance(annotations, dict) else {}  # e.g. functions
    return annotationlib.get_annotations(cls, format=annotationlib.Format.FORWARDREF)


@functools.cache
def backend_data_of(cls: type) -> tuple[str, ...]:
    """The attributes `cls` and its base classes mark with `BackendData`."""
    names: list[str] = []
    for klass in reversed(cls.__mro__):
        for name, annotation in _own_annotations(klass).items():
            if _is_marked(annotation) and name not in names:
                names.append(name)
    return tuple(names)


def moves() -> int:
    """How many moves to another backend happened in this process, e.g.
    for a graph to tell whether its matching is still valid."""
    return _moves


def placings() -> int:
    """How many nodes were given another placement in this process, e.g.
    for a graph to tell whether its transfers are still valid."""
    return _placings


def count_placing() -> None:
    """Count a node given another placement (`Node.to`)."""
    global _placings
    _placings += 1


def _moves_itself(value: Any) -> bool:
    """Whether `value` is an object that moves itself (`to`), not a tensor."""
    return not isinstance(value, type) and callable(getattr(value, "to", None))


def _own_backend(obj: Any) -> type[Backend] | None:
    """The concrete backend `obj` computes with, if it has one."""
    own = obj.__dict__.get("backend")
    if isinstance(own, type) and issubclass(own, Backend) and own is not Backend:
        return own
    return None


@contextmanager
def moving(
    obj: Any, placement: Device | DataParallel | str | None, backend: type[Backend] | None
) -> Iterator[Move | None]:
    """The move of `obj` to `placement` (a device, its name, see
    :func:`~qewton.config.devices.device_named`, or a placement over several
    ranks, whose data lies on the device of this rank) and `backend` (None
    keeps each), within
    the move in progress or one started here. Yields the move while `obj`
    moves, after its marked attributes moved and before its `backend`
    becomes the new one, for what the class moves beyond its marks; None
    if `obj` moved in this move already. Each `to` enters it, so a move
    started by one object carries on through the objects it reaches. When
    the outermost one ends, no tensor may be left behind (see the module).

    Raises:
        ValueError: If a move to another backend or device is in
            progress, or a tensor is left behind.
    """
    global _moves
    if isinstance(placement, str):
        placement = device_named(placement)
    current = _current.get()
    if current is not None:
        if backend is not current.target or (placement is not None and placement != current.placement):
            raise ValueError(
                f"A move to {current} is in progress; an object it reaches cannot "
                f"move to another backend or device."
            )
        with current.devices_kept(placement is None and current.placement is not None):
            with current.moving(obj) as moved:
                yield moved
        return
    move = Move(placement, backend, obj)
    token = _current.set(move)
    try:
        with move.moving(obj) as moved:
            yield moved
        move.check_nothing_left()
    finally:
        _current.reset(token)
        if backend is not None:  # also after a failed move: what moved shows in every graph
            _moves += 1


class Move:
    """One move to `placement` and `target` (see the module), started by
    `root`: the objects moved so far, each with the backend it moved from."""

    def __init__(self, placement: Device | DataParallel | None, target: type[Backend] | None, root: Any):
        self.placement = placement
        self.target = target
        self.root = root
        self._moved: dict[int, tuple[Any, type[Backend] | None]] = {}
        self._tensors: dict[int, tuple[Any, Any]] = {}
        self._checked_devices: set = set()
        self._available: list[Device] | None = None

    @property
    def device(self) -> Device | None:
        """The device data moves to in this process; None keeps each."""
        return None if self.placement is None else self.placement.local_device

    def __str__(self) -> str:
        parts = [] if self.placement is None else [str(self.placement)]
        if self.target is not None:
            parts.append(self.target.__name__)
        return " and ".join(parts)

    @contextmanager
    def devices_kept(self, keep: bool = True) -> Iterator[None]:
        """Within it, the objects reached keep their devices (e.g. the data
        sets of a data loader, which gives its batches to its device)."""
        placement = self.placement
        if keep:
            self.placement = None
        try:
            yield
        finally:
            self.placement = placement

    @contextmanager
    def moving(self, obj: Any) -> Iterator[Move | None]:
        """Move `obj` (see :func:`moving`)."""
        source = _own_backend(obj)
        if id(obj) in self._moved:
            yield None
            return
        self._moved[id(obj)] = (obj, source)
        self.marked(obj, source)
        yield self
        if source is not None and self.target is not None:
            obj.backend = self.target

    def source_of(self, obj: Any) -> type[Backend] | None:
        """The backend `obj` moves from in this move (None for an object
        without a concrete backend, e.g. a GraphNode)."""
        return self._moved[id(obj)][1]

    def stays_on_host(self, source: type[Backend] | None) -> bool:
        """Whether data of `source` stays on the CPU in this move, as its
        backend computes there only and it keeps that backend."""
        return source is not None and source.on_host and not self.changes_backend(source)

    def changes_backend(self, source: type[Backend] | None) -> bool:
        """Whether this move takes data of `source` to another backend."""
        return self.target is not None and source is not None and self.target is not source

    def marked(self, obj: Any, source: type[Backend] | None) -> None:
        """Move the attributes `obj` marks with `BackendData` (see
        :meth:`value`)."""
        for name in backend_data_of(type(obj)):
            if name in obj.__dict__:
                value = obj.__dict__[name]
                moved = self.value(value, source)
                if moved is not value:
                    obj.__dict__[name] = moved

    def value(self, value: Any, source: type[Backend] | None) -> Any:
        """`value` moved: a tensor of `source` moved to the device and
        backend of the move, the lists, tuples, dicts and sets in it rebuilt
        with their items moved, objects that move themselves moved in place
        (see the module). Anything else is returned as it is."""
        if isinstance(value, _ATOMIC):
            return value
        owner = backend_of(value)
        if owner is not None:
            return self.tensor(value) if owner is source else value
        if _moves_itself(value):
            value.to(self.placement, self.target)
            return value
        if isinstance(value, (list, tuple, set, frozenset)):
            items = [self.value(item, source) for item in value]
            if all(new is old for new, old in zip(items, value)):
                return value
            if isinstance(value, tuple) and hasattr(value, "_fields"):  # a named tuple
                return type(value)(*items)
            return type(value)(items)
        if isinstance(value, dict):
            moved = {key: self.value(item, source) for key, item in value.items()}
            if all(moved[key] is item for key, item in value.items()):
                return value
            return moved if type(value) is dict else type(value)(moved)
        if backend_data_of(type(value)):
            with self.moving(value):
                pass
        return value

    @property
    def moved_any(self) -> bool:
        """Whether a tensor reached so far was moved, not only found where
        it should be."""
        return any(moved is not value for value, moved in self._tensors.values())

    def moved_as(self, tensor: Any) -> Any:
        """The tensor `tensor` moved to in this move, or None if it has not
        moved (e.g. to tell whether a parameter moved as an initial value)."""
        entry = self._tensors.get(id(tensor))
        return None if entry is None else entry[1]

    def tensor(self, value: Any) -> Any:
        """The tensor `value` moved, with its dtype, to the device of the
        move or else its own, and to the backend of the move or else its
        own; the same moved tensor for the same tensor.

        Where the target backend computes on the device of `value`, it
        takes the memory of `value` (DLPack), without a copy; else the data
        goes through the host."""
        if id(value) in self._tensors:
            return self._tensors[id(value)][1]
        source = backend_of(value)
        target = self.target if self.target is not None else source
        here = source.device_of(value)
        device = self.device if self.device is not None else here
        if self.stays_on_host(source):
            device = here
        if target is source:
            moved = value if device == here else source.to(value, device)
        else:
            self._check_device(device)
            moved = converted(value, target, device, self._target_devices())
        self._tensors[id(value)] = (value, moved)
        return moved

    def _target_devices(self) -> list[Device]:
        if self._available is None:
            self._available = self.target.available_devices()
        return self._available

    def _check_device(self, device: Device | str) -> None:
        """Raise if the target cannot compute on `device` (a name of the
        library, e.g. ``"cuda:0"``, is left to the library)."""
        if not isinstance(device, Device) or device in self._checked_devices:
            return
        available = self._target_devices()
        if device not in available:
            raise ValueError(
                f"{self.target.__name__} cannot compute on {device}; it has "
                f"{', '.join(str(d) for d in available)}. Give `device` to move to one of them."
            )
        self._checked_devices.add(device)

    def _left_behind(self, tensor: Any, source: type[Backend]) -> bool:
        if self.changes_backend(source):
            return True
        if self.stays_on_host(source):
            return False
        return isinstance(self.device, Device) and source.device_of(tensor) != self.device

    def check_nothing_left(self) -> None:
        """Raise if a moved object still holds a tensor of the backend it
        moved from, or one not on the device of the move (see the module)."""
        left = []
        for obj, source in self._moved.values():
            if source is None:
                continue
            for path in _tensors_of(obj, source, lambda tensor, s=source: self._left_behind(tensor, s)):
                left.append(f"{_label(obj)}.{path}")
        if left:
            raise ValueError(
                f"Tensors are left behind after the move to {self}: {', '.join(left)}. Mark "
                "the attributes holding them with BackendData, or extend the move of their class."
            )


def converted(value: Any, target: type[Backend], device: Device | str, available: list[Device] | None = None) -> Any:
    """The tensor `value` as one of the backend `target` on `device`, with
    its dtype. Where `target` computes on the device of `value`, it takes
    the memory of `value` (DLPack), without a copy; else the data goes
    through the host.

    Args:
        value: A tensor of another backend.
        target: The backend to convert it to.
        device: The device of the result.
        available: The devices of `target`, if they are known already.
    """
    source = backend_of(value)
    if source.device_of(value) not in (target.available_devices() if available is None else available):
        return target.build_tensor(source.to_numpy(value), source.dtype_of(value), device)
    moved = target.from_exchanged(source.exchanged(value))
    # memory may lie elsewhere than its library says (TensorFlow's int32)
    if not isinstance(device, Device) or target.device_of(moved) != device:
        moved = target.to(moved, device)
    return moved


def on_device(obj: Any, device: Device | None, backend: type[Backend] | None = None) -> Any:
    """`obj`, an object holding tensors (e.g. a mesh), on `device` and in
    `backend` (None keeps each): itself if its data lies there, else a copy
    moved there; `obj` stays where it is."""
    copied = copy.deepcopy(obj)
    move = Move(device, backend, copied)
    token = _current.set(move)
    try:
        move.value(copied, _own_backend(copied))
        move.check_nothing_left()
    finally:
        _current.reset(token)
    return copied if move.moved_any else obj


def memory_of(obj: Any) -> int:
    """The bytes of the tensors `obj` holds in its marked attributes, each
    tensor once; not of the objects in them that move themselves (nodes,
    graphs, geometries, data sets), which count on their own."""
    seen: dict[int, int] = {}

    def visit(value: Any) -> None:
        if isinstance(value, _ATOMIC) or id(value) in seen:
            return
        owner = backend_of(value)
        if owner is not None:
            seen[id(value)] = owner.memory_consumption(value)
        elif isinstance(value, (list, tuple, set, frozenset)):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)

    for name in backend_data_of(type(obj)):
        visit(obj.__dict__.get(name))
    return sum(seen.values())


def _label(obj: Any) -> str:
    name = getattr(obj, "name", None)
    return f"{type(obj).__name__}({name!r})" if isinstance(name, str) else type(obj).__name__


def _tensors_of(obj: Any, source: type[Backend], left_behind) -> list[str]:
    """The paths of the tensors of `source` reached from the attributes of
    `obj` for which `left_behind` holds: through containers and objects of
    Qewton's classes; not into objects that move on their own (nodes,
    graphs, objects with marked attributes), which a partial move may leave
    behind and which are checked themselves when they move."""
    found: list[str] = []
    seen: set[int] = {id(obj)}

    def visit(value: Any, path: str) -> None:
        if isinstance(value, _ATOMIC) or id(value) in seen:
            return
        seen.add(id(value))
        owner = backend_of(value)
        if owner is not None:
            if owner is source and left_behind(value):
                found.append(path)
            return
        if _moves_itself(value) or backend_data_of(type(value)):
            return
        if isinstance(value, (list, tuple, set, frozenset)):
            for i, item in enumerate(value):
                visit(item, f"{path}[{i}]")
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(item, f"{path}[{key!r}]")
        elif type(value).__module__.startswith("qewton.") and hasattr(value, "__dict__"):
            for name, item in vars(value).items():
                visit(item, f"{path}.{name}")

    for name, value in vars(obj).items():
        visit(value, name)
    return found
