"""Moving objects from one backend to another (`Node.to_backend`,
`Graph.to_backend`).

A class marks the attributes that hold data of its backend with
`BackendData`, where it declares their types::

    class StateNode(Node[TensorType]):
        initial_value: BackendData[TensorType]
        _value: BackendData[TensorType]

A move converts exactly these attributes; subclasses inherit the marks.
An attribute may hold a tensor, lists, tuples, dicts and sets of them,
or an object that moves itself: one with a `to_backend` method (a node,
a graph) or with marked attributes of its own (e.g. a data set or a
geometry, whose `backend` becomes the new one too). Each object moves
once per move, also when several others hold it; a data set shared by
two data loaders moves with the first, and the second no longer matches
it (`DataConfigMismatchError` when its graph matches again). A class
whose data cannot be marked so overrides `to_backend`.

A moved tensor shares the memory of the old one where the target can
compute on its device and the old one is dense (DLPack, without a copy;
e.g. from torch to JAX on the same GPU): a change of the old tensor in place, e.g. one still held
outside the moved objects, changes the moved one. A parameter is copied
(`ParameterNode`), as optimizers write it in place. Otherwise the data
goes through the host.

Afterwards no tensor of the old backend may be left in the moved
objects: one in an attribute not marked raises, naming where, so a mark
cannot be forgotten silently.

Every move counts (`moves`): a graph matches its configurations again
when moves happened since it matched last, so the nodes moved show in
every graph they are part of.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import Annotated, Any, get_args, get_origin

from qewton.backends.base import Backend
from qewton.backends.selection import backend_of
from qewton.config.devices import Device

_moves = 0
_current: ContextVar[BackendMove | None] = ContextVar("backend_move", default=None)

#: Values a move passes unchanged without looking into them.
_ATOMIC = (type(None), bool, int, float, complex, str, bytes, type, Enum, Device)


class _Moves:
    """The mark of `BackendData` in an `Annotated` type."""

    def __repr__(self) -> str:
        return "BackendData"


_MARK = _Moves()


class BackendData:
    """`BackendData[T]` marks an attribute of type `T` as data of the
    object's backend, which moves with it (see the module). For type
    checkers it is `T`."""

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
        return dict(cls.__dict__.get("__annotations__", {}))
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
    """How many moves between backends happened in this process, e.g. for
    a graph to tell whether its matching is still valid."""
    return _moves


@contextmanager
def moving(backend: type[Backend], device: Device | str | None = None) -> Iterator[BackendMove]:
    """The move to `backend` in progress, started here unless one is.

    Each `to_backend` enters it, so a move started by one object carries
    on through the objects it reaches. When the outermost one ends, no
    tensor of an old backend may be left in the moved objects.

    Args:
        backend: The backend to move to.
        device: The device of the moved tensors; None keeps each on its
            device.

    Raises:
        ValueError: If a move to another backend or device is in
            progress, or a tensor of an old backend is left.
    """
    global _moves
    current = _current.get()
    if current is not None:
        if current.target is not backend or current.device != device:
            raise ValueError(
                f"A move to {current.target.__name__} is in progress; an object it reaches "
                f"cannot move to {backend.__name__} or another device."
            )
        yield current
        return
    move = BackendMove(backend, device)
    token = _current.set(move)
    try:
        yield move
        move.check_nothing_left()
    finally:
        _current.reset(token)
        # also after a failed move: what moved shows in every graph
        _moves += 1


class BackendMove:
    """One move to `target` (see the module): the objects moved so far,
    each with the backend it moved from."""

    def __init__(self, target: type[Backend], device: Device | str | None):
        self.target = target
        self.device = device
        self._moved: dict[int, tuple[Any, type[Backend] | None]] = {}
        # per tensor moved: (it, its moved tensor), so a tensor held in two
        # places stays one tensor (e.g. the vertices of a mesh and the points
        # of its geometry)
        self._tensors: dict[int, tuple[Any, Any]] = {}
        self._checked_devices: set = set()
        self._available: list[Device] | None = None

    def begin(self, obj: Any, source: type[Backend] | None) -> bool:
        """Whether `obj` moves now, from `source`: False if it has moved in
        this move already (e.g. a node reached twice)."""
        if id(obj) in self._moved:
            return False
        self._moved[id(obj)] = (obj, source)
        return True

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
        """`value` moved: a tensor of `source` converted to the target, the
        lists, tuples, dicts and sets in it rebuilt with their items moved,
        objects that move themselves moved in place (see the module).
        Anything else is returned as it is."""
        if isinstance(value, _ATOMIC):
            return value
        owner = backend_of(value)
        if owner is not None:
            return self.tensor(value) if owner is source and source is not self.target else value
        if hasattr(value, "to_backend"):
            value.to_backend(self.target, self.device)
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
            self.object(value, source)
        return value

    def object(self, obj: Any, source: type[Backend] | None) -> None:
        """Move `obj`, an object with marked attributes but no `to_backend`
        (e.g. a data set): its marked attributes, and its `backend` if it
        has one."""
        own = obj.__dict__.get("backend")
        if isinstance(own, type) and issubclass(own, Backend) and own is not Backend:
            source = own
        if not self.begin(obj, source):
            return
        self.marked(obj, source)
        if own is source and source is not None:
            obj.backend = self.target

    def tensor(self, value: Any) -> Any:
        """The tensor `value` as a tensor of the target, with its dtype, on
        the device of the move or else on its own; the same moved tensor
        for the same tensor.

        Where the target computes on the device of `value`, it takes the
        memory of `value` (DLPack), without a copy; else the data goes
        through the host."""
        if id(value) in self._tensors:
            return self._tensors[id(value)][1]
        source = backend_of(value)
        here = source.device_of(value)
        device = self.device if self.device is not None else here
        self._check_device(device)
        if here in self._target_devices():
            moved = self.target.from_exchanged(source.exchanged(value))
            # memory may lie elsewhere than its library says (TensorFlow's int32)
            if not isinstance(device, Device) or self.target.device_of(moved) is not device:
                moved = self.target.to(moved, device)
        else:
            moved = self.target.build_tensor(source.to_numpy(value), source.dtype_of(value), device)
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
        available = self.target.available_devices()
        if device not in available:
            raise ValueError(
                f"{self.target.__name__} cannot compute on {device}; it has "
                f"{', '.join(str(d) for d in available)}. Give `device` to move to one of them."
            )
        self._checked_devices.add(device)

    def check_nothing_left(self) -> None:
        """Raise if a moved object still holds a tensor of the backend it
        moved from (see the module)."""
        left = []
        for obj, source in self._moved.values():
            if source is None or source is self.target or source is Backend:
                continue
            for path in _tensors_of(obj, source):
                left.append(f"{_label(obj)}.{path}")
        if left:
            raise ValueError(
                f"Tensors of the old backend are left after the move to {self.target.__name__}: "
                f"{', '.join(left)}. Mark the attributes holding them with BackendData, or "
                "extend `to_backend` of their class."
            )


def _label(obj: Any) -> str:
    name = getattr(obj, "name", None)
    return f"{type(obj).__name__}({name!r})" if isinstance(name, str) else type(obj).__name__


def _tensors_of(obj: Any, source: type[Backend]) -> list[str]:
    """The paths of the tensors of `source` reached from the attributes of
    `obj`: through containers and objects of Qewton's classes; not into
    objects that move on their own (nodes, graphs, objects with marked
    attributes), which a partial move may leave in the old backend and
    which are checked themselves when they move."""
    found: list[str] = []
    seen: set[int] = {id(obj)}

    def visit(value: Any, path: str) -> None:
        if isinstance(value, _ATOMIC) or id(value) in seen:
            return
        seen.add(id(value))
        owner = backend_of(value)
        if owner is not None:
            if owner is source:
                found.append(path)
            return
        if hasattr(value, "to_backend") or backend_data_of(type(value)):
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
