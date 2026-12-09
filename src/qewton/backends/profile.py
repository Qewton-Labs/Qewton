from __future__ import annotations

import bisect
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar

from qewton.backends.base import Backend, TensorType
from qewton.config.devices import Device


class Component(Enum):
    """What a scope names: a part of a measured run."""

    #: One unit of a measured run (a training step, a call).
    UNIT = "unit"
    #: Preparing the run inputs of a training step on the host.
    RUN_INPUTS = "run_inputs"
    #: Loading data (a data loader, a sampler).
    DATA = "data"
    #: The optimization step: losses, gradient and update.
    STEP = "step"
    #: The evaluation of a node.
    FORWARD = "forward"
    #: A derivative node (with respect to inputs, e.g. of a PINN).
    DERIVATIVE = "derivative"
    #: A constraint's loss.
    CONSTRAINT = "constraint"
    #: The gradient of the losses with respect to the parameters.
    GRADIENT = "gradient"
    #: The update of the parameters.
    OPTIMIZER = "optimizer"
    #: Assigning the results of a step (parameters, states, losses).
    FINISH = "finish"
    #: A learning rate schedule.
    SCHEDULER = "scheduler"
    #: A callback of a trainer.
    CALLBACK = "callback"


@dataclass(frozen=True)
class Scope:
    """A named part of a computation: its component and, for a node or a
    callback, a label (e.g. ``"fcn#3>linear#7"``: a node, inside the node
    of the graph it belongs to).

    Its text (``"forward:fcn#3>linear#7"``) names it in a backend's profiler
    and compiled programs; a backend that restricts names translates it.
    """

    component: Component
    label: str | None = None

    @property
    def text(self) -> str:
        return self.component.value if self.label is None else f"{self.component.value}:{self.label}"

    @classmethod
    def parse(cls, text: str) -> Scope | None:
        """The scope named by `text`; None if `text` names none (e.g. a
        name of the backend's own)."""
        value, _, label = text.partition(":")
        try:
            component = Component(value)
        except ValueError:
            return None
        return cls(component, label or None)


@dataclass(frozen=True)
class Attribution:
    """Where work came from: the scopes around it, outermost first, and
    whether it computes the backward pass of the innermost one (the
    gradient of the losses through it)."""

    path: tuple[Scope, ...]
    backward: bool = False

    def within(self, outer: tuple[Scope, ...]) -> Attribution:
        """This attribution inside the scopes `outer`; scopes that end
        `outer` and start this path (a host scope entered while tracing a
        compiled program, recorded in both) appear once."""
        overlap = max((k for k in range(len(self.path) + 1) if outer[len(outer) - k:] == self.path[:k]), default=0)
        return Attribution(outer + self.path[overlap:], self.backward)


@dataclass(frozen=True)
class Event:
    """An interval a profiler recorded.

    Args:
        lane: Where it ran: ``"host"`` (a scope on the host thread that ran
            the computation) or a device stream (e.g. ``"GPU:0 stream 13"``).
        on_device: Whether it ran on the device.
        name: The scope's text or the kernel's name.
        start: Seconds since the trace started.
        end: Seconds since the trace started.
        attributions: Where it came from: one for a scope (its own path) or
            a kernel of one node; several for a kernel the compiler fused
            from several nodes; none where unknown.
    """

    lane: str
    on_device: bool
    name: str
    start: float
    end: float
    attributions: tuple[Attribution, ...] = ()


class DeviceTrace(AbstractContextManager, ABC):
    """A backend's profiler running while the context is open; its events
    are in `events` once the context closed. A backend implements
    `_start` and `_stop`."""

    #: The traces open now, of any backend: profiling slows the host, so
    #: a time measured while one is open is not typical.
    open: ClassVar[int] = 0

    def __init__(self) -> None:
        self.events: list[Event] = []

    def __enter__(self) -> DeviceTrace:
        self._start()
        DeviceTrace.open += 1
        return self

    def __exit__(self, *exc) -> None:
        DeviceTrace.open -= 1
        self._stop()

    @abstractmethod
    def _start(self) -> None:
        """Starts the profiler."""

    @abstractmethod
    def _stop(self) -> None:
        """Stops the profiler and reads its events into `events`."""


@dataclass
class ScopeIntervals:
    """The scopes on the host threads of a trace, to find the scopes a host
    time falls in (e.g. the launch of a kernel)."""

    #: Per thread: (start, end, path) of each scope, sorted by start.
    by_thread: dict[object, list[tuple[float, float, tuple[Scope, ...]]]] = field(default_factory=dict)
    _open: dict[object, list[tuple[float, Scope]]] = field(default_factory=dict, repr=False)

    def add(self, thread: object, start: float, end: float, scope: Scope) -> tuple[Scope, ...]:
        """Adds a scope of `thread` (scopes added in the order they start,
        an outer one before an inner one starting with it) and returns its
        path: the scopes of the thread that contain it, outermost first,
        and itself. A scope that only overlaps it (opened in one callback
        hook, closed in another) is not on its path."""
        candidates = [(e, s) for e, s in self._open.get(thread, []) if e >= start]
        path = tuple(s for e, s in candidates if e >= end) + (scope,)
        self._open[thread] = candidates + [(end, scope)]
        self.by_thread.setdefault(thread, []).append((start, end, path))
        return path

    def at(self, thread: object, time: float) -> tuple[Scope, ...]:
        """The path of the innermost scope of `thread` open at `time`; empty
        if none is."""
        intervals = self.by_thread.get(thread, [])
        index = bisect.bisect_right(intervals, time, key=lambda item: item[0])
        innermost: tuple[Scope, ...] = ()
        for start, end, path in reversed(intervals[:index]):
            if end >= time and len(path) > len(innermost):
                innermost = path
        return innermost

    def elsewhere(self, thread: object, time: float) -> tuple[Scope, ...]:
        """The path open at `time` on the one other thread that has a scope
        open then (the thread waiting for work it handed to `thread`, e.g.
        a backward pass or a graph executor); empty if not exactly one has."""
        paths = [path for other in self.by_thread if other != thread and (path := self.at(other, time))]
        return paths[0] if len(paths) == 1 else ()


@dataclass(frozen=True)
class MemoryStats:
    """The memory a backend holds for values on a device, in bytes.

    Args:
        in_use: Bytes held now.
        peak: Most bytes held since the last reset of the peak
            (`ProfileBackend.reset_peak`), or since the backend started where
            it cannot reset its peak.
    """

    in_use: int
    peak: int


class ProfileBackend(Backend[TensorType], protocol=True):
    """Measures the work of a backend: waits for it, reads the memory it
    holds on a device, names parts of a computation, records what runs
    where and names the environment it runs in."""

    @staticmethod
    @abstractmethod
    def scope(scope: Scope) -> AbstractContextManager:
        """The context naming the work inside it: in a running trace (on the
        host) and in the programs compiled while it is open (their
        kernels). Costs nothing in a compiled function once it is compiled;
        outside a trace, a host scope costs a few microseconds at most."""

    @staticmethod
    @abstractmethod
    def trace(device: Device) -> DeviceTrace:
        """A context running the backend's profiler for `device`: the scopes
        on the host and the kernels on the device, each kernel attributed
        to the scopes it came from (also inside compiled programs)."""

    @staticmethod
    @abstractmethod
    def wait(values: list[TensorType]) -> None:
        """Returns once `values` are computed and the work queued before
        them on their devices has run. Values of a backend that computes
        while the caller goes on (a GPU) are otherwise not done when the
        call that made them returns."""

    @staticmethod
    @abstractmethod
    def memory(device: Device) -> MemoryStats | None:
        """The memory the backend holds for values on `device`, or None where
        it does not report it (e.g. on the CPU)."""

    @staticmethod
    @abstractmethod
    def reset_peak(device: Device) -> bool:
        """Starts a new peak at the memory held now on `device`.

        Returns:
            bool: Whether the peak was reset; False where the backend cannot
                reset it (its peak then is the peak since it started).
        """

    @staticmethod
    @abstractmethod
    def is_out_of_memory(error: BaseException) -> bool:
        """Whether `error` says that the backend ran out of device memory."""

    @staticmethod
    @abstractmethod
    def environment(device: Device) -> dict[str, str]:
        """The versions of the backend's libraries and the model of
        `device`, by name (e.g. ``{"torch": "2.12.0", "device":
        "NVIDIA RTX A6000"}``)."""
