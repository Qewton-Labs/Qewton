"""Measurements: one quantity each, measured over the units of a run."""

from __future__ import annotations

import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, ClassVar

from qewton.backends import registered_backends
from qewton.backends.profile import Component, DeviceTrace, Event, MemoryStats, Scope
from qewton.config.devices import Device, cpu


@dataclass(frozen=True)
class UnitValues:
    """The backend values a unit of a run computed (a training step's
    losses, the result of a call), to wait for them and to know the
    backend and device the unit ran on.

    Args:
        values: The values, all of one backend.
        backend: Their backend, or None if the unit returned none.
        device: The device they are on: a GPU if one of them is on it,
            else the CPU; None without values.
    """

    values: tuple
    backend: type | None
    device: Device | None

    @classmethod
    def of(cls, result: Any) -> UnitValues:
        """The backend values in `result`, also inside lists, tuples and
        dicts; other items (e.g. Python numbers) are left out.

        Raises:
            ValueError: If the values are of several backends or on
                several GPUs.
        """
        found = list(_values_in(result))
        backends = {backend for _, backend in found}
        if len(backends) > 1:
            names = ", ".join(sorted(backend.__name__ for backend in backends))
            raise ValueError(f"A unit computed values of several backends ({names}); measure one backend per run.")
        if not found:
            return cls((), None, None)
        (backend,) = backends
        devices = {backend.device_of(value) for value, _ in found} - {cpu}
        if len(devices) > 1:
            raise ValueError(f"A unit computed values on several devices ({devices}); measure one device per run.")
        return cls(tuple(value for value, _ in found), backend, devices.pop() if devices else cpu)

    def wait(self) -> None:
        """Returns once the values are computed (see `ProfileBackend.wait`)."""
        if self.backend is not None:
            self.backend.profile.wait(list(self.values))


def _values_in(result: Any):
    """(value, backend) for every backend value in `result`."""
    if isinstance(result, Mapping):
        result = list(result.values())
    if isinstance(result, (list, tuple)):
        for item in result:
            yield from _values_in(item)
        return
    for backend in registered_backends():
        if isinstance(result, backend.default_dtype):
            yield result, backend
            return


class Measurement(ABC):
    """One quantity measured over the units of a run: training steps or
    calls of a function.

    A run is measured in groups, e.g. the phases of a training or the sizes
    of a sweep. In a group, units run one after another. A compile unit
    compiles or warms up (e.g. the first step of a phase, a step whose
    inputs got a new shape); it is measured apart or not at all. Whether a
    unit compiled is known when it ended. The runner calls, per group:
    `start_group`, then per unit `unit_started` and `unit_ended`, then
    `end_group`. The measurement adds a row per result to `rows`.

    A measurement collects one run; measure another run with a new one.
    """

    #: The name of its table in a report.
    name: ClassVar[str]

    def __init__(self) -> None:
        #: The measured rows: the columns naming the group, then those of
        #: the measurement.
        self.rows: list[dict[str, Any]] = []

    @abstractmethod
    def start_group(self, group: dict[str, Any]) -> None:
        """A group of units starts.

        Args:
            group: The columns naming the group in each row, e.g.
                ``{"size": 64}``; empty for a run of one group.
        """

    @abstractmethod
    def unit_started(self) -> None:
        """A unit starts."""

    @abstractmethod
    def unit_ended(self, values: UnitValues, compile: bool) -> None:
        """A unit returned the values it computed (perhaps not done yet on
        the device); `compile` if it compiled."""

    @abstractmethod
    def end_group(self, values: UnitValues) -> None:
        """The group ends; `values` are those of its last unit."""


class Timing(Measurement):
    """Wall time per unit.

    Units are timed in windows of `window` units: the clock is read when a
    window starts and once its last unit's values are done, so the units
    within a window overlap on the device as they do unmeasured. A compile
    unit ends its window; the window is marked ``compile`` (it holds only
    the compile unit where that is the first unit after a wait, as the
    first unit of a group). A window in which a profiler ran
    (:class:`Trace`, `DeviceTrace.open`) is marked ``traced``. Rows:
    ``units`` (in the window), ``seconds_per_unit``, ``compile``,
    ``traced``.

    Args:
        window: Units per window. 1 times each unit alone (latency);
            larger windows cost fewer waits and measure throughput.
    """

    name = "timing"

    def __init__(self, window: int = 10) -> None:
        if window < 1:
            raise ValueError(f"A window has at least one unit, got {window}.")
        super().__init__()
        self.window = window
        self._group: dict[str, Any] = {}
        self._start: float | None = None
        self._units = 0
        self._traced = False

    def start_group(self, group: dict[str, Any]) -> None:
        self._group = group
        self._start = None
        self._units = 0

    def unit_started(self) -> None:
        if self._start is None:
            self._start = time.perf_counter()
        self._traced = self._traced or DeviceTrace.open > 0

    def unit_ended(self, values: UnitValues, compile: bool) -> None:
        self._traced = self._traced or DeviceTrace.open > 0
        self._units += 1
        if compile or self._units == self.window:
            self._close_window(values, compile)

    def end_group(self, values: UnitValues) -> None:
        if self._units:
            self._close_window(values, compile=False)

    def median_seconds(self) -> float | None:
        """The median time per unit over the windows without compile unit
        and without trace; None if there are none."""
        measured = sorted(row["seconds_per_unit"] for row in self.rows if not row["compile"] and not row["traced"])
        if not measured:
            return None
        middle = len(measured) // 2
        return measured[middle] if len(measured) % 2 else (measured[middle - 1] + measured[middle]) / 2

    def compile_seconds(self) -> float:
        """The time of the windows with a compile unit."""
        return sum(row["seconds_per_unit"] * row["units"] for row in self.rows if row["compile"])

    def _close_window(self, values: UnitValues, compile: bool) -> None:
        values.wait()
        seconds = time.perf_counter() - self._start
        self.rows.append(self._group | {"units": self._units, "seconds_per_unit": seconds / self._units,
                                        "compile": compile, "traced": self._traced})
        self._start = None
        self._units = 0
        self._traced = False


class PeakMemory(Measurement):
    """Peak device memory over the units of a group after its first
    compile unit (later compile units are included: their memory is
    needed in the run).

    The peak is reset when the first unit after a compile unit starts, on
    the device the compile unit ran on; a group without a compile unit is
    not measured. A backend that cannot reset its peak
    (JAX) reports a group's peak only if it rose above the peak before the
    group. Rows: ``device``, ``in_use_bytes`` (when the measured units
    start), ``peak_bytes`` (None where not known).
    """

    name = "peak_memory"

    def __init__(self) -> None:
        super().__init__()
        self._group: dict[str, Any] = {}
        self._last = UnitValues((), None, None)
        self._before: MemoryStats | None = None
        self._reset = False
        self._compiled = False
        self._measuring = False

    def start_group(self, group: dict[str, Any]) -> None:
        self._group = group
        self._before = None
        self._reset = False
        self._compiled = False
        self._measuring = False

    def unit_started(self) -> None:
        if not self._compiled or self._measuring:
            return
        self._measuring = True
        if self._last.backend is None:
            return  # the compile unit computed no backend values
        self._last.wait()
        profile, device = self._last.backend.profile, self._last.device
        self._reset = profile.reset_peak(device)
        self._before = profile.memory(device)

    def unit_ended(self, values: UnitValues, compile: bool) -> None:
        self._last = values
        self._compiled = self._compiled or compile

    def end_group(self, values: UnitValues) -> None:
        self._last = values
        after = None
        if values.backend is not None and self._before is not None:
            values.wait()
            after = values.backend.profile.memory(values.device)
        known = after is not None and (self._reset or after.peak > self._before.peak)
        self.rows.append(
            self._group
            | {
                "device": None if values.device is None else str(values.device),
                "in_use_bytes": None if self._before is None else self._before.in_use,
                "peak_bytes": after.peak if known else None,
            }
        )

    def highest_peak(self) -> int | None:
        """The highest known peak over the groups; None if none is known."""
        peaks = [row["peak_bytes"] for row in self.rows if row["peak_bytes"] is not None]
        return max(peaks, default=None)


class Trace(Measurement):
    """What ran where in a few units of each group, recorded by the
    backend's profiler (`ProfileBackend.trace`): the scopes on the host
    and the kernels and copies on the device, each attributed to the
    scopes it came from (`Component`, node, backward pass).

    The trace starts once `skip` units of the group ended (they compile
    and warm up). Its first unit prepares (e.g. a torch CUDA graph step
    runs eagerly once, to attribute the kernels of its replays; a JAX
    program notes its compiled text) and is not reported; the next
    `units` are, each in a `UNIT` scope. Profiling slows the host, so
    timings come from :class:`Timing`; a trace shows where the time of a
    unit goes and where the device waits.

    Rows, one per event and attribution (a kernel the compiler fused from
    several scopes has a row per scope, ``shared`` their number):
    ``unit``, ``lane`` (``"host"`` or a device stream), ``on_device``,
    ``name`` (scope text or kernel name), ``start``, ``end`` (seconds
    since the first reported unit started), ``component`` and ``label``
    (the innermost scope inside the unit; None where unknown), ``path``
    (the scopes inside the unit, ``/``-separated), ``backward``,
    ``shared``, ``compile`` (the unit compiled).

    Args:
        units: Units reported per group.
        skip: Units of a group before the trace starts; at least 1, the
            backend is known from a unit's values.
    """

    name = "trace"

    def __init__(self, units: int = 3, skip: int = 1) -> None:
        if units < 1 or skip < 1:
            raise ValueError(f"A trace reports at least one unit after at least one skipped, got {units}, {skip}.")
        super().__init__()
        self.units, self.skip = units, skip
        self._group: dict[str, Any] = {}
        self._ended = 0
        self._last = UnitValues((), None, None)
        self._trace: DeviceTrace | None = None
        self._scope: AbstractContextManager | None = None
        self._compiled: list[bool] = []

    def start_group(self, group: dict[str, Any]) -> None:
        self._group = group
        self._ended = 0
        self._compiled = []

    def unit_started(self) -> None:
        backend = self._last.backend
        index = self._ended - self.skip - 1  # the preparing unit is -1
        if backend is None or index < -1 or index >= self.units:
            return
        if index == -1:
            self._last.wait()
            self._trace = backend.profile.trace(self._last.device)
            self._trace.__enter__()
            return
        self._scope = backend.profile.scope(Scope(Component.UNIT, str(index)))
        self._scope.__enter__()

    def unit_ended(self, values: UnitValues, compile: bool) -> None:
        self._ended += 1
        self._last = values
        if self._scope is not None:
            self._scope.__exit__(None, None, None)
            self._scope = None
            self._compiled.append(compile)
            if len(self._compiled) == self.units:
                self._stop(values)

    def end_group(self, values: UnitValues) -> None:
        if self._trace is not None:
            self._stop(values)

    def _stop(self, values: UnitValues) -> None:
        values.wait()
        trace, self._trace = self._trace, None
        trace.__exit__(None, None, None)
        rows = self._rows(trace.events)
        if values.device is not None and values.device != cpu and not any(row["on_device"] for row in rows):
            warnings.warn(
                f"The profiler of {values.backend.__name__} recorded no kernels on {values.device}: another "
                "profiler of this process may hold the GPU's profiling interface (after a torch trace, JAX and "
                "TensorFlow record none). Trace in a process of its own.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.rows.extend(rows)

    def _rows(self, events: list[Event]) -> list[dict[str, Any]]:
        found = []
        for event in events:
            for attribution in event.attributions:
                unit, inner = _in_unit(attribution.path)
                if unit is not None:
                    found.append((event, attribution, unit, inner))
        units = [e.start for e, _, _, inner in found if not inner and not e.on_device]
        origin = min(units, default=0.0)
        rows = []
        for event, attribution, unit, inner in found:
            innermost = inner[-1] if inner else None
            rows.append(self._group | {
                "unit": unit,
                "lane": event.lane,
                "on_device": event.on_device,
                "name": event.name,
                "start": event.start - origin,
                "end": event.end - origin,
                "component": None if innermost is None else innermost.component.value,
                "label": None if innermost is None else innermost.label,
                "path": "/".join(scope.text for scope in inner),
                "backward": attribution.backward,
                "shared": len(event.attributions),
                "compile": self._compiled[unit] if unit < len(self._compiled) else False,
            })
        return rows

    def device_busy(self) -> float | None:
        """The share of the time of the reported units the device computes:
        per group, from the first unit starting on the host to the last
        unit or kernel ending, overlapping kernels counted once; None
        without kernels."""
        busy = span = 0.0
        groups: dict[tuple, list[dict[str, Any]]] = {}
        for row in self.rows:
            groups.setdefault(tuple((k, row[k]) for k in row if k not in _TRACE_COLUMNS), []).append(row)
        for rows in groups.values():
            kernels = sorted({(r["lane"], r["name"], r["start"], r["end"]) for r in rows if r["on_device"]},
                             key=lambda kernel: kernel[2])
            if not kernels:
                continue
            units = [r for r in rows if not r["on_device"] and r["path"] == ""]
            start = min(r["start"] for r in units + rows)
            end = max(r["end"] for r in units + rows)
            span += end - start
            covered, last = 0.0, start
            for _, _, kernel_start, kernel_end in kernels:
                covered += max(0.0, kernel_end - max(kernel_start, last))
                last = max(last, kernel_end)
            busy += covered
        return busy / span if span > 0 else None


#: The columns of a `Trace` row beyond those naming its group.
_TRACE_COLUMNS = ("unit", "lane", "on_device", "name", "start", "end", "component", "label", "path",
                  "backward", "shared", "compile")


def _in_unit(path: tuple[Scope, ...]) -> tuple[int | None, tuple[Scope, ...]]:
    """The unit a path is in and the scopes inside it."""
    for index, scope in enumerate(path):
        if scope.component is Component.UNIT and scope.label is not None and scope.label.isdigit():
            return int(scope.label), path[index + 1:]
    return None, ()
