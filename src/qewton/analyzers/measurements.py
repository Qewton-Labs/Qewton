"""Measurements: one quantity each, measured over the units of a run."""

from __future__ import annotations

import functools
import statistics
import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import AbstractContextManager
from typing import Any, ClassVar

from qewton.backends import backend_of
from qewton.backends.profile import Component, DeviceTrace, Event, MemoryEntry, MemoryRecording, MemoryStats, Scope
from qewton.config.devices import Device, cpu


class UnitValues:
    """The backend values a unit of a run computed (a training step's
    losses, the result of a call), to wait for them and to know the
    backend and device the unit ran on.

    The values are looked up in the result when first asked for, so a
    unit whose values no measurement needs costs no host time.

    Args:
        result: What the unit computed; its backend values are found also
            inside lists, tuples and dicts, other items (e.g. Python
            numbers) are left out.
    """

    def __init__(self, result: Any = ()) -> None:
        self._result = result

    @property
    def values(self) -> tuple:
        """The backend values, all of one backend.

        Raises:
            ValueError: If the values are of several backends or on
                several GPUs (also `backend` and `device`).
        """
        return self._found[0]

    @property
    def backend(self) -> type | None:
        """The backend of the values, None if the unit computed none."""
        return self._found[1]

    @property
    def device(self) -> Device | None:
        """The device of the values: a GPU if one of them is on it, else
        the CPU; None without values."""
        return self._found[2]

    def wait(self) -> None:
        """Returns once the values are computed (see `ProfileBackend.wait`)."""
        if self.backend is not None:
            self.backend.profile.wait(list(self.values))

    @functools.cached_property
    def _found(self) -> tuple[tuple, type | None, Device | None]:
        found = list(_values_in(self._result))
        backends = {backend for _, backend in found}
        if len(backends) > 1:
            names = ", ".join(sorted(backend.__name__ for backend in backends))
            raise ValueError(f"A unit computed values of several backends ({names}); measure one backend per run.")
        if not found:
            return (), None, None
        (backend,) = backends
        devices = {backend.device_of(value) for value, _ in found} - {cpu}
        if len(devices) > 1:
            raise ValueError(f"A unit computed values on several devices ({devices}); measure one device per run.")
        return tuple(value for value, _ in found), backend, devices.pop() if devices else cpu


def _values_in(result: Any):
    """(value, backend) for every backend value in `result`."""
    if isinstance(result, Mapping):
        result = list(result.values())
    if isinstance(result, (list, tuple)):
        for item in result:
            yield from _values_in(item)
        return
    backend = backend_of(result)
    if backend is not None:
        yield result, backend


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
    #: The columns of its rows after those naming the group.
    columns: ClassVar[tuple[str, ...]]

    @classmethod
    def group_columns(cls, table) -> list[str]:
        """The columns of a table of the measurement that name its group
        (e.g. ``phase``, a size), in their order."""
        return [column for column in table.columns if column not in cls.columns]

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
    columns = ("units", "seconds_per_unit", "compile", "traced")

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
        measured = [row["seconds_per_unit"] for row in self.rows if not row["compile"] and not row["traced"]]
        return statistics.median(measured) if measured else None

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
    columns = ("device", "in_use_bytes", "peak_bytes")

    def __init__(self) -> None:
        super().__init__()
        self._group: dict[str, Any] = {}
        self._last = UnitValues()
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
    ``unit``, ``lane`` (a host thread, ``"host <thread name>"``, or a
    device stream), ``on_device``, ``name`` (scope text or kernel name),
    ``start``, ``end`` (seconds since the first reported unit started),
    ``component`` and ``label`` (the innermost scope inside the unit; None
    where unknown), ``path`` (the scopes inside the unit,
    ``/``-separated), ``backward``, ``shared``, ``compile`` (the unit
    compiled), ``carried`` (work a thread did for the scopes of another,
    e.g. a copy for a data loader: no scope of its own), ``copy`` (the
    direction of a copy on the device, `Copy`; None for other work),
    ``memory_start`` and ``memory_end`` (bytes in use on the device when a
    scope of the thread that runs the units started and ended; None for
    other rows and where the device does not report it),
    ``host_memory_start`` and ``host_memory_end`` (the same for the host
    memory of the process, `host_memory`). The memory is read on the host
    when the scope starts and ends, so it follows the work as the host
    issues it (a device may run it later), and a compiled function has it
    only around it.

    Args:
        units: Units reported per group.
        skip: Units of a group before the trace starts; at least 1, the
            backend is known from a unit's values.
    """

    name = "trace"
    columns = ("unit", "lane", "on_device", "name", "start", "end", "component", "label", "path", "backward",
               "shared", "compile", "carried", "copy", "memory_start", "memory_end", "host_memory_start",
               "host_memory_end")

    def __init__(self, units: int = 3, skip: int = 1) -> None:
        if units < 1 or skip < 1:
            raise ValueError(f"A trace reports at least one unit after at least one skipped, got {units}, {skip}.")
        super().__init__()
        self.units, self.skip = units, skip
        self._group: dict[str, Any] = {}
        self._ended = 0
        self._last = UnitValues()
        self._trace: DeviceTrace | None = None
        self._memory: MemoryRecording | None = None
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
            self._memory = MemoryRecording(backend.profile, self._last.device, per_scope=False)
            self._memory.__enter__()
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
        memory, self._memory = self._memory, None
        memory.__exit__(None, None, None)
        trace.__exit__(None, None, None)
        rows = self._rows(trace.events)
        self._read_memory(rows, memory.entries)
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
                "carried": event.carried,
                "copy": None if event.copy is None else event.copy.value,
            } | dict.fromkeys(("memory_start", "memory_end", "host_memory_start", "host_memory_end")))
        return rows

    @staticmethod
    def _read_memory(rows: list[dict[str, Any]], entries: list[MemoryEntry]) -> None:
        """Gives the scope rows of the thread that ran the units the memory
        read around them: the k-th scope of a path in a unit is the k-th
        entry of that path."""
        read: dict[tuple[int, str], list[MemoryEntry]] = {}
        for entry in entries:
            unit, inner = _in_unit(entry.path)
            if unit is not None and (entry.after is not None or entry.host_after is not None):  # ended
                read.setdefault((unit, "/".join(scope.text for scope in inner)), []).append(entry)
        scopes = sorted((row for row in rows if not row["on_device"] and not row["carried"]), key=lambda r: r["start"])
        lanes = {row["lane"] for row in scopes if row["path"] == ""}  # the thread that ran the units
        taken: dict[tuple[int, str], int] = {}
        for row in scopes:
            key = (row["unit"], row["path"])
            if row["lane"] not in lanes or taken.get(key, 0) >= len(read.get(key, ())):
                continue
            entry = read[key][taken.get(key, 0)]
            taken[key] = taken.get(key, 0) + 1
            row.update(memory_start=entry.before, memory_end=entry.after, host_memory_start=entry.host_before,
                       host_memory_end=entry.host_after)

    def device_busy(self) -> float | None:
        """The share of the time of the reported units the device computes:
        per group, from the first unit starting on the host to the last
        unit or kernel ending, overlapping kernels counted once; None
        without kernels."""
        busy = span = 0.0
        groups: dict[tuple, list[dict[str, Any]]] = {}
        for row in self.rows:
            groups.setdefault(tuple((k, row[k]) for k in row if k not in self.columns), []).append(row)
        for rows in groups.values():
            group_busy, group_span = self.busy_time(rows)
            busy, span = busy + group_busy, span + group_span
        return busy / span if span > 0 else None

    @staticmethod
    def busy_time(rows: list[Mapping[str, Any]]) -> tuple[float, float]:
        """The seconds the device computes in the rows of one group
        (overlapping kernels counted once) and the span of its units, from
        the first unit starting on the host to the last unit or kernel
        ending; (0, 0) without kernels."""
        kernels = sorted({(r["lane"], r["name"], r["start"], r["end"]) for r in rows if r["on_device"]},
                         key=lambda kernel: kernel[2])
        if not kernels:
            return 0.0, 0.0
        units = [r for r in rows if not r["on_device"] and r["path"] == ""]
        start = min(r["start"] for r in units + rows)
        end = max(r["end"] for r in units + rows)
        covered, last = 0.0, start
        for _, _, kernel_start, kernel_end in kernels:
            covered += max(0.0, kernel_end - max(kernel_start, last))
            last = max(last, kernel_end)
        return covered, end - start


class MemorySplit(Measurement):
    """Where the device memory of a few units of each group goes, read
    around the scopes of the unit (`MemoryRecording`): what each node, the
    data, the gradient and the update hold when they are done, and the
    peak of the unit.

    The memory is read on the host, without waiting for the device, after
    the backend allocated (in an eager run every operation allocates its
    result when it is issued). So the split is that of an eager run: in a
    compiled function the scopes inside run only while it is traced, and a
    unit without node scopes warns. Reading costs microseconds per scope;
    the peak and the timing of a recorded unit stand apart from a run
    without it.

    The recording starts once `skip` units of the group ended (they
    compile and build the optimizer state); the next `units` that do not
    compile are reported (a compile unit runs the scopes of what it
    traces).

    Rows, per unit and scope: ``unit``, ``path`` (the scopes,
    ``/``-separated; ``""`` for the unit itself), ``component`` and
    ``label`` (of the innermost scope), ``in_use_bytes`` (when it
    started), ``held_bytes`` (in use when it ended, minus when it started;
    below zero where the scope freed more than it kept). The row of the
    unit also has its parts (None in the rows of scopes):
    ``peak_bytes`` (None where not known: a backend that cannot reset its
    peak, JAX, knows it only if it rose), ``data_bytes`` and
    ``nodes_bytes`` (held by the outermost data and node scopes),
    ``parameters_bytes`` and ``optimizer_state_bytes`` (where given,
    :meth:`resident`).

    Args:
        units: Units reported per group.
        skip: Units of a group before the recording starts; at least 1,
            the backend is known from a unit's values.
    """

    name = "memory_split"
    columns = ("unit", "path", "component", "label", "in_use_bytes", "held_bytes", "peak_bytes", "data_bytes",
               "nodes_bytes", "parameters_bytes", "optimizer_state_bytes")

    def __init__(self, units: int = 1, skip: int = 1) -> None:
        if units < 1 or skip < 1:
            raise ValueError(f"A memory split reports at least one unit after at least one skipped, got {units}, {skip}.")
        super().__init__()
        self.units, self.skip = units, skip
        self._group: dict[str, Any] = {}
        self._ended = self._reported = 0
        self._last = UnitValues()
        self._recording: MemoryRecording | None = None
        self._before: MemoryStats | None = None
        self._reset = False
        self._group_units: list[dict[str, Any]] = []

    def start_group(self, group: dict[str, Any]) -> None:
        self._group = group
        self._ended = self._reported = 0
        self._group_units = []

    def unit_started(self) -> None:
        backend, device = self._last.backend, self._last.device
        if backend is None or self._ended < self.skip or self._reported >= self.units:
            return
        self._last.wait()
        self._reset = backend.profile.reset_peak(device)
        self._before = backend.profile.memory(device)
        if self._before is None:
            return
        self._recording = MemoryRecording(backend.profile, device)
        self._recording.__enter__()

    def unit_ended(self, values: UnitValues, compile: bool) -> None:
        unit = self._reported
        self._ended += 1
        self._last = values
        recording, self._recording = self._recording, None
        if recording is None:
            return
        recording.__exit__(None, None, None)
        if compile:
            return
        self._reported += 1
        values.wait()
        after = values.backend.profile.memory(values.device)
        known = self._reset or after.peak > self._before.peak
        entries = [(tuple(s for s in e.path if s.component is not Component.UNIT), e) for e in recording.entries
                   if e.after is not None]
        entries = [(path, entry) for path, entry in entries if path]
        outermost = [(path, entry) for path, entry in entries
                     if path[-1].component in _NODES and not any(s.component in _NODES for s in path[:-1])]
        row = self._group | {
            "unit": unit, "path": "", "component": None, "label": None,
            "in_use_bytes": self._before.in_use, "held_bytes": after.in_use - self._before.in_use,
            "peak_bytes": after.peak if known else None,
            "data_bytes": sum(e.after - e.before for path, e in outermost if path[-1].component is Component.DATA),
            "nodes_bytes": sum(e.after - e.before for path, e in outermost if path[-1].component is not Component.DATA),
            "parameters_bytes": None, "optimizer_state_bytes": None,
        }
        self.rows.append(row)
        self._group_units.append(row)
        for path, entry in entries:
            self.rows.append(self._group | dict.fromkeys(self.columns) | {
                "unit": unit, "path": "/".join(scope.text for scope in path),
                "component": path[-1].component.value, "label": path[-1].label,
                "in_use_bytes": entry.before, "held_bytes": entry.after - entry.before,
            })
        components = {path[-1].component for path, _ in entries}
        if Component.STEP in components and not components & (_NODES - {Component.DATA}):
            warnings.warn(
                f"{values.backend.__name__} ran the nodes of the step compiled: its memory is split by node only "
                "in an eager run (compile=False).",
                RuntimeWarning,
                stacklevel=2,
            )

    def end_group(self, values: UnitValues) -> None:
        self._last = values

    def resident(self, parameters: int | None, optimizer_state: int | None) -> None:
        """Notes the bytes of the parameter values and of the optimizer
        state in the units of the group running now (they are known to the
        trainer, not to the measurement)."""
        for row in self._group_units:
            row["parameters_bytes"], row["optimizer_state_bytes"] = parameters, optimizer_state

    @staticmethod
    def parts(unit: Mapping[str, Any]) -> dict[str, int | None]:
        """The parts of the memory of a unit (its row; bytes): ``resident``
        (in use when it started: the parameters, the optimizer state and
        what else stays; ``other_resident`` without the parameters and the
        optimizer state, where known), ``data`` and ``nodes`` (held by the
        outermost data and node scopes when they ended), ``working`` (the
        rest of the peak: gradients and intermediate values; None where
        the peak is not known; below zero where the unit freed what was
        resident, e.g. torch's last gradients)."""
        resident, peak = unit["in_use_bytes"], known_value(unit["peak_bytes"])
        parameters, state = known_value(unit["parameters_bytes"]), known_value(unit["optimizer_state_bytes"])
        known = [b for b in (parameters, state) if b is not None]
        data, nodes = unit["data_bytes"], unit["nodes_bytes"]
        return {
            "resident": resident,
            "parameters": parameters,
            "optimizer_state": state,
            "other_resident": resident - sum(known) if known else None,
            "data": data,
            "nodes": nodes,
            "working": None if peak is None else peak - resident - data - nodes,
        }

    def split(self) -> list[dict[str, Any]]:
        """The parts of the memory (:meth:`parts`) of each reported unit,
        with the columns naming its group and ``unit``."""
        return [{k: v for k, v in row.items() if k not in self.columns} | {"unit": row["unit"]} | self.parts(row)
                for row in self.rows if row["path"] == ""]


def known_value(value: Any) -> Any:
    """`value`, None for a missing one (None or NaN, as in a table read
    back)."""
    return None if value is None or value != value else value


#: The components of the scopes a memory split is told apart by: nodes and
#: data.
_NODES = {Component.FORWARD, Component.CONSTRAINT, Component.DERIVATIVE, Component.DATA}


def _in_unit(path: tuple[Scope, ...]) -> tuple[int | None, tuple[Scope, ...]]:
    """The unit a path is in and the scopes inside it."""
    for index, scope in enumerate(path):
        if scope.component is Component.UNIT and scope.label is not None and scope.label.isdigit():
            return int(scope.label), path[index + 1:]
    return None, ()
