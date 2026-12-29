"""The ResourceAnalyzer: tables and plots of the reports of measured runs."""

from __future__ import annotations

import json
import logging
from enum import Enum
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qewton.analyzers.measurements import Measurement, MemorySplit, PeakMemory, Timing, Trace, known_value
from qewton.analyzers.report import ResourceReport
from qewton.backends.profile import Component
from qewton.config.saving.callables import load, save
from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.visualization.axes import ControlAxis, FacetAxis, OverlayAxis, PositionAxis, Selector, SliderAxis
from qewton.visualization.figure import Figure
from qewton.visualization.layout import Column, Overlay
from qewton.visualization.plots.table import TableBar, TableHeatMap, TableLine, TableScatter
from qewton.visualization.scales import ColorScale
from qewton.visualization.themes.palette import QEWTON_FAMILIES

logger = logging.getLogger(__name__)


class TimelinePart(Enum):
    """What an interval of a timeline belongs to (:meth:`of`), in the order
    of a legend. A lane is empty where its thread or the device has
    nothing to do."""

    DATA = "data"
    FORWARD = "forward"
    CONSTRAINT = "constraint"
    BACKWARD = "backward"
    OPTIMIZER = "optimizer"
    STEP = "step"
    #: A thread blocked on another (the device, a worker thread).
    WAIT = "wait"
    #: Communication between the ranks of a run over several devices.
    COMMUNICATION = "communication"
    #: Copies of values between nodes placed on different devices.
    TRANSFER = "transfer"
    OTHER = "other"
    #: The work of the neighbouring units.
    OTHER_UNIT = "other unit"

    @classmethod
    def of(cls, component: Component | None, backward: bool) -> TimelinePart:
        """The part of work of `component` (None: of no component), of a
        backward pass if `backward`."""
        return cls.BACKWARD if backward else _PART_OF.get(component, cls.OTHER)

    @property
    def color(self) -> str:
        """Its color in a plot: waiting red, work outside the unit grey."""
        return _PART_COLORS[self]


_PART_OF = {Component.DATA: TimelinePart.DATA, Component.FORWARD: TimelinePart.FORWARD,
            Component.DERIVATIVE: TimelinePart.FORWARD, Component.CONSTRAINT: TimelinePart.CONSTRAINT,
            Component.GRADIENT: TimelinePart.BACKWARD, Component.OPTIMIZER: TimelinePart.OPTIMIZER,
            Component.SCHEDULER: TimelinePart.OPTIMIZER, Component.STEP: TimelinePart.STEP,
            Component.WAIT: TimelinePart.WAIT, Component.COMMUNICATION: TimelinePart.COMMUNICATION,
            Component.TRANSFER: TimelinePart.TRANSFER}
_PART_COLORS = {TimelinePart.DATA: QEWTON_FAMILIES["blue"]["C"], TimelinePart.FORWARD: QEWTON_FAMILIES["green"]["C"],
                TimelinePart.CONSTRAINT: QEWTON_FAMILIES["yellow"]["C"],
                TimelinePart.BACKWARD: QEWTON_FAMILIES["violet"]["C"],
                TimelinePart.OPTIMIZER: QEWTON_FAMILIES["brown"]["C"], TimelinePart.STEP: QEWTON_FAMILIES["orange"]["C"],
                TimelinePart.WAIT: QEWTON_FAMILIES["red"]["D"],
                TimelinePart.COMMUNICATION: QEWTON_FAMILIES["blue"]["A"], TimelinePart.TRANSFER: QEWTON_FAMILIES["red"]["B"],
                TimelinePart.OTHER: "#bdbdbd",
                TimelinePart.OTHER_UNIT: "#e4e4e4"}

#: The component of time outside every scope of a unit (host) or of
#: kernels attributed to the unit only (device).
UNIT = "unit"
#: The parts of the memory of a unit, stacked in this order in a plot.
MEMORY_PARTS = ("parameters", "optimizer_state", "other_resident", "data", "nodes", "working")
#: The columns of a summary after those naming its groups.
_SUMMARY_COLUMNS = ("report", "backend", "device", "seconds_per_unit", "compile_seconds", "peak_bytes", "device_busy",
                    "accuracy")
#: The measured columns of a sweep.
SWEEP_COLUMNS = ("seconds_per_unit", "peak_bytes")
#: The most values of a swept name drawn as a line each by default.
MAX_LINES = 6


class ResourceAnalyzer:
    """Tables and plots of the reports of measured runs
    (:class:`~qewton.analyzers.report.ResourceReport`): trainings measured
    by callbacks, functions measured by
    :func:`~qewton.analyzers.analyze.analyze`, sweeps by
    :func:`~qewton.analyzers.analyze.sweep`; e.g. to see where the time of
    a step goes, or to compare methods, backends or a change.

    Tables are pandas DataFrames with a row per report (column ``report``,
    its label) and group (the columns naming it, e.g. ``phase`` or a size);
    plots are figures of the table plots of :mod:`qewton.visualization`.
    A table needs the measurement it is made of; reports without it have
    no rows. Comparing reports of different hardware warns (`logging`).

    Args:
        reports: The reports; their labels tell them apart.

    Raises:
        ValueError: If two reports have the same label.
    """

    def __init__(self, reports: Sequence[ResourceReport]) -> None:
        labels = [report.label for report in reports]
        if len(set(labels)) < len(labels):
            raise ValueError(f"The reports need different labels, got {labels}.")
        self.reports = list(reports)

    @classmethod
    def load(cls, *paths: str | Path) -> ResourceAnalyzer:
        """The reports saved at `paths` (with :func:`qewton.save`, each a
        report or a list of them, e.g. by :meth:`save`)."""
        reports = []
        for path in paths:
            loaded = load(path)
            reports.extend(loaded if isinstance(loaded, list) else [loaded])
        return cls(reports)

    def save(self, path: str | Path, replace: bool = False) -> None:
        """Saves the reports to `path`, to be read with :meth:`load`."""
        save(self.reports, path, replace=replace)

    def __repr__(self) -> str:
        return f"ResourceAnalyzer({[report.label for report in self.reports]})"

    # --- rows ----------------------------------------------------------------

    def table(self, measurement: type[Measurement]) -> pd.DataFrame:
        """The rows of `measurement` (e.g. `Timing`) of the reports
        measured with it, the label of the report first (``report``)."""
        return _joined([(report, rows) for report, rows in self._tables(measurement)],
                       ["report", *measurement.columns])

    def filter(self, **columns: Any) -> ResourceAnalyzer:
        """The reports with only the rows whose columns have the given
        values, e.g. ``filter(phase=1)``, ``filter(unit=range(2, 5))``,
        ``filter(report=["a", "b"])``. A value is one value or a collection
        of them; ``variant`` keeps the traced units of these variants
        (:meth:`variants`). Tables without a column keep their rows."""
        wanted = {name: _accepts(value) for name, value in columns.items()}
        variant = wanted.pop("variant", None)
        reports = []
        for report in self.reports:
            if "report" in wanted and not wanted["report"](report.label):
                continue
            tables = {name: [row for row in rows if all(test(row[c]) for c, test in wanted.items() if c in row)]
                      for name, rows in report.tables.items()}
            if variant is not None and tables.get(Trace.name):
                units = _units(pd.DataFrame(tables[Trace.name]))
                groups = Trace.group_columns(units.drop(columns=list(_UNIT_COLUMNS)))
                kept = {tuple(row[c] for c in groups) + (row["unit"],)
                        for row in units[units.variant.map(variant)].to_dict("records")}
                tables[Trace.name] = [row for row in tables[Trace.name]
                                      if tuple(row[c] for c in groups) + (row["unit"],) in kept]
            reports.append(ResourceReport(report.label, report.environment, tables, report.accuracy, report.parameters,
                                          report.out_of_memory))
        return ResourceAnalyzer(reports)

    # --- totals --------------------------------------------------------------

    def summary(self) -> pd.DataFrame:
        """Per report and group: ``backend``, ``device``,
        ``seconds_per_unit`` (median of the timed windows without compile
        unit and trace), ``compile_seconds``, ``peak_bytes`` (`PeakMemory`,
        the real run), ``device_busy`` (share of the traced units the
        device computes), ``accuracy`` (given by the user); None where not
        measured."""
        found = []
        for report in self.reports:
            parts = []
            if report.tables.get(Timing.name):
                timing = report.table(Timing)
                keys = Timing.group_columns(timing)
                compiled = timing.compile.astype(bool)
                measured = timing[~compiled & ~timing.traced.astype(bool)]
                parts.append(_by(keys, measured, lambda r: {"seconds_per_unit": float(r.seconds_per_unit.median())}))
                parts.append(_by(keys, timing[compiled], lambda r: {
                    "compile_seconds": float((r.seconds_per_unit * r.units).sum())}))
            if report.tables.get(PeakMemory.name):
                peaks = report.table(PeakMemory)
                parts.append(peaks[PeakMemory.group_columns(peaks) + ["peak_bytes"]])
            if report.tables.get(Trace.name):
                trace = report.table(Trace)
                parts.append(_by(Trace.group_columns(trace), trace, lambda r: {"device_busy": _share(
                    *Trace.busy_time(r.to_dict("records")))}))
            summary = pd.DataFrame([{}])
            for part in [part for part in parts if not part.empty]:
                common = [c for c in part.columns if c in summary.columns]
                summary = pd.merge(summary, part, on=common, how="outer") if common else summary.merge(part, how="cross")
            found.append(summary.assign(report=report.label, backend=report.environment.backend,
                                        device=report.environment.device, accuracy=report.accuracy))
        columns = list(_SUMMARY_COLUMNS)
        table = _joined_frames(found, columns)
        for column in columns:
            if column not in table:
                table[column] = None
        groups = [c for c in table.columns if c not in columns]
        return table[["report", *groups, *columns[1:]]].astype(object).replace({np.nan: None})

    # --- components ----------------------------------------------------------

    def variants(self) -> pd.DataFrame:
        """The variants of the traced units per report and group: units
        with the same sequence of host scopes (by path, in the order they
        started) and whether they compiled, e.g. a step that also logs or
        validates, or the first one. Columns: ``variant`` (0 the most
        frequent), ``units``, ``share``, ``median_seconds`` (of a unit on
        the host), ``compile``, ``scopes`` (the sequence)."""
        found = []
        for report, trace in self._tables(Trace):
            units = _units(trace)
            keys = [c for c in units.columns if c not in _UNIT_COLUMNS]
            found.append(_by(keys + ["variant"], units, lambda r: {
                "units": len(r), "median_seconds": float(r.seconds.median()), "compile": bool(r.compile.iloc[0]),
                "scopes": r.sequence.iloc[0]}).assign(report=report))
        table = _joined_frames(found, ["report", "variant", "units", "share", "median_seconds", "compile", "scopes"])
        if not table.empty:
            keys = [c for c in table.columns if c not in ("variant", "units", "share", "median_seconds", "compile",
                                                          "scopes")]
            table["share"] = table.units / table.groupby(keys, dropna=False).units.transform("sum")
        return table

    def components(self, variant: int | None = None) -> pd.DataFrame:
        """Time per unit per report, group, component and node (``label``;
        None for a component without), the mean over the traced units (of
        `variant` only, if given): ``host_seconds`` (in the scope but not
        in a scope inside it; component ``"unit"`` for host time outside
        every scope), ``device_seconds`` (of the kernels and copies
        attributed to it; a kernel fused from several scopes split
        evenly; ``"unit"`` for those of no scope inside the unit)."""
        found = [_components(trace).assign(report=report) for report, trace in self._traced(variant)]
        table = _joined_frames(found, ["report", "component", "label", "host_seconds", "device_seconds"])
        return table.assign(label=table.label.astype(object).where(table.label.notna(), None))

    def components_plot(self, variant: int | None = None, title: str | None = None) -> Figure:
        """A bar per component (its nodes summed) of the time per unit,
        host or device (a Selector), a cell per report, a slider per
        column naming the groups (:meth:`components`)."""
        table = self.components(variant)
        keys = [c for c in table.columns if c not in ("label", "host_seconds", "device_seconds")]
        table = table.groupby(keys, dropna=False).sum(numeric_only=True).reset_index()
        plot = TableBar(table, x=Selector(["host_seconds", "device_seconds"]), y="component", horizontal=True,
                        controls=_controls(table, [k for k in keys if k != "component"]),
                        title=title)
        return Figure(plot)

    def timeline(self, variant: int = 0) -> pd.DataFrame:
        """What runs when in a typical unit of `variant` per report and
        group (the one with the median time on the host, preferring one
        whose previous unit was traced), from its start on the host to its
        last kernel, in seconds: ``unit``, ``lane``, ``part``
        (`TimelinePart` value), ``name``, ``component``, ``label``, ``path``,
        ``start``, ``end``, ``on_device``.

        Lanes: ``"CPU · <thread>"`` per host thread, the innermost scope at
        each time (the work the thread issues or does: on a GPU, the
        device runs it later); ``"GPU · computes"``, the kernels (of the
        neighbouring units too, `TimelinePart.OTHER_UNIT`: the device may still
        run the previous unit's work); ``"GPU · copies"``, the copies, the
        name their direction. Where a lane has no interval, its thread or
        the device has nothing to do."""
        found = [_timeline(trace, variant).assign(report=report) for report, trace in self._tables(Trace)]
        return _joined_frames(found, ["report", *_TIMELINE_COLUMNS])

    def timeline_memory(self, variant: int = 0) -> pd.DataFrame:
        """The memory over the time of :meth:`timeline`, read on the host
        when each scope of the thread running the units starts and ends
        (of the neighbouring units too): ``unit``, ``time`` (seconds since
        the unit started), ``memory`` (bytes in use on the device; None
        where not reported), ``host_memory`` (bytes of host memory of the
        process). It follows the work as the host issues it: a compiled
        step has it only before and after it, not its peak inside."""
        found = [_timeline_memory(trace, variant).assign(report=report) for report, trace in self._tables(Trace)]
        return _joined_frames(found, ["report", "unit", "time", "memory", "host_memory"])

    def timeline_plot(self, variant: int = 0, title: str | None = None) -> Figure:
        """The unit of :meth:`timeline` on one time axis (ms): the change
        of the device memory and of the host memory of the process since
        the unit started (MiB, :meth:`timeline_memory`; a line each, its
        legend naming the memory at the start) above the lanes of
        :meth:`timeline`, each interval colored by its part; a slider per
        report and column naming the groups. Where the traced units form
        several variants, the title names the share of `variant` and how
        many others there are (:meth:`variants`)."""
        table = self.timeline(variant)
        keys = [c for c in table.columns if c not in _TIMELINE_COLUMNS]
        controls = _controls(table, keys)
        bars = table.assign(**{"start [ms]": table.start * 1e3, "time [ms]": table.end * 1e3})
        bars["part"] = pd.Categorical(bars.part, [part.value for part in TimelinePart])
        bars["lane"] = pd.Categorical(bars.lane, sorted(set(bars.lane), key=_lane_order, reverse=True))
        parts = ColorScale(cmap=[part.color for part in TimelinePart], vmin=0, vmax=len(TimelinePart) - 1,
                           categorical=True)
        time = PositionAxis()
        memory, lines = self.timeline_memory(variant), []
        for column, name in (("memory", "GPU"), ("host_memory", "CPU")):
            known = memory[memory[column].notna()] if column in memory else memory.iloc[:0]
            if not known.empty:
                line = _steps(known, column)
                start = line[column].iloc[0]
                line = line.assign(**{"memory change [MiB]": line[column] - start}).rename(columns={"time": "time [ms]"})
                lines.append(TableLine(line, x="time [ms]", y="memory change [MiB]", controls=controls,
                                       label=f"{name} (from {start:,.0f} MiB)"))
        cells = [Overlay(*lines, x=time)] if lines else []
        cells.append(Overlay(TableBar(bars, x="time [ms]", y="lane", start="start [ms]", horizontal=True,
                                      color="part", color_scale=parts, controls=controls), x=time))
        note = self._variant_note(variant)
        return Figure(Column(*cells), title=" · ".join(t for t in (title, note) if t) or None)

    def _variant_note(self, variant: int) -> str | None:
        """The share of `variant` among the traced units and the number of
        other variants, where there are several (the most of any report
        and group); None otherwise."""
        variants = self.variants()
        if variants.empty:
            return None
        keys = [c for c in variants.columns if c not in ("variant", "units", "share", "median_seconds", "compile",
                                                         "scopes")]
        counts = variants.groupby(keys, dropna=False).variant.transform("size")
        if counts.max() < 2:
            return None
        share = variants[variants.variant == variant].share.min()
        return f"variant {variant}: {share:.0%} of the units, {int(counts.max()) - 1} other variant(s) (variants())"

    def export_trace(self, path: str | Path) -> None:
        """Writes the traced units in the trace event format (JSON), for
        viewers such as ui.perfetto.dev or ``chrome://tracing``: a process
        per report and group, a thread per lane; each event names its
        scope paths and components."""
        events = []
        for report, trace in self._tables(Trace):
            keys = Trace.group_columns(trace)
            for key, rows in _grouped(trace, keys):
                pid = len({e["pid"] for e in events})
                name = ", ".join([report, *(f"{k}={v}" for k, v in zip(keys, _tuple(key)))])
                events.append({"ph": "M", "name": "process_name", "pid": pid, "args": {"name": name}})
                lanes = {lane: tid for tid, lane in enumerate(dict.fromkeys(rows.lane))}
                for lane, tid in lanes.items():
                    events.append({"ph": "M", "name": "thread_name", "pid": pid, "tid": tid, "args": {"name": lane}})
                for (lane, name, start, end), event in rows.groupby(["lane", "name", "start", "end"], sort=False):
                    events.append({
                        "ph": "X", "pid": pid, "tid": lanes[lane], "name": name,
                        "ts": start * 1e6, "dur": (end - start) * 1e6,
                        "args": {"unit": int(event.unit.iloc[0]), "paths": list(event.path),
                                 "components": [None if c != c else c for c in event.component],
                                 "backward": bool(event.backward.any())},
                    })
        Path(path).write_text(json.dumps({"traceEvents": events, "displayTimeUnit": "ms"}))

    # --- memory --------------------------------------------------------------

    def memory(self) -> pd.DataFrame:
        """Where the memory goes, per report and group (bytes): ``peak`` of
        the real run (`PeakMemory`) and the parts of the first unit
        `MemorySplit` recorded (`MEMORY_PARTS`; None where not recorded).
        The parts add up to the peak of that unit, run eagerly to split
        it; :meth:`memory_details` has it and every recorded unit."""
        table = self.memory_details()
        recorded = table[table.unit.notna()]
        keys = [c for c in table.columns if c not in _MEMORY_COLUMNS]
        firsts = pd.concat([recorded.drop_duplicates(keys), table[table.unit.isna()]]).drop_duplicates(keys)
        return firsts[[*keys, "peak", *MEMORY_PARTS]].reset_index(drop=True)

    def memory_details(self) -> pd.DataFrame:
        """The memory per report and group (bytes): ``peak`` of the real run
        (`PeakMemory`), and per unit recorded by `MemorySplit` (``unit``)
        the ``eager_peak`` its parts add up to (that of the unit run
        eagerly, to read the memory around each scope; it differs from
        ``peak`` where the run is compiled) and its parts
        (:meth:`MemorySplit.parts`: ``resident``, what was in use when it
        started, split into parameters, optimizer state and
        ``other_resident``, e.g. a library's workspaces; data, nodes,
        working)."""
        found = []
        for report in self.reports:
            parts = pd.DataFrame([{}])
            if report.tables.get(PeakMemory.name):
                peaks = report.table(PeakMemory)
                parts = peaks[PeakMemory.group_columns(peaks) + ["peak_bytes"]].rename(columns={"peak_bytes": "peak"})
            if report.tables.get(MemorySplit.name):
                split = report.table(MemorySplit)
                keys = MemorySplit.group_columns(split)
                units = pd.DataFrame([{k: row[k] for k in keys + ["unit"]} | {"eager_peak": known_value(row["peak_bytes"])}
                                      | MemorySplit.parts(row) for row in split[split.path == ""].to_dict("records")])
                common = [c for c in units.columns if c in parts.columns]
                parts = pd.merge(parts, units, on=common, how="outer") if common else parts.merge(units, how="cross")
            if len(parts.columns):
                found.append(parts.assign(report=report.label))
        columns = ["unit", "peak", "eager_peak", "resident", *MEMORY_PARTS]
        table = _joined_frames(found, ["report", *columns])
        for column in columns:
            if column not in table:
                table[column] = None
        groups = [c for c in table.columns if c not in ["report", *columns]]
        return table[["report", *groups, *columns]].astype(object).replace({np.nan: None})

    def memory_plot(self, title: str | None = None) -> Figure:
        """The parts of the memory of the first recorded unit of each report
        and group (:meth:`memory`) stacked in a bar per run; where the
        parameters and the optimizer state are not known, the resident
        memory is one part.

        Raises:
            ValueError: If no memory was split (`MemorySplit` on a device
                that reports its memory)."""
        table = self.memory_details()
        table = table[table.unit.notna()]
        if table.empty:
            raise ValueError("No report holds a memory split: measure with MemorySplit on a device that reports "
                             "its memory (a GPU).")
        keys = [c for c in table.columns if c not in _MEMORY_COLUMNS]
        bars = []
        for row in table.drop_duplicates(keys).to_dict("records"):
            run = " ".join(str(row[k]) if k == "report" else f"{k}={row[k]}" for k in keys if row[k] is not None)
            known = row["other_resident"] is not None
            start = 0.0
            for part in MEMORY_PARTS if known else ("resident", *MEMORY_PARTS[3:]):
                size = row[part] or 0
                bars.append({"run": run, "part": part, "start": start, "end": start + size})
                start += size
        plot = TableBar(pd.DataFrame(bars), x="end", y="run", start="start", horizontal=True, color="part",
                        title=title)
        return Figure(plot)

    # --- comparisons ---------------------------------------------------------

    def sweep(self) -> pd.DataFrame:
        """Per report of a sweep (:func:`~qewton.analyzers.sweep`,
        :func:`~qewton.analyzers.sweep_training`) and combination of its
        values: a column per swept name (:attr:`ResourceReport.parameters`)
        and other group (e.g. ``phase``), ``seconds_per_unit``,
        ``peak_bytes``; ``out_of_memory`` where the combination ran out of
        device memory (no measurements)."""
        summary = self.summary()
        found = []
        for report in self.reports:
            if not report.parameters:
                continue
            rows = summary[summary.report == report.label]
            groups = [c for c in rows.columns if c not in _SUMMARY_COLUMNS and rows[c].notna().any()]
            found.append(rows[["report", *groups, *SWEEP_COLUMNS]].assign(out_of_memory=False))
            if report.out_of_memory:
                found.append(pd.DataFrame(report.out_of_memory).assign(report=report.label, out_of_memory=True))
        self._warn_on_hardware()
        if not found:
            return pd.DataFrame(columns=["report", *SWEEP_COLUMNS, "out_of_memory"])
        table = pd.concat(found, ignore_index=True)
        groups = [c for c in table.columns if c not in ("report", *SWEEP_COLUMNS, "out_of_memory")]
        return table[["report", *groups, *SWEEP_COLUMNS, "out_of_memory"]].astype(object).replace({np.nan: None})

    def sweep_plot(self, x: HyperParameter | str | None = None, lines: HyperParameter | str | None = None,
                   y: str | None = None, per: HyperParameter | str | None = None,
                   log_axes: Sequence[HyperParameter | str] = (), title: str | None = None) -> Figure:
        """`y` over a swept value (:meth:`sweep`): a line per value of
        `lines`, a slider per other swept value and group, a cell per report
        (if several).

        Args:
            x: The swept value along x (a hyperparameter or its name); the
                first of the sweep if None.
            lines: The swept value with a line per value; the second of the
                sweep if it has at most `MAX_LINES` values, else none.
            y: ``"seconds_per_unit"`` or ``"peak_bytes"``; a Selector of
                both if None.
            per: A swept value to divide `y` by, e.g. the batch size for the
                time per sample.
            log_axes: Swept values (or `y`) on a log axis.
            title: The title of the figure."""
        table, names = self._swept()
        x_name = _name(x, names) if x is not None else names[0]
        line_name = _name(lines, names) if lines is not None else next(
            (n for n in names if n != x_name and table[n].nunique() <= MAX_LINES), None)
        columns = [y] if y is not None else [c for c in SWEEP_COLUMNS if c in table]
        if per is not None:
            divisor = _name(per, names)
            table = table.assign(**{f"{c} per {divisor}": table[c].astype(float) / table[divisor].astype(float)
                                    for c in columns})
            columns = [f"{c} per {divisor}" for c in columns]
        others = [c for c in table.columns if c not in (x_name, line_name, *SWEEP_COLUMNS) and c not in columns]
        controls = _controls(table, others) + ([OverlayAxis(line_name)] if line_name is not None else [])
        plot = TableLine(table, x=x_name, y=columns[0] if len(columns) == 1 else Selector(columns),
                         log_columns=[_name(a, names) for a in log_axes], controls=controls, title=title)
        return Figure(plot)

    def sweep_heatmap(self, x: HyperParameter | str, y: HyperParameter | str, color: str | None = None,
                      log_axes: Sequence[HyperParameter | str] = (), title: str | None = None) -> Figure:
        """`color` over two swept values (:meth:`sweep`), a rectangle per
        combination; a combination that ran out of memory stays empty. A
        slider per other swept value and group, a cell per report (if
        several).

        Args:
            x, y: The swept values along x and y (hyperparameters or their
                names).
            color: ``"seconds_per_unit"`` or ``"peak_bytes"``; a Selector of
                both if None.
            log_axes: Swept values on a log axis (their rectangles in log
                space).
            title: The title of the figure."""
        table, names = self._swept()
        x_name, y_name = _name(x, names), _name(y, names)
        others = [c for c in table.columns if c not in (x_name, y_name, *SWEEP_COLUMNS)]
        columns = [color] if color is not None else [c for c in SWEEP_COLUMNS if c in table]
        plot = TableHeatMap(table, x=x_name, y=y_name, color=columns[0] if len(columns) == 1 else Selector(columns),
                            bins_x=table[x_name].nunique(), bins_y=table[y_name].nunique(),
                            log_columns=[_name(a, names) for a in log_axes], controls=_controls(table, others), title=title)
        return Figure(plot)

    def _swept(self) -> tuple[pd.DataFrame, list[str]]:
        """The measured combinations of :meth:`sweep` (numbers as floats)
        and the swept names, in the order of the reports."""
        table = self.sweep()
        if table.empty:
            raise ValueError("The reports hold no sweep.")
        table = table[~table.out_of_memory.astype(bool)].drop(columns="out_of_memory").dropna(axis=1, how="all")
        names = list(dict.fromkeys(n for report in self.reports for n in report.parameters if n in table))
        for column in table.columns.drop("report"):
            numbers = pd.to_numeric(table[column], errors="coerce")
            if numbers.notna().sum() == table[column].notna().sum():
                table[column] = numbers
        return table.reset_index(drop=True), names

    def compare(self, a: str, b: str) -> pd.DataFrame:
        """The differences of report `b` to report `a` (labels), per
        component and node (time per unit, mean over the groups) and per
        part of the memory (first recorded unit of each group, mean):
        ``part``, ``quantity`` (``host_seconds``, ``device_seconds`` or
        ``bytes``), ``a``, ``b``, ``difference`` (b - a)."""
        pair = self.filter(report=[a, b])
        pair._warn_on_hardware()
        components = pair.components()
        found = []
        if not components.empty:
            components = components.assign(part=[component if label is None else f"{component}:{label}"
                                                 for component, label in zip(components.component, components.label)])
            for quantity in ("host_seconds", "device_seconds"):
                found.append(components.pivot_table(index="part", columns="report", values=quantity, aggfunc="mean")
                             .reset_index().assign(quantity=quantity))
        memory = pair.memory_details()
        if "unit" in memory:
            memory = memory[memory.unit.notna()]
            keys = [c for c in memory.columns if c not in _MEMORY_COLUMNS]
            firsts = memory.drop_duplicates(keys)
            long = firsts.melt(id_vars=["report"], value_vars=["peak", "eager_peak", "resident", *MEMORY_PARTS],
                               var_name="part", value_name="bytes").dropna(subset=["bytes"])
            if not long.empty:
                long["bytes"] = long.bytes.astype(float)
                found.append(long.pivot_table(index="part", columns="report", values="bytes", aggfunc="mean")
                             .reset_index().assign(quantity="bytes"))
        if not found:
            return pd.DataFrame(columns=["part", "quantity", "a", "b", "difference"])
        table = pd.concat(found, ignore_index=True).rename(columns={a: "a", b: "b"})
        for column in ("a", "b"):
            if column not in table:
                table[column] = np.nan
        table["difference"] = table.b - table.a
        return table[["part", "quantity", "a", "b", "difference"]].reset_index(drop=True)

    def tradeoff(self, minimize_accuracy: bool = True) -> pd.DataFrame:
        """Time against accuracy of the reports with an accuracy, per group
        (:meth:`summary`), and whether a run is on the Pareto front (no other
        is faster and at least as accurate, or more accurate and at least
        as fast): ``on_front``.

        Args:
            minimize_accuracy: Whether a lower accuracy is better (an
                error), else a higher one."""
        summary = self.summary()
        table = summary[summary.accuracy.notna() & summary.seconds_per_unit.notna()].reset_index(drop=True)
        self._warn_on_hardware()
        time = table.seconds_per_unit.astype(float).to_numpy()
        accuracy = table.accuracy.astype(float).to_numpy() * (1 if minimize_accuracy else -1)
        dominated = [bool(((time <= t) & (accuracy <= a) & ((time < t) | (accuracy < a))).any())
                     for t, a in zip(time, accuracy)]
        return table.assign(on_front=[not d for d in dominated])

    def tradeoff_plot(self, minimize_accuracy: bool = True, log_axes: Sequence[str] = (),
                      title: str | None = None) -> Figure:
        """A marker per run of :meth:`tradeoff`: time per unit over the
        accuracy, colored by whether it is on the Pareto front."""
        table = self.tradeoff(minimize_accuracy)[["report", "accuracy", "seconds_per_unit", "on_front"]]
        plot = TableScatter(table.astype({"accuracy": float, "seconds_per_unit": float}), x="accuracy",
                            y="seconds_per_unit", color="on_front", log_columns=list(log_axes), title=title)
        return Figure(plot)

    # --- internals -----------------------------------------------------------

    def _tables(self, measurement: type[Measurement]) -> list[tuple[str, pd.DataFrame]]:
        """The table of `measurement` of each report measured with it, by
        the report's label."""
        return [(report.label, report.table(measurement)) for report in self.reports
                if report.tables.get(measurement.name)]

    def _traced(self, variant: int | None) -> list[tuple[str, pd.DataFrame]]:
        """The `Trace` tables, of the units of `variant` only, if given."""
        return (self if variant is None else self.filter(variant=variant))._tables(Trace)

    def _warn_on_hardware(self) -> None:
        hardware = {tuple(report.environment.hardware().items()) for report in self.reports}
        if len(hardware) > 1:
            logger.warning("The reports ran on different hardware, their measurements are not comparable: %s.",
                           ", ".join(f"{r.label}: {r.environment.hardware()}" for r in self.reports))


#: The columns of a traced unit (`_units`) after those naming its group.
_UNIT_COLUMNS = ("unit", "sequence", "seconds", "compile", "variant")
#: The columns of a timeline after those naming its group.
_TIMELINE_COLUMNS = ("unit", "lane", "part", "name", "component", "label", "path", "start", "end", "on_device")
#: The device lanes of a timeline, after the host threads.
_COMPUTES, _COPIES = "GPU · computes", "GPU · copies"


def _units(trace: pd.DataFrame) -> pd.DataFrame:
    """Per traced unit of a report (group, ``unit``): its ``sequence`` of
    host scope paths, ``seconds`` on the host, ``compile`` and
    ``variant`` (per group, 0 the most frequent)."""
    keys = Trace.group_columns(trace)
    host = trace[~trace.on_device.astype(bool) & ~trace.carried.astype(bool)].sort_values("start")
    units = _by(keys + ["unit"], host, lambda rows: {
        "sequence": tuple(rows.path[rows.path != ""]),
        "seconds": float((rows.end - rows.start)[rows.path == ""].iloc[0]),
        "compile": bool(rows["compile"].iloc[0]),
    })
    variants = pd.Series(0, index=units.index)
    for _, rows in _grouped(units, keys):
        kinds = rows.groupby(["sequence", "compile"], sort=False).unit.agg(["size", "min"])
        order = {kind: index for index, kind in enumerate(
            kinds.sort_values(["size", "min"], ascending=[False, True]).index)}
        variants[rows.index] = [order[kind] for kind in zip(rows.sequence, rows.compile)]
    return units.assign(variant=variants)


def _components(trace: pd.DataFrame) -> pd.DataFrame:
    """Time per unit per group, component and node of a report's trace
    (`ResourceAnalyzer.components`)."""
    keys = Trace.group_columns(trace)
    trace = trace.assign(seconds=trace.end - trace.start, component=trace.component.fillna(UNIT),
                         label=trace.label.fillna(""))
    host = trace[~trace.on_device.astype(bool) & ~trace.carried.astype(bool)]
    inclusive = host.groupby(keys + ["unit", "lane", "path", "component", "label"]).seconds.sum().reset_index()
    inclusive["parent"] = inclusive.path.map(lambda p: p.rsplit("/", 1)[0] if "/" in p else ("" if p else None))
    inner = inclusive.groupby(keys + ["unit", "lane", "parent"]).seconds.sum()
    inner.index = inner.index.set_names("path", level="parent")
    host = inclusive.join(inner.rename("inner"), on=keys + ["unit", "lane", "path"])
    host["host_seconds"] = host.seconds - host.inner.fillna(0.0)
    device = trace[trace.on_device.astype(bool)]
    device = device.assign(device_seconds=device.seconds / device.shared)
    per = keys + ["component", "label"]
    table = pd.merge(host.groupby(per).host_seconds.sum().reset_index(),
                     device.groupby(per).device_seconds.sum().reset_index(), on=per, how="outer").fillna(0.0)
    units = trace.groupby(keys).unit.nunique() if keys else pd.Series([trace.unit.nunique()])
    count = table.join(units.rename("units"), on=keys).units if keys else units.iloc[0]
    table[["host_seconds", "device_seconds"]] = table[["host_seconds", "device_seconds"]].div(count, axis=0)
    table["label"] = table.label.replace({"": None})
    return table.sort_values(keys + ["host_seconds"], ascending=[True] * len(keys) + [False], ignore_index=True)


def _timeline(trace: pd.DataFrame, variant: int) -> pd.DataFrame:
    """The timeline of the typical unit of `variant` per group of a
    report's trace (`ResourceAnalyzer.timeline`)."""
    keys = Trace.group_columns(trace)
    found = []
    for key, rows, unit, origin in _typical_units(trace, variant):
        group = dict(zip(keys, _tuple(key)))
        own = rows[rows.unit == unit]
        last = max(own.end.max(), origin)
        kernels = rows[rows.on_device.astype(bool)].drop_duplicates(["lane", "name", "start", "end"])
        kernels = kernels[(kernels.end > origin) & (kernels.start < last)]
        copies = kernels["copy"].map(lambda c: isinstance(c, str))
        kernels = kernels.assign(
            part=[_part(c, b) if u == unit else TimelinePart.OTHER_UNIT.value
                  for c, b, u in zip(kernels.component, kernels.backward, kernels.unit)],
            lane=np.where(copies, _COPIES, _COMPUTES),
            name=np.where(copies, kernels["copy"], kernels.name))
        host = rows[~rows.on_device.astype(bool) & (rows.end > origin) & (rows.start < last)]
        host = _innermost(host)
        host = host.assign(part=host.part.where(host.unit == unit, TimelinePart.OTHER_UNIT.value),
                           start=host.start.clip(lower=origin), end=host.end.clip(upper=last))
        host = host[host.end > host.start]
        parts = [host.assign(**group),
                 kernels[keys + list(_TIMELINE_COLUMNS)]]
        found.extend(p.assign(start=p.start - origin, end=p.end - origin) for p in parts if not p.empty)
    return pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=[*_TIMELINE_COLUMNS])


def _timeline_memory(trace: pd.DataFrame, variant: int) -> pd.DataFrame:
    """The memory over the typical unit of `variant` per group of a
    report's trace (`ResourceAnalyzer.timeline_memory`)."""
    keys = Trace.group_columns(trace)
    found = []
    for key, rows, unit, origin in _typical_units(trace, variant):
        own = rows[rows.unit == unit]
        last = max(own.end.max(), origin)
        read = rows[rows.host_memory_start.notna() & (rows.end >= origin) & (rows.start <= last)]
        points = pd.concat([
            pd.DataFrame({"time": read.start, "memory": read.memory_start, "host_memory": read.host_memory_start}),
            pd.DataFrame({"time": read.end, "memory": read.memory_end, "host_memory": read.host_memory_end}),
        ]).sort_values("time", kind="stable")
        points = points[(points.time >= origin) & (points.time <= last)]
        points = pd.concat([points, points.iloc[-1:].assign(time=last)])  # the last reading holds to the end
        found.append(points.assign(time=points.time - origin, unit=unit, **dict(zip(keys, _tuple(key)))))
    return pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=["unit", "time", "memory",
                                                                                 "host_memory"])


def _typical_units(trace: pd.DataFrame, variant: int):
    """Per group of a report's trace: (key, its rows, its typical unit of
    `variant`, the unit's start on the host). The typical unit has the
    median time on the host among those whose neighbours were traced too
    (the previous unit's kernels may still run, the next unit's work may
    start), else among those whose previous unit was, else among all."""
    keys = Trace.group_columns(trace)
    units = _units(trace)
    for key, rows in _grouped(trace, keys):
        group = dict(zip(keys, _tuple(key)))
        members = units[np.logical_and.reduce([units[k] == v for k, v in group.items()] + [np.ones(len(units), bool)])]
        traced = set(members.unit)
        members = members[members.variant == variant]
        if members.empty:
            continue
        for inner in (members[(members.unit - 1).isin(traced) & (members.unit + 1).isin(traced)],
                      members[(members.unit - 1).isin(traced)]):
            if not inner.empty:
                members = inner
                break
        unit = members.sort_values("seconds").unit.iloc[(len(members) - 1) // 2]
        whole = rows[(rows.unit == unit) & ~rows.on_device.astype(bool) & ~rows.carried.astype(bool)
                     & (rows.path == "")]
        yield key, rows, unit, whole.start.iloc[0]


def _part(component: Any, backward: Any) -> str:
    """The `TimelinePart` value of a row of a trace: its component (a value
    of `Component`, None outside every component) and whether it is of a
    backward pass."""
    return TimelinePart.of(Component(component) if isinstance(component, str) else None, backward is True).value


def _innermost(host: pd.DataFrame) -> pd.DataFrame:
    """The innermost scope of each host thread at each time, as intervals
    in the thread's lane (``"CPU · <thread>"``); work carried to a thread
    is innermost there."""
    found = []
    for lane, rows in host.groupby("lane", sort=False):
        depth = rows.path.map(lambda p: p.count("/") + bool(p)) + rows.carried.astype(bool) * 1000
        rows = rows.assign(depth=depth)
        name = "CPU · " + lane.removeprefix("host").strip() if lane != "host" else "CPU"
        bounds = sorted(set(rows.start) | set(rows.end))
        current = None
        for a, b in zip(bounds, bounds[1:]):
            covering = rows[(rows.start <= a) & (rows.end >= b)]
            if covering.empty:
                current = None
                continue
            row = covering.loc[covering.depth.idxmax()]
            if current is not None and current["source"] == row.name:
                current["end"] = b
                continue
            current = {"unit": row.unit, "lane": name, "part": _part(row.component, False), "name": row["name"],
                       "component": row.component, "label": row.label, "path": row.path, "start": a, "end": b,
                       "on_device": False, "source": row.name}
            found.append(current)
    return pd.DataFrame(found, columns=[*_TIMELINE_COLUMNS, "source"]).drop(columns="source")


def _lane_order(lane: str) -> tuple[int, str]:
    """The position of a lane in a timeline plot: the host's main thread,
    its other threads, then the device's kernels and copies."""
    return {_COMPUTES: 2, _COPIES: 3}.get(lane, 0 if lane.endswith("MainThread") else 1), lane


def _steps(points: pd.DataFrame, column: str) -> pd.DataFrame:
    """`points` (``time``, `column`) as a step line in ms and MiB: each
    value holds until the next is read."""
    points = points.sort_values("time", kind="stable")
    held = points.assign(**{column: points[column].shift(1)}).iloc[1:]
    line = pd.concat([held, points.iloc[1:], points.iloc[:1]]).sort_values("time", kind="stable")
    return line.assign(time=line.time * 1e3, **{column: line[column].astype(float) / 2**20})


def _by(keys: list[str], table: pd.DataFrame, values: Callable[[pd.DataFrame], dict[str, Any]]) -> pd.DataFrame:
    """A row per group of `table` by `keys` (one group without keys): the
    keys and `values` of its rows."""
    groups = _grouped(table, keys) if keys or len(table) else []
    return pd.DataFrame([dict(zip(keys, _tuple(key))) | values(rows) for key, rows in groups],
                        columns=None if len(table) else keys)


def _joined_frames(frames: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    """The frames of the reports one below the other, `report` first; the
    `columns` where there are none."""
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=columns)
    order = list(dict.fromkeys(c for frame in frames for c in frame.columns))
    table = pd.concat([frame.dropna(axis=1, how="all") for frame in frames], ignore_index=True).reindex(columns=order)
    return table[["report", *[c for c in order if c != "report"]]]


def _joined(tables: list[tuple[str, pd.DataFrame]], columns: list[str]) -> pd.DataFrame:
    return _joined_frames([rows.assign(report=report) for report, rows in tables], columns)


def _share(part: float, whole: float) -> float | None:
    return part / whole if whole else None


#: The columns of the memory table that are no keys of its rows.
_MEMORY_COLUMNS = ("unit", "eager_peak", "resident", "peak", *MEMORY_PARTS)


def _grouped(table: pd.DataFrame, keys: list[str]):
    """`table` grouped by `keys`, keeping groups with missing values; without
    keys one group of the whole table."""
    if not keys:
        return [((), table)]
    return table.groupby(keys, dropna=False, sort=False)


def _tuple(key: Any) -> tuple:
    return key if isinstance(key, tuple) else (key,)


def _accepts(value: Any) -> Callable[[Any], bool]:
    """Whether a value is `value` or in it (a collection, not a string)."""
    if isinstance(value, Collection) and not isinstance(value, str):
        return lambda v: v in value
    return lambda v: v == value


def _name(key: HyperParameter | str, names: Collection[str]) -> str:
    """The column of a swept hyperparameter among the swept `names`, given
    by itself or its name.

    Raises:
        ValueError: If several swept ones have its name: the report knows
            them by the names of the columns only.
    """
    if not isinstance(key, HyperParameter):
        return key
    if f"{key.name}_2" in names:
        raise ValueError(f"Several swept hyperparameters are named {key.name!r}; give the column, one of {list(names)}.")
    return key.name


def _controls(table: pd.DataFrame, keys: list[str]) -> list[ControlAxis]:
    """A cell per report (if several), a slider per other group column."""
    controls: list[ControlAxis] = []
    for key in keys:
        if key == "report":
            if table.report.nunique() > 1:
                controls.append(FacetAxis("report"))
        elif table[key].notna().all() and table[key].nunique() > 1:
            controls.append(SliderAxis(key))
    return controls
