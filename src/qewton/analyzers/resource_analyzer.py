"""The ResourceAnalyzer: tables and plots of the reports of measured runs."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qewton.analyzers.measurements import Measurement, MemorySplit, PeakMemory, Timing, Trace
from qewton.analyzers.report import ResourceReport
from qewton.config.saving.callables import load, save
from qewton.visualization.axes import ControlAxis, FacetAxis, OverlayAxis, Selector, SliderAxis
from qewton.visualization.figure import Figure
from qewton.visualization.plots.table import TableBar, TableLine, TableScatter

logger = logging.getLogger(__name__)

#: The component of time outside every scope of a unit (host) or of
#: kernels attributed to the unit only (device).
UNIT = "unit"
#: The lane and component of the times the device computes nothing within
#: a unit, in a timeline.
IDLE = "idle"
#: The parts of the memory of a unit, stacked in this order in a plot.
MEMORY_PARTS = ("parameters", "optimizer_state", "other_resident", "data", "nodes", "working")
#: The columns of a sweep over its size.
SWEEP_COLUMNS = ("seconds_per_unit", "seconds_per_sample", "samples_per_second", "peak_bytes")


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
            reports.append(ResourceReport(report.label, report.environment, tables, report.accuracy, report.stopped,
                                          report.size))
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
        columns = ["report", "backend", "device", "seconds_per_unit", "compile_seconds", "peak_bytes", "device_busy",
                   "accuracy"]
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
        """A typical unit of `variant` per report and group: the one with
        the median time on the host. Its intervals, host scopes and device
        kernels, in seconds since it started: ``unit``, ``lane`` (a device
        stream, or the host with the depth of the scope, ``"host 0"`` the
        unit, ``"host 1"`` the scopes in it, ...), ``name``,
        ``component``, ``label``, ``path``, ``start``, ``end``,
        ``on_device``; on a GPU also the times the device computes
        nothing (lane and component ``"idle"``)."""
        found = [_timeline(trace).assign(report=report) for report, trace in self._traced(variant)]
        return _joined_frames(found, ["report", *_TIMELINE_COLUMNS])

    def timeline_plot(self, variant: int = 0, title: str | None = None) -> Figure:
        """The typical unit of `variant` (:meth:`timeline`): a lane per depth
        of the host scopes and per device stream, an interval per scope and kernel colored
        by its component, the device's idle times in a lane of their own;
        a cell per report, a slider per column naming the groups."""
        table = self.timeline(variant)
        keys = [c for c in table.columns if c not in _TIMELINE_COLUMNS]
        plot = TableBar(table, x="end", y="lane", start="start", horizontal=True, color="component",
                        controls=_controls(table, keys), title=title)
        return Figure(plot)

    def export_trace(self, path: str | Path) -> None:
        """Writes the traced units in the trace event format (JSON), for
        viewers such as ui.perfetto.dev or ``chrome://tracing``: a process
        per report and group, a thread per lane; each event names its
        scope paths and components."""
        events = []
        for report, trace in self._tables(Trace):
            keys = Trace.group_columns(trace)
            for key, rows in (_grouped(trace, keys) if keys else [((), trace)]):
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
        """The memory per report and group (bytes): ``peak`` of the real run
        (`PeakMemory`), and per unit recorded by `MemorySplit` its
        ``eager_peak`` and parts (:meth:`MemorySplit.parts`: resident,
        parameters, optimizer state, other resident, data, nodes,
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
                units = pd.DataFrame([{k: row[k] for k in keys + ["unit"]} | {"eager_peak": _value(row["peak_bytes"])}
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
        table = self.memory()
        table = table[table.unit.notna()]
        if table.empty:
            raise ValueError("No report holds a memory split: measure with MemorySplit on a device that reports "
                             "its memory (a GPU).")
        keys = [c for c in table.columns if c not in ("unit", "eager_peak", "resident", "peak", *MEMORY_PARTS)]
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
        """Per report of a sweep and size (:attr:`ResourceReport.size`):
        ``size``, ``seconds_per_unit``, ``seconds_per_sample``,
        ``samples_per_second``, ``peak_bytes``; ``stopped`` where the sweep
        ended at that size (out of memory)."""
        summary = self.summary()
        found = []
        for report in self.reports:
            if report.size is None:
                continue
            for row in summary[summary.report == report.label].to_dict("records"):
                size, seconds = float(row[report.size]), row["seconds_per_unit"]
                found.append({"report": report.label, "size": size, "seconds_per_unit": seconds,
                              "seconds_per_sample": None if seconds is None else seconds / size,
                              "samples_per_second": None if not seconds else size / seconds,
                              "peak_bytes": row["peak_bytes"], "stopped": False})
            if report.stopped is not None:
                found.append({"report": report.label, "size": float(report.stopped[report.size]), "stopped": True})
        self._warn_on_hardware()
        return pd.DataFrame(found, columns=["report", "size", *SWEEP_COLUMNS, "stopped"])

    def sweep_plot(self, column: str | None = None, log_axes: Sequence[str] = ("size",),
                   title: str | None = None) -> Figure:
        """A line per report over the size of its sweep (:meth:`sweep`):
        `column`, or a Selector of the time per unit, per sample, the
        throughput and the peak."""
        table = self.sweep()
        table = table[~table.stopped].drop(columns="stopped").dropna(axis=1, how="all")
        columns = [c for c in SWEEP_COLUMNS if c in table]
        y = column if column is not None else Selector(columns)
        plot = TableLine(table, x="size", y=y, log_columns=list(log_axes),
                         controls=[OverlayAxis("report")] if table.report.nunique() > 1 else [], title=title)
        return Figure(plot)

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
        memory = pair.memory()
        if "unit" in memory:
            memory = memory[memory.unit.notna()]
            keys = [c for c in memory.columns if c not in ("unit", "eager_peak", "resident", "peak", *MEMORY_PARTS)]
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
_TIMELINE_COLUMNS = ("unit", "lane", "name", "component", "label", "path", "start", "end", "on_device")


def _units(trace: pd.DataFrame) -> pd.DataFrame:
    """Per traced unit of a report (group, ``unit``): its ``sequence`` of
    host scope paths, ``seconds`` on the host, ``compile`` and
    ``variant`` (per group, 0 the most frequent)."""
    keys = Trace.group_columns(trace)
    host = trace[~trace.on_device.astype(bool)].sort_values("start")
    units = _by(keys + ["unit"], host, lambda rows: {
        "sequence": tuple(rows.path[rows.path != ""]),
        "seconds": float((rows.end - rows.start)[rows.path == ""].iloc[0]),
        "compile": bool(rows["compile"].iloc[0]),
    })
    variants = pd.Series(0, index=units.index)
    for _, rows in (_grouped(units, keys) if keys else [((), units)]):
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
    host = trace[~trace.on_device.astype(bool)]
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


def _timeline(trace: pd.DataFrame) -> pd.DataFrame:
    """The typical unit per group of a report's trace
    (`ResourceAnalyzer.timeline`)."""
    keys = Trace.group_columns(trace)
    units = _units(trace)
    found = []
    for key, rows in (_grouped(trace, keys) if keys else [((), trace)]):
        group = dict(zip(keys, _tuple(key)))
        members = units[np.logical_and.reduce([units[k] == v for k, v in group.items()] + [np.ones(len(units), bool)])]
        unit = members.sort_values("seconds").unit.iloc[(len(members) - 1) // 2]
        rows = rows[rows.unit == unit]
        whole = rows[~rows.on_device.astype(bool) & (rows.path == "")].iloc[0]
        rows = rows.drop_duplicates(["lane", "name", "start", "end"]).assign(
            start=lambda r: r.start - whole.start, end=lambda r: r.end - whole.start,
            component=lambda r: r.component.fillna(UNIT))
        depth = rows.path.map(lambda p: p.count("/") + bool(p))
        lane = rows.lane.where(rows.on_device.astype(bool), rows.lane + " " + depth.astype(str))
        rows = rows.assign(depth=depth, lane=lane).sort_values(["on_device", "depth", "start"])
        found.append(rows[keys + list(_TIMELINE_COLUMNS)])
        found.append(_idle(rows, whole.end - whole.start, group | {"unit": unit}))
    return pd.concat([f for f in found if not f.empty], ignore_index=True)


def _by(keys: list[str], table: pd.DataFrame, values: Callable[[pd.DataFrame], dict[str, Any]]) -> pd.DataFrame:
    """A row per group of `table` by `keys` (one group without keys): the
    keys and `values` of its rows."""
    groups = _grouped(table, keys) if keys else ([((), table)] if len(table) else [])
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


def _value(value: Any) -> Any:
    """`value`, None for a missing one (NaN)."""
    return None if value is None or value != value else value


def _grouped(table: pd.DataFrame, keys: list[str]):
    """`table` grouped by `keys`, keeping groups with missing values."""
    return table.groupby(keys, dropna=False, sort=False)


def _tuple(key: Any) -> tuple:
    return key if isinstance(key, tuple) else (key,)


def _accepts(value: Any) -> Callable[[Any], bool]:
    """Whether a value is `value` or in it (a collection, not a string)."""
    if isinstance(value, Collection) and not isinstance(value, str):
        return lambda v: v in value
    return lambda v: v == value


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


def _idle(rows: pd.DataFrame, end: float, group: dict[str, Any]) -> pd.DataFrame:
    """The times within a unit (from 0 to the later of `end` and its last
    kernel) the device computes nothing; none without kernels."""
    kernels = rows[rows.on_device.astype(bool)].sort_values("start")
    if kernels.empty:
        return pd.DataFrame()
    gaps, last = [], 0.0
    for start, stop in zip(kernels.start, kernels.end):
        if start > last:
            gaps.append((last, start))
        last = max(last, stop)
    if max(end, last) > last:
        gaps.append((last, end))
    return pd.DataFrame([group | {"lane": IDLE, "name": IDLE, "component": IDLE, "label": None, "path": "",
                                  "start": a, "end": b, "on_device": True} for a, b in gaps])
