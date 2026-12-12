"""Measuring calls of a function: `analyze` for one function, `sweep` for one
function per combination of values."""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from qewton.analyzers.measurements import Measurement, UnitValues
from qewton.analyzers.report import Environment, ResourceReport
from qewton.backends import registered_backends

logger = logging.getLogger(__name__)


def analyze(
    f: Callable[[], Any],
    measurements: Sequence[Measurement],
    *,
    warmup: int = 1,
    units: int = 100,
    label: str = "",
    accuracy: float | None = None,
) -> ResourceReport:
    """Measures calls of `f`, e.g. an evaluation of a trained model
    (``lambda: graph.run(compiled=True)``), a classical solver or a native
    training step.

    `f` returns the values it computes (its backend values are waited for,
    also inside lists, tuples and dicts); a function that returns none is
    measured on the host only.

    Args:
        f: The function, called without arguments.
        measurements: What to measure, e.g. ``[Timing(), PeakMemory()]``;
            each a new one.
        warmup: Calls before the measured ones (compile units): the first
            call of a compiled function compiles.
        units: Measured calls.
        label: The name of the run in the report.
        accuracy: The accuracy of the method `f` computes, given by the
            user, to weigh against its time.

    Returns:
        ResourceReport: A table per measurement and the environment.
    """
    _check_run(measurements, warmup, units)
    last = _measure_group(f, measurements, {}, warmup, units)
    return ResourceReport(label, Environment.of(last.backend, last.device), _tables(measurements), accuracy)


def sweep(
    f_of_values: Callable[[dict[str, Any]], Callable[[], Any]],
    grid: Mapping[str, Sequence[Any]],
    measurements: Sequence[Measurement],
    *,
    warmup: int = 1,
    units: int = 10,
    label: str = "",
    accuracy: float | None = None,
) -> ResourceReport:
    """Measures a function for each combination of the values of `grid`, as
    :func:`analyze` does, e.g. an evaluation over batch sizes. A
    combination whose function runs out of device memory is named in the
    report (`out_of_memory`) and holds no rows; the sweep goes on.

    Args:
        f_of_values: The function for one combination (by name), e.g. an
            evaluation on a batch of ``values["batch_size"]``.
        grid: The values of each name, e.g. ``{"batch_size": [256,
            1024]}``; every combination is measured, the last name varying
            fastest. The names are columns of the tables.
        measurements: What to measure; each a new one.
        warmup, units, label, accuracy: As for :func:`analyze`, per
            combination.

    Returns:
        ResourceReport: A table per measurement with a row group per
            combination.
    """
    _check_run(measurements, warmup, units)
    last, out_of_memory = UnitValues(), []
    for values in combinations(grid):
        try:
            last = _measure_group(f_of_values(values), measurements, values, warmup, units)
        except Exception as error:  # noqa: BLE001 - only running out of memory is a result
            if not is_out_of_memory(error):
                raise
            logger.warning("The sweep %r ran out of device memory at %s.", label, values)
            for measurement in measurements:
                measurement.rows = [row for row in measurement.rows if any(row.get(k) != v for k, v in values.items())]
            out_of_memory.append(values)
    return ResourceReport(label, Environment.of(last.backend, last.device), _tables(measurements), accuracy,
                          tuple(grid), out_of_memory)


def combinations(grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Every combination of the values of `grid`, the last name varying
    fastest."""
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def is_out_of_memory(error: BaseException) -> bool:
    return any(backend.profile.is_out_of_memory(error) for backend in registered_backends())


def _check_run(measurements: Sequence[Measurement], warmup: int, units: int) -> None:
    if warmup < 0 or units < 1:
        raise ValueError(f"A run has warmup >= 0 and units >= 1, got warmup={warmup}, units={units}.")
    used = [type(measurement).__name__ for measurement in measurements if measurement.rows]
    if used:
        raise ValueError(f"Measure a run with new measurements; these already measured one: {', '.join(used)}.")
    if len({measurement.name for measurement in measurements}) < len(measurements):
        raise ValueError("A run is measured with one measurement of each kind.")


def _measure_group(
    f: Callable[[], Any], measurements: Sequence[Measurement], group: dict[str, Any], warmup: int, units: int
) -> UnitValues:
    """Runs `warmup` compile units and `units` measured units of `f` as one
    group; the values of the last unit."""
    for measurement in measurements:
        measurement.start_group(group)
    values = UnitValues()
    for index in range(warmup + units):
        compile = index < warmup
        for measurement in measurements:
            measurement.unit_started()
        values = UnitValues(f())
        for measurement in measurements:
            measurement.unit_ended(values, compile)
    for measurement in measurements:
        measurement.end_group(values)
    return values


def _tables(measurements: Sequence[Measurement]) -> dict[str, list[dict[str, Any]]]:
    return {measurement.name: measurement.rows for measurement in measurements}
