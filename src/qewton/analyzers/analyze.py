"""Measuring calls of a function: `analyze` for one function, `sweep` for one
function per size."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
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
    f_of_size: Callable[[Any], Callable[[], Any]],
    sizes: Iterable[Any],
    measurements: Sequence[Measurement],
    *,
    size: str = "size",
    warmup: int = 1,
    units: int = 10,
    label: str = "",
    accuracy: float | None = None,
) -> ResourceReport:
    """Measures a function for each of `sizes`, as :func:`analyze` does, e.g.
    an evaluation over batch sizes. A size whose function runs out of
    device memory ends the sweep; the report names it (`stopped`) and holds
    no rows of it.

    Args:
        f_of_size: The function for one size, e.g. an evaluation on a batch
            of that size; the user decides what the size is.
        sizes: The sizes, in the order they are measured.
        measurements: What to measure; each a new one.
        size: The name of the size column in the tables, e.g.
            ``"batch_size"``.
        warmup, units, label, accuracy: As for :func:`analyze`, per size.

    Returns:
        ResourceReport: A table per measurement with a row group per size.
    """
    _check_run(measurements, warmup, units)
    last = UnitValues((), None, None)
    stopped = None
    for value in sizes:
        try:
            last = _measure_group(f_of_size(value), measurements, {size: value}, warmup, units)
        except Exception as error:  # noqa: BLE001 - only running out of memory ends a sweep
            if not any(backend.profile.is_out_of_memory(error) for backend in registered_backends()):
                raise
            logger.warning("The sweep %r ran out of device memory at %s = %s; it ends there.", label, size, value)
            for measurement in measurements:
                measurement.rows = [row for row in measurement.rows if row.get(size) != value]
            stopped = {size: value, "reason": "out of memory"}
            break
    return ResourceReport(
        label, Environment.of(last.backend, last.device), _tables(measurements), accuracy, stopped
    )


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
    values = UnitValues((), None, None)
    for index in range(warmup + units):
        compile = index < warmup
        for measurement in measurements:
            measurement.unit_started()
        values = UnitValues.of(f())
        for measurement in measurements:
            measurement.unit_ended(values, compile)
    for measurement in measurements:
        measurement.end_group(values)
    return values


def _tables(measurements: Sequence[Measurement]) -> dict[str, list[dict[str, Any]]]:
    return {measurement.name: measurement.rows for measurement in measurements}
