"""Test matrix of measurements of functions: measurement × backend × device.

- `Timing`: a row per window (compile units alone), the units add up.
- `PeakMemory`: a function that allocates a known size raises the peak by
  that size on a GPU; on the CPU no backend reports memory.
- `sweep`: a row group per combination of the grid's values, a column
  per name; a combination that runs out of memory is named in the report
  and the sweep goes on.
- A report saves and loads unchanged.
- Misuse raises ValueError: a measurement used twice, two of one kind,
  values of several backends in one unit.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from backend_registry import BACKEND_PARAMS

from qewton.analyzers import PeakMemory, ResourceReport, Timing, UnitValues, analyze, sweep
from qewton.config import load, save
from qewton.config import dtypes as qd
from qewton.config.devices import cpu, cuda

DEVICES = [cpu] + ([cuda(0)] if torch.cuda.is_available() else [])

#: Bytes a unit allocates in the memory cases: 64 MiB of float32.
ALLOCATED = 64 * 2**20
SHAPE = (ALLOCATED // 4,)

#: Units, window and warmup of the timing case, and the rows they give:
#: (units, compile) per row.
TIMING_RUN = {"warmup": 2, "units": 25, "window": 10}
TIMING_ROWS = [(1, True), (1, True), (10, False), (10, False), (5, False)]


def matmul_of(backend, device, n: int = 64):
    """A function computing on `device`, placed as a node's call is."""
    a = backend.build_tensor(np.ones((n, n)), qd.Float32, device)

    def matmul():
        with backend.placed((a,)):
            return backend.math.matmul(a, a)

    return matmul


@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_timing_rows_per_window(backend, device):
    timing = Timing(window=TIMING_RUN["window"])
    report = analyze(matmul_of(backend, device), [timing], warmup=TIMING_RUN["warmup"], units=TIMING_RUN["units"])
    table = report.table(Timing)
    assert list(zip(table.units, table.compile)) == TIMING_ROWS
    assert (table.seconds_per_unit > 0).all()
    assert report.environment.device == repr(device)


@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_peak_memory_of_a_known_allocation(backend, device):
    allocate = lambda: backend.math.zeros(SHAPE, qd.Float32, device)  # noqa: E731
    report = analyze(allocate, [PeakMemory()], units=3)
    (row,) = report.table(PeakMemory).to_dict("records")
    if device == cpu:
        assert row["peak_bytes"] is None and row["in_use_bytes"] is None
        return
    if row["peak_bytes"] is None:  # a peak that cannot be reset and did not rise
        assert not backend.profile.reset_peak(device)
        assert backend.profile.memory(device).peak >= row["in_use_bytes"] + ALLOCATED
        return
    assert row["peak_bytes"] - row["in_use_bytes"] == pytest.approx(ALLOCATED, rel=0.1)


@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_sweep_rows_per_combination(backend, device):
    report = sweep(lambda v: matmul_of(backend, device, v["n"] * v["k"]), {"n": [8, 16], "k": [1, 2]},
                   [Timing(), PeakMemory()], units=3)
    assert report.table(Timing).groupby(["n", "k"]).units.sum().to_dict() == {
        (8, 1): 4, (8, 2): 4, (16, 1): 4, (16, 2): 4}
    assert report.table(PeakMemory)[["n", "k"]].values.tolist() == [[8, 1], [8, 2], [16, 1], [16, 2]]
    assert report.parameters == ("n", "k") and report.out_of_memory == []


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_sweep_names_where_memory_runs_out(backend):
    if backend.__name__ == "NumPyBackend":
        pytest.skip("NumPy has no GPU")
    too_large = 2**40 // 4  # 1 TiB of float32

    def allocate_of(values):
        return lambda: backend.math.zeros((values["n"],), qd.Float32, cuda(0))

    report = sweep(allocate_of, {"n": [1024, too_large, 2048]}, [Timing()], units=1)
    assert report.out_of_memory == [{"n": too_large}]
    assert set(report.table(Timing)["n"]) == {1024, 2048}


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_report_saves_and_loads(backend, tmp_path):
    report = analyze(matmul_of(backend, cpu), [Timing(), PeakMemory()], units=3, label="matmul", accuracy=0.5)
    save(report, tmp_path / "report")
    loaded = load(tmp_path / "report")
    assert isinstance(loaded, ResourceReport)
    assert (loaded.label, loaded.accuracy, loaded.tables) == (report.label, report.accuracy, report.tables)
    assert loaded.environment.describe() == report.environment.describe()


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_misuse_raises(backend):
    f = matmul_of(backend, cpu)
    used = Timing()
    analyze(f, [used], units=1)
    with pytest.raises(ValueError, match="new measurements"):
        analyze(f, [used], units=1)
    with pytest.raises(ValueError, match="one measurement of each kind"):
        analyze(f, [Timing(), Timing()], units=1)
    with pytest.raises(ValueError, match="several backends"):
        UnitValues([backend.build_tensor(np.ones(2)), torch.ones(2), np.ones(2)]).backend


def test_a_unit_without_backend_values_is_timed_on_the_host():
    report = analyze(lambda: None, [Timing(), PeakMemory()], units=2)
    assert report.table(Timing).units.sum() == 3
    assert report.table(PeakMemory).peak_bytes.tolist() == [None]
    assert report.environment.backend is None
