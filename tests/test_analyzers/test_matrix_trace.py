"""Test matrix of traces: backend × device × compilation (`Compilation`),
unit kind (training step, function call).

A data-driven FCN trains two phases with a `TraceCallback` (and a
`TrainingTimeCallback` after it, whose hook runs inside the unit); a
function is traced with `analyze`. Expected:

- every phase reports the units asked for, each with its host scopes
  (`HOST_SCOPES`; in a compiled step its parts are scopes of the
  program, not of the host);
- on a GPU, the kernels of a unit are attributed to the parts of the step
  (`DEVICE_COMPONENTS`, fewer where `DEVICE_COMPONENTS_OF` says), at least the share of device time in
  `ATTRIBUTED` below the step (the rest to the step: an XLA program runs
  cuBLAS kernels in a CUDA graph in an order that does not always tell
  which library call they belong to); the backward pass is told apart
  where the backend records it (`BACKWARD`);
- `device_busy` is a share in (0, 1] on a GPU, None on the CPU;
- the host scopes lie on the lane of their thread (``host MainThread``)
  with the host memory read at their bounds, the device memory too on a
  GPU; there the data (in host memory) is copied host→device, by a
  worker thread of its own where the backend copies in one (`WORKER`);
- a function call is a unit with its kernels on a GPU; NumPy has host
  scopes only; the copies of a `numpy_call` to the host and back are
  transfers; a torch kernel launched through the CUDA driver (a Triton
  kernel of `torch.compile`) is in its unit too;
- the trace starts after the skipped units; a run too short reports
  nothing;
- `Timing` marks the windows a trace ran in and leaves them out of its
  median.

Where a GPU exists, a torch trace keeps its profiling interface (CUPTI)
for the rest of the process, so JAX and TensorFlow record no kernels
after it: torch is traced in a process of its own there
(`in_own_process`).
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
import torch
from backend_registry import BACKEND_PARAMS, DL_BACKEND_PARAMS
from test_matrix_training_callbacks import PHASES, _trainer

from qewton.analyzers import Timing, Trace, TraceCallback, TrainingTimeCallback, analyze
from qewton.backends import backend_named
from qewton.backends.profile import Copy
from qewton.config import dtypes as qd
from qewton.config.devices import cpu, cuda
from qewton.optim import Compilation

DEVICES = [cpu] + ([cuda(0)] if torch.cuda.is_available() else [])
UNITS = 2

#: The host scopes in every reported training step.
HOST_SCOPES = {"run_inputs", "data", "step", "finish", "callback"}

#: The components of the kernels of a training step on a GPU.
DEVICE_COMPONENTS = {"data", "forward", "constraint", "optimizer"}
#: Where fewer parts are told apart: a program torch compiles (a region,
#: the gradient of a step) has no names inside, nor do TF's regions (no
#: XLA); JAX names the nodes of a region, but not the constraint's ops.
DEVICE_COMPONENTS_OF = {
    ("TorchBackend", Compilation.STEP): {"data", "gradient", "optimizer"},
    ("TorchBackend", Compilation.REGIONS): {"data", "gradient", "optimizer"},
    ("TensorflowBackend", Compilation.REGIONS): {"data", "gradient", "optimizer"},
    ("JaxBackend", Compilation.REGIONS): {"data", "forward", "gradient", "optimizer"},
}

#: Least share of device time attributed below the step (to a node, a
#: constraint, data, the gradient or the optimizer), per backend and
#: compilation; measured: torch STEP and REGIONS 0.96-0.97, 1.0 but JAX compiled 0.68-0.85, TF compiled 0.83
#: (the compiled step's own copies, about 25 us, belong to no part).
ATTRIBUTED = {
    ("TorchBackend", Compilation.NONE): 0.95,
    ("TorchBackend", Compilation.REGIONS): 0.9,
    ("TorchBackend", Compilation.STEP): 0.9,
    ("JaxBackend", Compilation.NONE): 0.95,
    ("JaxBackend", Compilation.REGIONS): 0.95,
    ("JaxBackend", Compilation.STEP): 0.6,
    ("TensorflowBackend", Compilation.NONE): 0.95,
    ("TensorflowBackend", Compilation.REGIONS): 0.95,
    ("TensorflowBackend", Compilation.STEP): 0.75,
}

#: Whether the backward pass is told apart, per backend and compilation:
#: JAX and TF name it in programs compiled as a whole only, torch by
#: autograd (not inside a gradient it compiles).
BACKWARD = {
    ("TorchBackend", Compilation.NONE): True,
    ("TorchBackend", Compilation.REGIONS): True,
    ("TorchBackend", Compilation.STEP): False,
    ("JaxBackend", Compilation.NONE): False,
    ("JaxBackend", Compilation.REGIONS): False,
    ("JaxBackend", Compilation.STEP): True,
    ("TensorflowBackend", Compilation.NONE): False,
    ("TensorflowBackend", Compilation.REGIONS): False,
    ("TensorflowBackend", Compilation.STEP): True,
}


#: Whether a backend copies data in host memory to the GPU in a worker
#: thread (its scope carried there, on a lane of its own).
WORKER = {"TorchBackend": False, "JaxBackend": False, "TensorflowBackend": True}


def in_own_process(check, backend, *args) -> None:
    """Runs `check(backend, *args)`, in a process of its own for a torch
    trace where a GPU exists."""
    if backend.__name__ != "TorchBackend" or not torch.cuda.is_available():
        check(backend, *args)
        return
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        pool.submit(check, backend, *args).result()


def device_seconds(kernels) -> float:
    """Device time of kernel rows, a fused kernel counted once."""
    return float(((kernels.end - kernels.start) / kernels.shared).sum())


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:torch.compile cannot compile")
@pytest.mark.parametrize("compile", list(Compilation), ids=lambda c: c.name)
@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_trace_of_a_training(backend, device, compile, tmp_path):
    in_own_process(check_training, backend, device, compile, tmp_path)


def check_training(backend, device, compile: Compilation, tmp_path) -> None:
    trace = TraceCallback(units=UNITS)
    trainer, _ = _trainer(backend, device, compile, "adam", [trace, TrainingTimeCallback()], tmp_path)
    trainer.run(show_progress=False)
    rows = trace.report.table(Trace)

    assert sorted(set(zip(rows.phase, rows.unit))) == [(p, u) for p in range(PHASES) for u in range(UNITS)]
    for _, unit in rows[~rows.on_device].groupby(["phase", "unit"]):
        assert HOST_SCOPES <= set(unit.component.dropna())
    assert "callback:TrainingTimeCallback#1" in set(rows.name)

    host = rows[~rows.on_device & ~rows.carried]
    assert set(host.lane) == {"host MainThread"}
    assert host.host_memory_start.notna().all() and host.host_memory_end.notna().all()
    assert host.memory_start.notna().all() == (device != cpu)

    kernels = rows[rows.on_device]
    busy = trainer.train_state.callback_info["Device busy [%]"]
    if device == cpu:
        assert kernels.empty and busy is None
        return
    copies = kernels[kernels["copy"] == Copy.HOST_TO_DEVICE.value]
    assert "data" in set(copies.component)
    carried = rows[rows.carried]
    assert (not carried.empty) == WORKER[backend.__name__]
    assert set(carried.component) <= {"data"} and "host MainThread" not in set(carried.lane)
    key = (backend.__name__, compile)
    assert DEVICE_COMPONENTS_OF.get(key, DEVICE_COMPONENTS) <= set(kernels.component.dropna())
    detailed = kernels[kernels.component.notna() & (kernels.component != "step")]
    assert device_seconds(detailed) >= ATTRIBUTED[key] * device_seconds(kernels)
    assert kernels.backward.any() == BACKWARD[key]
    assert 0 < busy <= 100


@pytest.mark.slow
@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_trace_of_a_function(backend, device):
    if backend.__name__ == "NumPyBackend" and device != cpu:
        pytest.skip("NumPy has no GPU")
    in_own_process(check_function, backend, device)


def check_function(backend, device) -> None:
    a = backend.build_tensor(np.ones((256, 256)), qd.Float32, device)

    def matmul():
        with backend.placed((a,)):
            return backend.math.matmul(a, a)

    trace = Trace(units=UNITS)
    report = analyze(matmul, [trace], units=4)
    rows = report.table(Trace)
    assert sorted(set(rows.unit)) == list(range(UNITS))
    units = rows[~rows.on_device & (rows.path == "")]
    assert len(units) == UNITS and (units.end > units.start).all()
    kernels = rows[rows.on_device]
    if device == cpu:
        assert kernels.empty and trace.device_busy() is None
        return
    assert not kernels.empty and set(kernels.unit) == set(range(UNITS))
    assert 0 < trace.device_busy() <= 1


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_trace_shows_the_copies_of_a_numpy_call(backend):
    in_own_process(check_numpy_call, backend)


#: The copies always attributed to the scope of the transfer: JAX launches
#: those to the GPU in a thread of its own, also after the scope ended.
COPIES_IN_SCOPE = {
    "TorchBackend": {Copy.DEVICE_TO_HOST.value, Copy.HOST_TO_DEVICE.value},
    "JaxBackend": {Copy.DEVICE_TO_HOST.value},
    "TensorflowBackend": {Copy.DEVICE_TO_HOST.value, Copy.HOST_TO_DEVICE.value},
}


def check_numpy_call(backend) -> None:
    x = backend.build_tensor(np.ones((256, 256)), qd.Float32, cuda(0))
    # a new value in every unit: JAX and TensorFlow keep the array of one read before
    f = lambda: backend.numpy_call(lambda a: (np.sin(a),), (x + x,), (((256, 256), qd.Float32),))[0]  # noqa: E731
    rows = analyze(f, [Trace(units=UNITS)], units=4).table(Trace)
    copies = rows[rows.on_device & (rows.component == "transfer")]
    assert COPIES_IN_SCOPE[backend.__name__] <= set(copies["copy"])
    assert set(copies.unit) == set(range(UNITS))


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_trace_keeps_kernels_launched_through_the_driver():
    in_own_process(check_driver_launch, backend_named("torch"))


def check_driver_launch(backend) -> None:
    x = torch.ones(1000, device="cuda")
    f = torch.compile(lambda: torch.sin(x) * 2 + 1)
    report = analyze(f, [Trace(units=UNITS)], units=3)
    rows = report.table(Trace)
    kernels = rows[rows.on_device & rows.name.str.startswith("triton")]
    assert set(kernels.unit) == set(range(UNITS))


@pytest.mark.slow
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_trace_starts_after_the_skipped_units(backend):
    in_own_process(check_skipping, backend)


def check_skipping(backend) -> None:
    f = lambda: backend.math.zeros((4,), qd.Float32, cpu)  # noqa: E731
    skipping = Trace(units=1, skip=3)
    analyze(f, [skipping], warmup=1, units=5)
    assert {row["unit"] for row in skipping.rows} == {0}
    too_short = Trace(units=2, skip=3)
    analyze(f, [too_short], warmup=1, units=2)
    assert too_short.rows == []
    with pytest.raises(ValueError, match="at least one"):
        Trace(units=0)


@pytest.mark.slow
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_timing_leaves_out_traced_windows(backend):
    in_own_process(check_traced_windows, backend)


def check_traced_windows(backend) -> None:
    f = lambda: backend.math.zeros((4,), qd.Float32, cpu)  # noqa: E731
    timing = Timing(window=1)
    analyze(f, [timing, Trace(units=1, skip=2)], warmup=1, units=6)
    traced = [row["traced"] for row in timing.rows]
    assert traced == [False, False, True, True, False, False, False]  # the preparing unit and the reported one
    assert timing.median_seconds() is not None
