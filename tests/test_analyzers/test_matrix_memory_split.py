"""Test matrix of memory splits: backend × device × compiled, unit kind
(training step, function call), optimizer.

Expected:

- a scope that allocates a known size holds it when it ends, within
  10 %, and raises the peak of the unit by it; only on a GPU (the CPU
  reports no memory);
- an eager training on a GPU splits the memory of a step per node: the
  forward nodes and the constraint hold their results, the data its
  batch; the parameters and the optimizer state are those of the
  phase; a compiled training warns and has no scopes inside the
  compiled step (nodes, gradient, update);
- the state of an optimizer has the size of its moments and history
  (`STATE`);
- the recording reads nested scopes and scopes ending out of order.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from backend_registry import BACKEND_PARAMS, DL_BACKEND_PARAMS
from test_matrix_training_callbacks import _trainer, tf_places_on_the_gpu

from qewton.analyzers import MemorySplit, MemorySplitCallback, analyze
from qewton.backends.profile import Component, MemoryRecording, Scope
from qewton.config import dtypes as qd
from qewton.config.devices import cpu, cuda
from qewton.optim import LBFGS, SGD, Adam

DEVICES = [cpu] + ([cuda(0)] if torch.cuda.is_available() else [])
MIB = 2**20

#: The bytes of the parameters of the trained FCN (2-16-16-1, float32).
PARAMETERS = 4 * ((2 * 16 + 16) + (16 * 16 + 16) + (16 + 1))

#: The bytes of an optimizer's state per bytes of parameters, low and
#: high: Adam keeps two moments (and a step count), SGD without momentum
#: nothing (beyond its learning rate), L-BFGS its history of directions.
STATE = {Adam: (2, 2.1), SGD: (0, 0.1), LBFGS: (2, None)}


@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_a_scope_holds_what_it_allocates(backend, device):
    if backend.__name__ == "NumPyBackend" and device != cpu:
        pytest.skip("NumPy has no GPU")
    size = 64 * MIB

    def allocate():
        with backend.profile.scope(Scope(Component.FORWARD, "allocate")):
            return backend.math.zeros((size // 4,), qd.Float32, device)

    split = MemorySplit(units=2)
    rows = analyze(allocate, [split], units=4).table(MemorySplit)
    if device == cpu:
        assert rows.empty
        return
    assert sorted(set(rows.unit)) == [0, 1]
    held = rows[rows.label == "allocate"].held_bytes
    assert held.tolist() == pytest.approx([size] * 2, rel=0.1)
    units = rows[rows.path == ""]
    known = units.dropna(subset=["peak_bytes"])
    assert (known.peak_bytes - known.in_use_bytes >= 0.9 * size).all()


@pytest.mark.filterwarnings("ignore:torch.compile cannot compile")
@pytest.mark.parametrize("compile", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_split_of_a_training(backend, device, compile, tmp_path, request):
    if tf_places_on_the_gpu(backend, device):
        request.applymarker(pytest.mark.xfail(strict=True, reason="TensorFlow trains on the GPU, not on the CPU asked for"))
    callback = MemorySplitCallback()
    trainer, _ = _trainer(backend, device, compile, "adam", [callback], tmp_path)
    if compile and device != cpu:
        with pytest.warns(RuntimeWarning, match="split by node only in an eager run"):
            trainer.run(show_progress=False)
    else:
        trainer.run(show_progress=False)
    rows = callback.report.table(MemorySplit)
    info = trainer.train_state.callback_info
    if device == cpu:
        assert rows.empty and info["Parameters [MiB]"] is None
        return
    assert sorted(set(zip(rows.phase, rows.unit))) == [(0, 0), (1, 0)]
    components = set(rows.component.dropna())
    assert {"run_inputs", "data", "step", "finish"} <= components
    assert info["Parameters [MiB]"] == PARAMETERS / MIB
    assert 2 * PARAMETERS <= info["Optimizer state [MiB]"] * MIB <= 2.1 * PARAMETERS
    assert info["Data [MiB]"] > 0
    inside = {"gradient", "optimizer", "forward", "constraint"}  # in the compiled program
    if compile:
        assert not inside & components and info["Held by nodes [MiB]"] == 0
        return
    assert inside <= components
    assert info["Held by nodes [MiB]"] > 0


@pytest.mark.parametrize("optimizer", STATE, ids=lambda o: o.__name__)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_optimizer_state_size(backend, optimizer, tmp_path):
    trainer, _ = _trainer(backend, cpu, False, optimizer, [], tmp_path)
    trainer.run(show_progress=False)
    phase = trainer.optimization_phases[-1]
    size = backend.optim.state_size(phase.optimizer_obj) / PARAMETERS
    low, high = STATE[optimizer]
    assert size >= low and (high is None or size <= high)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CPU reports no memory")
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_recording_reads_nested_scopes_and_scopes_ending_out_of_order(backend):
    device, size = cuda(0), 4 * MIB
    outer, inner = Scope(Component.STEP, None), Scope(Component.FORWARD, "inner")
    with MemoryRecording(backend.profile, device) as recording:
        first, second = backend.profile.scope(outer), backend.profile.scope(inner)
        first.__enter__()
        a = backend.math.zeros((size // 4,), qd.Float32, device)
        second.__enter__()
        b = backend.math.zeros((size // 4,), qd.Float32, device)
        first.__exit__(None, None, None)
        second.__exit__(None, None, None)
    paths = [entry.path for entry in recording.entries]
    assert paths == [(outer,), (outer, inner)]
    held = [entry.after - entry.before for entry in recording.entries]
    assert held == pytest.approx([2 * size, size], rel=0.1)
    assert MemoryRecording.running is None and a is not None and b is not None
    with MemoryRecording(backend.profile, device), pytest.raises(RuntimeError, match="already running"):
        MemoryRecording(backend.profile, device).__enter__()
