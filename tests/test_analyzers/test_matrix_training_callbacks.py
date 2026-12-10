"""Test matrix of measuring trainings: backend × compiled × optimizer.

A data-driven FCN trains two phases on 30 points in batches of 20, so a
phase has two batch shapes. Expected:

- the step counts its compilations: a step compiled as a whole once per
  shape (2 per phase), an eager step none (`COMPILATIONS`);
- `TrainingTimeCallback`: windows cover every step, the first step of a
  phase is a compile unit, every step that compiled is in a compile
  window; time per step and compile time in `callback_info`;
- `MemoryCallback`: a peak per phase, known on a GPU where the backend
  resets its peak (torch, TF); `callback_info` in MiB;
- `EvaluationTimeCallback`: the time of a function after the training;
- a tuner records the values of the callbacks per trial.

Known defect: TensorFlow places the training step on its first GPU where
one exists, also for a training on the CPU (strict xfail).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import torch
from backend_registry import DL_BACKEND_PARAMS

import qewton
from qewton.algorithms import FCN
from qewton.analyzers import EvaluationTimeCallback, MemoryCallback, PeakMemory, Timing, TrainingTimeCallback
from qewton.backends import use_backend
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes
from qewton.config import dtypes as qd
from qewton.config.devices import cpu, cuda
from qewton.constraints import MSEConstraint
from qewton.data import ArrayLikeDataSet, DataLoader
from qewton.optim import LBFGS, Adam, GraphBasedTrainer, OptimizationPhase

DEVICES = [cpu] + ([cuda(0)] if torch.cuda.is_available() else [])
OPTIMIZERS = {"adam": Adam, "lbfgs": LBFGS}
STEPS, PHASES, WINDOW = 4, 2, 2


def compilations_per_phase(backend, device, compile: bool) -> int:
    """How often a phase's step compiles: per batch shape when compiled as a
    whole; torch compiles (records a CUDA graph) only on a GPU."""
    if not compile or (backend.__name__ == "TorchBackend" and device == cpu):
        return 0
    return 2


def tf_places_on_the_gpu(backend, device) -> bool:
    return backend.__name__ == "TensorflowBackend" and device == cpu and torch.cuda.is_available()


def _trainer(backend, device, compile, optimizer, callbacks, tmp_path, enable_logging=False, lr=0.01, steps=STEPS):
    """A data-driven FCN; `optimizer` is a name of `OPTIMIZERS` or an
    optimizer class."""
    backend.random.set_seed(0)
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (30, 2))
    with use_backend(backend):
        configs = [DataConfiguration(BatchAxes(30), FeatureAxes(shape=(2,))),
                   DataConfiguration(BatchAxes(30), FeatureAxes(shape=(1,)))]
        data = [backend.build_tensor(x, qd.Float32), backend.build_tensor(np.sin(x[:, :1]), qd.Float32)]
        loader = DataLoader(ArrayLikeDataSet(data, configs, backend), 20, shuffle_data=False, drop_last=False)
        model = FCN(in_neurons=2, hidden_neurons=16, out_neurons=1, n_hidden_layers=2)
        constraint = MSEConstraint()
        graph = qewton.Graph()
        graph.connect(loader.output_ports[0], model.input_ports[0])
        graph.connect(model.output_ports[0], constraint.input_1)
        graph.connect(loader.output_ports[1], constraint.input_2)
    phases = [OptimizationPhase(optimizer=OPTIMIZERS.get(optimizer, optimizer)(backend=backend), lr=lr, max_iterations=steps)
              for _ in range(PHASES)]
    return GraphBasedTrainer(phases, [graph], [constraint], callbacks=callbacks, device=device,
                             save_path=str(tmp_path), enable_logging=enable_logging, compile=compile), model


@pytest.mark.filterwarnings("ignore:torch.compile cannot compile")
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("compile", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_training_callbacks(backend, device, compile, optimizer, tmp_path, request):
    if tf_places_on_the_gpu(backend, device):
        request.applymarker(pytest.mark.xfail(strict=True, reason="TensorFlow trains on the GPU, not on the CPU asked for"))
    timing, memory = TrainingTimeCallback(window=WINDOW), MemoryCallback()
    trainer, _ = _trainer(backend, device, compile, optimizer, [timing, memory], tmp_path)
    trainer.run(show_progress=False)
    expected = compilations_per_phase(backend, device, compile)
    assert [phase.compilations for phase in trainer.optimization_phases] == [expected] * PHASES

    times = timing.report.table(Timing)
    assert times.groupby("phase").units.sum().to_dict() == {phase: STEPS for phase in range(PHASES)}
    firsts = times.groupby("phase").head(1)
    assert firsts.compile.all()
    assert times.compile.sum() >= PHASES  # also the windows of later compilations
    info = trainer.train_state.callback_info
    assert info["Time per step [ms]"] > 0 and info["Compile time [s]"] > 0

    peaks = memory.report.table(PeakMemory)
    assert peaks.phase.tolist() == list(range(PHASES))
    resets = device != cpu and backend.profile.reset_peak(device)
    if resets:
        assert (peaks.peak_bytes > 0).all()
        assert info["Peak memory [MiB]"] == pytest.approx(peaks.peak_bytes.max() / 2**20)
    if device == cpu:
        assert info["Peak memory [MiB]"] is None
    assert memory.report.environment.device == str(device)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_evaluation_time_after_training(backend, tmp_path):
    evaluation = EvaluationTimeCallback(lambda: model.forward(probe), units=3)
    trainer, model = _trainer(backend, cpu, False, "adam", [evaluation], tmp_path)
    probe = backend.build_tensor(np.zeros((5, 2)), qd.Float32)
    trainer.run(show_progress=False)
    assert trainer.train_state.callback_info[EvaluationTimeCallback.key] > 0
    assert evaluation.report.table(Timing).units.tolist() == [1, 1, 1, 1]


def test_a_tuner_records_the_values_of_the_callbacks(tmp_path):
    from qewton.backends.torch.base import TorchBackend

    trainer, _ = _trainer(TorchBackend, cpu, False, "adam", [TrainingTimeCallback(window=2), MemoryCallback()],
                          tmp_path / "trainer", enable_logging=True,
                          lr=qewton.optim.CategoricalHyperparameter([0.01]))
    tuner = qewton.optim.tuner.GridSearchTuner(
        trainer, tuning_objectives=[trainer.training_objectives[0]], trial_number=1, devices="cpu",
        save_path=os.path.join(tmp_path, "tuner"), use_multiprocessing=False,
    )
    tuner.run()
    results = pd.read_csv(tuner.result_collector.csv_path)
    assert results["Time per step [ms]"].iloc[0] > 0
    assert "Peak memory [MiB]" in results
