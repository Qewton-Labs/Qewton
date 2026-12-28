"""Test matrix of the ResourceAnalyzer: backend × device, kind of run
(training, function, sweep, native step), table and plot.

Expected:

- a training measured by every callback gives every table: totals, the
  components of a step adding up to its host time, the variants, a
  timeline (a lane for the main thread, on a GPU for the kernels; parts
  of `TimelinePart`) with the memory over
  it (on the device on a GPU only), the memory split (on a GPU; the
  overview a row per phase, its first recorded unit, the details every
  unit with its eager peak) and their plots;
- a function whose scope waits on the host leaves the device without
  kernels there (T4);
- a callback that works every other step forms a variant of its own
  (T4);
- a training swept over two hyperparameters has a row per combination and
  phase, with a line plot (per a swept value) and a heatmap; what is none
  of the trainer's hyperparameters, e.g. a name, raises ValueError;
- the trace export holds an event per interval and opens as JSON (T4);
- reports save and load unchanged, filter by their columns (T6);
- the Qewton and the native step of a benchmark case compare per
  component (T6); the Pareto front of time and accuracy is the one of
  `FRONT`; reports of other hardware warn (T6).
"""

from __future__ import annotations

import json
from copy import deepcopy
import logging
import time

import numpy as np
import pytest
import torch
from backend_registry import BACKEND_PARAMS, DL_BACKEND_PARAMS
from test_matrix_trace import in_own_process
from test_matrix_training_callbacks import _trainer

from qewton.analyzers import (
    Environment,
    MemoryCallback,
    MemorySplitCallback,
    PeakMemory,
    ResourceAnalyzer,
    ResourceReport,
    Timing,
    Trace,
    TimelinePart,
    TraceCallback,
    TrainingTimeCallback,
    analyze,
    sweep_training,
)
from qewton.optim import DiscreteHyperparameter
from qewton.backends.precision import Float32Precision
from qewton.backends.profile import Component, Scope
from qewton.config import dtypes as qd
from qewton.config.devices import cpu, cuda
from qewton.optim.trainer.callbacks.base_callback import Callback

DEVICES = [cpu] + ([cuda(0)] if torch.cuda.is_available() else [])
GPU = [cuda(0)] if torch.cuda.is_available() else []

#: The tables of a measured training; all have rows (on the CPU the
#: memory holds the phases without a split).
TABLES = {"summary", "variants", "components", "timeline", "memory"}

#: Callbacks besides the trace -> the units of the variants per phase.
VARIANTS = {"none": [4], "every other step validates": [2, 2]}

#: Runs (seconds per unit, accuracy as an error) and whether each is on
#: the Pareto front of time and accuracy.
FRONT = {
    "fast, coarse": (1.0, 0.1, True),
    "slow, fine": (10.0, 0.001, True),
    "slow, coarse": (10.0, 0.1, False),
    "middle": (5.0, 0.01, True),
    "dominated by middle": (6.0, 0.02, False),
}


def _training(backend, device, tmp_path, callbacks, steps=6):
    """The report of a training of every measuring callback in
    `callbacks`, their tables together."""
    trainer, _ = _trainer(backend, device, False, "adam", callbacks, tmp_path, steps=steps)
    trainer.run(show_progress=False)
    reports = [callback.report for callback in callbacks if getattr(callback, "report", None) is not None]
    return ResourceReport.joined(reports, "training")


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:torch.compile cannot compile")
@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_tables_and_plots_of_a_training(backend, device, tmp_path):
    in_own_process(check_training, backend, device, tmp_path)


def check_training(backend, device, tmp_path) -> None:
    callbacks = [TrainingTimeCallback(window=1), MemoryCallback(), TraceCallback(units=3), MemorySplitCallback()]
    report = _training(backend, device, tmp_path, callbacks)
    analyzer = ResourceAnalyzer([report])
    tables = {
        "summary": analyzer.summary(),
        "variants": analyzer.variants(),
        "components": analyzer.components(),
        "timeline": analyzer.timeline(),
        "memory": analyzer.memory(),
    }
    on_gpu = device != cpu
    assert {name for name, table in tables.items() if not table.empty} == TABLES
    assert tables["summary"].phase.tolist() == [0, 1]
    assert {"data", "forward", "constraint", "gradient", "optimizer", "unit"} <= set(tables["components"].component)

    # the exclusive host times of the components add up to the mean time of a unit
    trace = analyzer.table(Trace)
    units = trace[~trace.on_device & (trace.path == "")]
    unit_seconds = (units.end - units.start).groupby(units.phase).mean()
    per_phase = tables["components"].groupby("phase").host_seconds.sum()
    assert per_phase.to_numpy() == pytest.approx(unit_seconds.to_numpy(), rel=0.05)

    timeline = tables["timeline"]
    lanes = {"CPU · MainThread"} | ({"GPU · computes"} if on_gpu else set())
    assert lanes <= set(timeline.lane) and set(timeline.part) <= {part.value for part in TimelinePart}
    memory_over_unit = analyzer.timeline_memory()
    assert (memory_over_unit.host_memory > 0).all()
    assert memory_over_unit.memory.notna().all() == on_gpu
    memory, details = tables["memory"], analyzer.memory_details()
    split = details[details.unit.notna()]
    assert split.empty != on_gpu
    assert memory.phase.tolist() == [0, 1] and "eager_peak" not in memory and "unit" not in memory
    if on_gpu:
        assert (split.parameters > 0).all() and (split.nodes > 0).all()
        assert memory.parameters.tolist() == split.drop_duplicates("phase").parameters.tolist()
    for figure in (analyzer.components_plot(), analyzer.timeline_plot()):
        figure.draw()
    if on_gpu:
        analyzer.memory_plot().draw()
    else:
        with pytest.raises(ValueError, match="memory split"):
            analyzer.memory_plot()


class EveryOther(Callback):
    """Validates every other step, in a scope of its own."""

    def __init__(self, backend) -> None:
        super().__init__()
        self.backend, self.steps = backend, 0

    def on_train_step_end(self, state) -> None:
        self.steps += 1
        if self.steps % 2:
            with self.backend.profile.scope(Scope(Component.FORWARD, "validation")):
                time.sleep(0.001)


@pytest.mark.slow
@pytest.mark.parametrize("callbacks", VARIANTS)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_periodic_callback_forms_a_variant(backend, callbacks, tmp_path):
    in_own_process(check_variants, backend, callbacks, tmp_path)


def check_variants(backend, callbacks: str, tmp_path) -> None:
    trace = TraceCallback(units=4)
    # before the trace in the list: its hooks run inside the traced step
    _training(backend, cpu, tmp_path, ([EveryOther(backend)] if callbacks != "none" else []) + [trace], steps=6)
    analyzer = ResourceAnalyzer([trace.report])
    variants = analyzer.variants()
    assert variants.groupby("phase").units.apply(list).tolist() == [VARIANTS[callbacks]] * 2
    validating = variants[variants.scopes.map(lambda scopes: any("validation" in s for s in scopes))]
    assert len(validating) == (2 if callbacks != "none" else 0)
    for variant in validating.variant:
        assert "validation" in set(analyzer.timeline(variant).label)
        units = analyzer.filter(variant=variant).table(Trace).groupby("phase").unit.nunique()
        assert units.tolist() == [2, 2]


@pytest.mark.slow
@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_sweep_of_a_training(backend, device, tmp_path):
    batch = DiscreteHyperparameter((10, 30), name="batch_size")
    width = DiscreteHyperparameter((4, 32), name="hidden_neurons")
    trainer, _ = _trainer(backend, device, False, "adam", [TrainingTimeCallback(window=1), MemoryCallback()], tmp_path,
                          batch_size=batch, hidden_neurons=width)
    report = sweep_training(trainer, {batch: [10, 30], width: [4, 32]}, label="sweep")
    assert report.parameters == ("batch_size", "hidden_neurons") and report.out_of_memory == []
    analyzer = ResourceAnalyzer([report])
    table = analyzer.sweep()
    combinations = {(b, w) for b in (10, 30) for w in (4, 32)}
    assert set(zip(table.batch_size, table.hidden_neurons)) == combinations
    assert len(table) == len(combinations) * 2 and table.seconds_per_unit.notna().all()  # two phases
    analyzer.sweep_plot(x=batch, per=batch).draw()
    analyzer.sweep_heatmap(batch, "hidden_neurons").draw()


def test_swept_hyperparameters_of_one_name_have_columns_of_their_own(tmp_path):
    """A plot of one of them asks for its column."""
    batch, width = (DiscreteHyperparameter((4, 32), name="size") for _ in range(2))
    trainer, _ = _trainer(DL_BACKEND_PARAMS[0].values[0], cpu, False, "adam", [TrainingTimeCallback(window=1)],
                          tmp_path, batch_size=batch, hidden_neurons=width)
    report = sweep_training(trainer, {batch: [10], width: [4, 8]})
    analyzer = ResourceAnalyzer([report])
    assert set(zip(analyzer.sweep()["size"], analyzer.sweep()["size_2"])) == {(10, 4), (10, 8)}
    analyzer.sweep_plot(x="size_2").draw()
    with pytest.raises(ValueError, match="Several swept hyperparameters are named 'size'"):
        analyzer.sweep_plot(x=width)


#: What a training sweep does not take for the swept width.
REJECTED = {"its name": lambda width: width.name, "another of its name": deepcopy}


@pytest.mark.parametrize("key_of", REJECTED.values(), ids=REJECTED)
def test_sweep_of_a_training_takes_its_hyperparameters_only(key_of, tmp_path):
    width = DiscreteHyperparameter((4, 32), name="hidden_neurons")
    trainer, _ = _trainer(DL_BACKEND_PARAMS[0].values[0], cpu, False, "adam", [TrainingTimeCallback()], tmp_path,
                          hidden_neurons=width)
    with pytest.raises(ValueError, match="'hidden_neurons' is not a hyperparameter of this training"):
        sweep_training(trainer, {key_of(width): [4]})


@pytest.mark.slow
@pytest.mark.parametrize("device", GPU, ids=str)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_the_device_idles_while_the_host_works(backend, device):
    in_own_process(check_idle, backend, device)


def check_idle(backend, device) -> None:
    a = backend.build_tensor(np.ones((256, 256)), qd.Float32, device)

    def f():
        with backend.profile.scope(Scope(Component.FORWARD, "on the host")):
            time.sleep(0.005)
        with backend.placed((a,)):
            return backend.math.matmul(a, a)

    analyzer = ResourceAnalyzer([analyze(f, [Trace(units=3)], units=6)])
    timeline = analyzer.timeline()
    host = timeline[timeline.label == "on the host"].iloc[0]
    kernels = timeline[timeline.on_device.astype(bool)]
    assert not kernels.empty
    overlap = (np.minimum(kernels.end, host.end) - np.maximum(kernels.start, host.start)).clip(lower=0).sum()
    assert overlap <= 0.1 * (host.end - host.start)


@pytest.mark.slow
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_trace_export_save_load_and_filter(backend, tmp_path):
    in_own_process(check_export, backend, tmp_path)


def check_export(backend, tmp_path) -> None:
    def f():
        with backend.profile.scope(Scope(Component.FORWARD, "f")):
            return backend.math.zeros((64,), qd.Float32, cpu)

    reports = [analyze(f, [Timing(window=1), PeakMemory(), Trace(units=2)], units=5, label=label)
               for label in ("a", "b")]
    analyzer = ResourceAnalyzer(reports)
    analyzer.export_trace(tmp_path / "trace.json")
    events = json.loads((tmp_path / "trace.json").read_text())["traceEvents"]
    intervals = [e for e in events if e["ph"] == "X"]
    trace = analyzer.table(Trace)
    assert len(intervals) == len(trace.drop_duplicates(["report", "lane", "name", "start", "end"]))
    assert all(e["dur"] >= 0 for e in intervals)
    assert {e["args"]["name"] for e in events if e["name"] == "process_name"} == {"a", "b"}

    analyzer.save(tmp_path / "reports")
    loaded = ResourceAnalyzer.load(tmp_path / "reports")
    for measurement in (Timing, PeakMemory, Trace):
        assert loaded.table(measurement).equals(analyzer.table(measurement))
    assert loaded.summary().equals(analyzer.summary())

    only = analyzer.filter(report="b", unit=1)
    assert set(only.table(Trace).report) == {"b"} and set(only.table(Trace).unit) == {1}
    assert len(only.table(Timing)) == len(analyzer.filter(report="b").table(Timing))  # no unit column
    with pytest.raises(ValueError, match="different labels"):
        ResourceAnalyzer(reports + reports[:1])
    with pytest.raises(ValueError, match="measurement twice"):
        ResourceReport.joined(reports)


#: The benchmark cases compared against their native steps (small sizes).
CASES = {"pinn": {"n_points": 256}, "pi-deeponet": {"n_data": 256, "batch": 32, "sensors": 16}}


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("device", GPU, ids=str)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_qewton_and_native_compared_per_component(backend, device, case, tmp_path):
    in_own_process(check_native, backend, device, case, tmp_path)


def check_native(backend, device, case: str, tmp_path) -> None:
    from benchmarks.backend_steps import _qewton_case
    from benchmarks.native_steps import BUILDERS

    from qewton.backends import name_of, use_backend
    from qewton.optim import Adam, GraphBasedTrainer, OptimizationPhase

    sizes = CASES[case]
    with use_backend(backend):
        graph, constraint = _qewton_case(case, sizes, backend, device)
    trace, timing = TraceCallback(units=2), TrainingTimeCallback(window=1)
    phase = OptimizationPhase(Adam(), 1e-3, 6)
    GraphBasedTrainer([phase], [graph], [constraint], callbacks=[trace, timing], device=device,
                      enable_logging=False, save_path=str(tmp_path)).run(show_progress=False)
    qewton = ResourceReport.joined([trace.report, timing.report], "qewton")

    if name_of(backend) == "tensorflow":
        import tensorflow as tf

        tf.random.set_seed(0)  # its random ops need a seed when deterministic
    step, sync = BUILDERS[name_of(backend)]()[case](**sizes, compiled=False)
    probe = backend.build_tensor([0.0], qd.Float32, device)
    native = analyze(lambda: (step(), sync(), probe)[2], [Timing(window=1), Trace(units=2)], units=4, label="native")

    comparison = ResourceAnalyzer([qewton, native]).compare("qewton", "native")
    host = comparison[comparison.quantity == "host_seconds"].set_index("part")
    device = comparison[comparison.quantity == "device_seconds"].set_index("part")
    assert host.loc["unit", ["a", "b"]].notna().all()  # both have time outside their scopes
    assert host.difference.loc["unit"] == pytest.approx(host.b.loc["unit"] - host.a.loc["unit"])
    # the gradient runs on the device (in the compiled Qewton step); the native step has no scopes
    assert device.loc["gradient", "a"] > 0 and np.isnan(device.loc["gradient", "b"])


def _report(label: str, seconds: float, accuracy: float, device: str = "CUDA(index=0)") -> ResourceReport:
    environment = Environment("torch", device, {"device": device}, "host", "system", "3", Float32Precision.FULL, True)
    timing = [{"units": 1, "seconds_per_unit": seconds, "compile": False, "traced": False}]
    return ResourceReport(label, environment, {Timing.name: timing}, accuracy)


def test_pareto_front_of_time_and_accuracy():
    analyzer = ResourceAnalyzer([_report(label, seconds, accuracy) for label, (seconds, accuracy, _) in FRONT.items()])
    front = analyzer.tradeoff().set_index("report").on_front
    assert front.to_dict() == {label: on for label, (_, _, on) in FRONT.items()}
    analyzer.tradeoff_plot().draw()


def test_reports_of_other_hardware_warn(caplog):
    analyzer = ResourceAnalyzer([_report("a", 1.0, 0.1), _report("b", 2.0, 0.01, device="CPU()")])
    with caplog.at_level(logging.WARNING):
        analyzer.compare("a", "b")
    assert "different hardware" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        ResourceAnalyzer([_report("a", 1.0, 0.1), _report("b", 2.0, 0.01)]).tradeoff()
    assert "different hardware" not in caplog.text
