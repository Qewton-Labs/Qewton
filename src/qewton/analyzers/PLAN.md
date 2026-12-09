# Analyzers: PLAN (working file)

How the requirements of [SPEC.md](SPEC.md) are met. Decisions D…, open
questions Q…, requirements R…, principles P… refer to the SPEC; backends
D… refer to the backends PLAN. Code follows
[docs/CODE_DESIGN.md](../../../docs/CODE_DESIGN.md).

## Model

A **unit** is what is measured repeatedly: a training step, or one call of
a function (an evaluation, a classical solver, a native step). A
**measurement** measures one quantity over units; there is one class per
quantity:

| Measurement | Measures | Cost |
|---|---|---|
| `Timing` | wall time per unit, compile units apart | a clock read per unit, one synchronization per window of units |
| `PeakMemory` | peak device memory per phase or call; in an eager run its split | a statistics read and reset per phase or call |
| `Trace` | a window of units under the backend profiler: host and device intervals per component and node, idle gaps, variants | high within the window, none outside |

Measuring is switched on by the user only (P1), in one of two ways, with
the same measurement classes:

- in a training: callbacks, one per quantity (D5);
- for a function: `analyze(f, measurements)` and
  `sweep(f_of_size, sizes, measurements)` (D6).

Each measurement gives its result; the results of one run, with the
hardware and settings, form a `ResourceReport`. The `ResourceAnalyzer`
reads reports and gives tables and plots with the existing table and
visualization classes (D8).

The shared code (trainer, plan, data) only names what it runs, through a
backend scope (D3). It holds no measurement and does nothing else for it.

## Decisions

### D1 Module

`qewton.analyzers`:

| Module | Content |
|---|---|
| `measurements.py` | `Measurement` (ABC), `Timing`, `PeakMemory`, `Trace`, `Component` |
| `analyze.py` | `analyze`, `sweep` |
| `callbacks.py` | `TrainingTimeCallback`, `MemoryCallback`, `TraceCallback`, `EvaluationTimeCallback`, `ModelParameterSizeCallback` (moved) |
| `report.py` | `ResourceReport` (`Serializable`), `Environment` |
| `resource_analyzer.py` | `ResourceAnalyzer` |
| `tuning_analyzer.py` | `TuningAnalyzer` (moved from `optim/tuner/results/analyzer.py`) |

`analyzers` depends on `optim`, `graphs`, `backends`, `visualization`;
none of them depends on `analyzers`.

### D2 Profiling part of the backends (P2)

A new part `profile` of `ComputingBackend` (backends D1), protocol
`ProfileBackend`:

| Primitive | Meaning |
|---|---|
| `wait(values)` | return once `values` are computed and the work queued before them has run (JAX can wait only for values, not for a device) |
| `memory(device) -> MemoryStats` | bytes in use now and peak since the last reset; `None` where the backend does not report it |
| `reset_peak(device) -> bool` | start a new peak; False where the backend cannot (JAX) |
| `is_out_of_memory(error)` | whether an error says the device memory ran out (ends a sweep) |
| `scope(name)` | context naming the work inside it, on the host and, at trace time, in compiled functions |
| `trace(device) -> DeviceTrace` | context running the backend profiler; its events after it closes |
| `environment(device) -> dict` | device model, library and CUDA versions |

| Backend | `memory` / `reset_peak` | `scope` | `trace` |
|---|---|---|---|
| torch | `memory_allocated`, `max_memory_allocated` (held by tensors), `reset_peak_memory_stats` | `record_function`, only while the backend's trace runs (else 7.8 µs per scope) | `torch.profiler` |
| JAX | `device.memory_stats()`; no reset: a phase reports its peak only where it rose | `jax.named_scope` (names at trace time) + `TraceAnnotation` (host) | `jax.profiler.trace`; the trace file jaxlib writes (gzipped JSON) read with `gzip`/`json` |
| TF | `get_memory_info`, `reset_memory_stats` | `tf.name_scope` (names at trace time) + `profiler.experimental.Trace` (host) | `tf.profiler.experimental`, XPlane read with TF's own `xplane_pb2` (no new dependency) |
| NumPy | `None` | no-op | host intervals only |

Events are intervals: lane (host thread, device stream), start, end,
name, scope path. Reading the profiler output is backend code. No reader needs a dependency beyond the backend library itself.

### D3 Scopes in the shared code (R3, "no magic")

The shared code names what it runs, at points it already has; nothing is
wrapped or replaced:

| Where | Scope |
|---|---|
| `Trainer.run`: callbacks, logging | `CALLBACK`, `LOGGING` |
| `OptimizationPhase.do_optimization_step`: inputs, step function, `finish`, scheduler | `RUN_INPUTS`, `STEP`, `FINISH`, `SCHEDULER` |
| `Plan._run`: each step | node name, the step's `component` |
| `_GraphPart.losses`: each constraint | `CONSTRAINT` + name |
| backend `step_function`: gradient, update | `DERIVATIVE`, `OPTIMIZER` |
| `DataLoader.step_inputs` | `DATA` |

`Component` is an enum. A plan step answers its component itself
(`Step.component`, overridden by `DerivativeStep`); no type switch. The
scope path (`STEP/forward/<node>`) is how `Trace` attributes intervals.

Outside a trace, a scope costs nothing in compiled steps (JAX, TF: only
names at trace time; torch CUDA graphs: no Python at all) and little in
eager ones (torch: no-op without trace; JAX/TF: an annotation without a
running profiler). T3 checks it.

### D4 Attribution inside compiled steps (R4)

Verified per backend (A0) on a compiled MLP step with scopes for nodes,
constraint, derivative and optimizer:

- **JAX, TF**: the scopes become the `op_name` metadata of the
  instructions in the compiled program (HLO). A device event is mapped
  to its instruction, the instruction to the scope paths of the ops it
  contains (fusions: those of its computation). TF events name their
  instruction (`hlo_op`); JAX runs the program as a CUDA graph (XLA
  command buffer), so events are mapped by kernel name (`fusion_3` ↔
  `fusion.3`) and library kernels (cuBLAS) by their place in the
  program's order. The program text is read once per trace from the
  compiled function (`lower(...).compile()`, `experimental_get_compiler_ir`).
  All 14 kernels of the test step attributed in both.
- **torch eager**: a kernel's scope is that of the operation that
  launched it; backward kernels are launched by the autograd thread, they
  get the scope of the forward operation with the same `sequence_nr`.
- **torch CUDA graph**: a replay runs the same kernels in the same order
  as the eager step it was recorded from. In a trace window the first
  unit runs the eager step (`TorchGraphStep.eager`) with scopes; the
  kernels of later replays are attributed by aligning their order with
  it. The replays keep their real timings (P3).
- **Backward** is recognizable in all three (JAX `transpose(...)`, TF
  `gradient_tape/`, torch `sequence_nr`): a node's time splits into
  forward and backward.
- A fused kernel with several nodes' scopes is reported as shared, with
  those nodes.
- Host work inside a step (`numpy_call`, untraceable nodes, e.g. FEM on
  the host) is a host interval of its node.

Cost of a scope outside a trace (one call, µs): torch 0 (no-op), JAX
1.7, TF 2.9; only paid in eager steps; compiled steps pay at compile
time only.

### D5 Callbacks (R10, R12)

| Callback | Measurement | Writes to `callback_info` |
|---|---|---|
| `TrainingTimeCallback(window=100)` | `Timing` over training steps | `Time per step [ms]` (median over the phases), `Compile time [s]` |
| `MemoryCallback` | `PeakMemory` per phase | `Peak memory [MiB]` (highest of the phases) |
| `TraceCallback(steps, path)` | `Trace` over the given steps | — (saves the report) |
| `EvaluationTimeCallback(f, units)` | `analyze(f, [Timing])` after training | `Evaluation time [ms]` |

`TrainingTimeCallback` and `MemoryCallback` are `MeasuringCallback`s:
a new measurement per training, a group per phase, the losses of a step
as its values, the result in `report`.

Each callback owns its measurement; they measure separate quantities
and do not share state. Where they meet, the rule is in the measurement:
`Timing` leaves out windows a `Trace` overlapped (the trainer state
names the traced steps), and synchronizes only at the end of its windows.

Compile units: every `StepFunction` (what `OptimBackend.step_function`
returns) counts its `compilations`: JAX and TF when the step is traced
(`StepFunction.traced`), torch when a CUDA graph is recorded; eager steps
none. `OptimizationPhase.compilations` sums them over the step functions
of the phase. The first step of a phase and every step in which
`compilations` rose are compile units; whether a unit compiled is known
when it ended (`Measurement.unit_ended(values, compile)`).

Host loops (L-BFGS, non-DL optimizers) are a step like any other.

The callbacks register no `callback_objectives`: the tuner records their
values per trial (`TuneResultCollector.add_callback_info` allows values
without objective), and the `TuningAnalyzer` weighs them with the losses.

`TrainerState.start_training_timer`/`total_train_time` stay as they are
(wall time of the whole training, not a measurement of units).

### D6 Functions: `analyze` and `sweep` (R1, R7, R8)

`analyze(f, measurements, *, warmup=1, units=..., label=None,
accuracy=None) -> ResourceReport`: calls `f()` `warmup` times (compile
units), then `units` times; the backend values in the result of each
call (`UnitValues`: also inside lists, tuples, dicts; of one backend and
one GPU) are waited for where a measurement needs it. An evaluation is
`lambda: graph.run(compiled=True)`, a native step or a classical solver
likewise; no wrapper type.

`sweep(f_of_size, sizes, measurements, ...) -> ResourceReport`:
`f_of_size(size)` builds the function for one size; the user decides
what the size is (batch size, number of points, mesh size). A size that
runs out of device memory is recorded and ends the sweep.

### D7 Report (R2, R6, R13, R14)

`ResourceReport`: the result table of each measurement (pandas), the
`Environment` (from `profile.environment` plus Qewton settings: backend,
dtype, precision, compiled, determinism), `label`, `accuracy`, `size`
per row in a sweep.

| Measurement | Table |
|---|---|
| `Timing` | per window: group columns (phase or size), `units`, `seconds_per_unit`, `compile` |
| `PeakMemory` | per phase or size: `device`, `in_use_bytes`, `peak_bytes` (None where unknown); in an eager run: parameters, optimizer state (`OptimBackend.state_size`), data, per node (in use after the node minus before), rest |
| `Trace` | intervals: unit, lane, component, node, start, end, shared nodes; variant per unit |

`Serializable` (CSV tables + JSON), round trip tested;
`export_trace(path)` writes the trace event format (JSON, standard library only); viewers such as ui.perfetto.dev or `chrome://tracing` open it in a browser, nothing is installed.

### D8 Analyzer (R5, R7, R8)

`ResourceAnalyzer(reports)` or a directory; tables are pandas, plots are
the existing classes of `qewton.visualization` in a `Figure`, as in
`TuningAnalyzer`:

| Method | Output |
|---|---|
| `summary()` | table per report and phase/size |
| `components()` | table: time per component and node, host/device |
| `components_plot()` | `BarPlot` per component |
| `variants()` | table: variants, frequency, duration |
| `timeline_plot(variant)` | lanes host/device with intervals and idle gaps (Q4) |
| `memory()`, `memory_plot()` | table; `BarPlot` of the split |
| `sweep_plot(column)` | `TableLine`: time, time per sample, throughput or peak over size, one line per report |
| `compare(a, b)` | table: difference per component and memory part |
| `tradeoff_plot()` | `TableScatter`: time over accuracy, Pareto front highlighted |

Reports from different environments give a warning (`logging`) in
`compare`, `sweep_plot`, `tradeoff_plot`. Variants: the sequence of
scope paths of a unit's host intervals; the timeline of a variant is the
median per interval.

## Changes per module

| Module | Change |
|---|---|
| `backends` | part `profile` (D2) per backend; `OptimBackend.state_size`; scopes in `step_function` |
| `graphs/plan.py` | `Step.component`; scope in `_run` |
| `optim/trainer` | scopes in `Trainer.run`, `OptimizationPhase`, `_GraphPart.losses`; `step_function_builds`; traced steps in the state |
| `data/dataloaders` | scope in `step_inputs` |
| `optim/tuner` | `TuningAnalyzer` moved to `analyzers` (hard cut) |
| `optim/trainer/callbacks` | `ModelParameterSizeCallback` moved to `analyzers` (hard cut) |
| `visualization` | `BarResult`/`BarPlot`: a start per bar, horizontal (Q4) |
| benchmarks | native and Qewton cases through `analyze` |

## Order of work

| ID | Task |
|---|---|
| A0 | ~~Spike per backend~~: done 2026-12-09, results in D2, D4. |
| A1 | ~~`ProfileBackend` `wait`, `memory`, `reset_peak`, `is_out_of_memory`, `environment`; `Timing`, `PeakMemory`, `UnitValues`; `analyze`, `sweep`; `ResourceReport`, `Environment`~~: done 2026-12-09, `tests/test_analyzers/test_matrix_measurements.py`. |
| A2 | ~~`TrainingTimeCallback`, `MemoryCallback`, `EvaluationTimeCallback`; tuner records them~~: done 2026-12-09, `StepFunction.compilations`, `OptimizationPhase.compilations`; `tests/test_analyzers/test_matrix_training_callbacks.py`. |
| A3 | `scope`, `trace`; scopes in the shared code; `Trace`, `TraceCallback`; attribution, variants. T1, T4. |
| A4 | Memory split in eager runs. T5 split. |
| A5 | `ResourceAnalyzer`; move `TuningAnalyzer`, `ModelParameterSizeCallback`. T6. |
| A6 | Overhead benchmark T3; backend benchmarks on `analyze`; acceptance: W17 gaps explained. |

Tests are matrices: measurement × backend × compiled × unit kind
(training step, function), implausible combinations listed with reason.

## Open questions

| ID | Question |
|---|---|
| Q1 | ~~TF XPlane reading~~: TF's own `xplane_pb2` (D2). |
| Q2 | ~~JAX peak memory~~: per-phase peaks only where they rise (D2). |
| Q3 | ~~Window of `Timing`~~: fixed 100 units, adjustable. |
| Q4 | ~~Timeline plot~~: `BarResult`/`BarPlot` generalized by a start per bar, horizontal (A5). |
