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
| `PeakMemory` | peak device memory per phase or call | a statistics read and reset per phase or call |
| `MemorySplit` | a few units per group: memory held after each scope (node, data, gradient, update), split of the peak; per node in an eager run only | a memory read per scope within the units, none outside |
| `Trace` | a few units per group under the backend profiler (after the skipped and one preparing unit): host and device intervals per component and node, device busy share | high within the window, none outside |

Measuring is switched on by the user only (P1), in one of two ways, with
the same measurement classes:

- in a training: callbacks, one per quantity (D5);
- for a function: `analyze(f, measurements)` and
  `sweep(f_of_values, grid, measurements)` (D6);
- for a training over hyperparameter values:
  `sweep_training(trainer, grid)` (D6).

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
| `measurements.py` | `UnitValues`, `Measurement` (ABC), `Timing`, `PeakMemory`, `Trace`, `MemorySplit` |
| `analyze.py` | `analyze`, `sweep` |
| `training_sweep.py` | `sweep_training` |
| `callbacks.py` | `MeasuringCallback`, `TrainingTimeCallback`, `MemoryCallback`, `TraceCallback`, `MemorySplitCallback`, `EvaluationTimeCallback`, `ModelParameterSizeCallback` (moved) |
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
| `is_out_of_memory(error)` | whether an error says the device memory ran out (a sweep names the combination and goes on) |
| `scope(Scope)` | context naming the work inside it (`component:label`), on the host and, while tracing a compiled function, in its program; the base class reads the memory around it while a `MemoryRecording` runs (the backend's own context is `_scope`) |
| `trace(device) -> DeviceTrace` | context running the backend profiler; its events after it closes |
| `environment(device) -> dict` | device model, library and CUDA versions |

| Backend | `memory` / `reset_peak` | `scope` | `trace` |
|---|---|---|---|
| torch | `memory_allocated`, `max_memory_allocated` (held by tensors), `reset_peak_memory_stats` | `record_function`, only while the backend's trace runs (else 7.8 µs per scope) | `torch.profiler`; with a GPU present, the first trace keeps CUPTI for the process: JAX and TF record no kernels after it (`Trace` warns) |
| JAX | `device.memory_stats()`; no reset: a phase reports its peak only where it rose | `TraceAnnotation` (host) + `jax.named_scope` only while JAX traces | `jax.profiler.trace`; the trace file jaxlib writes (gzipped JSON) read with `gzip`/`json` |
| TF | `get_memory_info`, `reset_memory_stats` | `profiler.experimental.Trace` (host) + `tf.name_scope` only inside `tf.function` | `tf.profiler.experimental` at its default levels (TF 2.20 ignores `ProfilerOptions`), XPlane read with TF's own `xplane_pb2` (no new dependency) |
| NumPy | `None` | host interval while a trace runs | host intervals only |

Name scopes are stacks restored on exit; they are entered only where they
name something (tracing), so a scope may end out of order (a unit opened
in one callback hook, closed in another). Events (`backends/profile.py`)
are intervals: lane (host or device stream), start, end, name,
attributions (scope path, backward). A scope's path holds the scopes that
contain it (`ScopeIntervals`), not those it only overlaps.

Memory at a scope's boundaries is read on the host without waiting: in
torch, JAX and TF an eager operation allocates its result when it is
issued (measured: three allocations of 64 MiB read as 192 MiB right
after). So "held after the node" (in use after minus before) needs no
synchronization; a peak within a node would, and is not split. Reading the
profiler output is backend code (`xla_profile.py` shared by JAX and TF).
No reader needs a dependency beyond the backend library itself.

### D3 Scopes in the shared code (R3, "no magic")

The shared code names what it runs, at points it already has; nothing is
wrapped or replaced:

| Where | Scope |
|---|---|
| `BaseTrainer`: callback hooks of a step | `CALLBACK:<class>#<place>` |
| `OptimizationPhase.do_optimization_step`: inputs, step function, `finish`, scheduler | `RUN_INPUTS`, `STEP`, `FINISH`, `SCHEDULER` |
| `Plan._run`, step inputs of a node: each plan step | `Step.scope` |
| backend step functions: gradient, update | `GRADIENT`, `OPTIMIZER` |

`Component` (`backends/profile.py`) is an enum. A node names its
component (`Node.component`: `FORWARD`; `Constraint`: `CONSTRAINT`,
`DifferentialOperator`: `DERIVATIVE`, `DataNode`: `DATA`); a plain
forward step inside a GraphNode takes its owner's (the steps of an
`MSEConstraint` are constraint work). The label is the node inside its
owner, `owner#id>node#id` (names need not be unique). No type switch.
A torch step calls its closure before the update (L-BFGS: inside it), so
the gradient is not inside `OPTIMIZER`.

Outside a trace, a scope costs nothing in compiled steps (JAX, TF: only
names at trace time; torch CUDA graphs: no Python at all) and little in
eager ones (torch: no-op without trace; JAX/TF: an annotation without a
running profiler, ~2 µs). Callbacks run on the host only and never in a
compiled function: their scopes (`ProfileBackend.host_scope`) are opened
only while a trace or a `MemoryRecording` runs. T3 checks it.

### D4 Attribution (R4)

A kernel gets the scopes open on the host thread that launched it
(correlation id of the launch); within a compiled program also those of
its instruction:

- **JAX, TF (XLA)**: the scopes become the `op_name` metadata of the
  instructions (HLO). A kernel is mapped to its instruction by name
  (`fusion_3` ↔ `fusion.3`) or the profiler's `hlo_op`, the instruction
  to the scope paths of the ops it contains (fusions: those of its
  computation; several: a shared kernel). A library kernel (cuBLAS) of a
  JAX command buffer (a CUDA graph, run in dependency order, not program
  order) is mapped to the one library call none of whose producers runs
  after it and none of whose users before; where several are possible it
  stays with the enclosing scopes (measured: 82–85 % of a small JAX step's
  device time attributed below the step, TF 93 %, others 100 %). The
  program is read once per trace (JAX: `lower(...).compile().as_text()`
  at the program's first call in the trace, `JaxProgram`; TF: the
  `HloProto` in the XPlane).
- **torch eager**: backward kernels are launched by autograd's thread;
  they get the path of the forward op with the same `sequence_nr`
  (accumulating gradients: the scopes of the thread waiting in
  `backward()`, `ScopeIntervals.elsewhere`).
- **torch CUDA graph**: in a trace, the first step of each recording
  runs the recorded function eagerly (`TorchGraphStep._template`); the
  kernels of later replays get the attributions of the template's kernels
  they align with (difflib on kernel names). Replays keep their timings;
  template kernels are reported as an eager step.
- **Without XLA** (TF graph, TF eager backward): kernels run on executor
  threads without scopes and get the scopes of the calling thread.
- **Backward** is told apart by JAX (`transpose(...)`) and TF
  (`gradient_tape/`) in compiled programs and by torch always; JAX and TF
  eager report it under `GRADIENT` only.

Cost of a scope outside a trace (one call, µs): torch 0 (no-op), JAX
1.9, TF 2.7; only paid in eager steps; compiled steps pay at trace time
only.

### D5 Callbacks (R10, R12)

| Callback | Measurement | Writes to `callback_info` |
|---|---|---|
| `TrainingTimeCallback(window=100)` | `Timing` over training steps | `Time per step [ms]` (median over the phases), `Compile time [s]` |
| `MemoryCallback` | `PeakMemory` per phase | `Peak memory [MiB]` (highest of the phases) |
| `TraceCallback(units=3, skip=1)` | `Trace` over a few steps per phase | `Device busy [%]` |
| `MemorySplitCallback(units=1, skip=1)` | `MemorySplit` over a few steps per phase; parameters and `OptimBackend.state_size` at the end of each phase | `Parameters [MiB]`, `Optimizer state [MiB]`, `Data [MiB]`, `Held by nodes [MiB]`, `Working memory [MiB]` |
| `EvaluationTimeCallback(f, units)` | `analyze(f, [Timing])` after training | `Evaluation time [ms]` |

All but `EvaluationTimeCallback` are `MeasuringCallback`s:
a new measurement per training, a group per phase, the losses of a step
as its values, the result in `report`.

Each callback owns its measurement; they measure separate quantities
and do not share state. Where they meet, the rule is in the measurement:
`Timing` marks windows a trace overlapped (`ProfileBackend.tracing`) and
leaves them out of its median, and synchronizes only at the end of its
windows.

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
one GPU; looked up only when a measurement needs them) are waited for
where a measurement needs it. An evaluation is
`lambda: graph.run(compiled=True)`, a native step or a classical solver
likewise; no wrapper type.

`sweep(f_of_values, grid, measurements, ...) -> ResourceReport`: `grid`
maps names to values (`{"batch_size": [...], "n_points": [...]}`); every
combination is a group, `f_of_values(values)` builds its function.
`sweep_training(trainer, grid)`: `grid` maps hyperparameters (the
objects or their names, as the tuner sets them) to values; each
combination trains a copy of the trainer (`set_hyperparameter`, as a
trial of the tuner) and its measuring callbacks' reports are joined, the
values a column of every row. A name that is none or several of the
trainer's hyperparameters, or swept twice, is an error (as for tuning).
A combination that runs out of device memory is recorded
(`out_of_memory`) and the sweep goes on. Every swept value is a
parameter like any other: nothing is divided by a size (a plot can
divide by any swept value, `per`).

### D7 Report (R2, R6, R13, R14)

`ResourceReport`: the result table of each measurement (pandas), the
`Environment` (from `profile.environment` plus Qewton settings: backend,
dtype, precision, compiled, determinism), `label`, `accuracy`; a sweep
names its swept columns (`parameters`) and the combinations that ran out
of memory (`out_of_memory`).

| Measurement | Table |
|---|---|
| `Timing` | per window: group columns (phase or size), `units`, `seconds_per_unit`, `compile`, `traced` |
| `PeakMemory` | per phase or size: `device`, `in_use_bytes`, `peak_bytes` (None where unknown) |
| `MemorySplit` | per unit and scope: `unit`, `path`, `component`, `label`, `in_use_bytes` (at its start), `held_bytes` (after minus before); the unit row also `peak_bytes`, `data_bytes`, `nodes_bytes`, `parameters_bytes`, `optimizer_state_bytes` (noted by the callback, `resident`), so a report holds the whole split. `parts(unit row)`: resident (in use at the start), data and nodes (held by the outermost data and node scopes), working (rest of the peak; below zero where the step frees what was resident, e.g. torch's last gradients). Units that compile are not reported: their scopes are those of the tracing |
| `Trace` | per event and attribution: `unit`, `lane` (`host <thread>` or device stream), `on_device`, `name`, `start`, `end`, `component`, `label` (innermost scope), `path`, `backward`, `shared`, `compile`, `carried` (a scope carried to another thread), `copy` (direction of a copy kernel), `memory_start/end` and `host_memory_start/end` (read at the scope bounds on the thread running the units) |

`Serializable` (`qewton.save`/`load`), round trip tested;
`ResourceAnalyzer.export_trace(path)` writes the trace event format (JSON, standard library only); viewers such as ui.perfetto.dev or `chrome://tracing` open it in a browser, nothing is installed.

### D8 Analyzer (R5, R7, R8)

`ResourceAnalyzer(reports)` (labels unique), `ResourceAnalyzer.load(*paths)`
and `save(path)` (`qewton.save` of the list of reports); tables are pandas
with a row per report (`report`) and group, plots are the table plots of
`qewton.visualization` in a `Figure`, as in `TuningAnalyzer`. Each table is
computed per report and then stacked: reports differ in their group
columns (`phase`, a size, none). Each measurement names its own columns
(`Measurement.columns`); the others name the group.

| Method | Output |
|---|---|
| `table(measurement)` | the rows of a measurement of all reports |
| `filter(**columns)` | reports with the rows of given values (`phase`, `unit`, `report`, a size, `variant`) |
| `summary()` | per report and group: median time per unit, compile time, peak (`PeakMemory`), device busy share, accuracy |
| `variants()` | per report and group: variants, units, share, median time, compile, scope sequence |
| `components(variant)`, `components_plot` | time per unit per component and node: host time exclusive (outside inner scopes; `unit` outside every scope), so the parts add up to the unit; device time of the attributed kernels; `TableBar` per component |
| `timeline(variant)`, `timeline_memory(variant)`, `timeline_plot` | the typical unit of a variant (median host time, neighbours traced): a lane per host thread with its innermost scope, `GPU · computes`, `GPU · copies` (empty where nothing runs); each interval a part of `TimelinePart` (an enum: `TimelinePart.of(component, backward)`, its color) (the neighbouring units' work `other unit`, a blocked thread `wait`); device and host memory over the window; plot: one panel with the memory change since the unit started (GPU, CPU) above `TableBar` lanes on one time axis, fixed part colors |
| `export_trace(path)` | trace event JSON (a process per report and group, a thread per lane) |
| `memory()`, `memory_plot()` | peak of the real run and per recorded unit the parts (`MemorySplit.parts`); stacked `TableBar` |
| `sweep()`, `sweep_plot(x, lines, y, per)`, `sweep_heatmap(x, y, color)` | per sweep report and combination (`ResourceReport.parameters`): time per unit, peak, `out_of_memory`; line plot: x a swept value, a line per value of a second (`OverlayAxis`), a slider per further one, `per` divides by a swept value; heatmap over two swept values (`TableHeatMap`), combinations out of memory empty |
| `compare(a, b)` | per component and node (host, device seconds) and memory part: a, b, difference |
| `tradeoff()`, `tradeoff_plot()` | time over accuracy with `on_front` (Pareto); `TableScatter` |

`compare`, `sweep`, `tradeoff` warn (`logging`) when the reports ran on
different hardware (`Environment.hardware`: host processor, device
model); other backends on the same hardware are comparable. Variants:
units with the same sequence of host scope paths and compile flag,
numbered by frequency. The timeline shows one real unit rather than a
median per interval: its intervals stay consistent with each other.
A unit of a training holds the hooks of the callbacks before the
measuring callback in the list (it starts and ends in that callback's
hooks).

## Changes per module

| Module | Change |
|---|---|
| `backends` | part `profile` (D2) per backend; `OptimBackend.state_size`; scopes in `step_function` |
| `graphs/plan.py` | `Step.component`; scope in `_run` |
| `optim/trainer` | scopes in `Trainer.run`, `OptimizationPhase`, `_GraphPart.losses`; `step_function_builds`; traced steps in the state |
| `data/dataloaders` | scope in `step_inputs` |
| `optim/tuner` | `TuningAnalyzer` moved to `analyzers` (hard cut) |
| `optim/trainer/callbacks` | `ModelParameterSizeCallback` moved to `analyzers` (hard cut) |
| `visualization` | `TableBar` (a bar per row from a start column, horizontal); `BarResult` with `start`, `horizontal` (Q4) |
| benchmarks | native and Qewton cases through `analyze` |

## Order of work

| ID | Task |
|---|---|
| A0 | ~~Spike per backend~~: done 2026-12-09, results in D2, D4. |
| A1 | ~~`ProfileBackend` `wait`, `memory`, `reset_peak`, `is_out_of_memory`, `environment`; `Timing`, `PeakMemory`, `UnitValues`; `analyze`, `sweep`; `ResourceReport`, `Environment`~~: done 2026-12-09, `tests/test_analyzers/test_matrix_measurements.py`. |
| A2 | ~~`TrainingTimeCallback`, `MemoryCallback`, `EvaluationTimeCallback`; tuner records them~~: done 2026-12-09, `StepFunction.compilations`, `OptimizationPhase.compilations`; `tests/test_analyzers/test_matrix_training_callbacks.py`. |
| A3 | ~~`scope`, `trace`; scopes in the shared code; `Trace`, `TraceCallback`; attribution~~: done 2026-12-09, `tests/test_analyzers/test_matrix_trace.py` (T1). Variants, timeline and trace export (T4) moved to A5: they evaluate `Trace` rows. |
| A4 | ~~Memory split in eager runs. T5 split~~: done 2026-12-09, `MemoryRecording`, `MemorySplit`, `MemorySplitCallback`, `OptimBackend.state_size`; `tests/test_analyzers/test_matrix_memory_split.py`. The compiled peak against the backend's statistics (T5) is `PeakMemory` (A1). |
| A5 | ~~`ResourceAnalyzer` (with variants, timeline, `export_trace` from `Trace` rows); bars with a start; move `TuningAnalyzer`, `ModelParameterSizeCallback`. T4, T6~~: done 2026-12-10, `tests/test_analyzers/test_matrix_resource_analyzer.py`, `TableBar` in `tests/test_visualization/test_matrix_tables.py`. |
| A6 | ~~Overhead benchmark T3; backend benchmarks on `analyze`; acceptance: W17 gaps explained~~: done 2026-12-10. T3 (`tests/benchmarks/analyzer_overhead.py`, median of 3): summary level 0.0–0.7 % on steps of 2 ms and more, 2.2–2.6 % on the smallest (JAX deeponet 0.64 ms, JAX/TF pinn, TF deeponet): 10–25 µs per step, within R9's absolute bound (two callbacks, the wait closing each window; spread between runs ±1 %). Made cheaper on the way: `UnitValues` looks its values up lazily, callback scopes only while recording (D3). `backend_steps.py` measures through `TrainingTimeCallback`/`MemoryCallback` and `analyze`; `step_reports.py` saves reports with `Trace` per case. Gaps and fixes: backends SPEC findings (A6), open in W17i, W17j. Found in the analyzer: torch kernels launched through the driver (cutlass, Triton) were dropped from traces (`test_trace_keeps_kernels_launched_through_the_driver`). |

Tests are matrices: measurement × backend × compiled × unit kind
(training step, function), implausible combinations listed with reason.

## Open questions

| ID | Question |
|---|---|
| Q1 | ~~TF XPlane reading~~: TF's own `xplane_pb2` (D2). |
| Q2 | ~~JAX peak memory~~: per-phase peaks only where they rise (D2). |
| Q3 | ~~Window of `Timing`~~: fixed 100 units, adjustable. |
| Q4 | ~~Timeline plot~~: a new table plot `TableBar` (start column, horizontal); `BarPlot` (data plots) unchanged (A5). |
