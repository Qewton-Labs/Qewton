# Analyzers: Design decisions

Each heading names the requirements of [REQUIREMENTS.md](REQUIREMENTS.md)
it serves. Code follows [docs/CODE_DESIGN.md](../../../docs/CODE_DESIGN.md).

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

- in a training: callbacks, one per quantity;
- for a function: `analyze(f, measurements)` and
  `sweep(f_of_values, grid, measurements)`;
- for a training over hyperparameter values:
  `sweep_training(trainer, grid)`.

Each measurement gives its result; the results of one run, with the
hardware and settings, form a `ResourceReport`. The `ResourceAnalyzer`
reads reports and gives tables and plots with the existing table and
visualization classes.

The shared code (trainer, plan, data) only names what it runs, through a
backend scope. It holds no measurement and does nothing else for it.


## Modules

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

## A profiling part in every backend (P2)

A new part `profile` of `ComputingBackend` (backends DECISIONS), protocol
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

## The shared code names what it runs (R3)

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

## Device time is attributed through the scopes (R4)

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

## One callback per quantity (R10, R12)

Each callback owns its measurement; they measure separate quantities and
share no state. Where they meet, the rule is in the measurement: `Timing`
marks windows a trace overlapped (`ProfileBackend.tracing`) and leaves
them out of its median, and synchronizes only at the end of its windows.
A unit of a training holds the hooks of the callbacks before the
measuring callback in the list (it starts and ends in that callback's
hooks).

Compile units are known from the step functions, not guessed from
times: every `StepFunction` counts its `compilations` (JAX and TF when
the step is traced, torch when a CUDA graph is recorded, eager steps
none), `OptimizationPhase.compilations` sums them over a phase. The
first step of a phase and every step in which `compilations` rose are
compile units; whether a unit compiled is known when it ended
(`Measurement.unit_ended(values, compile)`). Host loops (L-BFGS, non-DL
optimizers) are a step like any other.

The callbacks register no `callback_objectives`: the tuner records their
values per trial (`TuneResultCollector.add_callback_info` allows values
without objective), and the `TuningAnalyzer` weighs them with the losses.
`TrainerState.start_training_timer`/`total_train_time` stay (wall time of
the whole training, not a measurement of units).

## Several ranks measure each their own (R15)

In a training over several devices every measuring callback runs on every
rank, as all callbacks do (optim DECISIONS). At the end of the training
each gathers the rows of every rank once (`gathered`: pickled through the
collectives) and adds the column `rank`; the trainer that started the
ranks takes the reports (`Callback.result`, `take_result`). Nothing of
this runs during the training: the analysis stays an extra module without
cost to the training it measures. The collectives of combining and
averaging run in scopes of `Component.COMMUNICATION`. TF cannot wait for
its devices under `MultiWorkerMirroredStrategy` (`sync_devices` raises):
on several ranks it waits by reading an element of every value.

## Functions and sweeps measure the same way (R1, R7, R8)

A function is measured as it is: an evaluation is
`lambda: graph.run(compiled=True)`, a native step or a classical solver
likewise; there is no wrapper type. The backend values in its result are
waited for only where a measurement needs it, so the measured time is
that of the work and not of an added synchronization.

`sweep_training` sets the values as a trial of the tuner does
(`set_hyperparameter` on a copy of the trainer), so a sweep and a tuning
change the same things, and names follow the tuner's rule (a name that
is none or several hyperparameters is an error). It is not built on the
tuner: a sweep evaluates resources and keeps every combination, also one
that ran out of device memory (`out_of_memory`), where the sweep goes on.

Every swept value is a parameter like any other: nothing is divided by a
size, since which value counts samples depends on the problem. A plot
divides by any swept value where asked (`per`).

## Reports (R2, R6, R13, R14)

A report holds the result table of each measurement and the hardware and
settings it ran with, so a saved report is read without the run. A
`MemorySplit` unit row also holds the parts noted by the callback
(parameters, optimizer state), so a report holds the whole split. Units
that compile are not split: their scopes are those of the tracing.

The trace export writes the trace event format with the standard library
only; viewers such as ui.perfetto.dev or `chrome://tracing` open it in a
browser, nothing is installed.

## The analyzer evaluates tables (R5, R7, R8)

Tables are computed per report and then stacked: reports differ in their
group columns (`phase`, swept values, none). Each measurement names its
own columns (`Measurement.columns`); the others name the group. Plots are
the table plots of `qewton.visualization`, as in `TuningAnalyzer`, so
both renderers draw them.

Variants are units with the same sequence of host scope paths and
compile flag, numbered by frequency: a step that also validates is not
averaged into a plain step. The timeline shows one real unit (median
host time) rather than a median per interval: its intervals stay
consistent with each other. The parts of the timeline are a type
(`TimelinePart`, mapped from `Component` and backward, with its color),
so colors are the same in every plot.

`compare`, `sweep`, `tradeoff` warn (`logging`) when the reports ran on
different hardware (`Environment.hardware`: host processor, device
model); other backends on the same hardware are comparable.

Tests are matrices: measurement × backend × compiled × unit kind
(training step, function), implausible combinations listed with reason.
