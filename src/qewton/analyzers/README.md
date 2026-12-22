# Analyzers

Measuring where time and memory go, in trainings, evaluations and any
function, and reading the results as tables (pandas) and figures
(`qewton.visualization`). Measurements run only when asked for: callbacks
of a trainer, `analyze(f, ...)`, `sweep(f_of_values, grid, ...)`,
`sweep_training(trainer, grid)`. The results of a run form a
`ResourceReport`; a `ResourceAnalyzer` evaluates one or several.
Goals and status: [REQUIREMENTS.md](REQUIREMENTS.md); reasons: [DECISIONS.md](DECISIONS.md).

## Measuring

In a training, a callback per quantity:

| Callback | Measurement | Writes to `callback_info` |
|---|---|---|
| `TrainingTimeCallback(window=100)` | `Timing` over training steps | `Time per step [ms]` (median over the phases), `Compile time [s]` |
| `MemoryCallback` | `PeakMemory` per phase | `Peak memory [MiB]` (highest of the phases) |
| `TraceCallback(units=3, skip=1)` | `Trace` over a few steps per phase | `Device busy [%]` |
| `MemorySplitCallback(units=1, skip=1)` | `MemorySplit` over a few steps per phase; parameters and `OptimBackend.state_size` at the end of each phase | `Parameters [MiB]`, `Optimizer state [MiB]`, `Data [MiB]`, `Held by nodes [MiB]`, `Working memory [MiB]` |
| `EvaluationTimeCallback(f, units)` | `analyze(f, [Timing])` after training | `Evaluation time [ms]` |

All but `EvaluationTimeCallback` are `MeasuringCallback`s: a new
measurement per training, a group per phase, the result in `report`.

In a training placed over several devices every rank measures; at the
end of the training the callbacks gather the rows of every rank, with a
column ``rank`` (a group, as ``phase``; in `export_trace` a process per
rank), and the trainer that started the ranks takes their reports.
Communication between the ranks is the component `COMMUNICATION`. The
ranks exchange their rows once, after the training; the training itself
does nothing more than on one device.

For a function or over values:

```python
from qewton.analyzers import PeakMemory, ResourceAnalyzer, Timing, analyze, sweep, sweep_training

report = analyze(lambda: graph.run(compiled=True), [Timing(), PeakMemory()], label="fno")
report = sweep(lambda v: make_step(v["batch_size"]), {"batch_size": [256, 1024, 4096]},
               [Timing(), PeakMemory()])
report = sweep_training(trainer, {loader_batch: [256, 1024], "hidden_neurons": [64, 256]})
ResourceAnalyzer([report]).sweep_plot(x=loader_batch, lines="hidden_neurons")
```

- `analyze(f, measurements, warmup=1, units=100, label, accuracy)` calls
  `f` `warmup` times (compile units), then `units` times; `f` returns the
  values it computes, which are waited for.
- `sweep(f_of_values, grid, measurements, ...)`: a group per combination
  of `grid`, each measured as `analyze` does; `f_of_values(values)`
  builds its function.
- `sweep_training(trainer, grid)`: `grid` maps hyperparameters (objects
  or names, as for tuning) to values; each combination trains a copy of
  the trainer with its measuring callbacks.
- A combination that runs out of device memory is noted
  (`out_of_memory`), the sweep goes on.

## Reports

A `ResourceReport` holds a table per measurement (pandas), the
`Environment` (hardware, library versions, backend, dtype, precision,
compiled, determinism), `label`, `accuracy`, and for a sweep the swept
columns (`parameters`) and `out_of_memory`. It is saved with
`qewton.save`/`load`; `ResourceAnalyzer.load(*paths)` and `save(path)`
read and write several; `export_trace(path)` writes the trace event
format for ui.perfetto.dev or `chrome://tracing`.

| Measurement | Table |
|---|---|
| `Timing` | per window: group columns (phase or size), `units`, `seconds_per_unit`, `compile`, `traced` |
| `PeakMemory` | per phase or size: `device`, `in_use_bytes`, `peak_bytes` (None where unknown) |
| `MemorySplit` | per unit and scope: `unit`, `path`, `component`, `label`, `in_use_bytes` (at its start), `held_bytes` (after minus before); the unit row also `peak_bytes`, `data_bytes`, `nodes_bytes`, `parameters_bytes`, `optimizer_state_bytes` (noted by the callback, `resident`), so a report holds the whole split. `parts(unit row)`: resident (in use at the start), data and nodes (held by the outermost data and node scopes), working (rest of the peak; below zero where the step frees what was resident, e.g. torch's last gradients). Units that compile are not reported: their scopes are those of the tracing |
| `Trace` | per event and attribution: `unit`, `lane` (`host <thread>` or device stream), `on_device`, `name`, `start`, `end`, `component`, `label` (innermost scope), `path`, `backward`, `shared`, `compile`, `carried` (a scope carried to another thread), `copy` (direction of a copy kernel), `memory_start/end` and `host_memory_start/end` (read at the scope bounds on the thread running the units) |

## Views

Each view answers one question.

| Question | Table | Figure |
|---|---|---|
| How long does a unit take, how much memory does the run need? | `summary()` | – |
| What runs when in a typical unit, on which thread, on the device, where does a part wait, how does the memory change? | `timeline()`, `timeline_memory()` | `timeline_plot()` |
| Where does the time go, per component and node? | `components()` | `components_plot()` |
| Where does the memory go? | `memory()` | `memory_plot()` |
| How do time and memory scale with a value (batch size, width, ...)? | `sweep()` | `sweep_plot()`, `sweep_heatmap()` |
| Which method is better for its time? | `tradeoff()`, `compare(a, b)` | – |

A *unit* is what is measured once: a training step, a call of a function.

## Quantities

**Time**

- `seconds_per_unit`: median time of a unit, without the units that
  compile and those traced.
- `compile_seconds`: the time of the units that compiled (a compiled
  step, the first step building the optimizer state), once per phase.
- `host_seconds` (per component): time on the host in the component's
  scope but not in a scope inside it; component `unit` for the time
  outside every scope.
- `device_seconds` (per component): time of the kernels and copies of the
  component on the device. How finely the device time is split
  depends on how the step is compiled: eagerly, per node; in a program
  XLA compiles (JAX, TF), per node by the names in the program (part of
  it to the step); in a program torch compiles (`Compilation.STEP`, the
  regions of `REGIONS`), the program as a whole (`gradient`). For a split
  per node, train with `compile=False`.
- `device_busy`: share of the traced time the device computes. Low means
  the host limits the speed.

**Memory**

- `peak` / `peak_bytes`: the highest device memory in use during the run.
- The parts of a unit (`MEMORY_PARTS`):
  - `parameters` and `optimizer_state`: held for the whole training;
  - `other_resident`: the rest of what is in use when the unit starts,
    e.g. a library's workspaces or caches, and torch's gradients of the
    previous step;
  - `data`: the batch;
  - `nodes`: what the nodes hold when they are done, e.g. activations
    kept for the backward pass;
  - `working`: the rest up to the peak, intermediate values that live
    shortly. Below zero where the unit frees what was resident (torch
    frees the previous gradients).

**Measurement details** (`memory_details()`, `variants()`, the raw tables
of `table(...)`)

- `eager_peak`: the peak of the unit the memory is split in. The split
  reads the memory around every scope, which only an eagerly run unit
  has; the parts add up to this peak, which differs from `peak` where the
  run is compiled.
- `resident`: what is in use when that unit starts
  (`parameters + optimizer_state + other_resident`).
- Variants: traced units with the same sequence of scopes, e.g. the first
  step, a step that also validates. The timeline shows the most frequent
  one by default (variant 0); its title names the others.
- `shared` (raw trace): the number of scopes one kernel is attributed to
  (a kernel fused from several), whose time they share.

**Timeline**

- Lanes: a lane per host thread (`CPU · <thread>`, the work it issues or
  does, its innermost scope), `GPU · computes` (kernels), `GPU · copies`
  (copies, by direction). An empty stretch is a thread or the device with
  nothing to do.
- Parts (`TimelinePart`): `data`, `forward`, `constraint`, `backward`,
  `optimizer`, `step` (a compiled step as one call), `wait` (a thread
  blocked on the device or another thread), `other`, `other unit` (the
  neighbouring units' work, still running or already started).
- Memory over the unit: read on the host when a scope starts and ends,
  so it follows the work as it is issued; a compiled step shows the
  memory before and after it, not its peak inside.
