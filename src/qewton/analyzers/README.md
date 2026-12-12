# Analyzers

Measuring where time and memory go, in trainings, evaluations and any
function, and reading the results as tables (pandas) and figures
(`qewton.visualization`). Measurements run only when asked for: callbacks
of a trainer, `analyze(f, ...)`, `sweep(f_of_values, grid, ...)`,
`sweep_training(trainer, grid)`. The results of a run form a
`ResourceReport`; a `ResourceAnalyzer` evaluates one or several.
Requirements and design: [SPEC.md](SPEC.md), [PLAN.md](PLAN.md).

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
  component on the device.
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
