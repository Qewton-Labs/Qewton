# Backends: PLAN (working file)

How the requirements of [SPEC.md](SPEC.md) are met. Decisions D…, open
questions Q…, requirements R…, principles P… refer to the SPEC.

## Model

A backend is a subpackage of `qewton.backends`: mappings of names to its
library (ops, optimizers, schedulers) plus a fixed set of primitives. All
other modules are shared and call the backend through these. Values on
edges are always the backend's own tensors.

Two things are differentiated:

- **inputs** (PINN derivatives): a derivative step knows its *path* in the
  plan, the steps between the sources of its inputs; replayed, the path is
  a function f: x -> u, which the backend differentiates in the step's
  mode (D3);
- **weights** (training): the optimization step of the backend
  differentiates the loss of a run with respect to the parameters, which
  are bound into the ParameterNodes for that run (D4).

Both rest on one capability of the graph: evaluating a set of its steps as
a function of some values (D2). Control flow on graph level (D7) uses the
same capability.

## Decisions

### D1 Backend structure (P5, R7, R12)

`ComputingBackend` has the parts `math`, `random`, `linalg`;
`DeepLearningBackend` adds `nn`, `grad`, `param`, `optim` (`parts()`).
Each part implements a protocol (a class declared with `protocol=True`
whose ops are abstract static methods). Per backend:

| Part | Content |
|---|---|
| parts | every op of the protocol implemented, or declared `Unsupported()`; a part that does neither cannot be defined (`TypeError`) |
| dtype table | a `DTypeTable` in the backend's `dtypes.py`: the library type of every supported element dtype; ops with a `dtype` parameter call `DTYPES.native(dtype)`, `dtype_of` reads tensors back |
| tensors | `build_tensor`, `cast_dtype`, `to`, `device_of`, `dtype_of`, `to_numpy`, `from_numpy`, `save_data`, `load_data`, `memory_consumption` |
| `grad` primitives | `vjp(f, x)`, `jvp(f, x, t)`, `custom_vjp(fwd, bwd)`, `track(x)` (marks x for a backend that differentiates values, torch) |
| `param` | `initialize`, `to`, `bind(nodes, values)` for one run |
| `optim` | `setup_optimizer`, `do_optimization_step(phase, run_losses, ...)` (D4) |
| setup | import order, GPU memory growth unless configured by the user, precision (D8) |

The differential operators (gradient, laplacian, hessian, jacobian,
divergence, rotation, symmetric gradient, normal derivative, partial) are
written once in `backends/grad.py` on `vjp`/`jvp`, each per mode. A backend
may override an operator (torch reverse mode uses its values directly).

Ops follow NumPy's semantics; the float dtype of the inputs is kept, and
created values are Float32 unless a dtype is given (R14).

### D2 Steps as functions (graphs)

`graphs/plan.py`: a `Step` is one evaluation of a node at its place (the
node, the places its inputs read, the places of its outputs, its owner in
the graph); a `Plan` is the steps of a graph in order, inner graphs of
GraphNodes inserted at their places (`graph.plan`). `plan.evaluate(given,
mode)` runs the steps as a function of given values and returns all values
without storing anything; `plan.of(owners)` is the plan of some nodes.
`Graph._execute` and `Graph.evaluate` evaluate a plan and write the values
back after the run (during a run with a progress callback, after each
reported node, so that `value_of` sees its values).

### D3 Derivatives with respect to inputs (R16)

- *Primitives* (`backends/grad.py`, per backend): `vjp(f, x, u)` (u and
  its pullback), `jvp(f, x, t)`, `track(x)`, `replays(mode)` and
  `auto_mode(order, x_size, u_size)`. `u` is passed when the value is at
  hand; torch then differentiates its autograd graph and computes nothing
  again, other backends (and torch without u) evaluate f.
- *Operators* (`algorithms/building_blocks/derivatives.py`): every
  differential operator is a `DifferentialOperator` node that composes its
  derivative once from the primitives (Jacobian and Hessian per mode in the
  base class). `differentiation` is a `DifferentiationMode` of its order
  (`REVERSE`/`FORWARD`, `REVERSE_OVER_REVERSE`/`FORWARD_OVER_REVERSE`) or
  `AUTO`, which the backend resolves from the sizes in the configurations
  (torch: the reverse modes on values).
- *Paths* (`graphs/plan.py`): `plan_steps` turns every operator step into a
  `DerivativeStep` with its `path` (`Plan.between(x, u)`) and resolved
  mode. Evaluating it gives the node f: x -> u, a replay of the path on
  the current values; a derivative on the path of another one is replayed
  through its own f (nested derivatives). The places differentiated with
  respect to are tracked (`grad.track`) once their value is there.
- *Checks* when a graph is planned (ValueError): u depends on x; a mode
  that replays has only `REPLAYABLE` nodes on its path; x is floating; a
  node that `DIFFERENTIATES_INPUTS` itself (a residual with a library's
  autograd, `PINNConstraint(track_residual=False)`) uses a backend that
  differentiates values. Operators reject modes of the other order.
- `GradientTracking` and `TrackingObject.track_gradient` are removed; the
  tracker's derivative methods take an optional `differentiation`.

### D4 Training (R2, R3, R5, R12)

- The trainer stays. An `OptimizationPhase` builds the backend's optimizer
  from the parameter values (`trainable_parameters.values()`) and gives
  the backend's `optimization_step` the losses as a function of the
  values: `losses_of(values)` binds them into the ParameterNodes
  (`trainable_parameters.bound(values)`), runs the training step and
  returns the losses by name.
- `OptimBackend` (`backends/optim.py`): optimizers and schedulers as
  mappings of the library (`adam`, `sgd`, `lbfgs`, `step_lr`,
  `exponential_lr`, `cosine_annealing_lr`), `optimization_step`,
  `scheduler_step`, `cleanup`.
- torch: `optimizer.step(closure)` for every optimizer; the closure binds
  the values (its own leaf tensors), runs, sums the losses and calls
  `backward`. L-BFGS calls it repeatedly; the losses of the last call are
  the step's.
- TF (W10): parameters are `tf.Variable`s; a `tf.function` step with
  `GradientTape` and Keras `apply_gradients`.
- JAX (W9): parameters are arrays; the step is jitted: `value_and_grad` of
  the summed `losses_of`, optax update; the new values are written back
  into the ParameterNodes after the step.
- Losses by name allow steps with gradients per loss (adaptive loss
  weights), parameter groups with their own optimizer, Jacobians in
  parameter space (Gauss-Newton, natural gradient) and batching over
  parameters (ensembles).
- Distributed training (R15): gradients are reduced across devices inside
  `optimization_step` (DDP, `tf.distribute`, JAX sharding).

### D5 What can be compiled: node properties and regions

What a node declares about itself is one register, `Node.properties`, a
set of `NodeProperty` (`graphs/node_properties.py`); each property knows
how a container (GraphNode) gets it from its inner nodes (`TRACEABLE`,
`REPLAYABLE`: every inner node; `STATEFUL`, `DIFFERENTIATES_INPUTS`: any).
Further properties (e.g. `INVERTIBLE`, `LINEAR`) join when something
reads them.

| Property | Meaning | Default |
|---|---|---|
| `TRACEABLE` | runs inside `jit`/`tf.function`: no Python decisions on values, no `.item()`, no foreign library | yes |
| `REPLAYABLE` | may run again on the same inputs with the same result and no effect (D3) | yes |
| `STATEFUL` | changes state of its own while running; the state is then an explicit input and output of the run (carried by the backend), never a Python attribute mutated during a traced run | no |
| `DIFFERENTIATES_INPUTS` | differentiates its outputs w.r.t. its inputs itself (a residual using a library's autograd); the plan prepares its inputs (D3) | no |

Declared today: `DataNode` {`STATEFUL`}, `PlotNode` and
`FunctionWrappingNode` {}, `FunctionalBatchNorm` {`TRACEABLE`, `STATEFUL`,
and `REPLAYABLE` outside training}. Caches of computed values (e.g. the
grid of `GridEmbeddingND`) must not keep values of a traced run (W8).

The plan splits the steps into *regions*: maximal runs of traceable steps
are compiled as one function each, the other steps run eagerly between
them. Data steps are the common case of a non-traceable step at the start.
torch runs everything eagerly (optionally `torch.compile` per region).
Randomness inside a compiled region gets its key as an input (JAX).

### D6 Parameters (R13)

`ParameterNode` holds the backend's parameter object (torch leaf tensor,
`tf.Variable`, JAX array). `TrainableParameters` know their node; a
collection gives the values in order and binds other values for a run
(`bound`, restored afterwards). Saving stays per backend; moving a
project to another backend converts the saved arrays (later).

### D7 Control flow on graph level (future)

Nodes that choose between inner graphs (`Cond`) or repeat one (`Loop`,
`Scan`) are containers like GraphNodes, but are one step whose inner
graphs are evaluated as functions (D2) under a backend primitive:

| | torch | JAX | TF |
|---|---|---|---|
| `cond(pred, branches, operands)` | Python `if` | `lax.cond`/`lax.switch` | `tf.cond` |
| `loop(n, body, carry)` | Python `for` | `lax.fori_loop`/`lax.scan` | `tf.while_loop` |
| `while_loop(cond, body, carry)` | Python `while` | `lax.while_loop` | `tf.while_loop` |

- Matching gives what compiled control flow requires: the outputs of all
  branches are merged into one configuration, the carried outputs of a
  body with its carried inputs (no growing sizes), checked at setup.
- Tracking: Python `if`/`for` on traced values cannot be recorded; the
  tracker gets functions in the style of `lax.cond`
  (`cond(pred, true_fn, false_fn, *operands)`, `loop(n, body_fn, carry)`)
  that trace each function into an inner graph.
- Derivatives across a `Cond` step: the step lies on a path and is replayed
  (all backends differentiate their cond). Derivatives across a loop:
  reverse mode needs a fixed number of iterations (`scan`); a loop with a
  computed condition is forward mode only in JAX (R7). A derivative inside
  a body with respect to a value outside (e.g. spatial derivatives of a
  state after k time steps) is a total derivative through the iterations:
  forward mode carries the tangent with the state; see Q4.
- Decisions on Python values (hyperparameters, the iteration of training)
  are no control flow nodes; they change the plan (re-plan, retrace).

### D8 Coexistence and precision (R10, R14)

- torch imports Triton when the torch backend is imported (TensorFlow
  loaded first crashes Triton).
- TF: memory growth, JAX: no preallocation, unless the user configured
  them.
- One precision setting for float32 matmuls (`"highest"` default, TF32 on
  request) applied to every backend; JAX float64 enables x64.

### D11 Random numbers (R11)

Default: each backend's native generator (torch Philox/MT, JAX
Threefry, TF Philox). Portable mode (`random.set_seed(seed,
portable=True)`): every backend draws from one counter-based generator
(Threefry-2x32, as in JAX; TF has it; torch and NumPy get an
implementation in integer ops) with the same mapping of bits to uniform
floats and the same transforms to other distributions, so the same seed
gives the same numbers everywhere. Costs speed in torch and NumPy; meant
for comparing backends and reproducing results across them.

### D12 Unsupported ops (R7)

A backend part declares an op it does not provide as `Unsupported()`;
calling it raises `ValueError` naming the part and the op.
`backend.unsupported_ops()` lists them as `"part.op"`, and the README is
generated from it. Nothing is replaced or wrapped at runtime: the protocol
only checks, when a part is defined, that every op is implemented or
declared.

### D13 Choosing the backend (R4)

Everything created without a backend takes the *backend in use*
(`backends/selection.py`): the one of the innermost `use_backend(...)`
context, else the one of `set_backend(...)`, initially
`DEFAULT_DL_BACKEND`. Constructors take `backend=None` and resolve it as
their first statement with `backend_or_in_use(backend)`. Objects with a
natural source of their backend take it from there when none is given: a
sampler from its geometry, a product from its factors, a DeepONet from its
branch network, a data loader from its dataset (a dataset from its data);
a different backend given explicitly raises `ValueError`. A traced
function (`FromFunctionNode`, `TrackedNode`) is traced inside
`use_backend` of its own backend, so the nodes created while tracing
share it. Containers without computations of their own (`GraphNode`, the
wrapper node) keep the abstract `Backend`, which makes their ports
backend-neutral.

### D14 Logging (Q6)

`TensorboardLogger` writes with `tensorboard.summary.Writer`, which needs
no deep learning library, so it works with every backend; `tensorboard`
is an optional dependency, imported when the logger is created. Losses
reach loggers as Python floats (`backend.to_numpy`). TensorBoard imports
TensorFlow when it is installed; after the torch backend has loaded Triton
this is harmless (D8).

### D9 Mixing backends (R6)

No code: sources declare their tensor class as dtype; merging dtypes
rejects two backends. Within the deep learning part of a graph there is
one backend. Other kinds of backends (NumPy, the FEM backend of
`equations`) meet it only through explicit conversion nodes, which the
dtypes then require.

### D10 Foreign computations (FEM solves, NumPy/SciPy, simulators)

A node computing with another library is not traceable (D5) and runs
between compiled regions; inside a compiled region it is called as a host
callback (`jax.pure_callback`, `tf.numpy_function`). Its derivative, if
needed (e.g. a network predicting coefficients of a FEM solve, trained
through it), is a rule of its own (`grad.custom_vjp`, e.g. the adjoint of
the solve). A solver handle or factorization is state of the node (D5).

## Future features checked against this plan

| Feature | Fits by |
|---|---|
| `Cond`, `Loop`, `ScanNode` (time stepping, fixed-point coupling; planned in `equations`) | D2, D7 |
| FEM solves and hybrid FEM–NN training | D9, D10 |
| Adaptive sampling depending on the model (residual-based refinement) | D5: the sampler is a non-traceable step after a compiled region |
| Varying point counts, meshes, refinement | recompiling per shape (Q2); padding with masks (domain masks exist) |
| Adaptive loss weights, min-max training, second-order and natural-gradient optimizers, LBFGS | D4 |
| Ensembles, parameter studies, per-sample gradients (batching over parameters or inputs) | D4 run as function of parameters; nodes without in-place ops |
| Graph networks, message passing on meshes (scatter, segment sums, sparse matrices) | functional scatter ops in `math` (Q5 of SPEC); sparse formats differ per backend (R7) |
| Recomputing activations to save memory (checkpointing) | primitive `checkpoint(fn)`, a flag of a GraphNode |
| Nodes on different devices, sharded parameters, data-parallel training | node devices (graphs DECISIONS), D4 |
| Mixed precision | D8 precision setting extended by a policy |
| Export of a trained graph (ONNX, StableHLO, SavedModel) | D2: a graph run is one function |

## Changes per module

| Module | Change |
|---|---|
| `backends` | protocols (D1), shared operators in `grad.py`, torch rewritten behind them, new `jax/`, rewritten `tensorflow/`, setup (D8) |
| `graphs/graphs.py` | steps as functions (D2), paths of derivative steps (D3), data steps before the compiled part (D5) |
| `algorithms/building_blocks/derivatives.py` | derivative nodes with `mode`, operating on (u, x, f); `GradientTracking` removed |
| `algorithms/building_blocks/parameters.py` | `bind` for one run (D6) |
| `graphs/pipelines/pinn_pipeline.py` | no GradientTracking |
| `optim/trainer` | losses returned by the step; no torch calls (`training_controllers` uses no private backend methods) |
| `graphs/nodes.py` | traits `traceable`, `replayable`, `stateful` (D5); nodes that are not traceable, not replayable or stateful declare it (samplers, Dropout, BatchNorm) |
| code using tensor methods (`.detach`, `.item`, `.device`, ~25 files) | through the backend (R9) |
| `optim/trainer/callbacks/log_callback.py` | logging without `torch.utils.tensorboard` (Q6 of SPEC) |

## Order of work

See [TASKS.md](TASKS.md).

## Open questions

| ID | Question |
|---|---|
| Q1 | ~~Name and place of the steps-as-function capability~~: `Plan` in `graphs/plan.py` (D2). |
| Q2 | How compiled runs are cached (per graph and input shapes) and invalidated (re-plan, changed parameters). |
| Q3 | TF performance: `jit_compile=True`, `ForwardAccumulator` for forward-over-reverse. |
| Q4 | Semantics of derivatives inside loop bodies (total through iterations vs. partial per iteration), when loops are introduced. |
