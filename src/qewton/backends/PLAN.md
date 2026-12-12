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

`ComputingBackend` has the parts `math`, `random`, `linalg`, `transfer`;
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
| `optim` | optimizers (`adam`, `sgd`, `lbfgs`; torch fuses Adam/SGD on CUDA by default), schedulers, `optimization_step(optimizer, values, losses_of)`, `scheduler_step`, `cleanup` (D4); `step_function` returns a `StepFunction` counting its `compilations` (D20) |
| setup | import order, GPU memory growth unless configured by the user, precision (`apply_float32_precision`, `register_backend`, D8) |
| `transfer` | `start(values, device)` returns a `Transfer` whose `result()` are the values on the device; `to` moves at once (D15) |
| `profile` | `wait(values)`, `memory(device)`, `reset_peak(device)`, `is_out_of_memory(error)`, `environment(device)`: measuring for `qewton.analyzers` (analyzers PLAN D2) |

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
  (torch: the reverse modes on values; second order in JAX and TF:
  reverse over reverse, under XLA the faster one, W17j).
- *Paths* (`graphs/plan.py`): `plan_steps` turns every operator step into a
  `DerivativeStep` with its `path` (`Plan.between(x, u)`) and resolved
  mode. Evaluating it gives the node f: x -> u, a replay of the path on
  the current values; a derivative on the path of another one is replayed
  through its own f (nested derivatives). The places differentiated with
  respect to are tracked (`grad.track`) once their value is there. f is a
  `DifferentiatedFunction`: an operator keeps in it the u its backend
  computed while evaluating f, a second-order one from the inner pass
  (`vjp`/`jvp` with `has_aux`); where the mode replays, later steps read
  that u, so a compiled step computes u once and differentiates the losses
  through one path (W17j).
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
- TF: parameters are tensors, as in JAX (no `tf.Variable`s: they are no
  `tf.Tensor`s, so type checks, saving and StateNodes would need a second
  class). A step differentiates the summed `losses_of` with a
  `GradientTape` that watches the values; the update is a `tf.function`
  over the values. The optimizers are torch's algorithms written in TF
  (Adam/AMSGrad, SGD; L-BFGS below), so results equal torch's; Keras has
  no L-BFGS and its Adam decouples the weight decay. The optimizer's own state
  (moments) lives in its `tf.Variable`s, updated in place: a step
  allocates only the new parameter values (measured, 34M parameters on
  one GPU: same step time as variables for everything, +10 % peak memory;
  moments as tensors too: +60 %). Every evaluation of the losses, also in
  the line search, passes its states on, as torch's closure.
- `optimization_step` returns the losses and the parameter values after
  the step; the phase assigns them to the nodes
  (`trainable_parameters.assign(values)`; torch returns its tensors,
  updated in place).
- JAX: parameters are arrays; `value_and_grad` of the summed `losses_of`
  (its compiled regions are jitted, the step around them is not: data
  nodes advance in it), the optax update jitted. Only the learning rate
  is a hyperparameter of the optax state (`inject_hyperparams`), set by
  the schedules. Complex parameters are optimized as real and imaginary
  part, as torch's optimizers do (`view_as_real`).
- L-BFGS in TF and JAX: torch's algorithm once for all backends
  (`backends/lbfgs.py`, on the `math` protocol: two-loop recursion,
  tolerances, `max_eval`, strong Wolfe line search) on the parameters as
  one flat vector; each evaluation, also in the line search, is a call of
  the step's losses with their states passed on, as torch's closure. So
  every backend takes torch's steps (`test_lbfgs_takes_the_steps_of_torch`).
  optax's L-BFGS, used in JAX before, traces the losses inside its line
  search (a `while_loop`) and compiled the PINN graph again in every
  iteration (S2: 139 s per step, now 1.6 s).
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
`REPLAYABLE`: every inner node; `STATEFUL`, `DIFFERENTIATES_INPUTS`,
`REVERSE_ONLY`: any).
Further properties (e.g. `INVERTIBLE`, `LINEAR`) join when something
reads them.

| Property | Meaning | Default |
|---|---|---|
| `TRACEABLE` | runs inside `jit`/`tf.function`: no Python decisions on values, no `.item()`, no foreign library | yes |
| `REPLAYABLE` | may run again on the same inputs with the same result and no effect (D3) | yes |
| `STATEFUL` | changes state of its own while running; the state is then an explicit input and output of the run (carried by the backend), never a Python attribute mutated during a traced run | no |
| `DIFFERENTIATES_INPUTS` | differentiates its outputs w.r.t. its inputs itself (a residual using a library's autograd); the plan prepares its inputs (D3) | no |
| `REVERSE_ONLY` | derivatives through it run in reverse mode only (its own rule, D10); derivatives in `AUTO` mode on a path through it choose reverse modes, explicit forward modes fail at setup | no |

Declared today: `DataNode` {`STATEFUL`}, `PlotNode` and
`FunctionWrappingNode` {}, `FunctionalBatchNorm` {`TRACEABLE`, `STATEFUL`,
and `REPLAYABLE` outside training}. Caches of computed values (e.g. the
grid of `GridEmbeddingND`) must not keep values of a traced run (W8).

The plan groups its steps into *regions* (`Plan.regions`, `Region` in
`graphs/plan.py`): maximal runs of `TRACEABLE` steps of one backend run as
one function compiled by it (`ComputingBackend.compile`), the other steps
run one by one between them. A compiled region reads a fixed list of
places (including those its derivatives read when they replay their
paths) and writes a fixed list; it is compiled once per evaluation phase
when it first runs, and the backend's compiler caches per input shapes.
Regions are used in compiled runs only (`graph.run(compiled=True)`, the
trainer's `compile`); other runs and runs reported node by node (progress)
run step by step. A compiled region returns only the values read after it
and those the run keeps (`keep`, the trainer keeps the losses); `value_of`
on a value not kept raises. `ComputingBackend.compile(function,
differentiated)` decides per region: NumPy runs it unchanged; torch uses
`torch.compile` unless the region is differentiated with respect to
values (a derivative step in it, a step on a derivative's path, a node
differentiating its inputs; torch cannot differentiate compiled functions
twice), and runs it eagerly with a warning where Inductor fails; JAX and
TF compile every region.

Steps without inputs (`ParameterNode`, data nodes) run first and are never
compiled: their values change between runs without any input changing,
so they are inputs of the compiled regions, not constants traced into
them. Nodes keep no values computed in a run (`GridEmbeddingND` computes
its grid in every run). JAX compiles a region with `jax.jit`; inputs that
are no arrays (an unconnected `fft_norm="forward"`) are static arguments.
Inside `jit` a value has no device: `device_of` gives the default device,
and arrays created there are placed with the computation.

### D6 Parameters (R13)

`ParameterNode` holds the backend's parameter object (torch leaf tensor,
TF tensor, JAX array). `TrainableParameters` know their node; a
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

- Triton and TensorFlow both carry LLVM; Triton's native library binds to
  TensorFlow's copy if TensorFlow was loaded first and crashes. The torch
  backend loads it with its own symbols first (`RTLD_DEEPBIND`), in any
  import order (T6).
- TF: memory growth (`TF_FORCE_GPU_ALLOW_GROWTH`), JAX: no
  preallocation, unless the user configured them.
- TF runs with NumPy behavior (`experimental_enable_numpy_behavior`):
  tensors are indexed with arrays and masks and promote types as NumPy,
  like the values of every other backend.
- One precision switch for float32 matmuls applied to every registered
  backend (`set_float32_precision(Float32Precision)` in
  `backends/selection.py`; each backend module calls `register_backend`,
  which applies the current setting): full
  precision by default (torch's default; accurate derivatives), TF32 on
  request (JAX's and TF's own default; 11–43 % faster for large networks,
  SPEC findings). The precision is an enum, each backend maps it to its
  library (torch `set_float32_matmul_precision` and cuDNN, JAX
  `default_matmul_precision`, TF `enable_tensor_float_32_execution`).
  Tests run at full precision. JAX float64 enables x64.
- One determinism switch the same way (`set_deterministic(True)`,
  `apply_determinism`): off by default (faster algorithms), on in the
  tests (`tests/conftest.py`). torch `use_deterministic_algorithms`,
  deterministic cuDNN and `CUBLAS_WORKSPACE_CONFIG=:4096:8`; TF op
  determinism (switched off through its private config, the public API
  only switches on; it requires seeded draws, which all of Qewton's
  are); JAX `--xla_gpu_deterministic_ops` in `XLA_FLAGS`; NumPy is
  deterministic. cuBLAS and XLA read their setting when the GPU starts:
  switched later, torch and JAX warn. torch and TF raise for an operation
  without a deterministic implementation. With the seed and the steps of
  runs (D11), a training repeats bit for bit on one machine. Tests:
  `tests/test_backends/test_matrix_determinism.py`.

### D11 Random numbers (R11)

A random value depends on a *key*, not on the draws before it: replays
(D3) and compiled regions see the same numbers, adding a node changes no
other node's numbers, and distributed runs derive keys per rank
explicitly (`fold_in(key, rank)`).

- `random.key(seed)` (None: drawn from the global generator),
  `random.split(key, n)`, `random.fold_in(key, i)`, and the context
  `random.keyed(key)`: inside, the backend's draws come from the key one
  after the other; outside, from the global generator (`set_seed`), as
  before. No draw takes a key itself; nodes and geometries draw as usual.
- A key is a value of the backend: JAX its keys (the key stream starts
  at the key), TF a seed of the stateless ops (every TF draw is
  stateless, seeded from the key or from the global generator), torch
  and NumPy two integers mixed by NumPy's `SeedSequence` (`HostKeys`):
  `keyed` seeds the global generator from the key and restores it
  afterwards (torch: `fork_rng`, covering `torch.distributions` too).
- In a graph, nodes that draw declare `NodeProperty.RANDOM` (the random
  sampler; a product sampler if a factor does). The plan gives each a
  number from its place (names of the GraphNodes around it and its own)
  and runs it in `keyed(fold_in(run key, number))`. The run key is a
  value of the run at its own place per backend (`run_key_place`), so
  compiled regions read it as an input and replays draw again what the
  run drew. `graph.seed(seed)` sets the seed (else drawn at the first
  run); seed and steps are saved with the graph.
- The *step* is the unit of repetition: `graph.run(mode, step=n)`; the
  run of step n in a phase has the key
  `fold_in(fold_in(key(seed), phase), n)`. Without `step`, a run takes
  the step after the last run of its phase; the phases count apart, so
  validation runs shift no training keys. The plan sets the step on
  every node during the run (`Node.set_step`, like `set_mode`; None
  outside runs): runs of the same step are repetitions of one
  evaluation, a node whose output depends on more than its inputs gives
  the same output again. The trainers run with their iteration as step,
  so all evaluations of an L-BFGS step (line search too) see one batch
  and one key; `FunctionEvalCallback` draws in
  `keyed(fold_in(fold_in(key(seed), phase), iteration))`.
- The DataLoader shuffles with NumPy on the host; without `shuffle_seed`
  its seed is drawn from the backend's generator. Each phase keeps its
  position and reshuffles with a generator of its own; a new step takes
  the next batch, the same step the same batch again. Unlike keys,
  batches follow each other: step n is the n-th batch only if each step
  ran once.
- Tests: `tests/test_graphs/test_matrix_random_keys.py` (same seed, runs,
  compiled, independent nodes, replay, sampler, saving, `keyed`),
  `tests/test_graphs/test_matrix_steps.py` (same step, keys of steps,
  phases apart, L-BFGS in both trainers).
- To be checked with each feature that evaluates again: checkpointing
  (no state updated twice), loops (a key per iteration), `vmap` (same or
  different numbers per element), distributed training (keys per
  rank).
- The same key gives different numbers per backend. Portable mode
  (`qewton.backends.set_seed(seed, portable=True)`, for every registered
  backend and those imported later) makes them equal: every public method
  of `RandomBackend` draws from a `PortableRandom` instead of the
  backend's own implementation (`_uniform`, ...; template methods, as in
  geometries). `PortableRandom` is one implementation on the `math`
  protocol: Threefry-2x32 on 32-bit words in int64 values (keys too);
  uniform numbers, integers, permutations and choices are bit-equal;
  normal, exponential, log-normal and Gumbel numbers transform in float64
  (Box–Muller) and are rounded to the dtype; the factor of a
  multivariate normal is computed on the host. Binomial, Poisson, gamma
  and beta numbers (rejection samplers) raise. Native generation stays
  the default; portable mode is for comparing backends (measured on an
  A6000, 1e6×3 points: JAX native 0.13 ms; Threefry in TF integer ops
  5.3 ms in `tf.function`, 14 ms eager; NumPy on the host plus transfer
  17–36 ms). Tests: the random matrix in both modes; graphs of one seed
  draw equally in every backend.
- Initialization of parameters by keys per parameter path (independent
  of the order of construction) builds on this; a task of its own.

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

Every backend has a name (`KNOWN_BACKENDS` in `selection.py`: `"numpy"`,
`"torch"`, `"tensorflow"`, `"jax"` → `module:Class`). Saving finds the
backend of a tensor among the registered (imported) ones and stores its
name; loading imports the backend of a name when first needed
(`backend_named`). `qewton` imports no backend library beyond the default.
The test registry takes its backends from the same table.

### D14 Logging (Q6)

`TensorboardLogger` writes with `tensorboard.summary.Writer`, which needs
no deep learning library, so it works with every backend; `tensorboard`
is an optional dependency, imported when the logger is created. Losses
reach loggers as Python floats (`backend.to_numpy`). TensorBoard imports
TensorFlow when it is installed; after the torch backend has loaded Triton
this is harmless (D8).

### D15 Data throughput (R19)

Datasets are held in memory, so a batch is one gather along the first
axis; its cost is the copy to the device, not the gather. A DataLoader
returns batch i, gathers batch i+1 (`DataSet.get_batch`) and starts it on
its way with `backend.transfer.start(values, device)`. The started batch
is used if the next run asks for the same data set and indices, else
dropped; after the last batch of a split the split is
reshuffled at once, so the next indices are known. The order of a split is
placed where its data set gathers fastest (`DataSet.placed_indices`, on
the data's device) once per order, so a batch is a slice of it and no
indices are copied per batch. No worker processes:
they pay off only for per-sample work (files, decoding, augmentation),
which Qewton's datasets do not do.

| Backend | Transfer |
|---|---|
| torch | host values to a GPU: page-locked (torch's caching host allocator) and copied on a stream of its own; `result()` makes the current stream wait for the copy. Otherwise moved at once. |
| JAX | `device_put`, which returns at once |
| TF | copied under the target device |
| NumPy | nothing to move (CPU only) |

The last smaller batch of a split is kept: a phase has at most two batch
shapes, so a compiling backend compiles once more, once. Padding with a
mask would reach every loss node.

The same primitive serves a later device boundary inside a graph (a first
part on the CPU, the rest on a GPU): the plan starts the transfer there.
Geometries that compute on their own device move points synchronously
(`Geometry._moved_to`, with a `DeviceTransferWarning`), since the result is
needed at once.

### D16 Fused GraphNodes (R5)

A `FusedGraphNode` (`graphs/control_nodes/graph_node.py`) is a GraphNode
with a fused implementation (`fused_forward`) that computes the same as its
inner graph. The inner graph stays its decomposition: matched, shown and
saved like every GraphNode's, so saved models keep their structure. A plan
runs the node as one step (`GraphNode.runs_inner_steps` is False while
`fused`); with `fused = False` it runs the inner steps and their values can
be looked at (after the graph plans anew). The equivalence of both ways is
a test matrix per fused node (`tests/test_graphs/test_matrix_fused_nodes.py`).
The fused operations are backend ops (`nn.linear`: `addmm` in torch for
2D inputs and weights, on the weight as stored (in, out); `F.linear` takes
it as (out, in) and copies the transposed gradient back, and reshaping
N-D inputs costs more host time than it saves). First fused node: `FunctionalLinear` (the affine map of
`Linear`). Later, an optimization tool may replace patterns of a graph
(e.g. MatMul → Add) by fused nodes.

### D17 No assignment into tensors

Library code never assigns into a tensor (`x[i] = v`, `x[:, 0] *= s`): JAX's
arrays are immutable, and wrapping tensors to allow it is excluded (plain
tensors on edges). It computes the new tensor instead (`where`, `stack`,
`concatenate`, multiplication by a vector of factors, `bincount` for sums
per index); where a loop sets parts one by one (point location in meshes),
`math.set_at(x, index, value)` returns `x` with the values set. `x` may be
changed by it (torch and NumPy assign in place, no copy) and is not used
afterwards. Assignments into Python lists, dicts and NumPy arrays of host
code stay. CPU scalars (0-d tensors) compute with tensors on any device in
every backend (JAX: uncommitted arrays), as torch's do.

### D18 State of a run

Values a run changes (running statistics of a BatchNorm, later random keys)
are held by a `StateNode` (`algorithms/building_blocks/state.py`), the
counterpart of the `ParameterNode`: it outputs its value, and a run, not
the optimizer, sets a new one. A node that changes a state declares which
output carries the new value of which input (`Updates("running_mean")` in
the output's annotation); such a node is `STATEFUL` and stays
`REPLAYABLE`, since the state is an explicit input.

- Plan (`plan_steps`): an output with `Updates` belongs to the StateNode
  its input reads. Each change has its own place; a later step reading
  the same StateNode reads the latest place (several users in one run see
  each other's changes, in plan order). Replays for derivatives read the
  places the first evaluation read and change nothing.
- After a run the graph assigns each StateNode the value of its last
  place (`Plan.state_updates`); compiled regions return these places.
  Runs that fail assign nothing.
- Training: the phase binds the states like the parameters
  (`StateNode.bound_to`); inside, runs assign to the binding, and
  `losses_of(values, states)` returns the losses and the states after the
  evaluation. `optimization_step(optimizer, values, states, losses_of)`
  passes the states of one evaluation to the next (L-BFGS) and returns
  losses, values and states; the phase assigns both. New states are not
  differentiated. Evaluations inside a line search (JAX) change no state.
- Backends compute new states without changing the old ones (torch:
  `F.batch_norm` on copies of the statistics).
- Python state (data nodes) only in nodes that are not `TRACEABLE`.
- Containers that run as one step (fused nodes, later Cond/Loop) pass the
  states of their inner nodes on as their own (loops: in the carry);
  built with Cond/Loop.
- Saving format 3: files of format 2 and older keep running statistics
  in ParameterNodes; `BatchNorm.upgrade` builds its inner graph anew with
  StateNodes holding the loaded values.
- Tests: `tests/test_graphs/test_matrix_state.py` (run eager and
  compiled, validation, shared state, replay, node call, Adam, L-BFGS).
- Later: distributed training combines states per kind (mean of
  statistics; keys stay different per device); random nodes need
  explicit keys in every backend (W11) to be replayable.

### D19 Placement of computations

torch, JAX and NumPy compute where their inputs are; TensorFlow runs every
operation without a `tf.device` context on its first GPU. Two backend
methods give the context a computation needs: `placed(values)` (on the
device of the values) and `on(device)`; both are empty contexts except in
TF. They are entered at the entries of computations only, not per op (a
`tf.device` costs up to 10 µs):
- `Node.__call__`: a node computes on the device of its inputs; compiled
  regions run under the device of their inputs.
- Geometries: the public methods of `Geometry` and `BoundaryGeometry`
  (`sample_random_uniform`, `sample_grid`, `contains`, `normal`,
  `create_mesh`) enter the context and call the implementations
  (`_sample_random_uniform`, ...) of the concrete geometries.

Operations of user code outside nodes and geometries follow TF's own
placement (a `tf.device` of the user places them).

`backend.available_devices()` lists the devices a backend can compute on
(CPU first), as the library sees them; a script chooses its device with
it (`qewton.cuda(0) in backend.available_devices()`). `cuda_available()`
in `config` asks `nvidia-smi`, which fails when driver and NVML library
differ although the libraries compute on the GPU.

### D20 A training step compiled as a whole (R5)

Replaces the parts of D4 and D5 it names, once done (TASKS W17). The
findings of the T5 benchmark (SPEC) show four causes of the gap to
native code; each part below removes one.

- **`TrainingStep`** (`optim/trainer/training_step.py`): the losses of one
  optimization step as a pure function `losses(parameter values, states,
  run inputs) → (losses by name, states)`; `inputs(iteration)` prepares
  the run inputs on the host. `GraphTrainingStep` splits the plan of each
  training graph (`Plan.split`): steps without inputs (data loaders,
  samplers, fixed parameters) and untraceable steps fed only by them run
  on the host, their values are run inputs; the parameter and state nodes
  and the rest are the function. Constraint weights are run inputs too
  (arrays, made anew only when they change, e.g. ramps).
  `FunctionTrainingStep` evaluates the trainer's functions (eagerly). The
  trainer assigns parameters, states and losses after the step; callbacks
  (validation) run before it, with the parameters as constants
  (`grad.constant`), so no autograd graph over them outlives a callback.
- **The backend compiles the step**: `OptimBackend.step_function(optimizer,
  losses_of, compiled)` returns the step `(values, states, inputs) →
  (losses, values, states)`. JAX: one `jax.jit` with the parameters and the
  optimizer state donated. TF: one function compiled by XLA, the optimizer
  state (moments, step count, learning rate) in variables; if XLA cannot
  compile it (a NumPy node), `tf.function` without XLA, with a warning;
  the parameter values live in variables of the step (an argument costs
  more per call than a variable). torch's optimizer updates its parameters
  in place. In both, values given that the step did not return (set from
  outside, e.g. by a callback) are assigned before the step.
  torch on a GPU: the step recorded as a CUDA graph and replayed, one
  recording per shape of inputs and states, all in one memory pool; inputs
  and states are copied into the recorded tensors before a replay; the
  learning rate is a tensor (schedules fill it), Adam `capturable=True`;
  one warm-up step on a side stream, then parameters and optimizer state
  reset; `backward` accumulates into the parameters only. What cannot be
  recorded (inputs not on the GPU, host calls) runs
  eagerly with a warning naming the first error; on the CPU torch runs
  eagerly. L-BFGS keeps its loop on the host and calls a compiled (JAX, TF)
  or recorded (torch) value-and-gradient. `GraphBasedTrainer(compile=True)`
  is the default: the first step takes 0.2–0.5 s (torch) and 1–5 s (JAX,
  TF), repaid after a few hundred steps. `DataLoader(drop_last=True)` is
  the default, so training batches have one shape and compile once.
- **Run inputs** (`RunInputs(fixed, varying, keys)`): what a run needs
  from outside its function, prepared on the host before it. A node
  without inputs that can run in the step (`Node.runs_in_step`: a
  `DataLoader` whose data arrays are on its device, a
  `RandomUniformSampler` without cache, filter or discretization)
  declares its inputs (`step_inputs() → (fixed, varying)`; the loader:
  the data arrays fixed, the order of the data and the position of the
  batch varying) and computes its output from them inside the function
  (`forward_in_step`: a gather; the sampler draws from the run key). The
  other nodes without inputs run on the host; their values are varying
  inputs. `Plan.split` gives the steps in the function their inputs
  (`Step.inputs`); it splits again when `runs_in_step` changes (a sampler
  starts serving its cache), and the step function is made anew. Data
  arrays are arguments of the compiled function, never constants of it.
  Keys: where keys are values of the backend (JAX, TF), the step number
  (`random.fold_data`), and the key is derived from seed, phase and step
  inside the function; where keys live on the host (torch, portable
  keys), the run key itself. torch's recording reads fixed inputs in
  place, copies a varying tensor only when it is another object than in
  the step before (the position each step, the order once per epoch), and
  seeds the CUDA generator from the keys before a replay, restoring it
  afterwards. Compiled draws are determined by the seed but differ from
  those of an uncompiled step in TF (XLA has its own generator) and torch
  (one generator for the recorded step, seeded per node in an eager one).
- **No synchronization per step**: losses stay on the device; they become
  Python floats where they are read (log interval, progress display,
  callbacks that check values, L-BFGS, which needs them).
- **Fallback**: a graph with a step of the function that is not traceable
  or of a second backend (`Plan.untraceable`) trains with compiled regions
  and the gradient outside; the trainer warns once and names the node.
  NumPy nodes (`numpy_call`) are traceable in JAX (and TF without XLA).
- **Backend corrections under XLA** (in `backends/tensorflow`): `AUTO`
  differentiates in reverse modes only (reverse, reverse over reverse),
  as a `ForwardAccumulator` makes XLA compile the step again at every
  call; convolutions with kernel 1 (no padding, one group) as matrix
  products. The DataLoader keeps the start of each batch on the device
  (made once per start), as every copy to the GPU in TF waits until the
  GPU has run what was queued before.
- **Acceptance**: R5 (time and peak memory) for every T5 case and backend,
  measured after each part, not only at the end.

### D9 Mixing backends (R6)

No code: sources declare their tensor class as dtype; merging dtypes
rejects two backends. Within the deep learning part of a graph there is
one backend. Other kinds of backends (NumPy, the FEM backend of
`equations`) meet it only through explicit conversion nodes, which the
dtypes then require.

### D10 Own derivatives and computations in NumPy

Two primitives in the protocols, both transformations of a function:

- `grad.custom_vjp(f, vjp)`: `f` with the rule `vjp(inputs, outputs,
  cotangents) -> input cotangents` as its derivative (JAX `custom_vjp`,
  TF `custom_gradient`, torch `autograd.Function`, NumPy `f`). A rule in
  backend operations is differentiated again: derivatives of any order.
  Reverse mode only; JAX cannot run a reverse rule forwards, so paths
  through such nodes are differentiated in reverse.
- `numpy_call(f, args, results)`: `f` on NumPy arrays, inside traced and
  compiled code too (JAX `pure_callback`, TF `numpy_function`; torch and
  NumPy call it). `results` gives shapes and dtypes. Not differentiable by
  itself.

Nodes use them by subclassing, `forward` stays as it is:

- `CustomDerivative` (with `Node`): the node implements `vjp(inputs,
  outputs, cotangents)`; calling it runs `forward` through
  `grad.custom_vjp`.
- `NumPyNode`: implemented with NumPy arrays (NumPy, SciPy, FEM
  packages), runs in graphs of every backend, inside compiled regions
  too. It implements `compute(*arrays)` and, to be differentiable,
  `vjp(inputs, outputs, cotangents)` on arrays. For higher orders its
  rule calls NumPyNodes with rules of their own (the adjoint of a solve
  is a solve). Expensive intermediates (factorizations) are state of the
  node or computed again.
- Tests: `tests/test_graphs/test_matrix_custom_derivative.py` (orders of
  derivatives, NumPy rules and nested NumPyNodes, AUTO modes, compiled
  regions, training eager and compiled against nodes of the backend).
- torch runs `numpy_call` outside `torch.compile` (`torch.compiler.disable`,
  a graph break), so NumPy code is not translated into torch operations.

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
| A first part of the graph on the CPU (reading files, preprocessing), later steps on a GPU; device and number of CPU cores chosen per node where supported | node devices; `transfer` at the device boundary (D15), started one iteration ahead |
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
| `data` | `DataLoader` starts the next batch ahead and places the order of a split on the data's device once per epoch (`DataSet.placed_indices`, D15) |
| `graphs/control_nodes/graph_node.py`, `algorithms/building_blocks/linear.py` | `FusedGraphNode`, `FunctionalLinear` fused (D16) |

## Order of work

See [TASKS.md](TASKS.md).

## Open questions

| ID | Question |
|---|---|
| Q1 | ~~Name and place of the steps-as-function capability~~: `Plan` in `graphs/plan.py` (D2). |
| Q2 | ~~How compiled runs are cached~~: per region and evaluation phase in the plan, made anew with every plan; per input shapes by the backend's compiler; parameters as inputs (D5). |
| Q3 | TF performance: `jit_compile=True`, `ForwardAccumulator` for forward-over-reverse. |
| Q4 | Semantics of derivatives inside loop bodies (total through iterations vs. partial per iteration), when loops are introduced. |
