# Backends: Design decisions

Grouped by component; each heading names the requirements of
[REQUIREMENTS.md](REQUIREMENTS.md) it serves. How plans, regions, keys of
runs and states work in a graph is in
[graphs/DECISIONS.md](../graphs/DECISIONS.md), the training step in
[optim/DECISIONS.md](../optim/DECISIONS.md).

## Structure

### A backend is a set of protocol parts (P5, R7, R12)

`ComputingBackend` has the parts `math`, `random`, `linalg`, `transfer`,
`profile`; `DeepLearningBackend` adds `nn`, `grad`, `param`, `optim`
(`parts()`). Each part implements a protocol: a class
declared with `protocol=True` whose ops are abstract static methods. A
backend is a subpackage mapping these ops to its library; every other
module of Qewton is shared and calls the backend through them. Values on
edges are always the backend's own tensors: wrapping them would cost every
op and break JAX's and TF's tracing, whose tensor classes cannot be
subclassed.

| Part | Content |
|---|---|
| parts | every op of the protocol implemented, or declared `Unsupported()`; a part that does neither cannot be defined (`TypeError`) |
| dtype table | a `DTypeTable` in the backend's `dtypes.py`: the library type of every supported element dtype; ops with a `dtype` parameter call `DTYPES.native(dtype)`, `dtype_of` reads tensors back |
| tensors (methods of the backend) | `build_tensor`, `cast_dtype`, `to`, `device_of`, `dtype_of`, `to_numpy`, `from_numpy`, `save_data`, `load_data`, `memory_consumption`, `constant`, `numpy_call`, `compile`, `vmap` |
| `grad` | `vjp`, `jvp`, `custom_vjp`, `track`, `constant`, `replays`, `auto_mode` |
| `param` | `initialize`, `to`, `requires_grad` |
| `optim` | optimizers, schedulers, `optimization_step`, `step_function` |
| `transfer` | `start(values, device)` returns a `Transfer` whose `result()` are the values on the device |
| `profile` | `wait`, `memory`, `reset_peak`, `is_out_of_memory`, `environment`: measuring for `qewton.analyzers` |

Ops follow NumPy's semantics; the float dtype of the inputs is kept, and
created values are Float32 unless a dtype is given (R14). TF runs with
NumPy behavior (`experimental_enable_numpy_behavior`) for this.

### Unsupported ops are declared, not replaced (R7)

A part declares an op it does not provide as `Unsupported()`; calling it
raises `ValueError` naming the part and the op. `backend.unsupported_ops()`
lists them as `"part.op"`; the README's list is checked against it by
`test_the_readme_lists_the_unsupported_ops`. Nothing is replaced or wrapped
at runtime: the protocol only checks, when a part is defined, that every op
is implemented or declared.

### The backend in use (R4, R8)

Everything created without a backend takes the *backend in use*
(`backends/selection.py`): the one of the innermost `use_backend(...)`
context, else the one of `set_backend(...)`, initially
`DEFAULT_DL_BACKEND`. Constructors take `backend=None` and resolve it as
their first statement with `backend_or_in_use(backend)`. Objects with a
natural source of their backend take it from there: a sampler from its
geometry, a product from its factors, a DeepONet from its branch network,
a data loader from its dataset; a different backend given explicitly
raises `ValueError`. A traced function (`FromFunctionNode`,
`TrackedNode`) is traced inside `use_backend` of its own backend, so the
nodes created while tracing share it. Containers without computations of
their own (`GraphNode`, the wrapper node) keep the abstract `Backend`,
which makes their ports backend-neutral.

Every backend has a name (`KNOWN_BACKENDS`: `"numpy"`, `"torch"`,
`"tensorflow"`, `"jax"` → `module:Class`). Saving stores the name of a
tensor's backend; loading imports it when first needed (`backend_named`).
`qewton` imports no backend library beyond the default, so it imports with
any subset installed.

### Mixing backends is found by the dtypes (R6)

Sources declare their tensor class as dtype, and merging dtypes rejects two
backends. An edge that converts (`convert=True`) keeps the dtype of each end,
so other kinds of computation (NumPy, FEM) and backends meet only where it is
said; a graph moved in part does not go unnoticed.

### Traced values are not kept

`ComputingBackend.is_traced(value)` tells a placeholder of a function being
traced or transformed (a JAX tracer, a symbolic TF tensor, a torch value
inside `torch.compile` or `torch.func`) from a computed value. What keeps
values beyond a call (e.g. the points a sampler hands to its
`SampledGeometry` for plots) keeps computed ones only, so a compiled step
leaves the values of the last run that computed them (`Graph.remember`
too); `torch.compile` would otherwise return the placeholder as an extra
output and fail on it, and a JAX tracer kept would be read by the next
run.

For the same reason a GraphNode running as one step with nodes without
inputs inside (e.g. the parameters of a `Vectorized` node) is not compiled
as part of a region: like the steps of parameters, its values change
between runs without any input changing, and a compiled region would keep
the values of its first trace.

### No assignment into tensors

Library code never assigns into a tensor (`x[i] = v`): JAX's arrays are
immutable, and wrapping tensors to allow it is excluded. It computes the
new tensor instead (`where`, `stack`, `concatenate`, `bincount` for sums
per index); where a loop sets parts one by one (point location in meshes),
`math.set_at(x, index, value)` returns `x` with the values set (torch and
NumPy assign in place; `x` is not used afterwards). CPU scalars compute
with tensors on any device in every backend, as torch's do.

## Derivatives

### Operators once, on two primitives (R16)

Every differential operator (gradient, laplacian, hessian, jacobian,
divergence, rotation, symmetric gradient, normal derivative, partial) is
written once in `backends/grad.py` on `vjp(f, x, u)` and `jvp(f, x, t)`,
per mode (`REVERSE`, `FORWARD`, `REVERSE_OVER_REVERSE`,
`FORWARD_OVER_REVERSE`). `u` is passed when the value is at hand: torch
then differentiates its autograd graph and computes nothing again (`track`
marks x for it); the other backends evaluate f, the replayed path of the
graph (graphs DECISIONS). An operator hands the u it computed back
(`has_aux`), so a compiled step computes u once and XLA drops the second
forward pass (pi-deeponet JAX 2.07 → 1.46 ms, memory halved).

`AUTO` is resolved per backend from the sizes in the configurations
(`auto_mode`): torch the reverse modes on values; JAX and TF reverse over
reverse for second order, faster under XLA (pure JAX Laplacian, 2D, 64
wide: 0.38 vs. 0.51 ms forward over reverse). TF differentiates `AUTO` in
reverse modes only: a `ForwardAccumulator` makes XLA compile the step
again at every call, although its HLO does not change.

### Own derivatives and computations in NumPy (R17)

Two primitives, both transformations of a function:

- `grad.custom_vjp(f, vjp)`: `f` with the rule `vjp(inputs, outputs,
  cotangents)` as its derivative (JAX `custom_vjp`, TF `custom_gradient`,
  torch `autograd.Function`). A rule in backend operations is
  differentiated again: derivatives of any order. Reverse mode only; JAX
  cannot run a reverse rule forwards, so paths through such nodes are
  `REVERSE_ONLY`.
- `backend.numpy_call(f, args, results)`: `f` on NumPy arrays, inside traced and
  compiled code too (JAX `pure_callback`, TF `numpy_function`; torch and
  NumPy call it, torch outside `torch.compile`). Not differentiable by
  itself.

Nodes use the first by subclassing `CustomDerivative`, whose `vjp` takes
single values, all inputs, outputs and cotangents in turn: the form of a node,
so a node can be the rule (graphs DECISIONS, "Nodes in NumPy are called from
the backend around them"). Plans use both to run nodes of the NumPy backend;
whether a compiled function can call the host is a capability of the backend
(`compiles_host_calls`).

## Optimizers and compiled steps

### Parameters are plain tensors in every backend (R2, R13)

`ParameterNode` holds the backend's parameter object: a torch leaf tensor,
a TF tensor, a JAX array. TF uses no `tf.Variable`s for parameters: they
are no `tf.Tensor`s, so type checks, saving and state nodes would need a
second class. A run binds other values into the parameter nodes
(`trainable_parameters.bound`), so a run is a function of the parameter
values. Saving stays per backend.

### torch's optimizers in every backend (R2, R3)

The optimizers are torch's algorithms: TF implements Adam/AMSGrad and SGD
as torch does (Keras has no L-BFGS, and its Adam decouples the weight
decay), JAX uses optax (only the learning rate is a hyperparameter of its
state, set by the schedules), with an own transformation for AMSGrad:
optax's `amsgrad` takes the maximum of the bias-corrected second moments,
torch's of the moments themselves, which steps differently. The optimizer's own state lives in variables
in TF, updated in place (measured with 34M parameters: the same step time
as variables for everything, +10 % peak memory; moments as tensors too:
+60 %). Complex parameters are optimized as real and imaginary part, as
torch does.

A parameter without gradient (the bias of a last layer under a loss of
derivatives only) is the known deviation: torch skips it, JAX's gradient
is zero and TF treats it so. Without weight decay the step is the same
(zero moments, no update); with weight decay JAX and TF move the parameter
towards zero, torch leaves it. JAX cannot tell a missing gradient from a
zero one; `test_a_parameter_without_gradient_stays` records it.

L-BFGS in TF and JAX is torch's algorithm once for all backends
(`backends/lbfgs.py`, on the `math` protocol): two-loop recursion,
tolerances, `max_eval`, strong Wolfe line search, on the parameters as one
flat vector, so every backend takes torch's steps. Its arithmetic is one
function on a history of fixed shape (`LBFGS.direction`), compiled by the
backend; op by op it cost a dispatch per history entry (JAX 1332 vs. 79 ms
per step). The loop and the line search stay on the host: every loss
evaluation is a call of the compiled step. optax's L-BFGS traces the
losses inside its line search and compiled the PINN graph again in every
iteration.

### Each backend compiles the step its own way (R5)

`OptimBackend.step_function(optimizer, losses_of, compiled)` returns the
whole step `(values, states, inputs) → (losses, values, states)`:

- JAX: one `jax.jit`, parameters and optimizer state donated.
- TF: one function compiled by XLA (`tf.function(jit_compile=True)`); if
  XLA cannot compile it (a NumPy node), `tf.function` without XLA, with a
  warning. The step calls the concrete function of its argument shapes
  directly (matching the nested arguments in `tf.function` cost 0.45 ms
  per step), holds the parameter values in variables of the step (an
  argument costs ~25 µs per call, a variable ~5 µs), and counts the step
  number on the device: every value copied from the host to a GPU in TF
  waits until the GPU has run what was queued before.
- torch on a GPU (`STEP`): the gradient as one function compiled by
  `torch.compile`: `torch.func.grad` of the summed losses, the derivatives
  inside the graph by `torch.func` as well (`grad.functional`), since
  `torch.compile` cannot differentiate autograd's derivatives again (still
  so in torch 2.14). The compiled function gets detached parameter values
  (else autograd keeps its intermediate values for a derivative of the
  gradient: PINN 118 instead of 41 MB) and no keys (its draws come from
  the generator the recording seeds). Fusing and recording together pay
  off: native PINN step 2.85 ms recorded eagerly, 1.94–2.09 ms compiled,
  1.68–1.80 ms compiled and recorded; deeponet 26 % faster than recorded
  eagerly, large matrix products and convolutions (mlp, cnn) unchanged.
  Inductor's layout optimization is off: it switched the convolutions of
  cnn to channels-last, which pays off on tensor-core types only; in
  float32 the conversions cost 1.7 ms per step (device time 17.9 instead
  of 15.2 ms). Random draws stay torch's (`fallback_random`, also in
  compiled regions): from torch 2.14 on, Inductor otherwise draws with its
  own generator, other numbers than the keys give eagerly. Inside `torch.compile`, profiling scopes do nothing (reading the host
  there would make torch compile again when a measurement starts): the
  analyzer sees the compiled gradient as a whole.
- torch on a GPU, recording (`STEP` with the compiled gradient, `REGIONS`
  with the step as it runs): one
  recording per shape of inputs and states, all in one memory pool; inputs
  and states are copied into the recorded tensors before a replay; the
  learning rate is a tensor, Adam `capturable=True`; the keys seed the
  CUDA generator before each replay, also before each evaluation of an
  L-BFGS step. What cannot be recorded runs eagerly with a warning. On the
  CPU torch runs eagerly. A native torch PINN step is host-bound (GPU busy
  1.7 of 7.6 ms); the recording removes the host time (1.19 ms).

Regions of a graph run outside a training step are compiled by
`ComputingBackend.compile(function, differentiated)`: JAX `jax.jit`, TF
`tf.function`, torch `torch.compile` unless the region is differentiated
(torch 2.12 cannot differentiate compiled functions twice nor compile its
`torch.func` modes; Inductor failures run eagerly with a warning), NumPy
unchanged. `outside_compilation(f)` leaves a call out of `torch.compile`
where tracing its Python would cost more than it saves (a `Vectorized`
step); JAX and TF trace values only and run `f` as it is.

### Fused operations where they pay off (R5)

Fused ops are backend ops behind `FusedGraphNode`s (graphs DECISIONS):
`nn.linear` is `addmm` in torch for 2D inputs on the weight as stored (in,
out). An affine layer as MatMul + Add costs natively 6–9 % per training
step; `F.linear` with the transposed weight or reshaping N-D inputs costs
more host time than it saves. Under XLA, convolutions with kernel 1 are
matrix products, and TF's `einsum` names every axis instead of an
ellipsis: TF reshapes an ellipsis into one axis, after which XLA
transposes (TF fno 7.70 → 6.45 ms).

## Process

### Coexistence, precision, determinism and threads (R10, R14)

- Triton and TensorFlow both carry LLVM; Triton's native library binds to
  TensorFlow's copy if TensorFlow was loaded first and crashes. The torch
  backend loads it with its own symbols first (`RTLD_DEEPBIND`), in any
  import order.
- TF: memory growth (`TF_FORCE_GPU_ALLOW_GROWTH`), JAX: no
  preallocation, unless the user configured them.
- One precision switch for float32 matmuls applied to every registered
  backend (`set_float32_precision(Float32Precision)`, each backend module
  calls `register_backend`): full precision by default (torch's default;
  accurate derivatives), TF32 on request (JAX's and TF's own default;
  11–43 % faster for large networks). JAX float64 enables x64.
- One determinism switch the same way (`set_deterministic(True)`): off by
  default (faster algorithms), on in the tests. torch
  `use_deterministic_algorithms` and `CUBLAS_WORKSPACE_CONFIG`; TF op
  determinism; JAX `--xla_gpu_deterministic_ops`. cuBLAS and XLA read
  their setting when the GPU starts: switched later, torch and JAX warn.
  With the seed and the steps of runs, a training repeats bit for bit on
  one machine.
- One switch for the CPU threads the same way (`set_cpu_threads(n)`),
  the libraries' default (one thread per core) until set: the right number
  depends on the work (few for a training on a GPU or a shared machine,
  many for large tensors on the CPU), so Qewton does not choose it. With
  the default, torch splits even the small gathering and copying of a
  batch across all threads, whose OpenMP threads wait busily: on a machine
  with 56 cores under load, 33.9 ms per step of a GPU training with data on
  the host kept 33 cores busy, 1 thread 2.1 ms and one core. torch
  `set_num_threads` (any time), TF `tf.config.threading` (before TF starts:
  its global generator is made at the first draw, not at import, else
  importing the backend started TF; later, TF warns). XLA has no setting
  (its flags did not change the threads used); JAX warns and points to the
  process's cores (`taskset`). NumPy's own operations use one thread.

### Placement of computations (R10)

torch and NumPy compute where their inputs are. TensorFlow and JAX do too
for operations on tensors, but place what has no tensor input (constants
from Python values, draws, new variables and optimizer states) on their
first GPU. Two backend methods give the context a computation needs,
`placed(values)` and `on(device)`: `tf.device` in TF,
`jax.default_device` in JAX, empty in torch and NumPy. They are entered at
the entries of computations only, not per op (a `tf.device` costs up to
10 µs): `Node.__call__` (on the device of the inputs; a node without
inputs on its own device), the initial values of a `ParameterNode`,
building an optimizer and loading its state, compiled regions and steps
(on the device of the parameters), and the public methods of geometries.
TF reads optimizer states to the host under the CPU (else it copies
through its first GPU). TF draws on the target device from seeds made on
the CPU; normal numbers drawn on a GPU differ from those drawn on the CPU
in the last bits, so they depend on the device, not on whether a GPU is
visible. Binomial and Poisson numbers have no GPU kernel and are copied
there. `test_matrix_placement` (`--slow`, two GPUs) checks that nothing
of a run or a continued training computes on another device: TF's
placement log, JAX's transfer guard.
`backend.available_devices()` lists the devices a backend computes on, as
the library sees them; `nvidia-smi` fails when driver and NVML library
differ although the libraries compute on the GPU.

### Moving data (R19)

`transfer.start(values, device)` starts a copy and returns at once:

| Backend | Transfer |
|---|---|
| torch | host values to a GPU: page-locked and copied on a stream of its own; `result()` makes the current stream wait for the copy |
| JAX | `device_put`, which returns at once |
| TF | copied in a worker thread under the target device, as TF's copy waits for the GPU's queue; the worker carries the profiling scopes open where the copy started (`ProfileBackend.carried`) |
| NumPy | nothing to move |

How the DataLoader uses it is in [data/DECISIONS.md](../data/DECISIONS.md).

### Logging without a deep learning library

`TensorboardLogger` writes with `tensorboard.summary.Writer`, which needs
no deep learning library; `tensorboard` is optional, imported when the
logger is created. Losses reach loggers as Python floats.

## Random numbers (R11)

### Keys instead of a stream

A random value depends on a *key*, not on the draws before it: replays
and compiled steps see the same numbers, adding a node changes no other
node's numbers, and distributed runs derive keys per rank. `random.key`,
`split`, `fold_in` and the context `random.keyed(key)`: inside, the
backend's draws come from the key one after the other; outside, from the
global generator. No draw takes a key itself; nodes and geometries draw
as usual. A key is a value of the backend: JAX its keys, TF a seed of the
stateless ops (every TF draw is stateless), torch and NumPy two integers
mixed by NumPy's `SeedSequence` (`HostKeys`); `keyed` seeds the global
generator from them and restores it afterwards. Which key a node draws
from in a graph is in graphs DECISIONS; parameters draw their initial
values from a key of their path (algorithms README).

### Portable mode

The same key gives different numbers per backend. Portable mode
(`set_seed(seed, portable=True)`) makes them equal: every public method of
`RandomBackend` draws from a `PortableRandom`, one implementation on the
`math` protocol (Threefry-2x32 on 32-bit words in int64 values).
Uniform numbers, integers, permutations and choices are bit-equal; normal
and related numbers transform in float64 and are rounded to the dtype;
rejection samplers (binomial, Poisson, gamma, beta) raise. Native
generation stays the default: portable draws cost (1e6×3 points: JAX
native 0.13 ms, Threefry in TF 5.3 ms compiled).

## Vectorized runs (R20)

### `vmap` in `math`

`math.vmap(f, in_axes, out_axes)` runs `f` of single members over a
leading member axis. It is in `math`, not `grad`, so solvers on NumPy have
it too: torch `torch.func.vmap`, JAX `jax.vmap`, NumPy a loop
(`np.vectorize` maps scalar elements in Python, no faster). TF
`tf.vectorized_map` maps axis 0 only (other axes are moved first) and gets
a gradient of its own, the gradient of each member mapped again: in TF
2.20 XLA compiles a training step anew at every call when the gradient
runs through `vectorized_map` itself (2 s per `pinn-ensemble` step, 14 ms
with the own gradient). `ComputingBackend.vmap` gives each member the key
of the run with its member number folded in where keys are values (JAX,
TF, portable mode); torch and NumPy draw per member from their generator.

### `Vectorized` is a node of its own

`Vectorized` (`algorithms/building_blocks/vectorized.py`) is a GraphNode
around a `TRACEABLE`, not `STATEFUL` node, run as one step. No core
concept knows of members (docs/CODE_DESIGN.md): it stacks the values of
the parameters inside from general capabilities of `ParameterNode`
(`has_values`, `initial_values(m)`, `set_trainable_parameter`), when the
graph lets its nodes draw (a GraphNode before the nodes inside it). The
member axis is a `BatchAxes` before the inner port's axes (no new axes
type); the inner graph is matched with the configurations of one member
(`GraphNode.seen_inside`). The values inside are returned from `vmap`
stacked and kept by the inner graph, so `value_of` reads them after an
uncompiled run, as a frontend shows inner activations.

torch runs the step outside `torch.compile`: Dynamo traced the Python of
the inner graph run for minutes (466 s for a PINN, no faster after). A
torch training step with a `Vectorized` node therefore runs as `REGIONS`
(with a warning) rather than `STEP`; inside `vmap`, torch derivatives use
`torch.func.vjp`, as `autograd.grad` fails on batched values. An ensemble
pays off where one model leaves the device idle (REQUIREMENTS
Measurements). Elementwise optimizers train members independently; the
default reductions of constraints take the mean over all members, which
scales a member's gradient by 1/members (Adam unaffected), and L-BFGS
couples the members through one line search.

## Several devices (R15, R21–R24)

### One process per device (P6)

Every device is a process, a *rank* of a *world* of N, in every backend.
Each rank runs the same graphs on its local device; its values are plain
values of the backend, its part of the data. Why not one process driving
several devices:

- torch has no fast way in one process (`DataParallel` is deprecated).
- MPI-based solvers (FEniCSx) are one process per rank; coupling with them
  (S8) then needs no second model.
- Measured (FNO 64×64, global batch 128, 4 GPUs, ms per step): JAX loses
  nothing against one process driving all GPUs (16.4 vs. 15.9); TF gains
  (20.5 vs. 25.6, and steady: one process varied between 33 and 82 ms on 2
  GPUs). Splits are stated explicitly, not left to the compiler: JAX's
  GSPMD gathered the whole batch before every FFT (84.7 ms on 2 GPUs
  against 52.0 on one).

A rank sees only its own GPU (`CUDA_VISIBLE_DEVICES`, set before the
library starts): its device is `cuda(0)` in every backend, and TF and JAX
take no memory on other GPUs. Under a launcher it keeps entry `local_rank`
of the GPUs the launcher left visible. Rank and world are read from the
library, not held by Qewton.

### Starting: a controller or a launcher (R21)

- From a calling process, `run_on_ranks(function, devices, backend,
  args)` starts N fresh processes (spawn) and stays in control; the caller
  does not become a rank, as JAX cannot start its distributed runtime in a
  process that has computed already. A rank starts the runtime before it
  unpickles its function and arguments (they may hold values of the
  backend). `cloudpickle`, when installed (extra `parallel`), carries
  functions defined in a notebook. Data sets reach the ranks pickled.
  The ranks open their ports seconds after the caller chose them, once their
  library is imported. A port the system names as free may be given away until
  then, so the caller takes ports the system gives to nobody and keeps their
  block reserved while the ranks run (`reserved_ports`), against other
  trainings starting on the machine. Starting again after a failure would need
  to tell a taken port from other errors in every library.
- From a launcher, every process runs the script and calls
  `start(backend)`; rank and world come from the environment
  (`RANK`/`WORLD_SIZE`, `SLURM_PROCID`/`SLURM_NTASKS`, `OMPI_COMM_WORLD_*`,
  `PMI_*`), the coordinator from `MASTER_ADDR`/`MASTER_PORT` (default
  `127.0.0.1:29500`).

Rank 0 is the *main process*: what acts outside the process happens there
(optim DECISIONS).

### The `parallel` part

A part of every `ComputingBackend` (NumPy is a world of one; FEM backends
get the same part for their communicator): `start(rank, world,
coordinator)`, `stop()`, `rank()`, `world()`, and the collectives
`all_reduce` (sum, max, min), `all_gather(x, axis)`, `broadcast(x, root)`
on values of the backend, eager outside compiled steps and traced inside
them. `gathered(backend, obj)` gathers Python objects through them
(pickled bytes), `agreed(backend, n)` makes the ranks take the value of
the main process.

| Backend | Runtime | Collectives |
|---|---|---|
| torch | `torch.distributed`; a rank on a GPU uses `cpu:gloo,cuda:nccl`, so values on the host communicate too | `torch.distributed` and its functional collectives; recorded in a step's CUDA graph |
| JAX | `jax.distributed`, one local device per process | eager through the host (`multihost_utils`); in compiled steps `shard_map` collectives (`psum`, `all_gather`) |
| TF | `MultiWorkerMirroredStrategy` (NCCL on GPUs, ring on CPUs) with the rank's GPU given explicitly (the cluster resolver counts no GPU unless told, and the replica ran on the CPU) | the replica context's `all_reduce`/`all_gather`; max, min and broadcast by gather; complex values as pairs of real and imaginary parts (TF's collectives take no complex dtypes) |

Starting a rank takes 8–24 s on the CPU, mostly importing.

### Combining reductions, averaging gradients

A reduction over the divided dim (graphs RU9) combines across the ranks:
forward the value over all ranks, backward the cotangent times N to the
rank's own part, without a collective:

    combined = weighted + const(whole − weighted)

A sum has `weighted = N·local`; a mean of parts of sizes n_r has
`whole = Σ n_r·mean_r / n` and `weighted = local·n_r·N / n`, its count sent
in the same `all_reduce` as its values. The step then averages the
gradients over the ranks (`StepFunction.averaged`, one flat buffer per
dtype in the fixed parameter order; one buffer of mixed dtypes would turn
the real gradients complex), as DDP, `MultiWorkerMirroredStrategy` and `pmean`
do: every part of the data counts once, and loss terms every rank computes
alike (a regularizer, a boundary term) count once too. Summing with an
unscaled local derivative counted those N times; a collective's own
derivative (torch `all_reduce`, JAX `psum`) sums the cotangent again and is
not used. Every rank starts from the parameters of rank 0, so the ranks
stay equal step by step, and host loops (L-BFGS's line search) decide
equally.

### Compiled steps over ranks

Compiled by regions, a reduction that combines runs apart from the
regions, its collective eagerly between them, and the gradient is averaged
eagerly: no region communicates. A whole compiled step communicates
inside:

| Backend | `Compilation.STEP` over ranks |
|---|---|
| torch | the collectives are part of the compiled gradient and recorded in the step's CUDA graph with NCCL (Inductor and NCCL checked on RTX A6000); the rank is part of the generator seed of the recording, so every rank draws its own numbers |
| JAX | the step (and L-BFGS's evaluation) runs in `shard_map` over one device per rank (`OverRanks`), each array the rank's block of an array over the ranks, joined along its first axis without a copy, each scalar the rank's own of a replicated value (results keep their scalars apart, as their layout is fixed before tracing); values the last call returned or got go in as the arrays they were, as joining one costs about 0.5 ms of host time and making a scalar of a block of one as much; shape-type checks are off, as cotangents made inside derivatives do not carry the type of varying values |
| TF | the step runs in the rank's replica (`strategy.run` in `tf.function`) without XLA: collectives inside XLA functions crash the process (TF 2.20, NCCL; GPUs of compute capability 6.1 and 8.6), also in TF's own `MultiWorkerMirroredStrategy` without Qewton; Keras turns XLA off under a distribution strategy for this reason and all-reduces the gradients once per step with the same collectives (each about 1–2 ms, torch's 0.1 ms). TF over ranks is kept correct but not tuned further: XLA-compiled plan regions between the collectives would gain (fno on 2 GPUs 47 → 25 ms) but still lose against one GPU and need a step that runs regions inside STEP for one backend only; TF is used to bring in existing TF code as nodes, where torch and JAX serve training on several GPUs |

A batch that does not divide by N gives parts of unequal size. torch and
TF trace or record each rank's own step. JAX compiles one program for all
ranks, which needs the same shapes on every rank, so a step whose parts
differ (`RunInputs.equal_parts`, from the sources) runs eagerly, with a
warning. Compiled with unequal shapes it ran correctly on 3 CPUs and 3
GPUs, as every process compiled its own program; it is not relied on, as
XLA orders independent collectives by a cost model of the shapes, so
differing shapes may order them differently and hang.

### Failures (R22)

`run_on_ranks` sends a rank its function and arguments through a pipe of
its own after the rank started, not as arguments of the process:
starting a process writes its arguments into a pipe whose reading end
the controller still holds, so a rank that ends while it starts (e.g. a
script without `if __name__ == "__main__"`, which each rank runs again)
would leave the controller waiting forever. A rank ends when the
controller ends, also when it is killed. TF's workers listen on the
ports after the coordinator's, one per rank, so all of them are taken
free.

A rank reports its result or its error before it stops its runtime
(stopping waits for the other ranks in JAX). torch's NCCL cannot end
while CUDA graphs that recorded its collectives live: a rank drops its
function and arguments (the trainer with its recorded steps) and collects
them before it stops. An error, a crash (an exit
without result) or the timeout of `run_on_ranks` makes the controller end
every rank and raise; a rank's error is raised with its traceback as
cause. A rank that lost a crashed rank raises too (connection reset),
often before the controller sees the crash: the crash, the cause, is
raised then. A training has no timeout (it may take days). Under a
launcher, a rank waiting for a rank whose process is gone ends by its
library: torch with gloo at once, with NCCL after the timeout of `start`
(10 min); TF in about 10 s; JAX by its coordination service, which ends
the process. A rank that lives but never reaches a collective is excluded
by equal decisions on every rank; torch alone ends it by its timeout.

### Model parallel training and later stages (R24)

Every strategy is said with the same four parts. A new one adds a kind of
placement or of transfer, or an optimizer that uses several devices; it needs
no trainer, graph class or node method of its own.

| Part | Says | Where |
|---|---|---|
| placement | where a node computes: devices, and what is divided over them | `Node.placement` (`config/devices.py`) |
| placement of a value | which of its dims are divided; derived | `Splits`, `Placements` (`graphs`) |
| transfer | how a value gets from one placement to another | `Transfer`, inserted by the plan |
| update | which device updates which parameters | `OptimBackend`, `StepFunction` |

| Strategy | Placement | Transfer | Update | State |
|---|---|---|---|---|
| Samples divided | `DataParallel` | none; reductions combine | gradients averaged over the ranks | built |
| Layers on several devices | a `Device` per node | copy | one optimizer per device | placement and transfers built, update missing (below) |
| Layers on several devices, samples divided | several devices per rank | copy inside a rank | both of the above | open: a rank has one device |
| Tensor parallelism | weight dims of a node divided | gather, divide | each rank its part | open |
| FSDP | dims of parameters divided | gather before use | gradients reduce-scattered | open |
| ZeRO-1 | as `DataParallel` | none | each rank updates its part, then all-gather | open; `step_function` only |
| Spatial parallelism, FEM coupling | geometry dims divided (grids, dofs of a partitioned geometry) | exchange between neighbours; sample ↔ geometry division | as `DataParallel` | open; also a `POINTWISE` property for nodes that declare geometry axes but compute along them pointwise (graphs RU9), and a distributed FFT for an FNO |
| Pipeline | layers on several devices | as there, several batches under way | as there | open; needs steps of the plan that run at the same time |

**Layers on several devices: one optimizer per device.** The nodes are placed
with `Node.to`, a trainer without `device` keeps them, and gradients pass the
transfers. Only the optimizers expect all parameters on one device, so
`GraphTrainingStep` refuses others. The gradient is taken once over all
devices; then an optimizer of the library per device updates the parameters
there. This belongs in `backends/optim.py`, for all backends: `state_of` gives
one state in the order of the parameters, so it stays the state a training on
one device continues from, and schedules act on every optimizer. L-BFGS works
on all parameters as one vector, which lies on one device.

Tried on two GPUs (two layers, 3 steps; difference to one GPU):

| | parameters on two devices given to today's optimizer | one optimizer per device |
|---|---|---|
| torch | Adam, SGD equal, uncompiled only; compiled and L-BFGS raise | equal, uncompiled; its recorded update differed (2e-2, not explained: the update must run eagerly or be recorded per device) |
| JAX | raises | equal, uncompiled and compiled |
| TensorFlow | runs, but moves every parameter to the first GPU without a word | equal, uncompiled and compiled (6e-8) |

A whole compiled step (`Compilation.STEP`) stays on one device in JAX; there
the regions and each update are compiled.

**Several devices per rank.** Two things assume one device per rank: a rank
sees only its own GPU (`run_on_ranks` sets `CUDA_VISIBLE_DEVICES`), and
`DataParallel.local_device` is one device. The proposed generalization is a
mesh: devices in an array with named axes, and for each axis what is divided
along it (samples, a geometry, parameters, or nothing: layers placed on its
entries). `DataParallel` is the mesh with one axis dividing samples. A node
then holds the mesh and its place in it. The mesh comes with the first
strategy that needs it; it changes `config/devices.py`, `Splits` and
`run_on_ranks`, not the nodes.

Open until then: which rank runs a node placed on a single device in a run
over several ranks (e.g. a solver on the CPU), and how the others get its
values. Such a graph raises.

## Future features checked against this design

| Feature | Fits by |
|---|---|
| Control flow on graph level (`Cond`, `Loop`, time stepping) | graphs DECISIONS: inner graphs as functions under `lax.cond`/`tf.cond`/`while_loop` |
| FEM solves and hybrid FEM–NN training | own derivatives, nodes in NumPy, converting edges |
| Adaptive sampling depending on the model | the sampler is a non-traceable step after a compiled region |
| Varying point counts, meshes, refinement | recompiling per shape; padding with masks |
| Adaptive loss weights, second-order and natural-gradient optimizers | losses by name from a run as function of the parameters |
| Per-sample gradients | `vmap` over the gradient of one sample's loss |
| Graph networks of different sizes (packed batches) | `segment_sum`/`scatter` in `math`, a packed axis in the configurations |
| Recomputing activations to save memory | a `checkpoint(fn)` primitive, a flag of a GraphNode |
| Mixed precision (R18) | the precision switch extended by a policy |
| Export of a trained graph (ONNX, StableHLO, SavedModel) | a graph run is one function |

## Moving between devices and backends

### One `to` for device and backend (R4, R10)

A device and a backend together say where data lives and what computes
with it; moving to either goes over the same data. Separate methods per
class (`to(device)`, `to_backend`) listed that data twice, by hand and by
marks, and drifted apart. `to(device=None, backend=None)` of nodes,
graphs, geometries, data sets and meshes runs one move (`moving` in
`backends/moving.py`), which reads the marks; a class overrides
`_moved_with` only for what a mark cannot say: a `ParameterNode` stays a
parameter and is copied, a `DataLoader` moves its data sets only to the
backend (the device is where its batches go) and drops what it prepared.
A node records its placement in the base class (`Node.placement`, graphs
DECISIONS "Devices"); a process holds one device, so the device derived from
it is one also in a data-parallel training. Only a move to
another backend counts for graphs (below): configurations do not depend on
the device.

### Marked attributes move, nothing else (R4)

A move changes the node, graph or geometry itself, so the objects a
user holds stay valid. What moves is declared by the classes:
`BackendData[T]` (`backends/moving.py`) is `Annotated[T, mark]` on the
attribute's declaration, inherited by subclasses and read once per class.
Walking all attributes found the data too, but would also convert data a
node keeps in another backend on purpose (NumPy arrays on the host) without
anyone seeing it; names as strings or a registry like torch's buffers
(`__setattr__` on every assignment) were the alternatives. A marked
attribute may hold tensors, containers and objects that move themselves
(nodes, graphs, geometries, data sets, meshes) and objects with marks of
their own, whose `backend` is set too. The defaults
of input ports move with their node (a fitted mean of a normalization). One
move converts each object once and each tensor once, so shared data stays
shared (a mesh's vertices and its geometry's points).

The marks cannot be forgotten silently: after a move, a tensor of the old
backend or on another device left in a moved object (through containers and Qewton's objects,
not into nodes, graphs or marked objects, which a partial move may leave
behind) raises, naming the attribute.

### Tensors move with DLPack and share memory

Where the target computes on the device of a tensor, the tensor moves with
DLPack (`exchanged`, `from_exchanged` of each backend): it stays on its
device and the moved tensor shares its memory. Measured on an A6000, torch
to JAX: 2 GB in 0.17 ms shared, 6.9 ms with a copy on the GPU, 1.2 s
through the host. Sharing needs no memory beyond what the data holds; a
copy would double it while a move runs (a data set of 20 GB on a 48 GB
GPU). After a move no Qewton object holds the old tensors, so sharing
shows only through a tensor held outside, written in place. Only torch
writes in place, and in Qewton only its optimizers write, the parameters:
`ParameterNode` copies its values (`copy`), so a parameter is never shared.
A tensor that is not dense in memory is made dense, as TensorFlow takes no
other strides and JAX misreads them (a copy). Otherwise the data goes
through the host (NumPy as the target of a tensor on a GPU).

Each library has its own conditions, kept in its `exchanged`: torch exports
a tensor on a GPU only while that GPU is current, which TensorFlow changes
(it makes its last GPU current); TensorFlow exports only without a stream
to wait on, so its computations are finished before, and keeps int32
tensors in host memory also on a GPU, so their memory is reported as on the
CPU and the move places the moved tensor on the device afterwards.

### Graphs follow moves by a counter

A node does not know the graphs it is part of. Every move counts
(`moves()`); a graph matches again before its next plan, run, `config_of`
or connection when moves happened since it matched last, and drops what it
planned, compiled and computed. A comparison of two integers per run;
after a move every graph matches once again, also those not involved.
Back references from nodes to graphs would have to be kept through adding,
removing, copying and loading.

A graph with nodes of several backends needs `from_backend`: a part in
NumPy next to a torch model is deliberate, and moving it along unnoticed is
what the marks avoid.

### Optimizer states in torch's terms (R2)

All backends compute torch's algorithms, so their states mean the same:
`OptimBackend.state_of` gives an optimizer's state as torch names it
(Adam's moments, SGD's buffers, L-BFGS's history as lists), as NumPy
arrays of the real views of the parameters, and `load_state` takes it,
checking the kind of optimizer and the shapes. The kind is the type of the
state (`AdamState`, `SGDState`, `LBFGSState`), which also names its fields
and checks its shapes; the optimizer descriptions of `qewton.optim`
(`Adam`, ...) are not used for it, since the backends do not depend on
that package. TF and JAX keep L-BFGS's
history at a fixed size, oldest first, unused entries zero: a taken entry
has `ro > 0`, which tells the entries apart. torch keeps no Adam moments
of a parameter that never got a gradient; its state gives them as zero,
which they are in the other backends. Schedules carry their steps
(`schedule_steps`); the learning rate follows from the phase and the
schedule. Each backend translates only between its own state and this
form, not between each pair.

JAX's AMSGrad keeps optax's state type, but its `nu_max` is torch's
`max_exp_avg_sq` (see "torch's optimizers in every backend"), so it
carries over as it is.
