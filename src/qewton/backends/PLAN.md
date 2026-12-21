# Parallel runs: Plan

Working file: how the requirements of [SPEC.md](SPEC.md) are met. Decided
points carry a date, open ones are in "Open questions". Spikes:
scratchpad `dp_spike/` (2026-12-16/17), results below.

## MD1 Execution model: one process per device

Every device is a process, a *rank* of a *world* of N (MP1). Each rank
runs the same graphs on its local device; tensors are always local
values of the backend, never wrapped (backends DECISIONS). A rank's
values are its part of the data; the data configurations say which dims
are split (MD3).

Why one process per device in every backend (user, 2026-12-17):

- torch has no fast way in one process (DataParallel is deprecated).
- MPI-based FEM solvers (dolfinx) are one process per rank; coupling
  (MS6) then needs no second model.
- Measured on 4 GPUs (MD11): JAX loses nothing against one process (16.4
  vs. 15.9 ms); TF gains (20.5 vs. 25.6 ms and stable, one process
  orchestrating all GPUs varied between 33 and 82 ms on 2 GPUs).

### Starting: controller and workers (MR7)

- **From a calling process** (script, notebook, application): the caller
  is the *controller*. `run_on_ranks(function, devices, backend, args)`
  starts N fresh worker processes (spawn), which are the ranks, and stays
  in control. It does not become a rank itself:
  JAX cannot start its distributed runtime in a process that has computed
  already (`jax.distributed.initialize() must be called before any JAX
  calls`, checked 2026-12-17), and the caller has usually built and
  evaluated its model. The workers get the trainer as the Tuner's do
  today (pickled, `spawn`); the controller receives history and losses
  while they train and parameters and states at the end, assigns them to
  its own graph and continues as after a training on one device (MS4).
- **From a launcher** (`torchrun`, `srun`, `mpirun`): every process runs
  the script and calls `start(backend)` first; rank and world come from
  the environment (`RANK`/`WORLD_SIZE`, `SLURM_PROCID`/`SLURM_NTASKS`,
  `OMPI_COMM_WORLD_*`, `PMI_*`), the coordinator from
  `MASTER_ADDR`/`MASTER_PORT` (default `127.0.0.1:29500`: one machine).
  Rank 0 is the main process; there is no controller.

In both, the *main process* (rank 0) does what happens once (MR8).

A rank sees only its own GPU (`CUDA_VISIBLE_DEVICES`, set before the
library starts): its device is `cuda(0)` in every backend, and TF and
JAX use no other GPU. Under a launcher the rank keeps entry
`local_rank` of the GPUs the launcher left visible, or the one it chose
(2026-12-18). Rank and world are not held by Qewton: the backend part
reads them from its library (one truth, no second state).

A rank reports its result or error to the controller before it stops its
runtime (stopping waits for the other ranks in JAX). An error, a crash
(exit without result) or the timeout makes the controller end every rank
and raise; the error of a rank is raised with its traceback as cause
(MR10, 2026-12-18). A training the trainer started has no timeout (a
training may take days): a rank raising or crashing in any step ends the
training on all ranks, the trainer raises its error, and no process
outlives it (MW5, 2026-12-21). A rank that loses a crashed rank raises
too (gloo: connection reset), often before the controller sees the
crash: an error reported while a rank has ended with a nonzero exit code
raises the crash, the cause. Without a controller (a launcher), a rank
waiting in a collective for a rank whose process is gone ends by its
library: torch with gloo at once (connection reset; NCCL: the timeout of
`start`, 10 min), TensorFlow in about 10 s (the collective is aborted),
JAX by its coordination service, which ends the process. A rank that
lives but never reaches a collective (control flow differing between
ranks) is excluded by equal host decisions (MD7); torch alone ends it by
the timeout of `start`.

## MD2 Backend part `parallel` (MP5)

A protocol part of `DeepLearningBackend` (later also of FEM backends,
which need the same ranks; NUMERICAL_METHODS_PLAN reserves a `comm` part
for exactly this):

| Op | Meaning |
|---|---|
| `start(rank, world, coordinator)`, `stop()` | the backend's distributed runtime in this process |
| `rank()`, `world()` | this process in the world, read from the library (0 and 1 without `start`) |
| `all_reduce(x, op)` (`sum`, `max`, `min`), `all_gather(x, axis)`, `broadcast(x, root)` | eagerly, on device values; a mean is weighted by its caller |
| traced variants used inside compiled steps | see MD6 |

A part of `ComputingBackend`: NumPy is a world of 1 (`start` with more
ranks raises), FEM backends get the same part. Code without a backend of
its own (sources, callbacks) asks the backend that communicates, the one
of the placement (MD3).

| Backend | Runtime | Collectives |
|---|---|---|
| torch | `torch.distributed` (a rank on a GPU: `cpu:gloo,cuda:nccl`, so values on the host communicate too; on CPUs `gloo`) | `all_reduce` inside the recorded CUDA graph works (checked); functional collectives inside `torch.compile` |
| JAX | `jax.distributed` (one local device per process; gloo between CPUs) | eager through the host (`multihost_utils`); in steps `shard_map` over the global mesh, `psum`/`pmean`/`all_gather` |
| TF | `MultiWorkerMirroredStrategy` (NCCL on GPUs, ring on CPUs) created at `start` with the rank's GPU as its device (the cluster resolver counts no GPU unless told; the replica then ran on the CPU); worker `i` at the coordinator's port + `i` | `replica_context.all_reduce`/`all_gather` (max, min and broadcast by gather) |

Checked on 2 and 4 GPUs with NCCL (2026-12-19, pinky): all collectives in
every backend, values on the GPU and on the host of a rank, results on the
rank's GPU; a rank failing while another waits in NCCL ends all ranks.

Starting a rank on the CPU (2026-12-18, cronus): 7.5 s for NumPy (mostly
`import qewton`), torch 8–13 s, JAX 9–15 s, TF 16–24 s for 1–4 ranks.

## MD3 Splits are said by dims of the data configurations (MP3)

A *split* says: this dim is divided across the ranks along an axis of the
*mesh* (for data parallelism one mesh axis, `data`, of size N). Each rank
holds a contiguous part of the dim; the declared size is the size of the
whole (the global batch, all collocation points).

- **Which dims**: a dim is the same dim wherever matching put it into the
  same group (merged objects share a representative), bound to a
  HyperParameter or not. Checked 2026-12-17/18 for fno, deeponet, pinn and
  an ensemble: the batch dim of a DataLoader, the unbound grid dims
  (64×64) and the point dim of a sampler are the same objects from the
  source to the reductions of the losses; the member dim of a `Vectorized`
  ensemble stays a dim of its own. Splitting by axes kind would not do:
  members are `BatchAxes` too, PINN points are `GeometryAxes`.
- **Who says it**: a source knows its sample dim (DataLoader: the dim of
  its `BatchAxes`; PointSampler: the point dim of its `GeometryAxes`).
  Data parallelism splits the sample dims of the sources of the graphs
  over `data`. Later, nodes split other dims themselves (an FEM node the
  dofs of its partitioned geometry, a parameter its own dims for FSDP).
- **Where it lives**: not in the declarations (matching never changes
  them; a split is chosen per training, not when a node is built) but in
  the graph's *placement* (user, 2026-12-18: a device and a split both say
  where a graph computes, so one method). `to(placement)` takes a device
  (one rank, as today) or a placement over several devices: a mesh of
  devices and which dims are split over which of its axes.
  `DataParallel([cuda(0), cuda(1)])` is the placement that splits the
  sample dims of the graph's sources over all its devices; each rank's
  values are on its local device, which `node.device` gives (device
  architecture phase C). The trainer's `device=` takes a placement as
  well. The plan resolves it: for every step, which of its input and
  output dims are split.

## MD4 What nodes do with split dims (MP4, MP8, MR4, MR5)

A node does not know what it receives (an FCN gets a batch or points
under its ellipsis), but it knows the positions it declares, and matching
puts every concrete dim into one position of every node (user,
2026-12-18). What decides is the position a split dim lands in, not the
kind of the data. Checked 2026-12-18 (fno, pinn): for every node place the
stand-ins of its declared axes, expanded and taken to their
representatives, show the position of the split dim (fno: batch in
`BatchAxes` of FNO block, spectral and 1×1 convolutions, `ChannelMLP`, in
`EllipsisAxes` of activations, `Add`, `Flatten`, losses; pinn: points in
`EllipsisAxes` of FCN, `Linear`, `MatMul`, `Laplacian`, losses).

| Position of the split dim at the node | Rule |
|---|---|
| explicit `GeometryAxes` or `FeatureAxes` (convolutions, FFT, pooling, interpolation) | couples: raises at planning |
| `BatchAxes` | independent, unless the node says it couples samples |
| `EllipsisAxes`, the dim reappears at an output: same group, or a `BroadcastDim` of it with size 1 or itself | independent |
| `EllipsisAxes`, the dim is gone at the outputs (reductions, `Slice` or `Concat` along it, `Flatten` merging it) | a reduction that declares how its parts combine is combined across ranks; anything else raises |
| the output structure is open (matching could not follow it) | raises: the split can not be followed |

The rule is the convention of config N4 (elements under batch axes and
ellipses computed on their own). Checked 2026-12-18 over the library
(scratchpad `design/locality.py`: each node in a small graph, every batch
and geometry dim split; computed whole and in halves):

- Wherever the rule says independent, halves equal the whole (math,
  activations, `MatMul`, `Norm`, `Inner`, `Transpose`, reductions along
  other axes, shape operations along other axes, `Linear`, FCN, QRES,
  HarmonicFCN, PINN residual with Laplacian on split points, `Conv1D/2D`
  with and without padding, pooling, `Interpolate`, `GridEmbeddingND`,
  `SpectralConv`, `ChannelMLP`, CNN on a split batch), except `Dot`
  (computes (N, N), declares (N, 1); a bug) and `BatchNorm` in training
  (the declaration below).
- Splitting a grid raises at every convolution, FFT, pooling,
  interpolation and grid embedding; halves differ there indeed.
- Where matching lost the structure (`Slice` with indices, `Repeat`, the
  per-channel weight of `SoftGating`) the rule raised conservatively;
  fixed in MW0b (`relate` of `Slice` and `Repeat`; broadcasting no longer
  ties axes together by dims of size 1 it replaces, config N3).
- The benchmark graphs: fno (also with soft gating), cnn, deeponet,
  pi-deeponet, pinn, pinn ensemble: independent up to the `Mean` of the loss, which
  combines.

No declaration is needed for nearly all nodes: the rules read what nodes
declare already. GraphNodes need none; their inner nodes are checked at
their places. The declarations that remain:

- `ReductionNode`s say how partial results combine: `Sum`, `Mean` (sum and
  count), later `Max`, `Min`; `Std` none and raises. One class attribute
  each.
- `FunctionalBatchNorm` couples samples in training only (batch
  statistics and their running averages); in evaluation it normalizes
  with the running statistics, sample by sample. It has
  `NodeProperty.MIXES_BATCH` in `properties_in(TRAIN)` only: it mixes along
  every position it declares as `BatchAxes`. The check of a run reads
  `properties_in` of its mode. Its parallel version (statistics
  combined across ranks, MR5) is optional; without it a split batch
  raises in training and runs in evaluation.

The remaining risk: a node of one's own that couples along a position of
its ellipsis and keeps its size (a softmax or cumulative sum along an
`axis` argument) is taken as independent; such a node declares the
positions it couples. The library has none (checked 2026-12-18).

Built in MW2a (`graphs/splits.py`, 2026-12-19): the kind of a position is
read from the node's declaration (`Axes.elements_apart` of the declared
axes class), which dim lands there from the matching (`Matching.at`). A
declared axes of unknown kind counts as mixing, whatever kind matching
gives it. `Mean` combines as the mean of the parts weighted by their sizes
(`Combination.MEAN`, Q4); a source with fewer samples than ranks raises.

Open (for spatial splits and FEM, user 2026-12-20): a node that declares
`GeometryAxes` but computes pointwise along them (`SoftGating`,
`ChannelMLP`) blocks splitting a grid. The counterpart of `MIXES_BATCH`
would be a property such as `POINTWISE` (does not mix along its declared
`GeometryAxes`), read through `properties_in(mode)`. Not needed for data
parallelism: the sample dim lands under batch axes or ellipses at every
library node.

The same reading serves elsewhere:

- Derivatives with respect to inputs: the derivative of the summed outputs
  is the derivative at every point only if the point dim is independent at
  every node between; a node coupling points (a graph network, a
  normalization over points) can be told apart and raised instead of
  silently wrong.
- Caching per sample (NUMERICAL_METHODS_PLAN 8.2, `PER_SAMPLE`) is valid
  only through nodes not coupling samples.
- Evaluating a large grid in chunks (plots at high resolution) and padding
  a last batch with masked samples (Q4) are valid only along independent
  dims.

The combine is a collective in the run, so every run (training,
validation, evaluation) gets the values of all data (MP2, MR3). The combine needs
no rule of its own: `combined = N·local + stop_gradient(all_reduce(local)
− N·local)` gives forward the value of all ranks; backward the cotangent
times N to the rank's part only, without a collective. The step then
averages the gradients over ranks (MD6), as DDP, MWMS and `pmean` do:
the parts of the data each count once, and loss terms that do not depend
on split data (a regularizer, a boundary term computed on every rank)
count once too. Summing with an unscaled local derivative counts those
terms N times (Q5 spike, 2026-12-19: 2 and 4 ranks, a regularizer term).
A plain collective's own derivative (torch `all_reduce`, JAX `psum`) sums
the cotangent again and is not used.

## MD5 Sources

- **DataLoader**: every rank draws the same order (key of the run, no
  rank); rank r takes positions `[r·b, (r+1)·b)` of the global batch
  (b = batch/N). In the step this is a shift of the positions
  (`forward_in_step`, as in the spike), on the host a gather of the local
  part only. Validation and test splits the same way.
- **Parts** (Q4, built 2026-12-21): of n samples, rank r gets
  `n//N + (r < n%N)`, consecutive, rank 0 first: a batch that does not
  divide by N is still divided, never held whole by every rank (the parts
  exist so that a batch need not fit one device). Fewer samples than
  ranks raise.
- **Samplers** (built in MW2b, 2026-12-20): a random sampler draws only
  its part of `n_points`, from the key of its step with the rank folded in
  (the plan folds it for the sources a `Splits` names); its points differ
  from those of one rank, as many in all. Deterministic sources (a grid,
  a product, mesh mode, the discretization of a plot) take their part of
  the batch of all ranks, the same as on one rank.
- **Means of unequal parts** (Q4): `Combination.MEAN` sends the rank's
  count n_r with its values in one `all_reduce` ([local·n_r, n_r]); the
  whole is Σ n_r·mean_r / n, the derivative to the local part n_r·N/n,
  so the averaged gradients stay the gradient of the whole loss. n_r is
  the size of the divided dim at the reduction's input (`Combining`),
  a constant when compiled. Equal parts cost one element more.
- **Compiled steps with unequal parts** (Q4): torch and TensorFlow trace
  or record each rank's own step, so shapes may differ. JAX compiles a
  whole step as one program over all ranks (`shard_map`), which needs the
  same shapes on every rank: a step whose parts differ
  (`RunInputs.equal_parts`, from the sources) runs eagerly, with a
  warning. Regions and runs outside training compile per rank in every
  backend. `value_of` gathers unequal parts through the host.
  Checked 2026-12-21 with the fallback switched off: the step compiled
  over ranks with unequal shapes runs and agrees with one device on 3 CPU
  ranks and on 3 GPUs (NCCL, pinky), as every process compiles its own
  program. It is kept eager anyway: `shard_map` assumes one program on
  every rank, and XLA orders independent collectives (several losses)
  by a cost model of the shapes, so differing shapes may order them
  differently and hang.
- Every rank holds the whole data set today (Datasets are in memory, data
  DECISIONS); MR13 changes that later.

## MD6 Training step

The step averages the gradients over the ranks of the backend's
`parallel` part after the gradient and before the update
(`StepFunction.averaged`), inside the compiled step where there is one. A
combining reduction differentiates as its rank's part (MD4), so the
average is the gradient of the whole loss. The trainer starts every rank
from the parameters of rank 0 (broadcast at the start of training), so
the ranks stay equal step by step.

Compiled by regions, a reduction combining across the ranks runs apart
from the compiled regions (`Plan` regions per set of combining steps), its
collective eagerly between them, and the gradient is averaged eagerly: no
region communicates, in no backend. Only a whole compiled step
communicates inside (built MW3b, 2026-12-20):

| Backend | Whole step (`STEP`) |
|---|---|
| torch | the collectives are recorded in the step's CUDA graph (NCCL; checked on pinky, without Inductor); the rank is part of the generator seed of the recording, so every rank draws its own |
| JAX | `JaxProgram(over_ranks=True)` (the step and L-BFGS's evaluation): `OverRanks` runs it in `shard_map` over one device per rank, each value the rank's block of an array over the ranks; collectives inside are `psum`/`all_gather`. Shape-type checks of `shard_map` are off: cotangents made inside derivatives do not carry the type of varying values |
| TF | the step runs in the rank's replica (`strategy.run` inside `tf.function`), collectives through the replica context; without XLA, as collectives inside XLA functions crashed on pinky (Q5) |

Every rank of a compiled training (REGIONS, STEP) ends as one rank, on 2
CPUs and on 2 GPUs (pinky), all backends (`test_matrix_placed_training`).
Open: Inductor with NCCL (torch on GPUs with Triton) and XLA with
collectives in TF on newer GPUs, on a GPU server with both.

Built uncompiled (MW3a, 2026-12-20): torch after `backward` (`TorchStep`,
`TorchGraphStep._evaluate`, `TorchCompiledStep`), JAX in `_total_of`, TF
after `tape.gradient`; every rank ends 3 Adam or L-BFGS steps with the
parameters and losses of one rank (`test_matrix_placed_training`).
Gradients are reduced as one flat buffer in a fixed parameter order (MR9).
Losses are global already (MD4). L-BFGS's host loop sees equal losses and
gradients on every rank, so its line search decides equally. Optimizer
state is replicated (ZeRO-1 later: each rank updates its part, then
all-gather, inside `step_function` only).

## MD7 Trainer, callbacks, values

- `GraphBasedTrainer(..., device=DataParallel([cuda(0), cuda(1)]))`:
  `device=` takes a placement (MD3); the trainer places its graphs and
  starts the workers (MD1). One device stays the default.
- Callbacks run on every rank, in the same order at the same steps: what
  they compute communicates (a validation run combines its reductions,
  gathering values for a plot gathers from every rank), and a collective
  that one rank leaves out waits forever. Host decisions taken from their
  results (early stopping) are then equal everywhere.
- What acts outside the process happens once, and the objects acting
  outside know it (user, 2026-12-18): loggers, writers, savers, the
  progress display and plot output act in the main process only and do
  nothing elsewhere. Callback authors need no rule of their own; a
  callback that computes and logs (validation) is correct on every rank.
- Decisions on the host (early stopping, training controllers) read
  values that are equal on every rank (combined losses and metrics).
- Built (MW3c, 2026-12-20): `GraphBasedTrainer.run` called in one process
  starts the ranks (`run_on_ranks`), each trains a copy of the trainer;
  rank 0 returns its parameter and state values (on the CPU) and its
  train state (without the running phase, which holds the optimizer built
  in that process), and the trainer sets up its graphs on the first device
  and takes them. `TrainerState.is_main_process` (rank 0 of the backend of
  the optimizers) is what loggers, the progress bar and the save directory
  ask; the main process chooses the directory, the ranks agree on it. A
  rank starts the runtime before it unpickles its function and arguments
  (JAX starts only before its first value).
- Open: the controller receives the history only at the end (not while
  the ranks train); results that callbacks keep (analyzers) stay in the
  ranks (MW4).
- `Graph.value_of` of a split port gathers the whole value in the main
  process (plots, a frontend showing activations, W17l's
  `run(constant=True)`). Built (MW4, 2026-12-20): gathered on every rank
  (`all_gather` along the axis `Splits.axis_of` names), as every rank
  runs the same code; also for the values a training step leaves
  (`Graph.remember` with the splits of the step).

## MD8 Analyzers

Measurements per rank, merged in the main process with a lane per rank;
collectives as their own component. TF's `ProfileBackend.wait`
(`sync_devices`) is not allowed under `MultiWorkerMirroredStrategy`:
wait by reading a value instead (spike).

Built (MW4, 2026-12-21): every measuring callback runs on every rank, in
all backends (TF waits by reading an element of every value on several
ranks). At the end of a training the callbacks gather the rows of every
rank (`gathered`: pickled objects through the collectives, once) with a
column `rank`; the trainer that started the ranks takes the reports
(`Callback.result`/`take_result`). The collectives of combining and
averaging are scoped `Component.COMMUNICATION`: attributed in torch's
traces; in the compiled steps of JAX and TF their kernels are not
attributed yet. Nothing of this runs during a training (user,
2026-12-21: analysis is an extra module without overhead).

## MD9 Saving and checkpoints

The main process saves; parameters are equal on every rank (data
parallelism). Checkpoint and resume (MR12) is its own work item, needed on
one device as well; under FSDP later every rank saves its part.

## MD10 Later stages, entry points (MR14)

| Stage | Split | Enters at |
|---|---|---|
| ZeRO-1 | optimizer state | `step_function` only |
| FSDP | dims of parameters (`ParameterNode` configurations) | gathered before use, as a redistribution; `step_function` reduce-scatters gradients |
| Tensor parallelism | weight dims of single nodes | nodes declaring parallel versions (MD4) |
| Spatial parallelism, FEM coupling | geometry dims (grids, dofs of a partitioned `DofGeometry`) | FEM nodes get their partition and the backend's communicator (MD2); explicit redistribution nodes where a sample split meets a domain split; distributed FFT for FNO over split grids |
| Pipeline | steps of the plan on different ranks | deferred |

The FEM backends on `numerical-methods-plan` have no communicator
parameter yet (FEniCSx creates meshes on `MPI.COMM_WORLD` with the full
cell arrays on every rank); NUMERICAL_METHODS_PLAN defers `comm` and
partitioned dof geometries to this work.

## MD11 Spike results

FNO 64×64, 32 hidden channels, 4 layers; 4× GTX 1080 Ti (no Triton:
torch `STEP` runs as recorded regions); ms per step, global batch 128:

| Backend, mechanism | 1 | 2 | 4 GPUs |
|---|---|---|---|
| torch, process per GPU, NCCL in the recorded step | 68.9 | 36.2 | 19.7 |
| JAX, process per GPU, `shard_map` + `pmean` | 52.0 | 28.5 | 16.4 |
| JAX, one process, `shard_map` | 52.0 | 28.3 | 15.9 |
| JAX, one process, GSPMD (sharding annotations) | 52.0 | 84.7 | – |
| TF, process per GPU, `MultiWorkerMirroredStrategy` + NCCL | 49.5 | 30.8 | 20.5 |
| TF, one process, XLA per GPU, NCCL `all_sum` | 49.3 | 32.8–82 | 25.6 |

Parameters after 30 Adam steps equal those of one device within 1e-6 in
every variant (also pi-deeponet, derivatives through the inputs). GSPMD
gathers the whole batch before every FFT (`fft(all-gather)` on
`c64[128,…]`), so every device computes nearly everything: splits are
stated explicitly (`shard_map`), not left to the compiler.

## MD12 Findings to fix

| Finding | Fix |
|---|---|
| The trainer's parameter order differs between processes (`all_nodes` and graphs' nodes are sets; groups collected in set order). Ranks mix different parameters; JAX ranks compile different programs. | deterministic order where the trainer collects (plan order or node paths); the training step holds the same collection |
| JAX maps `cuda(i)` to `jax.devices()[i]`, all devices of the world | local devices |
| TF `ProfileBackend.wait` fails under `MultiWorkerMirroredStrategy` | MD8 |
| torch: `destroy_process_group` hangs while CUDA graphs with NCCL work are alive | release steps and recordings before `stop()` |
| `JaxBackend.device_of` fails on values on several devices | only with one process for several devices; not needed with MD1 |
| Pre-existing: torch `REGIONS` crashes on GPUs too old for Triton: `GPUTooOldForTriton` is not caught in the compile fallback (`backends/torch/base.py`) | catch it as a compiler failure |

## Open questions

| ID | Question | Proposal |
|---|---|---|
| Q1 | Is a placement over several devices saved with the graph? | No: it belongs to the environment of a run, as a single device (config DECISIONS V3, 2026-12-19). |
| Q2 | Names of the placement types and of the general placement (mesh and splits) for later stages. | `DataParallel(devices)` now; `Mesh` and "split" as JAX and torch use them; the general type when the first stage beyond data parallelism needs it. |
| Q3 | (decided 2026-12-18, MD7) | — |
| Q8 | Which dims does `DataParallel` split: the sample dims of all sources (DataLoader batch, sampler points), and how do sources say which dim is theirs? (user: a question of its own) | Each source declares its sample dim; the user may name the dims instead. |
| Q4 | Batches not divisible by N (last batch). | Decided 2026-12-21: parts of unequal size, means weighted by the sizes; JAX runs such training steps eagerly and warns (MD5). Built 2026-12-21. |
| Q5 | Can TF and torch run the combine of a reduction inside the compiled, differentiated function? | Spiked 2026-12-19 (2 ranks, CPU and pinky GPUs; loss with a nonlinearity after the mean and a regularizer; gradient equal to one process): torch eager and `torch.compile(func.grad, fullgraph=True)` (functional collectives; traced with `aot_eager`, Inductor on GPUs open: no Triton on pinky), JAX `jit(shard_map)`, TF `tf.function`. TF with XLA: one collective in the tape works, an `all_reduce` of a gradient or two collectives in one XLA function crash rank 0 (SIGSEGV, TF 2.20, NCCL, cc 6.1); open on newer GPUs; else TF regions: XLA parts between the collectives. |
| Q6 | (decided 2026-12-18) `run_on_ranks` pickles with `cloudpickle` when installed (extra `parallel`), else with `pickle`: functions defined in a notebook reach the ranks only with it. | — |
| Q7 | (decided 2026-12-18) Data sets reach the ranks pickled; measured in MW3, shared memory only if it costs there. | — |
