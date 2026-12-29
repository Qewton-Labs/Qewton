# PLAN: Placement of nodes and transfers between them

Working file of the placement rework (requirements in [SPEC.md](SPEC.md));
folded into the package documents and deleted when the work is done.

## Findings: what the library does today

- **T1** `DataParallel` is a placement of a run only: the trainer starts
  the ranks and `Graph.to(placement)` keeps it in `Graph._placement` for
  `Splits`; every node records the device of its process
  (`placement.local_device`, `cuda(0)` on every rank of GPUs). No node
  knows that it runs over several devices.
- **T2** A trainer places every node of its graphs on its `device`
  (default `cpu`) before setup and moves nothing back; after a
  `DataParallel` training the nodes lie on the first device of the
  placement. Hence S1 works today and S2 fails (a new sampler on `cpu`,
  the model on the GPU).
- **T3** Edges between devices behave differently per backend: torch
  raises, JAX refuses committed arrays on different devices, TF copies
  silently.
- **T4** Geometries hold two different facts, by design (geometries
  DECISIONS): `geometry.device` is where their data lies, the `device`
  argument of their methods where a result is made, so that one geometry
  serves nodes on several devices without copies. Their related data and
  geometries are marked `BackendData`. This stays.
- **T5** Placements are not saved.
- **T6** backends DECISIONS (R24) already expects a placement of devices
  and the dims it divides with the first stage beyond data parallelism.
- **T7** `cuda_available()` asks `nvidia-smi`; with driver and NVML
  library out of step it reports no GPU although the backends compute on
  it, and GPU tests are skipped silently.
- **T8** Measured 2026-12-27 (3 backends × CPU, one GPU, `DataParallel` on
  2 GPUs × eager, compiled × 7 kinds of plots): plotting the same graph
  after a training works on this branch and on `main` before the rework;
  only a graph of its own with a new sampler fails.
- **T9** A `DataLoader` placed on a rank keeps its data set where it is (host
  memory), gathers its part of the batch and starts the next one ahead. Every
  rank holds the whole data set in memory (data DA2).

## Model

**Placement** (of a node): where it computes. A `Device` (one device), a
`DataParallel` placement (several devices, one rank each), later a mesh
of devices with the dims it divides (R24). A placement is a value object;
`world`, `devices` and `local_device` are its common interface. A node
holds its placement (`Node.placement`, None if not placed); its device in
this process (`Node.device`) is derived.

**Placement of a value**: the devices it lies on and which of its dims are
divided over them. The plan derives it, it is not set or stored on the node.
A node's placement names the devices and the *kind* of division
(`DataParallel`: the sample dims of the sources, `DataNode.sample_axes`);
which dims these are is known only in a graph, by matching, and `Splits`
follows them through it (`axis_of`). Two values have the same placement only
if nothing has to change: same devices and same divided dims.

**Resolution** (when the plan is made, once per plan):

1. A node with a placement computes on it; its inputs are expected there.
2. A node without placement computes where its inputs are, if all of them
   have one placement; without inputs (a source never placed) on the CPU.
3. A node without placement whose inputs have different placements is an
   error of the run (P6), not of planning, since a graph is planned before a
   trainer places it: nothing tells which side is meant; the error names the
   node, the placements and `to`.
4. Wherever a value's placement differs from the one its consumer expects,
   the edge is a transfer edge.

**Transfer edge**: an edge whose ends differ in device, division or
backend; axes and element types match as at every edge. The declared
configurations of the nodes hold no device: saved graphs would depend on the
machine, and every move would match anew. The description of a value in the
planned graph holds both, its configuration and its placement, so the two
ends of a transfer edge show what changes.

The plan runs a transfer edge as a step of its own, which writes the value
at a place shared by every consumer that expects it there. It is no node of
the graph; a frontend may draw it like a small one.

| Differs in | Inserted | How |
|---|---|---|
| device | automatically | copy (`backend.to`, differentiable) |
| backend | where the edge allows it: `connect(..., convert=True)`, or a flag of `Graph.tracker` for edges made by calls; else `DataConfigMismatchError`, which names this fix | DLPack, else NumPy; no gradients |
| division | R24 | divide, gather, combine, from `Splits` |

A bundle (a mesh on a port) is transferred as a copy of the tensors its
`BackendData` marks name. A derivative with respect to a value transferred
between devices (S3) is taken with respect to the copy if all of u depends on
it, else with respect to the value itself, through the transfer. Compiled regions end at transfers. A training that needs a
gradient through a conversion is refused before it runs.

**Visibility**: `Graph.transfers` lists the transfer edges with both ends. A
trainer logs those of its step once when it starts. Each runs in a profiler
scope of its own (`Component.TRANSFER`), where time and size are looked up
when needed; nothing is computed for display. The copies of a `NumPyNode` to
the host (inside `numpy_call`) get the same scope, except in a function compiled by
JAX or TF; they become transfers of the plan in stage 4.

**Trainer**: `device` given: places every node of its graphs (as today).
`device` not given (the new default): keeps the placements; the world of
a run is that of the placements found (one rank until R24).

**Saving**: placements are transient by default; saving can include them
(e.g. `save(..., placements=True)`) and loading can apply them.

**Branches**: a node with several inputs follows rules 1–3; independent
branches stay independent steps of the plan, so running them
concurrently later (on different devices, with transfers started early by
`transfer.start`, R19) needs no change of the model.

## Decisions (2026-12-28)

- **D1** Every node has a placement; `DataParallel` becomes a placement of
  nodes, not only of a run. Explicit transfer nodes were considered (they
  are well defined once placements are global) and rejected for G1: most
  uses would have to insert them by hand.
- **D2** The placement of a value includes the divided dims, not only the devices: equal
  devices with different divisions are different placements (G2, G3).
- **D3** Transfers are inserted by the plan automatically and are visible
  (P5); visible means listed, measured and reported, later drawn at the
  edges.
- **D4** Ambiguity is an error, not a guess (rule 3).
- **D5** A trainer without `device` keeps the placements; with `device`
  it places everything as today.
- **D6** Placements are saved only when asked, so graphs load on other
  machines.
- **D7** Geometries keep their device and the device argument of their
  methods (T4).
- **D8** Complexity lives in graph, plan, matching, trainer, parallel
  runs and the moving and saving machinery; extensions stay simple
  (CODE_DESIGN).
- **D9** A whole compiled step over several devices is an error in JAX
  (XLA compiles a function for one device); torch and TF run it.
- **D10** Until R24, a transfer from or to a `DataParallel` placement
  (other devices or other divisions) is an error that names the stage.
- **D11** One word, placement, for nodes and values; no `Layout` (a class of
  `visualization`).
- **D12** After a training over ranks the nodes of the calling process are
  placed on the first device, as today; `DataParallel` stays with the
  trainer. Plots run on one device by default: the ranks have ended, and
  inner values would have to be gathered.
- **D13** Devices and backends change at one kind of edge, the transfer edge.
  A change of device is automatic. A change of backend is allowed at the edge
  explicitly, so the dtype keeps its meaning in matching and a graph moved
  only in part is still an error. No conversion nodes (none exists; backends
  DECISIONS R6 is changed).
- **D14** No gradients between two deep learning backends (those that
  differentiate themselves): rarely sensible, and not worth the machinery.
  Through a node of another backend (NumPy, and with it SciPy, scikit-learn,
  FEM packages) gradients pass if the node gives its own rule.
- **D15** (2026-12-29) A node that computes with NumPy is a node of the NumPy
  backend like any other; the plan converts its values. `NumPyNode` goes
  once this covers it (proposal below).
- **D17** (2026-12-29) Edges to and from NumPy need `convert=True` like those
  between deep learning backends: a conversion may be a bottleneck, so it is
  allowed on purpose.
- **D16** (2026-12-29) What a backend can do in a compiled function is a
  capability the backend declares; the plan names no backend.

## Checked against the use cases (2026-12-28)

Against [docs/USE_CASES.md](../../../docs/USE_CASES.md). What needs care:

- **Loops** (RU8): a compiled loop body runs on one device, as a region.
- **Split meshes** need an exchange between neighbours, a
  transfer kind of R24.

backends DECISIONS (R24) names explicit redistribution nodes for a sample
split meeting a domain split; D3 replaces them and changes that text.

## Spike results (2026-12-27, RTX A6000, scratch scripts)

| | eager | compiled region | whole compiled step |
|---|---|---|---|
| torch | correct | correct | correct, also with the copy inside |
| JAX | correct | correct with the copy between regions | refuses arguments on two devices |
| TF | correct | correct | correct |

Checked: the derivative with respect to sampled points across the copy
(as `v.gradient(x)`) and the gradient with respect to the weights, for
CPU → GPU, GPU → CPU and GPU 0 → GPU 1; every gradient lies on the device
of its parameter. torch compiles no differentiated region
(`TorchBackend.compile`), so derivatives across a copy run eagerly there.
TF places the operations inside compiled regions next to a transfer on the
device of their node (`test_matrix_placement`, runs "split").

## Proposal: nodes of other backends in a graph (stage 4)

A node of the NumPy backend declares NumPy arrays on its ports, computes in
`forward` and, to be trained through, gives `vjp` on arrays
(`CustomDerivative`). It lies on the CPU, the only device of its backend, also
when a trainer or `Graph.to` places the rest on a GPU.

The plan:

- converts at the edges between the backends, with the copy between devices
  in one `Transfer`, which names both backends;
- joins consecutive steps of NumPy, so values between them stay arrays;
- runs such a group, where a gradient passes through it, as one function of
  the surrounding backend with one rule: the rules of its nodes in reverse
  order. A node without a rule is an error before a training starts;
- keeps the group inside a compiled function if the backend declares that its
  compiled functions can call the host; else the region ends there.

What goes: `NumPyNode` with `compute`, `results` and `compute_vjp`. `numpy_call`
stays, used by the plan.

Spike (2026-12-29, a linear solve followed by a square as one group, RTX A6000):
the gradient equals the one by hand (error 5e-8) in torch, JAX and TF, on CPU
and GPU, eager and compiled. Also found:

- The host functions are called from other threads, too: by torch in the
  backward pass on a GPU, by TF in compiled functions. Libraries bound to
  one thread (perhaps PETSc, MPI) need the plan to call them from one thread;
  to be tried with FEniCSx.
- Inside compiled code the shape of the outputs must be known before the call. The
  matched configuration gives it, but with the batch size of the training;
  the size of the batch dims must come from the inputs.
- The rule needs the values between the nodes of a group: kept from the forward
  call, else every solve runs again.
- Second derivatives through such a node raise. Today a `NumPyNode` allows them
  if its `vjp` is written in operations of the graph's backend.

## Open questions

- **Q10** Second derivatives through a node of NumPy: given up, or a rule
  that is itself a node with a rule (the adjoint of a solve is a solve).

- **Q1** The API of saving placements (an argument of `save`/`load`, or a
  call on the loaded graph).
- **Q2** Data nodes and loading ahead: see the proposal below.
- **Q3** Which rank runs a node placed on one device in a run over
  several ranks (R24).
- **Q4** Running independent branches concurrently (later).
- **Q5** The placement type of R24 (a mesh and the dims it divides) and
  how `DataParallel` becomes one case of it.
- **Q6** A node without placement that holds data (e.g. a parameter node
  never placed): its placement is unknown; no transfer is inserted at
  it. Whether `setup` should give it the CPU like a source.
- **Q8** Parameters on several devices in one training: the optimizers of all
  backends keep their state (and learning rate) on one device and update all
  parameters in one function. It is an error until stage 5, which needs an
  optimizer state per device, and losses summed over devices.
- **Q7** `problems` (branch `NewEquations`) has a class `Placement` with
  another meaning; one of the two needs another name before the merge.

## Data nodes (agreed and built 2026-12-28)

The case it is checked against: `MeshDataLoader` (branch
`GraphNeuralNetwork`), whose batches hold samples of one mesh each and output
that mesh. Only these two things are its own. It overrides seven methods of
`DataLoader`, four of them private (order, end of a batch, values of a batch,
number of batches, `__len__`, `training_batches`, `to`), and `DataLoader` got
three hooks for it.

**New data is a data set, never a node.** A `DataSet` says:

- `data_configs`, `__len__`, `get_batch(indices)`; the other methods, abstract
  today, get defaults made from `get_batch`;
- optionally `groups`: the group of every sample; a batch holds samples of one
  group. The mesh of a sample is its group.

A mesh is then one more entry of `data_configs` and `get_batch`, moved like any
bundle (the tensors its marks name). `DataLoader(mesh_data, batch_size=16)`
replaces `MeshDataLoader`.

**A new source is a `DataNode`** that declares its outputs and makes `n`
samples for the current step (`samples(n)`, random draws from the key of the
step).

**Another way to put batches together** (balanced, curriculum) is a
`DataLoader` that overrides `epoch_batches`.

**The framework does the rest**, once for every source: the part of the rank,
the order of the samples as a function of seed, phase and step (F18; so a
step repeated gives the same batch without remembering it), preparing the next
batch while a step runs, and its transfer to the device of its consumers (T9),
so data in host memory stay there and no step waits.

Open in it:

- a group ending in a batch smaller than the number of ranks raises at the
  start of the phase; dividing it needs ranks without samples;
- samples of a source on the host are made when the step asks for them, not
  ahead (the `DataLoader` prepares its batches ahead).

## Stages

1. (built 2026-12-28) `Node.placement` with the derived `Node.device`; `Graph.to`, trainer
   and `GraphNode` set placements; `DataParallel` as placement of nodes
   (P1).
2. (built 2026-12-28) Placements of values and resolution in the plan; transfer steps; regions end at
   transfers; errors of P6 (P2, P3, P4, P6).
3. (built 2026-12-28) Visibility: `Graph.transfers`, `Component.TRANSFER`, the trainer's
   report (P5).
4. Transfer edges between backends (P12) and nodes of NumPy (P13).
5. Trainer default (with Q8) and saving (P7, P8); `visualize` moves back (P9).
6. Available devices from the backends (P10).
7. Documents: graphs, backends, optim, config README/DECISIONS/
   REQUIREMENTS; this file and SPEC deleted.
