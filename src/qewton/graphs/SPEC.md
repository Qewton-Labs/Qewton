# SPEC: Placement of nodes and transfers between them

Working file of the placement rework; folded into the package documents
(graphs, backends, optim, config) and deleted when the work is done. The
architecture is in [PLAN.md](PLAN.md).

## Goals

- **G1 Simple to use.** A run on one device needs nothing; a training
  places its graphs with one `device` (a device or `DataParallel`); a
  graph built after a training runs without placing its new nodes by hand.
- **G2 Strategies combine.** Data parallelism, a split graph (parts on
  different devices or processes), split geometries, and several backends
  and devices in one graph are expressed by one concept, the placement of
  nodes; later strategies (R24: ZeRO, FSDP, spatial parallelism, FEM
  coupling, pipelines) add placements, not new concepts.
- **G3 Clear and visible.** Nothing happens unseen: every transfer between
  devices is part of the plan, listed, measured and reported; ambiguous
  cases are errors that name the nodes and the fix; no backend copies
  silently where another fails.
- **G4 Fit for a frontend.** Every node shows its placement as a property;
  transfers can be drawn at the edges; processes follow from the
  placements.
- **G5 Simple extensions.** Nodes, data nodes, geometries, optimizers and
  backends need no knowledge of placements or transfers (CODE_DESIGN,
  "Simple extension points, complexity in the framework").

## Scenarios

- **S1** Training on `cuda(0)`, then plotting the same graph without
  `device`: runs on `cuda(0)`, no transfer.
- **S2** Training on `cuda(0)`, then plotting in a graph of its own with a
  new sampler: runs; the plan lists the transfer sampler → model
  (CPU → `cuda(0)`).
- **S3** A residual plotted in such a graph: the derivative is taken with
  respect to the transferred points; runs.
- **S4** A solver node on the CPU between nodes on a GPU, trained: values
  cross at both edges, gradients flow back across them, the transfers are
  listed and measured.
- **S5** `DataParallel` training: every node is placed on the ranks while it
  runs; afterwards the nodes lie on the first device, and plotting works as
  in S1.
- **S6** A node placed with `DataParallel` connected to one with another
  placement: a clear error (later stage, R24).
- **S7** A node without placement combining values computed on two
  devices: a clear error naming the node, the devices and `to`.
- **S8** A graph saved after training on a GPU is loaded on a machine
  without GPU: loads and runs (placements are not saved unless asked).
- **S9** `visualize(device=cpu)` after a training on a GPU: plots, then
  every node is back where it was; a following training continues on the
  GPU.
- **S10** A node of another backend in a graph (e.g. a JAX model evaluated
  between torch nodes): an error that names `convert=True`; with it the graph
  runs, and the conversions are listed as transfers.

## Requirements

| ID | Requirement | Acceptance | Tests |
|---|---|---|---|
| P1 | Every node has a placement (`Node.placement`): a device, a `DataParallel` placement, or None (not placed). The device a node computes on in this process is derived from it, not stored. | `node.to(p)` sets it; `Graph.to(p)` sets it on every node; `Node.device` is `placement.local_device`. | placement matrix over node kinds × placements |
| P2 | The placement of a value (the devices it lies on and which of its dims are divided over them) follows from the placement of its node and the axes of the data (matching, `Splits`). Two are equal only if nothing has to change: same devices and same divided dims. | Placements of every port of a planned graph; equal devices with different divisions differ. | value table over graphs × placements |
| P3 | Where an edge connects different placements, the plan inserts a transfer step. A node without placement computes where its inputs are; without inputs, on the CPU. | Transfers exactly at the edges listed in the expected table; none in a graph on one device. | transfer table over graphs × placements |
| P4 | A transfer gives the same values and gradients as a run on one device, eager and compiled, in every backend; derivatives taken across it are correct. | Results equal to one device within tolerance; gradients on the devices of their parameters. | run matrix backends × compilation × placements × with/without derivative (`--slow`, two GPUs) |
| P5 | Transfers are visible: listed by the graph (`Graph.transfers`), reported once when a training starts, and in a profiler scope of their own. Time and size come from the profiler only. | List, log message and scope as in the tables. | visibility tests |
| P6 | Ambiguous or unsupported placements are errors before the run: a node without placement whose inputs have different placements; a whole compiled step (`Compilation.STEP`) over several devices in JAX; an edge between a `DataParallel` placement and another (until R24). | Errors with the nodes, the placements and the fix. | error table |
| P7 | A trainer with `device` places every node of its graphs, as today; without `device` it keeps the placements (nodes never placed compute on the CPU). | Partial placements survive a training without `device`; `device=` behaves as today. | trainer matrix |
| P8 | Placements are saved and loaded only when asked; by default a loaded graph is not placed. | Round trip with and without; a graph saved on a GPU loads on the CPU. | saving tests |
| P9 | `Graph.visualize(device=...)` moves the nodes it needs and moves them back afterwards. | Placements before and after equal; S9. | visualize matrix (replaces the strict xfail in `test_visualize_devices`) |
| P10 | The devices available are those a backend computes on (`backend.available_devices()`), not what `nvidia-smi` reports. | GPU tests run when the backends see a GPU although NVML fails. | device availability test |
| P11 | Extensions need nothing new: no node, data node, geometry, optimizer or backend changes its interface for placements or transfers beyond what P1 needs of `Node` itself. | Review of the diff; existing extension tests unchanged. | — |
| P12 | An edge between two backends is an error unless it allows the conversion (`convert=True` at `connect`, a flag of `Graph.tracker`); then it is a transfer edge, without a copy through the host where DLPack allows. A training that needs a gradient through it is refused before the run. | Error without the flag; with it values equal to one backend within tolerance; refusal in training. | matrix over pairs of backends |
| P13 | A node of the NumPy backend runs in a graph of another backend; the plan converts its values, once per value and device, and gradients pass through it by its own rule. | Values and derivatives as computed by hand, higher ones where the rule is a node; consecutive NumPy nodes exchange arrays; a missing rule is an error before a training. | matrix backends × devices × compilation × chain length |

The existing tests of devices, moves, `DataParallel` (R15, R21–R23) and
placement of computations (R10, `test_matrix_placement`) keep passing.
