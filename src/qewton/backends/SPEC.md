# Parallel runs: Specification

Working file of the multi-device work (backends R15). What parallel runs
must achieve and how it is accepted; how it is met is in
[PLAN.md](PLAN.md), the order of work in [TASKS.md](TASKS.md). At the end
both are folded into the REQUIREMENTS and DECISIONS of backends, graphs,
optim and data, and deleted.

Status: draft 2026-12-17, nothing implemented.

## Scenarios

| ID | Scenario |
|---|---|
| MS1 | Operator learning (FNO, DeepONet) on a large data set trains on N GPUs of one machine, compiled, in every backend; the script differs from one GPU only by the trainer's `device=` (a placement over several devices). |
| MS2 | A PINN with many collocation points trains on N GPUs; every GPU draws its own points. |
| MS3 | Validation and evaluation runs of a graph run on the same GPUs; metrics are those of the whole data. |
| MS4 | A notebook or an application starts a parallel training and afterwards holds the trained graph: evaluation, plots, analyzers and saving work as after a training on one GPU. |
| MS5 | A cluster job starts one process per GPU (`srun`, `mpirun`, `torchrun`); the same script trains. Several machines later. |
| MS6 | Later: a graph couples networks with an FEM solver distributed by MPI (domain decomposition); network data split by samples meets solver data split by domain. |
| MS7 | Later: a model or its activations do not fit one GPU (sharded parameters and optimizer state, split grids). |

## Principles

| ID | Principle |
|---|---|
| MP1 | One process per device in every backend (a *rank*); the same model as MPI-based solvers, so that coupling with them (MS6) needs no second model. |
| MP2 | A run of a graph is parallel, not only a training: which rank a process is, how many there are and what is split are known to every run (training, validation, evaluation). The trainer adds only what training needs (gradients, optimizer). |
| MP3 | What is split is said by the data configurations: dims of the existing axes types (batch, geometry, features) are split across ranks. No new axes types. |
| MP4 | Whether a node couples values along a split dim follows from the position the dim lands in among the node's declared axes (explicit geometry and feature positions couple; batch positions and dims passing an ellipsis unchanged are independent); only reductions (how parts combine) and nodes coupling depending on their mode (batch normalization in training) declare anything. Other uses (derivatives with respect to inputs, caching, chunked evaluation) read the same rules. |
| MP9 | Where a graph computes is one concept: its placement, a device or several devices with split dims, set by `to()`. |
| MP5 | Communication is the backend's own and native (NCCL on GPUs), inside compiled steps; backend-specific code only in `qewton.backends` (P5). Processes may be started by MPI launchers. |
| MP6 | One device is a run with one rank: the same code path, no cost (R5 unchanged). |
| MP7 | Results do not depend on the number of devices, except for random draws of split sources (keys per rank) and the order of floating point sums. |
| MP8 | Nothing is silently wrong: a node that cannot run with a split it receives raises at planning, naming node and axis. |

## Requirements

Status: all open.

| ID | Requirement | Acceptance | Tests |
|---|---|---|---|
| MR1 | Data-parallel training (training sources split by samples) in every deep learning backend, with every `Compilation` and every optimizer (Adam, SGD, L-BFGS), with StateNodes. | Parameters after n steps on 2 and 4 ranks equal those on 1 rank with the same global batch within tolerance (data loaders); with samplers the losses converge comparably. | MT1, MT2 |
| MR2 | Parallel steps pay off where one device is busy. | Benchmark on one machine (FNO, DeepONet, PINN with many points; batch at which one GPU is busy): speedup on N GPUs at least 0.8·N in torch and JAX, 0.6·N in TF; one device as before (R5). | MT4 |
| MR3 | Runs outside training are parallel too: validation and evaluation runs split their sources; metrics are those of all data; a value of a split port can be read whole (plots, frontend). | Validation metrics on N ranks equal those on 1 rank; `value_of` of a split port returns the whole value in the main process. | MT1 |
| MR4 | A reduction over a split dim combines across ranks (sum; mean weighted by the local counts; max, min); a reduction that cannot combine raises at planning. Derivatives through combined reductions are those of the whole data. | Matrix: reduction × split dim × backend against 1 rank; `Std` over a split dim raises (until supported). | MT1 |
| MR5 | A node coupling along a split dim (MP4) raises at planning, naming node and dim, unless it has a parallel version (MP8); batch normalization couples in training only; with a parallel version it uses the statistics of all ranks. | Matrix: node kinds (elementwise, FCN, convolution, spectral convolution, reductions, shape operations, batch normalization in training and evaluation) × split dim (batch, points, grid). | MT1 |
| MR6 | Sources split by samples: a DataLoader gives each rank its part of the global batch (same order on every rank, `batch_size` stays global, data in device or host memory); a sampler draws `n_points`/N per rank from keys of its rank. Sizes not divisible by N raise. | Union of the ranks' batches equals the batch on 1 rank; sampler points differ per rank and are reproducible. | MT1 |
| MR7 | Starting: a calling process (script, notebook, application) starts N worker processes as ranks and stays in control: it receives parameters, states, history and losses during and after training. Started by an external launcher, the processes read rank and size from the environment (torchrun, SLURM, Open MPI, MPICH) and rank 0 is the main process. | Both ways in tests; after a training started from a notebook-like process its graph evaluates and plots. | MT1, MT3 |
| MR8 | Side effects happen once: logging, progress, saving, plots, tuner reports in the main process; host decisions (early stopping, controllers, L-BFGS line search) are equal on every rank. | Callback matrix on 2 ranks: each side effect once; a stopping criterion stops all ranks at the same step. | MT1 |
| MR9 | Every rank builds the same programs: parameter order, plan and compiled steps do not depend on the process. | Parameter order equal across processes (hash seed and memory layout varied). | MT1 |
| MR10 | Failures end the run on all ranks with the first error; no rank waits forever; shutdown is clean. | A rank raising in step k: all processes end, the controller raises that error; no hanging process after normal end. | MT3 |
| MR11 | Analyzers measure per rank, communication as a component of its own. | Timeline and report with one lane per rank. | MT1 |
| MR12 | Later: training is saved and resumed (parameters, optimizer and scheduler state, data position and order, keys and step, trainer state), on one rank and on N. | Resumed training equals an uninterrupted one. | — |
| MR13 | Later: a data set too large for one process is read per rank in parts. | — | — |
| MR14 | Later, not blocked now: optimizer state and parameters split across ranks (ZeRO, FSDP), grids split across ranks (spatial parallelism, FEM coupling with redistribution between splits). | PLAN shows where each enters. | — |

## Tests

| ID | Test |
|---|---|
| MT1 | Correctness matrices in the normal suite without GPUs: 2 and 4 ranks on the CPU (torch `gloo`, JAX host devices or processes, TF ring collectives) × backend × case (data loader, sampler, reductions, nodes with axes, callbacks) against 1 rank. |
| MT2 | The same matrix on several GPUs (NCCL, compiled), not in the default run. |
| MT3 | Process tests: start from a controller and from launcher environments, failing rank, shutdown. |
| MT4 | Benchmark `tests/benchmarks/` extended by the number of GPUs. |
