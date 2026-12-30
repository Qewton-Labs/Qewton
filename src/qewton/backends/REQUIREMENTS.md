# Backends: Requirements

What the backends must achieve: PyTorch, TensorFlow and JAX as equivalent
deep learning backends of Qewton, NumPy for computations on the host.
[README.md](README.md) describes how to use them, [DECISIONS.md](DECISIONS.md)
why they are built as they are. Running graphs (plans, regions, keys,
states) is in [graphs/REQUIREMENTS.md](../graphs/REQUIREMENTS.md), the
training step in [optim/DECISIONS.md](../optim/DECISIONS.md).

## Scenarios

| ID | Scenario |
|---|---|
| S1 | A user builds a model, data pipeline and trainer and chooses the backend once; the rest of the script is the same for every backend. |
| S2 | A PINN with derivatives up to second order (gradient, laplacian, hessian) trains in every backend. |
| S3 | Operator learning (FNO, DeepONet, PCANet) trains on data in every backend. |
| S4 | Nested GraphNodes, a node at several places, weight sharing across pipelines (graphs S1–S3) in every backend. |
| S5 | Saving and loading, visualization and tuning of a graph regardless of its backend. |
| S6 | An environment with only some of the backends installed. |
| S7 | Operator learning on a large data set, or a PINN with many points, trains on several GPUs of one machine, compiled, in every backend; the script differs from one GPU only by the trainer's `device` (a placement over several devices). Started from a script, a notebook or an application, the caller afterwards holds the trained graph as after a training on one GPU; a cluster job (`torchrun`, `srun`, `mpirun`) runs the same script in every process. |
| S8 | Later: a graph couples networks with a solver distributed by MPI (domain decomposition), or a model does not fit one GPU (sharded parameters and optimizer state, split grids). |

## Principles

| ID | Principle |
|---|---|
| P1 | One architecture serves all backends; none of them costs usability or efficiency for the sake of another. |
| P2 | Modularity stays: graphs of nodes, GraphNodes, places and weight sharing work the same in every backend. |
| P3 | Node authors write backend-neutral code against the backend API only. |
| P4 | Details may be missing in a backend (an op, a dtype); then it fails early and says so. |
| P5 | Backend-specific code lives only in `qewton.backends`, where it may be as extensive as needed; trainer, nodes, graphs, pipelines and the rest of Qewton are shared and do not distinguish backends. |
| P6 | Several devices are one process per device in every backend (a *rank*), the model of MPI-based solvers; communication is the backend's own (NCCL on GPUs), inside compiled steps. One device is a run with one rank, on the same code path. Results do not depend on the number of devices, except for the random draws of divided sources and the order of floating point sums. |

## Requirements

Status: done, partial (with the gap named), open.

| ID | Requirement | Acceptance | Tests | Status |
|---|---|---|---|---|
| R1 | Every op of `math`, `random` (distribution, not values), `linalg`, `nn` gives the result of the reference within the tolerance of its dtype. | Ops matrix green for every installed backend. | T1 | done |
| R2 | `grad`, `param`, `optim`: derivatives, parameter handling and optimizer/scheduler steps give the result of the reference. | DL matrix green. | T2 | done; deviation: weight decay moves a parameter without gradient outside torch (DECISIONS) |
| R3 | Models with the same weights give the same output, derivatives, loss and weights after optimizer steps in every backend; training converges comparably. | Model matrix green for FCN (PINN), FNO, DeepONet. | T3 | done |
| R4 | The backend is chosen in one place; a script differs between backends only there. | One example script per scenario S1–S3 parametrized by the backend. | T4 | done |
| R5 | A training step costs at most 10 % more time than a native implementation in the same backend, or at most 0.2 ms more where that is larger (steps under 2 ms); its peak device memory is at most 25 % above native. L-BFGS is compared with a native L-BFGS loop. | Benchmark per backend against a hand-written native loop (T5 cases), compiled: time and peak memory per step. | T5 | done (see Measurements) |
| R6 | Backends meet in one graph only at edges that say so (`convert=True`, graphs RU11); any other mix is found by matching the dtypes of configurations. | Connecting a torch source to a TF node raises `DataConfigMismatchError`; with `convert=True` the graph runs. | T6 | done |
| R7 | An op or dtype a backend lacks raises `ValueError` naming backend and op, at setup where possible, else at first use; the README lists them. | Matrix entries marked unsupported raise. | T1, T2 | done |
| R8 | Qewton imports with any subset of backends installed; the default backend is the first available. | Import with backends blocked. | T7 | done |
| R9 | Code outside `qewton.backends` uses no backend library directly (no tensor methods like `.detach`, `.item`, `.device`). | Import scan of `src/qewton`. | T8 | done |
| R10 | CPU and CUDA in every backend; installed backends coexist in one process in any import order, without one reserving all GPU memory, unless the user configured it. | Device matrix; torch allocates and compiles after TF and JAX are imported. | T2 | done |
| R11 | `set_seed` makes runs reproducible within a backend. In portable mode, every backend draws the same random numbers for the same seed; the default stays each backend's native generator. Initial values do not depend on the order in which a model is built. | Two seeded runs equal; in portable mode equal values across backends; a model built in another order initializes equally. | T1 | done |
| R12 | One trainer, one set of optimizer and scheduler classes, one set of nodes for all backends. | A new backend is one subpackage; no `if backend is ...` outside `qewton.backends`. | T8 | done |
| R13 | A saved graph loads with the backend it was saved with. Later: a project can move to another backend (weights converted). | Save and load per backend, same outputs. | T3 | partial: moving to another backend open |
| R14 | Float32 is the default in every backend; other dtypes on request (JAX: float64 enables x64). Float32 matmuls run at full precision by default in every backend; one switch allows TF32 in all of them. | Part of the ops matrix; the switch changes the precision of every installed backend. | T1 | done |
| R15 | Data-parallel training on several devices in every deep learning backend, with every `Compilation`, Adam and L-BFGS, state nodes: the sources of a run provide each rank its part of the samples (data README), reductions over them combine across the ranks (graphs RU9), the step averages the gradients; validation and evaluation runs are divided too. Every rank builds the same programs (parameter order independent of the process). | Parameters and losses after 3 steps on 2 and 3 ranks (parts of unequal size) equal those on one rank, uncompiled, by regions and as whole steps, on CPUs and GPUs; parameter order equal across processes. | T9 | done |
| R21 | Ranks are started from a calling process (script, notebook, application), which stays in control and receives the parameters, states, train state and the results of callbacks of rank 0; or by a launcher (torchrun, SLURM, Open MPI, MPICH), whose environment gives rank and world. | Both ways in tests; a training started by the trainer ends with the values of one rank. | T9 | done; the caller receives the history at the end only, not while the ranks train |
| R22 | A failing rank ends the run on all ranks with its error; no rank waits forever; no process outlives a run. | A rank raising or crashing in step 2 ends the training, the trainer raises its error; a rank ending while it starts is reported; no rank outlives a controller that is killed; under a launcher a rank whose peer is gone ends. | T9 | done |
| R23 | Parallel steps pay off where one device is busy: speedup on N GPUs at least 0.8·N in torch and JAX, at the same global batch; TF over ranks runs correctly, without a speed target (DECISIONS); one device as before (R5). | Benchmark of FNO, DeepONet, PINN with many points and MLP on 1, 2, 4 GPUs. | T10 | partial (see Measurements): torch on 2 GPUs and on 4 for fno and pinn, JAX on 2 and on 4 for pinn |
| R24 | Later, not blocked: layers of a model on several devices, optimizer state and parameters split across ranks (ZeRO, FSDP), grids split across ranks (spatial parallelism, coupling with distributed FEM solvers). | DECISIONS show where each enters. | — | open |
| R16 | Derivatives with respect to inputs (PINNs) need no change to how graphs are built. Each differential operator has a mode (reverse, forward, or a combination) whose default is the faster mode for it. | Derivative nodes unchanged; model matrix includes every operator in every mode. | T2, T3 | done |
| R17 | Tools of other libraries (FEM solvers, NumPy/SciPy, simulators) work in a graph with any deep learning backend: their values are converted at edges that allow it, and they can be differentiated through where they provide a derivative rule (e.g. an adjoint). | A NumPy node with a custom derivative inside a torch, TF and JAX graph trains to the same weights. | T3 | done |
| R18 | Mixed precision (e.g. bf16 compute with float32 parameters) is available in every backend through one policy. | Model matrix with the policy: losses close to float32, training converges. | T3 | open (deferred: Qewton computes with its own ops, so the policy is Qewton's own; bf16 inside matmuls and convolutions only, or bf16 between nodes) |
| R19 | Data reaches the device without stalling the step: the next batch is loaded and moved while the step runs. A smaller last batch costs a compiling backend one more compilation per phase. | Benchmark: the step time with data in host memory equals the step time on data already on the device. | T5 | done |
| R20 | A node runs vectorized over members (`Vectorized`): parameters per member (ensembles) or shared, inputs per member or shared, in every backend, eager and compiled, with derivatives with respect to inputs inside. A member computes what the plain node computes with its parameters and inputs; random nodes draw different numbers per member. | Matrix against a loop over members; an ensemble of n small PINNs trains in less than n times the step of one where one model leaves the device idle. | T3, T5 | done |

Not in scope: gradients between two deep learning backends (graphs RU11). Later: a
graph structure whose execution adds no relevant overhead over native code
also eagerly.

## Tests

| ID | Test |
|---|---|
| T1 | Ops matrix (`tests/test_backends/test_matrix_ops.py`, random, tensors, precision, determinism): op × input case × dtype × backend; reference NumPy. |
| T2 | DL matrices (`tests/test_backends`, `tests/test_graphs`): `grad`, `param`, `optim`, devices, `vmap` × backend; reference torch. |
| T3 | Model matrices: model × backend with weights from NumPy; forward, derivatives, loss, n optimizer steps; short training run; saving; custom derivatives; `Vectorized`. |
| T4 | Example scripts S1–S3 parametrized by backend (`examples/backends`, `tests/test_examples.py`). |
| T5 | Benchmark `tests/benchmarks/backend_steps.py`, not part of the default run: PINN (FCN, Laplacian; also with L-BFGS and as ensemble), operator learning (FNO, DeepONet, physics-informed DeepONet), large networks (MLP, also with data in host memory; CNN), each against a native implementation in the same backend. |
| T6 | Mixing raises at connecting, unless the edge converts (`tests/test_graphs/test_matrix_conversions.py`). |
| T7 | Import with backends blocked. |
| T8 | No backend library imported and no backend switched on outside `qewton.backends`. |
| T9 | Parallel matrices on 2–4 CPU ranks in the normal suite (torch; JAX and TF with `--slow`) against one rank: collectives, launcher environments and failures (`tests/test_backends/test_matrix_parallel.py`), splits (`tests/test_graphs/test_matrix_splits.py`), runs and `value_of` (`test_matrix_placed_runs.py`), trainings and failing ranks (`tests/test_optim/test_matrix_placed_training.py`); on 2 GPUs with NCCL with `--slow` where a machine has them. |
| T10 | Benchmark `tests/benchmarks/parallel_steps.py`, not part of the default run: time per step on 1, 2, 4 GPUs at the same global batch, compiled as whole steps. |

Tests of a backend that is not installed are skipped.

## Measurements

T5, 2026-12-12, RTX A6000, float32 at full precision, Adam, Qewton
compiled vs. native, ms per step (peak MB where it is close to R5); torch
compiled is the step as recorded CUDA graph, today `Compilation.REGIONS`:

| Case | torch | JAX | TF |
|---|---|---|---|
| pinn | 1.19 vs. 5.51 (CUDA graph 1.43) | 1.00 vs. 0.89 | 0.96 vs. 0.92 |
| mlp | 7.75 vs. 7.62 | 7.44 vs. 7.52 | 7.64 vs. 7.46 (382 vs. 321 MB) |
| mlp, data in host memory | 7.93 | 7.54 | 8.31 |
| fno | 9.23 vs. 9.30 (graph) | 6.33 vs. 6.38 | 6.41 vs. 6.95 |
| deeponet | 0.98 vs. 1.82 | 0.68 vs. 0.77 | 0.84 vs. 0.84 |
| pi-deeponet | 2.02 vs. 4.66 | 1.50 vs. 1.61 | 1.65 vs. 1.65 |
| cnn | 7.83 vs. 7.86 | 6.91 vs. 6.84 | 7.33 vs. 7.03 |
| pinn-lbfgs (20 updates) | 219 vs. 368 | 71.3 vs. 78.7 (optax) | 116.6 (no native) |

`pinn-ensemble`, 16 members against 16 × `pinn`, compiled: JAX 12.0 vs.
15.7 ms, TF 14.3 vs. 15.5; torch with 256 / 1024 / 4096 points per member
3.6 vs. 22.9, 10.4 vs. 25.0, 40.6 vs. 40.7 (at 4096 points one model
already keeps the device busy).

torch `Compilation.STEP` against `REGIONS`, 2026-12-14 (device shared with
other jobs: times relative only), ms per step and peak MB:

| Case | STEP | REGIONS |
|---|---|---|
| pinn | 1.30, 33 MB | 2.54, 49 MB |
| deeponet | 21 MB | 37 MB |
| pi-deeponet | 3.94, 21 MB | 4.63, 37 MB |
| fno | 43 MB | 60 MB |
| cnn, device time | 15.2 | 16.0 |

Times not listed and the memory of mlp and cnn are equal within the noise.
Compiling takes 6–17 s with STEP, up to 8 s with REGIONS (pinn 10.5 vs.
0.3 s).

T10, 2026-12-22 (TF 2026-12-21), 4 × RTX A6000 (GPUs 0–1 and 2–3 on a PCIe switch each,
the pairs across the CPU sockets, `NCCL_P2P_LEVEL=SYS`), `Compilation.STEP`,
Adam, same global batch, ms per step of rank 0 and speedup against one GPU:

| Case | torch 1 / 2 / 4 | JAX 1 / 2 / 4 | TF 1 / 2 / 4 |
|---|---|---|---|
| fno (batch 128) | 38.6 / 20.1 (1.92×) / 11.9 (3.25×) | 23.2 / 12.1 (1.91×) / 7.9 (2.95×) | 23.6 / 49.4 (0.48×) / 30.3 (0.78×) |
| deeponet (batch 4096) | 8.0 / 4.3 (1.85×) / 2.7 (3.01×) | 8.0 / 4.4 (1.81×) / 3.1 (2.54×) | 9.1 / 12.6 (0.72×) / 9.3 (0.97×) |
| pinn (65536 points) | 5.4 / 2.9 (1.86×) / 1.6 (3.36×) | 6.2 / 3.5 (1.76×) / 2.0 (3.12×) | 5.4 / 10.1 (0.54×) / 7.7 (0.71×) |
| mlp (batch 16384) | 27.0 / 15.5 (1.74×) / 10.2 (2.65×) | 26.3 / 15.1 (1.74×) / 10.0 (2.63×) | 26.5 / 20.6 (1.28×) / 15.4 (1.72×) |

Most of what is missing to N× is the device itself: one GPU with a
quarter of the batch, the part of one of 4 ranks, is not 4× faster. Against
it, 4 GPUs pay for running in parallel (ms per step):

| Case | torch: ¼ batch on 1 GPU / 4 GPUs | JAX: ¼ batch on 1 GPU / 4 GPUs |
|---|---|---|
| fno | 9.9 / 11.9 | 6.3 / 7.9 |
| deeponet | 2.3 / 2.7 | 2.7 / 3.1 |
| pinn | 1.5 / 1.6 | 1.8 / 2.0 |
| mlp | 7.6 / 10.2 | 7.4 / 10.0 |

What 4 GPUs pay is mostly communication: replaced by no collective (no
correct result, the time only), JAX's deeponet takes 2.7 instead of 3.1
ms and mlp 7.5 instead of 10.0 ms; an `all_reduce` of mlp's 21 MB of
gradients alone takes 2.2 ms over 4 GPUs. Hiding it behind the backward
needs collectives that run while the backward computes; averaging each
gradient by itself instead of one buffer gained nothing in JAX (also with
XLA's latency hiding scheduler and smaller all-reduce bundles) and made
torch's recorded step 2.3× slower.

R23 holds for torch on 2 GPUs and on 4 for fno and pinn, for JAX on 2
GPUs and on 4 for pinn. TF over ranks runs without XLA (DECISIONS) and
loses against one GPU with XLA except for mlp, as TF's own
`MultiWorkerMirroredStrategy` without Qewton does (Keras's way: the step
in `strategy.run`, gradients all-reduced by the optimizer; fno 22.8 /
51.3 / 31.3, deeponet 7.6 / 12.0 / 9.7 ms on 1 / 2 / 4 GPUs). Without
`NCCL_P2P_LEVEL=SYS` NCCL takes the host path between the pairs: an
`all_reduce` of 4.5 MB over 4 GPUs took 9.65 instead of 0.53 ms.
