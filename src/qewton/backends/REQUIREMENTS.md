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

## Principles

| ID | Principle |
|---|---|
| P1 | One architecture serves all backends; none of them costs usability or efficiency for the sake of another. |
| P2 | Modularity stays: graphs of nodes, GraphNodes, places and weight sharing work the same in every backend. |
| P3 | Node authors write backend-neutral code against the backend API only. |
| P4 | Details may be missing in a backend (an op, a dtype); then it fails early and says so. |
| P5 | Backend-specific code lives only in `qewton.backends`, where it may be as extensive as needed; trainer, nodes, graphs, pipelines and the rest of Qewton are shared and do not distinguish backends. |

## Requirements

Status: done, partial (with the gap named), open.

| ID | Requirement | Acceptance | Tests | Status |
|---|---|---|---|---|
| R1 | Every op of `math`, `random` (distribution, not values), `linalg`, `nn` gives the result of the reference within the tolerance of its dtype. | Ops matrix green for every installed backend. | T1 | done |
| R2 | `grad`, `param`, `optim`: derivatives, parameter handling and optimizer/scheduler steps give the result of the reference. | DL matrix green. | T2 | done |
| R3 | Models with the same weights give the same output, derivatives, loss and weights after optimizer steps in every backend; training converges comparably. | Model matrix green for FCN (PINN), FNO, DeepONet. | T3 | done |
| R4 | The backend is chosen in one place; a script differs between backends only there. | One example script per scenario S1–S3 parametrized by the backend. | T4 | done |
| R5 | A training step costs at most 10 % more time than a native implementation in the same backend, or at most 0.2 ms more where that is larger (steps under 2 ms); its peak device memory is at most 25 % above native. L-BFGS is compared with a native L-BFGS loop. | Benchmark per backend against a hand-written native loop (T5 cases), compiled: time and peak memory per step. | T5 | done (see Measurements) |
| R6 | Mixing backends in one graph is not supported and is found by matching the dtypes of configurations, without dedicated code. | Connecting a torch source to a TF node raises `DataConfigMismatchError`. | T6 | done |
| R7 | An op or dtype a backend lacks raises `ValueError` naming backend and op, at setup where possible, else at first use; the README lists them. | Matrix entries marked unsupported raise. | T1, T2 | done |
| R8 | Qewton imports with any subset of backends installed; the default backend is the first available. | Import with backends blocked. | T7 | done |
| R9 | Code outside `qewton.backends` uses no backend library directly (no tensor methods like `.detach`, `.item`, `.device`). | Import scan of `src/qewton`. | T8 | done |
| R10 | CPU and CUDA in every backend; installed backends coexist in one process in any import order, without one reserving all GPU memory, unless the user configured it. | Device matrix; torch allocates and compiles after TF and JAX are imported. | T2 | done |
| R11 | `set_seed` makes runs reproducible within a backend. In portable mode, every backend draws the same random numbers for the same seed; the default stays each backend's native generator. Initial values do not depend on the order in which a model is built. | Two seeded runs equal; in portable mode equal values across backends; a model built in another order initializes equally. | T1 | done |
| R12 | One trainer, one set of optimizer and scheduler classes, one set of nodes for all backends. | A new backend is one subpackage; no `if backend is ...` outside `qewton.backends`. | T8 | done |
| R13 | A saved graph loads with the backend it was saved with. Later: a project can move to another backend (weights converted). | Save and load per backend, same outputs. | T3 | partial: moving to another backend open |
| R14 | Float32 is the default in every backend; other dtypes on request (JAX: float64 enables x64). Float32 matmuls run at full precision by default in every backend; one switch allows TF32 in all of them. | Part of the ops matrix; the switch changes the precision of every installed backend. | T1 | done |
| R15 | Data-parallel training on several GPUs is possible in every backend; the architecture does not prevent it. | DECISIONS show where gradients are reduced across devices. | — | open (architecture prepared) |
| R16 | Derivatives with respect to inputs (PINNs) need no change to how graphs are built. Each differential operator has a mode (reverse, forward, or a combination) whose default is the faster mode for it. | Derivative nodes unchanged; model matrix includes every operator in every mode. | T2, T3 | done |
| R17 | Tools of other libraries (FEM solvers, NumPy/SciPy, simulators) work in a graph with any deep learning backend: their values are converted at explicit nodes, and they can be differentiated through where they provide a derivative rule (e.g. an adjoint). | A NumPy node with a custom derivative inside a torch, TF and JAX graph trains to the same weights. | T3 | done |
| R18 | Mixed precision (e.g. bf16 compute with float32 parameters) is available in every backend through one policy. | Model matrix with the policy: losses close to float32, training converges. | T3 | open (deferred: Qewton computes with its own ops, so the policy is Qewton's own; bf16 inside matmuls and convolutions only, or bf16 between nodes) |
| R19 | Data reaches the device without stalling the step: the next batch is loaded and moved while the step runs. A smaller last batch costs a compiling backend one more compilation per phase. | Benchmark: the step time with data in host memory equals the step time on data already on the device. | T5 | done |
| R20 | A node runs vectorized over members (`Vectorized`): parameters per member (ensembles) or shared, inputs per member or shared, in every backend, eager and compiled, with derivatives with respect to inputs inside. A member computes what the plain node computes with its parameters and inputs; random nodes draw different numbers per member. | Matrix against a loop over members; an ensemble of n small PINNs trains in less than n times the step of one where one model leaves the device idle. | T3, T5 | done |

Not in scope: mixing deep learning backends in one graph (R6). Later: a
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
| T6 | Mixing raises at connecting. |
| T7 | Import with backends blocked. |
| T8 | No backend library imported and no backend switched on outside `qewton.backends`. |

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
