# Backends: SPEC (working file)

Goal: PyTorch, TensorFlow and JAX as equivalent deep learning backends of
Qewton. How they are met is in PLAN.md (to come).

## Scenarios

| ID | Scenario |
|---|---|
| S1 | A user builds a model, data pipeline and trainer and chooses the backend once; the rest of the script is the same for every backend. |
| S2 | A PINN with derivatives up to second order (gradient, laplacian, hessian) trains in every backend. |
| S3 | Operator learning (FNO, DeepONet, PCANet) trains on data in every backend. |
| S4 | Nested GraphNodes, a node at several places, weight sharing across pipelines (graphs REQUIREMENTS S1–S3) in every backend. |
| S5 | Saving and loading, visualization and tuning of a graph regardless of its backend. |
| S6 | An environment with only some of the backends installed. |

## Principles

| ID | Principle |
|---|---|
| P1 | One architecture serves all three backends; none of them costs usability or efficiency for the sake of another. |
| P2 | Modularity stays: graphs of nodes, GraphNodes, places and weight sharing work as they do now. |
| P3 | Node authors write backend-neutral code against the backend API only. |
| P4 | Details may be missing in a backend (an op, a dtype); then it fails early and says so. |
| P5 | Backend-specific code lives only in `qewton.backends`, where it may be as extensive as needed; trainer, nodes, graphs, pipelines and the rest of Qewton are shared and do not distinguish backends. |

## Requirements

| ID | Requirement | Acceptance | Tests |
|---|---|---|---|
| R1 | Every op of `math`, `random` (distribution, not values), `linalg`, `nn` gives the result of the reference within the tolerance of its dtype. | Ops matrix green for every installed backend. | T1 |
| R2 | `grad`, `param`, `optim`: derivatives, parameter handling and optimizer/scheduler steps give the result of the reference. | DL matrix green. | T2 |
| R3 | Models with the same weights give the same output, derivatives, loss and weights after optimizer steps in every backend; training converges comparably. | Model matrix green for FCN (PINN), FNO, DeepONet. | T3 |
| R4 | The backend is chosen in one place; a script differs between backends only there. | One example script per scenario S1–S3 parametrized by the backend. | T4 |
| R5 | A training step costs no more than a native implementation in the same backend, up to a small constant per step; TF and JAX run compiled. | Benchmark per backend against a hand-written native loop. | T5 |
| R6 | Mixing backends in one graph is not supported and is found by matching the dtypes of configurations, without dedicated code. | Connecting a torch source to a TF node raises `DataConfigMismatchError`. | T6 |
| R7 | An op or dtype a backend lacks raises `ValueError` naming backend and op, at setup where possible, else at first use; the README lists them. | Matrix entries marked unsupported raise. | T1, T2 |
| R8 | Qewton imports with any subset of backends installed; the default backend is the first available. | Import with backends blocked. | T7 |
| R9 | Code outside `qewton.backends` uses no backend library directly (no tensor methods like `.detach`, `.item`, `.device`). | Import scan of `src/qewton`. | T8 |
| R10 | CPU and CUDA in every backend; installed backends coexist in one process in any import order, without one reserving all GPU memory, unless the user configured it. | Device matrix; torch allocates and compiles after TF and JAX are imported. | T2 |
| R11 | `set_seed` makes runs reproducible within a backend. In portable mode, every backend draws the same random numbers for the same seed; the default stays each backend's native generator (no loss of speed). | Two seeded runs equal; in portable mode equal values across backends. | T1 |
| R12 | One trainer, one set of optimizer and scheduler classes, one set of nodes for all backends. | A new backend is one subpackage; no `if backend is ...` outside `qewton.backends`. | T8 |
| R13 | A saved graph loads with the backend it was saved with. Later: a project can move to another backend (weights converted). | Save and load per backend, same outputs. | T3 |
| R14 | Float32 is the default in every backend; other dtypes on request (JAX: float64 enables x64). | Part of the ops matrix. | T1 |
| R15 | Data-parallel training on several GPUs is possible in every backend; the architecture does not prevent it (implementation may follow later). | PLAN shows where gradients are reduced across devices. | — |
| R16 | Derivatives with respect to inputs (PINNs) need no change to how graphs are built. Each differential operator has a mode flag (reverse, forward, or a combination) whose default is the faster mode for it. | Derivative nodes unchanged; model matrix includes every operator in every mode. | T2, T3 |

| R17 | Tools of other libraries (FEM solvers, NumPy/SciPy, simulators) work in a graph with any deep learning backend: their values are converted at explicit nodes, and they can be differentiated through where they provide a derivative rule (e.g. an adjoint). | A NumPy node with a custom derivative inside a torch, TF and JAX graph trains to the same weights. | T3 |

Not in scope: mixing deep learning backends in one graph (R6), mixed precision (not prevented).

## Tests

| ID | Test |
|---|---|
| T1 | Ops matrix: op × input case × dtype × backend; reference NumPy. |
| T2 | DL matrix: `grad`, `param`, `optim`, devices × backend; reference torch. |
| T3 | Model matrix: model × backend with weights from NumPy; forward, derivatives, loss, n optimizer steps; short training run. |
| T4 | Example scripts S1–S3 parametrized by backend. |
| T5 | Benchmark (tests/benchmarks), not part of the default run. |
| T6 | Mixing raises at connecting. |
| T7 | Import with backends blocked. |
| T8 | No backend library imported and no backend switched on outside `qewton.backends`. |

Tests of a backend that is not installed are skipped.

## Open questions

| ID | Question |
|---|---|
| Q1 | ~~Gradient and parameter model~~: PLAN D3, D4. |
| Q2 | ~~Where the backend is chosen~~: PLAN D13. |
| Q3 | Tolerances per dtype; references (NumPy for ops, torch for DL). |
| Q4 | ~~Optim protocol~~: PLAN D4. |
| Q5 | In-place writes (`__setitem__` in `ArrayLike`) for immutable tensors. |
| Q6 | ~~Logging independent of the backend~~: PLAN D14. |
| Q7 | Control flow on graph level (`Cond`, `Loop`) as a future requirement: PLAN D7. |

## Findings

- Loading TensorFlow's native libraries before Triton segfaults the process (`import tensorflow; import triton`); the other order works. `torch.utils.tensorboard` imports TensorFlow when it is installed, and torch loads Triton when the first optimizer is created. Concerns R10.
- TF reserves almost all free memory of every GPU at its first GPU use (R10).
- `tf.Variable` is no `tf.Tensor`; parameters need their own class in dtypes and `resolve_backend`.
- Spike, MLP 2→64→64→64→1, 4096 points, float64, laplacian: values agree across backends to 1e-14. A shared operator on a `vjp` primitive: torch 2.5 ms (current Qewton code 2.8 ms), TF 1.1 ms, JAX 0.8 ms. Derivatives carried forward node by node (tracked value with Taylor coefficients, `jet`/`jvp` per step, no subgraph function): JAX 0.9 ms, torch eager 5.6 ms vs. its reverse tape 3.4 ms. Gradient of a PINN loss w.r.t. weights through the forward-carried laplacian: JAX 6.9 ms = torch tape 6.9 ms.
- Spike, tracked values with node-level history (each tracked step output remembers its function and inputs, like torch's `grad_fn`; one hook where steps are called; operators rebuild x -> u from the history and differentiate it in their mode), JAX, MLP 2→64→64→64→1, 4096 points: gradient reverse 0.9 ms, forward 1.3 ms; laplacian forward-over-reverse 2.3 ms, reverse-over-reverse 2.3 ms; all exact to 2e-15. XLA computes the replayed forward pass once within a jitted step. A PINN loss is differentiable w.r.t. weights through it (6.3 ms).
- Spike on the real Graph (PINNPipeline, FCN as GraphNode, residual in a PINNConstraint): for a derivative step, the steps between the sources of x and u are found in the flat plan (8 steps of the FCN); replaying them on a copy of the values gives f: x -> u, which torch.func differentiates. Gradient reverse/forward, laplacian forward-over-reverse and a gradient of a gradient (the inner Gradient step lies on the path and is replayed functionally) match today's results (float32, ≤ 1e-6).
- The concrete tensor classes of JAX (`ArrayImpl`) and TF (`EagerTensor`) cannot be subclassed; inside `jit`/`tf.function` values are tracers anyway. Only torch allows subclasses (via `__torch_function__`, at a cost per op).
- Spike, training a real Qewton FCN (2→64→64→64→1, 4096 points, PINN loss with laplacian, Adam, 200 steps, same initial weights) with minimal JAX and TF backends (math mapped by name to `jax.numpy` / `tf.experimental.numpy`): JAX binds its parameters into the ParameterNodes during the traced step and jits the whole step (graph run, laplacian, gradient, optax update); TF keeps `tf.Variable`s in the ParameterNodes and runs a `tf.function` with Keras Adam. Weights after 200 steps vs. torch: JAX 4.6e-7, TF 8.1e-5. Time per step: torch eager 9.2 ms, JAX 1.5 ms, TF 8.7 ms. The ParameterNodes hold their own arrays again after tracing.
- JAX and TF compute float32 matmuls in TF32 on Ampere GPUs by default, torch does not (JAX: loss differs by 3.5e-4 after 200 steps; with full precision 2.6e-7). Equal results need one precision setting for all backends.
- Nodes take their backend at construction, default `DEFAULT_DL_BACKEND` (torch if installed). Nodes created while tracing (`Sin()`, `ConcatNode`, the arithmetic of `TrackingObject`) do not inherit the backend of the graph or `FromFunctionNode` they are traced into, so a graph traced for JAX would contain torch nodes. Concerns R4/Q2.
- `TorchBackend.build_tensor` shares memory with a NumPy array (`torch.as_tensor`): an optimizer updating a parameter in place changes the array it was built from. JAX and TF always copy.
- The order of independent nodes in `sorted_nodes` differs between builds of the same model (e.g. branch and trunk of a DeepONet), so two builds seeded alike get different weights per layer (R11).
- Importing TensorFlow before Qewton still crashes torch's Triton; loading Triton with the torch backend helps only if Qewton comes first (TASKS W11).
- PINN training (2D Poisson, FCN 3×64, 4096 points, Adam, CUDA) with derivatives over paths (W6): 10.75 ms per step, the last commit 10.85 ms. Before, torch's `eye` (index assignment with a host sync) made it 3.5 % slower; replaced by `torch.eye`.
- Loading TensorFlow before Triton also happens through test modules that import TensorFlow when it is installed (`test_math_bb.py`, `test_fcn.py`, `test_cnn.py`); fixed by importing Triton with the torch backend (0.24 s at import).
- `TorchGradBackend.laplacian` and others create float32 zeros, so float64 derivatives lose precision.
- Merging dtypes already rejects torch↔TF, torch↔JAX, NumPy↔JAX (R6), if sources declare their tensor class.
