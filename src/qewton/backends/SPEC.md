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
| R5 | A training step costs no more than a native implementation in the same backend, up to a small constant per step that is not decisive for any kind of training (PINNs, operator learning, large data-driven networks); TF and JAX run compiled. | Benchmark per backend against a hand-written native loop (T5 cases). | T5 |
| R6 | Mixing backends in one graph is not supported and is found by matching the dtypes of configurations, without dedicated code. | Connecting a torch source to a TF node raises `DataConfigMismatchError`. | T6 |
| R7 | An op or dtype a backend lacks raises `ValueError` naming backend and op, at setup where possible, else at first use; the README lists them. | Matrix entries marked unsupported raise. | T1, T2 |
| R8 | Qewton imports with any subset of backends installed; the default backend is the first available. | Import with backends blocked. | T7 |
| R9 | Code outside `qewton.backends` uses no backend library directly (no tensor methods like `.detach`, `.item`, `.device`). | Import scan of `src/qewton`. | T8 |
| R10 | CPU and CUDA in every backend; installed backends coexist in one process in any import order, without one reserving all GPU memory, unless the user configured it. | Device matrix; torch allocates and compiles after TF and JAX are imported. | T2 |
| R11 | `set_seed` makes runs reproducible within a backend. In portable mode, every backend draws the same random numbers for the same seed; the default stays each backend's native generator (no loss of speed). | Two seeded runs equal; in portable mode equal values across backends. | T1 |
| R12 | One trainer, one set of optimizer and scheduler classes, one set of nodes for all backends. | A new backend is one subpackage; no `if backend is ...` outside `qewton.backends`. | T8 |
| R13 | A saved graph loads with the backend it was saved with. Later: a project can move to another backend (weights converted). | Save and load per backend, same outputs. | T3 |
| R14 | Float32 is the default in every backend; other dtypes on request (JAX: float64 enables x64). Float32 matmuls run at full precision by default in every backend; one switch allows TF32 (faster for large networks) in all of them. | Part of the ops matrix; the switch changes the precision of every installed backend. | T1 |
| R15 | Data-parallel training on several GPUs is possible in every backend; the architecture does not prevent it (implementation may follow later). | PLAN shows where gradients are reduced across devices. | — |
| R16 | Derivatives with respect to inputs (PINNs) need no change to how graphs are built. Each differential operator has a mode flag (reverse, forward, or a combination) whose default is the faster mode for it. | Derivative nodes unchanged; model matrix includes every operator in every mode. | T2, T3 |

| R17 | Tools of other libraries (FEM solvers, NumPy/SciPy, simulators) work in a graph with any deep learning backend: their values are converted at explicit nodes, and they can be differentiated through where they provide a derivative rule (e.g. an adjoint). | A NumPy node with a custom derivative inside a torch, TF and JAX graph trains to the same weights. | T3 |

| R18 | Mixed precision (e.g. bf16 compute with float32 parameters) is available in every backend through one policy. | Model matrix with the policy: losses close to float32, training converges. | T3 |
| R19 | Data reaches the device without stalling the step: the next batch is loaded and moved while the step runs. A smaller last batch costs a compiling backend one more compilation per phase. | Benchmark: the step time with a data loader equals the step time on data already on the device. | T5 |

Not in scope: mixing deep learning backends in one graph (R6). Later: a module that measures a training and suggests performance settings (precision, compilation, batch sizes, dataset on the device); a graph structure whose execution adds no relevant overhead over native code.

## Tests

| ID | Test |
|---|---|
| T1 | Ops matrix: op × input case × dtype × backend; reference NumPy. |
| T2 | DL matrix: `grad`, `param`, `optim`, devices × backend; reference torch. |
| T3 | Model matrix: model × backend with weights from NumPy; forward, derivatives, loss, n optimizer steps; short training run. |
| T4 | Example scripts S1–S3 parametrized by backend. |
| T5 | Benchmark (tests/benchmarks), not part of the default run: PINN (FCN, Laplacian), operator learning (FNO, DeepONet) and a large network (MLP, CNN), each against a native implementation in the same backend. |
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
| Q8 | ~~Default precision~~: full precision by default, a switch for TF32 (R14). |
| Q9 | ~~Mixed precision~~: in scope (R18). |
| Q10 | ~~Data throughput~~: R19. |
| Q11 | ~~Fused optimizers, plan overhead~~: R5, TASKS W8b. |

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
- `torch.compile` per region (torch 2.12): fails on PINN regions (reverse-over-reverse: "does not currently support double backward"; forward-over-reverse via `torch.func`: ZeroTensor error); forward-over-reverse eager is 26.9 ms vs. 10.7 ms reverse-over-reverse. Data-driven FCN (4×128, 8192 points): eager 2.90 ms, compiled 3.00 ms per step (plus ~30 s compilation). torch therefore runs eagerly.
- Data-driven training per step (A6000, torch 2.12), Qewton eager / native torch eager / native `torch.compile`: MLP 6×1024, batch 4096: fp32 8.85 / 8.53 / 8.45 ms, TF32 5.05 / 4.50 / 4.46 ms; FNO 2D 64×64, batch 32: fp32 29.1 / 28.4 / 32.3 ms, TF32 25.9 / 25.2 / 29.0 ms. Qewton's regions compiled with `torch.compile`: MLP 9.96 ms (fp32); FNO fails (Inductor: complex64). So `torch.compile` gives nothing for these matmul/FFT-bound models, TF32 gives 11–43 %, fused Adam 7 % (MLP, 4.49 → 4.18 ms), and Qewton's eager plan costs 0.3–0.55 ms per step over native code.
- Where `torch.compile` helps: a small elementwise-heavy MLP (8×256, GELU, batch 1024) trains in 3.68 ms eager, 1.83 ms compiled, 1.63 ms with CUDA graphs (native torch). Qewton's regions gave 3.93 / 2.35 ms, because a compiled region returned every intermediate value (no fusion); returning only the values read after the region: 1.98 / 1.82 ms. The region graphs have no graph breaks.
- Data loading (A6000, fields 128×128×4, batch 32, MLP 4→256→256→1 on every point): data in host memory copied when taken 29.7 ms per step, data on the GPU 26.4 ms; gathering costs 0.05–0.1 ms, the copy the rest. Started one batch ahead (page-locked memory, own stream): 26.3 ms native, Qewton DataLoader 25.9 ms (host) vs. 26.1 ms (GPU); 64×64×4, batch 64: 13.2 vs. 13.3 ms.
- W8b, train step through a graph (loader on GPU data → FCN → MSE, fused Adam, A6000, process pinned to one core with `taskset`; unpinned runs vary by up to 2×), native eager / native `torch.compile` / Qewton eager / Qewton compiled with `keep`: MLP 8×256 GELU, batch 1024: 1.59 / 1.79 / 1.80 / 1.74 ms; MLP 6×1024, batch 4096: 8.06 / 8.08 / 8.59 / 8.26 ms. Fused Adam halves the small MLP's step (native 3.11 → 1.59 ms). An affine layer as MatMul + Add instead of `addmm` costs natively 6–9 % per train step and 10–30 % per inference (8×256: 1.38 vs. 1.51 ms train, 0.17 vs. 0.24 ms infer; 6×1024: 8.30 vs. 8.80, 2.71 vs. 2.98 ms). The plan loop itself costs ~3 µs per step (−20 µs of ~120 µs per forward with a prepared loop). Indexing GPU data with NumPy indices synchronized host and GPU on every batch; the order of a split now goes to the data's device once per epoch.
- W8c, `FunctionalLinear` fused (`addmm`), pinned, Qewton eager fused / decomposed (native eager): MLP 8×256, batch 1024: train step 1.67 / 1.80 (1.57) ms, graph run 0.54 / 0.61 ms; MLP 6×1024, batch 4096: 8.05 / 8.50 (8.0) ms. The small MLP's step is host-bound (host time per step = step time), so a fused op only pays off with fewer Python and dispatch calls: `F.linear` with the transposed weight or reshaping N-D inputs made the fused step slower (1.86 ms).
- Compiled training (FCN 3×64, 300 iterations, validation every 50, smaller last batch): torch compiles three times in the first steps (first batch 7.8 s, smaller last batch 1.5 s, validation phase), then 1.44 ms per step. torch keeps at most `recompile_limit` (8) variants per Python function and all regions run the plan's one function; beyond that further regions ran eagerly. Each compiled function now adds 8 to the limit.
- Loading TensorFlow before Triton also happens through test modules that import TensorFlow when it is installed (`test_math_bb.py`, `test_fcn.py`, `test_cnn.py`); fixed by importing Triton with the torch backend (0.24 s at import).
- `TorchGradBackend.laplacian` and others create float32 zeros, so float64 derivatives lose precision.
- Merging dtypes already rejects torch↔TF, torch↔JAX, NumPy↔JAX (R6), if sources declare their tensor class.
