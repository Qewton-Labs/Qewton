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
| R5 | A training step costs at most 10 % more time than a native implementation in the same backend, or at most 0.2 ms more where that is larger (steps under 2 ms); its peak device memory is at most 10 % above native. L-BFGS is compared with a native L-BFGS loop. TF and JAX run compiled. | Benchmark per backend against a hand-written native loop (T5 cases): time and peak memory per step. | T5 |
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
- Benchmark T5 (`tests/benchmarks/backend_steps.py`, A6000, float32 in full precision, Adam, ms per step; Qewton eager / Qewton compiled / native / torch native with `torch.compile` of the model; native JAX one jitted step, native TF one `tf.function` with XLA):

  | case | torch | JAX | TF |
  |---|---|---|---|
  | PINN (FCN 3×64, Laplacian, 4096 points) | 11.7 / 11.8 / 7.6 / – | 50.6 / 11.4 / 0.85 | 86.6 / 23.1 / 0.89 |
  | MLP 6×1024, batch 4096 | 8.3 / 8.3 / 7.6 / 7.5 | 19.9 / 14.3 / 7.4 | 16.5 / 21.5 / 7.4 |
  | MLP, data in host memory (R19) | 8.5 / 8.6 | 20.9 / 16.1 | 16.5 / 21.2 |
  | FNO 2D 64×64, batch 32 | 13.6 / 35.2 / 13.2 / 16.9 | 112.7 / 25.4 / 6.3 | 117.6 / 46.1 / 6.9 |
  | DeepONet 128×3, 256 × 64 points | 4.8 / 4.8 / 4.0 / 4.0 | 28.4 / 9.1 / 0.73 | 23.3 / 17.1 / 0.80 |
  | CNN 5 × conv 3×3, 64 channels, 64×64, batch 32 | 8.1 / 7.8 / 7.8 / 7.4 | 24.1 / 14.7 / 6.8 | 22.7 / 23.9 / 6.9 |

  torch: Qewton is within 0.1–0.8 ms of native, except the PINN (+4 ms). Data in host memory costs 0.2 ms (R19 holds). JAX and TF: native code, compiled as one step, is 1.0–9× faster than native torch (PINN, DeepONet: 0.8 vs. 7.6 and 4.0 ms); Qewton runs them 2–100× slower than native: eager, every op is dispatched from Python (and differentiated op by op); compiled, only the regions are compiled, the gradient, the optimizer update and the steps between regions run outside. R5 does not hold for JAX and TF.
- Causes of the gap, measured with a prototype (`decompose_*.py`, A6000): Qewton's own plan (same graph and nodes, parameters bound by `trainable_parameters.bound`), gradient and Adam in one `jax.jit` / `tf.function(jit_compile=True)`, fixed batch, ms per step (current Qewton compiled → prototype; native): JAX mlp 14.9 → 7.8 (7.4), pinn 17.1 → 1.07 (0.85), deeponet 9.1 → 0.64 (0.73), fno 25.6 → 6.2 (6.3), cnn 18.0 → 6.9 (6.8); TF mlp 20.8 → 7.9 (7.4), cnn 23.8 → 7.4 (6.9), deeponet 23.0 → 1.46 (0.80). Further causes: (a) converting the loss to a float in every step (`_as_float`) stops host and GPU from overlapping (JAX mlp 7.95 → 12.0, fno 6.4 → 11.1 ms); (b) data steps run eagerly and cost host time, JAX 1.5–3 ms, TF 4–5 ms per step (JAX deeponet with them 3.3 ms instead of 0.64); (c) TF under XLA: Laplacian forward-over-reverse (`ForwardAccumulator`) in the Qewton graph made XLA compile again at every new parameter value (1.3 s per step; the parameter values became constants of the module), reverse-over-reverse compiles once (0.96 ms); a 1×1 `conv1d` through `tf.nn.convolution` runs as a slow cuDNN convolution (FNO 33.6 ms; as `einsum` 6.4 ms). Repeating a step index without advancing the iteration reuses the batch of that step and underestimates the step.
- torch on `main` (before this work) vs. now, same precision (TF32 off; torch allows TF32 for cuDNN convolutions by default), ms per step: mlp 8.89 / 8.49, data in host memory 9.21 / 8.67, pinn 10.62 / 11.53, fno 12.65 / 13.50, deeponet 4.75 / 4.75, cnn 8.15 / 8.24; native 7.72, –, 7.63, 13.18, 4.03, 7.90. `main` also converted the loss to a float in every step (`.item()`).
- W17a, torch decomposed (A6000): native torch's PINN step is host-bound (GPU busy 1.7 of 7.6 ms); Qewton launches about as many kernels (274 vs. 261 per step, 608 vs. 576 aten calls) and differentiates alike (four autograd calls), but spends more host time: forward with derivatives 5.56 vs. 3.16 ms, backward 5.38 vs. 4.04 ms; trainer, callbacks and optimizer cost the same; the float conversion per step 0.2–0.3 ms. The time is spread over many small costs (node calls, contexts, small ops such as `to`, `eye`, `broadcast_to` and their backward nodes; `torch.manual_seed` for each keyed draw 84 µs, seeding the CUDA generator alone 2 µs). The whole step recorded once as a CUDA graph (`torch.cuda.graph`, fused Adam `capturable=True`, warm-up and optimizer state on a side stream) and replayed: Qewton PINN 1.14 ms (eager 10.5), native PINN 1.40 ms (eager 7.72); DeepONet 0.94 ms (eager 4.97; batch fixed in the recording); CNN 7.86 (7.98, GPU-bound); peak memory PINN 102 MB. Recording fails on host copies inside the step (DataLoader indices) and on fused Adam with complex parameters. Seeding the CUDA generator before a replay gives the draws of an eager run with that seed, so keys per (seed, phase, step) hold.
- W17b, compiled steps (A6000, fp32; ms per step | peak MB, Qewton compiled against native): torch pinn 1.99 | 122 vs. 7.64 | 62, mlp 8.39 | 345 vs. 7.64 | 230, fno 9.40 | 443 vs. 13.28 | 269, deeponet 1.20 | 87 vs. 4.01 | 69, pi-deeponet 2.33 | 154 vs. 6.66 | 136, cnn 7.98 | 296 vs. 7.82 | 219; JAX pinn 4.28 vs. 0.85, mlp 11.77 vs. 7.42, fno 11.04 vs. 6.33, deeponet 3.82 vs. 0.73, pi-deeponet 5.68 vs. 1.56, cnn 11.03 vs. 6.77 (memory within 1 % of native but mlp −10 %); TF pinn 1379 and pi-deeponet 3901 (XLA compiles again every step, W17e), fno 38.1 (`conv1d`, W17e), mlp 11.45, deeponet 6.64, cnn 11.04 against 0.89, 1.61, 6.90, 7.42, 0.80, 6.95. First step with compiling: torch 0.2–0.5 s, JAX 1.2–3.8 s, TF 2.0–5.8 s. Remaining gap of JAX and TF: the sync per step and the eager data steps on the host (W17c, W17d); torch peak memory 10–70 % above native, eager too (to be analysed).
- W17c, no sync per step (ms per step, Qewton compiled vs. native): JAX mlp 7.83 vs. 7.44, fno 6.40 vs. 6.28, cnn 6.97 vs. 6.78 (within 5 %), pinn 3.04 vs. 0.85, deeponet 3.31 vs. 0.73, pi-deeponet 3.29 vs. 1.55 (host data steps, W17d); torch pinn 1.19, deeponet 0.98, pi-deeponet 2.02 (native eager 7.61, 3.98, 6.81); TF mlp 14.17 and cnn 13.61 slower than with the sync (11.45, 11.04): the eager data steps on the host run ahead unthrottled (to check in W17d).
- W17d, run inputs inside the step (ms per step | peak MB, Qewton compiled vs. native): JAX pinn 1.08 vs. 0.85, deeponet 0.65 vs. 0.73, pi-deeponet 2.09 vs. 1.56, mlp 7.74 vs. 7.43, fno 6.27 vs. 6.29, cnn 6.83 vs. 6.78, memory as native; torch pinn 1.18 | 122, deeponet 1.04 | 86, pi-deeponet 2.09 | 154 (native eager 7.64 | 62, 4.01 | 69, 6.75 | 136), mlp 8.24 vs. 7.63, fno 9.58 vs. 13.20, cnn 7.88 vs. 7.85; TF mlp 9.95, cnn 9.34, deeponet 2.14 (were 14.17, 13.61, 6.08; native 7.42, 6.95, 0.80), pinn 1473 and pi-deeponet 1817 (compiling again every step, W17e), fno 36.2 (W17e). `mlp-host` (data in host memory) JAX 10.78, TF 15.65 against 7.74, 9.95 with the data on the GPU. Open against R5: JAX pinn and pi-deeponet (+0.23, +0.53 ms), torch mlp (+8 %) and its memory, TF.
- W17e, TF under XLA (ms per step, Qewton compiled vs. native): `AUTO` in reverse modes: pinn 1473 → 2.73 vs. 0.89, pi-deeponet 1817 → 2.19 vs. 1.60; kernel-1 convolutions as `einsum`: fno 36.2 → 10.65 vs. 6.88; batch starts kept on the device: mlp 9.83 → 8.19 vs. 7.37, cnn 9.32 → 7.49 vs. 6.94, deeponet 2.17 → 1.47 vs. 0.80. Every copy from the host to the GPU in TF (float32, int64) waits until the GPU has run what was queued (47 of 80 ms queued), int32 not (kept on the host); so the order of each epoch still drains the queue once (order as int32: mlp 7.76). Forward mode under XLA: the step is traced once and its HLO is the same at every call, yet XLA compiles it again at every call (cause not found; not reproduced with a `ForwardAccumulator` alone).
- After W17e, with the epoch order in TF as int32 (`TransferBackend.index_dtype`) and TF's compiled step holding the parameter values in variables (an argument of a compiled TF function costs ~25 µs per call, a variable ~5 µs) (ms per step | peak MB, Qewton compiled vs. native): torch pinn 1.16 | 122, deeponet 0.97 | 86, pi-deeponet 2.04 | 154 (native eager 7.66 | 62, 4.02 | 69, 6.73 | 136), mlp 8.10 | 344 vs. 7.61 | 230, fno 9.19 vs. 13.16, cnn 7.80 vs. 7.84; JAX pinn 1.08 vs. 0.85, deeponet 0.65 vs. 0.73, pi-deeponet 2.10 vs. 1.56, mlp 7.68 vs. 7.43, fno 6.27 vs. 6.32, cnn 6.82 vs. 6.76; TF pinn 2.34 vs. 0.89, deeponet 1.12 vs. 0.80, pi-deeponet 2.13 | 262 vs. 1.59 | 132, mlp 7.86 | 386 vs. 7.41 | 321, fno 7.68 vs. 6.89, cnn 7.32 vs. 6.97. Open against R5: pinn and pi-deeponet in JAX and TF, TF deeponet and fno, torch mlp; peak memory of torch (all cases), TF mlp and pi-deeponet.
- A6, the W17 gaps measured with `qewton.analyzers` (step reports with `Trace` per case and backend, `tests/benchmarks/step_reports.py`; ms per step | peak MB, Qewton compiled vs. native, `backend_steps.py` after the fixes below):
  - TF pinn 2.27 → 1.24 vs. 0.92: the step number for the run keys (`fold_data`) was an int64 made on the GPU; its copy waited until the GPU had run the queued step (0.6 ms per step with the device idle). Now made on the host.
  - TF deeponet 1.18 vs. 0.84 and TF's fixed cost per step in general: host-bound (device busy 0.42 vs. 0.70, same device time). About half of the host time of the step is the dispatch of `tf.function` (`_maybe_define_function`: the trace types of the nested arguments are built and compared at every call). Open (W17i).
  - JAX pinn 1.15 vs. 0.89, pi-deeponet 2.14 | 261 vs. 1.62 | 261; TF pi-deeponet 2.18 | 262 vs. 1.65 | 132: device-bound, the extra device time lies in the derivatives. pinn: the Laplacian takes one forward-over-reverse product per direction on the whole batch (`Laplacian.operator`), native `vmap(hessian)` per point; JAX alone: 1.05 (loop) and 1.01 ms (directions vmapped) vs. 0.80 ms. pi-deeponet: the `Gradient` replays the trunk; XLA concatenates primal and tangent values at its activations (7 concatenations, 0.39 ms vs. 0.05 ms) plus one GEMM not attributable (0.23 ms). TF pi-deeponet holds twice the memory of native TF, as much as Qewton in JAX. Open (W17j).
  - torch mlp 8.10 → 7.68 vs. 7.60: the Qewton case used Tanh, the native one ReLU; with ReLU both within 1 %. Left: 18 small kernels in the gradient (0.1 ms). torch peak memory compiled is now below native in every case (mlp 138 vs. 230 MB): the peak is taken after the first step, the earlier excess was the recording of the CUDA graph.
  - TF mlp 7.62 | 382 vs. 7.41 | 321: memory not analysed (JAX's native mlp needs 382 MB as well).
