# Backends: TASKS (working file)

The work of [PLAN.md](PLAN.md) in order. Each task names the requirements
(R…, SPEC) and decisions (D…, PLAN) it serves and when it is done. The
full suite stays green after every task (known defects as strict xfail).

Status: done, in progress, open.

| ID | Task | Serves | Done when | Status |
|---|---|---|---|---|
| W1 | **Test matrices** in `tests/test_backends`: ops of `math`, `linalg`, `nn` (T1); tensors (T1); random (T1); derivatives over graphs (T2); optimizers and schedulers (T2); models (T3, torch); processes: import order, blocked imports, no backend library outside `backends` (T6–T8). `test_math.py`, `test_random.py` replaced. | R1–R3, R7–R11 | every matrix exists; differences of NumPy and torch from the protocol are strict xfails with reasons | done |
| W2 | **Fix the defects of W1** in NumPy and torch: dtype arguments are Qewton dtypes; default dtypes Float32/Int64; unsupported dtypes and devices raise; NumPy semantics of the listed ops; `shuffle` returns its result; `build_tensor` copies; derivatives keep the dtype and give zeros for linear fields; `interpolate`; a deterministic order of independent nodes (R11). | R1, R7, R14, D12 | no known defect left for NumPy and torch | done |
| W2a | **Backend chosen in one place**: a backend context (and the tracer) gives nodes created without a backend their backend; node constructors default to it instead of `DEFAULT_DL_BACKEND`. | R4, Q2 | a model, its data and a traced function built inside one context use one backend; the model matrix builds every model so | done |
| W3 | **Backend-neutral code outside `backends`**: tensor methods (`.detach`, `.item`, `.device`, `.dtype`, …) and library calls through the backend; logging without `torch.utils.tensorboard`. | R9, R12, Q6 | T8 green | done |
| W4 | **Node traits** `traceable`, `replayable`, `stateful` declared on node classes (samplers, Dropout, BatchNorm, …). | D5 | every node class has the right traits; a test lists the classes with non-default traits | done |
| W5 | **Steps as functions**: evaluating a list of steps on local values; `_execute` and `evaluate` use it; values of a run written back after it. | D2 | suite green, behaviour unchanged | done |
| W6 | **Derivatives over paths**: paths of derivative steps in the plan; derivative nodes with `mode` (`auto` from configs); operators once in `backends/grad.py` on `vjp`/`jvp`; torch reverse on values; checks at setup (u depends on x, replayable path); `GradientTracking` removed, `PINNPipeline` adapted. | R16, D3 | derivative matrix green for torch in every mode; examples unchanged in results | done |
| W7 | **Training**: parameter values bound for a run (`trainable_parameters.bound`); a run as function of the parameters returning losses by name; `do_optimization_step` per D4; optimizers and schedulers as mappings. | R2, R12, D4, D6 | optimizer matrix green for torch; trainer has no backend-specific code | done |
| W8 | **Regions and compilation**: the plan splits steps into compiled regions and eager steps; compiled runs cached per graph and shapes. | R5, D5, Q2 | a graph with a sampler, a model and a non-traceable node runs in regions (torch: eager, same results) | open |
| W9 | **JAX backend**: all protocols, compiled regions, optax. | R1–R5 | every matrix green or JAX's unsupported ops declared; T3 equal to torch | open |
| W10 | **TensorFlow backend** (rewritten): all protocols, `tf.function`, Keras optimizers. | R1–R5 | as W9 | open |
| W11 | **Coexistence and extras**: import order, GPU memory, precision setting (D8); portable random numbers (D11); `custom_vjp` and host callbacks for foreign tools (D10). | R10, R11, R14, R17 | T6 green; portable-mode test green; NumPy node with custom derivative trains equally in all backends | open |
| W12 | **Examples and benchmarks**: examples parametrized by backend (T4); benchmarks against native loops (T5). | R4, R5 | examples run in every backend; benchmark table in PLAN findings | open |
| W13 | **Docs**: SPEC, PLAN and TASKS folded into `backends/REQUIREMENTS.md`, `DECISIONS.md`, `README.md` (with the generated list of unsupported ops); working files deleted. | — | docs reviewed by the user | open |
