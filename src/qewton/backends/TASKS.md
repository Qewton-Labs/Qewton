# Parallel runs: Tasks

Order of work for [SPEC.md](SPEC.md) by [PLAN.md](PLAN.md). Each step ends
green (normal suite plus the steps' tests) and asks the user before the
next one where a decision is open.

| ID | Step | Covers | Status |
|---|---|---|---|
| MW0 | Fixes needed first (PLAN MD12): deterministic parameter order (test: order equal across processes with different hash seeds); torch `GPUTooOldForTriton` handled as compiler failure; JAX local devices. | MR9 | done 2026-12-18: parameters and states in `node_id` order (trainer, graphs, GraphNodes; test across processes); `GPUTooOldForTriton` is a compiler failure; JAX `cuda(i)` = i-th local GPU (checked with 2 processes) |
| MW0b | Axis convention (config N4): locality test matrix over the library nodes (split along every batch and ellipsis position, halves equal whole; geometry splits detected as coupling); fix `Dot` (declares (N, 1), computes (N, N)); `relate` for `Slice` with indices and `Repeat`; `SoftGating` parameters declared so matching follows the product; `BatchNorm` says it mixes samples in training. | config N4, MD4 | done 2026-12-18: test matrix (tests/test_algorithms/test_matrix_axis_convention.py), `Dot` fixed, `relate` of `Slice` (indices, tensors only) and `Repeat`, broadcasting keeps the axes of the data against a per-channel weight (config N3, `SoftGating`), dtypes of parameterized generics, `NodeProperty.MIXES_BATCH` with `Node.properties_in(mode)` (graphs DECISIONS RU3) |
| MW1 | Backend part `parallel` in torch, JAX, TF, NumPy (one rank); starting workers from a controller and from launcher environments; clean stop; test infrastructure for 2 and 4 ranks on the CPU (MT1). Decide Q6, Q7. | MR7, MR10 (partly), MD1, MD2 | done 2026-12-18 on the CPU (`qewton/backends/parallel.py`: `ParallelBackend`, `start`, `run_on_ranks`; tests/test_backends/test_matrix_parallel.py); GPUs with NCCL checked 2026-12-19 (slow case of the matrix) |
| MW1b | Devices and run state not saved (`Transient`, config V3); a loaded object is on the CPU; torch values load on the CPU. | MS4, Q1 | done 2026-12-19 |
| MW2 | Placement of a graph: `to(DataParallel(...))` (Q1, Q2, Q8), splits resolved in the plan by matching groups; rules by the position a split dim lands in at every node (MD4), combine declarations of reductions, mode-dependent declaration of batch normalization; sources split (DataLoader in the step and on the host, samplers with rank keys); reductions combine (forward all ranks, derivative ×N to the local part, gradients averaged; Q5 spiked 2026-12-19); coupling nodes on split dims raise. Spike Q5 first. Graph runs on N ranks equal 1 rank. | MR3–MR6, MD3–MD5 | open |
| MW3 | Training: gradient reduction in `step_function` per backend (all `Compilation`s, L-BFGS), trainer `device=` with a placement, outside effects in the main process by the objects acting outside (MD7), equal host decisions, controller receives results; validation parallel (Q4). | MR1, MR8, MD6, MD7 | open |
| MW4 | `value_of` gathers split values; analyzers per rank with collectives (MD8); multi-GPU benchmark (MT4). | MR2, MR3, MR11 | open |
| MW5 | Failing ranks and timeouts (MT3). | MR10 | open |
| MW6 | Docs folded into backends, graphs, optim, data REQUIREMENTS/DECISIONS/README; working files deleted. | — | open |

Later, separate work items: checkpoint and resume (MR12), parted data sets
(MR13), ZeRO/FSDP, spatial splits and FEM coupling (MR14, with the FEM
work on `numerical-methods-plan`).
