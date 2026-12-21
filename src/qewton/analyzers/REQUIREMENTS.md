# Analyzers: Requirements

What `qewton.analyzers` must achieve: a user sees where the time and memory
of a computation go, down to the nodes of the graph, and where the device
waits. Computations are trainings, evaluations of trained models and
classical methods (solvers, any callable), so that methods can be compared
with each other on speed and accuracy. The same measurement serves the
backend benchmarks (backends REQUIREMENTS R5) and the tuner.
[README.md](README.md) describes the views and quantities,
[DECISIONS.md](DECISIONS.md) why the analyzer is built as it is.

## Scenarios

| ID | Scenario |
|---|---|
| S1 | A user's training is slower than expected. They analyze a few steps and see which component costs the time: data, nodes, constraints, derivatives, optimizer, callbacks, compiling, or waiting. |
| S2 | A user sees a typical step as a timeline: what runs on the host, what on the device, and where the device idles. Steps that deviate (first step, logging step, phase change, smaller last batch) appear as their own variants. |
| S3 | A user runs out of device memory and sees the peak and what it consists of: parameters, optimizer state, values kept for the backward pass, data. |
| S4 | A user evaluates a trained model over a range of batch sizes and sees time, throughput and peak memory over the batch size: how much batching gains and where the device is full. |
| S5 | A user compares methods for one task, e.g. a DL surrogate against the fastest classical solver: time and memory per evaluation next to the accuracy, to see whether the surrogate pays off or which direction to pursue. |
| S6 | A tuning run records time and memory of each trial next to its losses, so that the tuning results weigh accuracy against speed. |
| S7 | A developer compares two analyses: Qewton against a native loop, two backends, before and after a change. |
| S8 | Graphs with nodes outside deep learning (an FEM solver, a NumPy node) and optimizers outside deep learning (L-BFGS, Gauss-Newton) are analyzed like any other. |
| S9 | Measurements from different machines are told apart: each states the hardware and settings it ran on. |

## Principles

| ID | Principle |
|---|---|
| P1 | Measuring is explicit: the user switches it on; it changes no results. |
| P2 | One analyzer for all backends and all kinds of computation; backend-specific measuring lives only in `qewton.backends`. Nodes, optimizers and trainers need no code for it. |
| P3 | The analysis describes the real run: a compiled step stays compiled. Where a finer view needs another mode of execution, the analysis says so. |
| P4 | Results like the `TuningAnalyzer`: a result object with methods for statistics (tables) and plots (Qewton figures). |

## Requirements

Status: done, partial (with the gap named), open.

| ID | Requirement | Acceptance | Tests | Status |
|---|---|---|---|---|
| R1 | Trainings (per step) and functions (per call: an evaluation of a graph, a classical method, a native loop) are measured the same way. | One report format for both. | T2, T6 | done |
| R2 | Totals per training phase or evaluation: wall time per step or call (median, spread, outliers), host time, compile time and the steps it falls in, throughput; device busy and idle time from a detail run (R9). | Report in every backend, eager and compiled. | T2 | done |
| R3 | Breakdown per component: data loading and sampling, run inputs, forward per node, constraints, derivatives, optimizer update, callbacks and logging, synchronization. Each share is host or device time. | Shares of a graph with known costs are in the expected order and add up to the step time within 5 %. | T1, T2 | done |
| R4 | Inside a compiled step, device time is attributed to the nodes that caused it. Work the compiler merged across nodes is reported as shared, with the nodes involved. | Compiled report of the T1 graph attributes the dominant node correctly in every backend. | T1 | done |
| R5 | Timeline of a typical step: lanes for host and device, intervals per component, device idle gaps marked. Steps are grouped into variants by their sequence of components; each variant shows its frequency and typical timeline. | A host-side node shows the idle gap at that node; a logging callback every n steps forms its own variant. | T4 | done |
| R6 | Peak device memory per training phase and per evaluation, measured on the real (compiled) run. Its split into parameters, optimizer state, data and working memory, and per node, comes from an eager detail run and is marked as such. | A node that allocates a known size raises the eager peak by that size within 10 %; compiled peaks equal the backend's own statistics. | T5 | done |
| R7 | Sweeps: an evaluation or callable over a grid of values, a training over a grid of hyperparameter values (batch size, number of points, width, learning rate, ...); time and peak memory over them are tables and plots (a line per value of a second one, sliders for further ones, a heatmap over two, divided by a swept value on request). A combination that runs out of memory is reported and the sweep goes on. | Sweep of an MLP evaluation over batch sizes and of a training over batch size and width in every backend. | T7 | done |
| R8 | Comparison of methods: several reports of the same task side by side, each with an accuracy against a reference given by the user (e.g. the error of a surrogate and of a coarse solver against a fine solution); tables and a time–accuracy plot with the Pareto front. Also differences per component between two reports (Qewton and native, two backends, before and after). | A surrogate and a NumPy solver of one task compared; Qewton and native PINN compared per component. | T6 | done |
| R9 | Two levels: a summary that can stay on during a training (at most 2 % slower, or at most 25 µs per step where that is larger), and a detail run over a few steps or calls that may cost more and states the distortion it causes. | Overhead benchmark of the summary level on the T5 cases of the backends REQUIREMENTS. | T3 | done |
| R10 | Switched on by callbacks of a trainer or by an explicit analyze call that runs a training for a few steps, an evaluation or a callable and returns the analysis (detail, sweeps). One callback per quantity (training time per step, peak memory, evaluation time of a function after training, a traced window of steps), each writing its values into the trainer state like `ModelParameterSizeCallback`. Nothing is measured unless asked for. | The same measurement gives the same values as callback and in the analyze call; callbacks together do not distort each other's values. | T2 | done |
| R11 | Works with every trainer (graph, function), every optimizer including host loops (L-BFGS) and non-DL methods, and nodes that run outside the backend; such work appears as host time of its node. | Matrix of trainer × optimizer × node kind produces a complete report. | T2 | done |
| R12 | Tuning: the values of the callbacks (R10) are recorded per trial next to the losses and can be weighed with them in the `TuningAnalyzer` (Pareto front, combined score); they are not meant as objectives on their own. | A tuning run with a loss and a time objective; Pareto front of both. | T8 | done |
| R13 | Analyses are saved and loaded, filtered (phase, step range, variant, size) and exported as a trace file for external viewers (Chrome trace / Perfetto). | Save and load give the same tables; the trace opens in Perfetto. | T4, T6 | done |
| R14 | Every report records the hardware and settings it ran on: device and host model, driver and backend versions, dtype and precision switch, compilation, determinism. Comparing reports from different hardware warns. | Report of T2 lists them; comparing reports of two devices warns. | T6 | done |
| R15 | A training over several devices is measured per rank, communication as a component of its own; the reports of all ranks are merged with a column per rank and reach the process that started the ranks. Measuring adds nothing to the training's communication. | Reports with the rows of every rank after a training started by the trainer, in every backend; a trace with a process per rank. | `tests/test_optim/test_matrix_placed_training.py` | done; communication is attributed in torch's traces only, in the compiled steps of JAX and TF its kernels are not yet |

Later (not in scope now): suggestions of performance settings from an analysis (precision, compilation, batch size, dataset on the device); analysis across several devices; the full breakdown of classical methods with their own compilation or parallelism (an FEM solver on the GPU is measured as a callable, host and device totals only, until it comes as nodes).

## Tests

| ID | Test |
|---|---|
| T1 | Attribution: a graph with nodes of known, very different costs (a large matmul, a cheap elementwise node, a host node) × backend × eager/compiled; order of the shares and their sum. |
| T2 | Completeness matrix: computation (training, evaluation, callable) × backend × trainer (graph, function) × optimizer (Adam, L-BFGS) × compiled × switch-on path; every report has all parts of R2, R3, R6 or marks them not available. |
| T3 | Overhead benchmark (tests/benchmarks, not in the default run): summary level against no measurement. |
| T4 | Timeline: host-side node gives an idle gap; periodic callback forms a variant; trace export round trip. |
| T5 | Memory: allocation of known size per backend (eager); compiled peak against the backend's statistics. |
| T6 | Comparison: native against Qewton on the PINN and physics-informed DeepONet benchmark cases; surrogate against a NumPy solver with accuracies; save, load, compare. |
| T7 | Sweep over batch sizes per backend, including a size that runs out of memory. |
| T8 | Tuning with a loss and a time objective. |

Tests of a backend that is not installed are skipped.

## Measurements

T3, 2026-12-10 (`tests/benchmarks/analyzer_overhead.py`, median of 3):
the summary level costs 0.0–0.7 % on steps of 2 ms and more, 2.2–2.6 % on
the smallest (JAX deeponet 0.64 ms, JAX and TF pinn, TF deeponet), that is
10–25 µs per step, within R9's absolute bound. In use, the analyzer
explained the gaps of the backends' T5 cases per component (the step
number copied to the GPU in TF, `tf.function` matching its arguments, the
derivatives under XLA, TF's `einsum` with an ellipsis).
