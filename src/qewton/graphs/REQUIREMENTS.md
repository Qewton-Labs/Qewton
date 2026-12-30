# Graphs: Requirements

What graphs must achieve for matching and running (Part 1) and the
requirements on each component (Part 2). [README.md](README.md) and
[DECISIONS.md](DECISIONS.md) follow the same components. Merging of
configurations is in [config/REQUIREMENTS.md](../config/REQUIREMENTS.md).

# Part 1: General requirements

## Scenarios

| ID | Scenario |
|---|---|
| S1 | PINN: one model is used in several pipelines (PDE, boundary, initial condition) with different samplers and batch sizes; the weights are shared. One sampler can feed several pipelines. |
| S2 | Weight sharing in one graph: a model evaluated at several places, e.g. called twice in a tracked function. |
| S3 | A GraphNode whose inner graph depends on sizes inferred from the connected data, e.g. a DeepONet. |
| S4 | Inspect the configurations inside nested graphs, e.g. with `graph.diagram`. |

## Requirements

| ID | Requirement | Scenarios |
|---|---|---|
| G1 | A node can be used in several graphs and at several places of one graph. | S1, S2 |
| G2 | Deeply nested GraphNodes are the normal case; running them adds no cost from ports or nesting. | all |
| G3 | Building grows linearly with the size of a graph and the depth of nesting. | all |

# Part 2: Architecture

A *place* is a node at a path of GraphNodes within a graph. A graph keeps
the matched configuration and the value of every port per place; nodes
keep only what is shared by all places (weights, hyperparameters).

Status: done, partial (with the gap named), open.

## Places (`graphs.py`)

| ID | Requirement | From | Status |
|---|---|---|---|
| PL1 | Configurations and values are kept per place; what a node declares open (e.g. features without a Variable) becomes concrete per place. Weights and other state of a node are shared by all its places. | G1 | done |
| PL2 | A GraphNode in several graphs is matched with each of them; the configurations inside it can be inspected per place. | G1, S4 | done |
| PL3 | Matching derives no state of a node. | G1 | partial: `Slice.relate` keeps the slice of its place (`slice_config`) |

## GraphNodes (`control_nodes/graph_node.py`)

| ID | Requirement | From | Status |
|---|---|---|---|
| GN1 | A graph matches and runs the inner graphs of its GraphNodes in place; running is one flat list of steps. | G2 | done |
| GN2 | A GraphNode with sizes still open has no inner graph until it is built; called on its own before, it raises a clear error. | S3 | done |

## Plans and runs (`plan.py`, `graphs.py`)

| ID | Requirement | From | Status |
|---|---|---|---|
| RU1 | A graph runs as one list of steps (its plan), which can be evaluated as a function of given values without storing anything; derivatives, compiled runs and control flow build on it. | G2 | done |
| RU2 | A derivative with respect to inputs differentiates the path of steps between them, in a mode of its operator; a path that cannot be replayed or a u that does not depend on x is found when planning. | G2 | done |
| RU3 | A compiled run compiles each maximal part of traceable steps of one backend as one function; the rest runs step by step. It keeps the values it is asked for and says so when another one is read. | G2 | done |
| RU4 | Random draws depend on a key of the run (seed, phase, step) and the place of the node, not on the draws before them: replays and compiled runs draw the same numbers, adding a node changes no other node's numbers. Runs of the same step repeat one evaluation. | G1 | done |
| RU5 | Values a run changes (running statistics) are explicit inputs and outputs of the run, assigned after it; replays change nothing. | G2 | done |
| RU6 | A GraphNode may run as one step (a fused implementation, a vectorized run); the values inside it stay readable where its inner graph ran. | G2 | done |
| RU7 | After a run, every value is readable (`value_of`), also after a run whose values hold no derivative graph (validation, `constant`). | S4 | done |
| RU8 | Control flow on graph level (`Cond`, `Loop`) fits the plan: inner graphs evaluated as functions under the backend's primitive. | G2 | open |
| RU9 | A graph runs placed over several ranks (`to(DataParallel(...))`): its sources provide their part of the samples, reductions over them combine across the ranks (sum; mean weighted by the sizes of the parts), with the derivatives of the whole data; a node that would need all samples raises at planning, naming node and port. After the run, `value_of` gives a divided value whole on every rank. Losses and values equal those of one rank. | G2 | done; `Max`, `Min` and `Std` do not combine yet (raise); a parallel batch normalization (statistics of all ranks) is open, without it a divided batch raises in training |
| RU10 | Nodes of a graph may compute on different devices: the values between them are copied visibly in the plan, with the results of one device; placements that leave open where a node computes raise when run. Transfers are listed (`Graph.transfers`), logged when a training starts, and measured by the profiler. | G2 | done; training needs its parameters on one device, and no value passes between a placement over several ranks and another one (backends DECISIONS, "Model parallel training") |
| RU11 | Nodes of a graph may compute in different backends: an edge converts where it says so, else it is an error. Nodes in NumPy are trained through by rules of their own, to any order, and run inside compiled steps where the backend allows it. No gradient passes between two deep learning backends. | G2 | done; FEM packages (FEniCSx) and libraries bound to one thread (PETSc, MPI) not tried |
| RU12 | Later: independent branches of a graph run at the same time, e.g. on different devices. The steps of a plan say what they read, so nothing in the graph or its nodes changes for it. | G2 | open |

## Setup (`nodes.py`, `graphs.py`)

| ID | Requirement | From | Status |
|---|---|---|---|
| SU1 | Removing or replacing nodes and edges, a connection that fails, and inner graphs rebuilt by `build`, leave consistent configurations and a valid order; sizes inferred from connections that are gone are open again. | G1 | done |
| SU2 | Node authors implement `build`; `setup` belongs to the library and builds a node only once its sizes are known. | S3 | done |
| SU3 | The number of merges grows linearly with the length of a chain and with the depth of nesting. | G3 | done |
