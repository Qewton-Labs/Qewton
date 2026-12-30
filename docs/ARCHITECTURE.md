# Architecture

A map of Qewton in ten minutes. Sections 1–6 describe the code as it is;
section 7 what is planned, section 8 what is open. Details are in the linked
documents.

## 1. What Qewton is

Qewton builds, trains and examines models for scientific computing
(physics-informed learning, operator learning, data-driven models) as graphs
of nodes. A graph is written once and computes with PyTorch, TensorFlow or
JAX, and on the host with NumPy. Every value in it is described by its axes,
so connections are checked while building.

## 2. The main path

```mermaid
flowchart TD
    N["Nodes: data, model, constraints"] -->|connect| G[Graph]
    G -->|setup| M["Matching: axes and sizes of every value"]
    M --> P["Plan: the steps in order"]
    P -->|run| B["Backend: PyTorch, TensorFlow, JAX, NumPy"]
    T["Trainer: phases, optimizer, callbacks"] -->|training step| P
    U[Tuner] -->|trials| T
```

1. **Nodes** are connected to a **graph**, by `connect` or by calling them.
2. `Graph.setup` **matches** the declared data configurations: unknown sizes
   are inferred, contradictions raise.
3. The graph makes its **plan**: the inner graphs of `GraphNode`s are
   inserted, so the plan is one list of elementary steps. It also decides how
   derivatives are computed and which steps are compiled together.
4. A **run** evaluates the plan with the backend of each node.
5. A **trainer** evaluates graphs repeatedly and updates their parameters; a
   **tuner** starts trainings with different hyperparameters.

## 3. Core concepts

| Concept | Answers | Class | More |
|---|---|---|---|
| Variable | what a value means | `Variable` | [config](../src/qewton/config/README.md) |
| Axes | what a dimension runs over: samples, points, features | `BatchAxes`, `GeometryAxes`, `FeatureAxes` | [config](../src/qewton/config/README.md) |
| Geometry | where points lie | `Geometry`, `DiscreteGeometry` | [geometries](../src/qewton/geometries/README.md) |
| Data configuration | the axes and dtype of a value | `DataConfiguration` | [config](../src/qewton/config/README.md) |
| Node | one operation, with input and output ports | `Node` | [graphs](../src/qewton/graphs/README.md) |
| Graph | how nodes are connected; as one node: `GraphNode` | `Graph`, `GraphNode` | [graphs](../src/qewton/graphs/README.md) |
| Place | a node at its position in a graph; a shared node has several | `(path, node)` | [graphs](../src/qewton/graphs/README.md#places) |
| Plan | the steps and what was decided about them | `Plan`, `Step`, `Region` | [graphs](../src/qewton/graphs/DECISIONS.md) |
| Constraint | a loss or a metric | `Constraint` | [constraints](../src/qewton/constraints/README.md) |
| Backend | which library computes, in parts such as `math`, `grad`, `optim` | `ComputingBackend`, `DeepLearningBackend` | [backends](../src/qewton/backends/README.md) |
| Device | where a node computes (`Node.placement`); `DataParallel`: on several, one process each | `Device`, `DataParallel` | [backends](../src/qewton/backends/README.md#several-devices) |

## 4. Packages

| Package | Contains |
|---|---|
| `config` | Variables, axes, data configurations, matching, devices, saving |
| `backends` | the backend protocols and one implementation per library |
| `geometries` | domains, boundaries, grids and meshes |
| `graphs` | nodes, graphs, plan; pipelines (ready-made graphs) |
| `data` | data sets, loaders and point samplers |
| `algorithms` | building blocks and models |
| `constraints` | losses and metrics |
| `optim` | trainers, optimizers, hyperparameters, tuners |
| `visualization` | plots of data, geometries and graphs |
| `analyzers` | time and memory of runs |

At module level `config` imports no other package, `backends` only `config`,
and `geometries` only these two. `algorithms`, `constraints`, `data`, `graphs`,
`optim` and `visualization` import each other
([F21](ARCHITECTURE_FINDINGS.md)); a proposed order is in section 8.

## 5. Rules

The structure rests on seven rules. Where the code breaks one today, the
findings (F) are in
[ARCHITECTURE_FINDINGS](ARCHITECTURE_FINDINGS.md).

| | Rule | Broken by |
|---|---|---|
| R1 | A declaration never changes and belongs to one port. | F13, F15 |
| R2 | A node holds what all its places share, a place what differs between them, a run what it computes. | F6, F7, F12, F19 |
| R3 | What an axis runs over has an identity; equal content is equal. | F14, F16 |
| R4 | A node says along which axes it mixes values, and every analysis uses that. | F9 |
| R5 | Objects are told apart by where they are, not by their name. | F2, F3 |
| R6 | What is optimized is said in one place. | F1, F8, F22 |
| R7 | Packages import in one direction. | F21 |

How code is written: [CODE_DESIGN](CODE_DESIGN.md),
[CODE_DOCUMENTATION](CODE_DOCUMENTATION.md).

## 6. How to extend it

| New | What to write |
|---|---|
| Node | a subclass of `Node` with `forward`; its annotated signature gives the ports. Declare `properties` if it may not be compiled or repeated. See [Writing a node](../src/qewton/algorithms/README.md#writing-a-node). A plain function becomes a node with `FunctionWrappingNode`. |
| Model | a `GraphNode`, or a function run as one |
| Data | a `DataSet`; a source making its samples: a `DataNode`; other batches: a `DataLoader` with `epoch_batches`. See [data](../src/qewton/data/README.md#data-of-your-own) |
| Constraint | a subclass of `Constraint`, usually also a `GraphNode`; pass it to the trainer as an objective |
| Geometry | a subclass of `Geometry` with `_contains`, `_sample_random_uniform`, `_sample_grid`, `_create_mesh`, as far as they are needed; mark its tensors with `BackendData` |
| Backend | a `ComputingBackend` or `DeepLearningBackend` with its parts, listed in `KNOWN_BACKENDS`; what the library lacks is declared `Unsupported` |

## 7. Planned

Agreed, not built. What the structure has to allow: [USE_CASES](USE_CASES.md).

- Problem, formulation, discretization, method, implementation and backend
  become separate layers, with new packages `discretizations` and `numerics`.
- Meshes, operators and their maps are values on ports, for classical solvers
  and graph networks alike.
- Every method opens down to its steps, including its derivatives and what
  the plan decided. A frontend shows the same objects as the library.
- State between evaluations belongs to drivers (runner, trainer, tuner),
  never to nodes.
- Transfers between devices and, where an edge allows it, between backends
  exist (`Graph.transfers`). Parallel strategies beyond divided samples (layers
  on several GPUs, divided parameters or grids) use the same parts:
  [model parallel training](../src/qewton/backends/DECISIONS.md#model-parallel-training-and-later-stages-r24).

## 8. Open

Proposed, not decided:

| Question | Proposal |
|---|---|
| How do indices lead from one set of elements to another (edge to vertex, vertex to sample)? | a *map*: an integer array whose element type names its target axes |
| How do many parts travel together (a mesh, an operator)? | a *bundle* on one port; the plan hands its tensors to the backend |
| How much does an element count in a sum? | a *measure* of the geometry; reductions name what they reduce over |
| How far does a node mix values along an axis? | a *coupling* per axis: apart, along a map, whole |
| What does a phase optimize? | an *objective*: losses, parameters, direction |
| How do loops enter a graph? | loop nodes with an inner graph |
| Who runs graphs without optimizing? | a *runner* as the base of the trainer |
| What identifies the samples of a batch? | the source that drew them |
| Do solvers belong to nodes or to groups of nodes? | they are nodes |
| How do problems (`problems`, on a branch) reach training? | one chain from problem to graph, one way to read data |
| In which order do packages import? | config, backends, geometries, graphs, data, algorithms, constraints, pipelines and visualization, optim, analyzers |
| What does "placement" mean? `problems` (on a branch) has a class `Placement` for something else | where a node computes, as here; the other gets another name |

On devices: [several devices per rank](../src/qewton/backends/DECISIONS.md#model-parallel-training-and-later-stages-r24).
