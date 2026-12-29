# Graphs Submodule

The `graphs` module provides the core infrastructure for building and executing Directed Acyclic Graphs (DAGs) in Qewton. It allows users to define modular computation pipelines where each operation is encapsulated as a `Node`.

## Key Components
- **`Graph`**: The main container that manages nodes, edges, and topological sorting (using Kahn's algorithm) for execution. It supports programmatic construction through the `tracker` context manager, to avoid large amounts of manual calls to `graph.connect()`.
- **`Node`**: The base class for all functional blocks. Nodes define input and output ports and can represent anything from simple math to entire subgraphs. While multiple edges can connect to a single output port, each input port can only have one incoming edge.
Data loaders and constraints are also implemented as nodes, allowing them to be integrated into the graph execution.
- **`Edge`**: Manages the data flow (data can be of any type) between ports, including support for connections to outside the local graph context (e.g., in a `GraphNode`) and skip connections.
- **`GraphNode`**: Enables hierarchical nesting by encapsulating an entire graph within a single node.
- **`TrackingObject`**: Allows users to write standard Python functions that are automatically converted into graph structures. Note: This does not yet support control flow constructs like loops or conditionals.
- **Pipelines**: Predefined graph templates for common tasks (e.g., PINN training) that can be easily customized and extended.

## Goals
1. **Modularity**: Break complex physics models into reusable, atomic components.
2. **Implicit Construction**: Allow users to build graphs using standard Python syntax and operators.
3. **Validation**: Ensure that connections between nodes are compatible before execution.
4. **Flexibility**: Support both simple sequential execution and complex, multi-input/multi-output DAGs. Can therefore cover arbitrary algorithms, e.g. for time-dependent problems, multi-physics coupling, or multi-task learning.
5. **Hierarchical Nesting**: Enable users to create subgraphs that can be reused as single nodes in larger graphs.
6. **Independence of Backend**: Does not only allow for the use of multiple deep learning frameworks, but also for non-deep learning computations, e.g. for data preprocessing or classical numerical methods.

## Usage
```python
from qewton.graphs import Graph

graph = Graph()
with graph.tracker():
    data = dataloader()       # returns a TrackingObject for its output port
    prediction = model(data)  # connects dataloader -> model in `graph`

graph.setup()  # builds all nodes and plans the run
graph.run()
result = graph.value_of(model.output_ports[0])
```

Nodes can also be connected explicitly with `graph.connect(from_, to_)`.

## Places

A node can be part of several graphs and occur at several places of one
graph; `node.copy()` gives another place sharing its weights. A graph
keeps the matched configuration and the value of every port per place:

```python
graph.config_of(port, within=(graph_node, ...))  # DataConfiguration
graph.value_of(port, within=(graph_node, ...))   # value of the last run
```

`within` names the GraphNodes leading to the port, from the outside in;
it is needed only for a node at several places.

## GraphNodes

A graph matches and runs the inner graph of a `GraphNode` in place. A model
whose input sizes are left open (e.g. `FCN(in_neurons=None, ...)`) has no
inner graph until it is set up in a graph that infers them; its `forward`
declares the ports. Called on its own, a GraphNode runs its inner graph in
its own mode (`set_mode`).

## Setup

Order: create nodes → connect (matches the configurations) →
`graph.setup()` (builds every node, matches again and plans the run) →
`graph.run()`. A node implements `build()` to create what it computes
with; `setup()` belongs to the library. Set the graph up again after
changing hyperparameters or setting up nodes by hand.

## Running

```python
from qewton.optim import EvaluationPhase

graph.seed(0)                            # random draws depend on seed, phase and step
graph.run(EvaluationPhase.VALIDATION)    # the next step of that phase
graph.run(compiled=True, keep=[port])    # traceable parts compiled; keeps only what is read later and `keep`
graph.run(constant=True)                 # every value kept without derivative graphs
```

A run evaluates the graph's plan, one flat list of steps (`graph.plan`);
runs of the same `step=` repeat one evaluation (same batch, same random
numbers). After a compiled run, `value_of` raises for a value the run did
not keep. Nodes declare what they allow and do in `properties`
(`NodeProperty`: `TRACEABLE`, `REPLAYABLE`, `STATEFUL`, `RANDOM`, ...),
in one mode in `properties_in(mode)`; a step that is not traceable runs
between the compiled parts. Values a run
changes (e.g. running statistics) are held by `StateNode`s and assigned
after the run. A `FusedGraphNode` runs as one fused step equal to its inner
graph; `fused = False` runs the inner graph so its values can be looked
at.

A graph placed over several ranks runs in every rank (one process per
device, started by `run_on_ranks` or a launcher); every rank gets the
results over all samples:

```python
graph.to(DataParallel([cuda(0), cuda(1)]))   # graph.to(cuda(0)): one rank
```

Its sources provide the rank's part of their samples (of unequal size
where the number of samples does not divide by the ranks), and reductions
over them combine across the ranks. Planning raises where a node would need
all samples (see `Splits`, and the config README, "What a node computes
along its axes"). Compiled, a reduction that combines across the ranks
runs apart from the compiled regions, its communication eagerly between
them; no compiled region communicates. After such a run, `value_of` of
a value that holds the rank's part of the samples gathers it whole from
every rank (every rank asks for it), e.g. for a plot.

### Nodes on different devices

`node.to(device)` places a single node. Where connected nodes compute on
different devices, the plan copies the value between them, once per device
however many nodes read it there; values, derivatives and gradients are those
of a run on one device. A node never placed computes where its inputs lie, one
without inputs on the CPU. So a
model trained on a GPU runs in a new graph with a new sampler on the CPU:

```python
graph = Graph()
graph.connect(GridSampler(domain, n_points=1000), model)   # the model is on cuda(0)
graph.setup()
print(*graph.transfers)                                    # the copied points: cpu → cuda:0
```

`graph.transfers` lists every value a run copies between nodes on different
devices or backends, with the ports that read it. A trainer logs the transfers
of its step once when it starts, as they cost time in every step.

`visualize(port, device=...)` computes on another device for the plot only;
afterwards every node is back where it was.

A graph is saved without its placements, so it loads on any machine. Written
on request, they are applied on request:

```python
save(graph, path, placements=True)
graph = load(path, placements=True)    # raises if a device is missing here
```

A run raises where placements leave it open where to compute: a node never
placed whose inputs lie on different devices (place it, or the whole graph),
or a value between a placement over several ranks and another one. `setup`
does not raise, as a graph may be placed afterwards. A profiler shows the
time of each transfer in a scope of its own (`Component.TRANSFER`), except the
copies to and from nodes in NumPy that a gradient can pass: they belong to the
scope of these nodes. JAX, which copies to the GPU in a thread of its own, may
show such a copy outside its scope.

### Nodes computing in NumPy

A solver, a simulator or any function of NumPy, SciPy or an FEM package is a
node of the NumPy backend. Its ports take and give arrays; it always computes
on the CPU. The edges between backends convert the values and are allowed on
purpose, with `convert=True`, as a conversion can cost time in every run;
without it the edge raises a `DataConfigMismatchError`:

```python
class Solve(CustomDerivative):
    """u = A⁻¹ f for each sample f."""

    def __init__(self, matrix):
        super().__init__(name="solve", backend=NumPyBackend)
        self.matrix = matrix

    def forward(self, f: np.ndarray) -> np.ndarray:
        return np.linalg.solve(self.matrix, f.T).T

    def vjp(self, f, u, cotangent):   # only to train through it
        return np.linalg.solve(self.matrix.T, cotangent.T).T

graph.connect(model, solve, convert=True)
graph.connect(solve, constraint.input_1, convert=True)
```

Nodes connected by calls take the flag from `Graph.tracker(convert=True)`, or
from `FromFunctionNode(..., convert=True)`.

`vjp` takes the inputs, the outputs and a cotangent for each output, and
returns a cotangent for each input. As a method it gives first derivatives,
which training on the output of the node needs. For higher ones, e.g. a
Laplacian through the node, `vjp` is a node with a `vjp` of its own
(`self.vjp = SolveAdjoint(...)`). A training that needs a derivative that is
missing raises before it starts.

The same inputs must give the same outputs: a backend may repeat or leave out
a call, and may call from a thread of its own. Nodes in NumPy that follow each
other exchange arrays, without copies between them. Inside a compiled function
(JAX, TensorFlow) the shape of an output is that of its data configuration, or
that of the first input if none is declared. A run over several ranks needs the
axes declared in `forward`, as for any node that keeps the samples apart.

Two deep learning backends can share a graph the same way, but no gradient
passes between them.

See [REQUIREMENTS.md](REQUIREMENTS.md) and [DECISIONS.md](DECISIONS.md).
