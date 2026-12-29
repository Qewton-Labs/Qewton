# Graphs: Design decisions

Grouped by the components of [REQUIREMENTS.md](REQUIREMENTS.md); each
heading names the requirements it serves.

## Places

### Configurations and values live in the graph, per place (PL1, PL3)

A node can take part in several graphs and at several places of one graph,
with different connections and sizes. The graph therefore keeps the
value of every port per place and a `Matching` (see `config`) with the
configuration of every port per place; ports and nodes hold neither. A node occurs twice in one graph through `node.copy()`,
which shares its weights.

### Ports hold the tensor of their node's backend, not a library's class

A port declares `TensorType` (or no dtype) for a tensor; the graph resolves
it by the node's backend when it matches (`Node.get_dtype`). No port
stores `torch.Tensor` because its node computes with torch, so a node
moved to another backend (`Node.to`) declares the new one without
touching its ports. A port declaring a library's class explicitly keeps
it, and a part moved alone fails to match its neighbors unless the edges
between them convert.

### Removing matches again from the declarations (SU1)

Merging cannot be undone. Removing or replacing a node or an edge matches
the graph again from the unchanged static configurations.

A connection that fails does the same: a merge may have bound sizes
before it found the contradiction, so every way of adding an edge
restores the nodes and edges from before and matches again. Otherwise the
failed connection would still constrain the graph without an edge, and a
later valid connection would fail naming a node that is not connected.
Like removing, this matches without the refinements of a setup; the next
`setup` matches anew.

### Inferred sizes follow the connections (SU1, PL3)

A size inferred from a connection is stored in its HyperParameter
(`HyperParameter.infer`). When a part of the graph is gone (an edge or node
removed or replaced, a connection that failed), that size may have lost
its source; kept, it would bind the node to a connection that no longer
exists, and the node could only be connected to that size again. Matching
again therefore first opens the inferred HyperParameters of the nodes not
built yet (`HyperParameter.reopen`) and infers them anew from the remaining
connections. A built node keeps them: its weights depend on them.

`setup` does not open them: nothing is gone, and a node used in several
graphs may have its size from another graph. Removing in one graph can
still open a size inferred in another one; that graph infers it again when
it is matched next.

### One incoming edge per input port

An input port accepts at most one edge, an output port any number. An
unconnected input port uses its default; a port without default is
required and checked by `Graph.validate()`.

### Edges from outside do not count towards the in-degree

Edges created by `connect_from_outside_of_graph` carry data that already
exists when the graph starts (e.g. inside a `GraphNode`). They are ignored
when sorting, so the receiving node can run first.

### Nodes are in the order they were created

`Graph.nodes` is a `NodeSet`, which iterates in the order of `node_id`, not
a `set`, which iterates in the order of the nodes' addresses and so
differently from run to run. What follows from the order is then the same
in every run, in every process of a training over ranks and after loading:
the trainable parameters (an optimizer that sums over all of them, such as
L-BFGS with its dot products, rounds differently in another order: two
equal trainings differed by 1e-5 to 5e-4), the states, the order of
initializing. The order is that of creating, not of `connect`: the same
nodes give the same order however the graph is put together, and every
loop over the nodes has it without sorting on its own. The trainer keeps
its nodes and constraints in `NodeSet`s too. A loaded node keeps its place,
as loading shifts every `node_id` by the same amount.

## GraphNodes

### Inner graphs run in place (GN1)

The steps of a GraphNode's inner graph are inserted at its place, in the
inner graph's order. Running a graph is one flat list of steps, so nesting
costs nothing per run.

### A model with open sizes stays unbuilt (GN2)

Its inner graph depends on sizes that only the connected data provides.
Inferring them from the tensors of a direct call would bypass matching
and could disagree with other places, so a direct call before it is built
raises.

## Plans and runs

### Steps as functions (RU1)

A `Step` (`plan.py`) is one evaluation of a node at its place: the node,
the places its inputs read and its outputs write. A `Plan` is the steps of
a graph in order, inner graphs of GraphNodes inserted at their places.
`plan.evaluate(given, mode)` runs the steps as a function of given values
and returns all values without storing anything; `plan.of(owners)` is the
plan of some nodes. The graph evaluates its plan and keeps the values of
the last run. One capability serves derivatives (a path replayed as a
function), compiled runs (a region as a function) and later control flow
(an inner graph as a function).

### Derivatives differentiate paths (RU2)

Planning turns every differential operator into a `DerivativeStep` with
its *path* (`Plan.between(x, u)`, the steps between the places of x and u)
and its resolved mode. Evaluating it gives f: x → u, a replay of the path
on the current values, which the backend differentiates (backends
DECISIONS); a derivative on the path of another one replays through its
own f (nested derivatives). Models need no gradient tracking of their own,
so graphs are built the same for PINNs. Checks when planning raise
`ValueError`: u depends on x; a mode that replays has only `REPLAYABLE`
nodes on its path; x is floating; a node that `DIFFERENTIATES_INPUTS`
itself uses a backend that differentiates values.

### Node properties and regions (RU3)

What a node declares about itself is one register, `Node.properties`, a
set of `NodeProperty`; each property knows how a GraphNode gets it from
its inner nodes (`TRACEABLE`, `REPLAYABLE`: every inner node; `STATEFUL`,
`DIFFERENTIATES_INPUTS`, `REVERSE_ONLY`, `RANDOM`, `MIXES_BATCH`: any).

`properties` holds in every mode: what a node allows, it allows in every
mode; what it does, it may do in some mode. `properties_in(mode)` gives
them in one mode (`properties` unless overridden); a node behaving by its
mode (batch normalization, unless fixed) overrides it, a GraphNode takes it from its
inner nodes in that mode. Whoever knows the mode of a run reads
`properties_in`, whoever does not (building the plan, `Vectorized`) reads
`properties`, the case of every mode. One register with a mode keeps a
node's self-description in one place instead of a method per question.

| Property | Meaning | Default |
|---|---|---|
| `TRACEABLE` | runs inside `jit`/`tf.function`: no Python decisions on values, no foreign library | yes |
| `REPLAYABLE` | may run again on the same inputs with the same result and no effect | yes |
| `STATEFUL` | changes state of its own; the state is an explicit input and output of the run | no |
| `DIFFERENTIATES_INPUTS` | differentiates its outputs with respect to its inputs itself | no |
| `REVERSE_ONLY` | derivatives through it run in reverse mode only (its own rule) | no |
| `RANDOM` | draws random numbers | no |
| `MIXES_BATCH` | mixes values along every position it declares as `BatchAxes`, against the axis convention (config N4) | no |

The plan groups its steps into *regions*: maximal runs of `TRACEABLE`
steps of one backend run as one function compiled by the backend; other
steps run one by one between them. Steps without inputs (parameters, data
nodes) run first and are inputs of the regions, never constants traced
into them, as their values change between runs. Regions are used in
compiled runs only (`run(compiled=True)`); a run reported node by node
runs step by step. A compiled region returns only the values read after it
and those kept (`keep`), so the compiler fuses the rest; `value_of` on a
value not kept raises instead of returning a stale one. Nodes keep no
values computed in a run (a node's cache would hold a traced value).

### Keys and steps of runs (RU4)

Nodes that draw (`RANDOM`) get a number from their place (the names of the
GraphNodes around them and their own) and run in
`keyed(fold_in(run key, number))`. The run of step n in a phase has the
key `fold_in(fold_in(key(seed), phase), n)`; the key is a value of the run
at a place of its own, so compiled regions read it as an input and replays
draw again what the run drew. The *step*, not the evaluation, is the unit
of repetition: all evaluations of an L-BFGS step (line search too) see
one batch and one key, and phases count apart, so validation shifts no
training keys. `graph.seed(seed)` sets the seed (else drawn at the first
run, on the host); seed and steps are saved with the graph.

### States are explicit (RU5)

Values a run changes are held by a `StateNode`, the counterpart of the
`ParameterNode`: a run, not the optimizer, sets a new value. A node that
changes a state declares which output carries the new value of which
input (`Updates("running_mean")` in the output's annotation); such a node
is `STATEFUL` and stays `REPLAYABLE`, since the state is an explicit input.
Each change has its own place; a later step reading the same StateNode
reads the latest. After a run the graph assigns each StateNode the value
of its last place; replays and failed runs change nothing. Training binds
the states like the parameters and passes them from one evaluation to the
next. Saving format 3: older files keep running statistics in
ParameterNodes; `BatchNorm.upgrade` moves them.

A node that updates a state from the data it sees in training stops when it
is fixed (`fix_node_state`): a fixed batch normalization normalizes with its
running statistics in every phase and gives no new ones, as a frozen layer in
Keras. The phase stays the one of the run; the node reads both, its state and
the phase, in `forward` and in `properties_in`, so a fixed one no longer
mixes the batch and runs divided over ranks. In PyTorch,
`requires_grad=False` leaves the statistics following the data; here that is
fixing only the nodes of the weight and bias. A graph plans again when a node
of it was fixed, since a compiled function holds how the node computed.

### GraphNodes that run as one step (RU6)

A `FusedGraphNode` computes what its inner graph computes with a fused
implementation (`fused_forward`, e.g. `FunctionalLinear` as one `addmm`).
The inner graph stays its decomposition: matched, shown and saved like
every GraphNode's, so saved models keep their structure; with `fused =
False` (after planning anew) the inner steps run in place and their values
can be looked at. A `Vectorized` node runs its inner graph on its own, per
member. `value_of` reads the value of a port inside a GraphNode that ran
as one step from its inner graph: there after an uncompiled run, None for
a fused one, and an error after a compiled run, whose traced values are
gone.

### Every value stays readable (RU7)

A frontend shows the values of all ports after a run, e.g. inner
activations after a validation. A run that needs no derivatives
(`run(constant=True)`, as the validation callbacks run) keeps every value
as a constant of its backend instead of dropping values: memory is freed
without losing any value.

### Runs over several ranks (RU9)

**Which dims are divided.** A placement over several devices
(`DataParallel`) divides the sample dims of the graph's sources: a source
names its sample axes (`DataNode.sample_axes`: a DataLoader its
`BatchAxes`, a sampler its point axes). A dim is the same dim wherever
matching put it into one group, bound to a hyperparameter or not: the
batch dim of a DataLoader and the point dim of a sampler are the same
objects from the source to the reductions of the losses, while the member
dim of a `Vectorized` ensemble stays a dim of its own. The kind of axes
would not do: members are `BatchAxes` too, PINN points `GeometryAxes`.
The placement is not part of the declarations (matching never changes
them, a split is chosen per run) but of the graph, set by `to()` as a
device is, and not saved (config V3). A device is the placement on one
rank (`world` 1).

**What a node does with a divided dim.** A node does not know what it
gets (an FCN gets a batch or points under its ellipsis), but it knows the
positions it declares, and matching puts every dim into one position of
every node. The position decides, read by the convention of config N4
(`Axes.elements_apart` of the declared class; `Splits`, `graphs/splits.py`):

| The divided dim at the node | Then |
|---|---|
| in a declared `GeometryAxes` or `FeatureAxes` (convolutions, FFT, pooling) | raises at planning |
| in a declared `BatchAxes` | independent, unless the node has `NodeProperty.MIXES_BATCH` in the mode of the run (batch normalization in training) |
| under an ellipsis, and at an output again (same group, or a broadcast of it) | independent |
| under an ellipsis and gone at the outputs | a `ReductionNode` with a `combination` (`Sum`, `Mean`) combines across the ranks (backends DECISIONS); anything else raises |
| the output's structure is open to matching | raises |

So no node declares anything for data parallelism except reductions (how
parts combine) and nodes mixing depending on their mode. Checked over the
library by halves against the whole (`test_matrix_axis_convention`). A node
that declares geometry axes but computes along them pointwise
(`SoftGating`, `ChannelMLP`) blocks dividing a grid: a property such as
`POINTWISE`, read through `properties_in`, is the counterpart of
`MIXES_BATCH` for spatial splits (backends R24). The same reading serves
derivatives with respect to inputs (a node coupling points can be told
apart), caching per sample and evaluating a grid in chunks.

**Combining in the plan.** A combining reduction's step combines its
outputs after it runs (`Combining`: its combination and the input and
axis whose size counts the rank's elements). Compiled by regions, it runs
apart from the regions, so no region communicates; a whole compiled
training step communicates inside (backends DECISIONS). Every run
(training, validation, evaluation) thereby gets the values of all data.

**Values.** After a run over ranks, `value_of` of a value holding the
rank's part gathers it whole on every rank (`Splits.axis_of` names the
axis; through the host, as parts may differ in size): every rank asks,
as every rank runs the same code. The values a training step leaves are
remembered with the splits of the step (`Graph.remember`).

### Control flow on graph level (RU8, future)

Nodes that choose between inner graphs (`Cond`) or repeat one (`Loop`,
`Scan`) will be one step whose inner graphs are evaluated as functions
under a backend primitive (torch Python `if`/`for`, JAX `lax.cond`/
`lax.scan`/`while_loop`, TF `tf.cond`/`tf.while_loop`). Matching merges the
outputs of all branches into one configuration and the carried outputs of
a body with its carried inputs; the tracker gets functions in the style of
`lax.cond`. Derivatives across a loop: reverse mode needs a fixed number
of iterations; a derivative inside a body with respect to a value outside
is a total derivative through the iterations (forward mode carries the
tangent). Decisions on Python values (hyperparameters, the iteration of
training) change the plan instead.

## Setup

### `setup` belongs to the library, nodes implement `build` (SU2)

`Node.setup` checks the state, requires known sizes and calls `build`,
which creates the algorithm (e.g. the network) separately from
`__init__`. A tuner makes a node unbuilt (`reset`) and sets it up again
without replacing it in its graph. Only `GraphAwareNode` and
`DataProcessingNode` receive the graph in `build(graph)`.

### `Graph.setup` matches anew (SU1)

Setting up nodes may change the graph: a `DataProcessingNode` runs it, and
nodes rebuild inner graphs. `Graph.setup` therefore matches and plans after
setting up all nodes. With open sizes it also matches before, so that they
are inferred before nodes are built. The inner graph of a GraphNode is set
up without a plan (`setup(plan=False)`): a graph containing the GraphNode
matches it in place, so a plan of its own is made only when it runs on its
own.

## Visualization

### Reference data in `Graph.visualize` is matched by Variable
Reference data must be described by a Variable equal to the one of the
visualized port (name, dim and children, see `config/DECISIONS.md`). The
model is evaluated at the reference's own points, so no interpolation is
needed for the comparison.

## Devices

### Nodes record their placement
`Node.to` records where the node computes (`Node.placement`, not saved; None
for a node never placed, which follows its inputs): a device, or a
`DataParallel` placement over several ranks. All else follows from it and is
not stored again: the device in this process (`Node.device`), the part of the
samples a source provides, and whether a run of a graph divides anything
(`Graph.splits_in`). So a graph placed node by node runs like one placed as a
whole. A node without inputs computes on its device (a data loader, a
sampler), and `setup()` creates parameters on it when `to()` was called
before. A GraphNode places the nodes of a graph it sets up like itself. The
inner graph of a GraphNode that runs as part of its node divides nothing
itself: it gets the rank's part as input.

A graph has no device of its own: its nodes may lie on several (e.g. a solver
on the CPU next to a model on a GPU). `Graph.visualize` without `device` runs
every node where it is; with an explicit `device` it moves the nodes and, so
far, leaves them there.

### The plan copies values between devices
Where the two ends of an edge compute on different devices, planning inserts
a `Transfer` (`graphs/transfers.py`), a step without a node, listed in
`Plan.transfers`. Nodes know nothing of it. Transfers as nodes, put in by
hand, would burden every plot of a trained model with a new sampler; copies
made inside the backends (as TensorFlow does silently) would hide a cost
paid in every step.

- One copy per value and device, shared by all that read it there. A
  derivative is taken with respect to the copy if all of u depends on x
  through it, so it is computed where the model computes; else with respect to
  x itself, through the transfer, so no part of it is lost.
- What cannot be decided is an error of the run, not of planning: `setup`
  plans a graph before a trainer places it.
- A new value of a state goes back to the device of its StateNode, whose
  placement says where the value lies.
- A compiled region computes on one device and ends at transfers. In a
  training step, data and points on another device are copied ahead of the
  step on the host, so the step itself stays on one device. A whole
  compiled step over several devices is an error in JAX, as XLA compiles for
  one device (`OptimBackend.steps_over_devices`).
- A transfer names both ends, the port of the value and the ports that read the
  copy, so it can be drawn at its edges. Sizes and times are not computed
  for the list; a profiler measures them.
- The trainer logs the transfers of its step as a warning, since Python
  shows no lower level by default and a copy in every step should not go
  unnoticed.
- When nodes are placed elsewhere, only the plan is made anew
  (`moving.placings`); the matching holds no devices and stays.

### A change of backend is a transfer the edge allows

Where the backends of the two ends differ, the same `Transfer` converts the value,
in one step with a copy between devices. It is not automatic as a change of
device is: the dtype is part of what is matched, so a graph moved only in part
stays an error, and a conversion (a synchronization with the host for NumPy)
is a cost to choose. So the edge says it (`Edge.convert`). A node that converts
would be a second mechanism for the same thing.

No gradient passes between two deep learning backends: rarely sensible, and
not worth the machinery. A training that needs one is refused before it
starts (`Plan.undifferentiable`).

### Nodes in NumPy are called from the backend around them

A node of the NumPy backend is a node like any other; all that is special is
in the plan. It is on the CPU whatever the placement of the graph.

- **One function per group.** Consecutive such steps are put together
  (`HostSteps`) and run as one function of the deep learning backend their inputs
  come from, with one derivative rule: the rules of the nodes in reverse
  (`HostProgram`). Values between them stay arrays, also in the backward pass.
  A step that reads nothing of a deep learning backend, draws random numbers
  or updates states runs on its own, and no gradient passes it.
- **Inside compiled functions** where the backend declares that it compiles
  calls of the host (`compiles_host_calls`: JAX, TensorFlow), so a training
  step stays one program; elsewhere the compiled region ends there. The plan
  names no backend.
- **One name for the rule**, `vjp`, a method or a node. Backends cannot
  differentiate NumPy code, so a method gives first derivatives; a node has a
  rule itself. Both are called alike, with single values, since a port describes
  one value.
- **The last runs are kept** (`HostProgram.KEPT_RUNS`), so the backward pass
  does not solve again what the forward pass did; inputs are compared by
  value, as a backend may call from another thread or repeat a call.
- Sizes of a run (a smaller last batch) come from its inputs, not from the
  matching.
