# new_equations: Design Decisions

## Package

### A rewrite of `qewton.equations`, reduced to input, data and analysis
`qewton.equations` grew to 14.7k lines around features only a few callers used.
The rewrite keeps the ideas that carry the three goals (sets around
`qewton.geometries`, the expression nodes and operators, `Problem` and `Task`,
normalization, batching) and drops the rest:

- shape inference with its hooks: output dimensions are declared, and a shape that
  does not fit raises `ShapeError` when the expression is built;
- `TaskBuilder`, `LearnedMapping`, problem signatures, the coupling graph and the
  diagram printer: the roles of `Task` and the analyses say the same more simply;
- the classification module: what the fingerprint needs returns as
  `PdeTypeAnalysis`;
- the weak form: it becomes a package of its own, and function spaces belong to it.

### The coupling to `qewton.data` is a layer of its own
Datasets, loaders and point samplers depend on the graph and on backends. The
package describes problems and their data for the shapes only and never imports
them, so it can be analysed and fingerprinted without either. Train, validation
and test splits are no part of a task either: a split by ratio cuts instances in
the coupling layer, and a separate test set is a second task over the same
problem and roles.

## Geometry

### Time is explicit in every set
A constraint holds on a set, and its sides may vary only with the coordinates of
that set. Writing time into every set (`Omega * I`, `Boundary(Omega) * I`,
`Omega * Slice(t, 0)`) makes bulk equations, boundary and initial conditions
distinguishable from the set alone and lets the coordinates be checked when the
constraint is built. A constraint without a set holds globally.

### Geometries and marker ids stay out of equality
Two sets are equal by their structure and names. The discrete geometry a set
carries only says where values sit; it does not change which set it is.

## Expressions

### One `Apply` node, operators as registered instances
Every operator application is `Apply(op, operands, along)`. The operator classes
state arity, order, linearity, result shape, expansion and notation, and the
nodes read them instead of each operator having a node class of its own.
Operators are instances called directly (`grad(u, x)`), so there are no helper
functions to keep in step with them. Division is a power of -1.

### Functions are equal by identity, with a declared dimension
A `FunctionSymbol` is the function, not its name: two functions named `u` stay
different. Its dimension is declared, which makes the shapes of expressions
known at construction.

### Derivatives record their scalar directions
A `Differentiation` keeps the coordinates and the scalar leaves it acts along, so
`∂_{x_1}` and `∂_{x_2}` are told apart. The PDE type needs this to see whether
second derivatives form a Laplacian in one set of directions.

## Problem

### Normalization reads what each node declares
`NormalConstraint` writes a constraint as `Σ cᵢ·tᵢ = 0`, `≤ 0` or a canonical
complementarity. It needs no rule per node class: composites expand, linear and
multilinear nodes distribute, commutative ones order their operands, all from the
traits of the nodes. Coefficients are kept to 12 digits so that equal problems
written differently compare equal despite rounding. Each `Relation` forms its own
normal form (leading coefficient 1, an inequality as `≤` scaled positively).

### `Problem` is the mathematics, `Task` the roles and data
One problem serves many tasks (forward, inverse, a test set), so the roles are
not part of it. Every function is listed once in a task, as unknown or given;
`None` marks data that comes later, so a task can be analysed before its data
exists.

### Observations and references are different roles
Observations are data a solution has to fit and count for determination;
references only evaluate a solution. A forward problem with an exact solution
thus stays forward.

### Checks run when the task is built
An analysis with `checks = True` raises when the task is built, not at training.
The batch axes of observations and references are checked this way, with an
error that names the data having the axes and the fix, as two `BatchAxes(None)`
where one shared object was meant.

## Data

### Kinds of data are explicit classes
`ArrayData`, `ExpressionData` and `DomainData` each check themselves against their
function, so a new kind is a new class. A constant is an expression; a parameter
domain is a `DomainData` and always needs batch axes, since it stands for one
value per instance.

### Samples are read for their shapes only
The package checks layouts, not values: `Samples` know the shapes of stacked
arrays, lists, lazily computed samples and files without loading numpy arrays or
backend tensors. Lazy samples are probed at 16 samples.

### Layouts are `DataConfiguration` readings matched by role
Every way to read an array is a `DataConfiguration`, and exactly one must fit the
shapes. Axes are matched by role, never by position: a `BatchAxes` by identity, a
`GeometryAxes` by its coordinates, the `FeatureAxes` as the components. Data of a
heat equation may come as `[B, x, t, u]` or `[B, t, x, u]`; without a
configuration the order of the inputs is assumed, and `Layout.order_assumed`
records that another order would fit as well instead of silently choosing.

### A task binds its own copy of each `BatchAxes`
Binding the number of instances changes a `BatchAxes`. The task works on copies,
so the objects given by the user stay unchanged and can be reused for another
task with other data.

## Analysis

### Registered analysis classes and a lazy report
Each analysis is a class registered in `Analysis`; `Report` computes one when it
is first asked for and refuses cycles. This replaces the `AnalysisContext` of
`qewton.equations`, one class with a method per result that grew with every new
question: here an analysis states what it uses by asking the report, a new
analysis is a new class, and a subclass replaces the analysis it extends.

### Matching decides which equation determines which unknown
Counting equations and unknowns cannot tell which unknown is open. A matching per
component, highest derivative order first, finds it: `div v = 0` leaves `v` partly
open, and Stokes is one block of `v` and `p`. Equations on different sets of one
unknown, such as on two subdomains, each match on their own set. An unknown that
no equation determines, such as an unknown coefficient or initial value, depends on
nothing through the constraints: it is found from observations, and shared by all
instances unless its own data varies. An unknown in no constraint depends on every
given function: learning it from data alone is operator learning over all inputs.

### Batching follows the dependencies
A given function varies along the batch axes of its data; an unknown varies along
those of everything it depends on, an open unknown also along those of its own
observations and reference. The batch kind then follows from what the varying
unknowns vary with: constants give a parameter study, functions of coordinates
operator learning.

### Coverage rules are registered `Requirement` classes
Each rule checks one kind of constraint and yields its `Gap`s, so a new rule is a
new class. A boundary condition is required only for spatial order ≥ 2: for first
order equations, the inflow boundary depends on the sign of the velocity, which is
not known symbolically. An undivided boundary is covered by any boundary
condition along its coordinates, since its parts are not declared.

### Task kind by precedence
Underdetermined comes before data driven, which comes before inverse and forward:
a task with any undetermined unknown cannot be solved as anything else, and one
without a determining equation is data driven whatever its observations.

### PDE type from the principal part, without guessing
The type is read from the time order, the spatial order and the sign of the
spatial part, which is definite only for powers of a Laplacian in one set of
directions. The symmetry is decided only by the parity of the orders of a linear,
local, single-unknown equation. Anything else is "other type" or "symmetry
unknown": the fingerprint gets no wrong label.
