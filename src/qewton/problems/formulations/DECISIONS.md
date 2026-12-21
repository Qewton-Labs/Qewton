# Formulations: Design Decisions

### The formulation builds the physics, the user the method

Residuals follow from the equations, while models and samplers are modeling
choices: architecture, size, point counts, filters. The formulation therefore builds
residuals and checks models against a `Signature`, and leaves models, samplers and
training to the user. Wiring them into constraints and pipelines can be added on
top without changing the residuals.

### The lowering is a table outside the expressions

The expressions of `qewton.problems.equations` do not depend on graphs, so how a
node is computed on traced values cannot live in the node classes. It is a table
from expression classes and operators to registered lowering classes: a new
operator is one class, and a built-in entry is replaced by subclassing it. A node
that is not computed at points has an entry that raises with the reason, so the
table test covers every class and operator, and the refusal names what to do.

### A residual computes the constraint as written

The normal form of `qewton.problems.equations` expands operators, e.g. a Laplacian
into second derivatives, and sorts the terms. A residual computes lhs − rhs as
written instead, so it uses one Laplacian node where the equation has one.

### A residual is a function with a declared signature

`PINNConstraint` builds its ports from the parameters of a residual function and
their Variable annotations. `Residual` declares `__signature__` and
`__annotations__`, the Python protocol for a callable's signature, so
`PINNConstraint`, `FromFunctionNode` and `PINNPipeline` take it unchanged and no
source code is generated. A public constructor in `graphs` that takes the input
Variables explicitly would avoid the protocol, but changes the graph core; it is an
option once more than residuals need it.

Parameters are named after their Variables, because the ports are named after the
parameters and `PINNPipeline` matches them by name. So two inputs cannot share a
name, and two functions cannot share a Variable.

### Given functions are replaced only by expressions so far

A residual at points needs the value of a given function at every sampled point.
An expression has it; array data has values only at its own points, and a parameter
domain makes a parameter study. When a second kind of data is taken, the kinds
become a table like the lowerings.

### No base class for formulations yet

`PointwiseFormulation` is the only formulation. A base class comes with the second
one, the weak form, once it is known what they share.
