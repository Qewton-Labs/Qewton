# qewton.equations: architecture

Scope: PDE problems as a typed, immutable graph; their analysis (signatures,
structure, classification); and their compilation to weak forms. Which method fits a
task is decided by `qewton.problems.fingerprint` from the results of the analysis. The
coupling to FEM backends and the computation graph is planned in
[backend_coupling_plan.md](backend_coupling_plan.md); open redesigns are in
[redesign_candidates.md](redesign_candidates.md).

---

## 1. Design principles

1. **The model and the task are separate.** `Problem` holds only mathematics, no
   roles. `Task` gives roles (unknown, fixed, varying) and data to functions and sets,
   so one problem serves forward solves, parameter sweeps, inverse problems and
   learning.
2. **A signature is not a role.** A function's inputs are always declared on the
   symbol (`inputs=None` is a constant); its output shape is declared or inferred.
   Batch axes come from the task. Nothing about inputs is inferred from usage.
3. **Three layers.** Geometry (coordinates, sets), expressions (symbols, operators)
   and constraints, with the edges *uses*, *defined on*, *holds on*, *subset of*,
   *boundary of*.
4. **Nodes are immutable; results live in the context.** Nodes are frozen and
   hashable. Analysis results are cached on `AnalysisContext`, so one model can be
   analysed under many tasks without being changed.
5. **Operators live in a registry.** One `Apply` node plus `OPS`; an operator's
   semantics (arity, derivative order, linearity, shape rules, shape inference) live
   in its `Operator` class (`Gradient`, `Sum`, ...). Code writes `OPS.grad(u, x)` and
   `expr.op is OPS.lap`.
6. **Explicit over clever.** Evaluation on a lower-dimensional set is an explicit
   `Restrict` (trace or time slice). Normalisation rewrites conventions (e.g. "in Ω"
   for a transient problem) explicitly and reports what it changed.
7. **Extension points are registered classes** (`qewton.config.Registered`): defining a
   subclass registers it; a subclass of a registered class replaces it.

---

## 2. Package layout

Every package's `__init__.py` re-exports the public names of its modules, and
`qewton.equations` combines them, so notebooks use `import qewton.equations as eq`.
Layers import only downwards: geometry → expr → model → analysis → compile → printing.

```
qewton/equations/
    ├── geometry/
    │   ├── coordinates.py       # check_coordinate: a coordinate is a config Variable with an integer dim; TimeVariable, value_shape
    │   ├── sets.py              # SetNode hierarchy; each set answers the structural queries about itself
    │   ├── declarations.py      # Partition, Periodic
    │   └── geometry_sets.py     # domain, boundary_parts, subdomains, marker_partitions
    ├── expr/
    │   ├── base.py              # Expr: structure, shape, free_coordinates, linearity, signed_terms, transform, derivative orders
    │   ├── derivatives.py       # Differentiation, DerivativeOrders: the derivative paths of each occurrence
    │   ├── leaves.py            # FunctionSymbol, Coord, Const, Normal, Tangent
    │   ├── wrappers.py          # Restrict, Integral, Shift, Index
    │   ├── apply.py             # Apply: an operator of the registry applied to its arguments
    │   ├── ops.py               # Operator classes and the registry OPS
    │   ├── shapes.py            # ShapeError, AxisError, Solver
    │   ├── linearity.py         # Linearity, OpLinearity
    │   ├── monomials.py         # expand: a sum of monomials, to compare terms however they are written
    │   └── api.py               # grad, div, curl, lap, d, dt, dot, inner, cross, sym, tangential, sin, ...
    ├── model/
    │   ├── constraints.py       # Relation, Constraint, Eq/Le/Ge/Complementary
    │   ├── problem.py           # Problem; checks the axes of each constraint
    │   ├── shapes.py            # infer_shapes: shapes of undeclared outputs
    │   ├── roles.py             # Role, TaskKind, TaskError
    │   ├── task.py              # Task, LearnedMapping; geometry_of: the discrete geometry of a set
    │   ├── checks.py            # DataChecker: keys, geometries and data against the problem
    │   ├── builder.py           # TaskBuilder: a task from roles and data
    │   ├── data.py              # FunctionData(value, on, noisy, config)
    │   ├── values.py            # DataValue: the kinds of value of FunctionData, and their checks
    │   ├── ranges.py            # Range: where the values of a varying function lie
    │   ├── samples.py           # Samples (stacked, list, lazy, files): data of any backend, read one sample at a time
    │   ├── axes.py              # SampleAxes: which axis of a sample holds what, from a DataConfiguration
    │   ├── batches.py           # BatchMatcher, Instances: the batch axes of data, shared or as products
    │   ├── points.py            # PointLayout: the points of the discrete geometry of a set
    │   ├── readings.py          # SampleReading: configured, in input order, placed at a set's points
    │   ├── readers.py           # SampleReader: sample shapes into a SampleLayout
    │   ├── layout.py            # SampleLayout: one value, a grid or points per sample; positions, tensors
    │   └── learning.py          # learn: a task from inputs and outputs
    ├── analysis/
    │   ├── context.py           # AnalysisContext: wires the passes, each result computed once; report()
    │   ├── prepare/             # validation, normalization, signatures
    │   ├── structure/           # split, linearity, decoupled axes, batch placement, batch axes, batching, coupling graph
    │   ├── classification/      # rows, pairing, traces, spaces, condition kinds, needs and counts, Classification
    │   ├── layouts.py           # how the samples of each function are laid out
    │   ├── training.py          # TrainingMode per unknown
    │   └── problem_overview.py  # overview(problem): coordinates, sets, functions
    ├── compile/
    │   ├── forms.py             # Measure, FormTerm, Residual, WeakProblem
    │   ├── by_parts.py          # integration-by-parts rules per operator
    │   ├── boundary.py          # boundary terms: essential, natural, Robin, periodic
    │   └── compiler.py          # weak_form(task)
    ├── printing/                # text.py (pretty), diagram.py (coupling diagram)
    ├── diagnostics.py           # Diagnostic, Severity
    ├── scalars.py               # is_real, is_integer
    ├── fixtures.py              # canonical problems: Poisson, heat, delay, wave, advection, Stokes, obstacle, transmission, ...
    ├── tests/                   # golden tests per pass and catalogs of problems
    └── notebooks/
```

---

## 3. Model

**Coordinates and sets.** A coordinate is a config `Variable`. The time coordinate
is a `TimeVariable` (one-dimensional, "t" by default), which the problem finds among
its coordinates; a problem has at most one, and a time-like coordinate that is not
the evolution direction (space-time formulations, the variable of a memory integral)
is a plain `Variable`. The task creates parameter axes `p_<name>`; every other
coordinate is spatial. `Coord(x, i)` is the coordinate
function. Sets: `Domain`, `Boundary`, `Part`, `Product`, `Slice`, `Interface`;
`Partition` and `Periodic` are declarations. A time slice is always a factor of a
`Product` (Ω × {0}). Each set class answers the structural queries about itself
(`is_subset_of`, `containing_boundary`, `factor_along`, `describe`, ...) in
`geometry/sets.py`. ∂(Ω × I) stays a
boundary of the product.

**Sets from geometries.** `domain(geometry)` makes the `Domain` (a product geometry
the product of its factors' domains) and keeps the geometry out of equality.
`boundary_parts(Omega)` and `subdomains(Omega)` make `Part`s from mesh markers;
`Part.resolved_marker_id()` binds a part written by hand. The markers themselves
come from the mesh geometries in `qewton.geometries`. A problem using marker parts gets
their `Partition` when the markers cover the whole; a declared partition comes first.

**Expressions.** `FunctionSymbol(variable, inputs)` is compared by identity; every
other node structurally. `==` is never overloaded; constraints are built with `Eq`,
`Le`, `Ge`, `Complementary`. Shapes are checked eagerly where known, the rest by
inference. Axes are checked eagerly: a derivative or shift along a coordinate the
operand does not depend on is an `AxisError`. `Integral`, `Shift` (delays, periodic
conditions) and global constraints (`on=None`) are supported; delays need history on
an interval, not a slice.

**Problem.** Constraints, partitions, periodic declarations and interfaces; its
`time` is the `TimeVariable` in use, or None. A constraint may only use the coordinates of its set; the exception is
time, which normalisation lifts.

**Task.** `problem.task(unknown=..., fixed=..., varying=...)` or `learn(inputs,
outputs, ...)`. Data of any function is one `FunctionData(value, on, noisy, config)` in
`Task.data`, given with the task or later with `task.set_data`; its meaning follows
the role (fixed: one value, varying: one per instance, unknown: observations). The
discrete geometries given to sets are in `Task.geometries` (`Task.geometry_of`). A varying function gets a batch axis; varying
functions whose DataConfigurations start with the same `BatchAxes` object share
one, and data of an unknown varies along every axis it depends on, one entry per
combination (`model/batches.py`). A varying set (listed without a geometry) makes the
sets derived from it vary too. `DataChecker` checks
data when it is given and raises `TaskError`; mistakes in roles raise `TaskError` as
well. `Task.kind` (`TaskKind`) names what is asked: forward solve, parameter sweep,
inverse problem, learned mapping.

**Learning from data.** `learn` builds an ordinary task: the inputs vary on one shared
sample axis, the outputs are observed unknowns, and `Task.mapping` records the
mapping. A task from `problem.task` whose unknowns have one sample per instance of
its varying functions (`Task.observed_per_instance`) is a learned mapping as well. Without a problem it is a `Problem` of functions only. `Samples` is the only
code that reads data, through the computing backends; the analysis reads shapes and
sizes only, so data larger than memory works. Status and open points:
[learning_from_data.md](learning_from_data.md).

---

## 4. Analysis

```python
ctx = AnalysisContext(task)   # validate → normalize → infer → structure → classify, on demand
print(ctx.report())
```

Each pass is a plain function of its inputs (`build_<result>`); passes never call each
other. `AnalysisContext` is the one place that wires them: one `cached_property` per
result, so each is computed once and only when read. It analyses a snapshot of the
task. `ctx.diagnostics` merges the findings of all checks, errors first; `ctx.ok` is
false if any is an error. The report prints Task, Signatures, Normalized, Data,
Batching, Classification and Diagnostics.

**Validate** (`prepare/validation.py`): partitions, periodic offsets, delays with
history, restrictions, shape conflicts (errors), defaulted shapes (warnings), geometry
names and marker coverage.

**Normalize** (`prepare/normalization.py`): every constraint to `lhs − rhs REL 0`
(complementarities are kept), `lap` to `div ∘ grad`, and time lifting: a constraint
whose sides vary in time but whose set has no time holds on S × I. `Normalized.origin`
keeps the constraints as written.

**Signatures and shapes** (`prepare/signatures.py`, `model/shapes.py`): one
`Signature` per function with its declared inputs, batch axis, inherited batch axes,
shape and the sets it is evaluated on. Undeclared shapes flow backwards through
invertible operators; what stays open defaults to scalar with a warning.

**Structure** (`structure/`):
- derivative orders per function and constraint, from the expressions themselves
  (`Expr.derivative_orders`): the order of an occurrence is the sum of the orders on
  its path, ∂²u/∂x∂y of spatial order 2; a shift adds nothing;
- the operator/source split and linearity of every term (`ctx.splits`, `ctx.nonlinear`);
- batch placement: where each varying function enters and whether affinely (a symbol
  without spatial inputs can be pulled out of `div`, `grad`, `lap`);
- inherited batch axes: a varying axis reaches the unknown each constraint it occurs
  in determines, then the unknowns that depend on that one;
- batching: one `BatchEntry` per parameter axis with its `BatchMode`;
- the scalar coupling graph: maximum matching, unmatched rows and columns, strongly
  connected blocks in dependency order (a structural check, not well-posedness);
- decoupled axes: coordinates without derivative, integral or shift coupling.

**Classification** (`classification/`), typed findings each with its reason:
- *PDE type* per bulk equation from time order t and space order s: t = 0 elliptic;
  t = 1 parabolic, or hyperbolic for s = 1; t = 2, s = 2 hyperbolic; dispersive for
  t = 2 with s ≥ 4 and t = 1 with odd s ≥ 3; s = 0 algebraic or ODE. Signs are not
  checked. A block takes the dominant type, or saddle point when a multiplier is
  missing from enough equations.
- *Traces and the principal unknown*: a trace has an order and a kind (full, normal,
  tangential); a condition is about the unknown with the highest-order trace.
- *Condition kinds* (`kinds.py`) from the space of the principal unknown: for Hᵏ the
  traces of order < k are essential, for H(div) the normal trace, for H(curl) the
  tangential one. A condition's `TraceCharacter` is essential, natural or mixed; with
  the region it holds on it gives the kind: Dirichlet, Neumann, Robin, interface value
  or flux, periodic, initial or global.
- *Counts* (`needs.py`, `counts.py`) per unknown and boundary part, interface and time
  order; mismatches are
  warnings, never errors. Transport only gets a note that inflow data is needed.
- *Constants*: an unknown that is only differentiated and never fixed gets a note.
- *Function spaces* (`FunctionSpace`: `Sobolev(k)`, `HDiv`, `HCurl`): a first guess
  from the strong form (grad H¹, div H(div), curl H(curl), none L², higher orders Hʲ,
  dual mixed form for first-order systems); H¹ for an unknown without a guess
  (`Classification.space`).

**Data** (`layouts.py`, `training.py`): the sample shape of each function read as one
value, a grid or points per sample, in the order of its inputs or as its
`DataConfiguration` says (`model/axes.py`), and matched against the points of the
discrete geometries of the configuration or of its set. Its batch axes are matched
with the task's (`BatchMatcher`) and checked against the inherited batch axes: an
unknown's observations vary along each axis it depends on, and the values along it
are given. A `TrainingMode` per unknown (physics informed, data driven, hybrid).

---

## 5. Weak form

`weak_form(task) -> WeakProblem` (`compile/`):
- *Pairing* (`classification/pairing.py`): a weighted assignment (Hungarian method) of
  equations to unknowns; an evolution equation beats the others, then higher spatial
  order. Stokes pairs momentum with u through the inf-sup choice, not the matching.
- *Integration by parts* (`by_parts.py`): one rule per operator (div, grad, d, curl),
  applied until every unknown is within the order of its space. Each rule says which
  trace of the test function its boundary integral needs.
- *Boundary terms* (`boundary.py`), per part of the boundary (`PartTreatment`):
  periodic parts cancel; a piece is dropped where essential conditions make the
  needed test trace vanish; the rest is written as `TestedMonomial`s (`FullFlux`, or
  `TangentialFlux` on slip walls) and matched (`ConditionMatch`, `MonomialRatio`)
  against natural and Robin conditions, with coefficients inside or outside the
  derivative. Unmatched pieces stay with a warning; a natural condition that states
  no boundary term is reported; inequalities are never used as equalities.
- What happens to each constraint is the table `Treatment` in `compiler.py`:
  essential, periodic, initial and global constraints stay next to the form; time is
  semi-discrete (∂ₜu gives the mass term).
- Not compiled yet, reported as errors: inequalities, interface conditions, equations
  in time only, equations on a product of separate spatial domains (X × Y with x and
  y separate coordinates). Not done: the energy functional, a symmetry check, mixed
  and DG formulations.
- The forms are `Printable`; `printing/text.py` writes their text.

---

## 6. Milestones

| # | Content | State |
|---|---|---|
| M1 | geometry, expressions, constraints, printer | done |
| M2 | task, validate, normalize, infer, signatures | done |
| M3 | structure: orders, split, linearity, batch placement, coupling, batch axes | done |
| M4 | classification | done |
| M5 | batched reporting | done |
| M6 | method choice with reasons | moved to `qewton.problems.fingerprint` |
| M7 | parametrized domains (reference maps, pull-back) | open |
| M8 | weak form | done |
| M9 | export to FEM backends | open, see backend_coupling_plan.md |
| M10 | samplers and PINN / Deep Ritz losses | open |
| M11 | the problem as graph tensors for a GNN | open |

**M10.** Every `SetNode` gets a sampler (mesh or rejection sampling, tagged facets,
product sampling, slices); the network inputs are the declared inputs plus the
parameter axes. Each constraint becomes a mean squared residual with a weight;
inequalities a penalty or complementarity residual (min, Fischer–Burmeister);
variational losses from the `WeakProblem`; essential conditions as a loss or a hard
constraint u = g̃ + φ·N.

**M11.** A heterogeneous graph of the normalised problem: node types (axis, set,
symbol, const, coord, normal, apply, restrict, constraint), op ids from the registry
(versioned), roles, shapes, PDE types and condition kinds as features, argument
indices on edges. Tensorise after normalisation, keep shared subexpressions shared;
numeric data and geometry go through their own encoders, not into the graph.

---

## 7. Open questions

- Several varying functions (settled): data whose configurations start with the
  same `BatchAxes` object shares one axis, others form a product
  (`model/batches.py`); observations at chosen combinations are still open.
- Sign and definiteness for "elliptic": check symbolically or only flag?
- Closure: an explicit set node or implicit in the subset queries?
- When to offer a mixed formulation (flux in H(div)) or DG (transport)?
- Component indexing: `Index` exists, but the coupling graph does not use it, so a
  vector equation connects to every component of each unknown. Exact edges need a
  per-operator rule; index sets and symbolic sums only if needed.
- Affine versus linear for a constraint with a source.
- A function coupled to a varying one is not marked varying in its role, only through
  its inherited batch axes.
- Deferred: symbolic periods, distributed and state-dependent delays, partition
  coverage of subdomains with equations.
- For M11: unknown operators without retraining, and the encoder of data functions.

---

## 8. Conventions

- All nodes are frozen dataclasses; `FunctionSymbol` is compared by identity.
- Never overload `==` on `Expr`; use `Eq()`.
- Passes never mutate nodes; results are cached on `AnalysisContext`.
- Findings are typed records; each carries its reason (`why`) and the constraints it
  was read from.
- Enums or literals instead of strings for kinds, modes and names.
- Every pass gets golden tests against the canonical fixtures.
