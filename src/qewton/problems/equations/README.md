# Equations

Differential equations as they read on paper, the data of their functions, and
what can be told about a task from both. The package does three things:

1. **Input**: sets, expressions and constraints written like the mathematics,
   checked in shape and coordinates when they are built.
2. **Data**: every function can be linked to data (arrays, files, expressions,
   parameter domains), read through `DataConfiguration` and checked against the
   function.
3. **Analysis**: a report on the task: normal forms, linearity, derivative orders,
   dependencies, batching, coverage, determination, the kind of task and the type
   of each equation, as input for the fingerprint.

The weak form, function spaces and the coupling to `qewton.data` (datasets,
loaders, point samplers) are not part of this package.

## Layers

Each layer uses only the ones above it; `qewton.problems.equations` re-exports the
public names of all of them.

| Layer | Contents |
|---|---|
| `geometry` | sets constraints hold on: `Domain`, `Boundary`, `Part`, `Interface`, `Product` (`Omega * I`), `Slice` (`Slice(t, 0)`); declarations `Partition` and `Periodic`; `domain`, `boundary_parts` and `subdomains` from `qewton.geometries` and their markers |
| `expressions` | `FunctionSymbol`, `Coord`, `Const`, `Normal`, `Tangent`; operators called directly (`grad(u, x)`, `div`, `lap`, `d(u, t)`, `dot`, `sym`, ...), registered in `OPS`; wrappers `Restrict`, `Integral`, `Mean`, `Jump`, `Shift`, `Index`; `TermSum`, an expression as a sum of terms |
| `problem` | `Eq`, `Le`, `Ge`, `Complementary` build a `Constraint`; `Problem` holds the constraints and the declarations; `NormalConstraint` writes a constraint in one form however it is written; `Task` is a problem with roles and data |
| `data` | `ArrayData`, `ExpressionData`, `DomainData`; `Samples` (stacked, list, lazy, files) read for their shapes only; `Layout`, the bound `DataConfiguration` of array data; `Instances`, the batch axes of a task |
| `analysis` | `Analysis`, the registered family of analyses, and `Report`, which computes each once per task |

## Usage

### A problem

Coordinates are `qewton.config` variables; time is explicit in every set.

```python
x, t = Variable("x", dim=2), TimeVariable()
Omega, I = Domain("Omega", ambient=x), Domain("I", ambient=t)
u = FunctionSymbol(Variable("u", dim=1), x * t)       # u(x, t)
nu = FunctionSymbol(Variable("nu", dim=1), None)      # a constant
f = FunctionSymbol(Variable("f", dim=1), x)           # f(x)

heat = Problem(
    [
        Eq(d(u, t) - div(nu * grad(u, x), x), f, on=Omega * I),
        Eq(u, 0, on=Boundary(Omega) * I),
        Eq(u, sin(Coord(x, 0)), on=Omega * Slice(t, 0.0)),
    ]
)
```

A constraint without a set holds globally, e.g. `Eq(Integral(p, Omega), 0)`.
`Problem(..., partitions=, periodic=, interfaces=, functions=)` takes the
declarations about the sets and functions in no constraint; the partitions of
mesh markers are added by themselves.

### A task

Every function of the problem is an unknown or given. `None` is data that comes
later. Observations are data a solution has to fit; references only evaluate a
solution, as an exact solution does.

```python
B = BatchAxes(None)
study = heat.task(
    unknowns=[u],
    given={f: 1.0, nu: DomainData(Interval(nu.variable, 0.1, 1.0), batch=B)},
)
inverse = heat.task(
    unknowns=[u, nu],
    given={f: 1.0},
    observed={u: exp(-Coord(t, 0)) * sin(Coord(x, 0))},
)
```

Data of the same instances shares one `BatchAxes` object. Array data is read by
role, never by position:

```python
ArrayData(values, batch=B, on=Omega * I)                    # [B, points of x, times, u]
ArrayData(values, config=DataConfiguration(B, GeometryAxes(times),
                                           GeometryAxes(mesh), FeatureAxes(u.variable)))
ArrayData(Samples.from_files(paths, np.load), batch=B, noisy=True)
```

Without a configuration the positions follow the inputs of the function, and
`task.layouts[data].order_assumed` says whether the sizes fit another order as
well. Exactly one reading must fit the shapes, else a `ValueError` names the
readings.

### The report

`task.report` prints every analysis; `task.report[Analysis]` gives one result.

```text
>>> print(study.report)
normal forms
  1. nu·∇_x·∇_x u - ∂_t u + f = 0 on Omega × I
  2. u = 0 on ∂Omega × I
  3. u - sin(x_1) = 0 on Omega × {t = 0}
constraint kinds
  bulk: 1
  boundary: 2
  initial: 3
linearity
  1. affine
  2. linear
  3. affine
  system: affine
  coefficients: nu
derivative orders
  u: 1 in t, 2 in x
  local
dependencies
  u: equation 1; depends on nu, f
batching
  batch 1: instances open
    nu: operator, linear in 1
    reaches u
coverage
  complete
determination
  u: by its equations
task kind
  forward: the equations determine every unknown
  parameter study: u varies with nu
pde types
  1. parabolic, linear, symmetric
>>> print(inverse.report[TaskKindAnalysis])
inverse: nu is determined only with observations
single: no input of the unknowns varies
```

| Analysis | Result |
|---|---|
| `NormalizationAnalysis` | the constraints as `NormalConstraint`s with their origin |
| `KindAnalysis` | per constraint its `ConstraintKind` (bulk, boundary, initial, interface, global) and relation |
| `LinearityAnalysis` | per constraint a `Split` into operator, source and nonlinear terms; none / linear / affine / nonlinear per constraint and system; the coefficients of the operator |
| `OrdersAnalysis` | the `DerivativeOrders` of each unknown, the highest order in space and time, and the nonlocal terms |
| `DependencyAnalysis` | which bulk equations determine which unknown, what each unknown depends on, the open unknowns, and the blocks in solving order |
| `BatchingAnalysis` | per batch axes its instances, the given functions varying along it with their `Placement`, and the unknowns it reaches |
| `CoverageAnalysis` | the `Gap`s, constraints the unknowns lack, by the registered `Requirement`s |
| `DeterminationAnalysis` | per unknown `Determined`: by its equations, by observations, or not |
| `TaskKindAnalysis` | the `Direction` (forward, inverse, data driven, underdetermined) and the `BatchKind` (single, parameter study, operator learning) |
| `PdeTypeAnalysis` | per bulk equation its `PrincipalPart`, `PdeType`, `Nonlinearity` and `Symmetry` |

The analyses with `checks = True` run when the task is built: the observations and
the reference of an unknown must vary along exactly its batch axes, else a
`ValueError` names the data that has the axes.

## Extending

Each extension is a new class; nothing else changes.

- **Operator**: a subclass of `Operator` stating arity, order, linearity, result
  shape, expansion and notation; `name = OPS.register(MyOperator("name"))` makes
  the instance known, and calling it builds expressions.
- **Kind of data**: a subclass of `Data` that checks itself against its function.
- **Analysis**: a subclass of `Analysis` with a `title`; the report lists it in
  the order of registration. A subclass of an existing analysis replaces it, so
  `report[LinearityAnalysis]` returns the subclass.
- **Coverage rule**: a subclass of `Requirement` yielding its `Gap`s.

## Limits

- The PDE type is read from the principal part of each bulk equation alone: an
  equation that fits no type is "other type", and the symmetry of a nonlinear,
  nonlocal or coupled equation is "symmetry unknown", never guessed.
- A history on a time domain, as in a delay equation, does not count as initial
  data: such a task is reported as underdetermined (a strict xfail in the test
  catalog).
- One geometry for all instances; random fields are not parameters yet.

The tests are in `tests/test_problems/test_equations`; its `catalog.py` holds
complete tasks of common kinds with what their analyses find.

See [DECISIONS.md](DECISIONS.md) for design decisions.
