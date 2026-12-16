# new_equations: plan

Status: agreed (2026-12-10), in implementation. Rewrite of `qewton.equations` into a
smaller package that does three things well; `new_fingerprint` follows as its own
package. Follows [CODE_DESIGN.md](../../../docs/CODE_DESIGN.md) and
[CODE_DOCUMENTATION.md](../../../docs/CODE_DOCUMENTATION.md). This file is replaced
by `README.md` / `DECISIONS.md` once the package stands.

## 1. Goals

1. **Input**: write a differential equation the way it reads on paper.
2. **Analysis**: one internal description for equal problems written differently
   (normalization); linear / affine / nonlinear; batched or not (parameter study,
   operator learning) and where the batched quantities enter; forward / inverse,
   from the equations and then the data; whether every subdomain (and boundary
   part, initial slice) carries an equation.
3. **Data**: every function can be linked to data (arrays, files, analytic
   expressions, parameter domains), checked through `DataConfiguration`, and handed
   to the fingerprint.

Kept: the link to `Variable`; sets as a thin wrapper around `qewton.geometries`;
the split into `Problem` (math) and `Task` (roles + data); every node and operator
(Shift, Periodic, Integral, Tangent, Complementary, ...) and the registry `OPS`;
normalization. The weak form moves to its own package later.

## 2. Review of `qewton.equations` (14.7k lines without tests)

| Area | Lines | Verdict |
|---|---:|---|
| geometry (sets, markers, partitions, periodic) | 925 | **keep, slim**: drop the queries only classification asks |
| expr core (nodes, operators, api) | 1904 | **keep, simplify**: `Apply(op, operands, along)`; no shape-inference hooks; each node and operator prints itself |
| shape inference (`model/shapes.py` + hooks) | 156 + hooks | **cut**: output dims are declared; a shape that does not fit raises `ShapeError` |
| monomials | 413 | **becomes the normalized form**, its rules read from operator traits |
| constraints, Problem, Task, roles, builder | 1009 | **rewrite** smaller: explicit roles, no `TaskBuilder`, no `LearnedMapping` |
| data layer | 3394 | **replace** by ~1.4k lines (with docstrings): sample sources (array, list, lazy, files) read for shapes only; layouts are `DataConfiguration` readings bound to the shapes |
| prepare (validation, normalization, signatures) | 670 | **normalization stays**; validation shrinks to shapes (at construction) and coverage (an analysis); signatures go |
| structure (split, batching, batch axes, coupling graph) | 820 | **keep the ideas** in two analyses; the coupling graph goes |
| classification | 2422 | **cut for now**; PDE type comes back as an analysis for the fingerprint |
| AnalysisContext, overview | 466 | **replace** by registered `Analysis` classes and a lazy `Report` |
| compile (weak form) | 1403 | **later**, own package |
| printing (text, diagram) | 764 | **slim**: printing on the classes; the diagram goes |
| diagnostics, scalars, fixtures | 391 | fixtures move into the tests |

## 3. Design

### 3.1 Sets (`geometry/`)

Coordinates are `qewton.config` variables, time a `TimeVariable`; a variable checks its
own values (`value_shape`, `value_of`). `SetNode` (frozen, hashable): `coordinates`,
`codim`, `factors`, `free_coordinates`, `is_subset_of`, `discrete_geometry` (the
discrete geometry values sit at), `__mul__`. `Domain(name, ambient | geometry)`,
`Boundary(of)`, `Part(name, of)`, `Interface(first, second)`, `Product(*factors)`,
`Slice(axis, value)`; declarations `Partition(whole, parts)` (or from mesh markers)
and `Periodic(first, second, axis, offset)`. Geometry and marker ids stay out of
equality.

### 3.2 Expressions (`expressions/`)

`Expr` with structure (`children`, `with_children`, `walk`, `transform`, `symbols`),
`shape` and `free_coordinates` computed at construction, `linearity(functions)`,
`derivative_orders()`, `nonlocal_coordinates(functions)` (from the trait
`couples_along` of `Integral`, `Mean` and `Shift`), `expanded()`, text (each node prints itself by precedence).
Leaves `FunctionSymbol(variable, inputs)` (identity equality, declared dim), `Coord`,
`Const`, `Normal`, `Tangent`; `Apply(op, operands, along)`; wrappers `Restrict`,
`Integral`, `Mean`, `Jump`, `Shift`, `Index`. `Operator` classes state arity, order,
linearity, `result_shape`, `expansion` and notation; the operators are instances
registered in `OPS` and called directly (`grad(u, x)`, `sym(A)`), so there are no
helper functions. Division is a power of -1. Algebraic traits for normalization come
with step 4.

### 3.3 Problem (`problem/`)

`Eq / Le / Ge / Complementary(lhs, rhs, on=set)`, or `.on(set)` later, build a
`Constraint`; the relations are members of `Relation`, called like operators. A
constraint without set holds globally, e.g. `Eq(Integral(p, Omega), 0)`. The sides
have one shape (a number fits any) and vary only with the coordinates of their set:
time is always explicit (`on=Omega * I`, boundary conditions `on=Gamma * I`, initial
values `on=Omega * Slice(t, 0)`). `Problem(constraints, partitions=(), periodic=(),
interfaces=(), functions=())` checks its entries, finds the one time coordinate and
adds the partitions of mesh markers.

### 3.4 Normalization (`problem/normalization.py`)

`NormalConstraint.of(c)` writes a constraint as `Σ cᵢ·tᵢ = 0` or `Σ cᵢ·tᵢ ≤ 0` (a
complementarity keeps its two sides, in canonical order). Restrictions to a set the
constraint holds on are dropped; both sides become a `TermSum` (`expressions/
terms.py`), read from what each node declares: composites expanded (`lap → div∘grad`,
`u**2 → u·u`), sums by their `summands`, products join factors (`multiplies`), a
node linear in its first child is applied term by term and scalar factors leave it
if constant along its `acts_along`, multilinear nodes distribute over both operands
(commutative ones order them); terms with equal factors added, zero ones dropped,
coefficients kept to 12 digits, terms ordered (derivative order, then terms with
functions, then more factors, then text). Each `Relation` class forms its normal
form: lhs − rhs with leading coefficient 1, an inequality turned into ≤ and scaled
positively. Equal normal forms compare equal; `origin` keeps the constraint as
written.

### 3.5 Data (`data/`)

```python
B = BatchAxes(None)                                   # shared by identity
ArrayData(values, batch=B, on=Omega * I)              # [B, points of x, times, u]
ArrayData(values, config=DataConfiguration(B, GeometryAxes(times), GeometryAxes(mesh),
                                           FeatureAxes(u.variable)))
ArrayData(Samples.from_files(paths, np.load), batch=B, noisy=True)
ExpressionData(a * sin(Coord(x, 0)))                  # inputs and given functions
DomainData(Interval(mu, 0.1, 1.0), batch=B)           # one value per instance
```

- Kinds of data are explicit classes, each checking itself against its function
  (`Data.check`); `Data.of` reads a plain value (an array as `ArrayData`, a number,
  nested numbers or an expression as `ExpressionData`). A constant is
  `ExpressionData`. `DomainData` is for constant functions, over their Variable, and
  needs batch axes.
- `Samples` (`samples.py`) read the values for their shapes only, without numpy or
  backends: `StackedSamples` (anything with a `shape`, or nested numbers),
  `ListSamples` (shapes may differ per sample), `LazySamples` (probed at 16 samples),
  `FileSamples` (a `load` given). The entries of a list, sequence or files are the
  samples, so such data starts with a batch axis.
- `Layout` (`layout.py`): the data is stored as batch axes, one block of positions per
  input coordinate not fixed by `on` (the points of the set's discrete geometry, else
  a list of points or a grid; or scattered points of all open coordinates together)
  and the components, always with axes of their own (`(1,)` for a scalar). Every
  reading is a `DataConfiguration`; exactly one must fit the shapes in rank and known
  sizes (else the error names the readings, a missing trailing axis, or the order the
  sizes fit), and it is bound with `DataConfiguration.bind_shape`. Without a
  configuration the positions follow the input order; `order_assumed` records when
  the sizes fit another order as well (as `[B, x, t, u]` and `[B, t, x, u]` with both
  open). A configuration is matched by role, never by position: a BatchAxes by
  identity, a GeometryAxes by the coordinates of its geometry (a placeholder only
  for data in one coordinate; a continuous geometry leaves its sizes open; it must
  agree with the set's discrete geometry), the FeatureAxes by the output.
- `Instances` (`instances.py`): data binds the task's copy of each BatchAxes, so the
  BatchAxes given stay unchanged; data on one BatchAxes must have as many instances
  (`DataConfigMismatchError` naming both).

### 3.6 Task (`problem/task.py`)

`problem.task(unknowns=[u], given={f: ..., nu: 0.1, g: None}, observed={u: ...},
reference={u: ...})`. Every function of the problem is listed once, as unknown or
given (else `ValueError`); `None` is data that comes later (`missing`). Observations
(which a solution has to fit) and references (which only evaluate a solution, such
as an exact solution) are of unknowns; an unknown may have both. Determination
counts observations, never references, so a forward problem with a reference
solution stays forward. Data is computed only from given functions, not in a cycle,
and varies along their batch axes (`batch_axes_of(data)`). `layouts` maps every
array data to its bound layout; an ArrayData belongs to one function. The task
holds its `report` and runs the analyses that check it when it is built
(`Analysis.checks`): the observations and the reference of an unknown vary along
exactly its batch axes (see `BatchingAnalysis`), else a `ValueError` names the data
that has the axes, e.g. two `BatchAxes(None)` where one shared object was meant.

Train / validation / test splits are not part of the task: a split by ratio cuts
instances (data on one BatchAxes together) in the coupling to `qewton.data`, and a
separate test set is a second task over the same problem and roles. The coupling to
`qewton.data` and the graphs (DataSet, DataLoader, PointSampler for collocation
points and parameter domains) is a layer of its own after this package; this
package never imports them.

### 3.7 Analysis (`analysis/`)

`Analysis` (`report.py`) is a registered class family; `Report(task)` computes each
result on first access (`task.report[LinearityAnalysis]`), refuses analyses that ask for
each other in a cycle, and prints every registered analysis in order of definition.
A new analysis is a new class; a subclass replaces the analysis it extends, so
`report[LinearityAnalysis]` returns the subclass.

| Analysis | Result |
|---|---|
| `NormalizationAnalysis` | normalized constraints with their origin |
| `KindAnalysis` | `ConstraintKind` per constraint from its set (bulk / boundary / initial / interface / global) and its relation (=, ≤, ⊥) |
| `LinearityAnalysis` | per constraint a `Split` into operator terms (with unknowns), source terms (without) and nonlinear terms; per constraint and system none / linear / affine / nonlinear; the given functions that are coefficients of the operator |
| `OrdersAnalysis` | per constraint and unknown the `DerivativeOrders`; per unknown merged over the bulk equations; the highest space and time order; the coordinates nonlocal terms of unknowns couple along (`Integral`, `Mean`, `Shift`; traces are local), and whether a bulk equation is nonlocal |
| `DependencyAnalysis` | matching of the bulk equations to the unknowns, component by component and the highest derivative order first (`div v = 0` leaves `v` partly open, Stokes is one block); per unknown the equations that determine it, the functions it depends on (through its equations, and through every condition or unmatched equation it occurs in), the open unknowns, and the blocks of unknowns that depend on each other in solving order |
| `BatchingAnalysis` | per batch axes the number of instances, the given functions varying along it with their `Placement` (source / operator, linear / operator, nonlinear / inequality / in no constraint, with the constraints), and the unknowns it reaches. A given function varies along the batch axes of its data, an unknown along those of what it depends on, an open unknown also along those of its own observations and reference (else it is shared by all instances). Checks the data of the unknowns when the task is built |
| `Coverage` | per unknown: an equation on every subdomain, a condition on every boundary part (if differentiated in space), an initial condition (if differentiated in time); what is missing |
| `Determination` | from the equations: the open unknowns of `DependencyAnalysis` plus coverage; then from the data: whether observations close them (references never count) |
| `TaskKind` | **direction** FORWARD / INVERSE / DATA_DRIVEN and **batching** SINGLE / PARAMETER_STUDY / OPERATOR_LEARNING, each with its reason |
| `PdeType` (for the fingerprint) | elliptic / parabolic / hyperbolic / ... per bulk equation; kind of nonlinearity (semilinear / quasilinear / fully nonlinear) and symmetry of the operator, each with "other" where the heuristic cannot tell |

Function spaces belong to the weak form, not to this package.

## 4. Steps (tests in `new_equations/tests`, black and pylint clean)

1. Sets, declarations, geometry wrapper.
2. Expressions, operators, text.
3. Constraints and Problem.
4. Normalization.
5. `DataConfiguration.bind_shape`, sample sources, Data kinds, Task.
6. `Analysis` and `Report`; `NormalizationAnalysis`, `KindAnalysis`,
   `LinearityAnalysis`, `OrdersAnalysis`.
7. `DependencyAnalysis` (matching, dependencies, blocks), `BatchingAnalysis` with
   the check of the batch axes when the task is built.
8. `Coverage`, `Determination`, `TaskKind`.
9. `PdeType`, with the kind of nonlinearity and the symmetry of the operator.
10. Test catalog (Poisson, heat, Stokes, transmission, obstacle, delay, periodic,
    parameter study, operator learning, coefficient and initial-value
    identification, data only), `README.md`, `DECISIONS.md`.

Later: `new_fingerprint`; the weak form as its own package; random fields as
parameters; a geometry per instance.
