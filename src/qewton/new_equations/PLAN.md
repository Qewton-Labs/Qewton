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
| data layer | 3394 | **replace** by ~500 lines: sample sources (array, list, lazy, files) read for shapes only; layout checks are `DataConfiguration` merges |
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
`derivative_orders()`, `expanded()`, text (each node prints itself by precedence).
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
B = BatchAxes(None)                          # one batch axis, shared by identity
Data(values, batch=B, on=Omega)              # canonical layout [B, points of Omega, f]
Data(values, config=DataConfiguration(B, FeatureAxes(f), GeometryAxes(mesh)))
Data(Samples.from_files(paths, load), batch=B)
Data(0.1)                                    # a constant
Data(sin(pi * x[0]) * sin(pi * x[1]))        # an analytic form in f's inputs
Data(Interval(mu, 0.1, 1.0), batch=B)        # drawn per instance from a domain
Data(Rectangle(v, ...), batch=B)             # a vector parameter from a square
```

- The function knows its expected layout: `[*batch axes, one GeometryAxes per input
  coordinate (the set's discrete geometry, else open), FeatureAxes(output)]`, scalars
  with a trailing axis of 1. Checking merges the given config with it axis by axis,
  matched by role (so permuted configs work), then binds the sample shapes to the
  dims (`DataConfiguration.bind_shape` in `qewton.config`). Mismatches raise at task
  construction.
- Kinds of data are classes, each checking itself: `ArrayData` over a `Samples`
  source (stacked tensor, list, lazy sequence, one file per sample; read for shapes
  only), `ConstantData`, `ExpressionData` (only the function's inputs and other given
  functions, which pass on their batch axes: `a * sin(pi x)` with a batched `a`),
  `DomainData` (a `qewton.geometries` geometry over the function's output variable,
  sampled per instance; constant functions only).
- `noisy=True` marks measurement noise.

### 3.6 Task (`task.py`)

`problem.task(unknowns=[u], given={f: ..., nu: ...}, observed={u: Data(...)})`. Every
function is listed (else `ValueError`); given data may be missing (reported). Batch
axes are the distinct `BatchAxes` objects of the given data; an unknown varies along
those of the functions it depends on, and its observations must carry exactly them.

### 3.7 Analysis (`analysis/`)

`Analysis` is a registered class family; `Report(task)` computes each result on
first access (`report[Linearity]`) and prints all. A new analysis is a new class.

| Analysis | Result |
|---|---|
| `Normalization` | normalized constraints with their origin |
| `Linearity` | per constraint and system: none / linear / affine / nonlinear; operator and source terms |
| `DerivativeOrders` | highest space and time order per unknown; nonlocal terms |
| `Batching` | batch axes, owners, sizes; where each batched function enters (constraint, region, operator or source, affine or not); which unknowns vary along it |
| `Coverage` | per unknown: an equation on every subdomain, a condition on every boundary part (if differentiated in space), an initial condition (if differentiated in time); what is missing |
| `Determination` | from the equations: matching of bulk equations to unknowns (state variables first) plus coverage, giving the unknowns the equations leave open; then from the data: whether observations close them |
| `TaskKind` | **direction** FORWARD / INVERSE / DATA_DRIVEN and **batching** SINGLE / PARAMETER_STUDY / OPERATOR_LEARNING, each with its reason |
| `PdeType` (for the fingerprint) | elliptic / parabolic / hyperbolic / ... per bulk equation |

## 4. Steps (tests in `new_equations/tests`, black and pylint clean)

1. Sets, declarations, geometry wrapper.
2. Expressions, operators, text.
3. Constraints and Problem.
4. Normalization.
5. `DataConfiguration.bind_shape`, sample sources, Data kinds, Task.
6. Analysis framework, `Linearity`, `DerivativeOrders`.
7. `Batching`, with the dependencies of each unknown on the functions through the
   equations.
8. `Coverage`, `Determination`, `TaskKind`.
9. `PdeType`.
10. Test catalog (Poisson, heat, Stokes, transmission, obstacle, delay, periodic,
    parameter study, operator learning, coefficient and initial-value
    identification, data only), `README.md`, `DECISIONS.md`.

Later: `new_fingerprint`; the weak form as its own package; random fields as
parameters; a geometry per instance.
