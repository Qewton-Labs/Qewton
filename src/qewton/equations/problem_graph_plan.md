# Problem graph: architecture plan

Status: draft. Scope: representing PDE problems as a typed graph and analysing their structure, as the basis for suggesting numerical methods.

---

## 1. Goals

- Represent PDE problems (PDEs, boundary conditions, initial conditions, inequalities) as a typed, immutable graph.
- Infer what users don't declare: function signatures (input axes, output shape) and the domains of data functions.
- Analyse the structure: derivative orders, equation type, boundary-condition kinds, coupling between unknowns, linearity, and where batched parameters enter.
- Suggest discretisation and solver strategies, each with a traceable rationale.
- Support many tasks on one model: forward solve, parametric batches, inverse problems, operator learning.
- Compile the strong form automatically into a weak formulation, and make it exportable (e.g., via a conversion function to UFL (FEniCS / Firedrake) or other software).
- Expose problems to neural networks in two ways: as a graph input (tensorisation) and as a training objective (PINN, variational and energy losses).

Non-goals for now: writing our own assembler or mesher (weak forms go to UFL instead), and symbolic simplification beyond what the analysis needs.

---

## 2. Design principles

1. **The model and the task are separate.** `Problem` contains only mathematics and no roles. `Task` assigns roles (unknown, fixed, varying) to symbols and sets.
2. **A signature is not a role.** A function's inputs are always declared on the symbol, and its output shape is declared or inferred. Whether it is unknown belongs to the task. "Constant" is a function with `inputs=None`, not a role. Batch axes are added by the task (`batch_axes`), so the signature itself is geometric; reports show both.
3. **Three layers with typed edges.** The layers are geometry (axes, sets), expressions (symbols, operators) and constraints. The edge types are: *uses*, *defined on*, *holds on*, *subset of*, *boundary of*.
4. **Nodes are immutable; analysis results live in side tables.** Nodes are frozen dataclasses, so they are hashable and can be shared. Passes write their results into an `AnalysisContext` keyed by node. That way the same model can be analysed under different tasks without being mutated.
5. **Operators live in a registry.** There is one `Apply` node plus an operator registry, not one node class per operator. An operator's semantics (arity, derivative order, linearity, shape rules) live in its `Operator`, one class per kind of operator (`Gradient`, `Sum`, ...); the registry `OPS` holds the instances, so code writes `OPS.grad(u, x)` and `expr.op is OPS.lap`.
6. **Explicit over clever.** Evaluation on a lower-dimensional set is an explicit `Restrict` node (spatial trace or time slice). Normalisation rewrites notational conventions (e.g. "in Ω" for a transient problem) explicitly and reports what it changed.

---

## 3. Package layout

M1–M6 import nothing numeric except `ContinuousGeometry`, used by `Domain` to couple a domain to its geometry. Meshes and everything else numeric stay out until M10. Reuse, if any, starts at M10.

**Backend coupling (decided at M8).** The equations stay independent of any solver. A backend protocol for FEM libraries (`FormBackend`: the operator names of the `OPS` registry mapped to backend functions, plus hooks for function spaces, measures, Dirichlet conditions, assembly and solving) lives in `qewton/backends`, and `equations` imports it from there. M8 builds the `WeakProblem` only; the protocol, a printing fake backend and the FEniCSx backend follow in M9.

**Sets from geometries (decided).** Set nodes stay the symbolic layer (frozen, compared by name and structure, usable without any geometry), and geometries are their source: every geometry has a `name` (default: its class name), `domain(geometry)` makes the `Domain` (a product geometry the product of its factors' domains) and keeps the geometry, continuous or a mesh, out of equality. `boundary_parts(Omega)` and `subdomains(Omega)` make the `Part`s the facet and cell markers of a mesh name, each carrying its marker id (also out of equality); `marker_of(part)` also binds a part written by hand by its name. A problem that uses marker parts gets their `Partition` when the markers cover the whole (`marker_partitions`, checked on the mesh); a declared partition comes first. Validation reports two different geometries with one name, parts that name no marker, and markers that do not cover what their parts partition. A domain made from a mesh counts as meshed in the Task. The FEM lowering (B1) reads the marker ids from the parts.

Every package's `__init__.py` re-exports the public names of its modules, and `qewton.equations` combines those of its layers. No module is named like a function its package exports, so a re-export never hides a module.

```
qewton/equations/
    ├── geometry/
    │   ├── coordinates.py       # check_coordinate: a coordinate is a config Variable with an integer dim
    │   ├── markers.py           # the markers of a geometry: cell and facet markers, whether they cover the mesh
    │   └── sets.py              # SetNode hierarchy (built_from), Partition, sets of geometries (domain, boundary_parts, subdomains, marker_partitions), and every query about sets: is_subset, factors, boundary_of, sliced_axes, depends_on, ...
    ├── expr/
    │   ├── base.py              # Expr: structure, shape, free_axes, linearity and shape-inference hooks, each defined per node class
    │   ├── leaves.py            # FunctionSymbol, Coord, Const, Normal, Tangent (2D), as_expr
    │   ├── wrappers.py          # Restrict, Integral, Shift, Index
    │   ├── apply.py             # Apply: an operator from the registry applied to its arguments
    │   ├── ops.py               # Operator classes (Gradient, Sum, ...) and the registry OPS (grad, div, dt, cross, transpose, tr, ...); ShapeError, AxisError
    │   ├── monomials.py         # expand: an expression as a sum of monomials coef · scalar factors · core, to compare terms however they are written
    │   └── api.py               # user-facing helpers: grad, div, curl, lap, d, dt, dot, inner, cross, transpose, tr, sym, identity, tangential, sin, cos, exp (Eq goes in constraints.py)
    ├── model/
    │   ├── constraints.py       # Relation, Constraint (sides, nodes, symbols, sets), PendingConstraint, Eq/Le/Ge/Complementary
    │   ├── problem.py           # Problem; checks the axes of each constraint
    │   ├── shapes.py            # infer_shapes: shapes of undeclared outputs
    │   ├── task.py              # Task, Role, TaskBuilder, DataChecker, LearnedMapping
    │   ├── data.py              # FunctionData: values, observations, where and how noisy
    │   ├── samples.py           # Samples: data of any backend, read one sample at a time
    │   ├── layout.py            # ShapeReader: values, grid or points per sample
    │   └── learning.py          # learn: a task from inputs and outputs
    ├── diagnostics.py           # Diagnostic, Severity: findings of any layer
    ├── printable.py             # mixin: str() and notebook display through pretty
    ├── printing/
    │   ├── diagram.py           # coupling diagram data and matplotlib drawing
    │   └── text.py              # pretty: readable text for expressions, sets, constraints, problems (M1)
    ├── analysis/
    │   ├── prepare/             # make a problem ready to analyse
    │   │   ├── validation.py
    │   │   ├── normalization.py
    │   │   └── signatures.py
    │   ├── structure/           # what the equations look like
    │   │   ├── structure.py     # orders, operator/source split, linearity, batch placement
    │   │   ├── batch_axes.py    # inherited batch axes
    │   │   ├── batching.py      # one entry per parameter axis: mode, placement, reach
    │   │   └── coupling.py      # coupling graph, matching, blocks
    │   ├── context.py           # AnalysisContext: wires the passes, each result computed once; report()
    │   ├── problem_overview.py  # overview(problem): coordinates, sets, functions
    │   ├── classification/      # what kind of problem it is (M4)
    │   │   ├── rows.py          # constraints with region, orders, component counts
    │   │   ├── pairing.py       # the unknown each bulk equation determines (weighted assignment); used by counts, batch axes and the weak form
    │   │   ├── traces.py        # which traces (order; full, normal, tangential) a condition fixes, its principal unknown, when a test trace vanishes
    │   │   ├── equations.py     # PDE type per equation, block types, saddle points
    │   │   ├── conditions.py    # BC kinds (from the space), counts per unknown, transport and constant notes
    │   │   ├── spaces.py        # FunctionSpace (L2, Hᵏ, H(div), H(curl)) and the first-guess space of each unknown
    │   │   ├── facts.py         # Finding (rule, subject, value, why, constraints) and the generic Fact
    │   │   └── classify.py      # Classification, build_classification
    │   └── suggestions/             # method suggestions with rationale (M6): base.py (Rule, Suggestion, suggest), rules.py (built-in rules)
    ├── compile/
    │   ├── forms.py             # Measure, FormTerm, Residual, WeakProblem (M8)
    │   ├── by_parts.py          # integration-by-parts rules per operator (M8)
    │   ├── boundary.py          # boundary terms: essential, natural, Robin (M8)
    │   ├── compiler.py          # weak_form(task): strong form → WeakProblem (M8)
    │   ├── ufl_export.py        # (planned, M9) WeakProblem → UFL (FEniCS / Firedrake)
    │   ├── samplers.py          # (planned, M10) SetNode → point sampler (interior, boundary parts, slices)
    │   ├── losses.py            # (planned, M10) constraints / weak forms → PINN, VPINN, Deep Ritz losses
    │   └── tensorize.py         # (planned, M11) Problem + Task → heterogeneous graph tensors
    ├── fixtures.py              # canonical problems: Poisson (also Neumann, periodic), heat, delay, wave, advection, Stokes, obstacle, transmission
src/qewton/equations/tests/      # all tests live under the equations folder
src/qewton/equations/notebooks/  # notebooks; import everything as `import qewton.equations as eq`
    └── test_<pass>.py           # golden tests per pass
```

---

## 4. Mapping from the current code

| Current | Planned | Reason |
|---|---|---|
| `EquationNode` (common base) | Separate hierarchies `SetNode`, `Expr`, `Constraint`. Optionally a minimal `Node` base with only `children()` for traversal. | These are different kinds of object; a shared base invites mixing them. |
| `AxisNode(variable)` | `Variable` (unchanged) | The kind (space, time, parameter) is not stored on the variable. The problem declares its time variable, and the Task creates parameter variables for batched symbols. A coordinate can be an argument of a derivative operator. |
| (none) | `Coord(axis, component)` | The coordinate function x ↦ xᵢ, usable inside expressions, e.g. `sin(x[0])`. |
| `OperationNode` | `Apply(op, args)` plus the operator registry `OPS` | One node class for every operator. |

`Variable` is the coordinate type. It stays the config object and is used directly, with no wrapper. The kind is not stored on it: `Problem(time=t)` declares the time variable, the Task creates parameter variables for batched symbols, and every other coordinate is spatial. One change lives outside the equations folder: `Variable.__mul__` (and `+`) return `NotImplemented` for non-`Variable` operands, so `t * u` works. Multi-component coordinates like `x` need a component: `Coord(x, 0) * u`. If `Variable` is also used for unknowns like `u`, split that use off into `FunctionSymbol`, since `dim` means input dimension for a coordinate but output size for a function.

---

## 5. Core classes (sketch)

### 5.1 Geometry

```python
# A coordinate is a config Variable with an integer dim. There is no wrapper class.
# The kind (space, time, parameter) is not stored on it: Problem(time=...) declares
# the time coordinate, and the Task creates parameter coordinates for batched symbols.
x = Variable("x", dim=2)        # space: components x_1, x_2
t = Variable("t", dim=1)        # time: declared as Problem(time=t)
Coord(x, 0)                     # the component x_1
```

```python
@dataclass(frozen=True)
class SetNode:
    @property
    def axes(self) -> frozenset[Variable]: ...
    @property
    def codim(self) -> int: ...       # 0 for open sets, 1 for boundaries, ...

@dataclass(frozen=True)
class Domain(SetNode):          # named open set, e.g. Ω ⊂ ℝ³
    name: str
    ambient: Variable | None = None
    geometry: ContinuousGeometry | None = None   # optional; its coordinate becomes ambient; not part of equality; meshes are bound in the Task

@dataclass(frozen=True)
class Boundary(SetNode):        # ∂S; codim increases by 1
    of: SetNode

@dataclass(frozen=True)
class Part(SetNode):            # named piece of a set, e.g. Γ_D ⊂ ∂Ω
    name: str
    of: SetNode

@dataclass(frozen=True)
class Product(SetNode):         # e.g. Ω × I
    factors: tuple[SetNode, ...]

@dataclass(frozen=True)
class Slice(SetNode):           # {axis = value}, e.g. {t = 0}
    axis: Variable
    value: float

@dataclass(frozen=True)
class Partition:                # declaration: the parts cover `whole` and are disjoint
    whole: SetNode
    parts: tuple[Part, ...]
```

All subset reasoning lives in one function, `is_subset(a, b)` in `sets.py`, which walks the `Part`, `Boundary` and `Product` edges. A time slice is always a factor of a `Product`: Ω × {0} is `Product((Omega, Slice(t, 0.0)))`, and the time interval is `Domain("I", ambient=t)`. A parametrized (batched) domain, `ParametrizedDomain(reference, map)`, comes in milestone M7.

### 5.2 Expressions

```python
class Expr:   # plain class, not a dataclass: a generated __eq__ would be inherited by FunctionSymbol
    def __add__(self, other): return Apply(OPS["add"], (self, as_expr(other)))
    # The arithmetic operators build Apply nodes, reflected forms included. Division is mul with pow(-1). A one-dimensional coordinate works as an operand, e.g. t * u.
    # Do NOT overload __eq__: structural equality is needed for hashing.

@dataclass(frozen=True, eq=False)       # compared by identity: two "u"s are different symbols
class FunctionSymbol(Expr):
    variable: Variable                 # name and output: dim 1 scalar, n vector, tuple tensor, None inferred
    inputs: Variable | None             # always given: product of coordinates, e.g. x * t (order = input layout); None = constant

@dataclass(frozen=True)
class Coord(Expr):              # coordinate function x ↦ x_i
    variable: Variable
    component: int                  # 0-based; must be below variable.dim

@dataclass(frozen=True)
class Const(Expr):              # number, vector or matrix (nested tuples); not typing.Literal, which the annotations below use
    value: float | tuple

@dataclass(frozen=True)
class Normal(Expr):             # outward unit normal; only on a Boundary or a Part of one
    of: SetNode

@dataclass(frozen=True)
class Apply(Expr):
    op: "Operator"
    args: tuple[Expr | Variable, ...]   # expressions, then one coordinate product if the operator takes axes, e.g. grad(u, x)

@dataclass(frozen=True)
class Restrict(Expr):           # expr evaluated on a set (trace, time slice); validate warns if the set has axes the expression lacks
    expr: Expr
    on: SetNode

@dataclass(frozen=True)
class Integral(Expr):           # ∫ expr over a set; keeps the shape, drops the coordinates of `over`
    expr: Expr
    over: SetNode

@dataclass(frozen=True)
class Shift(Expr):              # expr(axis + offset): delays and periodic conditions
    expr: Expr
    axis: Variable
    offset: Expr                # constant: a number, a vector, or a constant function such as tau
```

Helpers: `integral(u, S)`, `mean(u, S)` (= ∫u / ∫1) and `shift(u, t, -1)`. Shapes are checked eagerly: `Apply` and `Shift` when built, `Constraint` for equal sides. The check is skipped while a symbol's shape is undeclared (`dim=None`), and the infer pass covers those.

Delay equations are `Eq(dt(u, t), shift(u, t, -1))`. They need history as initial data, i.e. a constraint on `Ω × [−τ, 0]` and not on a `Slice`; the classification will call them delay equations. State-dependent delays are out of scope, because the offset cannot depend on a coordinate. A distributed delay `∫_{t−τ}^{t}` needs sets with expression bounds, and is deferred.

```python
Shape = tuple[int, ...]         # () scalar, (3,) vector, (3, 3) tensor

@dataclass(frozen=True)
class Signature:
    axes: frozenset[Variable] | None = None     # input coordinates, from the declared inputs; frozenset() means constant
    shape: Shape | None = None
    domain: SetNode | None = None           # inferred: smallest set on which it is evaluated
```

As built (`analysis/prepare/signatures.py`) the signature is richer and `signatures(task)` returns one per function: `Signature(symbol, axes, batch, shape, evaluated_on, role, shape_assumed, inherited_batch)`. `axes` are the declared inputs in order, `batch` is the function's own parameter axis if it is varying, and `inherited_batch` lists axes propagated to an unknown through coupled constraints. `evaluated_on` replaces the single `domain`: the sets where the function is evaluated (constraint sets after normalizing, narrowed by restrictions and integrals), none inside another. A single smallest set would need set unions, which the plan avoids. The one warning is for a declared input that no constraint the function appears in can use, e.g. `q(x, t)` in a constraint on `Omega` when no interval exists to lift it onto.

### 5.3 Operator registry

```python
class Operator:
    arity: int = 1                      # number of expression arguments
    takes_axes: bool = False            # a coordinate product follows the expression arguments
    order: int = 0                      # derivative order along each leaf of the axes argument
    linearity: OpLinearity = OpLinearity.LINEAR
    def result_shape(self, shapes, axes) -> Shape: ...                  # raises ShapeError
    def infer_operands(self, operands, axes, target, solver) -> None: ...  # shape inference
    def __call__(self, *args) -> Expr: ...                              # OPS.grad(u, x)

class Gradient(Operator):               # one class per kind of operator
    takes_axes, order = True, 1
    def result_shape(self, shapes, axes): return shapes[0] + (axes.dim,)

class OperatorRegistry(Mapping[str, Operator]):
    grad = Gradient()                   # its name is the attribute name
    ...
OPS = OperatorRegistry()                # OPS.grad, OPS["grad"], OPS.register(...)
```

The initial registry:

| op | expression args | shape rule (derivative axes are passed separately) | order | linearity |
|---|---|---|---|---|
| add, sub | 2 | equal shapes (scalars broadcast) | 0 | linear |
| neg | 1 | same shape | 0 | linear |
| mul | 2 | scalar · any | 0 | multilinear |
| dot | 2 | contracts the last axis of the first with the first axis of the second: (k, k)·(k,) → (k,), (d,)·(d,) → () | 0 | multilinear |
| pow, exp, sin, cos | 1 or 2 | scalars only | 0 | nonlinear |
| d(u, a) (partial derivative along one coordinate) | 1 | same shape; a must be a single coordinate | 1 per leaf | linear |
| dt(u, t) | alias for d(u, t) | | | |
| grad(u, axes) | 1 | shape + (d,), d the total dim of the axes | 1 per leaf | linear |
| div(v, axes) | 1 | last axis must be d, which is removed | 1 per leaf | linear |
| curl(v, axes) | 1 | (3,) → (3,), with three coordinates | 1 per leaf | linear |
| inner | 2 | equal shapes → () (full contraction) | 0 | multilinear |
| lap(u, axes) | 1 | same shape | 2 per leaf | linear |

"Multilinear" means the operator is linear in each argument separately. An expression is linear in the unknowns if, at every multilinear node, at most one argument depends on the unknowns.

### 5.4 Constraints and model

```python
class Relation(Enum):
    EQ = "="
    LE = "<="
    GE = ">="
    COMPLEMENTARITY = "⊥"

@dataclass(frozen=True)
class Constraint:
    lhs: Expr
    rel: Relation
    rhs: Expr
    on: SetNode | None          # the "for all points in" set; None is a global constraint (e.g. mean p = 0)
    name: str | None = None

@dataclass(frozen=True)
class PendingConstraint:          # not a Constraint yet: Problem refuses it
    lhs: Expr
    rel: Relation
    rhs: Expr
    def on(self, on, name=None) -> Constraint: ...

def Eq(lhs, rhs) -> PendingConstraint: ...   # also Le, Ge and Complementary

@dataclass(frozen=True)
class Problem:
    constraints: tuple[Constraint, ...]
    partitions: tuple[Partition, ...] = ()
    periodic: tuple[Periodic, ...] = ()   # Periodic(first, second, axis, offset): second = first + offset
    time: Variable | None = None    # the time coordinate; drives time lifting and time-derivative checks
    # derived: symbols(), sets(), coordinates()
```

`Problem` has no roles.

`Periodic` is a declaration like `Partition`: it says two sets are the same place, shifted. The condition on the functions is still a constraint with a `shift`. The validate pass (M2) checks that the offsets agree.

**Axis analysis** (`Expr.free_axes`, set queries in `geometry/sets.py`). `expr.free_axes` is the set of coordinates an expression varies with: the declared inputs of its functions, the coordinate of a `Coord`, minus the sliced coordinates of a `Restrict` and the coordinates of an `Integral`'s set. Checked eagerly: a derivative or `Shift` along a coordinate the operand does not depend on is an `AxisError` (the derivative would be zero). Checked when a `Problem` is built: both sides of a constraint use only the coordinates of the set it holds on (a slice fixes its coordinate), and a global constraint uses none. The declared time is the exception: a constraint without time that uses time-dependent functions is accepted, because normalisation lifts it to all times. `Problem.coordinates()` lists every coordinate the problem uses.

Still waiting for later passes: a delay has history on an interval; a constraint's offset agrees with its `Periodic` declaration.

### 5.5 Task

```python
class Role(Enum):
    UNKNOWN = auto()    # solve for this
    FIXED = auto()      # one known value; can be precomputed or constant-folded
    VARYING = auto()    # known per instance; introduces a parameter (batch) axis

@dataclass(frozen=True)
class Task:
    problem: Problem
    roles: Mapping[FunctionSymbol | SetNode, Role]
    values: Mapping[FunctionSymbol | SetNode, object]   # Expr, array, mesh, samples
    batch_axes: Mapping[FunctionSymbol | SetNode, Variable] # created automatically for VARYING entries
```

User-facing API:

```python
task = problem.task(unknown=[u],
                    fixed={f: sin(x[0]), Omega: mesh},
                    varying={nu: nu_samples})
```

Unknowns must be listed. An unknown with `inputs=None` is allowed: it is a constant to be identified (inverse problems). Measurements are not a role: they are constraints such as `Eq(Restrict(u, sensors), data).on(sensors)`, with `data` a fixed function.

Sets and roles: a set is fixed unless listed. It is listed when it needs a value (a mesh, which arrays over that set need), and it may be `varying` when the set itself changes per instance, e.g. a moving boundary (one mesh per instance, batch axis `p_<set>`). Sets derived from a varying set (its `Boundary`, its `Part`s, products with it) vary too, and so do the other parts of a partition when one part varies (a moving Dirichlet/Neumann split on a fixed boundary leaves `Omega` and its boundary fixed); `Task.varies(set)` answers. A set cannot be unknown.

The per-instance role is called `varying`; the parameter axis it creates is still the "batch axis", and "batch lifting" keeps its name. Any other free symbol defaults to FIXED; if it has no value, that's a warning ("symbolic fixed").

Implemented in `model/task.py` (`build_task`, reached through `Problem.task`). `Task.diagnostics` holds the warnings (symbolic fixed). Mistakes raise `TaskError` when the task is built: a function not in the problem, a function with two roles, an unknown with a value, a set given any role but fixed, an expression value that uses axes outside the function's inputs, a numeric value whose shape disagrees with the declared shape (for a batched one, the trailing shape), and an array over space without a mesh (`fixed={Omega: mesh}`). The parameter axis of a batched function is `Variable("p_<name>", dim=1)`, renamed if that clashes with a coordinate.

---

## 6. Analysis pipeline

```python
ctx = AnalysisContext(task)   # validate → normalize → infer → structure → classify → suggest, on demand
print(ctx.report())
```

As built (`analysis/context.py`): each pass is a plain function of its inputs, named `build_<result>`, e.g. `build_rows(problem, unknowns, shapes)`. Passes never call each other and never re-derive anything from the task. `AnalysisContext(task)` is the one place that wires them: one `cached_property` per result, which passes the results of earlier properties on, so each result is computed once and only when asked for. No pass mutates nodes; normalisation builds a new `Problem`, available as `ctx.problem`. Task-level shortcuts such as `classify(task)` are `AnalysisContext(task).classification`.

```python
@dataclass(frozen=True, eq=False)
class AnalysisContext:
    task: Task
    # cached properties, in dependency order:
    normalized, problem, origin          # normalize(task.problem)
    inference                            # shapes of the normalized problem
    inherited_batch_axes, signatures, diagnostics, ok
    coupling, splits, nonlinear, decoupled_axes, batch_placement, batching, training_modes
    rows, classification, suggestions
```

### 6.0 axis pre-pass

Not a separate pass. It was meant to find the functions that depend on time, so that time lifting could run before inference. `Expr.free_axes` already answers that for every expression, with no inference, so time lifting uses it directly. Whether a function has a time *derivative* (evolution versus a time-parametrised stationary problem) is a question for structure and classification (M3, M4), which compute derivative orders anyway.

### 6.1 validate

- The axes of every constraint's set are known axes, and `Part`/`Boundary` chains are well-formed.
- Every declared `Partition` is consistent.
- Every unknown listed in the task appears in at least one constraint (checked when the Task is built).
- `validate(problem)` (`analysis/prepare/validation.py`) returns `Diagnostic`s: partitions, periodic offsets, delays with history, restrictions, shape conflicts (errors) and defaulted shapes (warnings).

### 6.2 normalize

- Bring every constraint into the form `lhs − rhs REL 0` (`analysis/prepare/normalization.py`, done), keeping the original for display in `Normalized.origin`. A right side that is already zero stays, and a complementarity is not rewritten.
- **Time lifting** (`analysis/prepare/normalization.py`, done). A constraint whose sides vary in time (`free_axes` contains t) but which holds on a set without time is rewritten to hold on S × I, and a global one to hold on I. Initial conditions are left alone, since `Restrict` to a slice already removed t. The interval is the one `Domain` on the time coordinate found in the problem; if there is none, or several, nothing is lifted and a warning says why. Each lift is an info diagnostic, and `Normalized.origin` keeps the original constraints for display. The `partitions` are not lifted: a lifted part `Gamma_D x I` is covered by its declaration of `Gamma_D`.
- **Batch lifting.** Constraints that involve a batched symbol get its parameter axis (× P).
- Choose canonical forms (done): expand `lap(u, axes)` into `div(grad(u, axes), axes)`, so that −div(ν∇u) and −νΔu are analysed consistently. The rewrite uses the generic `expr.transform(rewrite)` of `Expr`, which rebuilds a tree bottom-up and reuses unchanged nodes.

### 6.3 infer: signatures and shapes

- **Context.** `AnalysisContext(task)` (`analysis/context.py`) computes each result when first read: `ctx.diagnostics` merges the findings of the task, validate, normalize and signatures, errors first, and `ctx.ok` is false when any of them is an error. `ctx.report()` prints Task, Signatures, Normalized, Batching, Classification, Suggestions and Diagnostics; classification and suggestions only when `ctx.ok` and the task has unknowns.

- **Inputs are declared, not inferred.** Usage cannot tell a constant from a function that is not differentiated along x, so no inputs are inferred from where a symbol is used. An unknown with `inputs=None` is an error.
- **Lower bound check.** If a derivative along axis a is applied directly to s (or to `Restrict(s, …)`), then a must be among s's declared inputs, or the problem is an error. Nested cases such as grad(u·v) give no requirement.
- **Data values.** A supplied value must agree with the declared inputs. A constant (`inputs=None`) cannot get a spatial array, and a numeric value with spatial inputs needs a geometry through `Task.values`. This is checked when the Task is built.
- **Conflicts and unused inputs.** A declared output shape must agree with the inferred one. Declared inputs that no constraint needs are a warning.
- **Shapes.** `expr.shape` computes them bottom-up with `Operator.result_shape` (M2, `Expr._shape` per node class; None while a symbol's shape is undeclared). `infer_shapes(problem)` (`infer.py`) fills in symbols declared with `dim=None`: known shapes flow backwards through invertible operators (neg, d, lap, grad, div, and add, sub, mul, inner when the other operand is known), scalar-only operators force scalar arguments, and a scalar constant never decides a shape. When nothing more follows, the first undetermined symbol in order of appearance defaults to scalar and is reported in `Inference.defaulted` (a warning), then propagation continues. A final pass re-checks every constraint, so conflicts raise `ShapeError`. `dot` is not inverted, because it is ambiguous.
- The declared inputs and the inferred shapes are printed first in the report, the way a type checker shows types.

### 6.4 structure

As built so far (`analysis/structure/structure.py`): `derivative_orders(expr)`, `constraint_orders(constraint)` and `unknown_orders(task)`, one dict `{coordinate: order}` per unknown and constraint. Orders add along the path to the function, each factor of a product axis counts, and a shift adds nothing.

Also built: `decoupled_axes(task)`, which reports declared unknown input axes with no unknown derivative or nonlocal integral/shift coupling. These are candidate pointwise directions. `expr.linearity(unknowns)` (`none`/`linear`/`affine`/`nonlinear`, from `Operator.linearity`) and `split(task)`, which returns an operator part and a source part per constraint of the normalized problem. Terms are signed and tagged. A constraint is `linear` when no operator term is nonlinear (a linear operator plus a source). `batch_placement(task)` reports each varying function in the operator/source parts and whether it is affine there: the parameter must occur linearly and not be differentiated along one of its declared input axes. Thus `div(nu * grad(u, x), x)` is affine in spatially constant `nu`, but not in `nu(x)`. Varying sets affect geometry and do not appear in this expression-level report.

- **Inherited batch axes.** `inherited_batch_axes(task)` propagates a varying function or set axis along the dependence of the unknowns: an axis seeds the unknown each constraint it occurs in determines (its partner, or the principal unknown of a condition), and passes on to the unknowns whose constraints use that one. A conductivity in a heat equation reaches the flow only if the temperature enters the flow equations. Set dependencies include products, boundaries, and sibling parts of a partition; sets used by restrictions and integrals are considered too. `Signature.inherited_batch` displays the result separately from a symbol's own varying axis.

- **Derivative orders.** For each (constraint, unknown) pair, the maximum order per axis, accumulated through differential operators while walking the tree.
- **Operator/source split.** Expand top-level sums. Terms that depend on unknowns form the operator part; the rest form the source part.
- **Linearity.** Classify each term as linear, affine or nonlinear in the unknowns, using `Operator.linearity` (`expr.linearity(unknowns)`).
- **Batch placement.** Record whether each batched symbol appears in the operator part or only in the source part, and whether it enters affinely (term = θ(μ) · term′, where term′ does not depend on μ). A symbol with no spatial axes can be pulled out of `div`, `grad` and `lap`. That rule is what makes `div(nu * grad(u, x), x)` affine, so the structure pass must state it explicitly.
- **Coupling graph.** `analysis/structure/coupling.py` builds a bipartite graph between scalar equation components and scalar unknown components. Edges mean an unknown occurs in a constraint. Since expressions do not yet select vector components, vector equations are conservatively connected to every component of each occurring unknown. A deterministic augmenting-path maximum matching reports unmatched rows and columns; it is a structural count/coupling check, not a well-posedness proof. Matched equation/unknown pairs induce a directed dependency graph whose strongly connected components are returned in topological order. Unmatched nodes are not included in blocks. A condition on an interface couples the unknowns it relates both ways, so two subdomains joined by interface conditions form one block. This avoids adding a graph dependency. The Stokes fixture omits boundary conditions and exists to demonstrate the velocity-pressure saddle-point block.
- **Coupling diagram.** `coupling_diagram(task)` (data in `printing/diagram.py`) extends the graph with data functions (fixed/varying), the sets each equation is posed on and each unknown is defined on, and the coordinates the sets live in; `plot_coupling(task)` draws it in five columns (equations, unknowns, data, sets, coordinates).
- **Decoupled axes.** `decoupled_axes(task)` reports coordinates declared on unknowns with no unknown derivative, integral coupling, or shift along them. These are candidate pointwise directions (including quasi-static time); batch parallelism is reported separately in M5.

Batched reporting (M5): `batching(task)` returns one `BatchEntry` per parameter axis, with a `BatchMode` (source only, operator affine, operator not separable, geometry, unused), the constraints it occurs in, and the unknowns that depend on it. `ctx.report()` prints a Batching section when the task has batch axes. Instances are always independent, since a parameter axis appears in no expression. What to do with a mode (factor the operator once, reduced basis) is a suggestion and stays in M6.

### 6.5 classify

Built (M4): `classify(task)` returns a `Classification` of typed findings (`EquationType`, `Inequality`, `BlockType`, `ConditionData`, `ConditionCount`, `SpaceGuess`), each with its rule and reason, plus warnings; `ConditionAnalysis` computes the conditions, counts and notes. The notes below say what was implemented and where it is deliberately rough.

- The PDE type rule uses the highest time order t and space order s per bulk equation (see the table in `classification/equations.py`). The sign of the leading terms is not checked. A coupled block takes the dominant type of its equations, or SADDLE_POINT when an unknown (the multiplier) is missing from fewer equations than the other unknowns have components.
- Conditions are told apart by where they hold: a time slice or a delay history is INITIAL, a boundary or part is a boundary condition (Dirichlet, Neumann, Robin, or PERIODIC for the second set of a `Periodic`), no set is GLOBAL.
- Counts are warnings, never errors (Stokes leaves its boundary conditions out on purpose). A periodic condition counts for both of its parts. Transport equations only get a note that inflow data is needed; the flow direction is not checked.
- Subdomains and interfaces: a `Part` of a domain carries bulk equations, and `Interface(first, second)` is their common boundary (normal from first to second). A problem declares its interfaces with `Problem(interfaces=...)`. Write one-sided traces and jumps with `trace(u, gamma, side)` and `jump(u, gamma)`. Each declared interface needs as many value conditions (INTERFACE_VALUE) and flux conditions (INTERFACE_FLUX) as the second-order unknowns on its two sides have components, else a warning. Not checked: that the parts really touch, that the partition covers the domain with equations, and that the flux uses the matching coefficient.
- Function spaces are the first guess described below, from the strong form. The weak form (M8) replaces them.

- **PDE type** (heuristics, to be extended), for time order t and even space order s = 2m:
  - t = 0: elliptic (Poisson, biharmonic, polyharmonic); s = 1 first-order stationary
  - t = 1: parabolic (heat, Cahn–Hilliard, Swift–Hohenberg); s = 1 hyperbolic (transport)
  - t = 2, s = 2: hyperbolic (wave); t = 2 with s ≥ 4 and t = 1 with odd s ≥ 3: dispersive (beams, plates in time, KdV)
  - s = 0: algebraic / pointwise, or ODE with t > 0
  - a coupled system with a zero diagonal block: saddle point
- **Traces and the principal unknown** (`traces.py`). A trace of u has an order and a kind: FULL (u, ∇u, Δu), NORMAL (u·n, ∂ₙu) or TANGENTIAL (n×u), read from the path to u. A condition is about its principal unknown, the one with the highest-order trace; among equal orders the one that stands alone in more monomials (d₁∂ₙc₁ makes ∂ₙ((d₁ + a c₂)c₁) = 0 a condition on c₁).
- **BC kinds**, from the function space of the principal unknown (`FunctionSpace.is_essential`): for Hᵏ the traces of order < k are essential, for H(div) the normal trace, for H(curl) the tangential one, for L2 none. A condition whose terms (as written) are all essential is Dirichlet, all natural Neumann, both Robin; other unknowns in it are coupling data. So ∂ₙu is essential for the biharmonic, a pressure in L2 never is (a traction is Neumann), and ∂ₙ(c³ − ε²Δc) = 0 is natural (one flux, lower-order traces inside it).
- **Counts**, per unknown and boundary part: as many conditions as the space has essential trace components (`FunctionSpace.conditions`: k per component for Hᵏ, one for H(div), d − 1 for H(curl), none for L2 or transport). A condition counts for its principal unknown with its components, n×u as d − 1. A complementarity is one condition, and an inequality that is one of its sides (or a product equality a·b = 0 of two such sides) belongs to it. Interfaces: value and flux conditions for unknowns on both sides, any kind for one-sided unknowns together. Initial data: orders below the time order of the unknown in its paired equation, so a quasi-static displacement in Biot needs none; other orders are surplus. One fact per part with the totals, a warning per unknown that does not match.
- **Constants.** An unknown that only appears differentiated, in no time derivative and in no condition that fixes its value, gets a note that it is determined at most up to a constant (pure Neumann problems, the pressure of an enclosed flow).
- **Function spaces** per unknown, from the weak form (§7.1), not from which operators appear. Integration by parts decides: p in ∇p·v only needs L², so Stokes has u ∈ H¹ and p ∈ L². The operator-based rule below is only a first guess: grad gives H¹, div only gives H(div), curl gives H(curl), none gives L², j ≥ 2 remaining derivatives give Hʲ. First-order systems take the dual mixed form: a scalar that only enters as ∇p next to a divergence of another unknown is in L² (mixed Darcy: u ∈ H(div), p ∈ L²).

### 6.6 suggest

Built (M6): `analysis/suggestions/`. A rule is a subclass of `Rule` (`base.py`) that sets `method` and `category` and implements `check(ctx)`, which reads the `AnalysisContext` and yields suggestions; defining the class registers it in `Rule.registry` under its class name, and `register=False` opts out. Families of rules that differ only in data fill in a small base class (`rules.py`): `BlockTypeRule` (one per block type: elliptic, parabolic, transport, wave, saddle point, ODE, algebraic), `BatchModeRule` (one per batch mode) and `TrainingRule` (one per training mode). The other rules are `Newton` (nonlinear operator), `ActiveSet` (inequality) and `StationarySolves` (time decoupled). Each `Suggestion(rule, method, why, evidence, category)` carries the facts it came from, and `report()` prints them in a Suggestions section. `suggest(task, rules=...)` runs only the given rules. Learning (added after M6): the data of a function is a `FunctionData(value, on, noisy)`, given in `problem.task(unknown={u: ...}, fixed=..., varying=...)` or later with `task.set_data`; for an unknown it is an observation and does not change its role. `DataChecker` checks every value when it is given (shape read by `ShapeReader`, a mesh for arrays of fixed and varying functions outside a learned mapping) and raises a TaskError. `analysis/training.py` derives a `TrainingMode` per unknown (physics informed: no samples; data driven: samples cover its full-dimensional sets; hybrid: partial), and the `TrainingRule` subclasses turn it into PINN, supervised operator learning or hybrid suggestions, but only when the task has samples or batch axes. Not built: the row "task asks to generalise to unseen parameters", because the task has no such flag. Learning from data alone: `learn(inputs, outputs, problem=None, on=None, noisy=False)` (`model/learning.py`) builds an ordinary `Task`: the inputs vary (all on one shared `sample` axis, since the i-th sample is the i-th entry of each), the outputs are unknowns observed everywhere or on `on`, and `Task.mapping` (`LearnedMapping`) records the inputs and the outputs; their samples are their `FunctionData` in `Task.data`, and `fixed=` gives data to the other functions of a problem. Without a problem it is a `Problem` of `functions` only, with no constraints; the analysis then skips the equation passes in its report, the outputs inherit the sample axis through the mapping, and an input that enters no equation gets the batch mode `MAPPING`. With a problem, the functions outside its equations are added to it, and equations and data are analysed together. Reading the samples (data step 2): `Samples` (`model/samples.py`) is the only code that reads data, through the computing backends: `resolve_backend` finds the backend of a tensor, `to_numpy` converts one sample, `memory_consumption` measures, `load_data` reads one file per sample (`Samples.from_files`). It takes a tensor of any backend (samples along the first axis), a list of tensors (shapes may differ), or any lazily loading sequence (memory maps, h5py/zarr datasets, a torch Dataset of tensors); the analysis reads shapes and sizes only, probing at most `PROBE` samples of a sequence without shapes, so data larger than memory works. File formats and folder layouts are left to the user's loader; pandas objects are refused with a hint. `analysis/layouts.py` reads each function's sample shape against its inputs as one value, a grid (an axis per coordinate component) or points (one axis per coordinate), one block per input coordinate in input order, and against the point shape of the discrete geometry of its set (`learn(on=...)`, or the set the equations evaluate it on): a match places the values at the grid points, mesh nodes or point cloud. `ctx.sample_layouts` feeds a Data section of the report and the `SampleRule` family (`ValueRegression`, `FieldEncoder`, `FourierNeuralOperator`, `PodRegression`, `DeepOperatorNetwork`, `GraphOperator`, `FewSamples`, `StreamedTraining`), which replaces the generic operator-learning suggestion for sampled outputs. Next (data step 3): diagnostics from a subsample (`Samples.subsample`): singular value decay, linearity, resolution, noise. The suggestions are heuristics and do not look at signs or coefficients.

A rule table: conditions on facts produce a `Suggestion(method, evidence)`.

| Facts | Suggestion |
|---|---|
| elliptic, linear | continuous Lagrange FEM; CG with multigrid, or a direct solver |
| parabolic | method of lines with implicit time stepping (BDF, Crank–Nicolson) |
| hyperbolic transport | FV or DG with an upwind flux; explicit Runge–Kutta under a CFL limit |
| saddle point | inf-sup stable pairs (Taylor–Hood); block preconditioner |
| nonlinear in an unknown | Newton (or Picard) iteration |
| inequality / complementarity | active-set or semismooth Newton |
| zero-order constraint | pointwise solve; boundary conditions are an error |
| decoupled along t | a sequence of stationary solves |
| batched only in the source part | factor once, solve with many right-hand sides |
| batched affinely in the operator part | reduced basis with an offline/online split |
| batched non-affinely | empirical interpolation (EIM) or a learned surrogate |
| task asks to generalise to unseen parameters | DeepONet, FNO, or a parametric PINN |
| batched domain with fixed topology | pull back to a reference domain |

Every finding and `Suggestion` carries its evidence (the nodes involved and the rule id), so the report can explain why each suggestion was made.

---

## 7. Compilation targets

The strong-form `Problem` stays the single source of truth. Everything in this section is a compiler from (`Problem`, `Task`, `AnalysisContext`) to another representation. None of them modifies the model, and all of them reuse results of the analysis passes.

### 7.1 Weak formulation

**As built (M8).** `weak_form(task) -> WeakProblem` in `compile/`. Differences from the sketch below:
- No `TestFunction` node: a test function is a plain `FunctionSymbol` `v_<name>` (shape of the unknown, spatial inputs only), kept in `WeakProblem.tests`. The types `Measure`, `FormTerm(sign, integrand, measure)` and `Residual` are in `compile/forms.py`; there is no `Integral` node for the form.
- Pairing (`analysis/classification/pairing.py`) is a weighted assignment on component counts: an unknown that appears beats one that does not, its evolution equation (with ∂ₜ of it) beats the others, then higher spatial order, then, for a multiplier, the domain it lives on. It is solved exactly (Hungarian method), so it does not depend on names. Equations on subdomains of one domain with the same unknowns share a partner.
- Integration by parts (`by_parts.py`) uses a rule per operator (`div`, `grad` with scalar operand, `d` along a spatial coordinate, `curl` of a 3-vector, whose interior term keeps its sign) and cuts until every unknown is within the order of its first-guess space (`classify`). The operand of a derivative is cut whole (it is the flux, data and coupling terms included). A scalar factor moves onto the test function first; a constant one is pulled back out; a factor with unknowns (M(c), c in c Δu) only if the result stays within the spaces. Each rule says which trace of the test function its boundary integral needs: full (div, ∂ᵢ), normal (∇p), tangential (curl).
- Boundary terms (`boundary.py`) are handled per region (partition part, periodic part, or the whole boundary): periodic parts cancel; a piece is dropped where the essential equality conditions make the test trace it needs vanish (`traces.vanishes`: u = 0 alone keeps `∮ Δu ∂ₙv`, ∂ₙu = 0 drops it; u·n = 0 drops `∮ p v·n` but not the viscous piece; n×u = 0 drops the curl piece). The rest is written as monomials (`expr/monomials.py`) and grouped by test function; a natural or Robin equality replaces the monomials that are k times some of its own, for one scalar k, by −k times its other terms (as written). So coefficients inside or outside the derivative, conditions on Γ × I, a traction with its pressure part and fluxes split into several terms all match; when k holds a coefficient (∂ₙu = h for the flux ν∂ₙu) a note says so. A flux `p n` may also match a condition on p, tested with `v·n`. Where u·n = 0 makes the test function tangential (slip wall, roller), a piece `∮ F·v` is matched as `∮ tangential(F)·v`, and in 2D as `∮ (F·τ)(v·τ)`; the pressure part of a traction drops out (n·τ = 0), so a slip condition written with `tangential(σn, Γ)` or `(σn)·τ` states the rest. Inequality conditions are never used as equalities. What no condition states stays raw with a warning.
- `essential`, `periodic` and `constraints` (initial, global) stay next to the form. The final spaces are read from the derivatives left in the form.
- Not compiled yet, reported as errors: inequalities, interface conditions (and so integration by parts on subdomains), equations in time only. Not done: the energy functional `J`, the symmetry check, a mixed formulation, an explicit pairing override.

New node types in `expr/forms.py`:

```python
@dataclass(frozen=True, eq=False)
class TestFunction(Expr):
    of: FunctionSymbol              # the unknown whose space it shares

@dataclass(frozen=True)
class Measure:
    on: SetNode                     # Ω → dx, Γ_N → ds(Γ_N)

@dataclass(frozen=True)
class Integral(Expr):
    integrand: Expr
    measure: Measure

@dataclass(frozen=True)
class WeakProblem:
    unknowns: tuple[FunctionSymbol, ...]
    spaces: dict[FunctionSymbol, "SpaceSpec"]   # H1, H(div), ...; from classify (6.5)
    essential: tuple[Constraint, ...]          # imposed on the space, not in the form
    residuals: tuple[Expr, ...]                             # one per test function: F_i(u; v_i), a sum of Integrals; = 0 for all v_i
    kind: Literal["equation", "variational_inequality"]
    bilinear: Expr | None = None               # a(u, v), if linear
    linear: Expr | None = None                 # ℓ(v), if linear
    energy: Expr | None = None                 # J(u) = ½ a(u, u) − ℓ(u), if symmetric and coercive
```

Algorithm (`compile/compiler.py`):

1. **Pair constraints with test functions.** The coupling graph (6.4) gives a matching, but it only fixes the pairing for square, structurally nonsingular systems. Stokes: continuity div u = 0 does not contain p, so the matching is momentum ↔ p and continuity ↔ u. The test-space pairing (momentum tested with V, continuity tested with Q) is the inf-sup pairing, a modelling choice recorded explicitly, not derived from the matching.
2. **Test and integrate.** For each interior constraint `lhs − rhs = 0` on S, add `Integral(inner(lhs − rhs, v), Measure(S))`. For constraints on S × I, the measure is over S only (method of lines; see step 5).
3. **Integrate by parts** using rewrite rules on the expression tree:
   - ∫_Ω −div(σ)·v dx → ∫_Ω σ : ∇v dx − ∫_∂Ω (σ·n)·v ds
   - ∫_Ω ∇p·v dx → −∫_Ω p div(v) dx + ∫_∂Ω p (v·n) ds
   - ∫_Ω curl(E)·v dx → ∫_Ω E·curl(v) dx + ∫_∂Ω (n × E)·v ds

   Policy: integrate by parts until the derivative order on the trial function is no more than its space allows (H¹: order 1). This is the default "primal" formulation. First-order transport terms are not integrated by parts by default (DG comes later), and a "mixed" option, with the flux σ as an extra unknown in H(div), comes later.
4. **Handle the boundary terms** using the `Partition` of ∂Ω:
   - **Essential BC on a part.** The test function vanishes there (v ∈ V₀), so the boundary term is dropped. The BC goes into `essential`, and the trial space becomes g + V₀.
   - **Natural BC on a part.** The BC's expression must match the boundary flux σ·n produced in step 3 (the conormal derivative of the operator). If it matches, substitute the given value, which gives −∫_{Γ_N} h·v ds. If it doesn't, for example when the user wrote ∂ₙu = h but the flux is ν∂ₙu, emit a warning and require an explicit choice.
   - **Robin BC** (σ·n + αu = h). Substitute σ·n = h − αu, which gives ∫ αu·v ds − ∫ h·v ds.
   - **A part with no BC.** This is an error, unless classification says none is needed there (e.g. outflow for transport).
5. **Time.** The weak form is built in space only. ∂ₜu contributes the mass term ∫ ∂ₜu·v dx, and initial conditions stay as constraints on Ω × {0}. Time stepping is chosen by the suggestion pass.
6. **Inequalities.** A constraint with LE, GE or ⊥ on an unknown makes `kind = "variational_inequality"`, with a convex set K, and the problem becomes: find u ∈ K with F(u; v − u) ≥ 0 for all v ∈ K.
7. **Split and symmetry.** If the problem is linear, split the residual into a(u, v) and ℓ(v), reusing the operator/source split (6.4). If a(u, v) is structurally equal to a(v, u) after swapping trial and test, and a is coercive (positive definite; see §10), also emit the energy J(u). Symmetry alone is not enough: Helmholtz and wave forms are symmetric but indefinite, so J is unbounded below. The structural check is conservative and may miss symmetric forms that need algebra. Otherwise keep F(u; v) for Newton.

Export (`compile/ufl_export.py`): `WeakProblem` maps almost one-to-one onto UFL (`TrialFunction`, `TestFunction`, `inner`, `grad`, `dx`, `ds(tag)`, `DirichletBC`), with boundary `Part`s becoming mesh tags. FEniCS or Firedrake then does the assembly and solving.

### 7.2 Neural network interfaces

"Feeding the problem into a network" covers two different things. Both are supported, as separate compilers.

**(a) The problem as input: `tensorize.py`.** Turn the normalised `Problem` plus `Task` into a heterogeneous graph (PyTorch Geometric `HeteroData`, or DGL) for a GNN encoder. Uses include predicting a solver, or conditioning a neural operator on the equation itself.

| Graph element | Encoding |
|---|---|
| node types | axis, set, symbol, literal, coord, normal, apply, restrict, constraint |
| apply node features | op id from the registry (embedding), derivative order, linearity |
| symbol node features | role (from `Task`), inferred shape, axis kinds (multi-hot), function space |
| set node features | set kind (domain, boundary, part, product, slice), codim, axis kinds |
| literal node features | scaled value plus a literal flag |
| constraint node features | relation, inferred PDE type, BC kind |
| edge types | `arg` (with the argument index as edge feature, needed for sub, div and other non-commutative ops), `defined_on`, `holds_on`, `restrict_to`, `subset_of`, `boundary_of`, `part_of` |

Rules:

- **Tensorise after normalisation.** Two formulations must give the same graph if they differ only in argument order of commutative ops, in sign placement (`-a = b` and `a + b = 0` both become `lhs − rhs = 0`), or in `lap` versus `div ∘ grad`. Algebraic identities are out of scope (non-goal), so M11 tests only such pairs. Otherwise the network has to learn invariances it shouldn't need to.
- **Keep sharing.** Hash-consing makes shared subexpressions shared nodes, which suits message passing.
- **Version the vocabulary.** Op and node-type ids are derived from the registry and versioned (`VOCAB_VERSION`), because a trained model depends on them.
- **Numeric data are not graph nodes.** Data functions (f, samples of ν) go through a function encoder (e.g. values at sensor points, like the DeepONet branch net) and are attached to their symbol node as features. Geometry (meshes, point clouds, signed distance functions) goes through a geometry encoder attached to set nodes. That gives three channels: symbolic structure (GNN), data (function encoders) and geometry (geometry encoders).
- **Batches.** The batch dimension of the tensors is the parameter axis P.

**(b) The problem as objective: `samplers.py` and `losses.py`.** Compile the problem into training losses for a network u_θ.

- **Samplers.** Every `SetNode` gets a sampler: the interior of a `Domain` (from a mesh, or by rejection sampling), `Boundary` and `Part` (from tagged boundary facets), `Product` (by product sampling), `Slice` (by fixing the coordinate). Parameter axes are sampled or enumerated.
- **Network inputs.** The input layer is the declared inputs of the unknown, x and t here, plus the parameter axes of batched symbols. The declared inputs therefore determine the input layer directly.
- **PINN losses.** Each constraint becomes a mean squared residual over samples from its `on` set, with one weight per constraint (configurable, possibly adaptive). Derivatives come from autodiff (`torch.func` or JAX).
- **Inequalities.** Use a penalty, or a complementarity residual such as min(u − ψ, −Δu − f), or a Fischer–Burmeister function.
- **Variational losses from the `WeakProblem`.** Either a variational PINN (test the residual against a finite set of test functions), or Deep Ritz (minimise J(u) when `energy` is present).
- **Essential BCs.** Either as a loss term, or as a hard constraint through the ansatz u_θ = g̃ + φ·N_θ, where φ vanishes on Γ_D (e.g. a distance function). Use the hard constraint whenever a distance function for the part is available.

---

## 8. Worked example (target for milestones M1–M6)

```python
x = Variable("x", dim=2)
Omega = Domain("Omega", ambient=x)
dO = Boundary(Omega)
GD, GN = Part("Gamma_D", dO), Part("Gamma_N", dO)
u  = FunctionSymbol(Variable("u"), x)        # unknown on Omega
f  = FunctionSymbol(Variable("f"), None)     # constant source
g  = FunctionSymbol(Variable("g"), x)        # Dirichlet data on Gamma_D
h  = FunctionSymbol(Variable("h"), x)        # Neumann data on Gamma_N
nu = FunctionSymbol(Variable("nu"), None)    # batched coefficient, constant in x
n = Normal(dO)

problem = Problem(
    constraints=(
        Eq(-div(nu * grad(u, x), x), f).on(Omega),
        Eq(Restrict(u, GD), g).on(GD),
        Eq(dot(Restrict(nu * grad(u, x), GN), n), h).on(GN),
    ),
    partitions=(Partition(dO, (GD, GN)),),
)

task = problem.task(unknown=[u],
                    fixed={f: 1.0, g: 0.0, h: 0.0},
                    varying={nu: nu_samples})
```

Expected report:

```
Signatures
  u  : x × P → ℝ   declared inputs x; coupled to batched nu
  nu : P → ℝ                    batched; declared constant in x (inputs None)
  f  : ℝ                        fixed constant
Structure
  C1: order 2 in x on u; linear; nu in operator part, affine (nu · A0)
  C2: essential BC on Gamma_D
  C3: natural BC on Gamma_N
  partition of ∂Omega fully covered
  decoupled along P → parallel over batch
Classification
  C1: elliptic (order 2, no time derivative); u ∈ H¹
Suggestions
  continuous Lagrange FEM            ← elliptic, u ∈ H¹
  factor A0 once, scale per instance ← nu batched, enters as a scalar factor of the operator
```

---

## 9. Milestones

| # | Content | Done when |
|---|---|---|
| M1 ✅ | Geometry, expressions, constraints, pretty printer | Poisson and heat fixtures build and print |
| M2 ✅ | Task (roles, batch axes), validate, normalize, infer; signature report (the axis pre-pass was dropped; signatures use `evaluated_on`) | golden tests for signatures and shapes pass |
| M3 ✅ | structure: orders, split, linearity, batch placement, coupling graph, inherited batches, decoupled axes | Stokes graph shows the saddle-point block; signatures propagate batch axes; pointwise directions are detected |
| M4 ✅ | classify: PDE type, BC kinds and counts, function spaces | wave, advection, Stokes and obstacle fixtures classified correctly |
| M5 ✅ | Batched reporting (parameter axes; batch placement is in M3) | worked example (Section 8) reports the batch correctly |
| M6 ✅ | suggest and report with rationale | every suggestion lists its evidence |
| M7 | parametrized domains (reference maps) | batched-domain fixture uses the pull-back |
| M8 ✅ | weak_form: pairing, testing, integration by parts, boundary terms | Poisson, heat and Stokes weak forms match hand-derived ones |
| M9 | UFL export | exported Poisson and Stokes problems solve in FEniCS or Firedrake and converge under refinement |
| M10 | samplers and PINN / Deep Ritz losses | a Poisson PINN trains from the compiled loss alone |
| M11 | tensorize | all fixtures convert to `HeteroData`; two equivalent formulations give identical graphs |

**Scope for the first implementation: M1–M6.** M7–M11 are deferred until the analysis core works.

---

## 10. Open questions

**Decided after review:**
- Time lifting uses `Expr.free_axes` directly, not inferred signatures; the planned axis pre-pass was dropped (§6.0).
- No set union is needed for the axis checks. Signatures use unions of axis sets. Closure is not needed in M1–M6.
- Coordinates are plain `Variable`s. Their equality is `Variable`'s name-based rule, so inside one problem `x` means the same x everywhere. The kind comes from `Problem(time=...)` and the Task.
- The symbolic package is parallel to the numeric code. M1–M6 reuse nothing.
- Derivative operators take their axes as arguments: `grad(u, x)`, `lap(u, x)`, `div(v, x)`, `dt(u, t)`.
- `Domain` holds an optional geometry (continuous or a mesh), and its coordinate becomes the ambient. The geometry is excluded from equality, so a task may still bind another mesh in `Task.values`.
- `domain(geometry, name=None)` turns a geometry (continuous or a mesh) into a `Domain` named like the geometry, and a `ProductGeometry` into the `Product` of its factors' domains. It replaces `set_from_geometry`, which took names from the coordinates and rejected meshes.
- The `Literal` node is renamed `Const`.
- Integrals, delays and periodic conditions are in scope: `Integral`, `Shift`, `Periodic` and global constraints (`on=None`). Periodicity is `Periodic` plus a shifted constraint.
- Shapes are checked eagerly where every shape is known, and again by the infer pass for the rest.
- Axes are checked the same way: derivatives and shifts when built, constraints when the `Problem` is built. Coordinates are told apart by their names, because a `Variable`'s `parent` is overwritten by every product it joins.

The questions below are still open.

- Several batched symbols: zip them onto one shared P, or form a product P₁ × P₂? Proposal: zip by default, with an explicit `grid=` option for products.
- Checking sign and definiteness for "elliptic": do it symbolically (e.g. with sympy), or assume it and only flag?
- Closure: an explicit `Closure` set node, or implicit in the subset queries?
- Decided: ∂(Ω × I) is not ∂Ω × I, so a boundary of a product stays a boundary of the product (no normalisation into factors).
- Interoperability: export to sympy for simplification, or to UFL for FEM backends?
- Resolved: `Variable` gets no `kind`. The problem declares its time variable (see §5.1).
- Resolved: function inputs are always declared. `inputs=None` means constant, and nothing about inputs is inferred from usage.
- Time is declared on the problem (`Problem(time=t)`), not inferred and not a role. Mathematically t is just another independent variable. The analysis treats it specially because it is the evolution direction: classification (time versus space derivative order), initial conditions (slices in time), time lifting, and time stepping all depend on it. Steady problems have `time=None`.
- The package exports its user-facing names, so notebooks use `import qewton.equations as eq`. Notebooks live in `equations/notebooks/`.
- Integration-by-parts policy: primal by default, but when should the compiler offer a mixed formulation (flux as an extra unknown in H(div)) or DG (for transport)?
- Resolved: natural BCs written as ∂ₙu although the operator's flux is ν∂ₙu are multiplied by the coefficient automatically, with an info note.
- Trained models depend on the vocabulary ids. How should new operators be handled without retraining: a reserved "unknown op" id, or op embeddings computed from features such as order and linearity?
- Which function encoder for data functions: values at fixed sensor points, Fourier coefficients, or a small neural field?

**Noted for later (from the M3 review):**
- **Component indexing.** Expressions cannot select components of a vector function, so a vector equation is connected to every component of each unknown, and the coupling graph and matching are coarser than they should be (Stokes momentum). Layer 1 (node built): `Index(expr, i)`, written `u[0]` or `A[0, 1]` (a chain, one axis at a time), removes the leading shape axis. Shape rule, free axes, printing, shape inference, signatures and linearity handle it. Still open: the coupling graph does not use it yet, so a component equation still connects to every component of each unknown. Exact edges need to know which operand components each result component depends on (componentwise operators pass the index through, `grad` and `div` do not), so this needs a per-operator rule. Layer 2: named index sets, a `Sum(expr, j, N)` node and constraint families (`v_i = Σ_j a_i b_j` for i = 1..3), with free-index tracking and a choice between expanding to scalar equations and keeping the indexed form. Do this only if symbolic sums over N are needed; until then a Python loop over layer 1 can unroll families.
- **Printing of `dot`:** `a·b` or `⟨a,b⟩`?
- **Tests layout:** mirror the source subfolders (`tests/expr/`, `tests/analysis/`, ...)?
- **Affine versus linear for a constraint:** only terms can be affine today. A constraint with a nonzero source is called `linear`. Should it be `affine`?
- **Coupled functions and roles:** a function coupled to a varying one is not marked varying in its `role`, only through `inherited_batch`.
- **Coupling diagram:** data functions are not linked to sets or coordinates in the picture (a fixed `f(x)` may depend on x). Edges that skip a column pass behind nodes; curved edges or dropping equation-to-set edges are options if it gets too busy.
- **Deferred analysis features:** symbolic periods, batch lifting, distributed and state-dependent delays, partition coverage, mesh-versus-set checks.

---

## 11. Conventions

- All nodes are frozen dataclasses. `FunctionSymbol` is compared by identity (`eq=False`); everything else is compared structurally.
- Never overload `==` on `Expr` to build equations; use `Eq()`.
- Passes never mutate nodes; they write into `AnalysisContext`.
- Every finding and `Suggestion` carries its evidence.
- Every pass gets golden tests against the canonical fixtures.
