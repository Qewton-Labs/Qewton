# Numerical methods: plan

Status: draft (2026-12-18), for discussion and as the brief for implementation.
Scope: how discretizations (FEM, FVM, FDM, ...), solvers, preconditioners,
physics-informed losses and external simulators (FEniCSx, TensorMesh, OpenFOAM,
...) enter Qewton, so that methods are collected once, structured and modular,
independent of the library or backend that computes them. The structure must
make every use case of section 2 possible; only the first phase is built now.
First use case: preconditioned physics-informed operator learning
([TensorPILS][tpils]).

Builds on: [CODE_DESIGN.md](CODE_DESIGN.md),
[equations/architecture.md](../src/qewton/equations/architecture.md),
[equations/backend_coupling_plan.md](../src/qewton/equations/backend_coupling_plan.md),
`graphs/` and `backends/` REQUIREMENTS and DECISIONS, and the mesh hierarchies of
the `GraphNeuralNetwork` branch. "Plan" below means the plan of a graph
(`graphs/plan.py`) unless it says "this plan".

---

## 0. Vision

Qewton couples the strong open-source libraries of numerical computing and
engineering (meshers, discretization libraries, solvers, deep learning
frameworks, simulators, visualization, optimization) so that they can be used
together, and lets users look into every part as deeply as its implementation
allows. The integration pattern, found first for the array backends:

1. **One common language.** Qewton's core types (`Variable`, `Geometry`,
   `DiscreteGeometry`, `DataConfiguration`, tensors on ports, `Problem`,
   `Task`) are what libraries exchange. Each library is connected once to this
   language, not to every other library.
2. **One protocol per capability** (meshing, assembling, solving, rendering,
   tuning, storing), with one adapter per library declaring what it can do,
   how equivalent it is to others, how deeply Qewton can look into it and its
   license.
3. **Transparency as deep as the library allows**: an application shows its
   configuration, an operator library its decomposition, a Qewton
   implementation every step.
4. **Conformance tests per protocol**, so that combinable means combinable.
5. **Optional and lazily imported**, with license boundaries as part of the
   declaration (e.g. GPL libraries as separate processes).

This plan applies the pattern to numerics and discretizations. Meshing (gmsh,
meshio, ...), data and tuning get plans of their own later; it is to be
recorded in `docs/VISION.md` and `CODE_DESIGN.md`.

---

## 1. Rules this plan follows

Collected from CODE_DESIGN.md, the existing DECISIONS and the discussion of
this plan. Every later section satisfies them.

1. **Structure before features.** Every use case of section 2 has a place in
   the structure now; it is built when its phase comes. Nothing is built for a
   later phase in advance.
2. **A method is one concept, its implementations are interchangeable.** A
   method (e.g. a multigrid V-cycle) is defined once; each implementation
   (generic, AmgX, PETSc, ...) declares how far it is equivalent to it, and
   tests check that.
3. **Everything is visible by expanding.** What a node computes and how it is
   differentiated is its inner graph, shown like every GraphNode's. No extra
   reports or mode concepts on top; alternatives are switched by node
   attributes typed as classes, not strings or flag sets.
4. **Existing concepts are generalized, not duplicated**: `FusedGraphNode`,
   `CustomDerivative`, node properties, places and `node.copy()`, protocol parts
   with `Unsupported()`, `Registered` classes, `DataConfiguration` axes,
   `DiscreteGeometry`, `PINNConstraint.reduction`, mesh hierarchies.
5. **Values on edges are native tensors of one array backend** (backends
   DECISIONS). Objects of a library (forms, instantiated spaces,
   factorizations, solver handles, case directories) live in the state of a
   node, never on edges.
6. **Ports do not know where their values come from.** A residual, norm or
   preconditioner works the same whether its input comes from a parameter node
   holding DOFs, a neural network, a neural operator or a library solve.
7. **The plan of a graph is where performance comes from.** Caching,
   compiling, derivatives and batching are decided when planning, by explicit
   passes whose results are data on the plan.
8. **Given before derived.** What can be derived symbolically (a weak form, a
   residual) can also be given explicitly; derivation is the fallback, an
   explicit one is checked against the problem.
9. **Problems are method-neutral.** `Problem` and `Task` say what is solved;
   how is decided by a `Discretization` and by the choice of methods.
10. **Generic implementations are trace-safe**: no decisions on values in
    Python, no data-dependent shapes, loops only through the `control` part.

---

## 2. Use cases

Each row names what the use case needs and where it enters the structure.
Phases are defined in section 13.

| Use case | Needs | Enters through | Phase |
|---|---|---|---|
| TensorPILS Poisson | assembled operator, Dirichlet enforcement on network outputs, multigrid, preconditioned loss | weak residual (7.4), essential conditions (7.5), `numerics/linalg`, norms (9) | 1 |
| Classical solves with preconditioners | `LinearSolve` with a preconditioner node, library implementations | 7.1, 7.7 | 1–2 |
| PINNs with better-conditioned losses | norms as reductions of `PINNConstraint` | 9 | 2 |
| Time-dependent problems (heat, Allen–Cahn) | time schemes incl. IMEX splitting, integrators on the semi-discrete system, scan over steps, stop of gradients between steps (pushforward) | 5.3, 7.10, RU8 `Scan`, a `StopGradient` node | 3 |
| ODEs, neural ODEs, autoregressive rollouts | the same integrators and the same scan, with a right-hand side from a pointwise residual, a network or a surrogate | 7.10 | 3 |
| Koopman methods (DMD, EDMD, learned observables) | a propagator with linear latent dynamics; fitted from snapshot pairs or trained; evaluation at any time in closed form; `eig`, `expm`, `lstsq` in `linalg` | 7.10 (propagators), 7.3, `DataProcessingNode` | 5 |
| Nonlinear problems | Newton with derivative graph (implicit function theorem), Jacobian from the residual kernel, frozen linearization as preconditioner | 7.2, 7.4, 7.8 | 3 |
| Stokes and saddle points | separate fields on ports, block operators, null space (pressure constant), norm-weighted loss, block preconditioners | 5.2, 7.5, 7.6, 9 | 4 |
| Algebraic multigrid and multigrid GNNs | one hierarchy concept: aggregation, transfer operators, shared by solvers and GNN pooling | 5.4 | 4 |
| Operator learning on meshes (GAOT, GNN) | varying meshes per sample, batching as disjoint union, message passing on `sparse` | 6.1, 8.3 | 4 |
| Inverse problems | derivatives through solves with respect to coefficients | 7.2 | 5 |
| Shape optimization | coordinates as data, assembly differentiable in coordinates, mesh deformation by a solve | 5.5 | 5 |
| Hybrid FE + network | initial guesses, learned correction, learned closures inside a residual | rule 6, 7.4, 7.8 | 5 |
| Learned preconditioners | a preconditioner with trainable nodes; nonlinear ones need flexible Krylov; training through the unrolled solve | 7.6, 7.2 | 5 |
| Parameter sweeps, UQ | operators batched over parameters, affine decomposition | 8.3 | 2–3 |
| Eigenvalue problems | generalized eigenproblem formulation, eigensolver methods with preconditioners, eigenpair derivatives | 4, 7.8 | 6 |
| Contact, obstacle | complementarity formulations, multipliers on boundary spaces, semismooth Newton / active sets | 4, 5.2, 7.8 | 6 |
| Transport with shocks | DG and FVM spaces, numerical fluxes and limiters as schemes, explicit Runge–Kutta, adaptive steps | 5.3, 7.8 | 6 |
| Multiphysics coupling | partitioned: loop of solvers with interface projections and fixed-point acceleration; monolithic: block operators; external: preCICE | 5.6, 7.8, RU8 `Loop` | 6 |
| FVM, FDM, FCM, VoF | discrete spaces, schemes, embedded geometry | 5 | 6 |
| OpenFOAM | application-level node, job pools, materialized outputs | 6.2, 8.2 | 6 |
| Large 3D meshes | matrix-free residual kernel, chunked quadrature, mixed precision, GPU multigrid | 7.4, 7.9, 5.4 | 7 |
| Multi-GPU | partitioned DOF geometries, halo exchange, domain decomposition preconditioners | 5.1, 6.1 (from the separate multi-GPU work), 7.8 | 7 |
| Adaptive refinement | local error estimators, refinement, transfer between meshes, planning anew per mesh | 7.4, 5.4, 8.4 | 7 |

---

## 3. Layers

| Layer | Answers | Package |
|---|---|---|
| Problem | what is solved, what varies | `equations` (model, analysis) |
| Formulation | the problem rewritten for a kind of method | `equations` (templates, compile) |
| Discretization | how unknowns are represented and operators approximated | `discretizations` (new) |
| Method | which algorithm (solver, preconditioner, norm, assembly) | `numerics` (new) |
| Implementation | which code computes it (generic or a library) | `numerics`, `backends/discretization` |
| Array backend | which tensors and ops | `backends` |
| Execution | when it runs, what is cached, compiled, differentiated | `graphs` (planning) |

`equations` and `discretizations` hold no framework code; `numerics` uses
backends only through their protocols; framework and library code lives in
`backends` only.

```
src/qewton/
├─ equations/              Problem, Task, analysis (as today)
│   ├─ templates/          NEW: EquationTemplate and predefined equations
│   └─ compile/            formulations per target (weak form exists)
├─ discretizations/        NEW: DiscreteSpace, Scheme, TimeScheme, Discretization (specs)
├─ geometries/             + DofGeometry, EmbeddedGeometry, hierarchies (from the GNN branch)
├─ backends/               array backends: + parts sparse, control, grad.linear_solve
│   └─ discretization/     replaces backends/fem: families and libraries
│       ├─ common/         mesh, discrete space, solve, export
│       ├─ fem/            form                    → fenicsx, tensormesh
│       ├─ fvm/            case, terms, schemes    → openfoam
│       └─ fdm/            stencils                → generic
├─ numerics/               NEW: methods as GraphNodes, implementations, conformance
│   ├─ linalg/             sparse operators, Krylov, preconditioners, multigrid
│   ├─ nonlinear/          Newton, active sets, fixed-point acceleration (later)
│   ├─ eigen/              eigensolvers (later)
│   ├─ time/               time integrators for PDEs and ODEs (later)
│   ├─ assembly/           weak residual kernel, FDM stencils, projections, essential conditions
│   ├─ norms/              discrete norms: losses and error metrics
│   └─ conformance/        equivalence and property tests of all implementations
├─ graphs/
│   └─ planning/           the plan of a graph as explicit passes (from plan.py)
├─ constraints/            PINNConstraint and MetricConstraint take norms as reductions
├─ analyzers/              + conditioning (Lanczos)
└─ fingerprint/            approaches across methods
```

---

## 4. Equations: templates and formulations

**Pipeline.**

```
Problem + Task ──► Formulation (per target) ──► + Discretization ──► lowering ──► nodes
                    given by the template,          (choices)        (backend)
                    else derived by compile
```

**Targets** (`FormulationTarget`, one class each):

| Target | Result | Methods | Derivable |
|---|---|---|---|
| `WeakFormTarget` | `WeakProblem` (exists) | FEM, FCM, DG, and the weak residual of networks (7.4) | yes (M8) |
| `ConservationFormTarget` | face fluxes per term (time, convection, diffusion, source) | FVM, VoF | yes, by Gauss over cells |
| `StencilTarget` | strong form with derivatives as stencils | FDM, spectral collocation | yes |
| `PointwiseTarget` | pointwise residual for autodiff | PINN (M10, B5) | yes |

The weak form serves FEM solves and physics-informed losses alike: the weak
residual kernel (7.4) evaluates it for any source of trial values. The earlier
distinction between a residual on DOFs and a residual of a network is gone.

Problem kinds the targets must express later (no code now): a generalized
eigenproblem gives two bilinear forms (`a`, `m`) and a normalization;
complementarity (`Complementary`, the `obstacle` fixture) gives a weak form with
a constraint set, or a mixed form with a multiplier on the contact boundary;
interface and coupling conditions (the `transmission` fixture) give forms on
interfaces. `compile` reports these as not compiled today; the targets keep
room for them.

Mappings to external solvers (e.g. OpenFOAM's `laplacianFoam`) are no target
of `equations`: they live in the backend (section 6).

**`EquationTemplate`** (a `Registered` class): a predefined equation as one class.

```python
class Poisson(EquationTemplate):
    def __init__(self, with_neumann: bool = True): ...
    def problem(self) -> Problem: ...                                # required
    def weak_form(self, task, discretization) -> WeakProblem: ...    # optional
```

- The base class implements every target by deriving it (`weak_form` calls the
  compiler, ...). Overriding a method gives the formulation explicitly.
- An explicit formulation is checked against `problem()`: compared with the
  derived one where derivation succeeds (normal form of `expr/monomials.py`),
  else at least unknowns and essential conditions. A mismatch is an error.
- A subclass that overrides `problem()` gives its explicit formulations again
  or declares that it keeps them; otherwise the check above fails.
- Templates are found by identity (the user or the frontend picks one).
  Recognizing a hand-written problem as a template by its normal form is a later
  step.
- `fixtures.py` becomes the first set of templates.
- With FEniCSx, all three ways stay open: a derived `WeakProblem`, an explicit
  one from a template, or a native UFL form given to the backend directly
  (outside `equations`, unchecked).

**What `compile` holds**: the mechanics of the transformations (integration by
parts, Gauss over cells, splitting into implicit and explicit terms, and the
symbolic time discretization `discretize_time` for libraries that solve whole
steps, 7.10). The choices are in the `Discretization`; results can come from a
template.

**Analysis additions.**

- `batch_placement` distinguishes where a varying function enters: source only,
  operator (affine or not), boundary values, boundary location, geometry with
  fixed topology, geometry with new mesh (8.3).
- The function space guessed by the classification (`Sobolev(k)`, `HDiv`, ...)
  is checked against the chosen discrete space (5.1).
- Its findings become properties of the operators built from the problem:
  symmetric or not, saddle point, null spaces (the existing note on unknowns
  that are only differentiated and never fixed gives the constants) (7.5, 7.6).

---

## 5. Discretizations

### 5.1 Geometry, discretization and spaces

| Concept | Answers | Package |
|---|---|---|
| `Geometry` | where is the domain | `geometries` |
| `DiscreteGeometry` | at which points (and cells) | `geometries` |
| `Discretization` | how unknowns are represented and operators approximated | `discretizations` |

Three concepts of space, each with one name:

| Concept | What it is | Where |
|---|---|---|
| `FunctionSpace` | the continuous space the problem needs: H¹, H(div), L² | `equations` (exists) |
| `DiscreteSpace` | a choice approximating it, independent of any mesh: `Lagrange(2)` | `discretizations` (replaces `FunctionSpaceType`) |
| instantiated space | a `DiscreteSpace` on a geometry, with DOF numbering | object of the library, state of a node |

Each `DiscreteSpace` class declares the `FunctionSpace` it conforms to; the
analysis reports an unsuitable choice.

**DOF numbering** is not part of a spec. It arises when a library (or a
generic implementation) instantiates a space on a geometry, and is exposed as a
`DofGeometry`: the `DiscreteGeometry` of the DOF points in DOF order. `GeometryAxes`
of ports refer to it, so two libraries numbering differently are told apart by
matching, and a projection converts explicitly. A `DofGeometry` knows the
geometry it was built on and its relation to other DOF geometries of that
geometry (the P1 DOFs are a subset of the P2 DOFs), so a network giving all
fields on the P2 points can be split by selection nodes (TensorPILS Stokes).

A `DofGeometry` may later be **partitioned** (owned and ghost DOFs per device)
for multi-GPU runs; nothing else in this plan assumes one device holds all DOFs.

### 5.2 Specs

A spec describes a choice without computing anything: a frozen, `Serializable`
class compared by value. `LinearSolverOptions` and `FunctionSpaceType` are
specs already.

```python
# discretizations/spaces.py
class DiscreteSpace(Serializable):
    """How the values of one unknown are represented."""
    conforms_to: ClassVar[type[FunctionSpace]]
    dof_entities: ClassVar[tuple[Entity, ...]]

@dataclass(frozen=True)
class Lagrange(DiscreteSpace): order: int | HyperParameter = 1
@dataclass(frozen=True)
class DiscontinuousLagrange(DiscreteSpace): order: int | HyperParameter = 0
@dataclass(frozen=True)
class RaviartThomas(DiscreteSpace): order: int = 1
@dataclass(frozen=True)
class CellAverage(DiscreteSpace): ...                          # FVM, VoF
@dataclass(frozen=True)
class GridValues(DiscreteSpace): staggering: Staggering = Staggering.NONE   # FDM, MAC
@dataclass(frozen=True)
class Modes(DiscreteSpace): n: int                             # spectral

# discretizations/discretization.py
@dataclass(frozen=True)
class Discretization(Serializable):
    geometry: DiscreteGeometry
    spaces: Mapping[Variable, DiscreteSpace]
    on: Mapping[Variable, DiscreteGeometry] = field(default_factory=dict)  # default: geometry
    schemes: Mapping[TermKind, Scheme] = field(default_factory=dict)
    conditions: Mapping[str, Enforcement] = field(default_factory=dict)   # per essential condition
    time: TimeScheme | None = None
    markers: Mapping[str, Marker] = field(default_factory=dict)           # Part → mesh marker
```

```python
Discretization(mesh, spaces={u: Lagrange(2), p: Lagrange(1)}, time=BDF(2))     # Taylor–Hood
Discretization(mesh, spaces={u: Lagrange(1), lam: Lagrange(1)},
               on={lam: contact_boundary})                                     # contact multiplier
```

Unknowns live on their own geometries where needed: multipliers on a boundary
part, interface unknowns, coupling fields. Fields stay separate on ports (one
port per unknown, components on `FeatureAxes`); operators between fields are
blocks (7.6). Orders may be `HyperParameter`s, so tuners and the fingerprint can
choose them; the frontend builds forms from the specs by introspection.

### 5.3 Schemes and time schemes

Schemes are spec classes per term kind or per condition:

| Kind | Examples |
|---|---|
| quadrature | `Quadrature(order)`, `CutCellQuadrature(depth)` (FCM) |
| nonlinear terms | `AtQuadrature()`, `Interpolated()` (group FEM: TensorPILS Allen–Cahn evaluates u³ nodally and applies the mass matrix) |
| convection, fluxes | `Upwind()`, `LimitedLinear(limiter)`, `Rusanov()`, `HLL()` |
| limiters | `Minmod()`, ... (DG, FVM with shocks) |
| essential conditions (`Enforcement`) | `Strong()` (mask or lift on DOFs; distance-function ansatz for networks), `Penalty(weight)`, `Nitsche(gamma)`, `Multiplier()` |

Time schemes are their coefficients as data, so one spec serves every consumer
(7.10): a Runge–Kutta method is its Butcher tableau, a multistep method its
coefficients.

| Class | Data | Use |
|---|---|---|
| `RungeKutta(tableau)` | Butcher tableau; named ones as constants (`FORWARD_EULER`, `RK4`, `SSPRK3`, `BACKWARD_EULER`, DIRK tableaux) | explicit and implicit one-step methods, transport with shocks |
| `Theta(theta)` | a one-stage tableau | backward Euler, Crank–Nicolson |
| `Multistep(alpha, beta)` with `BDF(order)` | multistep coefficients | stiff problems |
| `IMEX(implicit, explicit, implicit_terms)` | two tableaux and the terms treated implicitly | per-term splitting, e.g. the convex–concave splitting of Allen–Cahn (cubic term implicit, linear term explicit) |
| `Adaptive(scheme, embedded, controller)` | an embedded pair and a step-size controller | error- or CFL-controlled steps |

### 5.4 Hierarchies

Multigrid solvers and multigrid GNNs need the same concept: a sequence of
levels with transfer operators. The `GraphNeuralNetwork` branch builds it already
(`Mesh.hierarchy`, `Level` with `cluster` and `cluster_size`, greedy aggregation
on protocol ops). One concept, implemented once:

- **Levels** come from aggregation of a graph (mesh edges for GNNs, strong
  connections of a matrix pattern for algebraic multigrid; the same
  `greedy_aggregation`), from coarsening a grid, or from a mesh hierarchy of a
  library.
- **Transfers** are `SparseAxes` operators: piecewise constant from `cluster`
  (tentative prolongation, GNN pooling), smoothed (smoothed aggregation),
  interpolation (geometric multigrid). Restriction is the transpose.
- Coarse operators are Galerkin products, linear in the fine values (8.3).

Adaptive refinement adds levels in the other direction; transfer of solutions
between them uses the same operators.

### 5.5 Coordinates as data

A `DiscreteGeometry` holds topology and reference coordinates. Assembly nodes
take the actual coordinates as an input port, which defaults to the reference
(`CONSTANT`, so cached). Shape optimization connects a deformation node (e.g.
a harmonic extension solve of a boundary displacement) instead; the
coordinates are then `PER_STEP` and assembly is differentiated in them.
Remeshing cuts derivatives; it belongs to adaptivity (8.4), not to shape
gradients.

### 5.6 Methods in this structure

| Method | Discretization |
|---|---|
| FEM | `Lagrange`, `RaviartThomas`, ... on a mesh |
| DG | `DiscontinuousLagrange` with fluxes and limiters |
| FVM, VoF | `CellAverage` with convection schemes; VoF is a transport equation of the volume fraction in `equations` plus a compressive scheme |
| FDM | `GridValues` on a grid |
| spectral | `Modes` |
| FCM | `Lagrange` on an `EmbeddedGeometry(background, domain)` (indicator from the domain's `contains`) with `CutCellQuadrature` |
| coupling | fields on interface geometries; non-matching meshes joined by projections |

Kept apart, so no flat list of "methods" arises: discretization (spaces,
schemes), geometry representation (body-fitted, grid, embedded: `geometries`),
model of an interface (VoF, level set, phase field: `equations`), solution
algorithm (Newton, PISO/SIMPLE, Krylov, multigrid: `numerics`).

**Neural networks** are no `DiscreteSpace`: a network holds trainable weights
(a node, not a spec), is no linear space with DOFs, and has a path of its own
already (samplers, `PINNConstraint`). Rule 6 makes the common framework anyway:

| Values from | With a norm and an optimizer this is |
|---|---|
| a parameter node holding the DOFs | a classical iteration (gradient descent on ½‖P(Au−b)‖² is preconditioned Richardson) |
| a network evaluated at points | a PINN |
| a neural operator giving DOFs | physics-informed operator learning |
| a library solve plus a learned correction, a network as initial guess or as a closure inside a residual | hybrid methods |

---

## 6. Backends

### 6.1 Array backends: new protocol parts

| Part / op | Content | JAX | torch |
|---|---|---|---|
| `sparse` | a pattern (index tensor) with values `[..., nnz]`: matvec, gather, scatter-add, diagonal, transposed pattern, a fixed Galerkin map; also message passing of GNNs | `segment_sum` or BCOO | `index_add_`, CSR |
| `control` | `fori_loop`, `while_loop`, `scan` | `lax.*` | Python loops |
| `grad.linear_solve` | a linear solve differentiated implicitly (adjoint) | `lax.custom_linear_solve` | `autograd.Function` |
| `grad.root` (later) | a nonlinear solve differentiated implicitly | `lax.custom_root` | `autograd.Function` |
| `comm` (later) | halo exchange and reductions over partitions | from the separate multi-GPU work | from the separate multi-GPU work |

A backend without an op declares it `Unsupported()` (TF will for most of
`sparse`). Ops are tested once against the reference like every part (R1, R2).

### 6.2 Discretization backends (replaces `backends/fem`)

`FEMBackend` becomes one family of `DiscretizationBackend`. Its parts become
protocol parts in the style of the array backends; `NotImplementedError` of
today's TensorMesh backend becomes `Unsupported()`.

| Family | Parts | Libraries |
|---|---|---|
| all (`common`) | mesh, discrete space (instantiate a `DiscreteSpace`, give its `DofGeometry`), solve (handles, `LinearSolverOptions`), export (fields and assembled systems as tensors) | — |
| `fem` | form | FEniCSx, TensorMesh, generic |
| `fvm` | case, terms, schemes | OpenFOAM |
| `fdm` | stencils | generic |

`FunctionSpaceBackend` becomes `DiscreteSpaceBackend`; its table
`function_space_names` is keyed by `DiscreteSpace` classes
(`spaces = {Lagrange: "continuous_lagrange"}`); a space not in it fails at
setup. A library declares:

- its **array backend**: the backend of the values on the edges of its nodes
  (TensorMesh: torch; FEniCSx: NumPy views on PETSc vectors; OpenFOAM: NumPy
  read from fields). `comp = TorchBackend` is replaced by this declaration. The
  dtypes of the data configurations check it (R6); conversions are explicit
  nodes (R17);
- its **translations of methods** it computes itself: tables from method
  classes to native settings (`preconditioners = {AlgebraicMultigrid:
  {"pc_type": "hypre"}}` for FEniCSx);
- for applications, its **mappings to external solvers**: a table from
  `EquationTemplate` classes to solver applications and dictionary entries
  (`OpenFOAMBackend.solvers = {Poisson: LaplacianFoam(...)}`).

How deeply a library is integrated is a description, not a class; it follows
from the properties of its nodes:

| Integration | Qewton sees | Expandable | Differentiable |
|---|---|---|---|
| application | a whole solver run: configuration in, fields out | shows its configuration | with an attached adjoint (e.g. DAFoam) |
| operator | matrices and residuals; solve, preconditioner and loss are Qewton's | assembly → solve | through derivative graphs |
| kernel | everything on protocol ops | fully | natively |

**Solver handles** (`create_linear_solver`, `solve`) stay the way libraries solve,
but are no second path next to the graph: they are the library's
implementation of the `LinearSolve` node (7.1).

**OpenFOAM** enters as an application only, through [foamlib][foamlib] (case
files, async and Slurm runs; no C++ bindings). Its nodes are not `TRACEABLE`,
`REPLAYABLE` when every run works in a fresh cloned case, batched over parallel
jobs and materialized (8.2). **preCICE** (coupling of external solvers) enters
the same way: an OpenFOAM case with its preCICE adapter is an application node;
a Qewton graph can take part through the preCICE Python bindings.

**C++ libraries without Python API** (e.g. Gascoigne) need bindings exposing
vectors through the buffer protocol (CPU) or DLPack (GPU); they then behave like
FEniCSx.

---

## 7. Numerics: methods as GraphNodes

### 7.1 Methods and implementations

**A method is a GraphNode whose inner graph is its generic reference
decomposition** on protocol ops (e.g. `VCycle`: smooth → residual → restrict →
coarse level → prolong → smooth; levels and sweeps are fixed, so it is a static
DAG).

**Implementations generalize `FusedGraphNode.fused`.** `fused: bool` becomes
`implementation: Implementation | None` (None runs the inner graph). An
`Implementation` is a class with the properties it gives the node
(`TRACEABLE`, backend, device, batched) and its equivalence to the inner graph:

| Equivalence | Meaning | Example |
|---|---|---|
| `EXACT` | same arithmetic, equal up to rounding | fused torch V-cycle; assembled matrix × DOFs for a linear weak residual |
| `ALGORITHMIC` | same algorithm, internal choices differ | AMG of AmgX, pyamg, PETSc |
| `FUNCTIONAL` | same mathematical object, other algorithm | LU vs PCG for A⁻¹b, up to tolerance |

What suffices depends on the use: a solve result accepts `FUNCTIONAL`; an
operator used inside a loss (a preconditioner) accepts only `EXACT`, or
`ALGORITHMIC` when declared by the user. Planning checks this and raises.

### 7.2 Derivatives

**Derivative rules generalize `CustomDerivative`.** The rule may be an inner
graph (the *derivative graph*) instead of a Python `vjp`, built from ordinary
nodes, so it is differentiated again (higher orders). A `LinearSolve` shows two
graphs: its decomposition (e.g. PCG with its preconditioner) and its derivative
graph (`LinearSolve(Aᵀ, ḡ, Pᵀ)` and the outer product for the matrix values). A
`NonlinearSolve` has the same with the transposed Jacobian (implicit function
theorem). Setting `custom_derivative = False` differentiates through the
decomposition instead; training a learned preconditioner through the unrolled
iterations uses exactly that. Differentiating through an iteration with a
tolerance gives the derivative of the truncated algorithm; the implicit rule is
accurate only for a converged solve, so solve nodes return their residual norm
as an output. Gradients through limiters and active sets are subgradients;
nodes with such steps say so in their docstring.

### 7.3 Operators on edges

- Assembled matrices are tensors: values `[batch, nnz]` with a new axes kind
  `SparseAxes(pattern, rows: GeometryAxes, cols: GeometryAxes)`; dense
  operators have two `GeometryAxes` (a list is allowed already). Small
  couplings between variables use two `FeatureAxes`. No separate operator
  configuration: caching, batching, materializing and conversion apply as to
  any data.
- Matrix-free operators (a V-cycle, a factorization, AmgX, a matrix-free
  residual) are nodes, not values. The same preconditioner in a solve and in a
  loss is one node at two places (`node.copy()`, shared state). Factorizations
  and hierarchies are state set up in `build`.
- Library matrices (TensorMesh `SparseMatrix`, PETSc, OpenFOAM's LDU
  addressing) export to `SparseAxes` values.

### 7.4 The weak residual kernel

One method evaluates a weak form for any source of trial values (rule 6):

```
trial values and gradients at quadrature points  ──►  WeakResidual(form, test space)  ──►  r_i
   from DOFs:     SpaceEvaluation (basis tables)          r_i = Σ_cells Σ_q w_q [F(u,∇u,x)·∇φ_i + s(u,∇u,x) φ_i]
   from a network: the network and derivative nodes            (+ boundary terms)
```

- With trial = test space it is the FEM residual (TensorPILS); with a network
  as trial it is a variational PINN residual (dual-norm losses).
- Implementations: matrix-free at quadrature points (generic; large 3D), and
  assembled `A u − b` for linear forms (`EXACT`), and library assembly.
- Nonlinear terms follow their scheme (`AtQuadrature`, `Interpolated`).
- Its Jacobian with respect to the DOFs is assembled from the derivative of the
  integrand at the quadrature points (consistent tangent); a frozen
  linearization (Allen–Cahn preconditioner) is that Jacobian at a reference
  state.
- Cellwise contributions give residual-based error estimators (adaptivity).

### 7.5 Essential conditions and null spaces

How an essential condition is enforced is chosen per condition in the
`Discretization` (`Enforcement` schemes, 5.3). Only `Strong` and gauges need
nodes of their own; the other enforcements are terms or fields:

| Enforcement | On DOFs | For networks |
|---|---|---|
| `Strong` | nodes below | `DistanceAnsatz` node below |
| `Penalty` | a term of the weak form | a `PINNConstraint` on the boundary points (as today) |
| `Nitsche` | boundary terms in the weak residual kernel | boundary terms in the weak residual kernel |
| `Multiplier` | an unknown on the boundary geometry and a block of the operator | an unknown on the boundary points |

The nodes:

| Node | In | Out |
|---|---|---|
| `ConstrainedDofs` | the `DofGeometry`, the boundary parts of the condition (setup) | a mask `[N]`, or `[B, N]` where the location varies per sample |
| `ImposeValues` | values `[B, N, C]`, prescribed values `[B, N_D, C]` (interpolated from g onto the constrained DOFs), the mask | values with the constrained DOFs replaced (lifting) |
| `FreeRows` | a residual `[B, N, C]`, the mask | the residual zero on constrained rows |
| `ConstrainOperator` | operator values `[B, nnz]`, the mask | constrained rows and columns zero, unit diagonal; the pattern is kept, so it batches and multigrid applies unchanged |
| `DistanceAnsatz` | network values N(x), points x, an extension g̃(x), a distance φ(x) | u = g̃ + φ·N; φ comes from the geometry |
| `Gauge` | values `[B, N]`, weights (e.g. lumped mass) | values without the null-space component (TensorPILS Stokes subtracts the mass-weighted mean of the pressure) |

Keeping full sizes (masks instead of condensation) is the default: sizes stay
fixed when the location of conditions varies, and caching and batching apply
unchanged. Condensation to the free DOFs is an implementation of a
`LinearSolve` (library handles do it), not a separate path. Gradients through
`ImposeValues` vanish on constrained DOFs, as they should: the network is not
trained where its value is overwritten.

Null spaces (pressure constant, pure Neumann) are properties of the operator,
from the analysis. They give `Gauge` nodes and deflation in Krylov methods.

**In the pipeline**, TensorPILS Poisson becomes:

```
setup (CONSTANT, cached):
  ConstrainedDofs ──► mask
  g ──► Interpolate ──► prescribed values
  assembled A ──► ConstrainOperator(mask) ──► GeometricMultigrid ──► P

every step:
  f ──► FNO ──► DofOrder ──► ImposeValues(mask, prescribed) ──► u
  u, f ──► WeakResidual ──► FreeRows(mask) ──► Preconditioned(P) ──► loss constraint
  u, reference ──► difference ──► MassNorm ──► error metric
```

Lowering builds these nodes from the formulation and the `Discretization`, in
the style of the existing PINN pipeline (`graphs/pipelines`); a user can also
place them by hand. Mask, prescribed values and constrained operators are
`CONSTANT` or `PER_SAMPLE`, so they are computed once (8.2).

### 7.6 Operator properties and blocks

Operator nodes declare mathematical properties: `LINEAR`, `SYMMETRIC`,
`POSITIVE_DEFINITE`, `SADDLE_POINT`, and their null space. Assembled operators
take them from the formulation and the analysis; preconditioners declare them.
Planning checks every use:

| Use | Requires |
|---|---|
| conjugate gradients | operator and preconditioner symmetric positive definite, preconditioner linear |
| `Preconditioned` norm (½‖P r‖²) | operator positive definite, P linear |
| `NormWeighted` norm (½ rᵀ P r) | P symmetric positive definite |
| a nonlinear (e.g. learned) preconditioner | flexible Krylov (FGMRES, flexible CG) |

Block operators map pairs of fields to `SparseAxes` operators (e.g. `K_uu`, `B`,
`Bᵀ` of Stokes). Monolithic packing exists only inside implementations that
need it (library solves). Block preconditioners (`BlockDiagonal`, Schur
approximations, SIMPLE) work on blocks.

### 7.7 Preconditioners as an example

One class per method, e.g. `Jacobi`, `GeometricMultigrid`,
`AlgebraicMultigrid(strength, smoother, sweeps)`, `BlockDiagonal(blocks)`. Its
parameters are the method; its implementations differ by use:

| Use | Implementation of the preconditioner |
|---|---|
| inside a loss (torch, JAX) | generic inner graph, or a fused generic one; AmgX only if declared |
| inside a `LinearSolve` computed by Qewton | any, chosen by properties and conformance timings |
| inside a `LinearSolve` computed by FEniCSx | PETSc's own, through the FEniCSx translation table (`ALGORITHMIC`) |

When a `LinearSolve` runs in a library, its preconditioner node is not run by
Qewton: the library implementation reads it as configuration and translates it.
A method without a translation fails at setup. A preconditioner computed by
PETSc cannot serve inside a torch loss; planning rejects that combination.

### 7.8 Contents

First phase in bold; the rest is where later phases add methods.

- `linalg`: **sparse operator nodes**, **Jacobi**, **geometric multigrid with
  Galerkin coarse operators**, **PCG**, MINRES, GMRES, flexible Krylov,
  algebraic multigrid by smoothed aggregation on the shared hierarchy (pyamg,
  AmgX, PETSc as implementations), block preconditioners, domain decomposition
  (block Jacobi, additive Schwarz with a coarse level), spectral preconditioner
  (diagnostics).
- `nonlinear`: Newton with line search, semismooth Newton and primal-dual
  active sets (contact), fixed-point iteration with acceleration (Aitken,
  IQN-ILS) for partitioned coupling.
- `eigen`: Lanczos, LOBPCG (with multigrid as preconditioner); the conditioning
  analyzer uses Lanczos; SLEPc and SciPy as implementations.
- `assembly`: **weak residual kernel**, **essential conditions**, FDM stencils,
  space evaluation, projections between discrete spaces (also between
  non-matching interface meshes).
- `norms`: section 9.

**Conformance** (`numerics/conformance`): one test suite per method runs every
registered implementation on reference problems and checks its declared
equivalence with tolerances per dtype, plus properties: symmetry, definiteness,
and linearity `P(c r) = c P(r)` over many decades of `c` (finds absolute
tolerances inside a preconditioner). It extends the existing rule "each
`FusedGraphNode` subclass is tested to compute the same both ways". Its
timings feed the choice of implementation.

### 7.9 Precision

A method node may declare the dtype it computes in (e.g. a coarse solve or a
reference solve in Float64, applications of a V-cycle in Float32). Casts are
explicit nodes the plan inserts at its boundaries; within one backend this does
not count as mixing backends. It follows the precision policy of R14 and R18.

### 7.10 Time integration (PDEs and ODEs)

One concept for every evolution in a `TimeVariable`: an integrator advances a
**semi-discrete system** `M u' = F(t, u)` (method of lines).

| Problem | M | F |
|---|---|---|
| PDE after spatial discretization | the mass operator (`EXACT`ly the identity for FDM and lumped mass) | the weak residual kernel (7.4), with essential conditions |
| ODE (no spatial coordinate) | identity | the pointwise residual (`PointwiseTarget`) |
| neural ODE | identity | a network |
| a saddle point in time (Stokes, incompressible flow) | singular: a DAE | as for PDEs; needs implicit or index-reducing schemes |

- **Integrator nodes** (`numerics/time`): one GraphNode per family (Runge–Kutta,
  multistep, IMEX), configured by the scheme spec (5.3). Its inner graph is one
  step: the stages, each calling the subgraph of F (and solving with M and the
  Jacobian for implicit stages, through `LinearSolve`/`NonlinearSolve`).
- **Trajectories** are a `Scan` (RU8) over the steps; the output carries the
  time points as `GeometryAxes` of a time geometry, so it is data like any
  other (plots, product geometries space × time, comparison with references).
- **The time role comes from the `TimeVariable`**: the analysis knows which
  coordinate evolves (`Problem.time`); space-time PINNs keep treating time as a
  coordinate and need no integrator.
- **Autoregressive rollouts** of surrogates use the same `Scan`, with a
  surrogate step instead of a scheme step; the pushforward trick of TensorPILS
  Allen–Cahn is a `StopGradient` node in the loop body.
- **Two implementations of one scheme spec**: numerically by the integrator
  node, or symbolically by `discretize_time` (4), which turns each step into a
  stationary problem for libraries that solve whole steps (FEniCSx handles,
  OpenFOAM). Both read the same tableau or coefficients.
- **Derivatives** through a trajectory differentiate the steps (discrete
  adjoint by the derivative graphs of the solves inside); checkpointing and
  continuous adjoints are implementations added later.
- **Adaptive steps** are a `while_loop` with a maximum number of steps; outputs
  at requested times come from the dense output of the scheme, so sizes stay
  fixed.

**Trajectories and propagators.** What all time-dependent methods share is
their output, not how they produce it (rule 6): a **trajectory** is values on a
time geometry (`GeometryAxes` over time points). Producers are free:

| Producer | How it reaches a time t |
|---|---|
| integrator node | steps of a scheme in a `Scan` |
| surrogate rollout | learned steps in a `Scan` |
| Koopman propagator | encode, advance linearly in a latent space, decode |
| space-time model (PINN, space-time operator) | evaluates t as a coordinate |

A **Koopman propagator** is a GraphNode `encode → advance → decode`:

- *encode* and *decode* are observables: the identity or a POD basis (DMD), a
  dictionary of features (EDMD), networks (learned Koopman autoencoders).
- *advance* applies a latent operator K (discrete time, a step in a `Scan`) or
  a generator L (continuous time, `exp(tL)` evaluated at any requested times
  without stepping). K and L act on `FeatureAxes` (7.3); their
  parametrization (dense, eigendecomposition, constrained to stable spectra)
  is a choice of the node.
- *fitting*: DMD and EDMD fit K by least squares from snapshot pairs, as a
  `DataProcessingNode` like `PCANode` (`fit`); learned observables train by
  gradients; both may combine.
- *inputs*: parameters and controls enter as further inputs of *advance*
  (DMD with control, parametric Koopman).
- *physics*: for a linear semi-discrete system the generator is `M⁻¹F` itself
  and its Koopman modes are eigenvectors (`numerics/eigen`); for nonlinear ones
  a consistency loss between L and F uses the norms of section 9.

`linalg` gains `eig` (complex results), `expm` and `lstsq` when this phase
starts; complex dtypes exist already. A DMD spectrum is also a measure for the
fingerprint, next to the POD measure.

---

## 8. Graphs: planning

### 8.1 Passes and their decisions

Planning becomes a sequence of passes (`graphs/planning/`, one module and one
DECISIONS section each). Each pass makes decisions and keeps them as data on the
`Plan`, for tests and for the frontend to show (regions outlined, cached places
marked, derivative paths highlighted):

| Pass | Decides | Data on the plan |
|---|---|---|
| expand | the steps: places, inner graphs, implementation per node | steps (exists), implementation per step |
| states and keys | which state each step reads and writes, random keys | exists |
| derivatives | how each derivative is computed: path and mode, derivative graphs | `DerivativeStep`s (exists) |
| checks | operator properties and equivalence against their uses (7.1, 7.6) | none (raises) |
| variability and caching | what runs once, what is materialized, what every run | variability per place, cached places |
| regions | which steps are compiled together | `Region`s (exists) |
| later | control flow (RU8), casts and devices, job pools, partitions | per pass |

Caching comes before regions: a cached place behaves like a step without
inputs, which regions already read as inputs. Overrides are node properties or
node attributes, never global switches.

### 8.2 Variability and caching

| Variability | Depends on | Handling |
|---|---|---|
| `CONSTANT` | nothing that varies | evaluated once at setup |
| `PER_SAMPLE` | the identity of a data sample only | materialized as a data source |
| `RANDOM` | random draws (`RANDOM` nodes) | never cached |
| `PER_STEP` | trainable parameters, states (`STATEFUL`) | every run |

Propagated from sources (maximum of the inputs), derived from existing node
properties. Hyperparameter values are no variability but part of the cache key.

**Materializing**: a `PER_SAMPLE` place is evaluated over the dataset once and
stored (memory or HDF5); the plan replaces the steps before it by a data node
reading the stored dataset. Lazily filled per sample as an alternative. The
cache key hashes the structure of the steps before the place, node
configurations, hyperparameter values, a fingerprint of the source data, the
`EvaluationPhase` where nodes differ by it, and library versions. A node
declaring neither `REPLAYABLE` nor `RANDOM` honestly stays uncached. Fitting
(`DataProcessingNode.fit`) runs on the training split before anything after it
is materialized. A user can also materialize a port explicitly, defining a new
data source. Reference solutions for training and testing (TensorPILS builds
them by direct solves in Float64) are materialized the same way.

### 8.3 Batching operators

Fixed pattern, values `[B, nnz]`. Strategies by what varies (from
`batch_placement`):

| Varies | Rebuilt | Batched as |
|---|---|---|
| source, Dirichlet values | right-hand side | one operator, many right-hand sides |
| affine parameter | nothing | `θ [B, Q] @ values [Q, nnz]` |
| coefficient field, Robin/Neumann coefficients | values | per sample, or the disjoint union of B meshes |
| location of Dirichlet conditions | values | masks `[B, N]` instead of condensation |
| geometry, same topology | values (differentiable in coordinates) | as coefficient fields |
| geometry, new mesh | everything | disjoint union with blocks of different size (as GNN libraries batch graphs) |

Galerkin coarse operators are linear in the fine values, so a multigrid
hierarchy for B samples is one product with a fixed matrix. A preconditioner
needs to be spectrally equivalent only, so it may be built from a reference
sample while the operator is exact per sample.

Application nodes run their batch axis as parallel jobs (local, async, Slurm)
instead of a tensor dimension.

### 8.4 Changing sizes

Adaptive refinement and remeshing change the sizes of DOF geometries. Following
RU8 ("decisions on Python values change the plan"), such a loop runs outside
compiled regions: each new mesh sets the graph up and plans anew; solutions move
to the new mesh by transfer operators (5.4). Values cached for the old mesh do
not match the new cache key.

---

## 9. Norms: losses and error metrics

Discrete norms are reduction nodes, like the existing `MSN`: a
`PINNConstraint` takes one as its `reduction`, a `MetricConstraint` uses one to
measure errors. The norm of a residual sets the conditioning of training (the
function-space Hessian is L*RL for a residual norm R); the norm of an error is
what is reported (TensorPILS measures errors in the FE L² norm with the mass
matrix).

| Norm | Value | Use |
|---|---|---|
| `MSN` (exists) | mean squared norm | today's PINN loss |
| `MassNorm(M)`, `EnergyNorm(A)` | uᵀMu, uᵀAu | errors in L², H¹ |
| `Preconditioned(P)` | ½‖P r‖², P ≈ A⁻¹ | positive definite problems |
| `NormWeighted(P)` | ½ rᵀ P r | saddle points (Stokes) |
| `DualNorm(test_space, riesz)` | ‖r‖ in the dual of a discrete test space | networks with a weak residual |
| `FourierSobolev(s)` | ‖(−Δ+c)^(−s) r‖ by FFT | boxes, periodic domains |
| `Multilevel(hierarchy)` | BPX-type sum over levels | research |

Planning checks norms against operator properties (7.6). `DualNorm` sees errors
only through its test space; the test space must resolve what the source of the
values can represent, or the norm is combined with a mesh-weighted `MSN`. The
optimizer side (energy natural gradient, Gauss–Newton, KFAC) is independent of
the norm and belongs to `optim`.

---

## 10. Mapping to existing code

| Existing | Change |
|---|---|
| `FusedGraphNode.fused` | becomes `implementation` (7.1) |
| `CustomDerivative.vjp` | may be a derivative graph; `custom_derivative` switch (7.2) |
| `plan.py` (`plan_steps`, `_regions_of`) | split into passes, behavior unchanged first (8.1) |
| node properties | unchanged; variability is derived from them |
| `PINNConstraint.reduction`, `MSN` | the place of discrete norms (9) |
| `Mesh.hierarchy`, `Level`, `greedy_aggregation` (GNN branch) | the hierarchy of multigrid solvers too (5.4) |
| `backends/fem` (`FEMBackend`, `comp`) | `backends/discretization`, protocol parts, declared array backend |
| `FunctionSpaceType` | `DiscreteSpace` classes in `discretizations` |
| `FunctionSpaceBackend`, `function_space_names` | `DiscreteSpaceBackend`, table keyed by classes, gives a `DofGeometry` |
| `FunctionSpace` in `equations` | unchanged (continuous space) |
| `LinearSolverOptions.preconditioner: str` | a preconditioner method node, translated by library implementations |
| `SolveBackend.solve_eigen` | the library implementation of an eigensolver node |
| solver handles | the library implementation of `LinearSolve` |
| `Discretization` in the coupling plan | `discretizations/` |
| `FEMSolveNode` (coupling plan B1, B2) | a GraphNode of assemble, solve, recover |
| `fixtures.py` | first `EquationTemplate`s |
| `weak_form(task)` | `WeakFormTarget`, overridable by templates |
| `batch_placement` | more categories (4) |
| `DataConfiguration` | + `SparseAxes` |
| R17 (tools of other libraries with derivative rules) | realized by derivative graphs |

### 10.1 What changes in `backends/fem`

Form lowering, the UFL-style operations, solver handles and the fixes of the
coupling plan stay.

| Change | Effort |
|---|---|
| move to `backends/discretization/fem` (shared parts to `common`); parts become protocol parts; `NotImplementedError` → `Unsupported()` | mechanical |
| `comp = TorchBackend` → declared array backend (TensorMesh torch, FEniCSx NumPy) | small |
| `FunctionSpaceType` → `DiscreteSpace`; `FunctionSpaceBackend` → `DiscreteSpaceBackend`; instantiating gives a `DofGeometry` | medium |
| preconditioner as method node; FEniCSx translates to PETSc options, TensorMesh uses `numerics` | medium |
| new: export of assembled matrices and vectors as `SparseAxes` tensors (TensorMesh from `SparseMatrix`, FEniCSx from the PETSc matrix as CSR) | medium |
| handles become the library implementation of `LinearSolve`; their API stays largely | small |
| Part-to-marker mapping and the choice of mesh move into the `Discretization` | small |

---

## 11. What Qewton can do afterwards

After phase 1 and 2:

- Physics-informed operator learning without labels with a well-conditioned
  loss (TensorPILS Poisson).
- Preconditioners and solvers built once and used everywhere: in library
  solves (TensorMesh has none today), in losses, in torch and JAX, with native
  libraries as interchangeable implementations whose equivalence is tested.
- Every algorithm expandable down to its steps, including its derivative rule,
  and switchable.
- Caching and materializing of everything that does not change per step.
- PINN losses in better-conditioned norms; errors in FE norms.
- Predefined equations with given or derived formulations, selectable in the
  frontend.
- The decisions of the plan of a graph as data the frontend can show.

Possible by the structure, built in later phases (section 2): time-dependent and
nonlinear problems, ODEs and Koopman methods, saddle points, algebraic multigrid shared with multigrid
GNNs, inverse problems and shape optimization, hybrid methods and learned
preconditioners, eigenproblems, contact, transport with shocks, multiphysics
coupling, FVM/FDM/FCM and OpenFOAM, large 3D, multi-GPU, adaptivity.

---

## 12. Requirements

IDs for REQUIREMENTS.md of the packages named.

| ID | Requirement | Verified by |
|---|---|---|
| NM1 | A method is one GraphNode; each implementation declares properties and equivalence; conformance tests check every implementation. | conformance suite green for every method |
| NM2 | A node's computation and its derivative rule are visible as inner graphs; a derivative rule can be switched off to differentiate through the decomposition. | both ways give the same gradient for a converged `LinearSolve` |
| NM3 | Planning rejects an implementation whose equivalence does not suffice for its use, and an operator whose properties do not fit its use. | an `ALGORITHMIC` preconditioner in a loss and an indefinite operator with `Preconditioned` raise |
| NM4 | `CONSTANT` places run once, `PER_SAMPLE` places can be materialized; results equal an uncached run. | test matrix over variabilities |
| NM5 | Sparse operators batch over samples with a shared pattern in torch and JAX, differentiable in values and coordinates. | backend matrix |
| NM6 | Libraries declare their array backend; values cross backends only at explicit nodes. | dtype mismatch raises |
| NM7 | Every formulation target is derivable or given by a template; a given one is checked. | golden tests on templates |
| NM8 | An application node runs its batch as parallel jobs and its outputs are materialized. | OpenFOAM tutorial case as data source |
| NM9 | TensorPILS Poisson reproduces: preconditioned loss with geometric multigrid trains an FNO to a relative L² error near the paper's 5 %. | example script |
| NM10 | The same norm works for any source of values: training a parameter node holding the DOFs gives the solution of the direct solve. | test on Poisson |
| NM11 | A discrete space conforms to a function space; the analysis warns where the chosen one does not fit the guessed one. | golden tests |
| NM12 | One weak residual kernel serves FEM residuals and network residuals; for linear forms its assembled implementation is `EXACT`. | conformance |
| NM13 | Essential conditions and null spaces are enforced by nodes derived from the formulation and the `Discretization`. | Poisson with non-zero Dirichlet values; pure Neumann Poisson |

---

## 13. Phases and work packages

| Phase | Content |
|---|---|
| 1 | TensorPILS Poisson through all layers, on torch, 2D (W0–W4) |
| 2 | Generalization: planning passes, caching, implementations, discretizations, templates, OpenFOAM data (W5–W11) |
| 3 | Time and nonlinear: heat, Allen–Cahn, ODEs (integrators, `Scan`, IMEX, Newton, linearization) |
| 4 | Saddle points and hierarchies: Stokes, blocks, shared aggregation with multigrid GNNs, AMG, operator learning on meshes |
| 5 | Solvers in the loop and learned dynamics: inverse problems, shape optimization, hybrids, learned preconditioners, Koopman methods |
| 6 | Further problem classes: eigenproblems, contact, transport with shocks, coupling, FVM/FDM/FCM |
| 7 | Scale: large 3D matrix-free, multi-GPU, adaptivity |

Work packages of phases 1 and 2, one pull request each. Each adds its
REQUIREMENTS and DECISIONS entries and follows CODE_DESIGN.md. Phases 3 to 7
get their work packages when they start.

| # | Content | Needs | Done when |
|---|---|---|---|
| W0 | Merge `NewEquations` and `refactor/flexible-dl-backend`; FEM tests in CI (TensorMesh extra, FEniCSx job in the dolfinx image) | — | CI green with FEM tests running |
| W1 | `backends/fem` → `backends/discretization` with protocol parts, declared array backend (10.1, mechanical rows), together with the authors of `backends/fem` | W0 | FEniCSx and TensorMesh tests green |
| W2 | Parts `sparse`, `control`, `grad.linear_solve` for NumPy and torch; conformance harness | W0 | ops matrix green; harness runs on one method |
| W3 | `numerics/linalg` first wave as GraphNodes with inner graphs: sparse operators, Jacobi, geometric multigrid, PCG; operator properties | W2 | conformance; κ(PA) bounded under refinement |
| W4 | TensorPILS Poisson: weak residual kernel (assembled implementation from TensorMesh matrices), `ConstrainedDofs`, `ImposeValues`, `FreeRows`, `ConstrainOperator`, `Preconditioned` norm as reduction, FE error norm | W3 | NM9, NM10 |
| W5 | `sparse`, `control`, `grad.linear_solve` for JAX | W2 | ops matrix green for JAX; W3 conformance on JAX |
| W6 | Planning as passes, no change in behavior | W0 | all graph tests green unchanged |
| W7 | Variability and caching pass, materializing | W6 | NM4 |
| W8 | `implementation`, derivative graphs, property and equivalence checks | W6 | NM1–NM3 |
| W9 | `discretizations/` specs; `DofGeometry`; `DiscreteSpaceBackend`; export as `SparseAxes`; matrix-free weak residual; Part-to-marker mapping | W1, W4 | Poisson solves through FEniCSx and TensorMesh from one `Discretization`; NM11–NM13 |
| W10 | `EquationTemplate`, formulation targets, checks | W9 | NM7 |
| W11 | OpenFOAM as application node, job pools | W7 | NM8 |

W1 and W2–W4 do not depend on each other and can run in parallel. W4 is the
first case through all layers; it uses TensorMesh matrices directly, before
`discretizations/` exists, and W9 replaces that by the general path.

---

## 14. Open decisions

| Question | Recommendation |
|---|---|
| Methods in `numerics/` or in `algorithms/` (where `CustomDerivative`, building blocks and `MSN` are) | `numerics/`; `algorithms/` keeps learned models and their blocks; `MSN` moves to `numerics/norms` |
| `fused` generalized to `implementation`, or a second attribute next to it | generalize (one concept, CODE_DESIGN) |
| Variability as a new node property or derived only | derived; one new property only if a source cannot be told apart otherwise |
| Where aggregation and hierarchies live (`geometries`, as on the GNN branch, or `numerics`) | `geometries` for mesh hierarchies; `numerics` uses `greedy_aggregation` on matrix graphs; decided with the authors of the GNN branch before phase 4 |
| Multi-GPU: how partitioned DOF geometries and `comm` build on the separate multi-GPU work | align before phase 7; until then nothing assumes one device holds all DOFs |
| Default for time-dependent problems solved in Qewton: method of lines (integrator nodes) or symbolic steps (`discretize_time`) | method of lines; symbolic steps where a library solves whole steps |
| How an `EquationTemplate` exposes its symbols (`poisson.u`, ...) | attributes of the template, created once in `__init__` |
| One pipeline for PINNs and discretized physics-informed training, or two | one: `PINNPipeline` grows to insert the nodes for a `Discretization` and a norm |
| Licensing of OpenFOAM, DAFoam and preCICE beyond separate processes | legal review before any deeper integration |

Decided in the discussion of this plan: `discretizations` is a top-level
package (a concept shared by `equations`, `backends`, `numerics`, frontend and
fingerprint, like `geometries`); DOF numbering is exposed as a `DofGeometry`;
networks are no discrete space (5.6); integration levels are a description,
not a class (6.2); one weak residual kernel replaces separate residual targets
for DOFs and networks (7.4).

---

## 15. Notes for implementation

- Work one package at a time; open questions of section 14 are asked, not
  decided along the way. Nothing beyond the work package is added, nothing for
  a later phase is built in advance (rule 1).
- Read the DECISIONS of every package touched before changing it; record new
  decisions there, compactly (CODE_DOCUMENTATION.md).
- Tests are parametrized over all installed backends, with explicit tolerances.
- Names follow this plan; one concept, one name.

---

## 16. API sketches

How users would write the use cases. All new names are proposals of this plan,
not settled API; they show the target feel for implementation.

**TensorPILS Poisson with a pipeline.**

```python
poisson = Poisson()
task = poisson.task(unknown=poisson.u, varying={poisson.f: source_samples})
grid = qewton.geometries.GridGeometry.build_unit_grid(poisson.x, 65)
discretization = Discretization(grid, spaces={poisson.u: Lagrange(1)})

fno = qewton.FNO(n_modes=(16, 16), in_channels=None, out_channels=1, hidden_channels=32)
pipeline = qewton.PhysicsInformedPipeline(
    task, discretization, models=[fno],
    reduction=Preconditioned(GeometricMultigrid(sweeps=(2, 2))),
)
trainer = qewton.optim.GraphBasedTrainer(
    optimization_phases=[qewton.optim.OptimizationPhase(qewton.optim.Adam(), lr=1e-3, max_iterations=5000)],
    graphs=[pipeline], training_objectives=[pipeline.constraint],
)
trainer.run()
```

**The same graph by hand.**

```python
space = qewton.TensorMesh.instantiate(discretization, poisson.u)   # gives the DofGeometry
weak_form = poisson.weak_form(task, discretization)
mask = ConstrainedDofs(space, poisson.gamma_d)
P = GeometricMultigrid(sweeps=(2, 2))
residual = WeakResidual(weak_form, test_space=space)

graph = qewton.Graph()
with graph.tracker():
    f = source_loader()
    u = ImposeValues()(fno(f), values=0.0, mask=mask())
    A = ConstrainOperator()(AssembleOperator(weak_form, space)(), mask=mask())
    r = FreeRows()(residual(u, f), mask=mask())
    loss = qewton.constraints.Constraint.of(Preconditioned(P(A)))(r)
    error = MassNorm(space)(u - reference_loader())
graph.setup()
graph.diagram()   # the steps, incl. the inner graph of P
```

**A classical solve, switching library and implementation.**

```python
P = AlgebraicMultigrid(sweeps=(2, 2))
solve = LinearSolve(method=PCG(rtol=1e-10), preconditioner=P)
qewton.FEMSolve(task, discretization, solve=solve, library=qewton.TensorMesh).run()
P.implementation = qewton.numerics.AmgX()                                  # same method, other code
qewton.FEMSolve(task, discretization, solve=solve, library=qewton.FenicsX).run()   # PETSc hypre
```

**An inverse problem through the solve.**

```python
kappa = qewton.ParameterNode(geometry=space.dofs, init=1.0)
with graph.tracker():
    A = AssembleOperator(weak_form, space)(coefficients={poisson.nu: kappa()})
    u = solve(ConstrainOperator()(A, mask=mask()), load())
    misfit = qewton.MSEConstraint()(observe(u), measurements())
solve.custom_derivative = False   # optional: differentiate through the iterations
```

**An existing PINN with another norm.**

```python
pde_graph = qewton.PINNPipeline(point_sampler, [model], residual=residual_fun,
                                reduction=qewton.numerics.FourierSobolev(s=-1))
```

**Time: PDE, ODE and Koopman with the same building blocks.**

```python
times = qewton.geometries.Interval(heat.t, 0.0, 1.0).grid(101)
trajectory = Integrate(SemiDiscreteSystem(heat_task, discretization), scheme=BDF(2), times=times)
trajectory = Integrate(SemiDiscreteSystem(lorenz_task), scheme=RungeKutta(RK4), times=times)

dmd = KoopmanPropagator(encode=qewton.PCANode(q=20), advance=LinearAdvance(),
                        decode=qewton.InversePCANode())
dmd.fit(trajectory_samples)
prediction = dmd(u0, times=times)
```

Open points these sketches show (added to section 14): how a template exposes
its symbols (`poisson.u`; `fixtures.poisson()` creates them locally today), and
one pipeline that inserts the right nodes for a `Discretization` and a norm
instead of `PhysicsInformedPipeline` next to `PINNPipeline`.

---

## References

- S. Wen, S. Mishra, M. Zeinhofer: Preconditioned physics-informed neural
  operator training. arXiv:2609.36216; code [TensorPILS][tpils].
- T. De Ryck, F. Bonnet, S. Mishra, E. de Bézenac: An operator preconditioning
  perspective on training in physics-informed machine learning. ICLR 2024.
- J. Müller, M. Zeinhofer: Achieving high accuracy with PINNs via energy natural
  gradients. ICML 2023; Position: optimization in SciML should employ the
  function space geometry. ICML 2024.
- S. Rojas et al.: Robust variational physics-informed neural networks. CMAME 2024.
- K.-A. Mardal, R. Winther: Preconditioning discretizations of systems of
  partial differential equations. NLAA 2011.
- [foamlib][foamlib]; DAFoam (discrete adjoint OpenFOAM, GPL-3); preCICE.

[tpils]: https://github.com/camlab-ethz/TensorPILS
[foamlib]: https://github.com/gerlero/foamlib
