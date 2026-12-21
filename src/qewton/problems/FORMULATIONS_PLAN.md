# Formulations: from a task to the pieces of a method

Draft 2026-12-21. Scope: the package `qewton/problems/formulations`, PINN target
first. Implementation happens on branch `NewEquations`. In the terms of
`NUMERICAL_METHODS_PLAN.md`, this is the compile layer between the equations and the
method nodes.

Status 2026-12-21: steps 0 and 1 are done. Settled while implementing:

- A residual computes the constraint as written (lhs − rhs), not its normal form,
  which expands operators such as the Laplacian.
- Open decision 1: the residual declares `__signature__` and `__annotations__`; the
  graphs are unchanged.
- There is no `Formulation` base class yet; it comes with the second formulation.
- The `Dot` building block computed all pairs a_i · b_j instead of one product per
  point; it now computes what it declares.

## Goal

A `Task` says what to solve. A method needs residuals, points and constraints. The
formulation builds the residuals from the task. The user brings everything that is a
modeling choice:

| Built by the formulation                     | Brought by the user                    |
| -------------------------------------------- | -------------------------------------- |
| one residual node per constraint             | the models (FCN, DeepONet, ...)        |
| the signature a model needs, and its check   | the samplers (class, points, filters)  |
| later: constraints and pipelines from these  | optimizer phases, trainer, device      |

Models and samplers are not generated: their kind and size are choices the equation
cannot make. The formulation says what they must provide and checks them.

## Step 0: the umbrella package `qewton/problems`

```
qewton/problems/
  README.md        overview: equations -> fingerprint -> formulations -> assistant
  equations/       <- new_equations
  fingerprint/     <- new_fingerprint
  formulations/    new, this plan
  assistant/       later (MCP tools)
```

- `git mv` both packages, with their `tests/`, README and DECISIONS.
- Hard cut of the imports: `qewton.new_equations` becomes `qewton.problems.equations`,
  and the same for the fingerprint. No aliases.
- Delete the old `qewton/fingerprint` and `tests/test_fingerprint`. The old
  `equations` package names it only in two docstrings: `analysis/__init__.py` and
  `analysis/structure/batching.py`. They point to `qewton.problems.fingerprint`
  instead.
- The old `equations` package stays until the weak form is ported (slice W).
- `problems/__init__.py` carries the umbrella README and re-exports nothing.
  Subpackages are imported as `qewton.problems.equations` and so on.
- Check: the equations and fingerprint suites are green (840 passed, 4 xfailed),
  pylint gives 10.00 and black reports no changes.

## Usage

Step 1, the residuals. You wire them as in `laplace.ipynb`:

```python
from qewton.problems.formulations import PointwiseFormulation

form = PointwiseFormulation(task)          # raises for what it cannot take, naming the fix
pde = form.residual(poisson)               # poisson: an Eq constraint of the task
pde.holds_on, pde.inputs, pde.uses_normals # Omega, (x, u), False
form.signature(u)                          # Signature(inputs=(x,), output=u.variable)

model = qewton.FCN(in_neurons=x, hidden_neurons=25, out_neurons=u.variable,
                   n_hidden_layers=4, activation=qewton.bb.Tanh)
pde_constraint = qewton.constraints.PINNConstraint(pde, name="pde")
pde_graph = qewton.PINNPipeline(qewton.GridSampler(square, 10_000), [model], pde_constraint)
```

Step 2, `build`, does this wiring for all constraints:

```python
training = form.build(
    models={u: model},
    samplers={Omega: GridSampler(square, 10_000),
              Boundary(Omega): GridSampler(square.boundary, 5_000)},
    weights={Boundary(Omega): 1000.0},
)
trainer = qewton.optim.GraphBasedTrainer(
    optimization_phases=[adam, lbfgs],
    graphs=training.graphs,
    training_objectives=training.objectives,
)
```

## Concepts

Each concept has one name and is a class.

- **Formulation**: turns a task into the pieces of one kind of method.
  - `PointwiseFormulation` (strong form at points, used by PINNs) comes first,
    `WeakFormulation` (FEM) later; a shared base class comes with the second.
  - On construction it checks that it can take the task: the constraints, data and
    operators it uses. If it cannot, it raises and names the fix.
  - `residual(constraint)` gives the residual of one constraint, and `residuals`
    gives all of them in the task's order.
- **Residual**: one equation as written (lhs − rhs), as a residual function.
  - Its inputs are the Variables it uses: coordinates, unknowns, given functions
    and normals.
  - Its output is the residual at each point.
  - Attributes:
    - `holds_on`: the set it holds on;
    - `inputs`: its input Variables;
    - `uses_normals`: whether it needs the normals of a boundary sampler.
  - It is computed with the lowering. It is pointwise,
    so it works for constraints on any set.
- **Lowering**: how each kind of expression node is computed on traced values.
  - It is an explicit table from expression classes to `NodeLowering` classes:
    operators by their `Operator` class, plus leaves and wrappers.
  - The table lives outside the expression classes. Equations must not depend on
    graphs, because layers depend in one direction only. A mapping between two
    hierarchies is a table.
- **Signature**: what a model for an unknown takes and returns.
  - Inputs: the unknown's coordinates in its input order (`u.inputs`). Later also
    parameter and function inputs, from `BatchingAnalysis`.
  - Output: the unknown's Variable.
  - `signature.check(model)` compares this with the model's ports.
- **Training** (step 2): what `build` returns.
  - `graphs` and `objectives`, for the trainer.
  - The pipeline of each constraint, for inspection and for custom trainers.

### What the first slice takes

| Part of the task                         | First slice                   | Otherwise the error says          |
| ---------------------------------------- | ----------------------------- | --------------------------------- |
| `Eq` constraints                         | residual lhs − rhs            |                                   |
| `Le`, `Ge`, `Complementary`              | –                             | penalty residuals come in slice 2 |
| constraints on any set                   | residuals                     |                                   |
| given as `ExpressionData`                | inlined into the residual     |                                   |
| given as `ArrayData`, `DomainData`       | –                             | give it as an expression; slice 2/3 |
| observed unknowns                        | –                             | slice 3                           |
| batch kind `SINGLE`                      | yes                           | parameter study: slice 2; operator learning: slice 5 |
| `Integral`, `Mean`, `Jump`, `Shift`      | –                             | not pointwise: use a `WeakFormulation` |
| `build` with samplers on `Domain`, `Boundary(Domain)` | checked and wired | other sets: wire `form.residual(c)` yourself; slice 2 |

## Lowering table (pointwise)

Traced values (`TrackingObject`) already provide these operations:

| Operator in `OPS`                       | Computed as                                   |
| --------------------------------------- | --------------------------------------------- |
| add, sub, neg, mul, power               | arithmetic on traced values                   |
| dot                                     | `a.dot(b)`                                    |
| grad                                    | `u.gradient(x)`                               |
| div                                     | `u.div(x)`                                    |
| lap                                     | `u.laplacian(x)`                              |
| curl                                    | `u.rot(x)`                                    |
| d                                       | component of `u.gradient(x)`, applied per order |
| sin, cos, exp                           | building blocks (`bb.Cos`, ...)               |
| sym, inner, cross, tr, transpose, tangential | slice 2                                  |

| Leaf or wrapper                          | Computed as                                  |
| ---------------------------------------- | -------------------------------------------- |
| `FunctionSymbol`, unknown                | the model's output                           |
| `FunctionSymbol`, given by an expression | its expression, lowered in place             |
| `Coord`, `Index`                         | the sampler's output; `x[:, i:i+1]`          |
| `Const`                                  | the number                                   |
| `Normal`                                 | the normals of the boundary sampler          |
| `Restrict` to the constraint's set       | the value itself (the points lie on the set) |

Extending: a new operator gets one `OperatorLowering` class, registered for its
operator class. A table test runs over all of `OPS`. It fails for any operator that
has neither a lowering nor an entry, with its reason, in the explicit list of
unsupported operators.

## Wiring

Variables connect everything, as `PINNPipeline` already does by matching names:

- The residual's inputs are named by the Variables `x`, `u` (that is, `u.variable`)
  and `n` (normals).
- The model is built with `in_neurons=x, out_neurons=u.variable`.
- The sampler returns `x`, and the normals with `compute_normals=True`.
- `PINNPipeline(sampler, [model], constraint)` matches them and inserts the
  gradient tracking.

The residual declares its inputs through its call signature (`__signature__` with
Variables as annotations). `PINNConstraint` and `FromFunctionNode` read exactly
this, so no source code is generated. See open decision 1.

`build` checks each given sampler against its set:

- the sampler returns the set's coordinate;
- a `Boundary` set gets a sampler on a boundary geometry, a `Domain` set one on its
  geometry;
- a sampler returns normals where a residual on its set uses them.

## Errors

They are raised at `PointwiseFormulation(task)`, `residual` or `build`, each with the
fix:

- an unsupported constraint, data or operator (see the tables above);
- `residual` for a constraint that is not in the task;
- no model for an unknown: pass `models={u: model}`;
- a model that does not match the signature, e.g. u needs `(x, t)` but the model
  takes `(x,)`: build it with `in_neurons=x * t`;
- no sampler for a set that a constraint holds on: `samplers={Boundary(Omega): ...}`;
- a sampler that does not fit its set, e.g. on the domain for a boundary set, or
  without normals where they are used: `GridSampler(square.boundary, n,
  compute_normals=True)`;
- a sampler or weight for a set that no constraint holds on (nothing is dropped
  silently).

## Package layout

```
problems/formulations/
  __init__.py        README as the module docstring
  README.md, DECISIONS.md
  signature.py       Signature
  training.py        Training (step 2)
  pointwise/
    lowering.py      NodeLowering, OperatorLowering, Evaluation
    builtin.py       the built-in lowerings
    residual.py      Residual
    formulation.py   PointwiseFormulation

tests/test_problems/test_formulations/
```

## Steps

After each step its tests are green, pylint gives 10.00 and `black -l 90` reports
no changes.

0. **The move** (see above). Done.
1. **Residuals** (done): Lowering, Residual, Signature and `PointwiseFormulation.residual`.
   Tests:
   - each operator's residual on known functions matches the closed form, within a
     tolerance;
   - the table test over all of `OPS`;
   - the sign of lhs − rhs; `holds_on`, `inputs` and `uses_normals`;
   - the signature of u(x) is `(x,)`; its check passes for
     `FCN(in_neurons=x, out_neurons=u.variable)` and fails for a wrong input or
     output, naming the fix;
   - Poisson on the unit square (as in `laplace.ipynb`), wired by hand with the
     formulation's residuals, gives the same loss values as the hand-written
     residuals for the same points and model weights;
   - an error matrix over the first-slice table.
2. **build**: `PointwiseFormulation.build` and `Training`. Tests:
   - the sampler checks and their errors;
   - Poisson built by `build` equals the hand-wired version of step 1;
   - a short training run lowers the loss.
3. **Docs**: README and DECISIONS of `formulations`, and the umbrella README of
   `problems`.

## Later slices

Each gets its own plan section when it starts.

- **Slice 2: wider tasks.**
  - Parameter studies: `DomainData` becomes a sampled input, signature `(x, ν)`.
  - Time: u(x, t) with initial slices (`Slice` and `Product` sets).
  - Sampler checks for marked `Part`s, `Slice`s and `Product`s.
  - Inequalities as penalty residuals.
- **Slice 3: data.** Observations become data-misfit constraints on the data's
  points (`Samples`); given functions as `ArrayData`.
- **Slice 4: enforcement beyond penalty.** Hard boundary conditions by a distance
  ansatz, with the names of `NUMERICAL_METHODS_PLAN.md` (`Enforcement`: Penalty,
  Strong, ...).
- **Slice 5: operator learning.** Function inputs at sensor points (the DeepONet
  branch), and a signature with function inputs.
- **Slice W: weak form and FEM.**
  - `WeakFormulation` ports the weak form of the old `equations/compile` onto
    `problems/equations`.
  - It lowers onto `FEMBackend`, closing the backend's gaps on the way: tensor
    export, the duplicated mesh and markers, strong-only Dirichlet.
  - Then the old `equations` package is deleted.
- **Slice A: assistant.** See the section "Assistant" below.

## Assistant (slice A)

Qewton gives the facts and the basic rules. The AI adds the specific choices on top.

| Qewton: tested facts and basic rules                     | AI: specific choices on top            |
| -------------------------------------------------------- | -------------------------------------- |
| task analyses (kind, PDE type, linearity, batching)      | concrete architectures and arguments   |
| measures on the data (POD, Fourier, correlation, noise, ...) | approaches outside the databank   |
| the databank: approaches with required and preferred conditions | knowledge from the literature   |
| ranking with reasons                                     | adapting when a training run fails     |

Example, a parameter study with snapshots:

- Qewton measures that 14 POD modes hold 99.9 % of the energy and that the Fourier
  spectrum ends near k = 8. It ranks PCANet, DeepONet and FNO, with reasons.
- The AI turns this into an architecture: a DeepONet with 16 to 24 basis functions
  (from the POD), ν as the branch input and Fourier features up to frequency 8 in
  the trunk, plus a PCANet with 14 modes as a cheap baseline.

### What the AI needs from Qewton

The numbers behind the verdicts, not only the ranking:

- `Fingerprint.to_dict()` (exists): all features and measurements.
- `print(recommend(task, Measurement()))` (exists): every approach, its fit and the
  reasons.
- `Recommendation.to_dict()` (new): the ranking as structured data.
- Argument suggestions (new): an approach suggests its arguments from the
  measurements, each with its reason. Examples: FNO modes from the Fourier measure,
  the latent size from the POD energy. The AI refines them.
- Each `Approach` names the formulation it uses (a class attribute), so recommend
  and build connect.

### How the AI's knowledge flows back

A choice that proved itself becomes code: an `Approach` class, a condition or a
suggestion. The databank grows only through tested classes, never directly through
AI output. Qewton stays the verified source; the AI proposes extensions.

### The skill

A Claude Code skill, markdown only, in the repository:
`.claude/skills/qewton/SKILL.md`. Its workflow:

1. Write the task as a Python file with `qewton.problems.equations`.
2. Run `recommend(task, Measurement())`, and read the features, measurements and
   reasons.
3. Take the base choice from the ranking. Decide the architecture and arguments
   from the measurements and the AI's own knowledge.
4. Build with the residuals of `qewton.problems.formulations`.
5. Verify: a short training run first, then the residual norm and the error
   against a reference.
6. If a choice worked, propose it as an `Approach`, a condition or a suggestion.

Its rules:

- Use only the public API from the package READMEs. Link to them instead of
  repeating them.
- Follow Qewton's errors: they name the fix.
- Keep measured values and the AI's own judgment apart in what it reports.

Order:

1. A first version after step 0, covering tasks and the fingerprint.
2. The formulations part after step 1.
3. `Recommendation.to_dict()` and the argument suggestions.

An MCP server only when it is needed: clients without a shell, or state across
calls such as running training jobs. Samplers made from sets belong to that path.

## Open decisions

1. Settled: the residual declares its inputs through `__signature__`. A public
   constructor in `graphs` that takes the input Variables stays an option.
2. One pipeline per constraint in `build` (simple, first), or one per set, which
   shares the model's forward pass between constraints on the same set.
3. Weights keyed by set (first, like `samplers`) or by constraint.
