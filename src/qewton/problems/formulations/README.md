# Formulations

A task as the pieces of a method. So far `PointwiseFormulation`: the residuals at
points that a PINN trains on. The models and samplers stay the user's choice; the
formulation says what a model must take and return, and checks it.

## Usage

```python
from qewton.problems.formulations import PointwiseFormulation

form = PointwiseFormulation(task)          # raises for a task it does not take, naming the fix
pde = form.residual(poisson)               # poisson: a constraint of the task
pde.holds_on, pde.inputs, pde.uses_normals # Omega, (x, u), False
form.signature(u)                          # (x) -> u

model = qewton.FCN(in_neurons=x, hidden_neurons=25, out_neurons=u.variable,
                   n_hidden_layers=4, activation=qewton.bb.Tanh)
form.signature(u).check(model)
pde_constraint = qewton.constraints.PINNConstraint(pde, name="pde")
pde_graph = qewton.PINNPipeline(qewton.GridSampler(square, 10_000), [model], pde_constraint)
```

A residual also works without a task: `Residual(Eq(-lap(u, x), 1, on=Omega))`. Given
functions are replaced by the expressions passed as `given`; every other function
is an input.

## Pieces

| Piece | Contents |
|---|---|
| `PointwiseFormulation` | checks the task, builds one `Residual` per constraint, gives the `Signature` of each unknown |
| `Residual` | lhs − rhs of an equation on a set, with given functions replaced; called with the values of its inputs, it returns the residual |
| `Signature` | the inputs and the output of a model of an unknown; `check(model)` |
| `NodeLowering`, `OperatorLowering` | the tables of how each expression class and each operator of `OPS` is computed at points; `pointwise/builtin.py` lists the built-in entries |
| `Evaluation` | the values of the nodes of an expression, each computed once |

## Inputs

A residual's inputs are named after their Variables, which is how
`PINNConstraint` names its ports and `PINNPipeline` connects them:

- an unknown by its Variable, e.g. `u`: build the model with
  `out_neurons=u.variable`;
- a coordinate by its Variable, e.g. `x` or `t`: build the model with the unknown's
  coordinates, e.g. `in_neurons=x * t` for u(x, t);
- the normal of a boundary as `normals`, the normal output of a point sampler: build
  the sampler with `compute_normals=True`.

## What it takes

| Part of the task | Taken | Otherwise the error says |
|---|---|---|
| `Eq` constraints on sets | residual lhs − rhs | |
| `Le`, `Ge`, `Complementary`, constraints without set | – | equations only, for now |
| given functions as expressions | replaced in the residuals | |
| given functions as arrays or parameter domains | – | give it as an expression |
| observations | – | fit them with a constraint of your own |
| batch kind other than `SINGLE` | – | give the data of one instance |
| scalars, vectors, matrices | values of shape (..., 1), (..., n), (..., n, m) | |
| `Integral`, `Mean`, `Jump`, `Shift`, restrictions to other sets | – | they couple distant points |
| vector constants, `Tangent`, cross, tangential, transpose, tr, sym | – | not computed at points yet |
| derivatives of vectors that `builtin.py` does not list | – | write it per component |

## Extending

- A new operator: a subclass of `OperatorLowering` with `computes = (OPS["name"],)`
  and `value`; it overrides `inputs` to read inputs or refuse operands.
- A new expression class: a subclass of `NodeLowering`.
- A built-in entry is replaced by subclassing it.

The tests, in `tests/test_problems/test_formulations`, check that every operator of
`OPS` and every expression class has a lowering, compute each built-in against its
closed form at known functions, and train a PINN on generated residuals.

See [DECISIONS.md](DECISIONS.md) for design decisions.
