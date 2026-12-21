"""The residual: its attributes and signature, the replacement of given functions,
its refusals, and its use in the constraints and pipelines of a PINN."""

# pylint: disable=missing-function-docstring
from __future__ import annotations

import inspect
import math

import pytest
import torch

from qewton import bb
from qewton.algorithms import FCN
from qewton.config.variables import Variable
from qewton.constraints import PINNConstraint
from qewton.data import GridSampler
from qewton.geometries import Rectangle
from qewton.graphs.pipelines import PINNPipeline
from qewton.optim import Adam, GraphBasedTrainer, OptimizationPhase
from qewton.problems.equations import (
    Const,
    Coord,
    Eq,
    FunctionSymbol,
    Le,
    Normal,
    dot,
    grad,
    lap,
    sin,
)
from qewton.problems.equations.tests.catalog import CASES
from qewton.problems.formulations import Residual
from qewton.problems.formulations.tests.fields import (
    Gamma,
    Omega,
    evaluate,
    u,
    values,
    x,
)

f = FunctionSymbol(Variable("f", dim=1), x)
a = FunctionSymbol(Variable("a", dim=1), None)
U, X = u.variable, x


class TestAttributes:
    def test_set_inputs_and_name(self):
        residual = Residual(Eq(-lap(u, x), u, on=Omega, name="pde"))
        assert residual.holds_on == Omega
        assert set(residual.inputs) == {x, u.variable}
        assert not residual.uses_normals
        assert residual.__name__ == "pde"

    def test_the_name_is_the_text_of_an_unnamed_constraint(self):
        constraint = Eq(u, 0, on=Gamma)
        assert Residual(constraint).__name__ == str(constraint)

    def test_the_signature_names_and_annotates_each_input(self):
        residual = Residual(Eq(lap(u, x), 0, on=Omega))
        parameters = inspect.signature(residual).parameters
        assert {name: p.annotation for name, p in parameters.items()} == {
            "x": x,
            "u": u.variable,
        }

    def test_a_normal_is_read_from_the_input_normals(self):
        residual = Residual(Eq(dot(grad(u, x), Normal(Gamma)), 0, on=Gamma))
        assert residual.uses_normals
        assert "normals" in {str(v.name) for v in residual.inputs}

    def test_the_text_is_the_residual_on_its_set(self):
        assert str(Residual(Eq(u, 1, on=Omega))) == f"{u - 1} on Omega"


class TestGiven:
    def test_given_functions_are_replaced_also_inside_each_other(self):
        given = {f: a * sin(math.pi * Coord(x, 0)), a: Const(2.0)}
        residual = Residual(Eq(-lap(u, x), f, on=Omega), given)
        assert set(residual.inputs) == {x, u.variable}
        at = values()
        exact = -2 * at["x"][:, 1:] - 2 * torch.sin(math.pi * at["x"][:, :1])
        torch.testing.assert_close(evaluate(residual, at), exact.detach())

    def test_a_function_that_is_not_replaced_is_an_input(self):
        residual = Residual(Eq(-lap(u, x), f, on=Omega))
        assert f.variable in residual.inputs


class TestCall:
    def test_the_wrong_number_of_values_raises(self):
        residual = Residual(Eq(u, 0, on=Omega))
        with pytest.raises(TypeError, match="takes u"):
            residual(1.0, 2.0)


c = FunctionSymbol(Variable("c", dim=1), None)

# Each case: a constraint, the given expressions, and a part of the error.
REFUSED = {
    "inequality": (Le(u, 1, on=Omega), {}, "equations"),
    "no set": (Eq(c, 1), {}, "holds globally"),
    "no function left": (Eq(f, 1, on=Omega), {f: Const(1.0)}, "needs an unknown"),
    "two functions with one Variable": (
        Eq(u + FunctionSymbol(u.variable, x), 0, on=Omega),
        {},
        "share the Variable",
    ),
    "input that is no Python name": (
        Eq(FunctionSymbol(Variable("u-1", dim=1), x), 0, on=Omega),
        {},
        "no Python name",
    ),
    "two inputs of one name": (
        Eq(FunctionSymbol(Variable("x", dim=1), x) + Coord(x, 0), 0, on=Omega),
        {},
        "named 'x'",
    ),
}


@pytest.mark.parametrize("case", list(REFUSED), ids=list(REFUSED))
def test_a_constraint_without_a_residual_at_points_is_refused(case):
    constraint, given, message = REFUSED[case]
    with pytest.raises(ValueError, match=message):
        Residual(constraint, given)


@pytest.mark.parametrize("case", CASES, ids=str)
def test_every_constraint_of_the_catalog_gives_a_residual_or_says_why_not(case):
    for constraint in case.build().problem.constraints:
        try:
            Residual(constraint)
        except ValueError as error:
            assert str(error)


class TestPinn:
    """The residuals in the constraints and pipelines a PINN trains with, as in the
    Laplace notebook."""

    @staticmethod
    def model() -> FCN:
        torch.manual_seed(0)
        return FCN(
            in_neurons=x,
            hidden_neurons=8,
            out_neurons=u.variable,
            n_hidden_layers=2,
            activation=bb.Tanh,
        )

    def test_equals_the_residual_written_by_hand(self):
        # pylint: disable-next=redefined-outer-name  # the inputs are named u and x
        def by_hand(u: U, x: X):  # type: ignore[valid-type]
            return u.laplacian(x) + 4 * math.pi**2 * u

        formulated = Residual(Eq(lap(u, x) + 4 * math.pi**2 * u, 0, on=Omega))
        points = torch.rand(16, 2).requires_grad_()
        model = self.model()
        at = {"x": points, "u": model(points)}
        torch.testing.assert_close(
            evaluate(formulated, at), evaluate(by_hand, at)  # type: ignore[arg-type]
        )

    def test_trains_in_pipelines_with_samplers_and_normals(self):
        square = Rectangle(x, [0.0, 0.0], 1.0, 1.0)
        model = self.model()
        pde = PINNConstraint(Residual(Eq(-lap(u, x), 1, on=Omega)))
        flux = PINNConstraint(Residual(Eq(dot(grad(u, x), Normal(Gamma)), 0, on=Gamma)))
        graphs = [
            PINNPipeline(GridSampler(square, 64), [model], pde),
            PINNPipeline(
                GridSampler(square.boundary, 32, compute_normals=True), [model], flux
            ),
        ]
        phase = OptimizationPhase(optimizer=Adam(), lr=1e-3, max_iterations=3)
        trainer = GraphBasedTrainer(
            optimization_phases=[phase],
            graphs=graphs,
            training_objectives=[pde, flux],
            device="cpu",
        )
        trainer.run()
        assert trainer.train_state.iteration == 3
