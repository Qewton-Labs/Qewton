"""The pointwise formulation of a task: its residuals and signatures, and the tasks
it refuses."""

# pylint: disable=missing-function-docstring
from __future__ import annotations

import math

import pytest
import torch

from qewton.config.variables import Variable
from qewton.problems.equations import Coord, Eq, FunctionSymbol, Problem, lap, sin
from qewton.problems.equations.tests.catalog import CASES
from qewton.problems.formulations import PointwiseFormulation, Signature
from qewton.problems.formulations.tests.fields import Gamma, Omega, evaluate, u, values, x

f = FunctionSymbol(Variable("f", dim=1), x)
a = FunctionSymbol(Variable("a", dim=1), None)
pde = Eq(-lap(u, x), f, on=Omega)
wall = Eq(u, 0, on=Gamma)


def poisson(source=a * sin(math.pi * Coord(x, 0))):
    """-Δu = f with f = a·sin(π x_1) by default, a = 2, and u = 0 on the boundary."""
    problem = Problem([pde, wall], functions=[a])
    return problem.task(unknowns=[u], given={f: source, a: 2.0})


class TestResiduals:
    def test_one_per_constraint_in_order(self):
        form = PointwiseFormulation(poisson())
        assert [r.constraint for r in form.residuals] == [pde, wall]
        assert form.residual(wall).holds_on == Gamma

    def test_given_functions_are_replaced_by_their_expressions(self):
        residual = PointwiseFormulation(poisson()).residual(pde)
        assert set(residual.inputs) == {x, u.variable}
        at = values()
        exact = -2 * at["x"][:, 1:] - 2 * torch.sin(math.pi * at["x"][:, :1])
        torch.testing.assert_close(evaluate(residual, at), exact.detach())

    def test_a_constraint_of_another_task_has_no_residual(self):
        with pytest.raises(ValueError, match="not a constraint of the task"):
            PointwiseFormulation(poisson()).residual(Eq(u, 1, on=Gamma))


class TestSignatures:
    def test_of_an_unknown(self):
        assert PointwiseFormulation(poisson()).signature(u) == Signature(u)

    def test_of_a_given_function_is_refused(self):
        with pytest.raises(ValueError, match="no unknown"):
            PointwiseFormulation(poisson()).signature(f)


# Each case: a task, and a part of the error.
REFUSED = {
    "parameter study": (lambda: case("parameter study"), "parameter study"),
    "operator learning": (lambda: case("operator learning"), "operator learning"),
    "observations": (lambda: case("coefficient identification"), "observations"),
    "array data": (lambda: case("poisson"), "given as ArrayData"),
    "missing data": (lambda: poisson(source=None), "missing"),
}


def case(name: str):
    """The task of a catalog case."""
    return next(c for c in CASES if c.name == name).build()


@pytest.mark.parametrize("name", list(REFUSED), ids=list(REFUSED))
def test_a_task_it_does_not_take_is_refused_with_what_to_change(name):
    build, message = REFUSED[name]
    with pytest.raises(ValueError, match=message):
        PointwiseFormulation(build())


@pytest.mark.parametrize("catalog_case", CASES, ids=str)
def test_every_catalog_task_is_formulated_or_refused_with_a_reason(catalog_case):
    try:
        PointwiseFormulation(catalog_case.build())
    except ValueError as error:
        assert str(error)
