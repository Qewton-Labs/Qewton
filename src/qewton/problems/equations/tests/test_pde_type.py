"""The type, the nonlinearity and the symmetry of bulk equations."""

# pylint: disable=invalid-name  # names mirror the notation: Omega, I
import pytest

from qewton.config.variables import Variable
from qewton.problems.equations import (
    Domain,
    Eq,
    FunctionSymbol,
    Integral,
    Nonlinearity,
    PdeType,
    PdeTypeAnalysis,
    PrincipalPart,
    Problem,
    Symmetry,
    d,
    div,
    dot,
    grad,
    lap,
)
from qewton.problems.equations.tests.test_analysis import (
    I,
    Omega,
    g,
    heat,
    nu,
    p,
    report_of,
    s,
    t,
    u,
    v,
    x,
)

b = FunctionSymbol(Variable("b", dim=2), x)
w = FunctionSymbol(Variable("w", dim=1), s * t)
L = Domain("L", ambient=s)
E, P, H = PdeType.ELLIPTIC, PdeType.PARABOLIC, PdeType.HYPERBOLIC
LIN, SEMI, QUASI, FULL = (
    Nonlinearity.LINEAR,
    Nonlinearity.SEMILINEAR,
    Nonlinearity.QUASILINEAR,
    Nonlinearity.FULLY_NONLINEAR,
)
SYM, NONSYM, UNKNOWN = Symmetry.SYMMETRIC, Symmetry.NONSYMMETRIC, Symmetry.OTHER


def first_of(constraint: Eq, unknown: FunctionSymbol = p) -> tuple:
    """The type, nonlinearity and symmetry of a problem of one bulk equation."""
    analysis = report_of(Problem([constraint]), (unknown,))[PdeTypeAnalysis]
    return analysis.types[0], analysis.nonlinearity[0], analysis.symmetry[0]


@pytest.mark.parametrize(
    "constraint, unknown, expected",
    [
        (Eq(-lap(p, x), 1, on=Omega), p, (E, LIN, SYM)),
        (Eq(d(u, t) - lap(u, x), 0, on=Omega * I), u, (P, LIN, SYM)),
        (Eq(d(u, t) + lap(lap(u, x), x), 0, on=Omega * I), u, (P, LIN, SYM)),
        (Eq(d(d(u, t), t) - lap(u, x), 0, on=Omega * I), u, (H, LIN, SYM)),
        (Eq(d(d(u, t), t) + lap(u, x), 0, on=Omega * I), u, (E, LIN, SYM)),
        (Eq(d(d(p, x[0]), x[0]) - d(d(p, x[1]), x[1]), 0, on=Omega), p, (H, LIN, SYM)),
        (Eq(d(u, t) + dot(b, grad(u, x)), 0, on=Omega * I), u, (H, LIN, NONSYM)),
        (Eq(dot(b, grad(p, x)), 1, on=Omega), p, (H, LIN, NONSYM)),
        (
            Eq(d(u, t) + dot(b, grad(u, x)) - lap(u, x), 0, on=Omega * I),
            u,
            (P, LIN, NONSYM),
        ),
        (
            Eq(d(w, t) + d(d(d(w, s), s), s), 0, on=L * I),
            w,
            (PdeType.DISPERSIVE, LIN, NONSYM),
        ),
        (Eq(d(u, t) + u, 0, on=Omega * I), u, (PdeType.ORDINARY, LIN, SYM)),
        (Eq(p, 1, on=Omega), p, (PdeType.ALGEBRAIC, LIN, SYM)),
        (Eq(d(u, t) - lap(u, x) + u * u * u, 0, on=Omega * I), u, (P, SEMI, UNKNOWN)),
        (
            Eq(d(u, t) + u * d(u, x[0]) - lap(u, x), 0, on=Omega * I),
            u,
            (P, SEMI, UNKNOWN),
        ),
        (Eq(d(u, t) + u * d(u, x[0]), 0, on=Omega * I), u, (H, QUASI, UNKNOWN)),
        (
            Eq(d(u, t) - div(u * u * grad(u, x), x), 0, on=Omega * I),
            u,
            (P, QUASI, UNKNOWN),
        ),
        (Eq(dot(grad(p, x), grad(p, x)), 1, on=Omega), p, (H, FULL, UNKNOWN)),
        (Eq(lap(p, x) * lap(p, x), 1, on=Omega), p, (E, FULL, UNKNOWN)),
        (Eq(-lap(p, x) + Integral(p, Omega), 1, on=Omega), p, (E, LIN, UNKNOWN)),
    ],
    ids=[
        "poisson",
        "heat",
        "cahn-hilliard",
        "wave",
        "laplace in space and time",
        "u_xx - u_yy",
        "transport",
        "steady transport",
        "advection-diffusion",
        "kdv",
        "ordinary",
        "algebraic",
        "allen-cahn",
        "viscous burgers",
        "inviscid burgers",
        "porous medium",
        "eikonal",
        "(Δu)²",
        "nonlocal",
    ],
)
def test_classic_equations(constraint, unknown, expected):
    assert first_of(constraint, unknown) == expected


@pytest.mark.parametrize(
    "constraint",
    [
        Eq(d(u, t) + lap(u, x), 0, on=Omega * I),
        Eq(d(d(p, x[0]), x[0]), 0, on=Omega),
        Eq(d(d(p, x[0]), x[1]), 0, on=Omega),
        Eq(d(u, t) - lap(u, x) + d(d(u, x[0]), x[0]), 0, on=Omega * I),
    ],
    ids=["backward heat", "degenerate", "mixed derivative", "direction of both signs"],
)
def test_a_type_it_cannot_tell_is_other(constraint):
    unknown = u if t in constraint.holds_on.coordinates else p
    assert first_of(constraint, unknown)[0] is PdeType.OTHER


def test_the_principal_part_has_the_orders_and_signs():
    principal = report_of(heat)[PdeTypeAnalysis].principal[0]
    assert principal == PrincipalPart(
        time_order=1, space_order=2, spatial_sign=-1, time_sign=-1, scalar=True
    )
    assert principal.orientation == 1


def test_an_unknown_coefficient_makes_the_equation_quasilinear():
    analysis = report_of(heat, (u, nu))[PdeTypeAnalysis]
    assert analysis.types[0] is P and analysis.nonlinearity[0] is QUASI


def test_a_system_is_typed_by_equation():
    stokes = Problem(
        [Eq(-lap(v, x) + grad(p, x), g, on=Omega), Eq(div(v, x), 0, on=Omega)]
    )
    analysis = report_of(stokes, (v, p))[PdeTypeAnalysis]
    assert analysis.types == {0: E, 1: PdeType.OTHER}
    assert analysis.symmetry[0] is UNKNOWN
    assert str(analysis) == "\n".join(
        ["1. elliptic, linear, symmetry unknown", "2. other type, linear, nonsymmetric"]
    )


def test_conditions_have_no_type():
    analysis = report_of(heat)[PdeTypeAnalysis]
    assert list(analysis.types) == [0]
    assert str(report_of(Problem([], functions=[u]))[PdeTypeAnalysis]) == (
        "no bulk equation with an unknown"
    )
