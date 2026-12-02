"""Catalog: inequality, complementarity and contact problems through the whole pipeline.

Variational inequalities are not compiled yet: `weak_form` reports every inequality
or complementarity constraint as an error. These tests check that the analysis of such
problems is complete and correct (validation, classification, structure, suggestions,
report), that the equality parts of the problem still compile to the right weak form,
and that no inequality is silently dropped or silently used as an equality.

Notation: Complementary(a, b) means a >= 0, b >= 0 and a * b = 0.
"""

import numpy as np
import pytest

from qewton.config.variables import Variable
from qewton.equations import (
    AnalysisContext,
    Boundary,
    Complementary,
    Domain,
    Eq,
    FunctionSpace,
    FunctionSymbol,
    Ge,
    Le,
    Normal,
    Part,
    Partition,
    Problem,
    Product,
    Relation,
    Restrict,
    ShapeError,
    Slice,
    div,
    dot,
    dt,
    fixtures,
    grad,
    identity,
    inner,
    integral,
    lap,
    sym,
    tr,
    weak_form,
)
from qewton.equations.analysis.classification.conditions import ConditionKind
from qewton.equations.analysis.classification.equations import PdeType
from qewton.equations.diagnostics import Severity

NOT_COMPILED = "Inequalities are not compiled yet."

# Geometry shared by all problems: Omega in 2D, its boundary split into up to three
# parts, and a time interval for the parabolic variants.
x = Variable("x", dim=2)
t = Variable("t", dim=1)
OMEGA = Domain("Omega", ambient=x)
D_OMEGA = Boundary(OMEGA)
GAMMA_D = Part("Gamma_D", D_OMEGA)
GAMMA_N = Part("Gamma_N", D_OMEGA)
GAMMA_C = Part("Gamma_C", D_OMEGA)
NORMAL = Normal(D_OMEGA)
INTERVAL = Domain("I", ambient=t)
SPACE_TIME = Product((OMEGA, INTERVAL))
SIDE = Product((D_OMEGA, INTERVAL))
INITIAL = Product((OMEGA, Slice(t, 0.0)))


def scalar(name, inputs=x):
    return FunctionSymbol(Variable(name, dim=1), inputs)


def vector(name, inputs=x):
    return FunctionSymbol(Variable(name, dim=2), inputs)


u = scalar("u")
f = scalar("f")
psi = scalar("psi")
phi = scalar("phi")


# Helpers ------------------------------------------------------------------------------


def analyse(problem, *unknowns, **roles):
    task = problem.task(unknown=list(unknowns), **roles)
    return AnalysisContext(task), weak_form(task)


def named(problem, *names):
    return [s for s in problem.symbols() if s.variable.name in names]


def kinds(ctx):
    return [fact.value for fact in ctx.classification.conditions]


def counts(ctx):
    return {str(fact.subject): fact.value for fact in ctx.classification.counts}


def relations(ctx):
    return [fact.value for fact in ctx.classification.relations]


def spaces(mapping):
    return {s.variable.name: space for s, space in mapping.items()}


def methods(ctx):
    return [s.method for s in ctx.suggestions]


def messages(diagnostics, severity):
    return [d.message for d in diagnostics if d.severity is severity]


def residual_text(weak, test):
    (found,) = [r for r in weak.residuals if r.test.variable.name == test]
    return str(found)


def inequality_rows(ctx):
    return [c for c in ctx.problem.constraints if c.rel is not Relation.EQ]


def assert_every_inequality_is_an_error(ctx, weak):
    """Each inequality of the normalized problem has its own 'not compiled' error, and
    none of them is used as an essential or kept condition."""
    flagged = [
        d.where
        for d in weak.diagnostics
        if d.severity is Severity.ERROR and d.message == NOT_COMPILED
    ]
    rows = inequality_rows(ctx)
    assert rows
    assert flagged == rows
    assert not set(rows) & set(weak.essential + weak.constraints)


# Problem builders ---------------------------------------------------------------------


def obstacle_with(operator, *, order="pde first", form="complementary"):
    """-operator(u) >= f, u >= psi, complementarity; u = 0 on the boundary."""
    pde, gap = operator(u) - f, u - psi
    if form == "complementary":
        first, second = (pde, gap) if order == "pde first" else (gap, pde)
        rows = (Complementary(first, second).on(OMEGA),)
    else:  # the three conditions written out
        rows = (
            Ge(operator(u), f).on(OMEGA),
            Ge(u, psi).on(OMEGA),
            Complementary(pde, gap).on(OMEGA),
        )
    return Problem(rows + (Eq(Restrict(u, D_OMEGA), 0).on(D_OMEGA),))


def minus_lap(w):
    return -lap(w, x)


def minus_div_k_x(w):
    return -div(scalar("k") * grad(w, x), x)


def minus_div_k_const(w):
    return -div(scalar("k", None) * grad(w, x), x)


def minus_div_k_u(w):
    return -div((1 + w * w) * grad(w, x), x)


def two_sided_with_multipliers():
    """psi <= u <= phi: -lap u - f = lambda_lo - lambda_hi, lambda_lo ⊥ u - psi,
    lambda_hi ⊥ phi - u; u = 0 on the boundary."""
    lo, hi = scalar("lambda_lo"), scalar("lambda_hi")
    problem = Problem(
        (
            Eq(-lap(u, x) - f - lo + hi, 0).on(OMEGA),
            Complementary(lo, u - psi).on(OMEGA),
            Complementary(hi, phi - u).on(OMEGA),
            Eq(Restrict(u, D_OMEGA), 0).on(D_OMEGA),
        )
    )
    return problem, (u, lo, hi)


def american_option(initial="payoff", coefficient="constant", on=SPACE_TIME):
    """w_t - div(sigma grad w) ⊥ w - payoff on Omega x I, w = 0 on the side, and the
    initial conditions named by `initial`."""
    w = scalar("w", x * t)
    payoff = scalar("payoff")
    sigma = {
        "constant": scalar("sigma", None),
        "x, t": scalar("sigma", x * t),
        "w": 1 + w * w,
    }[coefficient]
    starts = {
        "none": (),
        "payoff": (Eq(Restrict(w, INITIAL), payoff).on(INITIAL),),
        "twice": (
            Eq(Restrict(w, INITIAL), payoff).on(INITIAL),
            Eq(Restrict(w, INITIAL), 0).on(INITIAL),
        ),
        "with velocity": (
            Eq(Restrict(w, INITIAL), payoff).on(INITIAL),
            Eq(Restrict(dt(w, t), INITIAL), 0).on(INITIAL),
        ),
    }[initial]
    pde = dt(w, t) - div(sigma * grad(w, x), x)
    problem = Problem(
        (Complementary(pde, w - payoff).on(on), Eq(Restrict(w, SIDE), 0).on(SIDE))
        + starts,
        time=t,
    )
    return problem, w


def scalar_contact(contact):
    """-lap u = f; u = 0 on Gamma_D, and the rows `contact(u_C, dn_u)` on Gamma_C."""
    on_c = Restrict(u, GAMMA_C)
    flux = dot(Restrict(grad(u, x), GAMMA_C), NORMAL)
    return Problem(
        (
            Eq(-lap(u, x), f).on(OMEGA),
            Eq(Restrict(u, GAMMA_D), 0).on(GAMMA_D),
            *(row.on(GAMMA_C) for row in contact(on_c, flux)),
        ),
        partitions=(Partition(D_OMEGA, (GAMMA_D, GAMMA_C)),),
    )


SCALAR_CONTACTS = {
    # Signorini as one complementarity: u ⊥ dn u.
    "signorini": lambda w, flux: (Complementary(w, flux),),
    # The same with the sides swapped.
    "signorini swapped": lambda w, flux: (Complementary(flux, w),),
    # Thin obstacle: u - psi ⊥ dn u.
    "thin obstacle": lambda w, flux: (Complementary(w - psi, flux),),
    # Signorini as three rows: u >= 0, dn u >= 0, u ⊥ dn u.
    "signorini expanded": lambda w, flux: (
        Ge(w, 0),
        Ge(flux, 0),
        Complementary(w, flux),
    ),
    # Unilateral rows alone.
    "value bound": lambda w, flux: (Ge(w, psi),),
    "flux bound": lambda w, flux: (Ge(flux, 0),),
    "flux bound, Le": lambda w, flux: (Le(flux, 0),),
}


def stress(displacement):
    """Linear elasticity: sigma = 2 mu sym(grad u) + lambda tr(sym(grad u)) I."""
    mu, lam = scalar("mu", None), scalar("lambda", None)
    strain = sym(grad(displacement, x))
    return 2 * mu * strain + lam * tr(strain) * identity(2)


def elastic_contact(contact):
    """-div sigma(u) = f; u = 0 on Gamma_D, sigma n = h on Gamma_N, and the rows
    `contact(u_n, sigma_n, sigma_t)` on Gamma_C, where sigma_t is the tangential
    traction against a given tangent field tau."""
    displacement = vector("u")
    sigma = stress(displacement)
    traction_c = dot(Restrict(sigma, GAMMA_C), NORMAL)
    u_n = dot(Restrict(displacement, GAMMA_C), NORMAL)
    sigma_n = dot(traction_c, NORMAL)
    sigma_t = dot(traction_c, vector("tau"))
    problem = Problem(
        (
            Eq(-div(sigma, x), vector("f")).on(OMEGA),
            Eq(Restrict(displacement, GAMMA_D), 0).on(GAMMA_D),
            Eq(dot(Restrict(sigma, GAMMA_N), NORMAL), vector("h")).on(GAMMA_N),
            *(row.on(GAMMA_C) for row in contact(u_n, sigma_n, sigma_t)),
        ),
        partitions=(Partition(D_OMEGA, (GAMMA_D, GAMMA_N, GAMMA_C)),),
    )
    return problem, displacement


GAP = scalar("g")
FRICTION = scalar("F", None)
TRESCA_BOUND = scalar("s", None)

ELASTIC_CONTACTS = {
    # u_n <= g, sigma_n <= 0, (u_n - g) sigma_n = 0 as one complementarity, sigma_t = 0.
    "signorini": lambda un, sn, st: (Complementary(GAP - un, -sn), Eq(st, 0)),
    # The same with every Signorini condition written out.
    "signorini expanded": lambda un, sn, st: (
        Le(un, GAP),
        Le(sn, 0),
        Eq((un - GAP) * sn, 0),
        Eq(st, 0),
    ),
    # Tresca friction |sigma_t| <= s, written squared (there is no abs or norm).
    "tresca": lambda un, sn, st: (
        Complementary(GAP - un, -sn),
        Le(st * st, TRESCA_BOUND**2),
    ),
    # Coulomb friction |sigma_t| <= F |sigma_n|, written squared.
    "coulomb": lambda un, sn, st: (
        Complementary(GAP - un, -sn),
        Le(st * st, FRICTION**2 * sn * sn),
    ),
}


def plasticity(with_multiplier=True):
    """Equilibrium -div sigma(u) = f with u = 0 on the boundary, and the von Mises
    yield condition |dev sigma|^2 <= sigma_y^2, complementary to a plastic
    multiplier gamma (or alone)."""
    displacement = vector("u")
    sigma = stress(displacement)
    deviator = sigma - 0.5 * tr(sigma) * identity(2)
    sigma_y = scalar("sigma_y", None)
    gamma = scalar("gamma")
    yield_function = inner(deviator, deviator) - sigma_y**2
    if with_multiplier:
        flow = Complementary(-yield_function, gamma).on(OMEGA)
    else:
        flow = Le(yield_function, 0).on(OMEGA)
    problem = Problem(
        (
            Eq(-div(sigma, x), vector("f")).on(OMEGA),
            Eq(Restrict(displacement, D_OMEGA), 0).on(D_OMEGA),
            flow,
        )
    )
    unknowns = (displacement, gamma) if with_multiplier else (displacement,)
    return problem, unknowns


def state_constraint(bound):
    """-lap y = f + c with a given control c, y = 0 on the boundary, and the state
    constraint `bound(y)`."""
    y, c = scalar("y"), scalar("c")
    problem = Problem(
        (
            Eq(-lap(y, x), f + c).on(OMEGA),
            Eq(Restrict(y, D_OMEGA), 0).on(D_OMEGA),
            bound(y),
        )
    )
    return problem, y


Y_MAX = scalar("y_max", None)


# Elliptic obstacle --------------------------------------------------------------------

OPERATORS = {
    "laplace": minus_lap,
    "k constant": minus_div_k_const,
    "k(x)": minus_div_k_x,
    "k(u)": minus_div_k_u,
}

OBSTACLES = [
    pytest.param(operator, order, form, id=f"{name}, {order}, {form}")
    for name, operator in OPERATORS.items()
    for order, form in (
        ("pde first", "complementary"),
        ("gap first", "complementary"),
        ("pde first", "expanded"),
    )
]


class TestEllipticObstacle:
    def test_fixture_has_one_complementarity_and_a_dirichlet_boundary(self):
        problem = fixtures.obstacle()
        ctx, weak = analyse(problem, *named(problem, "u"))
        assert ctx.ok
        assert ctx.classification.pde_types == {PdeType.ELLIPTIC}
        assert relations(ctx) == [Relation.COMPLEMENTARITY]
        assert kinds(ctx) == [ConditionKind.DIRICHLET]
        assert counts(ctx) == {"∂Omega": (1, 1)}
        assert_every_inequality_is_an_error(ctx, weak)

    @pytest.mark.parametrize("operator, order, form", OBSTACLES)
    def test_classification(self, operator, order, form):
        ctx, _ = analyse(obstacle_with(operator, order=order, form=form), u)
        result = ctx.classification
        assert ctx.ok
        assert result.pde_types == {PdeType.ELLIPTIC}
        expected = [Relation.COMPLEMENTARITY]
        if form == "expanded":
            expected = [Relation.GE, Relation.GE, Relation.COMPLEMENTARITY]
        assert relations(ctx) == expected
        assert kinds(ctx) == [ConditionKind.DIRICHLET]
        assert counts(ctx) == {"∂Omega": (1, 1)}
        assert spaces(result.space_of) == {"u": FunctionSpace.H1}
        assert not messages(result.diagnostics, Severity.WARNING)

    @pytest.mark.parametrize("operator, order, form", OBSTACLES)
    def test_suggestions(self, operator, order, form):
        ctx, _ = analyse(obstacle_with(operator, order=order, form=form), u)
        found = methods(ctx)
        assert "active-set or semismooth Newton" in found
        # Only k(u) makes the operator itself nonlinear.
        newton = "Newton (or Picard) iteration" in found
        assert newton is (operator is minus_div_k_u)

    @pytest.mark.parametrize("operator, order, form", OBSTACLES)
    def test_weak_form_is_a_clear_error(self, operator, order, form):
        # No bulk equality: no residual. The Dirichlet row stays essential, and every
        # inequality row is reported, none is dropped.
        ctx, weak = analyse(obstacle_with(operator, order=order, form=form), u)
        assert not weak.residuals
        assert [str(c) for c in weak.essential] == ["u|_{∂Omega} = 0 on ∂Omega"]
        assert_every_inequality_is_an_error(ctx, weak)
        assert Severity.ERROR in [d.severity for d in weak.diagnostics]

    def test_the_bulk_inequality_rows_are_typed_by_their_orders(self):
        # -lap u >= f is second order (elliptic), u >= psi has no derivative.
        ctx, _ = analyse(obstacle_with(minus_lap, form="expanded"), u)
        types = [fact.value for fact in ctx.classification.equations]
        assert types == [PdeType.ELLIPTIC, PdeType.ALGEBRAIC, PdeType.ELLIPTIC]

    def test_without_boundary_condition_it_warns(self):
        problem = Problem((Complementary(-lap(u, x) - f, u - psi).on(OMEGA),))
        ctx, _ = analyse(problem, u)
        assert "No boundary conditions on ∂Omega." in messages(
            ctx.classification.diagnostics, Severity.WARNING
        )

    @pytest.mark.parametrize("order", ["pde first", "gap first"])
    def test_complementarity_keeps_the_order_it_was_written_in(self, order):
        ctx, _ = analyse(obstacle_with(minus_lap, order=order), u)
        row, _ = ctx.problem.constraints
        sides = [str(row.lhs), str(row.rhs)]
        expected = ["−∇_x·(∇_x u) − f", "u − psi"]
        assert sides == (expected if order == "pde first" else expected[::-1])


class TestOrientation:
    @pytest.mark.parametrize(
        "build, relation, text",
        [
            (lambda: Le(u, psi), Relation.LE, "u − psi ≤ 0 on Omega"),
            (lambda: Ge(u, psi), Relation.GE, "u − psi ≥ 0 on Omega"),
            # Le(psi, u) states the same as Ge(u, psi) but is kept as written.
            (lambda: Le(psi, u), Relation.LE, "psi − u ≤ 0 on Omega"),
            (lambda: Ge(u, 0), Relation.GE, "u ≥ 0 on Omega"),
        ],
        ids=["Le", "Ge", "Le reversed", "Ge zero"],
    )
    def test_normalized_to_a_residual_against_zero(self, build, relation, text):
        problem = Problem(
            (
                Eq(-lap(u, x), f).on(OMEGA),
                build().on(OMEGA),
                Eq(Restrict(u, D_OMEGA), 0).on(D_OMEGA),
            )
        )
        ctx, weak = analyse(problem, u)
        row = ctx.problem.constraints[1]
        assert (row.rel, str(row)) == (relation, text)
        assert relations(ctx) == [relation]
        # A bound without a complementarity is a projection problem.
        assert "a projection or active-set method" in methods(ctx)
        # The equality compiles: ∫ ∇u·∇v - ∫ f v; the bound is reported.
        assert residual_text(weak, "v_u") == (
            "F[v_u] = + ∫ inner(∇_x u, ∇_x v_u) dx - ∫ inner(f, v_u) dx = 0"
        )
        assert_every_inequality_is_an_error(ctx, weak)

    def test_complementary_sides_of_different_shapes_are_refused(self):
        with pytest.raises(ShapeError):
            Complementary(grad(u, x), psi).on(OMEGA)

    def test_an_unattached_inequality_is_refused(self):
        with pytest.raises(TypeError, match="Attach the set"):
            Problem((Le(u, psi),))


# Two-sided obstacle -------------------------------------------------------------------


class TestTwoSidedObstacle:
    def test_multiplier_formulation_compiles_its_equation(self):
        # -lap u - f - lo + hi = 0 tested with v, integrated by parts once:
        #   ∫ ∇u·∇v - ∮ ∂ₙu v - ∫ f v - ∫ lo v + ∫ hi v,
        # and u = 0 on ∂Omega lets the boundary integral go.
        problem, unknowns = two_sided_with_multipliers()
        ctx, weak = analyse(problem, *unknowns)
        assert residual_text(weak, "v_u") == (
            "F[v_u] = + ∫ inner(∇_x u, ∇_x v_u) dx - ∫ inner(f, v_u) dx"
            " - ∫ inner(lambda_lo, v_u) dx + ∫ inner(lambda_hi, v_u) dx = 0"
        )
        assert len(weak.residuals) == 1
        assert spaces(weak.spaces) == {
            "u": FunctionSpace.H1,
            "lambda_lo": FunctionSpace.L2,
            "lambda_hi": FunctionSpace.L2,
        }
        assert_every_inequality_is_an_error(ctx, weak)

    def test_multiplier_formulation_classification(self):
        problem, unknowns = two_sided_with_multipliers()
        ctx, _ = analyse(problem, *unknowns)
        result = ctx.classification
        assert result.pde_types == {PdeType.SADDLE_POINT}
        assert relations(ctx) == [Relation.COMPLEMENTARITY] * 2
        assert spaces(result.space_of) == {
            "u": FunctionSpace.H1,
            "lambda_lo": FunctionSpace.L2,
            "lambda_hi": FunctionSpace.L2,
        }
        assert counts(ctx) == {"∂Omega": (1, 1)}
        assert "active-set or semismooth Newton" in methods(ctx)

    def test_bounds_on_both_sides(self):
        problem = Problem(
            (
                Eq(-lap(u, x), f).on(OMEGA),
                Ge(u, psi).on(OMEGA),
                Le(u, phi).on(OMEGA),
                Eq(Restrict(u, D_OMEGA), 0).on(D_OMEGA),
            )
        )
        ctx, weak = analyse(problem, u)
        assert relations(ctx) == [Relation.GE, Relation.LE]
        assert_every_inequality_is_an_error(ctx, weak)


# Parabolic obstacle (American option) -------------------------------------------------


class TestAmericanOption:
    @pytest.mark.parametrize("coefficient", ["constant", "x, t", "w"])
    def test_classification(self, coefficient):
        problem, w = american_option(coefficient=coefficient)
        ctx, _ = analyse(problem, w)
        result = ctx.classification
        assert ctx.ok
        assert result.pde_types == {PdeType.PARABOLIC}
        assert relations(ctx) == [Relation.COMPLEMENTARITY]
        assert kinds(ctx) == [ConditionKind.DIRICHLET, ConditionKind.INITIAL]
        assert counts(ctx) == {"∂Omega": (1, 1), "w, order 0": (1, 1)}
        assert spaces(result.space_of) == {"w": FunctionSpace.H1}
        assert not messages(result.diagnostics, Severity.WARNING)
        found = methods(ctx)
        assert any("method of lines" in m for m in found)
        assert "active-set or semismooth Newton" in found
        assert ("Newton (or Picard) iteration" in found) is (coefficient == "w")

    @pytest.mark.parametrize("coefficient", ["constant", "x, t", "w"])
    def test_weak_form_keeps_the_initial_and_essential_data(self, coefficient):
        problem, w = american_option(coefficient=coefficient)
        ctx, weak = analyse(problem, w)
        assert weak.time == t
        assert not weak.residuals
        assert [str(c) for c in weak.essential] == ["w|_{∂Omega × I} = 0 on ∂Omega × I"]
        assert [str(c) for c in weak.constraints] == [
            "w|_{Omega × {t = 0}} − payoff = 0 on Omega × {t = 0}"
        ]
        assert_every_inequality_is_an_error(ctx, weak)

    @pytest.mark.parametrize(
        "initial, expected",
        [
            ("none", (0, 1)),
            ("twice", (2, 1)),
        ],
    )
    def test_missing_or_surplus_initial_data_warns(self, initial, expected):
        problem, w = american_option(initial=initial)
        ctx, _ = analyse(problem, w)
        assert counts(ctx)["w, order 0"] == expected
        have, need = expected
        assert f"On w, order 0: {have} given, {need} needed." in messages(
            ctx.classification.diagnostics, Severity.WARNING
        )

    def test_initial_velocity_of_a_first_order_problem_warns(self):
        problem, w = american_option(initial="with velocity")
        ctx, _ = analyse(problem, w)
        assert messages(ctx.classification.diagnostics, Severity.WARNING)

    def test_complementarity_on_omega_is_lifted_to_all_times(self):
        problem, w = american_option(on=OMEGA)
        ctx, _ = analyse(problem, w)
        assert ctx.problem.constraints[0].on == SPACE_TIME
        assert ctx.problem.constraints[0].rel is Relation.COMPLEMENTARITY
        assert any(
            m.startswith("Lifted to hold at all times")
            for m in messages(ctx.diagnostics, Severity.INFO)
        )


# Scalar Signorini and thin obstacle ---------------------------------------------------

# -lap u = f tested with v: ∫ ∇u·∇v - ∫ f v - ∮ ∂ₙu v. On Gamma_D v = 0. On Gamma_C
# the contact rows are inequalities, which cannot fix the trace of v nor state the
# flux as an equality, so the boundary integral must stay as it is.
RAW_CONTACT_RESIDUAL = (
    "F[v_u] = + ∫ inner(∇_x u, ∇_x v_u) dx - ∫ inner(f, v_u) dx"
    " - ∫ inner(dot((∇_x u)|_{Gamma_C}, n_{∂Omega}), v_u) ds(Gamma_C) = 0"
)


class TestScalarContact:
    @pytest.mark.parametrize(
        "name, expected",
        [
            # The kind follows the trace orders: u is essential, dn u natural.
            ("signorini", [ConditionKind.ROBIN]),
            ("signorini swapped", [ConditionKind.ROBIN]),
            ("thin obstacle", [ConditionKind.ROBIN]),
            (
                "signorini expanded",
                [ConditionKind.DIRICHLET, ConditionKind.NEUMANN, ConditionKind.ROBIN],
            ),
            ("value bound", [ConditionKind.DIRICHLET]),
            ("flux bound", [ConditionKind.NEUMANN]),
            ("flux bound, Le", [ConditionKind.NEUMANN]),
        ],
    )
    def test_kinds_of_the_contact_rows(self, name, expected):
        ctx, _ = analyse(scalar_contact(SCALAR_CONTACTS[name]), u)
        assert ctx.ok
        assert ctx.classification.pde_types == {PdeType.ELLIPTIC}
        assert kinds(ctx) == [ConditionKind.DIRICHLET] + expected

    @pytest.mark.parametrize(
        "name", ["signorini", "signorini swapped", "thin obstacle", "value bound"]
    )
    def test_one_contact_row_is_one_condition(self, name):
        ctx, _ = analyse(scalar_contact(SCALAR_CONTACTS[name]), u)
        assert counts(ctx) == {"Gamma_D": (1, 1), "Gamma_C": (1, 1)}
        assert not messages(ctx.classification.diagnostics, Severity.WARNING)

    def test_expanded_signorini_set_counts_once(self):
        ctx, _ = analyse(scalar_contact(SCALAR_CONTACTS["signorini expanded"]), u)
        assert counts(ctx) == {"Gamma_D": (1, 1), "Gamma_C": (1, 1)}

    @pytest.mark.parametrize("name", SCALAR_CONTACTS)
    def test_contact_boundary_integral_is_kept(self, name):
        ctx, weak = analyse(scalar_contact(SCALAR_CONTACTS[name]), u)
        assert residual_text(weak, "v_u") == RAW_CONTACT_RESIDUAL
        assert [str(c) for c in weak.essential] == ["u|_{Gamma_D} = 0 on Gamma_D"]
        assert_every_inequality_is_an_error(ctx, weak)

    @pytest.mark.parametrize("name", list(SCALAR_CONTACTS))
    def test_every_contact_row_is_reported(self, name):
        ctx, weak = analyse(scalar_contact(SCALAR_CONTACTS[name]), u)
        assert_every_inequality_is_an_error(ctx, weak)
        assert spaces(weak.spaces) == {"u": FunctionSpace.H1}

    def test_without_contact_rows_the_integral_is_kept_with_a_warning(self):
        # The reference for the expected residual: Gamma_C with no condition at all.
        ctx, weak = analyse(scalar_contact(lambda w, flux: ()), u)
        assert residual_text(weak, "v_u") == RAW_CONTACT_RESIDUAL
        assert counts(ctx)["Gamma_C"] == (0, 1)

    def test_signorini_adds_no_robin_term(self):
        _, weak = analyse(scalar_contact(SCALAR_CONTACTS["signorini"]), u)
        assert "inner(u|_{Gamma_C}, v_u)" not in residual_text(weak, "v_u")

    @pytest.mark.parametrize(
        "name", ["signorini", "thin obstacle", "signorini expanded", "flux bound"]
    )
    def test_contact_rows_are_relations_and_get_an_active_set_method(self, name):
        ctx, _ = analyse(scalar_contact(SCALAR_CONTACTS[name]), u)
        assert relations(ctx)
        assert any("active-set" in m for m in methods(ctx))


# Elastic Signorini contact and friction -----------------------------------------------


class TestElasticContact:
    @pytest.mark.parametrize("name", ["signorini", "tresca", "coulomb"])
    def test_classification(self, name):
        problem, displacement = elastic_contact(ELASTIC_CONTACTS[name])
        ctx, _ = analyse(problem, displacement)
        result = ctx.classification
        assert ctx.ok
        assert result.pde_types == {PdeType.ELLIPTIC}
        # Gamma_D fixes u (Dirichlet), Gamma_N the traction (Neumann). On Gamma_C the
        # normal complementarity mixes u_n and sigma_n (Robin), the tangential row
        # holds sigma only (Neumann).
        assert kinds(ctx) == [
            ConditionKind.DIRICHLET,
            ConditionKind.NEUMANN,
            ConditionKind.ROBIN,
            ConditionKind.NEUMANN,
        ]
        # Two components per part: on Gamma_C one normal and one tangential row.
        assert counts(ctx) == {
            "Gamma_D": (2, 2),
            "Gamma_N": (2, 2),
            "Gamma_C": (2, 2),
        }
        assert spaces(result.space_of) == {"u": FunctionSpace.H1}
        assert not messages(result.diagnostics, Severity.WARNING)

    def test_expanded_signorini_counts_one_normal_condition(self):
        problem, displacement = elastic_contact(ELASTIC_CONTACTS["signorini expanded"])
        ctx, _ = analyse(problem, displacement)
        assert counts(ctx)["Gamma_C"] == (2, 2)

    @pytest.mark.parametrize("name", list(ELASTIC_CONTACTS))
    def test_weak_form(self, name):
        # -div sigma = f tested with v: ∫ sigma(u) : ∇v - ∫ f·v - ∮ (sigma n)·v.
        # Gamma_D: v = 0, the term goes. Gamma_N: sigma n = h, so - ∫ h·v ds.
        # Gamma_C: the traction is not stated by an equality, so - ∫ (sigma n)·v ds
        # stays as it is.
        problem, displacement = elastic_contact(ELASTIC_CONTACTS[name])
        ctx, weak = analyse(problem, displacement)
        (residual,) = weak.residuals
        text = str(residual)
        assert "- ∫ inner(f, v_u) dx" in text
        assert "- ∫ inner(h, v_u) ds(Gamma_N)" in text
        assert "Gamma_D" not in text
        assert "inner(2·mu·(0.5·(∇_x u + transpose(∇_x u))), ∇_x v_u) dx" in text
        on_c = [term for term in residual.terms if str(term.measure) == "ds(Gamma_C)"]
        assert [term.sign for term in on_c] == [-1]
        assert str(on_c[0].integrand).startswith("inner(dot((2·mu·")
        assert [str(c) for c in weak.essential] == ["u|_{Gamma_D} = 0 on Gamma_D"]
        assert spaces(weak.spaces) == {"u": FunctionSpace.H1}
        assert_every_inequality_is_an_error(ctx, weak)

    @pytest.mark.parametrize("name", list(ELASTIC_CONTACTS))
    def test_contact_gets_an_active_set_method(self, name):
        problem, displacement = elastic_contact(ELASTIC_CONTACTS[name])
        ctx, _ = analyse(problem, displacement)
        assert relations(ctx)
        assert any("active-set" in m for m in methods(ctx))

    @pytest.mark.parametrize("name", ["tresca", "coulomb"])
    def test_friction_is_analysed_but_not_compiled(self, name):
        problem, displacement = elastic_contact(ELASTIC_CONTACTS[name])
        ctx, weak = analyse(problem, displacement)
        relation_rows = [c.rel for c in inequality_rows(ctx)]
        assert relation_rows == [Relation.COMPLEMENTARITY, Relation.LE]
        # The squared friction bound makes the problem nonlinear.
        assert ctx.nonlinear
        assert_every_inequality_is_an_error(ctx, weak)


# Elastoplastic yield condition --------------------------------------------------------


class TestYieldCondition:
    def test_with_a_plastic_multiplier(self):
        problem, unknowns = plasticity(with_multiplier=True)
        ctx, weak = analyse(problem, *unknowns)
        result = ctx.classification
        assert ctx.ok
        assert relations(ctx) == [Relation.COMPLEMENTARITY]
        assert spaces(result.space_of) == {
            "u": FunctionSpace.H1,
            "gamma": FunctionSpace.L2,
        }
        assert counts(ctx) == {"∂Omega": (2, 2)}
        assert "active-set or semismooth Newton" in methods(ctx)
        # Only the equilibrium equation is compiled; the yield row is an error.
        assert [r.test.variable.name for r in weak.residuals] == ["v_u"]
        assert_every_inequality_is_an_error(ctx, weak)

    def test_yield_bound_alone(self):
        problem, unknowns = plasticity(with_multiplier=False)
        ctx, weak = analyse(problem, *unknowns)
        assert relations(ctx) == [Relation.LE]
        # The yield function is quadratic in grad u.
        assert ctx.nonlinear
        assert "a projection or active-set method" in methods(ctx)
        assert_every_inequality_is_an_error(ctx, weak)


# State constraints in optimal control -------------------------------------------------


class TestStateConstraint:
    def test_pointwise_bound(self):
        problem, y = state_constraint(lambda y: Le(y, Y_MAX).on(OMEGA))
        ctx, weak = analyse(problem, y)
        assert ctx.classification.pde_types == {PdeType.ELLIPTIC}
        assert relations(ctx) == [Relation.LE]
        assert kinds(ctx) == [ConditionKind.DIRICHLET]
        # -lap y = f + c: ∫ ∇y·∇v - ∫ f v - ∫ c v; y = 0 on the boundary.
        assert residual_text(weak, "v_y") == (
            "F[v_y] = + ∫ inner(∇_x y, ∇_x v_y) dx - ∫ inner(f, v_y) dx"
            " - ∫ inner(c, v_y) dx = 0"
        )
        assert_every_inequality_is_an_error(ctx, weak)

    def test_integral_bound_is_a_global_condition(self):
        problem, y = state_constraint(lambda y: Le(integral(y, OMEGA), Y_MAX).on(None))
        ctx, weak = analyse(problem, y)
        assert kinds(ctx) == [ConditionKind.DIRICHLET, ConditionKind.GLOBAL]
        # A global inequality is a relation too (a variational inequality), and it
        # is not kept as an equality constraint of the weak form.
        assert relations(ctx) == [Relation.LE]
        assert not weak.constraints
        assert_every_inequality_is_an_error(ctx, weak)

    def test_varying_bound_reaches_the_state(self):
        problem, y = state_constraint(lambda y: Le(y, Y_MAX).on(OMEGA))
        ctx, _ = analyse(problem, y, varying={Y_MAX: np.ones(5)})
        (axis,) = ctx.task.batch_axes.values()
        assert ctx.inherited_batch_axes == {y: (axis,)}
        assert "inherits p_y_max" in str(ctx.signatures[y])
        assert ctx.ok

    @pytest.mark.parametrize(
        "where",
        [
            "state bound",
            # The varying data is a constant obstacle level in the complementarity.
            "obstacle level",
        ],
    )
    def test_varying_obstacle_is_not_a_right_hand_side(self, where):
        if where == "state bound":
            problem, unknown = state_constraint(lambda y: Le(y, Y_MAX).on(OMEGA))
        else:
            problem, unknown = (
                Problem(
                    (
                        Complementary(-lap(u, x) - f, u - Y_MAX).on(OMEGA),
                        Eq(Restrict(u, D_OMEGA), 0).on(D_OMEGA),
                    )
                ),
                u,
            )
        ctx, _ = analyse(problem, unknown, varying={Y_MAX: np.ones(5)})
        assert ctx.ok
        assert not any("factor the operator once" in m for m in methods(ctx))


# No pass crashes ----------------------------------------------------------------------


def _all_problems():
    yield "obstacle fixture", fixtures.obstacle(), ("u",)
    for name, operator in OPERATORS.items():
        yield f"obstacle {name}", obstacle_with(operator, form="expanded"), ("u",)
    problem, _ = two_sided_with_multipliers()
    yield "two-sided", problem, ("u", "lambda_lo", "lambda_hi")
    for initial in ("none", "payoff", "twice", "with velocity"):
        yield f"american {initial}", american_option(initial=initial)[0], ("w",)
    yield "american lifted", american_option(on=OMEGA)[0], ("w",)
    for name, contact in SCALAR_CONTACTS.items():
        yield f"scalar {name}", scalar_contact(contact), ("u",)
    for name, contact in ELASTIC_CONTACTS.items():
        yield f"elastic {name}", elastic_contact(contact)[0], ("u",)
    yield "plasticity", plasticity()[0], ("u", "gamma")
    yield "state bound", state_constraint(lambda y: Le(y, Y_MAX).on(OMEGA))[0], ("y",)


ALL_PROBLEMS = [pytest.param(p, names, id=label) for label, p, names in _all_problems()]


@pytest.mark.parametrize("problem, names", ALL_PROBLEMS)
def test_report_runs_and_shows_the_classification(problem, names):
    ctx = AnalysisContext(problem.task(unknown=named(problem, *names)))
    report = ctx.report()
    assert ctx.ok
    for section in ("Task", "Signatures", "Normalized", "Classification", "Suggestions"):
        assert f"\n{section}\n" in f"\n{report}"
    assert "⊥" in report or "≤" in report or "≥" in report


@pytest.mark.parametrize("problem, names", ALL_PROBLEMS)
def test_weak_form_reports_every_inequality(problem, names):
    task = problem.task(unknown=named(problem, *names))
    assert_every_inequality_is_an_error(AnalysisContext(task), weak_form(task))
