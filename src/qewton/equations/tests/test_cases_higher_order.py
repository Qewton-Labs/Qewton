# pylint: disable=too-many-lines
"""Higher-order equations, from the problem to its weak form.

Every case builds a problem, classifies it and compiles its weak form, and checks the
condition kinds, counts, spaces and the residual, which is derived by hand in a comment
first. For a bulk equation of spatial order 2m, traces of order < m are essential
(Dirichlet) and the others natural (Neumann); m conditions are needed per component on
every part of the boundary.

Notation in the expected strings: Δu prints as `∇_x·(∇_x u)` and ∂ₙv as
`dot(∇_x v_u, n_{∂Omega})`. The basic identity used throughout (biharmonic):

    ∫ Δ²u v = ∫ Δu Δv + ∮ ∂ₙ(Δu) v - ∮ Δu ∂ₙv

(div rule on Δ²u = div(∇Δu), then grad rule on ∫ ∇Δu·∇v).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from qewton.config.variables import Variable
from qewton.equations import (
    AnalysisContext,
    Boundary,
    Domain,
    Eq,
    FunctionSpace,
    FunctionSymbol,
    Normal,
    Part,
    Partition,
    Problem,
    Product,
    Restrict,
    Slice,
    cross,
    curl,
    d,
    div,
    dot,
    dt,
    grad,
    lap,
    weak_form,
)
from qewton.equations.analysis.classification.conditions import ConditionKind, CountScope
from qewton.equations.analysis.classification.equations import PdeType
from qewton.equations.analysis.context import AnalysisContext
from qewton.equations.analysis.structure.structure import derivative_orders
from qewton.equations.diagnostics import Severity
from qewton.equations.expr.ops import Linearity

DIR, NEU, ROB, INI = (
    ConditionKind.DIRICHLET,
    ConditionKind.NEUMANN,
    ConditionKind.ROBIN,
    ConditionKind.INITIAL,
)

LAP_U = "∇_x·(∇_x u)"
LAP_V = "∇_x·(∇_x v_u)"
DN_V = "dot(∇_x v_u, n_{∂Omega})"
# ∫ ΔuΔv - ∫ fv: the interior of every steady biharmonic problem below.
BIHARMONIC = f"+ ∫ inner({LAP_U}, {LAP_V}) dx - ∫ inner(f, v_u) dx"


# --------------------------------------------------------------------------- helpers


def analyse(problem, *unknowns, **roles):
    task = problem.task(unknown=list(unknowns), **roles)
    return AnalysisContext(task).classification, weak_form(task)


def kinds(classification):
    return [f.value for f in classification.conditions]


def counts(classification, scope=CountScope.BOUNDARY):
    return [f.value for f in classification.counts if f.scope is scope]


def count_by_subject(classification, scope=CountScope.BOUNDARY):
    return {str(f.subject): f.value for f in classification.counts if f.scope is scope}


def warnings(diagnostics):
    return [str(d) for d in diagnostics if d.severity is Severity.WARNING]


def residual_of(weak, row=0):
    return next(r for r in weak.residuals if r.row == row)


def body(weak, row=0):
    """The residual text without the `F[v] = ` prefix and the trailing `= 0`."""
    text = str(residual_of(weak, row))
    return text.split(" = ", 1)[1].rsplit(" = 0", 1)[0]


def interior(weak, row=0):
    return [str(t) for t in residual_of(weak, row).terms if not t.measure.is_boundary]


def boundary(weak, row=0):
    return [str(t) for t in residual_of(weak, row).terms if t.measure.is_boundary]


def spaces(weak):
    return {u.variable.name: s for u, s in weak.spaces.items()}


def plate(dim=2):
    """Ω ⊂ R^dim, the unknown u and the data f, g, h, m and the constants k, D."""
    x = Variable("x", dim=dim)
    omega = Domain("Omega", ambient=x)
    wall = Boundary(omega)
    s = SimpleNamespace(x=x, omega=omega, wall=wall, normal=Normal(wall))
    s.u = FunctionSymbol(Variable("u", dim=1), x)
    for name in ("f", "g", "h", "m", "P"):
        setattr(s, name, FunctionSymbol(Variable(name, dim=1), x))
    s.k = FunctionSymbol(Variable("k", dim=1), None)
    s.D = FunctionSymbol(Variable("D", dim=1), None)
    s.Dx = FunctionSymbol(Variable("D", dim=1), x)
    s.lap = lambda e: lap(e, x)
    s.on = lambda e, where=wall: Restrict(e, where)
    s.dn = lambda e, where=wall: dot(Restrict(grad(e, x), where), s.normal)
    return s


def in_time(dim=2):
    """`plate` with a time t: u, f, h depend on (x, t); side = ∂Ω × T,
    cylinder = Ω × T and start = Ω × {t = 0}."""
    s = plate(dim)
    s.t = Variable("t", dim=1)
    period = Domain("T", ambient=s.t)
    s.side, s.cylinder = Product((s.wall, period)), Product((s.omega, period))
    s.start = Product((s.omega, Slice(s.t, 0.0)))
    for name in ("u", "f", "h"):
        setattr(s, name, FunctionSymbol(Variable(name, dim=1), s.x * s.t))
    s.u0 = FunctionSymbol(Variable("u0", dim=1), s.x)
    return s


def biharmonic(s, *conditions, bulk=None, **problem_args):
    bulk = s.lap(s.lap(s.u)) if bulk is None else bulk
    return Problem((Eq(bulk, s.f).on(s.omega), *conditions), **problem_args)


# ------------------------------------------------------------- biharmonic boundaries


def _clamped(s):
    return Eq(s.on(s.u), s.g).on(s.wall), Eq(s.dn(s.u), s.h).on(s.wall)


def _navier(s):
    return Eq(s.on(s.u), 0).on(s.wall), Eq(s.on(s.lap(s.u)), s.m).on(s.wall)


def _free(s):
    return Eq(s.on(s.lap(s.u)), 0).on(s.wall), Eq(s.dn(s.lap(s.u)), 0).on(s.wall)


def _only_value(s):
    return (Eq(s.on(s.u), 0).on(s.wall),)


def _elastic_support(s):
    # Δu = 0 and the shear condition ∂ₙΔu + k u = 0 mixing orders 3 and 0.
    return (
        Eq(s.on(s.lap(s.u)), 0).on(s.wall),
        Eq(s.dn(s.lap(s.u)) + s.k * s.on(s.u), 0).on(s.wall),
    )


def _rotational_spring(s):
    # u = 0 and the moment condition Δu + k ∂ₙu = 0 mixing orders 2 and 1.
    return (
        Eq(s.on(s.u), 0).on(s.wall),
        Eq(s.on(s.lap(s.u)) + s.k * s.dn(s.u), 0).on(s.wall),
    )


# Pieces: + ∮ ∂ₙΔu v (tested with v) and - ∮ Δu ∂ₙv (tested with ∇v·n).
#   clamped:  u = g fixes v = 0 and ∂ₙu = h fixes ∂ₙv = 0, both pieces drop.
#   navier:   v = 0 drops the first; Δu = m turns the second into - ∮ m ∂ₙv.
#   free:     ∂ₙΔu = 0 and Δu = 0 turn both pieces into nothing.
#   only u:   the first drops, the second is kept raw with a warning; 1 of 2 given.
#   elastic:  Δu = 0 kills the second; ∂ₙΔu = -k u gives + ∮ (-k u) v = - ∮ k u v.
#   spring:   v = 0 drops the first; Δu = -k ∂ₙu gives - ∮ (-k ∂ₙu) ∂ₙv = + ∮ k ∂ₙu ∂ₙv.
BIHARMONIC_SETUPS = {
    "clamped": (_clamped, [DIR, DIR], 2, ""),
    "simply_supported": (_navier, [DIR, NEU], 1, f" - ∫ inner(m, {DN_V}) ds"),
    "free": (_free, [NEU, NEU], 0, ""),
    "elastic_support": (
        _elastic_support,
        [NEU, ROB],
        0,
        " - ∫ inner(k·u|_{∂Omega}, v_u) ds",
    ),
    "rotational_spring": (
        _rotational_spring,
        [DIR, ROB],
        1,
        " + ∫ inner(k·dot((∇_x u)|_{∂Omega}, n_{∂Omega}), " + DN_V + ") ds",
    ),
}

BULK_FORMS = {
    "lap_lap": lambda s: s.lap(s.lap(s.u)),
    "div_grad_div_grad": lambda s: div(grad(div(grad(s.u, s.x), s.x), s.x), s.x),
}


@pytest.mark.parametrize("form", BULK_FORMS)
@pytest.mark.parametrize("setup", BIHARMONIC_SETUPS)
class TestBiharmonicBoundarySetups:
    def run(self, setup, form):
        s = plate()
        build, *_ = BIHARMONIC_SETUPS[setup]
        return analyse(biharmonic(s, *build(s), bulk=BULK_FORMS[form](s)), s.u)

    def test_condition_kinds_follow_the_half_order(self, setup, form):
        classification, _ = self.run(setup, form)
        assert kinds(classification) == BIHARMONIC_SETUPS[setup][1]

    def test_two_conditions_are_given_and_needed(self, setup, form):
        classification, _ = self.run(setup, form)
        assert counts(classification) == [(2, 2)]
        assert not warnings(classification.diagnostics)

    def test_weak_form(self, setup, form):
        _, weak = self.run(setup, form)
        assert body(weak) == BIHARMONIC + BIHARMONIC_SETUPS[setup][3]
        assert not weak.diagnostics

    def test_essential_conditions_and_space(self, setup, form):
        _, weak = self.run(setup, form)
        assert len(weak.essential) == BIHARMONIC_SETUPS[setup][2]
        assert spaces(weak) == {"u": FunctionSpace.H2}
        assert weak.linearity is Linearity.LINEAR


def test_biharmonic_is_elliptic():
    # Stationary of even order 2m: elliptic, like Poisson.
    s = plate()
    classification, _ = analyse(biharmonic(s, *_clamped(s)), s.u)
    assert classification.pde_types == {PdeType.ELLIPTIC}
    assert classification.space_of == {s.u: FunctionSpace.H2}


def test_value_only_is_one_condition_short_and_keeps_the_moment_term():
    # u = 0 drops ∮ ∂ₙΔu v, but nothing states Δu, so - ∮ Δu ∂ₙv stays raw.
    s = plate()
    classification, weak = analyse(biharmonic(s, *_only_value(s)), s.u)
    assert kinds(classification) == [DIR]
    assert counts(classification) == [(1, 2)]
    assert warnings(classification.diagnostics) == [
        "warning: On ∂Omega: 1 given, 2 needed for u.  [∂Omega]"
    ]
    assert body(weak) == (
        BIHARMONIC + f" - ∫ inner(({LAP_U})|_{{∂Omega}}·n_{{∂Omega}}, ∇_x v_u) ds"
    )
    assert any("kept as it is" in w for w in warnings(weak.diagnostics))


def test_no_boundary_conditions_at_all():
    s = plate()
    classification, weak = analyse(biharmonic(s), s.u)
    found = warnings(classification.diagnostics)
    assert any("No boundary conditions" in w for w in found)
    # Both pieces stay raw: + ∮ ∂ₙΔu v - ∮ Δu ∂ₙv.
    assert len(boundary(weak)) == 2
    assert any("there is no condition" in w for w in warnings(weak.diagnostics))


def test_overdetermined_boundary_is_reported():
    # Clamped plus a moment condition: 3 given, 2 needed.
    s = plate()
    extra = Eq(s.on(s.lap(s.u)), s.m).on(s.wall)
    classification, _ = analyse(biharmonic(s, *_clamped(s), extra), s.u)
    assert counts(classification) == [(3, 2)]
    assert warnings(classification.diagnostics)


def test_sliding_condition_drops_the_normal_derivative_term():
    # ∂ₙu = 0 (essential) and ∂ₙΔu = 0 (natural). The pieces: + ∮ ∂ₙΔu v is
    # substituted by 0, - ∮ Δu ∂ₙv vanishes since the test functions have ∂ₙv = 0.
    s = plate()
    conditions = (Eq(s.dn(s.u), 0).on(s.wall), Eq(s.dn(s.lap(s.u)), 0).on(s.wall))
    classification, weak = analyse(biharmonic(s, *conditions), s.u)
    assert kinds(classification) == [DIR, NEU]
    assert body(weak) == BIHARMONIC
    assert not weak.diagnostics


# ------------------------------------------------------ mixed setups on boundary parts


def _parts(s, second):
    clamped, other = Part("Gamma_C", s.wall), Part(second, s.wall)
    return clamped, other, Partition(s.wall, (clamped, other))


def _mixed(s, other_conditions, second="Gamma_S"):
    clamped, other, partition = _parts(s, second)
    conditions = (
        Eq(s.on(s.u, clamped), 0).on(clamped),
        Eq(s.dn(s.u, clamped), 0).on(clamped),
        *other_conditions(s, other),
    )
    return biharmonic(s, *conditions, partitions=(partition,))


# On Γ_C both pieces drop. On the other part:
#   simply supported (u = 0, Δu = m): - ∮ m ∂ₙv ds(Γ_S);
#   free (Δu = 0, ∂ₙΔu = 0): nothing;
#   loaded edge (Δu = 0, ∂ₙΔu = P): + ∮ ∂ₙΔu v = + ∮ P v ds(Γ_F).
MIXED = {
    "clamped_and_simply_supported": (
        lambda s, p: (Eq(s.on(s.u, p), 0).on(p), Eq(s.on(s.lap(s.u), p), s.m).on(p)),
        "Gamma_S",
        [DIR, DIR, DIR, NEU],
        f" - ∫ inner(m, {DN_V}) ds(Gamma_S)",
    ),
    "clamped_and_free": (
        lambda s, p: (
            Eq(s.on(s.lap(s.u), p), 0).on(p),
            Eq(s.dn(s.lap(s.u), p), 0).on(p),
        ),
        "Gamma_F",
        [DIR, DIR, NEU, NEU],
        "",
    ),
    "clamped_and_loaded_edge": (
        lambda s, p: (
            Eq(s.on(s.lap(s.u), p), 0).on(p),
            Eq(s.dn(s.lap(s.u), p), s.P).on(p),
        ),
        "Gamma_F",
        [DIR, DIR, NEU, NEU],
        " + ∫ inner(P, v_u) ds(Gamma_F)",
    ),
}


@pytest.mark.parametrize("case", MIXED)
def test_mixed_conditions_on_a_partitioned_boundary(case):
    others, second, expected_kinds, extra = MIXED[case]
    s = plate()
    classification, weak = analyse(_mixed(s, others, second), s.u)
    assert kinds(classification) == expected_kinds
    assert count_by_subject(classification) == {"Gamma_C": (2, 2), second: (2, 2)}
    assert body(weak) == BIHARMONIC + extra
    assert len(weak.essential) == expected_kinds.count(DIR)
    assert not weak.diagnostics


def test_part_with_only_one_condition_is_counted_per_part():
    # Γ_S has u = 0 only: the count on Γ_S is 1 of 2, and - ∮ Δu ∂ₙv ds(Γ_S) stays.
    s = plate()
    problem = _mixed(s, lambda s, p: (Eq(s.on(s.u, p), 0).on(p),))
    classification, weak = analyse(problem, s.u)
    assert count_by_subject(classification) == {"Gamma_C": (2, 2), "Gamma_S": (1, 2)}
    assert boundary(weak) == [
        f"- ∫ inner(({LAP_U})|_{{Gamma_S}}·n_{{∂Omega}}, ∇_x v_u) ds(Gamma_S)"
    ]
    assert any("Gamma_S" in w for w in warnings(weak.diagnostics))


# -------------------------------------------------------------------- coefficients

# Clamped (u = 0, ∂ₙu = 0), so only the interior term shows where D ends up:
#   D Δ²u, D constant:  D moves onto the test function, ∫ Δu (D Δv);
#   Δ(D Δu):            ∫ D Δu Δv, for D constant or D(x);
#   D(x) Δ²u:           D(x) moves onto v first, ∫ Δu Δ(D v);
#   Δ((1 + u²) Δu):     ∫ (1 + u²) Δu Δv, nonlinear.
COEFFICIENTS = {
    "constant_outside": (
        lambda s: s.D * s.lap(s.lap(s.u)),
        f"+ ∫ inner({LAP_U}, D·{LAP_V}) dx",
        Linearity.LINEAR,
    ),
    "constant_inside": (
        lambda s: s.lap(s.D * s.lap(s.u)),
        f"+ ∫ inner(D·{LAP_U}, {LAP_V}) dx",
        Linearity.LINEAR,
    ),
    "space_dependent_inside": (
        lambda s: s.lap(s.Dx * s.lap(s.u)),
        f"+ ∫ inner(D·{LAP_U}, {LAP_V}) dx",
        Linearity.LINEAR,
    ),
    "space_dependent_outside": (
        lambda s: s.Dx * s.lap(s.lap(s.u)),
        f"+ ∫ inner({LAP_U}, ∇_x·(∇_x (D·v_u))) dx",
        Linearity.LINEAR,
    ),
    "solution_dependent_inside": (
        lambda s: s.lap((1 + s.u**2) * s.lap(s.u)),
        f"+ ∫ inner((1 + u²)·{LAP_U}, {LAP_V}) dx",
        Linearity.NONLINEAR,
    ),
}


@pytest.mark.parametrize("case", COEFFICIENTS)
def test_plate_rigidity_is_kept_in_the_right_place(case):
    bulk, expected, linearity = COEFFICIENTS[case]
    s = plate()
    classification, weak = analyse(biharmonic(s, *_clamped(s), bulk=bulk(s)), s.u)
    assert kinds(classification) == [DIR, DIR]
    assert body(weak) == expected + " - ∫ inner(f, v_u) dx"
    assert weak.linearity is linearity
    assert not weak.diagnostics


def test_moment_condition_with_variable_rigidity_is_substituted():
    # Δ(D(x) Δu) = f, u = 0, D Δu = m: - ∮ D Δu ∂ₙv becomes - ∮ m ∂ₙv.
    s = plate()
    moment = Eq(s.on(s.Dx * s.lap(s.u)), s.m).on(s.wall)
    bulk = s.lap(s.Dx * s.lap(s.u))
    classification, weak = analyse(
        biharmonic(s, Eq(s.on(s.u), 0).on(s.wall), moment, bulk=bulk), s.u
    )
    assert kinds(classification) == [DIR, NEU]
    assert body(weak) == (
        f"+ ∫ inner(D·{LAP_U}, {LAP_V}) dx - ∫ inner(f, v_u) dx"
        f" - ∫ inner(m, {DN_V}) ds"
    )
    assert not weak.diagnostics


def test_moment_condition_scaled_like_the_equation_is_substituted():
    # D Δ²u = f (D constant), u = 0, D Δu = m: the piece - ∮ Δu ∂ₙ(D v) equals
    # - ∮ (D Δu) ∂ₙv = - ∮ m ∂ₙv, so the condition states it.
    s = plate()
    moment = Eq(s.on(s.D * s.lap(s.u)), s.m).on(s.wall)
    bulk = s.D * s.lap(s.lap(s.u))
    _, weak = analyse(biharmonic(s, Eq(s.on(s.u), 0).on(s.wall), moment, bulk=bulk), s.u)
    assert not weak.diagnostics
    assert len(boundary(weak)) == 1
    assert "inner(m," in boundary(weak)[0]


def test_varying_rigidity_adds_a_batch_axis_and_keeps_the_form():
    s = plate()
    problem = biharmonic(s, *_clamped(s), bulk=s.lap(s.D * s.lap(s.u)))
    task = problem.task(
        unknown=[s.u], varying={s.D: np.ones(5)}, fixed={s.omega: object()}
    )
    axis = task.batch_axes[s.D]
    assert AnalysisContext(task).inherited_batch_axes == {s.u: (axis,)}
    _, fixed_weak = analyse(problem, s.u)
    assert body(weak_form(task)) == body(fixed_weak)


# --------------------------------------------------------------------------- 1D beams


def _beam_parts(s):
    left, right = Part("Left", s.wall), Part("Right", s.wall)
    return left, right, Partition(s.wall, (left, right))


def test_clamped_beam_in_one_dimension():
    # u'''' written as Δ²u in 1D: ∫ u'' v'' - ∫ f v, both ends clamped.
    s = plate(dim=1)
    classification, weak = analyse(
        biharmonic(s, Eq(s.on(s.u), 0).on(s.wall), Eq(s.dn(s.u), 0).on(s.wall)), s.u
    )
    assert kinds(classification) == [DIR, DIR]
    assert counts(classification) == [(2, 2)]
    assert body(weak) == BIHARMONIC
    assert not weak.diagnostics


@pytest.mark.parametrize(
    "tip, extra",
    [
        # Free end: Δu = 0, ∂ₙΔu = 0 turn both pieces into nothing.
        (0, ""),
        # Point load at the tip: + ∮ ∂ₙΔu v = + ∮ P v on Right.
        ("P", " + ∫ inner(P, v_u) ds(Right)"),
    ],
)
def test_cantilever_beam(tip, extra):
    s = plate(dim=1)
    left, right, partition = _beam_parts(s)
    shear = s.P if tip == "P" else 0
    conditions = (
        Eq(s.on(s.u, left), 0).on(left),
        Eq(s.dn(s.u, left), 0).on(left),
        Eq(s.on(s.lap(s.u), right), 0).on(right),
        Eq(s.dn(s.lap(s.u), right), shear).on(right),
    )
    classification, weak = analyse(
        biharmonic(s, *conditions, partitions=(partition,)), s.u
    )
    assert kinds(classification) == [DIR, DIR, NEU, NEU]
    assert count_by_subject(classification) == {"Left": (2, 2), "Right": (2, 2)}
    assert body(weak) == BIHARMONIC + extra
    assert len(weak.essential) == 2
    assert not weak.diagnostics


def test_partial_derivative_conditions_have_the_right_kinds():
    # u, u' essential and u'', u''' natural also when written with d(., x).
    s = plate(dim=1)
    x = s.x
    conditions = (
        Eq(s.on(s.u), 0).on(s.wall),
        Eq(s.on(d(s.u, x)), 0).on(s.wall),
        Eq(s.on(d(d(s.u, x), x)), 0).on(s.wall),
        Eq(s.on(d(d(d(s.u, x), x), x)), 0).on(s.wall),
    )
    bulk = d(d(d(d(s.u, x), x), x), x)
    classification, _ = analyse(biharmonic(s, *conditions, bulk=bulk), s.u)
    assert kinds(classification) == [DIR, DIR, NEU, NEU]
    assert counts(classification) == [(4, 2)]


def _max_spatial_order(weak, symbol, time=None):
    return max(
        (
            max((o for a, o in orders.items() if a != time), default=0)
            for r in weak.residuals
            for t in r.terms
            for s, orders in derivative_orders(t.integrand).items()
            if s == symbol
        ),
        default=0,
    )


def test_fourth_partial_derivative_is_integrated_by_parts():
    # ∫ u'''' v = ∫ u'' v'' + [u''' v - u'' v'], and the clamped ends drop the brackets.
    s = plate(dim=1)
    x = s.x
    conditions = (Eq(s.on(s.u), 0).on(s.wall), Eq(s.on(d(s.u, x)), 0).on(s.wall))
    bulk = d(d(d(d(s.u, x), x), x), x)
    _, weak = analyse(biharmonic(s, *conditions, bulk=bulk), s.u)
    assert not weak.diagnostics
    assert _max_spatial_order(weak, s.u) == 2
    assert _max_spatial_order(weak, weak.tests[s.u]) == 2


# ----------------------------------------------------------- Euler–Bernoulli dynamics


def beam_dynamics(boundary_kind="clamped", initial=("u0", "u1")):
    """ρ u_tt + (EI(x) u'')'' = f on I × T in 1D."""
    s = in_time(dim=1)
    t, side, start = s.t, s.side, s.start
    rho = FunctionSymbol(Variable("rho", dim=1), None)
    ei = FunctionSymbol(Variable("EI", dim=1), s.x)
    data = {"u0": s.u0, "u1": FunctionSymbol(Variable("u1", dim=1), s.x)}
    if boundary_kind == "clamped":
        conditions = [Eq(s.on(s.u, side), 0).on(side), Eq(s.dn(s.u, side), 0).on(side)]
    else:  # simply supported: u = 0 and the moment EI u'' = 0
        conditions = [
            Eq(s.on(s.u, side), 0).on(side),
            Eq(s.on(ei * s.lap(s.u), side), 0).on(side),
        ]
    for name in initial:
        value = s.u if name == "u0" else dt(s.u, t)
        conditions.append(Eq(s.on(value, start), data[name]).on(start))
    bulk = rho * dt(dt(s.u, t), t) + s.lap(ei * s.lap(s.u))
    problem = Problem((Eq(bulk, s.f).on(s.cylinder), *conditions), time=t)
    return s, problem


@pytest.mark.parametrize(
    "initial, expected",
    [
        (("u0", "u1"), [(1, 1), (1, 1)]),
        (("u0",), [(1, 1), (0, 1)]),
        (("u0", "u0", "u1"), [(2, 1), (1, 1)]),
        ((), [(0, 1), (0, 1)]),
    ],
)
def test_beam_needs_two_initial_conditions(initial, expected):
    s, problem = beam_dynamics(initial=initial)
    classification, weak = analyse(problem, s.u)
    assert counts(classification, CountScope.INITIAL) == expected
    assert counts(classification) == [(2, 2)]
    balanced = all(have == need for have, need in expected)
    assert bool(warnings(classification.diagnostics)) is not balanced
    assert len(weak.constraints) == len(initial)


def test_beam_classification():
    s, problem = beam_dynamics()
    classification, _ = analyse(problem, s.u)
    # Time order 2 with space order 4: dispersive (no finite propagation speed).
    assert classification.pde_types == {PdeType.DISPERSIVE}
    assert kinds(classification) == [DIR, DIR, INI, INI]


def test_beam_weak_form():
    # ∫ (EI u'')'' v = ∫ EI u'' v'' + ∮ (EI u'')' v - ∮ EI u'' v', next to ∫ ρ u_tt v,
    # and the clamped ends (u = 0, u' = 0 on ∂I × T) drop both boundary terms.
    s, problem = beam_dynamics()
    _, weak = analyse(problem, s.u)
    assert body(weak) == (
        "+ ∫ inner(rho·∂(∂u/∂t)/∂t, v_u) dx"
        f" + ∫ inner(EI·{LAP_U}, {LAP_V}) dx - ∫ inner(f, v_u) dx"
    )
    assert len(weak.essential) == 2
    assert weak.time is s.t
    assert [a.name for a in weak.tests[s.u].coordinates()] == ["x"]
    assert spaces(weak) == {"u": FunctionSpace.H2}
    assert not weak.diagnostics


# --------------------------------------- natural conditions on a space-time boundary


def _heat_neumann():
    # u_t - Δu = 0, ∂ₙu = h on ∂Ω × T: - ∮ ∂ₙu v becomes - ∮ h v.
    s = in_time()
    u, side = s.u, s.side
    problem = Problem(
        (Eq(dt(u, s.t) - s.lap(u), 0).on(s.cylinder), Eq(s.dn(u, side), s.h).on(side)),
        time=s.t,
    )
    return problem, u, "- ∫ inner(h, v_u) ds"


def _plate_navier_in_time():
    # u_t + Δ²u = 0, u = 0 and Δu = h on ∂Ω × T: - ∮ Δu ∂ₙv becomes - ∮ h ∂ₙv.
    s = in_time()
    u, side = s.u, s.side
    problem = Problem(
        (
            Eq(dt(u, s.t) + s.lap(s.lap(u)), 0).on(s.cylinder),
            Eq(s.on(u, side), 0).on(side),
            Eq(s.on(s.lap(u), side), s.h).on(side),
        ),
        time=s.t,
    )
    return problem, u, f"- ∫ inner(h, {DN_V}) ds"


def _beam_simply_supported():
    # The moment EI u'' = 0 on ∂I × T turns - ∮ EI u'' ∂ₙv into nothing.
    s, problem = beam_dynamics("simply_supported")
    return problem, s.u, None


@pytest.mark.parametrize(
    "build", [_heat_neumann, _plate_navier_in_time, _beam_simply_supported]
)
def test_natural_condition_on_the_lateral_boundary_is_substituted(build):
    problem, u, expected = build()
    _, weak = analyse(problem, u)
    assert not weak.diagnostics
    assert boundary(weak) == ([expected] if expected else [])


# ------------------------------------------------------------------- Cahn–Hilliard


def cahn_hilliard(mixed=False, mobility=None, initial=True):
    """c_t - div(M ∇(c³ - c - ε² Δc)) = 0, primal or split with μ."""
    s = in_time()
    c, mu = (FunctionSymbol(Variable(n, dim=1), s.x * s.t) for n in ("c", "mu"))
    eps = FunctionSymbol(Variable("eps", dim=1), None)
    chem = mu if mixed else c**3 - c - eps**2 * s.lap(c)
    flux = grad(chem, s.x) if mobility is None else mobility(c) * grad(chem, s.x)
    constraints = [Eq(dt(c, s.t) - div(flux, s.x), 0).on(s.cylinder)]
    if mixed:
        constraints.append(Eq(mu - (c**3 - c) + eps**2 * s.lap(c), 0).on(s.cylinder))
    constraints += [
        Eq(s.dn(c, s.side), 0).on(s.side),
        Eq(dot(Restrict(flux, s.side), s.normal), 0).on(s.side),
    ]
    if initial:
        constraints.append(Eq(Restrict(c, s.start), s.u0).on(s.start))
    return Problem(constraints, time=s.t), (c, mu) if mixed else (c,)


@pytest.mark.parametrize(
    "mixed, normal_derivative_kind, expected_spaces, types",
    [
        # Order 4 in c: ∂ₙc is essential, the flux natural, c ∈ H2.
        (False, DIR, {"c": FunctionSpace.H2}, {PdeType.PARABOLIC}),
        # Two second-order equations: ∂ₙc and ∂ₙμ are natural, c, μ ∈ H1.
        (True, NEU, {"c": FunctionSpace.H1, "mu": FunctionSpace.H1}, {PdeType.PARABOLIC}),
    ],
)
def test_cahn_hilliard_primal_against_mixed(
    mixed, normal_derivative_kind, expected_spaces, types
):
    problem, unknowns = cahn_hilliard(mixed)
    classification, weak = analyse(problem, *unknowns)
    assert kinds(classification) == [normal_derivative_kind, NEU, INI]
    # Primal: m = 2 for c. Mixed: m = 1 for each of c and μ. Two conditions either way.
    assert counts(classification) == [(2, 2)]
    assert counts(classification, CountScope.INITIAL) == [(1, 1)]
    assert classification.pde_types == types
    assert spaces(weak) == expected_spaces


def test_cahn_hilliard_primal_interior_terms():
    # With w = c³ - c - ε²Δc:  ∫ c_t v - ∫ Δw v = ∫ c_t v + ∫ ∇w·∇v - ∮ ∂ₙw v, and
    # ∇w still has order 3, so ∫ ∇w·∇v = -∫ w Δv + ∮ w ∂ₙv. The interior is
    # ∫ c_t v - ∫ c³ Δv + ∫ c Δv + ∫ ε²Δc Δv.
    problem, unknowns = cahn_hilliard()
    _, weak = analyse(problem, *unknowns)
    lap_v = "∇_x·(∇_x v_c)"
    assert interior(weak) == [
        "+ ∫ inner(∂c/∂t, v_c) dx",
        f"- ∫ inner(c³, {lap_v}) dx",
        f"+ ∫ inner(c, {lap_v}) dx",
        f"+ ∫ inner(eps²·∇_x·(∇_x c), {lap_v}) dx",
    ]


def test_cahn_hilliard_mixed_interior_terms():
    # Row 0: ∫ c_t q + ∫ ∇μ·∇q - ∮ ∂ₙμ q.
    # Row 1: ∫ μ w - ∫ c³ w + ∫ c w + ∫ ε²Δc w, and ε² constant moves onto w:
    #        ∫ ε²Δc w = -∫ ∇c·ε²∇w + ∮ ∂ₙc ε² w.
    problem, unknowns = cahn_hilliard(mixed=True)
    _, weak = analyse(problem, *unknowns)
    q = residual_of(weak, 0).test.variable.name
    w = residual_of(weak, 1).test.variable.name
    assert {q, w} == {"v_c", "v_mu"}
    assert interior(weak, 0) == [
        f"+ ∫ inner(∂c/∂t, {q}) dx",
        f"+ ∫ inner(∇_x mu, ∇_x {q}) dx",
    ]
    assert interior(weak, 1) == [
        f"+ ∫ inner(mu, {w}) dx",
        f"- ∫ inner(c³, {w}) dx",
        f"+ ∫ inner(c, {w}) dx",
        f"- ∫ inner(∇_x c, eps²·∇_x {w}) dx",
    ]
    assert weak.linearity is Linearity.NONLINEAR


@pytest.mark.parametrize("mixed", [False, True], ids=["primal", "mixed"])
def test_cahn_hilliard_no_flux_conditions_leave_no_boundary_terms(mixed):
    # Primal: ∂ₙw = 0 kills -∮ ∂ₙw v, the essential ∂ₙc = 0 kills ∮ w ∂ₙv.
    # Mixed: ∂ₙμ = 0 kills -∮ ∂ₙμ q, ∂ₙc = 0 kills ∮ ∂ₙc ε² w.
    problem, unknowns = cahn_hilliard(mixed)
    _, weak = analyse(problem, *unknowns)
    assert all(not boundary(weak, r.row) for r in weak.residuals)
    assert not weak.diagnostics


def test_cahn_hilliard_with_mobility_moves_it_onto_the_test_function():
    # ∫ -div(M(c)∇μ) v = ∫ M(c)∇μ·∇v - ∮ M ∂ₙμ v, and M(c) moves onto the test
    # function: -∫ μ div(M(c)∇v). div((1 + c²)∇v) holds ∇c only, which H2 allows,
    # so the form needs no third derivative and keeps nothing raw.
    problem, unknowns = cahn_hilliard(mobility=lambda c: 1 + c**2)
    _, weak = analyse(problem, *unknowns)
    assert not warnings(weak.diagnostics)
    assert "∇_x·((1 + c²)·∇_x v_c)" in body(weak)
    assert weak.linearity is Linearity.NONLINEAR


def test_no_flux_with_mobility_is_neumann():
    # M(c) ∂ₙμ = 0 holds a natural trace of μ times a coefficient, no essential trace.
    problem, unknowns = cahn_hilliard(mixed=True, mobility=lambda c: 1 + c**2)
    classification, _ = analyse(problem, *unknowns)
    assert kinds(classification) == [NEU, NEU, INI]


# ------------------------------------------- Swift–Hohenberg and extended Fisher–KPP


def pattern_problem(bulk_of, initial_count=1):
    """u_t + bulk_of(u) = 0 on Ω × T, clamped: u = 0 and ∂ₙu = 0 on ∂Ω × T."""
    s = in_time()
    u, side = s.u, s.side
    conditions = [Eq(s.on(u, side), 0).on(side), Eq(s.dn(u, side), 0).on(side)]
    conditions += [Eq(Restrict(u, s.start), s.u0).on(s.start)] * initial_count
    params = {n: FunctionSymbol(Variable(n, dim=1), None) for n in ("r", "gamma")}
    bulk = Eq(dt(u, s.t) + bulk_of(u, s.lap, params), 0).on(s.cylinder)
    return Problem((bulk, *conditions), time=s.t), u, s.omega, params


def _swift_hohenberg(u, lap_, p):
    # u_t = r u - (1 + Δ)²u - u³  ⇔  u_t + u - r u + 2Δu + Δ²u + u³ = 0
    return u - p["r"] * u + 2 * lap_(u) + lap_(lap_(u)) + u**3


def _extended_fisher_kolmogorov(u, lap_, p):
    # u_t + γ Δ²u - Δu + u³ - u = 0
    return p["gamma"] * lap_(lap_(u)) - lap_(u) + u**3 - u


PATTERNS = {
    # Δ²u gives ∫ ΔuΔv; 2Δu stays (order 2 fits H2); boundary terms drop (clamped).
    "swift_hohenberg": (
        _swift_hohenberg,
        "+ ∫ inner(∂u/∂t, v_u) dx + ∫ inner(u, v_u) dx - ∫ inner(r·u, v_u) dx"
        f" + ∫ inner(2·{LAP_U}, v_u) dx + ∫ inner({LAP_U}, {LAP_V}) dx"
        " + ∫ inner(u³, v_u) dx",
    ),
    # γ constant moves onto the test function: ∫ Δu γΔv.
    "extended_fisher_kolmogorov": (
        _extended_fisher_kolmogorov,
        f"+ ∫ inner(∂u/∂t, v_u) dx + ∫ inner({LAP_U}, gamma·{LAP_V}) dx"
        f" - ∫ inner({LAP_U}, v_u) dx + ∫ inner(u³, v_u) dx - ∫ inner(u, v_u) dx",
    ),
}


@pytest.mark.parametrize("name", PATTERNS)
def test_pattern_forming_weak_form(name):
    bulk_of, expected = PATTERNS[name]
    problem, u, _, _ = pattern_problem(bulk_of)
    classification, weak = analyse(problem, u)
    assert kinds(classification) == [DIR, DIR, INI]
    assert counts(classification) == [(2, 2)]
    assert body(weak) == expected
    assert weak.linearity is Linearity.NONLINEAR
    assert spaces(weak) == {"u": FunctionSpace.H2}
    assert not weak.diagnostics


@pytest.mark.parametrize("name", PATTERNS)
@pytest.mark.parametrize("given", [0, 1, 2])
def test_pattern_forming_initial_counts(name, given):
    problem, u, _, _ = pattern_problem(PATTERNS[name][0], initial_count=given)
    classification, _ = analyse(problem, u)
    assert counts(classification, CountScope.INITIAL) == [(given, 1)]
    assert bool(warnings(classification.diagnostics)) is (given != 1)


def test_swift_hohenberg_with_a_varying_bifurcation_parameter():
    problem, u, omega, params = pattern_problem(_swift_hohenberg)
    task = problem.task(
        unknown=[u], varying={params["r"]: np.linspace(0, 1, 4)}, fixed={omega: object()}
    )
    axis = task.batch_axes[params["r"]]
    assert AnalysisContext(task).inherited_batch_axes == {u: (axis,)}
    assert body(weak_form(task)) == PATTERNS["swift_hohenberg"][1]


# ------------------------------------------------------------------- third order: KdV


def kdv(third, conditions):
    """u_t + u u_x + third(u) = 0 on I × T in 1D."""
    s = in_time(dim=1)
    x, u, side = s.x, s.u, s.side
    traces = {
        "u": s.on(u, side),
        "u_x": s.on(d(u, x), side),
        "u_xx": s.on(s.lap(u), side),
    }
    problem = Problem(
        (
            Eq(dt(u, s.t) + u * d(u, x) + third(u, x), 0).on(s.cylinder),
            *(Eq(traces[name], 0).on(side) for name in conditions),
            Eq(Restrict(u, s.start), s.u0).on(s.start),
        ),
        time=s.t,
    )
    return problem, u


def _uxxx_as_lap_of_dx(u, x):
    return lap(d(u, x), x)


def _uxxx_as_partials(u, x):
    return d(d(d(u, x), x), x)


@pytest.mark.parametrize(
    "conditions, expected_kinds, count",
    [
        (("u", "u_x"), [DIR, DIR], (2, 2)),
        (("u", "u_x", "u_xx"), [DIR, DIR, NEU], (3, 2)),
        (("u",), [DIR], (1, 2)),
    ],
)
def test_kdv_condition_kinds_and_counts(conditions, expected_kinds, count):
    # Order 3: m = 2, so u, u_x are essential and u_xx natural, and the boundary
    # (both ends together, ∂I) is asked for 2 conditions. The well-posed count is 1
    # at the left end and 2 at the right one, which depends on the orientation and
    # is not checked. Time order 1
    # with odd space order 3 is dispersive.
    problem, u = kdv(_uxxx_as_lap_of_dx, conditions)
    classification, _ = analyse(problem, u)
    assert kinds(classification) == [*expected_kinds, INI]
    assert counts(classification) == [count]
    assert counts(classification, CountScope.INITIAL) == [(1, 1)]
    assert classification.pde_types == {PdeType.DISPERSIVE}


def test_kdv_weak_form():
    # ∫ Δ(u_x) v = -∫ ∇u_x·∇v + ∮ ∂ₙu_x v; u = 0 drops the boundary term.
    # One derivative moves to v (r = 3 // 2), so u keeps 2 and needs H2.
    problem, u = kdv(_uxxx_as_lap_of_dx, ("u", "u_x"))
    _, weak = analyse(problem, u)
    assert body(weak) == (
        "+ ∫ inner(∂u/∂t, v_u) dx + ∫ inner(u·∂u/∂x, v_u) dx"
        " - ∫ inner(∇_x (∂u/∂x), ∇_x v_u) dx"
    )
    assert spaces(weak) == {"u": FunctionSpace.H2}
    assert weak.linearity is Linearity.NONLINEAR
    assert not weak.diagnostics


def test_kdv_with_partial_derivatives_is_integrated_by_parts():
    # ∫ u_xxx v = -∫ u_xx v_x + [u_xx v]; u = 0 drops the bracket.
    problem, u = kdv(_uxxx_as_partials, ("u", "u_x"))
    _, weak = analyse(problem, u)
    assert not weak.diagnostics
    assert _max_spatial_order(weak, u, weak.time) == 2


# ---------------------------------------------------------------- sixth order: Δ³


def _traces(s):
    lap_ = s.lap
    return {
        "u": s.on(s.u),
        "dn_u": s.dn(s.u),
        "lap_u": s.on(lap_(s.u)),
        "dn_lap_u": s.dn(lap_(s.u)),
        "lap2_u": s.on(lap_(lap_(s.u))),
        "dn_lap2_u": s.dn(lap_(lap_(s.u))),
    }


def sixth_order(*names):
    s = plate()
    traces = _traces(s)
    bulk = -s.lap(s.lap(s.lap(s.u)))
    conditions = (Eq(traces[n], 0).on(s.wall) for n in names)
    return s, biharmonic(s, *conditions, bulk=bulk)


@pytest.mark.parametrize(
    "trace, kind",
    [
        ("u", DIR),
        ("dn_u", DIR),
        ("lap_u", DIR),
        ("dn_lap_u", NEU),
        ("lap2_u", NEU),
        ("dn_lap2_u", NEU),
    ],
)
def test_sixth_order_trace_kinds(trace, kind):
    # m = 3: traces of order 0, 1, 2 are essential, 3, 4, 5 natural.
    s, problem = sixth_order(trace)
    classification, _ = analyse(problem, s.u)
    assert kinds(classification) == [kind]


@pytest.mark.parametrize(
    "names, count",
    [
        (("u", "dn_u", "lap_u"), (3, 3)),
        (("u", "lap_u", "lap2_u"), (3, 3)),
        (("u", "dn_u"), (2, 3)),
        (tuple(_traces(plate())), (6, 3)),
    ],
)
def test_sixth_order_needs_three_conditions(names, count):
    s, problem = sixth_order(*names)
    classification, _ = analyse(problem, s.u)
    assert counts(classification) == [count]
    assert bool(warnings(classification.diagnostics)) is (count[0] != count[1])


def test_sixth_order_clamped_weak_form_is_symmetric_in_h3():
    # -∫ Δ³u v = ∫ ∇Δ²u·∇v - ∮ ... = -∫ Δ²u Δv + ... = ∫ ∇Δu·∇Δv + boundary terms
    # tested with v, ∂ₙv and Δv. u = ∂ₙu = Δu = 0 fixes the traces of order 0..2, so
    # all of them drop: F = ∫ ∇Δu·∇Δv - ∫ f v, with u ∈ H3.
    s, problem = sixth_order("u", "dn_u", "lap_u")
    _, weak = analyse(problem, s.u)
    assert weak.spaces[s.u].value == "H3"
    assert _max_spatial_order(weak, s.u) == 3
    assert _max_spatial_order(weak, weak.tests[s.u]) == 3
    assert not boundary(weak)
    assert not weak.diagnostics


# ------------------------------------------------------- curl–curl (Maxwell, 3D)


def maxwell(setup):
    """curl(μ⁻¹ curl E) + κ E = J in Ω ⊂ R³."""
    x = Variable("x", dim=3)
    omega = Domain("Omega", ambient=x)
    wall = Boundary(omega)
    e, j, g = (FunctionSymbol(Variable(n, dim=3), x) for n in ("E", "J", "g"))
    h = curl(e, x) / FunctionSymbol(Variable("mu", dim=1), x)
    kappa = FunctionSymbol(Variable("kappa", dim=1), None)
    bulk = Eq(curl(h, x) + kappa * e, j).on(omega)

    def tangential(where):  # n × E = 0
        return Eq(cross(Normal(wall), Restrict(e, where)), 0).on(where)

    def natural(where):  # n × μ⁻¹ curl E = g
        return Eq(cross(Normal(wall), Restrict(h, where)), g).on(where)

    parts = (Part("Gamma_D", wall), Part("Gamma_N", wall))
    conditions = {
        "perfect_conductor": (tangential(wall),),
        "natural": (natural(wall),),
        "mixed": (tangential(parts[0]), natural(parts[1])),
    }.get(setup, ())
    partitions = (Partition(wall, parts),) if setup == "mixed" else ()
    return Problem((bulk, *conditions), partitions=partitions), e


MAXWELL_INTERIOR = (
    "+ ∫ inner(∇_x×E / mu, ∇_x×v_E) dx + ∫ inner(kappa·E, v_E) dx - ∫ inner(J, v_E) dx"
)

# ∫ curl(H)·v = ∫ H·curl v + ∮ (n×H)·v, with H = μ⁻¹ curl E.
#   n×E = 0:      n×v = 0 on the boundary, so (n×H)·v = -H·(n×v) = 0: dropped.
# A tangential condition fixes 2 of the 3 components, and H(curl) needs 2.
#   n×H = g:      + ∮ g·v.
#   mixed:        dropped on Γ_D, + ∮ g·v on Γ_N.
MAXWELL = {
    "perfect_conductor": ([DIR], {"∂Omega": (2, 2)}, 1, ""),
    "natural": ([NEU], {"∂Omega": (2, 2)}, 0, " + ∫ inner(g, v_E) ds"),
    "mixed": (
        [DIR, NEU],
        {"Gamma_D": (2, 2), "Gamma_N": (2, 2)},
        1,
        " + ∫ inner(g, v_E) ds(Gamma_N)",
    ),
}


@pytest.mark.parametrize("setup", MAXWELL)
def test_curl_curl(setup):
    expected_kinds, expected_counts, essential, extra = MAXWELL[setup]
    problem, e = maxwell(setup)
    classification, weak = analyse(problem, e)
    assert kinds(classification) == expected_kinds
    # n×E has three rows, but only its two tangential components are conditions.
    assert count_by_subject(classification) == expected_counts
    assert classification.space_of == {e: FunctionSpace.H_CURL}
    assert body(weak) == MAXWELL_INTERIOR + extra
    assert len(weak.essential) == essential
    assert spaces(weak) == {"E": FunctionSpace.H_CURL}
    assert not weak.diagnostics


def test_curl_curl_without_conditions_keeps_the_tangential_trace():
    problem, e = maxwell("none")
    classification, weak = analyse(problem, e)
    found = warnings(classification.diagnostics)
    assert any("No boundary conditions" in w for w in found)
    assert body(weak) == (
        MAXWELL_INTERIOR + " + ∫ inner(cross(n_{∂Omega}, (∇_x×E / mu)|_{∂Omega}), v_E) ds"
    )
    assert any("no condition on it" in w for w in warnings(weak.diagnostics))
