"""Catalog: integro-differential, nonlocal and delay problems through the whole pipeline.

For each problem the classification (PDE type, condition kinds and counts, spaces,
linearity, decoupled axes) and the weak form are checked. Every expected weak form is
derived by hand in a comment above its assertion. Notation of the derivations: v is
the test function, n the outer normal, u_τ = u(t - τ) the delayed unknown.
"""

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
    Periodic,
    Problem,
    Product,
    Restrict,
    Shift,
    Slice,
    div,
    dot,
    dt,
    grad,
    integral,
    lap,
    mean,
    shift,
    weak_form,
)
from qewton.equations.analysis.classification.conditions import ConditionKind, CountScope
from qewton.equations.analysis.classification.equations import PdeType
from qewton.equations.diagnostics import Severity
from qewton.equations.expr.ops import Linearity

DIRICHLET, NEUMANN, ROBIN = (
    ConditionKind.DIRICHLET,
    ConditionKind.NEUMANN,
    ConditionKind.ROBIN,
)
INITIAL, GLOBAL, PERIODIC = (
    ConditionKind.INITIAL,
    ConditionKind.GLOBAL,
    ConditionKind.PERIODIC,
)

# Printed pieces that recur in the expected weak forms.
STIFFNESS = "+ ∫ inner(∇_x u, ∇_x v_u) dx"
MASS_RATE = "+ ∫ inner(∂u/∂t, v_u) dx"
MEAN_TERM = "+ ∫ inner(∫_{Omega} u / ∫_{Omega} 1, v_u) dx"
SOURCE_F = "- ∫ inner(f, v_u) dx"
HUTCHINSON_REACTION = "- ∫ inner(r·u(t + −tau)·(1 − u), v_u) dx"


def fn(name, inputs=None):
    """A scalar function of `inputs` (a constant for None)."""
    return FunctionSymbol(Variable(name, dim=1), inputs)


def residual_terms(weak, test="v_u"):
    (residual,) = [r for r in weak.residuals if r.test.variable.name == test]
    return [str(term) for term in residual.terms]


def messages(diagnostics, severity=None):
    return [d.message for d in diagnostics if severity is None or d.severity is severity]


def condition_kinds(ctx):
    return [f.value for f in ctx.classification.conditions]


def count_values(ctx, scope=None):
    return [f.value for f in ctx.classification.counts if scope in (None, f.scope)]


def any_message(diagnostics, text, severity=None):
    return any(text in m for m in messages(diagnostics, severity))


# ---------------------------------------------------------------------------------------
# Nonlocal mean-field problem: -div(k grad u) + mean(u) = f on Omega.
# ---------------------------------------------------------------------------------------


class Space2D:
    """Omega in R^2 with a boundary split into Gamma_D and Gamma_N."""

    def __init__(self):
        self.x = Variable("x", dim=2)
        self.omega = Domain("Omega", ambient=self.x)
        self.boundary = Boundary(self.omega)
        self.gamma_d = Part("Gamma_D", self.boundary)
        self.gamma_n = Part("Gamma_N", self.boundary)
        self.normal = Normal(self.boundary)
        self.u = fn("u", self.x)
        self.f = fn("f", self.x)
        self.h = fn("h", self.x)
        self.alpha = fn("alpha")

    def normal_derivative(self, on):
        return dot(Restrict(grad(self.u, self.x), on), self.normal)

    def boundary_conditions(self, bc):
        """The conditions and partitions of one boundary setup for -lap u."""
        whole, u = self.boundary, self.u
        if bc == "dirichlet":
            return (Eq(Restrict(u, whole), 0).on(whole),), ()
        if bc == "neumann":
            return (Eq(self.normal_derivative(whole), self.h).on(whole),), ()
        if bc == "robin":
            robin = self.normal_derivative(whole) + self.alpha * Restrict(u, whole)
            return (Eq(robin, self.h).on(whole),), ()
        assert bc == "mixed"
        gd, gn = self.gamma_d, self.gamma_n
        conditions = (
            Eq(Restrict(u, gd), 0).on(gd),
            Eq(self.normal_derivative(gn), self.h).on(gn),
        )
        return conditions, (Partition(whole, (gd, gn)),)


def mean_field(bc="dirichlet", coefficient=None):
    """-div(k grad u) + mean(u) = f with the boundary setup `bc`; -lap u for k None."""
    s = Space2D()
    if coefficient is None:
        operator = -lap(s.u, s.x)
    else:
        k = {
            "constant": fn("k"),
            "x": fn("k", s.x),
            "u": 1 + s.u * s.u,
        }[coefficient]
        operator = -div(k * grad(s.u, s.x), s.x)
    conditions, partitions = s.boundary_conditions(bc)
    bulk = Eq(operator + mean(s.u, s.omega), s.f).on(s.omega)
    problem = Problem((bulk, *conditions), partitions=partitions)
    return problem.task(unknown=[s.u])


class TestMeanField:
    @pytest.mark.parametrize(
        "bc, kinds, counts",
        [
            ("dirichlet", [DIRICHLET], [(1, 1)]),
            ("neumann", [NEUMANN], [(1, 1)]),
            ("robin", [ROBIN], [(1, 1)]),
            ("mixed", [DIRICHLET, NEUMANN], [(1, 1), (1, 1)]),
        ],
    )
    def test_classification(self, bc, kinds, counts):
        ctx = AnalysisContext(mean_field(bc))
        assert ctx.ok
        assert ctx.classification.pde_types == {PdeType.ELLIPTIC}
        assert condition_kinds(ctx) == kinds
        assert count_values(ctx) == counts
        assert not ctx.classification.diagnostics
        assert set(ctx.classification.space_of.values()) == {FunctionSpace.H1}

    def test_the_mean_is_a_linear_nonlocal_term(self):
        ctx = AnalysisContext(mean_field())
        assert not ctx.nonlinear
        operator_split, *_ = ctx.splits
        assert [t.linearity for t in operator_split.operator] == [Linearity.LINEAR] * 2
        # Space is differentiated and integrated over: nothing is pointwise.
        assert not ctx.decoupled_axes

    # ∫ (-Δu + mean u - f) v = ∫ ∇u·∇v + ∫ mean(u) v - ∫ f v - ∮ ∂ₙu v.
    # The mean stays an interior term, tested as a whole with v. The boundary term:
    #   dirichlet: v = 0 on ∂Ω, so it is dropped and u = 0 is essential;
    #   neumann:   ∂ₙu = h gives -∮ h v;
    #   robin:     ∂ₙu = h - αu gives +∮ αu v - ∮ h v;
    #   mixed:     dropped on Γ_D, -∮_{Γ_N} h v.
    @pytest.mark.parametrize(
        "bc, boundary, essential",
        [
            ("dirichlet", [], 1),
            ("neumann", ["- ∫ inner(h, v_u) ds"], 0),
            (
                "robin",
                ["+ ∫ inner(alpha·u|_{∂Omega}, v_u) ds", "- ∫ inner(h, v_u) ds"],
                0,
            ),
            ("mixed", ["- ∫ inner(h, v_u) ds(Gamma_N)"], 1),
        ],
    )
    def test_weak_form(self, bc, boundary, essential):
        weak = weak_form(mean_field(bc))
        assert residual_terms(weak) == [STIFFNESS, MEAN_TERM, SOURCE_F, *boundary]
        assert len(weak.essential) == essential
        assert not weak.diagnostics
        assert set(weak.spaces.values()) == {FunctionSpace.H1}
        assert weak.linearity is Linearity.LINEAR

    def test_the_mean_is_an_operator_term_of_the_form(self):
        weak = weak_form(mean_field("neumann"))
        (residual,) = weak.residuals
        assert [str(t) for t in weak.operator_terms(residual)] == [STIFFNESS, MEAN_TERM]

    # ∫ -div(k ∇u) v = ∫ k∇u·∇v (Dirichlet: no boundary term), whatever k depends on.
    @pytest.mark.parametrize(
        "coefficient, stiffness, linearity",
        [
            ("constant", "+ ∫ inner(k·∇_x u, ∇_x v_u) dx", Linearity.LINEAR),
            ("x", "+ ∫ inner(k·∇_x u, ∇_x v_u) dx", Linearity.LINEAR),
            ("u", "+ ∫ inner((1 + u·u)·∇_x u, ∇_x v_u) dx", Linearity.NONLINEAR),
        ],
    )
    def test_coefficients(self, coefficient, stiffness, linearity):
        task = mean_field("dirichlet", coefficient)
        ctx = AnalysisContext(task)
        assert ctx.nonlinear is (linearity is Linearity.NONLINEAR)
        weak = weak_form(task)
        assert residual_terms(weak) == [stiffness, MEAN_TERM, SOURCE_F]
        assert weak.linearity is linearity
        assert not weak.diagnostics


# ---------------------------------------------------------------------------------------
# Pure Neumann problem with a global zero-mean condition.
# ---------------------------------------------------------------------------------------


def zero_mean(form="integral", neumann=True):
    s = Space2D()
    side = integral(s.u, s.omega) if form == "integral" else mean(s.u, s.omega)
    constraints = [Eq(-lap(s.u, s.x), s.f).on(s.omega)]
    if neumann:
        constraints.append(Eq(s.normal_derivative(s.boundary), s.h).on(s.boundary))
    constraints.append(Eq(side, 0).on(None))
    return Problem(constraints).task(unknown=[s.u])


class TestZeroMeanNeumann:
    @pytest.mark.parametrize("form", ["integral", "mean"])
    def test_the_zero_mean_is_global(self, form):
        ctx = AnalysisContext(zero_mean(form))
        assert ctx.ok
        assert condition_kinds(ctx) == [NEUMANN, GLOBAL]
        assert ctx.classification.pde_types == {PdeType.ELLIPTIC}
        # Only the boundary is counted; the global condition has no count of its own.
        assert count_values(ctx) == [(1, 1)]
        assert not ctx.classification.diagnostics

    # ∫ -Δu v = ∫ ∇u·∇v - ∮ ∂ₙu v, and ∂ₙu = h gives -∮ h v. The zero mean is not
    # part of the form: it stays next to it as a constraint, and nothing is essential.
    @pytest.mark.parametrize("form", ["integral", "mean"])
    def test_weak_form_keeps_the_global_condition(self, form):
        weak = weak_form(zero_mean(form))
        assert residual_terms(weak) == [STIFFNESS, SOURCE_F, "- ∫ inner(h, v_u) ds"]
        assert len(weak.constraints) == 1
        assert weak.constraints[0].on is None
        assert not weak.essential
        assert not weak.diagnostics

    # Without the Neumann condition the flux ∮ ∂ₙu v is not known: kept with warnings.
    def test_without_the_neumann_condition_the_flux_is_kept_raw(self):
        task = zero_mean(neumann=False)
        assert any_message(
            AnalysisContext(task).classification.diagnostics, "No boundary conditions"
        )
        weak = weak_form(task)
        assert residual_terms(weak)[-1] == (
            "- ∫ inner(dot((∇_x u)|_{∂Omega}, n_{∂Omega}), v_u) ds"
        )
        assert Severity.WARNING in [d.severity for d in weak.diagnostics]


# ---------------------------------------------------------------------------------------
# Fredholm and Volterra kernels: an integral over a second coordinate.
# ---------------------------------------------------------------------------------------


def fredholm_with_copy():
    """-Δu(x) + ∫ k(x, y) u(y) dy = f, with u(y) written as a function of y."""
    s = Space2D()
    y = Variable("y", dim=2)
    copy = Domain("Omega_y", ambient=y)
    u_y = fn("u", y)
    k = fn("k", s.x * y)
    bulk = Eq(-lap(s.u, s.x) + integral(k * u_y, copy), s.f).on(s.omega)
    wall = Eq(Restrict(s.u, s.boundary), 0).on(s.boundary)
    return Problem((bulk, wall)).task(unknown=[s.u], fixed={k: 1.0, s.f: 1.0})


class TestFredholm:
    """The package has no way to evaluate the unknown u(x) at a second coordinate y:
    u(y) is a different function. These tests record that behaviour (a design gap)."""

    def test_u_of_y_is_a_different_function_and_is_flagged(self):
        task = fredholm_with_copy()
        ctx = AnalysisContext(task)
        assert ctx.ok
        assert any_message(ctx.diagnostics, "u is neither unknown nor given a value")
        bulk = ctx.splits[0]
        assert [str(t.expr) for t in bulk.source][0] == "∫_{Omega_y} (k·u)"

    # As written, ∫ k u_y dy is data: + ∫ (∫ k u_y dy) v dx is a source term.
    def test_the_kernel_term_is_kept_as_an_interior_term(self):
        weak = weak_form(fredholm_with_copy())
        assert residual_terms(weak) == [
            STIFFNESS,
            "+ ∫ inner(∫_{Omega_y} (k·u), v_u) dx",
            SOURCE_F,
        ]
        (residual,) = weak.residuals
        assert [str(t) for t in weak.operator_terms(residual)] == [STIFFNESS]
        assert len(weak.essential) == 1


def kernel_problem(kind):
    """An equation with a known kernel integrated against known data.

    fredholm: q(x) = ∫_{Ω_y} K(x, y) m(y) dy on Ω.
    volterra: ∂ₜu - Δu + ∫_S K(t, s) m(x, s) ds = 0 on Ω × I, with u(0) given.
    """
    if kind == "fredholm":
        x, y = Variable("x", dim=2), Variable("y", dim=2)
        kernel, data, q = fn("K", x * y), fn("m", y), fn("q", x)
        bulk = Eq(q, integral(kernel * data, Domain("Omega_y", ambient=y)))
        problem = Problem((bulk.on(Domain("Omega", ambient=x)),))
        return problem.task(unknown=[q], fixed={kernel: 1.0, data: 1.0})
    x, t, s = Variable("x", dim=2), Variable("t", dim=1), Variable("s", dim=1)
    omega, interval = Domain("Omega", ambient=x), Domain("I", ambient=t)
    u, kernel, data = fn("u", x * t), fn("K", t * s), fn("m", x * s)
    start = Product((omega, Slice(t, 0.0)))
    memory = integral(kernel * data, Domain("S", ambient=s))
    problem = Problem(
        (
            Eq(dt(u, t) - lap(u, x) + memory, 0).on(Product((omega, interval))),
            Eq(Restrict(u, Boundary(omega)), 0).on(Boundary(omega)),
            Eq(Restrict(u, start), 0).on(start),
        ),
        time=t,
    )
    return problem.task(unknown=[u], fixed={kernel: 1.0, data: 1.0})


class TestKnownKernels:
    @pytest.mark.parametrize("kind", ["fredholm", "volterra"])
    def test_passes_the_pipeline(self, kind):
        assert AnalysisContext(kernel_problem(kind)).ok

    # K(x, y) inside ∫ dy in an equation on Ω is evaluated on Ω × Ω_y: x is used.
    @pytest.mark.parametrize("kind", ["fredholm", "volterra"])
    def test_the_outer_coordinate_of_a_kernel_is_used(self, kind):
        ctx = AnalysisContext(kernel_problem(kind))
        assert not any_message(ctx.diagnostics, "is declared to depend on")


# ---------------------------------------------------------------------------------------
# Population model with nonlocal competition: u_t - D Δu = r u (1 - ∫u).
# ---------------------------------------------------------------------------------------


class SpaceTime:
    """Omega × I with history interval H, and the functions of the examples."""

    def __init__(self):
        self.x = Variable("x", dim=2)
        self.t = Variable("t", dim=1)
        self.omega = Domain("Omega", ambient=self.x)
        self.boundary = Boundary(self.omega)
        self.interval = Domain("I", ambient=self.t)
        self.history = Domain("H", ambient=self.t)
        self.bulk = Product((self.omega, self.interval))
        self.side = Product((self.boundary, self.interval))
        self.past = Product((self.omega, self.history))
        self.start = Product((self.omega, Slice(self.t, 0.0)))
        self.normal = Normal(self.boundary)
        self.u = fn("u", self.x * self.t)
        self.phi = fn("phi", self.x * self.t)
        self.u0 = fn("u0", self.x)
        self.g = fn("g", self.x * self.t)
        self.r, self.tau = fn("r"), fn("tau")
        self.alpha, self.beta = fn("alpha"), fn("beta")

    def initial(self, which):
        """History on Omega × H, u(0) on the slice, both, or none."""
        u, past, start = self.u, self.past, self.start
        on_history = Eq(Restrict(u, past), self.phi).on(past)
        on_slice = Eq(Restrict(u, start), self.u0).on(start)
        return {
            "history": (on_history,),
            "slice": (on_slice,),
            "both": (on_history, on_slice),
            "twice": (on_slice, Eq(Restrict(u, start), 0).on(start)),
            "none": (),
        }[which]

    def delayed(self, expr=None):
        return shift(self.u if expr is None else expr, self.t, -self.tau)


def population(nonlocal_=True, diffusion=False, initial="slice"):
    s = SpaceTime()
    competition = integral(s.u, s.omega) if nonlocal_ else s.u
    lhs = dt(s.u, s.t)
    constraints = []
    if diffusion:
        d = fn("D")
        lhs = lhs - d * lap(s.u, s.x)
        flux = dot(Restrict(grad(s.u, s.x), s.boundary), s.normal)
        constraints.append(Eq(flux, 0).on(s.side))
    constraints.insert(0, Eq(lhs, s.r * s.u * (1 - competition)).on(s.bulk))
    problem = Problem((*constraints, *s.initial(initial)), time=s.t)
    return problem.task(unknown=[s.u])


class TestNonlocalPopulation:
    @pytest.mark.parametrize("nonlocal_, decoupled", [(True, ()), (False, ("x",))])
    def test_the_integral_couples_space(self, nonlocal_, decoupled):
        ctx = AnalysisContext(population(nonlocal_))
        assert ctx.nonlinear
        assert tuple(a.name for a in ctx.decoupled_axes) == decoupled
        assert ctx.classification.pde_types == {PdeType.ODE}
        assert set(ctx.classification.space_of.values()) == {FunctionSpace.L2}

    # ∫ (u_t - r u (1 - ∫u)) v = ∫ u_t v - ∫ r u (1 - ∫u) v; nothing is integrated by
    # parts, so the space is L2 and there is no boundary term.
    def test_weak_form_without_diffusion(self):
        weak = weak_form(population())
        assert residual_terms(weak) == [
            MASS_RATE,
            "- ∫ inner(r·u·(1 − ∫_{Omega} u), v_u) dx",
        ]
        assert weak.linearity is Linearity.NONLINEAR
        assert set(weak.spaces.values()) == {FunctionSpace.L2}
        assert len(weak.constraints) == 1  # u(0) = u0
        assert not weak.diagnostics

    # ∫ -D Δu v = ∫ ∇u·D∇v - ∮ ∂ₙu D v, and ∂ₙu = 0 removes the boundary term.
    def test_weak_form_with_diffusion_and_no_flux(self):
        task = population(diffusion=True)
        ctx = AnalysisContext(task)
        assert ctx.classification.pde_types == {PdeType.PARABOLIC}
        assert condition_kinds(ctx) == [NEUMANN, INITIAL]
        weak = weak_form(task)
        assert residual_terms(weak) == [
            MASS_RATE,
            "+ ∫ inner(∇_x u, D·∇_x v_u) dx",
            "- ∫ inner(r·u·(1 − ∫_{Omega} u), v_u) dx",
        ]
        assert set(weak.spaces.values()) == {FunctionSpace.H1}
        assert not weak.diagnostics

    @pytest.mark.parametrize(
        "initial, count, warned",
        [("slice", (1, 1), False), ("none", (0, 1), True), ("twice", (2, 1), True)],
    )
    def test_initial_data_count(self, initial, count, warned):
        ctx = AnalysisContext(population(initial=initial))
        assert count_values(ctx, CountScope.INITIAL) == [count]
        assert any_message(ctx.classification.diagnostics, "u, order 0") is warned


# ---------------------------------------------------------------------------------------
# Delay ODE: w'(t) = -a w(t - tau), with history psi on H.
# ---------------------------------------------------------------------------------------


class DelayOde:
    def __init__(self):
        self.t = Variable("t", dim=1)
        self.interval = Domain("I", ambient=self.t)
        self.history = Domain("H", ambient=self.t)
        self.start = Slice(self.t, 0.0)
        self.w = fn("w", self.t)
        self.psi = fn("psi", self.t)
        self.w0, self.a, self.b = fn("w0"), fn("a"), fn("b")
        self.tau, self.tau2 = fn("tau"), fn("tau2")

    def initial(self, which):
        on_history = Eq(Restrict(self.w, self.history), self.psi).on(self.history)
        on_slice = Eq(Restrict(self.w, self.start), self.w0).on(self.start)
        return {
            "history": (on_history,),
            "slice": (on_slice,),
            "both": (on_history, on_slice),
            "none": (),
        }[which]

    def problem(self, rhs=None, initial="history"):
        rhs = -self.a * shift(self.w, self.t, -self.tau) if rhs is None else rhs
        bulk = Eq(dt(self.w, self.t), rhs).on(self.interval)
        return Problem((bulk, *self.initial(initial)), time=self.t)


HISTORY_WARNING = "needs history on an interval"
SLICE_WARNING = "is not enough for a delay"


class TestDelayOde:
    @pytest.mark.parametrize(
        "initial, count, history_warned, slice_warned",
        [
            ("history", (1, 1), False, False),
            ("slice", (1, 1), True, True),
            ("none", (0, 1), True, False),
            ("both", (2, 1), False, True),
        ],
    )
    def test_history_data(self, initial, count, history_warned, slice_warned):
        ode = DelayOde()
        ctx = AnalysisContext(ode.problem(initial=initial).task(unknown=[ode.w]))
        assert ctx.ok
        assert ctx.classification.pde_types == {PdeType.ODE}
        assert set(condition_kinds(ctx)) <= {INITIAL}
        assert count_values(ctx, CountScope.INITIAL) == [count]
        count_warning = any_message(ctx.classification.diagnostics, "w, order 0")
        assert count_warning is (count[0] != count[1])
        assert any_message(ctx.diagnostics, HISTORY_WARNING) is history_warned
        assert any_message(ctx.diagnostics, SLICE_WARNING) is slice_warned

    def test_the_delay_couples_time_and_is_linear(self):
        ode = DelayOde()
        ctx = AnalysisContext(ode.problem().task(unknown=[ode.w]))
        assert not ctx.nonlinear
        assert not ctx.decoupled_axes

    def test_several_delays(self):
        ode = DelayOde()
        rhs = -ode.a * shift(ode.w, ode.t, -ode.tau) - ode.b * shift(
            ode.w, ode.t, -ode.tau2
        )
        problem = ode.problem(rhs)
        data = {f: 1.0 for f in (ode.a, ode.b, ode.tau, ode.tau2, ode.psi)}
        ctx = AnalysisContext(problem.task(unknown=[ode.w], fixed=data))
        shifts = [n for n in problem.constraints[0].nodes() if isinstance(n, Shift)]
        assert {str(s.offset) for s in shifts} == {"−tau", "−tau2"}
        assert ctx.classification.pde_types == {PdeType.ODE}
        assert not ctx.nonlinear
        assert not ctx.diagnostics

    def test_a_shift_forward_is_an_advance(self):
        ode = DelayOde()
        problem = ode.problem(-ode.a * shift(ode.w, ode.t, 1.0))
        ctx = AnalysisContext(problem.task(unknown=[ode.w]))
        assert any_message(ctx.diagnostics, "looks ahead in time")

    # An equation in time only has no spatial weak form: it is reported, not compiled.
    def test_weak_form_reports_an_equation_in_time_only(self):
        ode = DelayOde()
        weak = weak_form(ode.problem(initial="history").task(unknown=[ode.w]))
        assert not weak.residuals
        assert len(weak.constraints) == 1
        assert any_message(
            weak.diagnostics, "An equation in time only is not compiled", Severity.ERROR
        )

    def test_a_state_dependent_delay_is_rejected(self):
        ode = DelayOde()
        with pytest.raises(ValueError, match="must be constant"):
            shift(ode.w, ode.t, -ode.w)

    def test_an_unknown_delay_makes_the_equation_nonlinear(self):
        ode = DelayOde()
        ctx = AnalysisContext(ode.problem().task(unknown=[ode.w, ode.tau]))
        assert ctx.splits[0].linearity is Linearity.NONLINEAR

    # The delay τ enters through the shift: not affine. The rate a is a factor: affine.
    @pytest.mark.parametrize("name, affine", [("tau", False), ("a", True)])
    def test_varying_parameter(self, name, affine):
        ode = DelayOde()
        varying = getattr(ode, name)
        others = {s: 1.0 for s in (ode.a, ode.tau, ode.psi) if s != varying}
        task = ode.problem().task(
            unknown=[ode.w], varying={varying: np.array([0.5, 1.0])}, fixed=others
        )
        ctx = AnalysisContext(task)
        assert ctx.ok and not ctx.diagnostics
        placements = [(p.part, p.affine) for p in ctx.batch_placement]
        assert placements == [("operator", affine)]
        assert [a.name for a in ctx.inherited_batch_axes[ode.w]] == [f"p_{name}"]


def test_a_difference_equation_only_couples_time():
    s = SpaceTime()
    bulk = Eq(s.u, s.alpha * s.delayed()).on(s.bulk)
    problem = Problem((bulk, *s.initial("slice")), time=s.t)
    task = problem.task(unknown=[s.u])
    ctx = AnalysisContext(task)
    assert [a.name for a in ctx.decoupled_axes] == ["x"]
    assert ctx.classification.pde_types == {PdeType.ALGEBRAIC}
    # ∫ (u - α u_τ) v = ∫ u v - ∫ α u_τ v; no derivative, so L2.
    weak = weak_form(task)
    assert residual_terms(weak) == [
        "+ ∫ inner(u, v_u) dx",
        "- ∫ inner(alpha·u(t + −tau), v_u) dx",
    ]
    assert set(weak.spaces.values()) == {FunctionSpace.L2}


# ---------------------------------------------------------------------------------------
# Hutchinson delay reaction-diffusion: u_t - D Δu = r u(t - tau) (1 - u).
# ---------------------------------------------------------------------------------------


def hutchinson(bc="dirichlet", coefficient="constant", form="lap", initial="slice"):
    s = SpaceTime()
    d = {
        "constant": fn("D"),
        "x": fn("D", s.x),
        "xt": fn("D", s.x * s.t),
        "u": 1 + s.u * s.u,
    }[coefficient]
    if form == "lap":
        diffusion = d * lap(s.u, s.x)
    else:
        diffusion = div(d * grad(s.u, s.x), s.x)
    bulk = Eq(dt(s.u, s.t) - diffusion, s.r * s.delayed() * (1 - s.u)).on(s.bulk)
    flux = dot(Restrict(grad(s.u, s.x), s.boundary), s.normal)
    on_wall = Restrict(s.u, s.boundary)
    conditions = {
        "dirichlet": (Eq(Restrict(s.u, s.side), s.g).on(s.side),),
        "neumann": (Eq(flux, s.g).on(s.side),),
        "robin": (Eq(flux + s.alpha * on_wall, s.g).on(s.side),),
        "feedback": (Eq(flux + s.beta * s.delayed(on_wall), 0).on(s.side),),
        "neumann on the side": (
            Eq(dot(Restrict(grad(s.u, s.x), s.side), s.normal), s.g).on(s.side),
        ),
        "none": (),
    }[bc]
    problem = Problem((bulk, *conditions, *s.initial(initial)), time=s.t)
    return problem.task(unknown=[s.u])


class TestHutchinson:
    @pytest.mark.parametrize(
        "bc, kind",
        [
            ("dirichlet", DIRICHLET),
            ("neumann", NEUMANN),
            ("robin", ROBIN),
            ("feedback", ROBIN),  # ∂ₙu + β u_τ = 0: a delayed Robin condition
        ],
    )
    def test_classification(self, bc, kind):
        ctx = AnalysisContext(hutchinson(bc))
        assert ctx.ok
        assert ctx.nonlinear
        assert not ctx.decoupled_axes
        assert ctx.classification.pde_types == {PdeType.PARABOLIC}
        assert condition_kinds(ctx) == [kind, INITIAL]
        assert count_values(ctx) == [(1, 1), (1, 1)]
        assert not ctx.classification.diagnostics
        assert set(ctx.classification.space_of.values()) == {FunctionSpace.H1}

    def test_only_u_at_zero_is_warned_as_missing_history(self):
        ctx = AnalysisContext(hutchinson("dirichlet", initial="slice"))
        assert any_message(ctx.diagnostics, SLICE_WARNING, Severity.WARNING)

    # ∫ (u_t - D Δu - r u_τ (1 - u)) v
    #   = ∫ u_t v + ∫ ∇u·D∇v - ∫ r u_τ (1 - u) v - ∮ ∂ₙu D v      (D constant)
    #   dirichlet: v = 0 on ∂Ω, the boundary term goes, u = g is essential;
    #   neumann:   ∂ₙu = g gives -∮ D g v;
    #   robin:     ∂ₙu = g - αu gives +∮ D αu v - ∮ D g v;
    #   feedback:  ∂ₙu = -β u_τ gives +∮ D β u_τ v.
    # The boundary terms are written with the plain test function v.
    @pytest.mark.parametrize(
        "bc, boundary, essential",
        [
            ("dirichlet", [], 1),
            ("neumann", ["- ∫ inner(D·g, v_u) ds"], 0),
            (
                "robin",
                ["+ ∫ inner(D·(alpha·u|_{∂Omega}), v_u) ds", "- ∫ inner(D·g, v_u) ds"],
                0,
            ),
            ("feedback", ["+ ∫ inner(D·(beta·u|_{∂Omega}(t + −tau)), v_u) ds"], 0),
        ],
    )
    def test_weak_form(self, bc, boundary, essential):
        weak = weak_form(hutchinson(bc))
        assert residual_terms(weak) == [
            MASS_RATE,
            "+ ∫ inner(∇_x u, D·∇_x v_u) dx",
            HUTCHINSON_REACTION,
            *boundary,
        ]
        assert len(weak.essential) == essential
        assert len(weak.constraints) == 1  # u(0) = u0
        assert not weak.diagnostics
        assert weak.linearity is Linearity.NONLINEAR
        (u,) = weak.unknowns
        assert [a.name for a in weak.tests[u].coordinates()] == ["x"]

    # div form:  ∫ -div(D∇u) v = ∫ D∇u·∇v, for any D (also D(u): nonlinear).
    # lap form:  ∫ -D Δu v = ∫ ∇u·∇(D v); a constant D stays out of the gradient.
    @pytest.mark.parametrize(
        "coefficient, form, stiffness",
        [
            ("constant", "div", "+ ∫ inner(D·∇_x u, ∇_x v_u) dx"),
            ("x", "div", "+ ∫ inner(D·∇_x u, ∇_x v_u) dx"),
            ("xt", "div", "+ ∫ inner(D·∇_x u, ∇_x v_u) dx"),
            ("u", "div", "+ ∫ inner((1 + u·u)·∇_x u, ∇_x v_u) dx"),
            ("constant", "lap", "+ ∫ inner(∇_x u, D·∇_x v_u) dx"),
            ("x", "lap", "+ ∫ inner(∇_x u, ∇_x (D·v_u)) dx"),
            ("xt", "lap", "+ ∫ inner(∇_x u, ∇_x (D·v_u)) dx"),
        ],
    )
    def test_diffusion_coefficients(self, coefficient, form, stiffness):
        weak = weak_form(hutchinson("dirichlet", coefficient, form))
        assert residual_terms(weak) == [MASS_RATE, stiffness, HUTCHINSON_REACTION]
        assert not weak.diagnostics
        assert set(weak.spaces.values()) == {FunctionSpace.H1}

    def test_a_solution_dependent_factor_in_front_of_the_laplacian_is_moved(self):
        # ∫ -(1 + u²) Δu v = ∫ ∇u·∇((1 + u²) v) - ∮ ∂ₙu (1 + u²) v. The factor moves
        # onto the test function, which stays within H1 (∇(u² v) needs ∇u only), and
        # v = 0 on the Dirichlet boundary removes the boundary term.
        weak = weak_form(hutchinson("dirichlet", "u", "lap"))
        assert "+ ∫ inner(∇_x u, ∇_x ((1 + u·u)·v_u)) dx" in residual_terms(weak)
        assert not weak.diagnostics
        assert set(weak.spaces.values()) == {FunctionSpace.H1}

    def test_history_on_omega_times_h_is_initial_data(self):
        task = hutchinson("dirichlet", initial="history")
        ctx = AnalysisContext(task)
        assert condition_kinds(ctx) == [DIRICHLET, INITIAL]
        assert count_values(ctx, CountScope.INITIAL) == [(1, 1)]
        assert not ctx.classification.diagnostics
        weak = weak_form(task)
        assert len(weak.constraints) == 1
        assert not messages(weak.diagnostics, Severity.ERROR)

    def test_missing_history_is_warned(self):
        ctx = AnalysisContext(hutchinson("dirichlet", initial="none"))
        assert any_message(ctx.diagnostics, HISTORY_WARNING)

    # Same Neumann condition as above, only restricted to the set it holds on,
    # ∂Ω × I: the flux is ∂ₙu all the same, and -∮ D g v must replace it.
    def test_neumann_restricted_to_the_space_time_side(self):
        weak = weak_form(hutchinson("neumann on the side"))
        assert residual_terms(weak)[-1] == "- ∫ inner(D·g, v_u) ds"
        assert not weak.diagnostics


# ---------------------------------------------------------------------------------------
# Periodic in space with a delay in time, on an interval (0, 1).
# ---------------------------------------------------------------------------------------


def periodic_delay():
    x, t = Variable("x", dim=1), Variable("t", dim=1)
    line, interval = Domain("L", ambient=x), Domain("I", ambient=t)
    ends = Boundary(line)
    left, right = Part("Gamma_L", ends), Part("Gamma_R", ends)
    u = fn("u", x * t)
    start = Product((line, Slice(t, 0.0)))
    right_side, left_side = Product((right, interval)), Product((left, interval))
    reaction = fn("r") * shift(u, t, -fn("tau")) * (1 - u)
    problem = Problem(
        (
            Eq(dt(u, t) - lap(u, x), reaction).on(Product((line, interval))),
            Eq(Restrict(u, right_side), shift(Restrict(u, left_side), x, 1.0)).on(
                right_side
            ),
            Eq(Restrict(u, start), fn("u0", x)).on(start),
        ),
        time=t,
        periodic=(Periodic(left, right, x, 1.0),),
        partitions=(Partition(ends, (left, right)),),
    )
    return problem.task(unknown=[u])


class TestPeriodicDelay:
    def test_classification(self):
        ctx = AnalysisContext(periodic_delay())
        assert ctx.ok
        assert ctx.classification.pde_types == {PdeType.PARABOLIC}
        assert condition_kinds(ctx) == [PERIODIC, INITIAL]
        # The periodic condition counts for both ends.
        assert count_values(ctx) == [(1, 1), (1, 1), (1, 1)]
        assert not ctx.classification.diagnostics

    # ∫ (u_t - u_xx - r u_τ (1 - u)) v = ∫ u_t v + ∫ u_x v_x - ∫ r u_τ (1 - u) v, and
    # the boundary terms at the two ends cancel.
    def test_weak_form(self):
        weak = weak_form(periodic_delay())
        assert residual_terms(weak) == [MASS_RATE, STIFFNESS, HUTCHINSON_REACTION]
        assert not weak.essential
        assert len(weak.periodic) == 1
        assert messages(weak.diagnostics, Severity.INFO) == [
            "The boundary terms on Gamma_L cancel.",
            "The boundary terms on Gamma_R cancel.",
        ]
        assert not messages(weak.diagnostics, Severity.WARNING)

    def test_no_false_validation_warnings(self):
        ctx = AnalysisContext(periodic_delay())
        assert not any_message(ctx.diagnostics, "relates the two through a shift")
        assert not any_message(ctx.diagnostics, "No constraint holds on Gamma_R")
