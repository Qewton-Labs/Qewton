"""Catalog of coupled multiphysics problems, checked through the whole pipeline.

Every case is built from the strong form, analysed with `AnalysisContext` and compiled
with `weak_form`. The expected weak forms are derived by hand in the comments above
the assertions; the sign convention is the one of the package, F(u; v) = 0 with

    ∫ -div(A) · v  = ∫ A : ∇v - ∮ (A n) · v
    ∫ ∇p · v       = -∫ p div v + ∮ p (n · v)
    ∫ curl A · v   = ∫ A · curl v + ∮ (n × A) · v

Cases: Boussinesq / forced convection (fluid + heat), thermoelasticity, Biot
poroelasticity, chemo-mechanical swelling, two-fluid Stokes with an interface,
Stokes-Darcy, and magnetic induction with Joule heating.
"""

# A catalog: one module per topic, the builders are long recipes.
# pylint: disable=too-many-lines,too-many-locals

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from qewton.config.variables import Variable
from qewton.equations import (
    AnalysisContext,
    BatchMode,
    Boundary,
    ConditionKind,
    Domain,
    Eq,
    FunctionSpace,
    FunctionSymbol,
    Interface,
    Normal,
    Part,
    Partition,
    PdeType,
    Problem,
    Product,
    Restrict,
    Slice,
    cross,
    curl,
    div,
    dot,
    dt,
    exp,
    grad,
    identity,
    jump,
    sym,
    tr,
    trace,
    weak_form,
)
from qewton.equations.analysis.classification.conditions import CountScope
from qewton.equations.analysis.context import AnalysisContext
from qewton.equations.diagnostics import Severity
from qewton.equations.expr.ops import Linearity

I2 = identity(2)


def fn(name, inputs, dim=1):
    return FunctionSymbol(Variable(name, dim=dim), inputs)


def box(name="Omega", parts=("Wall", "Out")):
    """A 2D domain whose boundary is split into two named parts, and a time axis."""
    x = Variable("x", dim=2)
    t = Variable("t", dim=1)
    omega = Domain(name, ambient=x)
    boundary = Boundary(omega)
    first, second = Part(parts[0], boundary), Part(parts[1], boundary)
    return SimpleNamespace(
        x=x,
        t=t,
        omega=omega,
        boundary=boundary,
        n=Normal(boundary),
        first=first,
        second=second,
        partition=Partition(boundary, (first, second)),
        space_time=Product((omega, Domain("I", ambient=t))),
        initial=Product((omega, Slice(t, 0.0))),
    )


def analyse(problem, *unknowns, **roles):
    task = problem.task(unknown=list(unknowns), **roles)
    return AnalysisContext(task), weak_form(task)


def terms(weak, test):
    """The terms of the residual tested with `test`, as text, in order."""
    (residual,) = [r for r in weak.residuals if r.test.variable.name == test]
    return [str(term) for term in residual.terms]


def kinds(ctx):
    return [f.value for f in ctx.classification.conditions]


def counts(ctx, *scopes):
    return {
        str(f.subject): f.value for f in ctx.classification.counts if f.scope in scopes
    }


def blocks(ctx):
    return [(f.subject, f.value) for f in ctx.classification.blocks]


def spaces(weak):
    return {u.variable.name: s for u, s in weak.spaces.items()}


def messages(diagnostics, severity=None):
    return [d.message for d in diagnostics if severity is None or d.severity is severity]


def names(symbols):
    return sorted(s.variable.name for s in symbols)


# ---------------------------------------------------------------------------------
# Fluid + heat: Boussinesq and forced convection
# ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class FlowHeat:  # pylint: disable=too-many-instance-attributes
    """Navier-Stokes + advection-diffusion of T on Omega, boundary Wall ⊔ Out.

        (∂ₜu) + (∇u)u - div(ν ∇u) + ∇p + β T g = 0      (momentum, tested with v_u)
        div u = 0                                       (continuity, tested with v_p)
        (∂ₜT) + u·∇T - div(k ∇T) = Q                    (heat, tested with v_T)

    Boundary: u = 0 on Wall (no-slip); on Out the traction (ν∇u - pI)n = h, or 0
    (do-nothing), or nothing. T on Wall: k∇T·n = q (Neumann), k∇T·n + c T = c T_inf
    (Robin), T = T_w (Dirichlet) or nothing; T = T_out on Out if `heat_out`.
    `velocity="given"` replaces u by a given field a and drops the flow equations
    (forced convection). `viscosity` is "constant", "x", "xt" or "T" (ν = ν₀ e^(-γT)).
    """

    velocity: str = "unknown"
    buoyancy: bool = True
    convection: bool = True
    transient: bool = False
    viscosity: str = "constant"
    flow_out: str = "traction"
    heat_wall: str = "neumann"
    heat_out: bool = True
    initial: tuple[str, ...] = ("u", "T")

    def build(self):
        g = box()
        x, wall, out, n = g.x, g.first, g.second, g.n
        inputs = x * g.t if self.transient else x
        u = fn("u", inputs, 2) if self.velocity == "unknown" else fn("a", inputs, 2)
        p, temp = fn("p", inputs), fn("T", inputs)
        k, beta, gravity = fn("k", None), fn("beta", None), fn("g", None, 2)
        nu = {
            "constant": lambda: fn("nu", None),
            "x": lambda: fn("nu", x),
            "xt": lambda: fn("nu", x * g.t),
            "T": lambda: fn("nu0", None) * exp(-fn("gamma", None) * temp),
        }[self.viscosity]()
        stress = nu * grad(u, x)

        def total(*parts):
            # A steady problem has no time term; a literal 0 is not added (see
            # test_a_zero_term_in_a_vector_equation).
            parts = [q for q in parts if q is not None]
            result = parts[0]
            for part in parts[1:]:
                result = result + part
            return result

        def rate(w):
            return dt(w, g.t) if self.transient else None

        momentum = total(
            rate(u),
            dot(grad(u, x), u) if self.convection else None,
            -div(stress, x),
            grad(p, x),
            beta * temp * gravity if self.buoyancy else None,
        )
        heat = total(
            rate(temp),
            dot(u, grad(temp, x)) if self.convection else None,
            -div(k * grad(temp, x), x),
        )
        flux_wall = dot(Restrict(k * grad(temp, x), wall), n)
        heat_wall = {
            "neumann": lambda: [Eq(flux_wall, fn("q", x)).on(wall)],
            "robin": lambda: [
                Eq(
                    flux_wall + fn("c", None) * Restrict(temp, wall),
                    fn("c", None) * fn("T_inf", None),
                ).on(wall)
            ],
            "dirichlet": lambda: [Eq(Restrict(temp, wall), fn("T_w", x)).on(wall)],
            "none": lambda: [],
        }[self.heat_wall]()
        constraints = []
        if self.velocity == "unknown":
            traction = dot(Restrict(stress, out), n) - Restrict(p, out) * n
            flow_out = {
                "traction": lambda: [Eq(traction, fn("h", x, 2)).on(out)],
                "do-nothing": lambda: [Eq(traction, 0).on(out)],
                "none": lambda: [],
            }[self.flow_out]()
            constraints += [
                Eq(momentum, 0).on(g.omega),
                Eq(div(u, x), 0).on(g.omega),
            ]
        constraints.append(Eq(heat, fn("Q", x)).on(g.omega))
        if self.velocity == "unknown":
            constraints += [Eq(Restrict(u, wall), 0).on(wall), *flow_out]
        constraints += heat_wall
        if self.heat_out:
            constraints.append(Eq(Restrict(temp, out), fn("T_out", x)).on(out))
        if self.transient:
            data = {"u": (u, 2), "p": (p, 1), "T": (temp, 1)}
            for name in self.initial:
                field, dim = data[name]
                constraints.append(
                    Eq(Restrict(field, g.initial), fn(f"{name}_0", x, dim)).on(g.initial)
                )
        problem = Problem(
            tuple(constraints),
            time=g.t if self.transient else None,
            partitions=(g.partition,),
        )
        symbols = {"u": u, "p": p, "T": temp, "k": k, "beta": beta}
        if not isinstance(nu, FunctionSymbol):
            nu = None
        return problem, SimpleNamespace(nu=nu, **symbols)

    def analyse(self, **roles):
        problem, s = self.build()
        unknowns = [s.u, s.p, s.T] if self.velocity == "unknown" else [s.T]
        return analyse(problem, *unknowns, **roles)


# The momentum terms of the steady Boussinesq problem with a traction h on Out:
#   ∫ (∇u)u·v + ∫ ν∇u : ∇v - ∫ p div v + ∫ β T g·v - ∮ (ν∇u n - p n)·v.
# On Wall u = 0, so v_u = 0 there and the piece drops; on Out the traction is h.
MOMENTUM = [
    "+ ∫ inner(dot(∇_x u, u), v_u) dx",
    "+ ∫ inner(nu·∇_x u, ∇_x v_u) dx",
    "- ∫ inner(p, ∇_x·v_u) dx",
    "+ ∫ inner(beta·T·g, v_u) dx",
    "- ∫ inner(h, v_u) ds(Out)",
]
# Heat: ∫ (u·∇T) v_T + ∫ k∇T·∇v_T - ∫ Q v_T - ∮ k∇T·n v_T; T is fixed on Out.
HEAT = [
    "+ ∫ inner(dot(u, ∇_x T), v_T) dx",
    "+ ∫ inner(k·∇_x T, ∇_x v_T) dx",
    "- ∫ inner(Q, v_T) dx",
]


class TestBoussinesq:
    def test_classification(self):
        ctx, _ = FlowHeat().analyse()
        types = [f.value for f in ctx.classification.equations]
        assert types == [
            PdeType.ELLIPTIC,
            PdeType.FIRST_ORDER_STATIONARY,
            PdeType.ELLIPTIC,
        ]
        # Buoyancy feeds T back into the momentum equation: one block, and p is a
        # Lagrange multiplier of it.
        assert blocks(ctx) == [("T, p, u", PdeType.SADDLE_POINT)]
        # Two boundary conditions per scalar second-order field and part: u (2) + T (1).
        assert counts(ctx, CountScope.BOUNDARY) == {"Wall": (3, 3), "Out": (3, 3)}
        assert not messages(ctx.classification.diagnostics, Severity.WARNING)

    def test_condition_kinds_per_field(self):
        ctx, _ = FlowHeat().analyse()
        kind_of = ctx.classification.condition_kind_of
        # rows: 3 u = 0 on Wall, 4 traction on Out, 5 heat flux on Wall, 6 T on Out
        assert kind_of[3] is ConditionKind.DIRICHLET
        assert kind_of[5] is ConditionKind.NEUMANN
        assert kind_of[6] is ConditionKind.DIRICHLET

    def test_traction_is_a_natural_condition(self):
        ctx, _ = FlowHeat().analyse()
        assert ctx.classification.condition_kind_of[4] is ConditionKind.NEUMANN

    def test_pairing_and_spaces(self):
        _, weak = FlowHeat().analyse()
        paired = {
            r.row: (r.unknown.variable.name, r.test.variable.name) for r in weak.residuals
        }
        assert paired == {0: ("u", "v_u"), 1: ("p", "v_p"), 2: ("T", "v_T")}
        assert spaces(weak) == {
            "u": FunctionSpace.H1,
            "p": FunctionSpace.L2,
            "T": FunctionSpace.H1,
        }

    def test_weak_form(self):
        _, weak = FlowHeat().analyse()
        assert terms(weak, "v_u") == MOMENTUM
        # continuity: ∫ div u v_p, nothing integrated by parts.
        assert terms(weak, "v_p") == ["+ ∫ inner(∇_x·u, v_p) dx"]
        # heat with k∇T·n = q on Wall: -∮_Wall q v_T.
        assert terms(weak, "v_T") == HEAT + ["- ∫ inner(q, v_T) ds(Wall)"]
        assert [str(c.on) for c in weak.essential] == ["Wall", "Out"]
        assert not weak.diagnostics
        assert weak.linearity is Linearity.NONLINEAR

    @pytest.mark.parametrize(
        "heat_wall, extra, essential",
        [
            # k∇T·n = q:  -∮ k∇T·n v = -∮ q v.
            ("neumann", ["- ∫ inner(q, v_T) ds(Wall)"], ["Wall", "Out"]),
            # k∇T·n = c T_inf - c T:  -∮ k∇T·n v = +∮ c T v - ∮ c T_inf v.
            (
                "robin",
                [
                    "+ ∫ inner(c·T|_{Wall}, v_T) ds(Wall)",
                    "- ∫ inner(c·T_inf, v_T) ds(Wall)",
                ],
                ["Wall", "Out"],
            ),
            # T = T_w: v_T = 0 on Wall, the piece drops and T_w is essential.
            ("dirichlet", [], ["Wall", "Wall", "Out"]),
        ],
    )
    def test_heat_boundary_condition_on_the_wall(self, heat_wall, extra, essential):
        _, weak = FlowHeat(heat_wall=heat_wall).analyse()
        assert terms(weak, "v_T") == HEAT + extra
        # The momentum residual does not depend on which heat condition is used.
        assert terms(weak, "v_u") == MOMENTUM
        assert sorted(str(c.on) for c in weak.essential) == sorted(essential)
        assert not weak.diagnostics

    def test_do_nothing_outflow_adds_no_term(self):
        # (ν∇u - pI)n = 0 on Out: the whole momentum boundary piece is zero.
        _, weak = FlowHeat(flow_out="do-nothing").analyse()
        assert terms(weak, "v_u") == MOMENTUM[:-1]
        assert not weak.diagnostics

    def test_dirichlet_on_temperature_keeps_the_momentum_boundary_terms(self):
        # On Out only T is fixed. v_T = 0 there, but v_u is free: the momentum piece
        # -∮ (ν∇u n - p n)·v_u stays raw, with a warning.
        ctx, weak = FlowHeat(flow_out="none").analyse()
        assert terms(weak, "v_u") == MOMENTUM[:-1] + [
            "- ∫ inner(dot((nu·∇_x u)|_{Out}, n_{∂Omega}), v_u) ds(Out)",
            "+ ∫ inner(p|_{Out}·n_{∂Omega}, v_u) ds(Out)",
        ]
        assert terms(weak, "v_T") == HEAT + ["- ∫ inner(q, v_T) ds(Wall)"]
        assert any("Out is kept as it is" in m for m in messages(weak.diagnostics))
        assert counts(ctx, CountScope.BOUNDARY)["Out"] == (1, 3)

    def test_no_slip_keeps_the_heat_boundary_terms(self):
        # On Wall only u is fixed: the heat piece -∮ k∇T·n v_T stays raw.
        _, weak = FlowHeat(heat_wall="none").analyse()
        assert terms(weak, "v_T") == HEAT + [
            "- ∫ inner(dot((k·∇_x T)|_{Wall}, n_{∂Omega}), v_T) ds(Wall)"
        ]
        assert terms(weak, "v_u") == MOMENTUM
        assert any("Wall is kept as it is" in m for m in messages(weak.diagnostics))

    @pytest.mark.parametrize(
        "buoyancy, expected",
        [
            (True, [("T, p, u", PdeType.SADDLE_POINT)]),
            # Without buoyancy the flow does not see T: solve (u, p) first, then T.
            (
                False,
                [("p, u", PdeType.SADDLE_POINT), ("T", PdeType.ELLIPTIC)],
            ),
        ],
    )
    def test_coupling_blocks(self, buoyancy, expected):
        ctx, _ = FlowHeat(buoyancy=buoyancy).analyse()
        assert blocks(ctx) == expected

    @pytest.mark.parametrize(
        "convection, viscosity, expected",
        [
            (True, "constant", Linearity.NONLINEAR),  # (∇u)u and u·∇T
            (False, "constant", Linearity.LINEAR),  # Stokes + diffusion + buoyancy
            (False, "x", Linearity.LINEAR),
            (False, "T", Linearity.NONLINEAR),  # ν(T) ∇u couples T and u
        ],
    )
    def test_linearity(self, convection, viscosity, expected):
        ctx, weak = FlowHeat(convection=convection, viscosity=viscosity).analyse()
        assert weak.linearity is expected
        assert ctx.nonlinear is (expected is Linearity.NONLINEAR)

    @pytest.mark.parametrize(
        "viscosity, viscous_term",
        [
            ("constant", "+ ∫ inner(nu·∇_x u, ∇_x v_u) dx"),
            ("x", "+ ∫ inner(nu·∇_x u, ∇_x v_u) dx"),
            ("T", "+ ∫ inner(nu0·exp(−gamma·T)·∇_x u, ∇_x v_u) dx"),
        ],
    )
    def test_viscosity_stays_with_the_gradient(self, viscosity, viscous_term):
        # -div(ν∇u) tested with v: ∫ ν∇u : ∇v, whatever ν depends on; the traction
        # condition uses the same ν, so it is still substituted.
        _, weak = FlowHeat(viscosity=viscosity).analyse()
        found = terms(weak, "v_u")
        assert found[1] == viscous_term
        assert found[-1] == "- ∫ inner(h, v_u) ds(Out)"
        assert not weak.diagnostics


class TestForcedConvection:
    def test_only_temperature_unknown_is_linear(self):
        ctx, weak = FlowHeat(velocity="given").analyse()
        assert blocks(ctx) == [("T", PdeType.ELLIPTIC)]
        assert counts(ctx, CountScope.BOUNDARY) == {"Wall": (1, 1), "Out": (1, 1)}
        # ∫ (a·∇T) v + ∫ k∇T·∇v - ∫ Q v - ∮_Wall q v
        assert terms(weak, "v_T") == [
            "+ ∫ inner(dot(a, ∇_x T), v_T) dx",
            "+ ∫ inner(k·∇_x T, ∇_x v_T) dx",
            "- ∫ inner(Q, v_T) dx",
            "- ∫ inner(q, v_T) ds(Wall)",
        ]
        assert weak.linearity is Linearity.LINEAR
        assert spaces(weak) == {"T": FunctionSpace.H1}

    def test_unknown_velocity_makes_it_nonlinear(self):
        _, given = FlowHeat(velocity="given", buoyancy=False).analyse()
        _, coupled = FlowHeat(buoyancy=False).analyse()
        assert given.linearity is Linearity.LINEAR
        assert coupled.linearity is Linearity.NONLINEAR

    def test_transient_needs_only_the_initial_temperature(self):
        ctx, weak = FlowHeat(velocity="given", transient=True, initial=("T",)).analyse()
        assert [f.value for f in ctx.classification.equations] == [PdeType.PARABOLIC]
        assert counts(ctx, CountScope.INITIAL) == {"T, order 0": (1, 1)}
        assert terms(weak, "v_T")[0] == "+ ∫ inner(∂T/∂t, v_T) dx"
        assert len(weak.constraints) == 1


class TestTransientBoussinesq:
    def test_types_and_weak_form(self):
        ctx, weak = FlowHeat(transient=True).analyse()
        assert [f.value for f in ctx.classification.equations] == [
            PdeType.PARABOLIC,
            PdeType.FIRST_ORDER_STATIONARY,
            PdeType.PARABOLIC,
        ]
        # Method of lines: the time derivatives are mass terms; the rest as steady.
        assert terms(weak, "v_u") == ["+ ∫ inner(∂u/∂t, v_u) dx"] + MOMENTUM
        assert terms(weak, "v_T") == ["+ ∫ inner(∂T/∂t, v_T) dx"] + HEAT + [
            "- ∫ inner(q, v_T) ds(Wall)"
        ]
        assert weak.time is not None
        assert len(weak.constraints) == 2  # the two initial conditions

    @pytest.mark.parametrize(
        "initial, expected, warned",
        [
            # u and T are first order in time; p has no time derivative.
            (("u", "T"), {"u, order 0": (2, 2), "T, order 0": (1, 1)}, []),
            (("u",), {"u, order 0": (2, 2), "T, order 0": (0, 1)}, ["T, order 0"]),
            (("T",), {"u, order 0": (0, 2), "T, order 0": (1, 1)}, ["u, order 0"]),
            (
                ("u", "u", "T"),
                {"u, order 0": (4, 2), "T, order 0": (1, 1)},
                ["u, order 0"],
            ),
        ],
    )
    def test_initial_counts(self, initial, expected, warned):
        ctx, _ = FlowHeat(transient=True, initial=initial).analyse()
        assert counts(ctx, CountScope.INITIAL) == expected
        found = messages(ctx.classification.diagnostics, Severity.WARNING)
        assert [w for w in warned if not any(w in m for m in found)] == []
        assert len(found) == len(warned)

    def test_initial_pressure_is_surplus(self):
        ctx, _ = FlowHeat(transient=True, initial=("u", "T", "p")).analyse()
        found = messages(ctx.classification.diagnostics, Severity.WARNING)
        assert any("p" in m for m in found)

    def test_viscosity_on_space_and_time(self):
        _, weak = FlowHeat(transient=True, viscosity="xt").analyse()
        assert "+ ∫ inner(nu·∇_x u, ∇_x v_u) dx" in terms(weak, "v_u")
        assert not weak.diagnostics


class TestBatchedParameters:
    def test_buoyancy_coefficient_reaches_every_field(self):
        problem, s = FlowHeat().build()
        task = problem.task(
            unknown=[s.u, s.p, s.T], varying={s.beta: np.linspace(0, 1, 4)}
        )
        (entry,) = AnalysisContext(task).batching.entries
        # β T g is linear in T with a constant factor β: affine in the operator.
        assert entry.mode is BatchMode.OPERATOR_AFFINE
        assert names(entry.reaches) == ["T", "p", "u"]

    def test_conductivity_without_buoyancy_reaches_temperature(self):
        problem, s = FlowHeat(buoyancy=False).build()
        task = problem.task(unknown=[s.u, s.p, s.T], varying={s.k: np.linspace(1, 2, 3)})
        (entry,) = AnalysisContext(task).batching.entries
        assert entry.mode is BatchMode.OPERATOR_AFFINE
        assert "T" in names(entry.reaches)

    def test_conductivity_does_not_reach_a_flow_that_ignores_temperature(self):
        problem, s = FlowHeat(buoyancy=False).build()
        task = problem.task(unknown=[s.u, s.p, s.T], varying={s.k: np.linspace(1, 2, 3)})
        assert names(AnalysisContext(task).inherited_batch_axes) == ["T"]


# ---------------------------------------------------------------------------------
# Mechanics + diffusion
# ---------------------------------------------------------------------------------


def strain(u, x):
    return sym(grad(u, x))


def lame(u, x):
    """2μ ε(u) + λ tr(∇u) I."""
    return 2 * fn("mu", None) * strain(u, x) + fn("lambda", None) * tr(grad(u, x)) * I2


# The elastic interior terms of ∫ σ(u) : ∇v as the package prints them.
ELASTIC = [
    "+ ∫ inner(2·mu·(0.5·(∇_x u + transpose(∇_x u))), ∇_x v_u) dx",
    "+ ∫ inner(lambda·tr(∇_x u)·[(1, 0), (0, 1)], ∇_x v_u) dx",
]


def thermoelastic(transient=False, dilatation=False, initial=("T",)):
    """-div(σ) = f, σ = 2με + λ tr(ε) I - α (T - T0) I, and heat for T.

    Fixed ⊔ Free: u = 0 on Fixed and σn = t_N on Free; T = T_b on the whole boundary.
    The heat equation is ∂ₜT - div(k∇T) (+ γ ∂ₜ div u) = Q in the transient case.
    """
    g = box(parts=("Fixed", "Free"))
    x, fixed, free = g.x, g.first, g.second
    inputs = x * g.t if transient else x
    u, temp = fn("u", inputs, 2), fn("T", inputs)
    k = fn("k", None)
    sigma = lame(u, x) - fn("alpha", None) * (temp - fn("T0", None)) * I2
    heat = -div(k * grad(temp, x), x)
    if transient:
        heat = dt(temp, g.t) + heat
    if dilatation:
        heat = heat + fn("gamma", None) * dt(div(u, x), g.t)
    constraints = [
        Eq(-div(sigma, x), fn("f", x, 2)).on(g.omega),
        Eq(heat, fn("Q", x)).on(g.omega),
        Eq(Restrict(u, fixed), 0).on(fixed),
        Eq(dot(Restrict(sigma, free), g.n), fn("t_N", x, 2)).on(free),
        Eq(Restrict(temp, g.boundary), fn("T_b", x)).on(g.boundary),
    ]
    if transient:
        data = {"T": (temp, 1), "u": (u, 2)}
        for name in initial:
            field, dim = data[name]
            constraints.append(
                Eq(Restrict(field, g.initial), fn(f"{name}_0", x, dim)).on(g.initial)
            )
    problem = Problem(
        tuple(constraints), time=g.t if transient else None, partitions=(g.partition,)
    )
    return analyse(problem, u, temp)


class TestThermoelasticity:
    def test_steady_one_way_coupling(self):
        ctx, weak = thermoelastic()
        # T does not depend on u: solve the heat block first, then elasticity.
        assert blocks(ctx) == [("T", PdeType.ELLIPTIC), ("u", PdeType.ELLIPTIC)]
        assert counts(ctx, CountScope.BOUNDARY) == {"Fixed": (3, 3), "Free": (3, 3)}
        assert spaces(weak) == {"u": FunctionSpace.H1, "T": FunctionSpace.H1}

    def test_kinds(self):
        ctx, _ = thermoelastic()
        # The traction also holds the thermal stress α (T - T0) n. It is a
        # condition on u (its principal unknown), and T in it is coupling data, so
        # it is natural.
        assert kinds(ctx) == [
            ConditionKind.DIRICHLET,
            ConditionKind.NEUMANN,
            ConditionKind.DIRICHLET,
        ]

    def test_weak_form(self):
        _, weak = thermoelastic()
        # -div σ tested with v: ∫ σ : ∇v - ∮ σn·v. The thermal part of σ gives
        # -∫ α (T - T0) I : ∇v. v = 0 on Fixed; σn = t_N on Free gives -∮ t_N·v.
        assert terms(weak, "v_u") == ELASTIC + [
            "- ∫ inner(alpha·(T − T0)·[(1, 0), (0, 1)], ∇_x v_u) dx",
            "- ∫ inner(f, v_u) dx",
            "- ∫ inner(t_N, v_u) ds(Free)",
        ]
        # T = T_b on all of ∂Ω: the heat boundary piece drops.
        assert terms(weak, "v_T") == [
            "+ ∫ inner(k·∇_x T, ∇_x v_T) dx",
            "- ∫ inner(Q, v_T) dx",
        ]
        assert [str(c.on) for c in weak.essential] == ["Fixed", "∂Omega"]
        assert not weak.diagnostics
        assert weak.linearity is Linearity.LINEAR

    def test_transient_without_dilatation_needs_only_initial_temperature(self):
        ctx, weak = thermoelastic(transient=True)
        assert blocks(ctx) == [("T", PdeType.PARABOLIC), ("u", PdeType.ELLIPTIC)]
        assert counts(ctx, CountScope.INITIAL) == {"T, order 0": (1, 1)}
        assert terms(weak, "v_T")[0] == "+ ∫ inner(∂T/∂t, v_T) dx"

    def test_dilatation_couples_both_ways(self):
        ctx, weak = thermoelastic(transient=True, dilatation=True)
        assert blocks(ctx) == [("T, u", PdeType.PARABOLIC)]
        # γ ∂ₜ div u has one derivative of u in space: tested as it is.
        assert terms(weak, "v_T") == [
            "+ ∫ inner(∂T/∂t, v_T) dx",
            "+ ∫ inner(k·∇_x T, ∇_x v_T) dx",
            "+ ∫ inner(gamma·∂(∇_x·u)/∂t, v_T) dx",
            "- ∫ inner(Q, v_T) dx",
        ]


def biot(initial=("p",)):
    """-div(σ(u) - α p I) = f,  ∂ₜ(c p + α div u) - div(K ∇p) = g.

    u = 0 and K∇p·n = 0 on Fixed (drained base is not assumed); total traction t_N and
    p = 0 (drained) on Free; p(0) = p_0.
    """
    g = box(parts=("Fixed", "Free"))
    x, t, fixed, free, n = g.x, g.t, g.first, g.second, g.n
    u, p = fn("u", x * t, 2), fn("p", x * t)
    alpha, storage, perm = fn("alpha", None), fn("c", None), fn("K", None)
    total = lame(u, x) - alpha * p * I2
    constraints = [
        Eq(-div(total, x), fn("f", x * t, 2)).on(g.omega),
        Eq(
            dt(storage * p + alpha * div(u, x), t) - div(perm * grad(p, x), x),
            fn("g", x * t),
        ).on(g.omega),
        Eq(Restrict(u, fixed), 0).on(fixed),
        Eq(dot(Restrict(total, free), n), fn("t_N", x * t, 2)).on(free),
        Eq(dot(Restrict(perm * grad(p, x), fixed), n), 0).on(fixed),
        Eq(Restrict(p, free), 0).on(free),
    ]
    data = {"p": (p, 1), "u": (u, 2)}
    for name in initial:
        field, dim = data[name]
        constraints.append(
            Eq(Restrict(field, g.initial), fn(f"{name}_0", x, dim)).on(g.initial)
        )
    problem = Problem(tuple(constraints), time=t, partitions=(g.partition,))
    return analyse(problem, u, p)


class TestPoroelasticity:
    def test_classification(self):
        ctx, weak = biot()
        assert [f.value for f in ctx.classification.equations] == [
            PdeType.ELLIPTIC,
            PdeType.PARABOLIC,
        ]
        assert blocks(ctx) == [("p, u", PdeType.PARABOLIC)]
        kind_of = ctx.classification.condition_kind_of
        assert [kind_of[i] for i in (2, 4, 5)] == [
            ConditionKind.DIRICHLET,
            ConditionKind.NEUMANN,
            ConditionKind.DIRICHLET,
        ]
        # u (2) + p (1) on each part: u = 0 and K∇p·n on Fixed, traction and p on Free.
        assert counts(ctx, CountScope.BOUNDARY) == {"Fixed": (3, 3), "Free": (3, 3)}
        # p is differentiated twice by the flow equation: H1, not L2 as in Stokes.
        assert spaces(weak) == {"u": FunctionSpace.H1, "p": FunctionSpace.H1}

    def test_weak_form(self):
        _, weak = biot()
        # ∫ (σ(u) - α p I) : ∇v - ∫ f·v - ∮ (σ - αpI)n·v; v = 0 on Fixed, t_N on Free.
        assert terms(weak, "v_u") == ELASTIC + [
            "- ∫ inner(alpha·p·[(1, 0), (0, 1)], ∇_x v_u) dx",
            "- ∫ inner(f, v_u) dx",
            "- ∫ inner(t_N, v_u) ds(Free)",
        ]
        # ∫ ∂ₜ(c p + α div u) q + ∫ K∇p·∇q - ∫ g q; no flux on Fixed, q = 0 on Free.
        assert terms(weak, "v_p") == [
            "+ ∫ inner(∂(c·p + alpha·∇_x·u)/∂t, v_p) dx",
            "+ ∫ inner(K·∇_x p, ∇_x v_p) dx",
            "- ∫ inner(g, v_p) dx",
        ]
        assert sorted(str(c.on) for c in weak.essential) == ["Fixed", "Free"]
        assert not weak.diagnostics

    def test_missing_initial_pressure_is_reported(self):
        ctx, _ = biot(initial=())
        assert counts(ctx, CountScope.INITIAL)["p, order 0"] == (0, 1)


@pytest.mark.parametrize("case", ["biot", "thermoelastic"])
def test_quasi_static_displacement_needs_no_initial_data(case):
    if case == "biot":
        ctx, _ = biot(initial=("p",))
    else:
        ctx, _ = thermoelastic(transient=True, dilatation=True, initial=("T",))
    assert not messages(ctx.classification.diagnostics, Severity.WARNING)


def swelling(transient=False):
    """-div σ = 0 with σ = 2μ(ε - βcI) + λ tr(ε - βcI) I, and diffusion of c.

    u = 0 on Fixed and σn = 0 on Free (traction free, swelling included); c = 1 on
    Fixed, D∇c·n = 0 on Free.
    """
    g = box(parts=("Fixed", "Free"))
    x, fixed, free = g.x, g.first, g.second
    inputs = x * g.t if transient else x
    u, conc = fn("u", inputs, 2), fn("c", inputs)
    mu, lam, beta, diff = (
        fn("mu", None),
        fn("lambda", None),
        fn("beta", None),
        fn("D", None),
    )
    elastic = strain(u, x) - beta * conc * I2
    sigma = 2 * mu * elastic + lam * tr(elastic) * I2
    diffusion = -div(diff * grad(conc, x), x)
    constraints = [
        Eq(-div(sigma, x), 0).on(g.omega),
        Eq(dt(conc, g.t) + diffusion if transient else diffusion, 0).on(g.omega),
        Eq(Restrict(u, fixed), 0).on(fixed),
        Eq(dot(Restrict(sigma, free), g.n), 0).on(free),
        Eq(Restrict(conc, fixed), 1).on(fixed),
        Eq(dot(Restrict(diff * grad(conc, x), free), g.n), 0).on(free),
    ]
    if transient:
        constraints.append(Eq(Restrict(conc, g.initial), 0).on(g.initial))
    problem = Problem(
        tuple(constraints), time=g.t if transient else None, partitions=(g.partition,)
    )
    return analyse(problem, u, conc)


class TestChemoMechanics:
    def test_one_way_coupling(self):
        ctx, _ = swelling()
        assert blocks(ctx) == [("c", PdeType.ELLIPTIC), ("u", PdeType.ELLIPTIC)]
        assert counts(ctx, CountScope.BOUNDARY) == {"Fixed": (3, 3), "Free": (3, 3)}

    def test_weak_form(self):
        _, weak = swelling()
        # ∫ σ(u, c) : ∇v; the free traction σn = 0 includes the swelling stress, so
        # the whole boundary piece drops on Free; v = 0 on Fixed.
        assert terms(weak, "v_u") == [
            "+ ∫ inner(2·mu·(0.5·(∇_x u + transpose(∇_x u)) − beta·c·[(1, 0), (0, 1)]),"
            " ∇_x v_u) dx",
            "+ ∫ inner(lambda·tr(0.5·(∇_x u + transpose(∇_x u))"
            " − beta·c·[(1, 0), (0, 1)])·[(1, 0), (0, 1)], ∇_x v_u) dx",
        ]
        assert terms(weak, "v_c") == ["+ ∫ inner(D·∇_x c, ∇_x v_c) dx"]
        assert not weak.diagnostics

    def test_transient_needs_only_the_initial_concentration(self):
        ctx, _ = swelling(transient=True)
        assert counts(ctx, CountScope.INITIAL) == {"c, order 0": (1, 1)}
        assert not messages(ctx.classification.diagnostics, Severity.WARNING)


# ---------------------------------------------------------------------------------
# Two fluids and Stokes-Darcy: subdomains glued at an interface
# ---------------------------------------------------------------------------------


def two_fluid(surface_tension=True, stress_balance=True, transient=False, initial=("u",)):
    """Stokes (or unsteady Stokes) in Liquid and Air with viscosities μ1, μ2, one u, p.

    On the interface: [u] = 0 and [σn] = σ_s κ n (or 0); u = 0 on ∂Ω.
    """
    x, t = Variable("x", dim=2), Variable("t", dim=1)
    omega = Domain("Omega", ambient=x)
    liquid, air = Part("Liquid", omega), Part("Air", omega)
    gamma = Interface(liquid, air)
    normal = Normal(gamma)
    inputs = x * t if transient else x
    u, p = fn("u", inputs, 2), fn("p", inputs)

    def stress(mu):
        return 2 * mu * sym(grad(u, x)) - p * I2

    def flux(mu, side):
        return dot(trace(stress(mu), gamma, side), normal)

    mu1, mu2 = fn("mu1", None), fn("mu2", None)
    rho1, rho2 = fn("rho1", None), fn("rho2", None)
    tension = fn("sigma_s", None) * fn("kappa", x) * normal if surface_tension else 0

    def momentum(rho, mu):
        bulk = -div(stress(mu), x)
        return rho * dt(u, t) + bulk if transient else bulk

    constraints = [
        Eq(momentum(rho1, mu1), fn("f", x, 2)).on(liquid),
        Eq(div(u, x), 0).on(liquid),
        Eq(momentum(rho2, mu2), fn("f", x, 2)).on(air),
        Eq(div(u, x), 0).on(air),
        Eq(jump(u, gamma), 0).on(gamma),
    ]
    if stress_balance:
        constraints.append(Eq(flux(mu2, 1) - flux(mu1, 0), tension).on(gamma))
    constraints.append(Eq(Restrict(u, Boundary(omega)), 0).on(Boundary(omega)))
    if transient:
        initial_set = Product((omega, Slice(t, 0.0)))
        data = {"u": (u, 2), "p": (p, 1)}
        for name in initial:
            field, dim = data[name]
            constraints.append(
                Eq(Restrict(field, initial_set), fn(f"{name}_0", x, dim)).on(initial_set)
            )
    problem = Problem(
        tuple(constraints),
        time=t if transient else None,
        partitions=(Partition(omega, (liquid, air)),),
        interfaces=(gamma,),
    )
    return analyse(problem, u, p)


class TestTwoFluid:
    @pytest.mark.parametrize("surface_tension", [True, False])
    def test_interface_kinds_and_counts(self, surface_tension):
        ctx, _ = two_fluid(surface_tension=surface_tension)
        assert kinds(ctx) == [
            ConditionKind.INTERFACE_VALUE,  # [u] = 0
            ConditionKind.INTERFACE_FLUX,  # [σn] = σ_s κ n
            ConditionKind.DIRICHLET,
        ]
        # u has 2 components: 2 value and 2 flux conditions; p is first order.
        assert counts(ctx, CountScope.INTERFACE_VALUE, CountScope.INTERFACE_FLUX) == {
            "Liquid | Air, interface value": (2, 2),
            "Liquid | Air, interface flux": (2, 2),
        }
        assert counts(ctx, CountScope.BOUNDARY) == {"∂Omega": (2, 2)}
        assert not messages(ctx.classification.diagnostics, Severity.WARNING)

    def test_classification(self):
        ctx, weak = two_fluid()
        assert blocks(ctx) == [("p, u", PdeType.SADDLE_POINT)]
        assert spaces(weak) == {"u": FunctionSpace.H1, "p": FunctionSpace.L2}

    def test_missing_stress_balance_is_a_warning(self):
        ctx, _ = two_fluid(stress_balance=False)
        found = messages(ctx.classification.diagnostics, Severity.WARNING)
        assert any("interface flux: 0 given, 2 needed" in m for m in found)

    def test_weak_form_per_subdomain(self):
        _, weak = two_fluid()
        # Both phases share u, p and so v_u, v_p; each integral lives on its phase.
        assert [r.test.variable.name for r in weak.residuals] == ["v_u", "v_p"] * 2
        liquid = weak.residuals[0]
        # ∫_1 (2μ1 ε(u) - pI) : ∇v - ∫_1 f·v; the interface piece is not compiled.
        assert [str(t) for t in liquid.terms] == [
            "+ ∫ inner(2·mu1·(0.5·(∇_x u + transpose(∇_x u))), ∇_x v_u) dx(Liquid)",
            "- ∫ inner(p·[(1, 0), (0, 1)], ∇_x v_u) dx(Liquid)",
            "- ∫ inner(f, v_u) dx(Liquid)",
        ]
        assert [str(c.on) for c in weak.essential] == ["∂Omega"]

    def test_interface_conditions_are_not_compiled_yet(self):
        _, weak = two_fluid()
        found = messages(weak.diagnostics, Severity.ERROR)
        assert found.count("Interface conditions are not compiled yet.") == 2
        assert sum("Integration by parts on a subdomain" in m for m in found) == 2

    @pytest.mark.parametrize(
        "initial, expected, warned",
        [
            (("u",), {"u, order 0": (2, 2)}, False),
            ((), {"u, order 0": (0, 2)}, True),
        ],
    )
    def test_transient_needs_initial_velocity_only(self, initial, expected, warned):
        ctx, weak = two_fluid(transient=True, initial=initial)
        # p has no time derivative and needs no initial data.
        assert counts(ctx, CountScope.INITIAL) == expected
        assert bool(messages(ctx.classification.diagnostics, Severity.WARNING)) is warned
        assert "+ ∫ inner(rho1·∂u/∂t, v_u) dx(Liquid)" in [
            str(t) for t in weak.residuals[0].terms
        ]


def two_phase_separate():
    """Stokes with its own u1, p1 in Liquid and u2, p2 in Air, glued at Liquid | Air
    by u2 = u1 and σ2 n = σ1 n. Each phase needs 2 conditions per velocity on the
    interface: 4 in all, and 4 are given. u1 = 0 and u2 = 0 on Gamma_1 and Gamma_2."""
    x = Variable("x", dim=2)
    omega = Domain("Omega", ambient=x)
    liquid, air = Part("Liquid", omega), Part("Air", omega)
    gamma = Interface(liquid, air)
    u1, u2, p1, p2 = fn("u1", x, 2), fn("u2", x, 2), fn("p1", x), fn("p2", x)

    def stress(u, p, mu):
        return 2 * fn(mu, None) * sym(grad(u, x)) - p * I2

    def flux(u, p, mu, side):
        return dot(trace(stress(u, p, mu), gamma, side), Normal(gamma))

    problem = Problem(
        (
            Eq(-div(stress(u1, p1, "mu1"), x), 0).on(liquid),
            Eq(div(u1, x), 0).on(liquid),
            Eq(-div(stress(u2, p2, "mu2"), x), 0).on(air),
            Eq(div(u2, x), 0).on(air),
            Eq(trace(u2, gamma, 1) - trace(u1, gamma, 0), 0).on(gamma),
            Eq(flux(u2, p2, "mu2", 1) - flux(u1, p1, "mu1", 0), 0).on(gamma),
        ),
        partitions=(Partition(omega, (liquid, air)),),
        interfaces=(gamma,),
    )
    return analyse(problem, u1, p1, u2, p2)


def stokes_darcy():
    """Stokes (u, p) in Free over Darcy -div(K∇p_D) = 0 in Porous.

    Interface: mass u·n = -K∇p_D·n, normal stress n·σn = -p_D, and Beavers-Joseph-
    Saffman σn·τ = -α_BJ u·τ with a given tangent τ. u = 0 and p_D = 0 on ∂Ω.
    The interface needs 2 conditions for u (as a boundary of Free) and 1 for p_D.
    """
    x = Variable("x", dim=2)
    omega = Domain("Omega", ambient=x)
    free, porous = Part("Free", omega), Part("Porous", omega)
    gamma = Interface(free, porous)
    n = Normal(gamma)
    u, p, pd = fn("u", x, 2), fn("p", x), fn("p_D", x)
    perm, tangent = fn("K", None), fn("tau", x, 2)
    sigma = 2 * fn("mu", None) * sym(grad(u, x)) - p * I2
    traction = dot(trace(sigma, gamma, 0), n)
    problem = Problem(
        (
            Eq(-div(sigma, x), 0).on(free),
            Eq(div(u, x), 0).on(free),
            Eq(-div(perm * grad(pd, x), x), 0).on(porous),
            Eq(
                dot(trace(u, gamma, 0), n), -dot(trace(perm * grad(pd, x), gamma, 1), n)
            ).on(gamma),
            Eq(dot(traction, n), -trace(pd, gamma, 1)).on(gamma),
            Eq(
                dot(traction, tangent),
                -fn("alpha_BJ", None) * dot(trace(u, gamma, 0), tangent),
            ).on(gamma),
            Eq(Restrict(u, Boundary(omega)), 0).on(Boundary(omega)),
            Eq(Restrict(pd, Boundary(omega)), 0).on(Boundary(omega)),
        ),
        partitions=(Partition(omega, (free, porous)),),
        interfaces=(gamma,),
    )
    return analyse(problem, u, p, pd)


class TestStokesDarcy:
    def test_interface_conditions_relate_fluxes(self):
        ctx, _ = stokes_darcy()
        # Each interface condition holds a derivative (K∇p_D or σ(u)): flux kind.
        assert (
            kinds(ctx)
            == [ConditionKind.INTERFACE_FLUX] * 3 + [ConditionKind.DIRICHLET] * 2
        )

    def test_weak_form(self):
        _, weak = stokes_darcy()
        assert [(r.row, r.test.variable.name) for r in weak.residuals] == [
            (0, "v_u"),
            (1, "v_p"),
            (2, "v_p_D"),
        ]
        # Darcy: ∫_Porous K∇p_D·∇q.
        assert terms(weak, "v_p_D") == ["+ ∫ inner(K·∇_x p_D, ∇_x v_p_D) dx(Porous)"]
        assert spaces(weak) == {
            "u": FunctionSpace.H1,
            "p": FunctionSpace.L2,
            "p_D": FunctionSpace.H1,
        }
        found = messages(weak.diagnostics, Severity.ERROR)
        assert found.count("Interface conditions are not compiled yet.") == 3


@pytest.mark.parametrize("case", [stokes_darcy, two_phase_separate])
def test_interface_counts_of_one_sided_unknowns(case):
    ctx, _ = case()
    found = messages(ctx.classification.diagnostics, Severity.WARNING)
    assert not [m for m in found if "|" in m]


@pytest.mark.parametrize("case", [stokes_darcy, two_phase_separate])
def test_interface_conditions_couple_the_two_sides(case):
    ctx, _ = case()
    assert len(ctx.classification.blocks) == 1


def test_each_phase_tests_continuity_with_its_own_pressure():
    _, weak = two_phase_separate()
    paired = {r.row: r.test.variable.name for r in weak.residuals}
    assert paired == {0: "v_u1", 1: "v_p1", 2: "v_u2", 3: "v_p2"}


# ---------------------------------------------------------------------------------
# Magnetic induction with Joule heating (3D, curl rule)
# ---------------------------------------------------------------------------------


def joule(natural=False):
    """curl(η curl B) - curl(a × B) = 0 for B, -div(k∇T) = η |curl B|² for T.

    n × B = 0 on the boundary (perfect conductor), or n × (η curl B) = E_t on Side
    and n × B = 0 on Rest. T = 0 on the boundary.
    """
    x = Variable("x", dim=3)
    omega = Domain("Omega", ambient=x)
    boundary = Boundary(omega)
    side, rest = Part("Side", boundary), Part("Rest", boundary)
    n = Normal(boundary)
    b, temp = fn("B", x, 3), fn("T", x)
    eta, k, a = fn("eta", None), fn("k", None), fn("a", x, 3)
    constraints = [
        Eq(curl(eta * curl(b, x), x) - curl(cross(a, b), x), 0).on(omega),
        Eq(-div(k * grad(temp, x), x), eta * dot(curl(b, x), curl(b, x))).on(omega),
        Eq(Restrict(temp, boundary), 0).on(boundary),
    ]
    if natural:
        constraints += [
            Eq(cross(n, Restrict(b, rest)), 0).on(rest),
            Eq(cross(n, Restrict(eta * curl(b, x), side)), fn("E_t", x, 3)).on(side),
        ]
        partitions = (Partition(boundary, (side, rest)),)
    else:
        constraints.append(Eq(cross(n, Restrict(b, boundary)), 0).on(boundary))
        partitions = ()
    return analyse(Problem(tuple(constraints), partitions=partitions), b, temp)


class TestJouleHeating:
    def test_weak_form_with_perfect_conductor(self):
        ctx, weak = joule()
        assert blocks(ctx) == [("B", PdeType.ELLIPTIC), ("T", PdeType.ELLIPTIC)]
        # ∫ curl(η curl B)·w = ∫ η curl B · curl w + ∮ (n × η curl B)·w; n × B = 0
        # makes n × w = 0, so the boundary piece drops.
        assert terms(weak, "v_B") == [
            "+ ∫ inner(eta·∇_x×B, ∇_x×v_B) dx",
            "- ∫ inner(∇_x×cross(a, B), v_B) dx",
        ]
        assert terms(weak, "v_T") == [
            "+ ∫ inner(k·∇_x T, ∇_x v_T) dx",
            "- ∫ inner(eta·dot(∇_x×B, ∇_x×B), v_T) dx",
        ]
        assert spaces(weak) == {"B": FunctionSpace.H_CURL, "T": FunctionSpace.H1}
        assert weak.linearity is Linearity.NONLINEAR  # |curl B|²
        assert not weak.diagnostics

    def test_tangential_field_is_substituted(self):
        _, weak = joule(natural=True)
        # +∮_Side (n × η curl B)·w = +∮_Side E_t·w.
        assert terms(weak, "v_B")[-1] == "+ ∫ inner(E_t, v_B) ds(Side)"
        assert len(terms(weak, "v_B")) == 3
        assert not weak.diagnostics


def test_a_zero_term_in_a_vector_equation():
    # 0 - lap(u) is accepted as a vector expression; its weak form is ∫ ∇u : ∇v.
    g = box()
    u = fn("u", g.x, 2)
    problem = Problem(
        (
            Eq(0 - div(grad(u, g.x), g.x), 0).on(g.omega),
            Eq(Restrict(u, g.boundary), 0).on(g.boundary),
        )
    )
    _, weak = analyse(problem, u)
    assert terms(weak, "v_u") == ["+ ∫ inner(∇_x u, ∇_x v_u) dx"]


def heat_with_conductivity_of_temperature():
    """-div(k(T)∇T) = Q with k(T) = k0 (1 + γT); k(T)∇T·n = q on Wall, T = 0 on Out."""
    g = box()
    temp = fn("T", g.x)
    flux = fn("k0", None) * (1 + fn("gamma", None) * temp) * grad(temp, g.x)
    problem = Problem(
        (
            Eq(-div(flux, g.x), fn("Q", g.x)).on(g.omega),
            Eq(dot(Restrict(flux, g.first), g.n), fn("q", g.x)).on(g.first),
            Eq(Restrict(temp, g.second), 0).on(g.second),
        ),
        partitions=(g.partition,),
    )
    return analyse(problem, temp)


def test_conductivity_of_temperature_weak_form():
    ctx, weak = heat_with_conductivity_of_temperature()
    # ∫ k(T)∇T·∇v - ∫ Q v - ∮_Wall k(T)∇T·n v, and the flux is q there.
    assert terms(weak, "v_T") == [
        "+ ∫ inner(k0·(1 + gamma·T)·∇_x T, ∇_x v_T) dx",
        "- ∫ inner(Q, v_T) dx",
        "- ∫ inner(q, v_T) ds(Wall)",
    ]
    assert weak.linearity is Linearity.NONLINEAR
    assert ctx.nonlinear
    assert not weak.diagnostics


def test_conductivity_of_temperature_flux_is_neumann():
    # k(T)∇T·n holds T and ∇T; the highest trace order (1) decides: natural.
    ctx, _ = heat_with_conductivity_of_temperature()
    assert ctx.classification.condition_kind_of[1] is ConditionKind.NEUMANN


def test_free_slip_keeps_the_momentum_boundary_term():
    """u·n = 0 and (ν∇u n - p n)·τ = 0 on Out (free slip), T = 0 everywhere.

    Mathematically v·n = 0 and the tangential stress vanishes, so the Out piece is zero.
    u·n = 0 makes v·n vanish, so the pressure piece ∮ p (v·n) is dropped. The viscous
    piece needs all of v; the tangential condition, written with a given τ, does not
    state it, so it is kept raw with a warning.
    """
    g = box()
    x, wall, out, n = g.x, g.first, g.second, g.n
    u, p, temp = fn("u", x, 2), fn("p", x), fn("T", x)
    stress = fn("nu", None) * grad(u, x)
    tangent = fn("tau", x, 2)
    problem = Problem(
        (
            Eq(-div(stress, x) + grad(p, x) + temp * fn("g", None, 2), 0).on(g.omega),
            Eq(div(u, x), 0).on(g.omega),
            Eq(-div(fn("k", None) * grad(temp, x), x), 0).on(g.omega),
            Eq(Restrict(u, wall), 0).on(wall),
            Eq(dot(Restrict(u, out), n), 0).on(out),
            Eq(dot(dot(Restrict(stress, out), n) - Restrict(p, out) * n, tangent), 0).on(
                out
            ),
            Eq(Restrict(temp, g.boundary), 0).on(g.boundary),
        ),
        partitions=(g.partition,),
    )
    ctx, weak = analyse(problem, u, p, temp)
    assert counts(ctx, CountScope.BOUNDARY) == {"Wall": (3, 3), "Out": (3, 3)}
    assert terms(weak, "v_u")[-1] == (
        "- ∫ inner(dot((nu·∇_x u)|_{Out}, n_{∂Omega}), v_u) ds(Out)"
    )
    assert not any("p|_{Out}" in t for t in terms(weak, "v_u"))
    assert any("Out is kept as it is" in m for m in messages(weak.diagnostics))
