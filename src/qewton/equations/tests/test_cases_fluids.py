# pylint: disable=too-many-lines
"""A catalog of fluid flow models, checked through the whole pipeline.

Each case builds a problem, classifies it with `AnalysisContext` and compiles it with
`weak_form`. The expected weak forms are derived by hand in the comments, with these
integration-by-parts identities (v the test function, n the outward normal):

    ∫ -div(σ)·v  = ∫ σ : ∇v      - ∮ (σ n)·v
    ∫ ∇p · v     = -∫ p div v    + ∮ p (v·n)
    ∫ curl A · v = ∫ A · curl v  + ∮ (n × A)·v

A constant scalar factor c of a term is moved onto the test function and stays outside
the derivative: ∫ c Δu·v = -∫ ∇u : (c ∇v) + ∮ ∂ₙu·(c v).

Models: Stokes (gradient, Laplacian and stress form, 2D and 3D, curl-curl form),
Navier-Stokes (steady and unsteady), Burgers (viscous, inviscid, conservative,
vector), Darcy (primal with scalar, tensor and nonlinear permeability, Robin, mixed)
and the Reynolds lubrication equation (steady, transient, compressible, cavitation).
"""

from __future__ import annotations

import numpy as np
import pytest

from qewton.geometries.discrete.point_cloud import PointCloud
from qewton.config.variables import Variable
from qewton.equations import (
    TimeVariable,
    AnalysisContext,
    BatchMode,
    Boundary,
    Complementary,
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
    identity,
    inner,
    lap,
    mean,
    sym,
    weak_form,
)
from qewton.equations.analysis import ConditionKind, Inequality, PdeType
from qewton.equations.diagnostics import Severity
from qewton.equations.expr import Linearity

DIRICHLET = ConditionKind.DIRICHLET
NEUMANN = ConditionKind.NEUMANN
ROBIN = ConditionKind.ROBIN
INITIAL = ConditionKind.INITIAL
GLOBAL = ConditionKind.GLOBAL


# --------------------------------------------------------------------------- helpers


def function(name, dim, inputs):
    return FunctionSymbol(Variable(name, dim=dim), inputs)


class Channel:
    """A channel Omega with inlet, wall and outlet, optionally over a time interval.

    `on(set)` lifts a spatial set to the space-time set a condition holds on, and
    `field` builds a function of the space (and time) coordinates.
    """

    def __init__(self, dim: int = 2, transient: bool = False):
        self.x = Variable("x", dim=dim)
        self.t = TimeVariable() if transient else None
        self.omega = Domain("Omega", ambient=self.x)
        self.boundary = Boundary(self.omega)
        self.inlet = Part("Gamma_in", self.boundary)
        self.wall = Part("Gamma_wall", self.boundary)
        self.outlet = Part("Gamma_out", self.boundary)
        self.n = Normal(self.boundary)
        self.interval = Domain("I", ambient=self.t) if transient else None
        self.inputs = self.x * self.t if transient else self.x

    @property
    def bulk(self):
        return self.on(self.omega)

    @property
    def initial(self):
        return Product((self.omega, Slice(self.t, 0.0)))

    def on(self, where):
        return Product((where, self.interval)) if self.t else where

    def field(self, name, dim=1):
        return function(name, dim, self.inputs)

    def problem(self, constraints, partitioned=True):
        parts = (self.inlet, self.wall, self.outlet)
        partitions = (Partition(self.boundary, parts),) if partitioned else ()
        return Problem(constraints, partitions=partitions)


def analyse(problem, *unknowns):
    """The classification and the weak form of `problem` solved for `unknowns`."""
    task = problem.task(unknown=list(unknowns))
    return AnalysisContext(task).classification, weak_form(task)


def residual_text(weak, test):
    (found,) = [r for r in weak.residuals if r.test.variable.name == test]
    return str(found)


def residual(*terms, test):
    return f"F[{test}] = " + " ".join(terms) + " = 0"


def kinds(found):
    """The values of facts: the condition kinds of a classification, or of a tuple."""
    facts = found.conditions if hasattr(found, "conditions") else found
    return [f.value for f in facts]


def counts(classification):
    """The count facts by subject: a boundary part's name, or 'u, order 0'."""
    facts = classification.counts
    return {getattr(f.subject, "name", str(f.subject)): f.value for f in facts}


def spaces(found):
    """The function spaces by name, of a classification or a weak form."""
    table = found.spaces if hasattr(found, "residuals") else found.space_of
    return {s.variable.name: v for s, v in table.items()}


def severities(diagnostics):
    return [d.severity for d in diagnostics]


def messages(diagnostics):
    return [str(d) for d in diagnostics]


# ------------------------------------------------------------------------- Stokes
#
# Three ways to write the momentum equation of Stokes flow:
#   "gradient":  -div(ν ∇u) + ∇p = f
#   "laplacian": -ν Δu + ∇p = f
#   "stress":    -div(2ν sym∇u - p I) = f
# Tested with v and integrated by parts (the ∮ terms are discussed per case):
#   gradient:  ∫ ν∇u : ∇v - ∫ p div v - ∫ f·v
#   laplacian: -ν is moved onto v, ∫ Δu·(-νv) = -∫ ∇u : (-ν∇v); then -∫ p div v
#   stress:    ∫ (2ν sym∇u) : ∇v - ∫ (pI) : ∇v - ∫ f·v   (pI : ∇v is p div v)
# The continuity equation div u = 0 is tested with q = v_p: ∫ div u · q.

FORMS = ("gradient", "laplacian", "stress")


def momentum(c: Channel, form, u, p, nu):
    if form == "gradient":
        return -div(nu * grad(u, c.x), c.x) + grad(p, c.x)
    if form == "laplacian":
        return -nu * lap(u, c.x) + grad(p, c.x)
    return -div(2 * nu * sym(grad(u, c.x)) - p * identity(c.x.dim), c.x)


def traction(c: Channel, form, u, p, nu, where):
    """The traction σn on `where`, written as the flux the momentum form produces."""
    if form == "gradient":
        return dot(Restrict(nu * grad(u, c.x), where), c.n) - Restrict(p, where) * c.n
    if form == "laplacian":
        return nu * dot(Restrict(grad(u, c.x), where), c.n) - Restrict(p, where) * c.n
    sigma = 2 * nu * sym(grad(u, c.x)) - p * identity(c.x.dim)
    return dot(Restrict(sigma, where), c.n)


def identity_text(dim):
    rows = ", ".join(
        "(" + ", ".join("1" if i == j else "0" for j in range(dim)) + ")"
        for i in range(dim)
    )
    return f"[{rows}]"


def interior(form, dim):
    """The interior terms of the momentum residual, derived above."""
    if form == "gradient":
        viscous = "+ ∫ inner(nu·∇_x u, ∇_x v_u) dx"
        pressure = "- ∫ inner(p, ∇_x·v_u) dx"
    elif form == "laplacian":
        viscous = "- ∫ inner(∇_x u, −nu·∇_x v_u) dx"
        pressure = "- ∫ inner(p, ∇_x·v_u) dx"
    else:
        viscous = "+ ∫ inner(2·nu·(0.5·(∇_x u + transpose(∇_x u))), ∇_x v_u) dx"
        pressure = f"- ∫ inner(p·{identity_text(dim)}, ∇_x v_u) dx"
    return (viscous, pressure, "- ∫ inner(f, v_u) dx")


def stokes(form="gradient", dim=2, outlet=None):
    """Stokes flow in a channel: inflow profile g, no-slip walls.

    `outlet(c, u, p, nu, form)` builds the condition on the outlet; without it the
    outlet is a no-slip wall too and the boundary is not partitioned.
    """
    c = Channel(dim)
    u, p = c.field("u", dim), c.field("p")
    f, g = c.field("f", dim), c.field("g", dim)
    nu = function("nu", 1, None)
    bulk = (
        Eq(momentum(c, form, u, p, nu), f).on(c.omega),
        Eq(div(u, c.x), 0).on(c.omega),
    )
    if outlet is None:
        problem = c.problem(
            bulk + (Eq(Restrict(u, c.boundary), 0).on(c.boundary),),
            partitioned=False,
        )
    else:
        walls = (
            Eq(Restrict(u, c.inlet), g).on(c.inlet),
            Eq(Restrict(u, c.wall), 0).on(c.wall),
        )
        problem = c.problem(bulk + walls + (outlet(c, u, p, nu, form),))
    return problem, u, p


def do_nothing(c, u, p, nu, form):
    """The outflow condition σn = h."""
    h = c.field("h", c.x.dim)
    return Eq(traction(c, form, u, p, nu, c.outlet), h).on(c.outlet)


def traction_free(c, u, p, nu, form):
    """The do-nothing outflow condition σn = 0."""
    return Eq(traction(c, form, u, p, nu, c.outlet), 0).on(c.outlet)


class TestStokesClassification:
    @pytest.mark.parametrize("dim", [2, 3])
    @pytest.mark.parametrize("form", FORMS)
    def test_saddle_point_with_no_slip(self, form, dim):
        problem, u, p = stokes(form, dim)
        result, _ = analyse(problem, u, p)
        assert result.pde_types == {PdeType.SADDLE_POINT}
        assert kinds(result.equations) == [
            PdeType.ELLIPTIC,
            PdeType.FIRST_ORDER_STATIONARY,
        ]
        assert "p only appears" in result.blocks[0].why
        assert kinds(result) == [DIRICHLET]
        # u = 0 fixes every component: dim conditions for a second-order vector.
        assert list(counts(result).values()) == [(dim, dim)]
        assert spaces(result) == {"u": FunctionSpace.H1, "p": FunctionSpace.L2}
        assert Severity.WARNING not in severities(result.diagnostics)

    @pytest.mark.parametrize("form", FORMS)
    def test_inflow_wall_and_outflow_are_counted_per_part(self, form):
        problem, u, p = stokes(form, outlet=do_nothing)
        result, _ = analyse(problem, u, p)
        assert kinds(result)[:2] == [DIRICHLET, DIRICHLET]
        # Each part gets one vector condition: 2 components of the 2 needed.
        assert counts(result) == {
            "Gamma_in": (2, 2),
            "Gamma_wall": (2, 2),
            "Gamma_out": (2, 2),
        }
        assert Severity.WARNING not in severities(result.diagnostics)

    @pytest.mark.parametrize("form", ["gradient", "stress"])
    def test_traction_condition_is_natural(self, form):
        # σn = h holds derivatives of u and the value of p. u is in H1 (essential:
        # its value), p in L2 (no trace is essential), so the condition is natural.
        problem, u, p = stokes(form, outlet=do_nothing)
        result, _ = analyse(problem, u, p)
        assert kinds(result) == [DIRICHLET, DIRICHLET, NEUMANN]


class TestStokesWeakForm:
    @pytest.mark.parametrize("dim", [2, 3])
    @pytest.mark.parametrize("form", FORMS)
    def test_no_slip_drops_every_boundary_term(self, form, dim):
        # u = 0 on the whole boundary: v = 0 there, so ∮ (σn)·v vanishes.
        problem, u, p = stokes(form, dim)
        _, weak = analyse(problem, u, p)
        assert residual_text(weak, "v_u") == residual(*interior(form, dim), test="v_u")
        assert residual_text(weak, "v_p") == "F[v_p] = + ∫ inner(∇_x·u, v_p) dx = 0"
        assert len(weak.essential) == 1
        assert spaces(weak) == {"u": FunctionSpace.H1, "p": FunctionSpace.L2}
        assert weak.linearity is Linearity.LINEAR
        assert not weak.diagnostics

    @pytest.mark.parametrize(
        "form",
        [
            "gradient",
            "laplacian",
            "stress",
        ],
    )
    def test_outflow_traction_is_substituted(self, form):
        # On Gamma_out: -∮ (ν∂ₙu)·v + ∮ p (n·v) = -∮ (ν∂ₙu - p n)·v = -∮ h·v.
        # The viscous and the pressure piece are replaced together.
        problem, u, p = stokes(form, outlet=do_nothing)
        _, weak = analyse(problem, u, p)
        expected = (*interior(form, 2), "- ∫ inner(h, v_u) ds(Gamma_out)")
        assert residual_text(weak, "v_u") == residual(*expected, test="v_u")
        assert len(weak.essential) == 2  # inflow profile and no-slip wall
        assert not weak.diagnostics

    def test_pressure_driven_inlet(self):
        # σn = -p0 n on the inlet (a pressure drop), do-nothing outlet, no-slip wall.
        # Inlet: -∮ (σn)·v = -∮ (-p0 n)·v; outlet: σn = 0 leaves nothing.
        c = Channel()
        u, p, f = c.field("u", 2), c.field("p"), c.field("f", 2)
        p0 = c.field("p0")
        nu = function("nu", 1, None)
        problem = c.problem(
            (
                Eq(momentum(c, "gradient", u, p, nu), f).on(c.omega),
                Eq(div(u, c.x), 0).on(c.omega),
                Eq(traction(c, "gradient", u, p, nu, c.inlet), -p0 * c.n).on(c.inlet),
                Eq(Restrict(u, c.wall), 0).on(c.wall),
                traction_free(c, u, p, nu, "gradient"),
            )
        )
        result, weak = analyse(problem, u, p)
        assert counts(result) == {
            "Gamma_in": (2, 2),
            "Gamma_wall": (2, 2),
            "Gamma_out": (2, 2),
        }
        expected = (
            *interior("gradient", 2),
            "- ∫ inner(−p0·n_{∂Omega}, v_u) ds(Gamma_in)",
        )
        assert residual_text(weak, "v_u") == residual(*expected, test="v_u")
        assert [str(e.on.name) for e in weak.essential] == ["Gamma_wall"]
        assert not weak.diagnostics

    def test_pressure_value_on_the_outlet_is_not_essential(self):
        # p = p0 can only enter through ∮ p (v·n): it is natural, not part of the
        # space of p (L2 has no boundary values).
        def pressure(c, _u, p, _nu, _form):
            return Eq(Restrict(p, c.outlet), c.field("p0")).on(c.outlet)

        problem, u, p = stokes(outlet=pressure)
        result, weak = analyse(problem, u, p)
        assert kinds(result) == [DIRICHLET, DIRICHLET, NEUMANN]
        assert [str(e.on.name) for e in weak.essential] == ["Gamma_in", "Gamma_wall"]

    def test_slip_wall_keeps_its_boundary_terms_with_a_warning(self):
        # Slip on a flat wall with normal e_2: u·n = 0 (essential, 1 component) and
        # the tangential traction (σn)_1 = 0 (natural). Only v·n vanishes, so
        # ∮ (σn)·v = ∮ (σn)_1 v_1 survives on Gamma_wall; the package cannot split it
        # into components and keeps it raw, but it must not drop it silently.
        c = Channel()
        u, p = c.field("u", 2), c.field("p")
        f, g = c.field("f", 2), c.field("g", 2)
        nu = function("nu", 1, None)
        problem = c.problem(
            (
                Eq(momentum(c, "gradient", u, p, nu), f).on(c.omega),
                Eq(div(u, c.x), 0).on(c.omega),
                Eq(Restrict(u, c.inlet), g).on(c.inlet),
                Eq(dot(Restrict(u, c.wall), c.n), 0).on(c.wall),
                Eq(traction(c, "gradient", u, p, nu, c.wall)[0], 0).on(c.wall),
                traction_free(c, u, p, nu, "gradient"),
            )
        )
        result, weak = analyse(problem, u, p)
        assert kinds(result)[1] is DIRICHLET  # u·n = 0
        assert counts(result)["Gamma_wall"] == (2, 2)
        text = residual_text(weak, "v_u")
        assert "ds(Gamma_wall)" in text
        assert "ds(Gamma_out)" not in text  # σn = 0 is substituted there
        assert [str(e.on.name) for e in weak.essential] == ["Gamma_in", "Gamma_wall"]
        assert any("Gamma_wall" in m for m in messages(weak.diagnostics))

    def test_zero_mean_pressure_is_a_global_constraint(self):
        c = Channel()
        u, p, f = c.field("u", 2), c.field("p"), c.field("f", 2)
        nu = function("nu", 1, None)
        problem = c.problem(
            (
                Eq(momentum(c, "gradient", u, p, nu), f).on(c.omega),
                Eq(div(u, c.x), 0).on(c.omega),
                Eq(Restrict(u, c.boundary), 0).on(c.boundary),
                Eq(mean(p, c.omega), 0).on(None),
            ),
            partitioned=False,
        )
        result, weak = analyse(problem, u, p)
        assert kinds(result) == [DIRICHLET, GLOBAL]
        assert len(weak.constraints) == 1
        expected = residual(*interior("gradient", 2), test="v_u")
        assert residual_text(weak, "v_u") == expected
        assert not weak.diagnostics

    def test_all_dirichlet_notes_the_pressure_constant(self):
        problem, u, p = stokes()
        result, weak = analyse(problem, u, p)
        found = messages(result.diagnostics) + messages(weak.diagnostics)
        assert any("constant" in m for m in found)


class TestStokes3D:
    def curl_curl(self, condition):
        # ν curl curl u + ∇p = f, which is -νΔu + ∇p = f for div u = 0.
        c = Channel(dim=3)
        u, p, f = c.field("u", 3), c.field("p"), c.field("f", 3)
        nu = function("nu", 1, None)
        problem = c.problem(
            (
                Eq(nu * curl(curl(u, c.x), c.x) + grad(p, c.x), f).on(c.omega),
                Eq(div(u, c.x), 0).on(c.omega),
            )
            + condition(c, u, p),
            partitioned=False,
        )
        return analyse(problem, u, p)

    def test_curl_curl_form_with_no_slip(self):
        # ν moves onto v: ∫ curl(curl u)·(νv) = +∫ curl u · ν curl v + ∮ (n × curl u)·νv;
        # u = 0 drops the boundary term, and -∫ p div v as before.
        result, weak = self.curl_curl(
            lambda c, u, p: (Eq(Restrict(u, c.boundary), 0).on(c.boundary),)
        )
        assert result.pde_types == {PdeType.SADDLE_POINT}
        assert spaces(result) == {"u": FunctionSpace.H1, "p": FunctionSpace.L2}
        assert residual_text(weak, "v_u") == residual(
            "+ ∫ inner(∇_x×u, nu·∇_x×v_u) dx",
            "- ∫ inner(p, ∇_x·v_u) dx",
            "- ∫ inner(f, v_u) dx",
            test="v_u",
        )
        assert not weak.diagnostics

    def test_tangential_velocity_fixes_two_components(self):
        result, _ = self.curl_curl(
            lambda c, u, p: (Eq(cross(c.n, Restrict(u, c.boundary)), 0).on(c.boundary),)
        )
        (count,) = result.counts
        assert count.value == (2, 3)
        assert Severity.WARNING in severities(result.diagnostics)

    def test_tangential_velocity_keeps_the_normal_pressure_term(self):
        # Only n × u = 0: the curl piece ∮ (n × curl u)·νv = -∮ curl u·(n × νv)
        # vanishes since n × v = 0, but ∮ p (v·n) does not, and no condition states
        # it: it has to stay, with a warning.
        _, weak = self.curl_curl(
            lambda c, u, p: (Eq(cross(c.n, Restrict(u, c.boundary)), 0).on(c.boundary),)
        )
        assert "ds" in residual_text(weak, "v_u")
        assert Severity.WARNING in severities(weak.diagnostics)


# ------------------------------------------------------------------ Navier-Stokes


def navier_stokes(transient=True, initial=("u",), viscosity="constant", mean_zero=False):
    """∂ₜu + (∇u)u - div(ν∇u) + ∇p = f, div u = 0, u = 0 on the boundary.

    `initial` lists the initial data given: "u" for u(0) = u0, "u twice" for a second
    copy of it, "dt u" for ∂ₜu(0) = u1, "p" for p(0) = p0.
    """
    c = Channel(transient=transient)
    u, p, f = c.field("u", 2), c.field("p"), c.field("f", 2)
    nu = {
        "constant": function("nu", 1, None),
        "x, t": c.field("nu"),
    }[viscosity]
    lhs = dot(grad(u, c.x), u) - div(nu * grad(u, c.x), c.x) + grad(p, c.x)
    if transient:
        lhs = dt(u, c.t) + lhs
    constraints = [
        Eq(lhs, f).on(c.bulk),
        Eq(div(u, c.x), 0).on(c.bulk),
        Eq(Restrict(u, c.on(c.boundary)), 0).on(c.on(c.boundary)),
    ]
    data = {
        "u": (u, function("u0", 2, c.x)),
        "u twice": (u, function("u1", 2, c.x)),
        "dt u": (dt(u, c.t) if transient else u, function("u1", 2, c.x)),
        "p": (p, function("p0", 1, c.x)),
    }
    for name in initial if transient else ():
        value, given = data[name]
        constraints.append(Eq(Restrict(value, c.initial), given).on(c.initial))
    if mean_zero:
        constraints.append(Eq(mean(p, c.omega), 0).on(None))
    return c.problem(tuple(constraints), partitioned=False), u, p


class TestNavierStokes:
    def test_steady_convection_is_a_nonlinear_interior_term(self):
        # ∫ ((∇u)u)·v has one derivative of u, within H1: it is not integrated by parts.
        problem, u, p = navier_stokes(transient=False)
        result, weak = analyse(problem, u, p)
        assert result.pde_types == {PdeType.SADDLE_POINT}
        assert residual_text(weak, "v_u") == residual(
            "+ ∫ inner(dot(∇_x u, u), v_u) dx",
            *interior("gradient", 2),
            test="v_u",
        )
        assert weak.linearity is Linearity.NONLINEAR
        assert AnalysisContext(problem.task(unknown=[u, p])).nonlinear

    @pytest.mark.parametrize("viscosity", ["constant", "x, t"])
    def test_unsteady_with_initial_velocity(self, viscosity):
        # ∂ₜu stays a mass term; ν(x, t) stays inside the flux like a constant ν.
        problem, u, p = navier_stokes(viscosity=viscosity)
        result, weak = analyse(problem, u, p)
        assert kinds(result.equations) == [
            PdeType.PARABOLIC,
            PdeType.FIRST_ORDER_STATIONARY,
        ]
        assert result.pde_types == {PdeType.SADDLE_POINT}
        assert kinds(result) == [DIRICHLET, INITIAL]
        # Only the velocity needs initial data; no count asks for a pressure at t = 0.
        assert counts(result)["u, order 0"] == (2, 2)
        assert not any(k.startswith("p,") for k in counts(result))
        # No-slip everywhere: p appears only as ∇p and is fixed up to a constant.
        (note,) = result.diagnostics
        assert note.severity is Severity.INFO
        assert note.message.startswith("p only appears differentiated")
        assert residual_text(weak, "v_u") == residual(
            "+ ∫ inner(∂u/∂t, v_u) dx",
            "+ ∫ inner(dot(∇_x u, u), v_u) dx",
            *interior("gradient", 2),
            test="v_u",
        )
        assert [a.name for a in weak.tests[u].coordinates()] == ["x"]
        assert len(weak.constraints) == 1
        assert weak.time is not None
        assert not weak.diagnostics

    @pytest.mark.parametrize(
        "initial, given",
        [((), 0), (("u", "u twice"), 4)],
        ids=["missing", "twice"],
    )
    def test_wrong_number_of_initial_velocities_warns(self, initial, given):
        problem, u, p = navier_stokes(initial=initial)
        result, _ = analyse(problem, u, p)
        assert counts(result)["u, order 0"] == (given, 2)
        assert any("u, order 0" in m for m in messages(result.diagnostics))

    @pytest.mark.parametrize("surplus", ["p", "dt u"])
    def test_surplus_initial_data_warns(self, surplus):
        # The pressure has no time derivative, and u only its first: p(0) and ∂ₜu(0)
        # over-determine the problem.
        problem, u, p = navier_stokes(initial=("u", surplus))
        result, _ = analyse(problem, u, p)
        assert Severity.WARNING in severities(result.diagnostics)

    def test_transient_zero_mean_pressure_is_global(self):
        problem, u, p = navier_stokes(mean_zero=True)
        result, weak = analyse(problem, u, p)
        assert GLOBAL in kinds(result)
        assert len(weak.constraints) == 2  # u(0) = u0 and the mean
        assert Severity.ERROR not in severities(weak.diagnostics)

    @pytest.mark.parametrize(
        "name, mode",
        [("nu", BatchMode.OPERATOR_AFFINE), ("f", BatchMode.SOURCE_ONLY)],
    )
    def test_varying_viscosity_or_force(self, name, mode):
        problem, u, p = stokes()
        symbols = {s.variable.name: s for s in problem.symbols()}
        values = {"nu": 1.0, "f": 0.0}
        omega = Channel().omega
        task = problem.task(
            unknown=[u, p],
            fixed={
                **{symbols[k]: v for k, v in values.items() if k != name},
                omega: PointCloud(omega.ambient, np.random.rand(4, omega.ambient.dim)),
            },
            varying={symbols[name]: np.linspace(1, 2, 3)},
        )
        (entry,) = AnalysisContext(task).batching.entries
        assert entry.mode is mode
        assert {s.variable.name for s in entry.reaches} == {"u", "p"}
        # The weak form does not depend on the roles.
        assert residual_text(weak_form(task), "v_u") == residual(
            *interior("gradient", 2), test="v_u"
        )


class TestViscosity:
    @pytest.mark.parametrize(
        "law, text, linearity",
        [
            ("constant", "nu", Linearity.LINEAR),
            ("x", "nu", Linearity.LINEAR),
            ("shear thinning", "(1 + inner(∇_x u, ∇_x u))^(−0.25)", Linearity.NONLINEAR),
        ],
    )
    def test_viscosity_stays_inside_the_flux(self, law, text, linearity):
        # -div(ν ∇u): ∫ ν ∇u : ∇v for any ν, a constant, ν(x) or a power law
        # ν = (1 + |∇u|²)^(-1/4) (shear thinning, nonlinear in u).
        c = Channel()
        u, p, f = c.field("u", 2), c.field("p"), c.field("f", 2)
        nu = {
            "constant": function("nu", 1, None),
            "x": c.field("nu"),
            "shear thinning": (1 + inner(grad(u, c.x), grad(u, c.x))) ** (-0.25),
        }[law]
        problem = c.problem(
            (
                Eq(momentum(c, "gradient", u, p, nu), f).on(c.omega),
                Eq(div(u, c.x), 0).on(c.omega),
                Eq(Restrict(u, c.boundary), 0).on(c.boundary),
            ),
            partitioned=False,
        )
        result, weak = analyse(problem, u, p)
        assert result.pde_types == {PdeType.SADDLE_POINT}
        assert residual_text(weak, "v_u") == residual(
            f"+ ∫ inner({text}·∇_x u, ∇_x v_u) dx",
            "- ∫ inner(p, ∇_x·v_u) dx",
            "- ∫ inner(f, v_u) dx",
            test="v_u",
        )
        assert weak.linearity is linearity
        assert spaces(weak) == {"u": FunctionSpace.H1, "p": FunctionSpace.L2}

    def test_variable_viscosity_in_laplacian_form_moves_onto_the_test_function(self):
        # -ν(x) Δu: ∫ Δu·(-ν v) = -∫ ∇u : ∇(-ν v); ν(x) is not constant, so the
        # gradient acts on the product ν v.
        c = Channel()
        u, p, f = c.field("u", 2), c.field("p"), c.field("f", 2)
        nu = c.field("nu")
        problem = c.problem(
            (
                Eq(momentum(c, "laplacian", u, p, nu), f).on(c.omega),
                Eq(div(u, c.x), 0).on(c.omega),
                Eq(Restrict(u, c.boundary), 0).on(c.boundary),
            ),
            partitioned=False,
        )
        _, weak = analyse(problem, u, p)
        assert residual_text(weak, "v_u").startswith(
            "F[v_u] = - ∫ inner(∇_x u, ∇_x (−nu·v_u)) dx"
        )
        assert not weak.diagnostics


# ------------------------------------------------------------------------ Burgers


class Line:
    """The interval Omega = (a, b) in x over the time interval I."""

    def __init__(self):
        self.x = Variable("x", dim=1)
        self.t = TimeVariable()
        self.omega = Domain("Omega", ambient=self.x)
        self.boundary = Boundary(self.omega)
        self.interval = Domain("I", ambient=self.t)
        self.bulk = Product((self.omega, self.interval))
        self.side = Product((self.boundary, self.interval))
        self.initial = Product((self.omega, Slice(self.t, 0.0)))
        self.u = function("u", 1, self.x * self.t)
        self.u0 = function("u0", 1, self.x)
        self.nu = function("nu", 1, None)


def burgers(form, boundary="dirichlet", initial=1):
    c = Line()
    u, x, t, nu = c.u, c.x, c.t, c.nu
    lhs = {
        "viscous": dt(u, t) + u * d(u, x) - nu * lap(u, x),
        "viscous, d": dt(u, t) + u * d(u, x) - nu * d(d(u, x), x),
        "inviscid": dt(u, t) + u * d(u, x),
        "conservative": dt(u, t) + d(u * u / 2, x),
    }[form]
    constraints = [Eq(lhs, 0).on(c.bulk)]
    if boundary == "dirichlet":
        constraints.append(Eq(Restrict(u, c.side), 0).on(c.side))
    elif boundary == "inflow":
        inflow = Product((Part("Gamma_in", c.boundary), c.interval))
        constraints.append(Eq(Restrict(u, inflow), 0).on(inflow))
    constraints += [Eq(Restrict(u, c.initial), c.u0).on(c.initial)] * initial
    return Problem(tuple(constraints)), u


class TestBurgers:
    def test_viscous(self):
        # ∂ₜu + u ∂ₓu - ν Δu = 0: -ν moves onto v through the subtraction, so
        # ∫ ∂ₜu v + ∫ u ∂ₓu v + ∫ ∇u · ν∇v; u = 0 at both ends drops ∮.
        problem, u = burgers("viscous")
        result, weak = analyse(problem, u)
        assert result.pde_types == {PdeType.PARABOLIC}
        assert kinds(result) == [DIRICHLET, INITIAL]
        assert set(counts(result).values()) == {(1, 1)}
        assert not result.diagnostics
        assert residual_text(weak, "v_u") == residual(
            "+ ∫ inner(∂u/∂t, v_u) dx",
            "+ ∫ inner(u·∂u/∂x, v_u) dx",
            "+ ∫ inner(∇_x u, nu·∇_x v_u) dx",
            test="v_u",
        )
        assert weak.linearity is Linearity.NONLINEAR
        assert spaces(weak) == {"u": FunctionSpace.H1}
        assert not weak.diagnostics

    def test_viscous_with_partial_derivatives(self):
        # In 1D, ∂ₓ∂ₓu is Δu: ∫ -ν ∂ₓₓu v = ∫ ν ∂ₓu ∂ₓv - ∮ ν ∂ₓu n v, u in H1.
        problem, u = burgers("viscous, d")
        _, weak = analyse(problem, u)
        assert spaces(weak) == {"u": FunctionSpace.H1}
        assert not weak.diagnostics

    @pytest.mark.parametrize(
        "boundary, note, severity",
        [("inflow", "flow enters", Severity.INFO), ("none", "inflow", Severity.WARNING)],
    )
    def test_inviscid_is_transport(self, boundary, note, severity):
        # First order in x: nothing to integrate by parts, no ∮ term.
        problem, u = burgers("inviscid", boundary)
        result, weak = analyse(problem, u)
        assert result.pde_types == {PdeType.HYPERBOLIC_TRANSPORT}
        (diagnostic,) = result.diagnostics
        assert note in diagnostic.message
        assert diagnostic.severity is severity
        assert residual_text(weak, "v_u") == residual(
            "+ ∫ inner(∂u/∂t, v_u) dx", "+ ∫ inner(u·∂u/∂x, v_u) dx", test="v_u"
        )
        assert weak.linearity is Linearity.NONLINEAR

    def test_conservative_form(self):
        # ∂ₜu + ∂ₓ(u²/2) = 0, kept strong (one derivative fits H1).
        problem, u = burgers("conservative", "inflow")
        result, weak = analyse(problem, u)
        assert result.pde_types == {PdeType.HYPERBOLIC_TRANSPORT}
        assert residual_text(weak, "v_u") == residual(
            "+ ∫ inner(∂u/∂t, v_u) dx", "+ ∫ inner(∂(u·u / 2)/∂x, v_u) dx", test="v_u"
        )
        assert len(weak.essential) == 1

    @pytest.mark.parametrize("initial, given", [(0, 0), (2, 2)])
    def test_missing_or_surplus_initial_data_warns(self, initial, given):
        problem, u = burgers("viscous", initial=initial)
        result, weak = analyse(problem, u)
        assert counts(result)["u, order 0"] == (given, 1)
        assert any("u, order 0" in m for m in messages(result.diagnostics))
        assert len(weak.constraints) == initial

    def test_vector_burgers(self):
        # ∂ₜu + (∇u)u - ν Δu = 0 in 2D: two components need two conditions each.
        c = Channel(transient=True)
        u, nu = c.field("u", 2), function("nu", 1, None)
        side = c.on(c.boundary)
        problem = c.problem(
            (
                Eq(dt(u, c.t) + dot(grad(u, c.x), u) - nu * lap(u, c.x), 0).on(c.bulk),
                Eq(Restrict(u, side), 0).on(side),
                Eq(Restrict(u, c.initial), function("u0", 2, c.x)).on(c.initial),
            ),
            partitioned=False,
        )
        result, weak = analyse(problem, u)
        assert result.pde_types == {PdeType.PARABOLIC}
        assert sorted(counts(result).values()) == [(2, 2), (2, 2)]
        assert residual_text(weak, "v_u") == residual(
            "+ ∫ inner(∂u/∂t, v_u) dx",
            "+ ∫ inner(dot(∇_x u, u), v_u) dx",
            "+ ∫ inner(∇_x u, nu·∇_x v_u) dx",
            test="v_u",
        )
        assert not weak.diagnostics


# -------------------------------------------------------------------------- Darcy


class Porous:
    """A porous domain with a pressure part Gamma_D and a flux part Gamma_N."""

    def __init__(self):
        self.x = Variable("x", dim=2)
        self.omega = Domain("Omega", ambient=self.x)
        self.boundary = Boundary(self.omega)
        self.gamma_d = Part("Gamma_D", self.boundary)
        self.gamma_n = Part("Gamma_N", self.boundary)
        self.n = Normal(self.boundary)
        self.p = function("p", 1, self.x)
        self.u = function("u", 2, self.x)
        self.f, self.g, self.p0 = (function(s, 1, self.x) for s in ("f", "g", "p0"))

    def problem(self, constraints):
        partition = Partition(self.boundary, (self.gamma_d, self.gamma_n))
        return Problem(constraints, partitions=(partition,))


PERMEABILITY = {
    # name: (permeability flux K∇p, its text, linearity)
    "constant": (
        lambda c: function("K", 1, None) * grad(c.p, c.x),
        "K·∇_x p",
        Linearity.LINEAR,
    ),
    "x": (lambda c: function("K", 1, c.x) * grad(c.p, c.x), "K·∇_x p", Linearity.LINEAR),
    "tensor": (
        lambda c: dot(function("K", (2, 2), c.x), grad(c.p, c.x)),
        "dot(K, ∇_x p)",
        Linearity.LINEAR,
    ),
    "pressure": (
        lambda c: (1 + c.p**2) * grad(c.p, c.x),
        "(1 + p²)·∇_x p",
        Linearity.NONLINEAR,
    ),
}


class TestDarcy:
    @pytest.mark.parametrize("law", list(PERMEABILITY))
    def test_primal(self, law):
        # -div(K∇p) = f, p = p0 on Gamma_D, K∇p·n = g on Gamma_N:
        # ∫ K∇p·∇v - ∫ f v - ∮_{Gamma_D} (K∇p·n) v - ∮_{Gamma_N} (K∇p·n) v; the first
        # boundary term goes (v = 0), the second becomes -∮ g v.
        c = Porous()
        build, text, linearity = PERMEABILITY[law]
        flux = build(c)
        problem = c.problem(
            (
                Eq(-div(flux, c.x), c.f).on(c.omega),
                Eq(Restrict(c.p, c.gamma_d), c.p0).on(c.gamma_d),
                Eq(dot(Restrict(flux, c.gamma_n), c.n), c.g).on(c.gamma_n),
            )
        )
        result, weak = analyse(problem, c.p)
        assert result.pde_types == {PdeType.ELLIPTIC}
        assert kinds(result) == [DIRICHLET, NEUMANN]
        assert counts(result) == {"Gamma_D": (1, 1), "Gamma_N": (1, 1)}
        assert residual_text(weak, "v_p") == residual(
            f"+ ∫ inner({text}, ∇_x v_p) dx",
            "- ∫ inner(f, v_p) dx",
            "- ∫ inner(g, v_p) ds(Gamma_N)",
            test="v_p",
        )
        assert weak.linearity is linearity
        assert spaces(weak) == {"p": FunctionSpace.H1}
        assert not weak.diagnostics

    def test_robin_outflow(self):
        # K∇p·n + α p = g: the flux is -α p + g, so -∮ (K∇p·n) v = +∮ α p v - ∮ g v.
        c = Porous()
        alpha = function("alpha", 1, None)
        flux = function("K", 1, c.x) * grad(c.p, c.x)
        problem = c.problem(
            (
                Eq(-div(flux, c.x), c.f).on(c.omega),
                Eq(Restrict(c.p, c.gamma_d), c.p0).on(c.gamma_d),
                Eq(
                    dot(Restrict(flux, c.gamma_n), c.n)
                    + alpha * Restrict(c.p, c.gamma_n),
                    c.g,
                ).on(c.gamma_n),
            )
        )
        result, weak = analyse(problem, c.p)
        assert kinds(result) == [DIRICHLET, ROBIN]
        assert residual_text(weak, "v_p") == residual(
            "+ ∫ inner(K·∇_x p, ∇_x v_p) dx",
            "- ∫ inner(f, v_p) dx",
            "+ ∫ inner(alpha·p|_{Gamma_N}, v_p) ds(Gamma_N)",
            "- ∫ inner(g, v_p) ds(Gamma_N)",
            test="v_p",
        )

    def mixed(self):
        # K⁻¹u + ∇p = 0 and div u = f, with K⁻¹ written as a tensor A(x).
        c = Porous()
        a = function("A", (2, 2), c.x)
        problem = c.problem(
            (
                Eq(dot(a, c.u) + grad(c.p, c.x), 0).on(c.omega),
                Eq(div(c.u, c.x), c.f).on(c.omega),
                Eq(Restrict(c.p, c.gamma_d), c.p0).on(c.gamma_d),
                Eq(dot(Restrict(c.u, c.gamma_n), c.n), c.g).on(c.gamma_n),
            )
        )
        return analyse(problem, c.u, c.p)

    def test_mixed_is_a_saddle_point_with_an_essential_flux(self):
        result, weak = self.mixed()
        assert result.pde_types == {PdeType.SADDLE_POINT}
        assert kinds(result)[1] is DIRICHLET  # u·n = g
        assert spaces(result)["u"] is FunctionSpace.H_DIV
        assert residual_text(weak, "v_p") == residual(
            "+ ∫ inner(∇_x·u, v_p) dx", "- ∫ inner(f, v_p) dx", test="v_p"
        )
        flux = [e for e in weak.essential if e.on.name == "Gamma_N"]
        assert len(flux) == 1

    def test_mixed_pressure_is_l2_and_its_condition_natural(self):
        # ∫ A u·v - ∫ p div v + ∮ p (v·n): on Gamma_D p = p0 gives +∮ p0 (v·n); on
        # Gamma_N, u·n = g is essential, so v·n = 0 and the term goes.
        result, weak = self.mixed()
        assert spaces(result) == {"u": FunctionSpace.H_DIV, "p": FunctionSpace.L2}
        assert kinds(result) == [NEUMANN, DIRICHLET]
        assert residual_text(weak, "v_u") == residual(
            "+ ∫ inner(dot(A, u), v_u) dx",
            "- ∫ inner(p, ∇_x·v_u) dx",
            "+ ∫ inner(p0, dot(v_u, n_{∂Omega})) ds(Gamma_D)",
            test="v_u",
        )
        assert spaces(weak) == {"u": FunctionSpace.H_DIV, "p": FunctionSpace.L2}
        assert [e.on.name for e in weak.essential] == ["Gamma_N"]
        assert not weak.diagnostics


# ----------------------------------------------------------------------- Reynolds


def film_boundary(c: Channel, p, flux, boundary):
    """Ambient pressure all around, or at inlet and outlet with closed side walls."""
    if boundary == "ambient":
        side = c.on(c.boundary)
        return [Eq(Restrict(p, side), function("p_a", 1, None)).on(side)]
    found = [
        Eq(Restrict(p, c.on(part)), 0).on(c.on(part)) for part in (c.inlet, c.outlet)
    ]
    wall = c.on(c.wall)
    return found + [Eq(dot(Restrict(flux, wall), c.n), 0).on(wall)]


def reynolds(variant, boundary="ambient"):
    """div(h³/(12μ) ∇p) = div(h U/2) + ∂ₜh for the pressure p in a thin film.

    The gap h is data; U is the constant sliding velocity. `variant`:
    "steady" h(x); "transient" h(x, t); "compressible" ρ = p, so ρh³ and ∂ₜ(ρh).
    """
    transient = variant != "steady"
    c = Channel(transient=transient)
    p, h = c.field("p"), c.field("h")
    mu = function("mu", 1, None)
    # The density ρ = p of a compressible film multiplies the gap.
    density = p * h if variant == "compressible" else h
    cube = p * h**3 if variant == "compressible" else h**3
    lhs = div(cube / (12 * mu) * grad(p, c.x), c.x)
    rhs = div(density * function("U", 2, None) / 2, c.x)
    if transient:
        rhs = rhs + dt(density, c.t)
    constraints = [Eq(lhs, rhs).on(c.bulk)]
    constraints += film_boundary(c, p, h**3 / (12 * mu) * grad(p, c.x), boundary)
    if variant == "compressible":
        p0 = function("p0", 1, c.x)
        constraints.append(Eq(Restrict(p, c.initial), p0).on(c.initial))
    return c.problem(tuple(constraints), partitioned=boundary != "ambient"), p


class TestReynolds:
    @pytest.mark.parametrize("variant", ["steady", "transient"])
    def test_film_with_given_gap_is_elliptic_at_each_time(self, variant):
        # ∫ div(k∇p) v = -∫ k∇p·∇v + ∮ (k∇p·n) v, with k = h³/(12μ); p = p_a on the
        # boundary drops ∮. The right-hand side holds data only and stays as it is:
        # F = -∫ k∇p·∇v - ∫ div(hU/2) v [- ∫ ∂ₜh v].
        problem, p = reynolds(variant)
        result, weak = analyse(problem, p)
        # ∂ₜh is data, so p has no time derivative and needs no initial value.
        assert result.pde_types == {PdeType.ELLIPTIC}
        assert kinds(result) == [DIRICHLET]
        assert not result.diagnostics
        terms = [
            "- ∫ inner(h³ / (12·mu)·∇_x p, ∇_x v_p) dx",
            "- ∫ inner(∇_x·(h·U / 2), v_p) dx",
        ]
        if variant == "transient":
            terms.append("- ∫ inner(∂h/∂t, v_p) dx")
        assert residual_text(weak, "v_p") == residual(*terms, test="v_p")
        assert weak.linearity is Linearity.LINEAR
        assert not weak.diagnostics

    def test_closed_side_walls_add_no_term(self):
        # k∇p·n = 0 on the walls: the flux is substituted by zero.
        problem, p = reynolds("steady", boundary="mixed")
        result, weak = analyse(problem, p)
        assert kinds(result) == [DIRICHLET, DIRICHLET, NEUMANN]
        assert set(counts(result).values()) == {(1, 1)}
        assert "ds" not in residual_text(weak, "v_p")
        assert not weak.diagnostics

    def test_compressible_film_is_nonlinear_and_parabolic(self):
        # ρ = p: ∂ₜ(p h) is a time derivative of the unknown, so p needs p(0), and
        # p h³ ∇p is nonlinear: ∫ -(p h³/(12μ)) ∇p·∇v - ∫ div(p h U/2) v - ∫ ∂ₜ(p h) v.
        problem, p = reynolds("compressible")
        result, weak = analyse(problem, p)
        assert result.pde_types == {PdeType.PARABOLIC}
        assert kinds(result) == [DIRICHLET, INITIAL]
        assert counts(result)["p, order 0"] == (1, 1)
        assert not result.diagnostics
        assert residual_text(weak, "v_p") == residual(
            "- ∫ inner(p·h³ / (12·mu)·∇_x p, ∇_x v_p) dx",
            "- ∫ inner(∇_x·(p·h·U / 2), v_p) dx",
            "- ∫ inner(∂(p·h)/∂t, v_p) dx",
            test="v_p",
        )
        assert weak.linearity is Linearity.NONLINEAR

    def test_cavitation_is_a_complementarity_problem(self):
        # p ≥ 0, A(p) = -div(k∇p) + div(hU/2) ≥ 0 and p·A(p) = 0 (Reynolds cavitation).
        # The relation is classified, but inequalities are not compiled yet.
        c = Channel()
        p, h = c.field("p"), c.field("h")
        mu, speed = function("mu", 1, None), function("U", 2, None)
        operator = -div(h**3 / (12 * mu) * grad(p, c.x), c.x) + div(h * speed / 2, c.x)
        problem = c.problem(
            (
                Complementary(operator, p).on(c.omega),
                Eq(Restrict(p, c.boundary), 0).on(c.boundary),
            ),
            partitioned=False,
        )
        result, weak = analyse(problem, p)
        assert [type(f) for f in result.relations] == [Inequality]
        assert kinds(result) == [DIRICHLET]
        assert any("Inequalities" in m for m in messages(weak.diagnostics))
        assert Severity.ERROR in severities(weak.diagnostics)
