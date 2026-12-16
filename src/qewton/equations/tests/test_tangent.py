"""The tangent of a 2D boundary, the tangential part of a vector, and slip conditions.

Notation: n is the outer normal, τ the tangent (n turned counterclockwise), and
tangential(v, n) = v - (v·n) n.
"""

from collections import Counter

import pytest

from qewton.config.variables import Variable
from qewton.equations import (
    AnalysisContext,
    Boundary,
    ConditionKind,
    Domain,
    Eq,
    FunctionSymbol,
    Normal,
    Part,
    Partition,
    Problem,
    Restrict,
    Tangent,
    curl,
    div,
    dot,
    grad,
    tangential,
    weak_form,
)
from qewton.equations.analysis import CountScope, TraceKind, occurrences
from qewton.equations.diagnostics import Severity
from qewton.equations.expr import Monomial, expand, OPS, Linearity, ShapeError


def fn(name, inputs, dim=1):
    return FunctionSymbol(Variable(name, dim=dim), inputs)


class Box:
    """A domain of dimension `dim` with an inlet, a wall and an outlet."""

    def __init__(self, dim):
        self.x = Variable("x", dim=dim)
        self.omega = Domain("Omega", ambient=self.x)
        self.boundary = Boundary(self.omega)
        self.inlet, self.wall, self.outlet = (
            Part(name, self.boundary) for name in ("Gamma_in", "Gamma_wall", "Gamma_out")
        )
        self.partition = Partition(self.boundary, (self.inlet, self.wall, self.outlet))
        self.n = Normal(self.boundary)
        self.u = fn("u", self.x, dim)
        self.p = fn("p", self.x)
        self.nu = fn("nu", None)

    def traction(self, part):
        """σn = ν∂ₙu - p n on `part`."""
        return dot(Restrict(self.nu * grad(self.u, self.x), part), self.n) - (
            Restrict(self.p, part) * self.n
        )

    def stokes(self, wall_conditions):
        x = self.x
        return Problem(
            (
                Eq(-div(self.nu * grad(self.u, x), x) + grad(self.p, x), 0).on(
                    self.omega
                ),
                Eq(div(self.u, x), 0).on(self.omega),
                Eq(Restrict(self.u, self.inlet), fn("g", x, self.x.dim)).on(self.inlet),
                *(c.on(self.wall) for c in wall_conditions),
                Eq(self.traction(self.outlet), 0).on(self.outlet),
            ),
            partitions=(self.partition,),
        )

    def no_penetration(self):
        return Eq(dot(Restrict(self.u, self.wall), self.n), 0)


def analyse(problem, *unknowns):
    task = problem.task(unknown=list(unknowns))
    return AnalysisContext(task), weak_form(task)


def wall_terms(weak, test):
    found = [r for r in weak.residuals if r.test.variable.name == test]
    return [str(t) for t in found[0].terms if "Gamma_wall" in str(t)]


def counts(ctx):
    return {
        str(f.subject.name): f.value
        for f in ctx.classification.counts
        if f.scope is CountScope.BOUNDARY
    }


def severities(diagnostics):
    return [d.severity for d in diagnostics]


class TestTangentVector:
    def test_is_a_unit_vector_of_a_2d_boundary(self):
        box = Box(2)
        tangent = Tangent(box.boundary)
        assert tangent.shape == (2,)
        assert str(tangent) == "τ_{∂Omega}"
        assert tangent.free_coordinates == box.n.free_coordinates

    def test_does_not_exist_in_3d(self):
        with pytest.raises(ShapeError, match="tangential"):
            Tangent(Box(3).boundary)

    def test_needs_a_boundary(self):
        with pytest.raises(ValueError, match="boundary"):
            Tangent(Box(2).omega)


class TestTangentialPart:
    @pytest.mark.parametrize("dim", [2, 3])
    def test_shape_and_linearity(self, dim):
        box = Box(dim)
        part = tangential(Restrict(box.u, box.boundary), box.boundary)
        assert part.shape == (dim,)
        assert part.linearity(frozenset({box.u})) is Linearity.LINEAR

    def test_takes_a_normal_or_a_set(self):
        box = Box(2)
        trace = Restrict(box.u, box.boundary)
        assert tangential(trace, box.boundary) == tangential(trace, box.n)
        assert tangential(trace, box.n) == OPS.tangential(trace, box.n)

    def test_needs_a_vector_of_the_normal_shape(self):
        box = Box(2)
        with pytest.raises(ShapeError):
            _ = tangential(Restrict(box.p, box.boundary), box.boundary).shape


class TestFrameAlgebra:
    """n·n = τ·τ = 1, n·τ = 0, tangential(s n) = 0, tangential(s τ) = s τ."""

    box = Box(2)

    def single(self, expr):
        return expand(expr, {self.box.u, self.box.p})

    def test_unit_vectors(self):
        n, tau = self.box.n, Tangent(self.box.boundary)
        assert [(m.coef, m.core) for m in self.single(dot(n, n))] == [(1.0, None)]
        assert [(m.coef, m.core) for m in self.single(dot(tau, tau))] == [(1.0, None)]
        assert not self.single(dot(n, tau))

    def test_a_pressure_has_no_tangential_traction(self):
        n, tau, p = self.box.n, Tangent(self.box.boundary), self.box.p
        assert not self.single(dot(p * n, tau))
        assert not self.single(tangential(p * n, n))
        (normal_part,) = self.single(dot(p * n, n))
        assert normal_part.core == p

    def test_the_tangential_part_of_a_tangent_is_itself(self):
        n, tau, p = self.box.n, Tangent(self.box.boundary), self.box.p
        (found,) = self.single(tangential(p * tau, n))
        assert found.core == p * tau

    def test_unit_vectors_know_their_scalar_products(self):
        n, tau = self.box.n, Tangent(self.box.boundary)
        assert n.dot(n) == tau.dot(tau) == 1.0 and n.dot(tau) == 0.0
        assert tau.is_tangential and not n.is_tangential
        other = Normal(Boundary(Domain("Q", ambient=n.of.ordered_coordinates[0])))
        assert n.dot(other) is None

    def test_monomials_compare_whatever_the_order_of_their_factors(self):
        p, u = self.box.p, self.box.u
        first, second = Monomial(1.0, (p, u), None), Monomial(2.0, (u, p), None)
        assert first.key == second.key
        assert Monomial.proportional((first,), (second,))
        (combined,) = Monomial.combine((first, second))
        assert combined.coef == 3.0


class TestTraceKinds:
    @pytest.mark.parametrize(
        "build",
        [
            lambda box, trace: dot(trace, Tangent(box.boundary)),
            lambda box, trace: tangential(trace, box.boundary),
        ],
    )
    def test_tangent_and_tangential_part_select_the_tangential_trace(self, build):
        box = Box(2)
        expr = build(box, Restrict(box.u, box.boundary))
        (found,) = occurrences(expr, frozenset({box.u}), None)
        assert (found.order, found.kind) == (0, TraceKind.TANGENTIAL)


class TestSlipWall2D:
    """u·n = 0 and (σn)·τ = h on the wall, with σn = ν∂ₙu - p n.

    v·n = 0 on the wall, so ∮ (σn)·v = ∮ ((σn)·τ)(v·τ): the pressure drops out, and
    the tangential traction is replaced by h, giving -∮ h (v·τ).
    """

    @pytest.mark.parametrize("data", [0, "h"])
    def test_weak_form(self, data):
        box = Box(2)
        h = fn("h", box.x) if data == "h" else 0
        tau = Tangent(box.boundary)
        shear = Eq(dot(box.traction(box.wall), tau), h)
        ctx, weak = analyse(box.stokes([box.no_penetration(), shear]), box.u, box.p)
        assert [k.value for k in ctx.classification.condition_kind_of.values()] == [
            "Dirichlet",
            "Dirichlet",
            "Neumann",
            "Neumann",
        ]
        assert counts(ctx)["Gamma_wall"] == (2, 2)
        expected = (
            [] if data == 0 else ["- ∫ inner(h, dot(v_u, τ_{∂Omega})) ds(Gamma_wall)"]
        )
        assert wall_terms(weak, "v_u") == expected
        assert Severity.WARNING not in severities(weak.diagnostics)

    def test_tangential_part_states_the_same_condition(self):
        box = Box(2)
        shear = Eq(tangential(box.traction(box.wall), box.boundary), 0)
        ctx, weak = analyse(box.stokes([box.no_penetration(), shear]), box.u, box.p)
        assert counts(ctx)["Gamma_wall"] == (2, 2)
        assert not wall_terms(weak, "v_u")
        assert Severity.WARNING not in severities(weak.diagnostics)

    def test_without_the_shear_condition_only_the_viscous_part_stays(self):
        # u·n = 0 alone: one condition short, and ∮ ν∂ₙu·v stays raw (the pressure
        # piece ∮ p v·n vanishes).
        box = Box(2)
        ctx, weak = analyse(box.stokes([box.no_penetration()]), box.u, box.p)
        assert counts(ctx)["Gamma_wall"] == (1, 2)
        (term,) = wall_terms(weak, "v_u")
        assert "p" not in term
        assert Severity.WARNING in severities(weak.diagnostics)


def test_slip_wall_in_3d_uses_the_tangential_part():
    # u·n = 0 and tangential(σn) = 0: 1 + 2 conditions, and no wall term.
    box = Box(3)
    shear = Eq(tangential(box.traction(box.wall), box.boundary), 0)
    ctx, weak = analyse(box.stokes([box.no_penetration(), shear]), box.u, box.p)
    kinds = ctx.classification.condition_kind_of
    assert kinds[3] is ConditionKind.DIRICHLET  # u·n = 0
    assert kinds[4] is ConditionKind.NEUMANN  # tangential(σn) = 0
    assert counts(ctx)["Gamma_wall"] == (3, 3)
    assert not wall_terms(weak, "v_u")
    assert Severity.WARNING not in severities(weak.diagnostics)


def test_elastic_roller_without_friction():
    # u·n = 0 and (σn)·τ = 0 with σ = μ(∇u + ∇uᵀ): no wall term, two conditions.
    box = Box(2)
    x, u, mu = box.x, box.u, fn("mu", None)
    stress = mu * (grad(u, x) + OPS.transpose(grad(u, x)))
    tau = Tangent(box.boundary)
    problem = Problem(
        (
            Eq(-div(stress, x), fn("f", x, 2)).on(box.omega),
            Eq(Restrict(u, box.inlet), 0).on(box.inlet),
            box.no_penetration().on(box.wall),
            Eq(dot(dot(Restrict(stress, box.wall), box.n), tau), 0).on(box.wall),
            Eq(dot(Restrict(stress, box.outlet), box.n), 0).on(box.outlet),
        ),
        partitions=(box.partition,),
    )
    ctx, weak = analyse(problem, u)
    assert counts(ctx) == {"Gamma_in": (2, 2), "Gamma_wall": (2, 2), "Gamma_out": (2, 2)}
    assert not wall_terms(weak, "v_u")
    assert not weak.diagnostics


def test_essential_tangential_condition_drops_the_curl_piece():
    # curl curl E + E = J with tangential(E) = 0: the essential tangential trace
    # makes n×v = 0, so the curl piece ∮ (n×curl E)·v goes; 2 of 2 conditions.
    x = Variable("x", dim=3)
    omega = Domain("Omega", ambient=x)
    wall = Boundary(omega)
    e = fn("E", x, 3)
    problem = Problem(
        (
            Eq(curl(curl(e, x), x) + e, fn("J", x, 3)).on(omega),
            Eq(tangential(Restrict(e, wall), wall), 0).on(wall),
        )
    )
    ctx, weak = analyse(problem, e)
    assert list(ctx.classification.condition_kind_of.values()) == [
        ConditionKind.DIRICHLET
    ]
    assert [f.value for f in ctx.classification.counts] == [(2, 2)]
    (residual,) = weak.residuals
    assert not [t for t in residual.terms if t.measure.is_boundary]
    assert not weak.diagnostics


def test_slip_terms_cancel_like_any_other_terms():
    # The Laplacian form -νΔu + ∇p with the traction written ν∂ₙu - p n: both
    # forms of the momentum flux reach the same tangential monomials.
    box = Box(2)
    x = box.x
    tau = Tangent(box.boundary)
    problem = Problem(
        (
            Eq(-box.nu * div(grad(box.u, x), x) + grad(box.p, x), 0).on(box.omega),
            Eq(div(box.u, x), 0).on(box.omega),
            Eq(Restrict(box.u, box.inlet), 0).on(box.inlet),
            box.no_penetration().on(box.wall),
            Eq(dot(box.traction(box.wall), tau), 0).on(box.wall),
            Eq(box.traction(box.outlet), 0).on(box.outlet),
        ),
        partitions=(box.partition,),
    )
    _, weak = analyse(problem, box.u, box.p)
    assert not wall_terms(weak, "v_u")
    assert Counter(severities(weak.diagnostics))[Severity.WARNING] == 0
