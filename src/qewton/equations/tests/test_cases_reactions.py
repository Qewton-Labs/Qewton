"""Chemical reaction systems with several species, through the whole pipeline.

Each case builds a reaction-diffusion problem, classifies it and compiles its weak
form. The expected weak forms are derived by hand in the comments, using

    ∫ -div(D ∇c) v dx = ∫ D ∇c · ∇v dx - ∮ (D ∇c · n) v ds

and, for a species equation ∂ₜc - div(D ∇c) = Σ sᵢ eᵢ (reaction terms eᵢ with signs
sᵢ), the residual

    F[v_c] = ∫ ∂ₜc v + ∫ D ∇c · ∇v - Σ sᵢ ∫ eᵢ v (+ boundary terms) = 0.

Residuals are compared term by term, as multisets of (sign, integrand, measure set),
with integrands built from the same expressions as the problem.
"""

# pylint: disable=too-many-lines
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pytest

from qewton.config.variables import Variable
from qewton.equations import (
    AnalysisContext,
    Boundary,
    Const,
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
    div,
    dot,
    dt,
    exp,
    grad,
    inner,
    integral,
    lap,
    weak_form,
)
from qewton.equations.analysis.classification.conditions import ConditionKind
from qewton.equations.analysis.classification.equations import PdeType
from qewton.equations.analysis.structure.batching import BatchMode
from qewton.equations.diagnostics import Severity
from qewton.equations.expr.ops import Linearity

DIRICHLET = ConditionKind.DIRICHLET
NEUMANN = ConditionKind.NEUMANN
ROBIN = ConditionKind.ROBIN
INITIAL = ConditionKind.INITIAL
GLOBAL = ConditionKind.GLOBAL


# --------------------------------------------------------------------------- helpers


@dataclass(frozen=True)
class Geometry:
    """Omega in 2D, the time interval I, and the sets built from them."""

    x: Variable
    t: Variable
    omega: Domain
    interval: Domain
    boundary: Boundary
    normal: Normal
    space_time: Product
    initial: Product

    def flux(self, coeff, species, on):
        """The normal diffusive flux (D ∇c)|_on · n; D = None is no coefficient."""
        return dot(Restrict(scaled(coeff, grad(species, self.x)), on), self.normal)

    def zero_flux(self, coeff, species, on=None):
        on = on or self.boundary
        return Eq(self.flux(coeff, species, on), 0).on(on)

    def dirichlet(self, species, value, on=None):
        on = on or self.boundary
        return Eq(Restrict(species, on), value).on(on)

    def initial_value(self, species, value=0):
        return Eq(Restrict(species, self.initial), value).on(self.initial)

    def species_equation(self, species, coeff, reactions):
        """∂ₜc - div(D ∇c) = Σ sign · term, for `reactions` = [(sign, term), ...]."""
        lhs = dt(species, self.t) - div(scaled(coeff, grad(species, self.x)), self.x)
        for sign, term in reactions:
            lhs = lhs - term if sign > 0 else lhs + term
        return Eq(lhs, 0).on(self.space_time)


def geometry() -> Geometry:
    x = Variable("x", dim=2)
    t = Variable("t", dim=1)
    omega = Domain("Omega", ambient=x)
    interval = Domain("I", ambient=t)
    boundary = Boundary(omega)
    return Geometry(
        x,
        t,
        omega,
        interval,
        boundary,
        Normal(boundary),
        Product((omega, interval)),
        Product((omega, Slice(t, 0.0))),
    )


def scaled(coeff, expr):
    return expr if coeff is None else coeff * expr


def fn(name, inputs, dim=1):
    return FunctionSymbol(Variable(name, dim=dim), inputs)


def concentration(geo, name, dim=1):
    return fn(name, geo.x * geo.t, dim)


def residual_of(weak, unknown):
    (found,) = [r for r in weak.residuals if r.unknown is unknown]
    return found


def terms_of(weak, unknown):
    return Counter(
        (t.sign, t.integrand, t.measure.on) for t in residual_of(weak, unknown).terms
    )


class Expect:
    """The expected terms of the residual of one unknown, built up by hand."""

    def __init__(self, geo, weak, unknown):
        self.geo = geo
        self.v = weak.tests[unknown]
        self.terms = Counter()

    def mass(self, species):
        return self.add(1, inner(dt(species, self.geo.t), self.v))

    def diffusion(self, coeff, species):
        # ∫ -div(D ∇c) v = + ∫ D ∇c · ∇v  (+ boundary)
        flux = scaled(coeff, grad(species, self.geo.x))
        return self.add(1, inner(flux, grad(self.v, self.geo.x)))

    def reactions(self, reactions):
        # The right-hand side + s e moves to the left: - s ∫ e v.
        for sign, term in reactions:
            self.add(-sign, inner(term, self.v))
        return self

    def add(self, sign, integrand, on=None):
        self.terms[(sign, integrand, on or self.geo.omega)] += 1
        return self

    def boundary(self, sign, expr, on):
        return self.add(sign, inner(expr, self.v), on)


def kinds(classification):
    return [f.value for f in classification.conditions]


def counts(classification):
    return {str(f.subject): f.value for f in classification.counts}


def warnings(diagnostics):
    return [d for d in diagnostics if d.severity is Severity.WARNING]


def severities(weak):
    return {d.severity for d in weak.diagnostics}


def coupled_names(ctx):
    """The names of the unknowns each normalized constraint couples to."""
    found = {}
    for equation, unknown in ctx.coupling.edges:
        found.setdefault(equation.constraint, set()).add(unknown.symbol.variable.name)
    return found


def block_names(ctx):
    return [{u.symbol.variable.name for u in b.unknowns} for b in ctx.coupling.blocks]


# ------------------------------------------------------- A + B -> C, mass action


class MassAction:
    """∂ₜa - div(D_a ∇a) = -k a b, ∂ₜb - div(D_b ∇b) = -k a b,
    ∂ₜc - div(D_c ∇c) = +k a b, zero flux for every species on ∂Omega.

    D_a is constant, D_b depends on x and D_c on (x, t)."""

    def __init__(self, initial=("a", "b", "c")):
        geo = self.geo = geometry()
        self.a, self.b, self.c = (concentration(geo, n) for n in "abc")
        self.k = fn("k", None)
        self.coeff = {
            self.a: fn("D_a", None),
            self.b: fn("D_b", geo.x),
            self.c: fn("D_c", geo.x * geo.t),
        }
        self.rate = self.k * self.a * self.b
        self.reactions = {
            self.a: [(-1, self.rate)],
            self.b: [(-1, self.rate)],
            self.c: [(+1, self.rate)],
        }
        species = {"a": self.a, "b": self.b, "c": self.c}
        constraints = [
            geo.species_equation(s, self.coeff[s], self.reactions[s])
            for s in (self.a, self.b, self.c)
        ]
        constraints += [geo.zero_flux(self.coeff[s], s) for s in (self.a, self.b, self.c)]
        constraints += [geo.initial_value(species[name], 1) for name in initial]
        self.problem = Problem(tuple(constraints), time=geo.t)
        self.task = self.problem.task(unknown=[self.a, self.b, self.c])


class TestMassAction:
    def test_classification(self):
        case = MassAction()
        result = AnalysisContext(case.task).classification
        assert [f.value for f in result.equations] == [PdeType.PARABOLIC] * 3
        assert result.pde_types == {PdeType.PARABOLIC}
        assert kinds(result) == [NEUMANN] * 3 + [INITIAL] * 3
        assert counts(result) == {
            "∂Omega": (3, 3),
            "a, order 0": (1, 1),
            "b, order 0": (1, 1),
            "c, order 0": (1, 1),
        }
        assert not warnings(result.diagnostics)
        assert set(result.space_of.values()) == {FunctionSpace.H1}

    def test_each_species_has_its_own_residual_and_test_function(self):
        case = MassAction()
        weak = weak_form(case.task)
        assert {r.unknown for r in weak.residuals} == {case.a, case.b, case.c}
        for residual in weak.residuals:
            test = weak.tests[residual.unknown]
            assert residual.test is test
            assert test.variable.name == f"v_{residual.unknown.variable.name}"
            assert [a.name for a in test.coordinates()] == ["x"]
        assert len({r.test for r in weak.residuals}) == 3

    @pytest.mark.parametrize("name", ["a", "b", "c"])
    def test_residual(self, name):
        # F[v_s] = ∫ ∂ₜs v + ∫ D_s ∇s·∇v ∓ ∫ k a b v; the zero flux adds nothing.
        # Consumed species (a, b): + ∫ k a b v. Product c: - ∫ k a b v.
        case = MassAction()
        s = getattr(case, name)
        weak = weak_form(case.task)
        expected = (
            Expect(case.geo, weak, s)
            .mass(s)
            .diffusion(case.coeff[s], s)
            .reactions(case.reactions[s])
        )
        assert terms_of(weak, s) == expected.terms
        assert not weak.diagnostics
        assert not weak.essential
        assert len(weak.constraints) == 3  # the initial conditions
        assert weak.spaces == {s: FunctionSpace.H1 for s in (case.a, case.b, case.c)}

    def test_coupling_goes_through_the_reaction_terms_only(self):
        # a and b are consumed by a reaction that needs both; c only receives.
        case = MassAction()
        ctx = AnalysisContext(case.task)
        assert coupled_names(ctx) == {
            0: {"a", "b"},
            1: {"a", "b"},
            2: {"a", "b", "c"},
            3: {"a"},
            4: {"b"},
            5: {"c"},
            6: {"a"},
            7: {"b"},
            8: {"c"},
        }
        assert block_names(ctx) == [{"a", "b"}, {"c"}]

    def test_products_of_unknowns_are_nonlinear(self):
        case = MassAction()
        ctx = AnalysisContext(case.task)
        assert ctx.nonlinear
        for split in ctx.splits[:3]:
            assert split.linearity is Linearity.NONLINEAR
            by_term = {term.expr: term.linearity for term in split.operator}
            assert by_term[case.rate] is Linearity.NONLINEAR
            assert Linearity.LINEAR in by_term.values()  # ∂ₜ and diffusion
        assert all(s.linearity is not Linearity.NONLINEAR for s in ctx.splits[3:])
        assert weak_form(case.task).linearity is Linearity.NONLINEAR
        assert any("Newton" in s.method for s in ctx.suggestions)

    @pytest.mark.parametrize(
        "initial, expected",
        [
            (("a", "b", "c"), {"a": (1, 1), "b": (1, 1), "c": (1, 1)}),
            (("a", "b"), {"a": (1, 1), "b": (1, 1), "c": (0, 1)}),
            ((), {"a": (0, 1), "b": (0, 1), "c": (0, 1)}),
            (("a", "a", "b", "c"), {"a": (2, 1), "b": (1, 1), "c": (1, 1)}),
        ],
        ids=["complete", "missing_c", "none", "surplus_a"],
    )
    def test_initial_conditions_per_species(self, initial, expected):
        case = MassAction(initial)
        result = AnalysisContext(case.task).classification
        found = {k.split(",")[0]: v for k, v in counts(result).items() if "order" in k}
        assert found == expected
        flagged = {d.where for d in warnings(result.diagnostics)}
        assert flagged == {f"{n}, order 0" for n, v in expected.items() if v[0] != 1}
        weak = weak_form(case.task)
        assert len(weak.constraints) == len(initial)


# ------------------------------------------------------------- classic systems


def gray_scott(geo):
    """u_t = D_u Δu - u v² + F (1 - u),  v_t = D_v Δv + u v² - (F + κ) v."""
    u, v = concentration(geo, "u"), concentration(geo, "v")
    feed, kill = fn("F", None), fn("kappa", None)
    return {
        u: (fn("D_u", None), [(-1, u * v**2), (+1, feed * (1 - u))]),
        v: (fn("D_v", None), [(+1, u * v**2), (-1, (feed + kill) * v)]),
    }


def brusselator(geo):
    """u_t = D_u Δu + A - (B + 1) u + u² v,  v_t = D_v Δv + B u - u² v."""
    u, v = concentration(geo, "u"), concentration(geo, "v")
    a, b = fn("A", None), fn("B", None)
    return {
        u: (fn("D_u", None), [(+1, a), (-1, (b + 1) * u), (+1, u**2 * v)]),
        v: (fn("D_v", None), [(+1, b * u), (-1, u**2 * v)]),
    }


def lotka_volterra(geo):
    """Prey u_t = D_u Δu + α u - β u v, predator v_t = D_v Δv + δ u v - γ v."""
    u, v = concentration(geo, "u"), concentration(geo, "v")
    alpha, beta, delta, gamma = (fn(n, None) for n in ("alpha", "beta", "delta", "gamma"))
    return {
        u: (fn("D_u", None), [(+1, alpha * u), (-1, beta * u * v)]),
        v: (fn("D_v", None), [(+1, delta * u * v), (-1, gamma * v)]),
    }


def fisher_kpp(geo):
    """u_t = D Δu + r u (1 - u)."""
    u = concentration(geo, "u")
    return {u: (fn("D", None), [(+1, fn("r", None) * u * (1 - u))])}


def allen_cahn(geo):
    """u_t = ε² Δu - (u³ - u)."""
    u = concentration(geo, "u")
    return {u: (fn("epsilon", None) ** 2, [(-1, u**3), (+1, u)])}


CLASSIC = {
    "gray_scott": (gray_scott, [{"u", "v"}]),
    "brusselator": (brusselator, [{"u", "v"}]),
    "lotka_volterra": (lotka_volterra, [{"u", "v"}]),
    "fisher_kpp": (fisher_kpp, [{"u"}]),
    "allen_cahn": (allen_cahn, [{"u"}]),
}


def classic(name):
    """The system `name` with zero flux and an initial value for every species."""
    geo = geometry()
    system = CLASSIC[name][0](geo)
    constraints = [geo.species_equation(s, d, r) for s, (d, r) in system.items()]
    constraints += [geo.zero_flux(d, s) for s, (d, _) in system.items()]
    constraints += [geo.initial_value(s, 0.5) for s in system]
    problem = Problem(tuple(constraints), time=geo.t)
    return geo, system, problem.task(unknown=list(system))


@pytest.mark.parametrize("name", list(CLASSIC))
class TestClassicSystems:
    def test_classification(self, name):
        _, system, task = classic(name)
        ctx = AnalysisContext(task)
        result = ctx.classification
        assert result.pde_types == {PdeType.PARABOLIC}
        assert kinds(result) == [NEUMANN] * len(system) + [INITIAL] * len(system)
        assert all(have == need for have, need in counts(result).values())
        assert not warnings(result.diagnostics)
        assert block_names(ctx) == CLASSIC[name][1]
        assert ctx.nonlinear

    def test_weak_form(self, name):
        geo, system, task = classic(name)
        weak = weak_form(task)
        for species, (coeff, reactions) in system.items():
            expected = (
                Expect(geo, weak, species)
                .mass(species)
                .diffusion(coeff, species)
                .reactions(reactions)
            )
            assert terms_of(weak, species) == expected.terms
        assert not weak.diagnostics
        assert weak.linearity is Linearity.NONLINEAR
        assert set(weak.spaces.values()) == {FunctionSpace.H1}


# ------------------------------------------------------- diffusion coefficients


def coefficient(geo, kind, c):
    if kind == "constant":
        return fn("D", None)
    if kind == "space":
        return fn("D", geo.x)
    if kind == "space_time":
        return fn("D", geo.x * geo.t)
    return fn("D0", None) * exp(-c)  # concentration dependent


@pytest.mark.parametrize(
    "kind, linearity",
    [
        ("constant", Linearity.LINEAR),
        ("space", Linearity.LINEAR),
        ("space_time", Linearity.LINEAR),
        ("solution", Linearity.NONLINEAR),
    ],
)
def test_diffusion_coefficient(kind, linearity):
    # ∂ₜc - div(D ∇c) + k c = f, c = 0 on ∂Omega:
    # F[v] = ∫ ∂ₜc v + ∫ D ∇c·∇v + ∫ k c v - ∫ f v, the boundary term is dropped.
    geo = geometry()
    c = concentration(geo, "c")
    k, f = fn("k", None), fn("f", geo.x)
    d = coefficient(geo, kind, c)
    reactions = [(-1, k * c), (+1, f)]
    problem = Problem(
        (
            geo.species_equation(c, d, reactions),
            geo.dirichlet(c, 0),
            geo.initial_value(c),
        ),
        time=geo.t,
    )
    task = problem.task(unknown=[c])
    ctx = AnalysisContext(task)
    assert ctx.classification.pde_types == {PdeType.PARABOLIC}
    assert kinds(ctx.classification) == [DIRICHLET, INITIAL]
    assert ctx.nonlinear is (linearity is Linearity.NONLINEAR)
    weak = weak_form(task)
    expected = Expect(geo, weak, c).mass(c).diffusion(d, c).reactions(reactions)
    assert terms_of(weak, c) == expected.terms
    assert len(weak.essential) == 1
    assert weak.linearity is linearity
    assert not weak.diagnostics


@pytest.mark.parametrize("varying_coeff", [False, True])
def test_non_divergence_diffusion_moves_the_coefficient_onto_the_test_function(
    varying_coeff,
):
    # ∂ₜc - D Δc = 0, ∂ₙc = h on ∂Omega. With ∫ -D Δc v = ∫ ∇c·∇(D v) - ∮ ∂ₙc D v:
    #   constant D: F = ∫ ∂ₜc v + ∫ ∇c · D ∇v - ∫ (D h) v ds (D stays outside ∇)
    #   D(x):       F = ∫ ∂ₜc v + ∫ ∇c · ∇(D v) - ∫ (D h) v ds
    # The boundary term is written with the plain test function: D·∂ₙc tested with v.
    geo = geometry()
    c = concentration(geo, "c")
    d = fn("D", geo.x if varying_coeff else None)
    h = fn("h", geo.x)
    problem = Problem(
        (
            Eq(dt(c, geo.t) - d * lap(c, geo.x), 0).on(geo.space_time),
            Eq(geo.flux(None, c, geo.boundary), h).on(geo.boundary),
            geo.initial_value(c),
        ),
        time=geo.t,
    )
    weak = weak_form(problem.task(unknown=[c]))
    v = weak.tests[c]
    moved = grad(d * v, geo.x) if varying_coeff else d * grad(v, geo.x)
    expected = Expect(geo, weak, c).mass(c).add(1, inner(grad(c, geo.x), moved))
    expected.add(-1, inner(d * h, v), geo.boundary)
    assert terms_of(weak, c) == expected.terms
    assert not weak.diagnostics


class TestVaryingParameters:
    """Batches over a diffusion coefficient, a rate constant or a source."""

    @staticmethod
    def build(varying):
        # ∂ₜa - div(D_a ∇a) = -k a b + f, ∂ₜb - div(D_b ∇b) = -k a b, Dirichlet.
        geo = geometry()
        a, b = concentration(geo, "a"), concentration(geo, "b")
        data = {
            "D_a": fn("D_a", None),
            "D_a(x)": fn("D_a", geo.x),
            "k": fn("k", None),
            "f": fn("f", geo.x),
        }
        d_a = data["D_a(x)"] if varying == "D_a(x)" else data["D_a"]
        rate = data["k"] * a * b
        problem = Problem(
            (
                geo.species_equation(a, d_a, [(-1, rate), (+1, data["f"])]),
                geo.species_equation(b, fn("D_b", None), [(-1, rate)]),
                geo.dirichlet(a, 0),
                geo.dirichlet(b, 0),
                geo.initial_value(a),
                geo.initial_value(b),
            ),
            time=geo.t,
        )
        symbol = data[varying]
        spatial = bool(symbol.coordinates())
        values = np.ones((4, 20)) if spatial else np.ones(4)
        task = problem.task(
            unknown=[a, b],
            varying={symbol: values},
            fixed={geo.omega: object()} if spatial else None,
        )
        return task, symbol, (a, b)

    @pytest.mark.parametrize(
        "varying, mode",
        [
            ("D_a", BatchMode.OPERATOR_AFFINE),
            ("D_a(x)", BatchMode.OPERATOR_NONLINEAR),
            ("k", BatchMode.OPERATOR_AFFINE),
            ("f", BatchMode.SOURCE_ONLY),
        ],
    )
    def test_batch_mode_and_reach(self, varying, mode):
        task, symbol, species = self.build(varying)
        ctx = AnalysisContext(task)
        (entry,) = ctx.batching.entries
        assert entry.owner is symbol
        assert entry.mode is mode
        # The reaction couples a and b, so a parameter of a reaches both.
        assert set(entry.reaches) == set(species)
        assert set(ctx.inherited_batch_axes) == set(species)

    @pytest.mark.parametrize("varying", ["D_a", "k", "f"])
    def test_weak_form_does_not_depend_on_the_role(self, varying):
        task, _, (a, b) = self.build(varying)
        # F[v_a] = ∫ ∂ₜa v + ∫ D_a ∇a·∇v + ∫ k a b v - ∫ f v, F[v_b] likewise
        # without f: a batch axis changes the data, not the form.
        weak = weak_form(task)
        assert {r.unknown for r in weak.residuals} == {a, b}
        assert sum(terms_of(weak, a).values()) == 4
        assert sum(terms_of(weak, b).values()) == 3
        assert not weak.diagnostics


# ----------------------------------------------------- boundary conditions


def single_species(condition):
    """∂ₜc - div(D ∇c) = 0 with one condition on ∂Omega built by `condition`."""
    geo = geometry()
    c = concentration(geo, "c")
    d = fn("D", None)
    data = {"g": fn("g", geo.x * geo.t), "kappa": fn("kappa", None)}
    data["c_ext"] = fn("c_ext", geo.x)
    problem = Problem(
        (
            geo.species_equation(c, d, []),
            condition(geo, c, d, data),
            geo.initial_value(c),
        ),
        time=geo.t,
    )
    return geo, c, d, data, problem.task(unknown=[c])


def _fixed_value(geo, c, d, data):
    del d
    return geo.dirichlet(c, data["g"])


def _zero_flux(geo, c, d, data):
    del data
    return geo.zero_flux(d, c)


def _influx(geo, c, d, data):
    # D ∂ₙc = g: the flux into the domain is g.
    return Eq(geo.flux(d, c, geo.boundary), data["g"]).on(geo.boundary)


def _influx_other_side(geo, c, d, data):
    return Eq(data["g"], geo.flux(d, c, geo.boundary)).on(geo.boundary)


def _mass_transfer(geo, c, d, data):
    # -D ∂ₙc = κ (c - c_ext), written expanded.
    kappa, here = data["kappa"], Restrict(c, geo.boundary)
    rhs = kappa * here - kappa * data["c_ext"]
    return Eq(-geo.flux(d, c, geo.boundary), rhs).on(geo.boundary)


def _expected_fixed_value(geo, c, data):
    del geo, c, data
    return []


def _expected_influx(geo, c, data):
    # -∮ (D ∂ₙc) v = -∮ g v
    del c
    return [(-1, data["g"], geo.boundary)]


def _expected_mass_transfer(geo, c, data):
    # -∮ (D ∂ₙc) v = +∮ κ (c - c_ext) v = +∮ κ c v - ∮ κ c_ext v
    kappa = data["kappa"]
    return [
        (+1, kappa * Restrict(c, geo.boundary), geo.boundary),
        (-1, kappa * data["c_ext"], geo.boundary),
    ]


BOUNDARY_CASES = {
    "fixed_concentration": (_fixed_value, DIRICHLET, _expected_fixed_value, 1),
    "zero_flux": (_zero_flux, NEUMANN, _expected_fixed_value, 0),
    "influx": (_influx, NEUMANN, _expected_influx, 0),
    "influx_other_side": (_influx_other_side, NEUMANN, _expected_influx, 0),
    "mass_transfer": (_mass_transfer, ROBIN, _expected_mass_transfer, 0),
}


@pytest.mark.parametrize("name", list(BOUNDARY_CASES))
def test_single_species_boundary_condition(name):
    condition, kind, boundary_terms, n_essential = BOUNDARY_CASES[name]
    geo, c, d, data, task = single_species(condition)
    result = AnalysisContext(task).classification
    assert kinds(result) == [kind, INITIAL]
    assert counts(result)["∂Omega"] == (1, 1)
    weak = weak_form(task)
    expected = Expect(geo, weak, c).mass(c).diffusion(d, c)
    for term in boundary_terms(geo, c, data):
        expected.boundary(*term)
    assert terms_of(weak, c) == expected.terms
    assert len(weak.essential) == n_essential
    assert not weak.diagnostics
    assert weak.linearity is Linearity.LINEAR


class CatalyticChannel:
    """Two species a + b -> ∅ in a channel, ∂Omega = Γ_in ∪ Γ_out ∪ Γ_cat.

        ∂ₜa - div(D_a ∇a) + k a b = 0,  ∂ₜb - div(D_b ∇b) + k a b = 0
        Γ_in:  a = a_in, b = b_in                       (fixed concentrations)
        Γ_out: -D_a ∂ₙa = κ (a - a_ext), D_b ∂ₙb = 0   (mass transfer, zero flux)
        Γ_cat: -D_a ∂ₙa = k_s a b, -D_b ∂ₙb = k_s a b  (both consumed at the wall)

    `b_on` lists the parts that get a condition for b.
    """

    def __init__(self, b_on=("in", "out", "cat")):
        geo = self.geo = geometry()
        boundary = geo.boundary
        self.parts = {n: Part(f"Gamma_{n}", boundary) for n in ("in", "out", "cat")}
        p_in, p_out, p_cat = (self.parts[n] for n in ("in", "out", "cat"))
        a, b = self.a, self.b = concentration(geo, "a"), concentration(geo, "b")
        self.d_a, self.d_b = fn("D_a", None), fn("D_b", geo.x)
        self.k, self.k_s, self.kappa = fn("k", None), fn("k_s", None), fn("kappa", None)
        self.a_ext = fn("a_ext", geo.x)
        self.rate = self.k * a * b
        self.surface = self.k_s * Restrict(a, p_cat) * Restrict(b, p_cat)
        transfer = self.kappa * Restrict(a, p_out) - self.kappa * self.a_ext
        b_conditions = {
            "in": geo.dirichlet(b, fn("b_in", geo.x), p_in),
            "out": geo.zero_flux(self.d_b, b, p_out),
            "cat": Eq(-geo.flux(self.d_b, b, p_cat), self.surface).on(p_cat),
        }
        constraints = (
            geo.species_equation(a, self.d_a, [(-1, self.rate)]),
            geo.species_equation(b, self.d_b, [(-1, self.rate)]),
            geo.dirichlet(a, fn("a_in", geo.x), p_in),
            Eq(-geo.flux(self.d_a, a, p_out), transfer).on(p_out),
            Eq(-geo.flux(self.d_a, a, p_cat), self.surface).on(p_cat),
            *(b_conditions[n] for n in b_on),
            geo.initial_value(a),
            geo.initial_value(b),
        )
        self.problem = Problem(
            constraints,
            time=geo.t,
            partitions=(Partition(boundary, (p_in, p_out, p_cat)),),
        )
        self.task = self.problem.task(unknown=[a, b])


class TestPerSpeciesBoundaryConditions:
    def test_condition_kinds_and_counts(self):
        case = CatalyticChannel()
        result = AnalysisContext(case.task).classification
        # a: Dirichlet, Robin (transfer), Robin (surface reaction holds a and b),
        # b: Dirichlet, Neumann, Robin.
        assert kinds(result) == [
            DIRICHLET,
            ROBIN,
            ROBIN,
            DIRICHLET,
            NEUMANN,
            ROBIN,
            INITIAL,
            INITIAL,
        ]
        assert counts(result) == {
            "Gamma_in": (2, 2),
            "Gamma_out": (2, 2),
            "Gamma_cat": (2, 2),
            "a, order 0": (1, 1),
            "b, order 0": (1, 1),
        }
        assert not warnings(result.diagnostics)

    def test_residual_of_a(self):
        # F[v_a] = ∫ ∂ₜa v + ∫ D_a ∇a·∇v + ∫ k a b v
        #   Γ_in:  dropped (a is fixed there)
        #   Γ_out: -∮ D_a ∂ₙa v = +∮ κ a v - ∮ κ a_ext v
        #   Γ_cat: -∮ D_a ∂ₙa v = +∮ k_s a b v
        case = CatalyticChannel()
        weak = weak_form(case.task)
        p_out, p_cat = case.parts["out"], case.parts["cat"]
        expected = Expect(case.geo, weak, case.a).mass(case.a)
        expected.diffusion(case.d_a, case.a).reactions([(-1, case.rate)])
        expected.boundary(1, case.kappa * Restrict(case.a, p_out), p_out)
        expected.boundary(-1, case.kappa * case.a_ext, p_out)
        expected.boundary(1, case.surface, p_cat)
        assert terms_of(weak, case.a) == expected.terms

    def test_residual_of_b_gets_only_its_own_fluxes(self):
        # F[v_b] = ∫ ∂ₜb v + ∫ D_b ∇b·∇v + ∫ k a b v + ∮_{Γ_cat} k_s a b v;
        # Γ_in is essential, Γ_out has zero flux, and a's Robin data stays in F[v_a].
        case = CatalyticChannel()
        weak = weak_form(case.task)
        expected = Expect(case.geo, weak, case.b).mass(case.b)
        expected.diffusion(case.d_b, case.b).reactions([(-1, case.rate)])
        expected.boundary(1, case.surface, case.parts["cat"])
        assert terms_of(weak, case.b) == expected.terms
        assert not weak.diagnostics
        assert {str(c.on) for c in weak.essential} == {"Gamma_in × I"}
        assert len(weak.essential) == 2
        assert weak.linearity is Linearity.NONLINEAR

    def test_missing_condition_for_one_species_on_a_part(self):
        # b has nothing on Γ_cat: 1 condition (a's) for 2 species there, and b's
        # boundary term on Γ_cat is kept raw. a's surface flux must not be used for b.
        case = CatalyticChannel(b_on=("in", "out"))
        result = AnalysisContext(case.task).classification
        assert counts(result)["Gamma_cat"] == (1, 2)
        assert [d.where for d in warnings(result.diagnostics)] == [case.parts["cat"]]
        weak = weak_form(case.task)
        p_cat = case.parts["cat"]
        geo = case.geo
        raw = geo.flux(case.d_b, case.b, p_cat)
        expected = Expect(geo, weak, case.b).mass(case.b)
        expected.diffusion(case.d_b, case.b).reactions([(-1, case.rate)])
        expected.boundary(-1, raw, p_cat)
        assert terms_of(weak, case.b) == expected.terms
        assert [d.where for d in warnings(weak.diagnostics)] == [p_cat]

    def test_fixed_concentration_of_one_species_does_not_fix_the_other(self):
        # b gets nothing on Γ_in, where only a is fixed: b's term there stays.
        case = CatalyticChannel(b_on=("out", "cat"))
        weak = weak_form(case.task)
        p_in = case.parts["in"]
        assert all(t.measure.on != p_in for t in residual_of(weak, case.a).terms)
        on_in = [t for t in residual_of(weak, case.b).terms if t.measure.on == p_in]
        assert len(on_in) == 1
        result = AnalysisContext(case.task).classification
        assert counts(result)["Gamma_in"] == (1, 2)

    def test_counts_are_per_species(self):
        # a gets a Dirichlet and a Neumann condition on ∂Omega, b none: the totals
        # agree (2 of 2) but a has one too many and b one too few.
        geo = geometry()
        a, b = concentration(geo, "a"), concentration(geo, "b")
        d, k = fn("D", None), fn("k", None)
        problem = Problem(
            (
                geo.species_equation(a, d, [(-1, k * a * b)]),
                geo.species_equation(b, d, [(-1, k * a * b)]),
                geo.dirichlet(a, 1),
                geo.zero_flux(d, a),
                geo.initial_value(a),
                geo.initial_value(b),
            ),
            time=geo.t,
        )
        result = AnalysisContext(problem.task(unknown=[a, b])).classification
        assert warnings(result.diagnostics)

    def test_neumann_on_the_space_time_boundary(self):
        # Same as D ∂ₙc = g on ∂Omega, but written on ∂Omega × I as for the wave
        # fixture's Dirichlet data: F = ∫ ∂ₜc v + ∫ D ∇c·∇v - ∮ g v.
        geo = geometry()
        c = concentration(geo, "c")
        d, g = fn("D", None), fn("g", geo.x * geo.t)
        side = Product((geo.boundary, geo.interval))
        problem = Problem(
            (
                geo.species_equation(c, d, []),
                Eq(geo.flux(d, c, side), g).on(side),
                geo.initial_value(c),
            ),
            time=geo.t,
        )
        task = problem.task(unknown=[c])
        assert kinds(AnalysisContext(task).classification) == [NEUMANN, INITIAL]
        weak = weak_form(task)
        expected = Expect(geo, weak, c).mass(c).diffusion(d, c)
        expected.boundary(-1, g, geo.boundary)
        assert terms_of(weak, c) == expected.terms
        assert not weak.diagnostics


# ---------------------------------------------------- immobile (ODE) species


def adsorption(names="cs", s_initial=True, s_dirichlet=False):
    """Mobile c and immobile adsorbed s (named by `names`):
    ∂ₜc - Δc + k c - s = 0,  ∂ₜs - k c + s = 0, zero flux for c."""
    geo = geometry()
    c, s = concentration(geo, names[0]), concentration(geo, names[1])
    k = fn("k", None)
    constraints = [
        Eq(dt(c, geo.t) - lap(c, geo.x) + k * c - s, 0).on(geo.space_time),
        Eq(dt(s, geo.t) - k * c + s, 0).on(geo.space_time),
        geo.zero_flux(None, c),
        geo.initial_value(c),
    ]
    if s_initial:
        constraints.append(geo.initial_value(s))
    if s_dirichlet:
        constraints.append(geo.dirichlet(s, 0))
    problem = Problem(tuple(constraints), time=geo.t)
    return geo, c, s, k, problem.task(unknown=[c, s])


class TestImmobileSpecies:
    def test_classification(self):
        _, c, s, _, task = adsorption()
        result = AnalysisContext(task).classification
        assert [f.value for f in result.equations] == [PdeType.PARABOLIC, PdeType.ODE]
        assert result.pde_types == {PdeType.PARABOLIC}  # one coupled block
        assert result.space_of == {c: FunctionSpace.H1, s: FunctionSpace.L2}
        # Only c needs a boundary condition; both need an initial value.
        assert counts(result) == {
            "∂Omega": (1, 1),
            "c, order 0": (1, 1),
            "s, order 0": (1, 1),
        }
        assert not warnings(result.diagnostics)

    def test_missing_initial_value_of_the_immobile_species(self):
        _, _, _, _, task = adsorption(s_initial=False)
        result = AnalysisContext(task).classification
        assert counts(result)["s, order 0"] == (0, 1)
        assert [d.where for d in warnings(result.diagnostics)] == ["s, order 0"]

    def test_boundary_condition_on_the_immobile_species_is_surplus(self):
        _, _, _, _, task = adsorption(s_dirichlet=True)
        result = AnalysisContext(task).classification
        assert counts(result)["∂Omega"] == (2, 1)
        assert warnings(result.diagnostics)

    @pytest.mark.parametrize(
        "names",
        [
            "cs",
            "ua",  # immobile species sorts first: paired correctly
        ],
    )
    def test_weak_form(self, names):
        # F[v_c] = ∫ ∂ₜc v + ∫ ∇c·∇v + ∫ k c v - ∫ s v   (zero flux: no ds)
        # F[v_s] = ∫ ∂ₜs w - ∫ k c w + ∫ s w             (no derivatives: s ∈ L2)
        geo, c, s, k, task = adsorption(names)
        weak = weak_form(task)
        mobile = Expect(geo, weak, c).mass(c).diffusion(None, c)
        mobile.reactions([(-1, k * c), (+1, s)])
        immobile = Expect(geo, weak, s).mass(s).reactions([(+1, k * c), (-1, s)])
        assert terms_of(weak, c) == mobile.terms
        assert terms_of(weak, s) == immobile.terms
        assert weak.spaces == {c: FunctionSpace.H1, s: FunctionSpace.L2}
        assert not weak.diagnostics


# --------------------------------------------------------- vector of species


class SpeciesVector:
    """c = (c_A, c_B, c_C) as one unknown with dim 3, diagonal diffusion D (3 × 3):

    ∂ₜc - div(D ∇c) = k c_A c_B ν,   ν = (-1, -1, 1) the stoichiometry.
    """

    def __init__(self, boundary="zero_flux", initial=True):
        geo = self.geo = geometry()
        c = self.c = concentration(geo, "c", 3)
        self.d = fn("D", None, (3, 3))
        self.k = fn("k", None)
        self.reaction = (self.k * c[0] * c[1]) * Const((-1.0, -1.0, 1.0))
        flux = dot(self.d, grad(c, geo.x))
        conditions = {
            "zero_flux": Eq(dot(Restrict(flux, geo.boundary), geo.normal), 0),
            "fixed": Eq(Restrict(c, geo.boundary), fn("c_b", geo.x, 3)),
        }
        constraints = [
            Eq(dt(c, geo.t) - div(flux, geo.x) - self.reaction, 0).on(geo.space_time),
            conditions[boundary].on(geo.boundary),
        ]
        if initial:
            constraints.append(geo.initial_value(c, fn("c0", geo.x, 3)))
        self.task = Problem(tuple(constraints), time=geo.t).task(unknown=[c])


class TestSpeciesVector:
    @pytest.mark.parametrize(
        "boundary, kind, essential",
        [("zero_flux", NEUMANN, 0), ("fixed", DIRICHLET, 1)],
    )
    def test_one_residual_with_a_vector_test_function(self, boundary, kind, essential):
        # F[v] = ∫ ∂ₜc·v + ∫ (D ∇c) : ∇v - ∫ k c_A c_B ν·v
        case = SpeciesVector(boundary)
        result = AnalysisContext(case.task).classification
        assert kinds(result) == [kind, INITIAL]
        assert counts(result) == {"∂Omega": (3, 3), "c, order 0": (3, 3)}
        weak = weak_form(case.task)
        (residual,) = weak.residuals
        assert residual.test.variable.dim == 3
        geo = case.geo
        expected = Expect(geo, weak, case.c).mass(case.c)
        flux = dot(case.d, grad(case.c, geo.x))
        expected.add(1, inner(flux, grad(residual.test, geo.x)))
        expected.reactions([(+1, case.reaction)])
        assert terms_of(weak, case.c) == expected.terms
        assert len(weak.essential) == essential
        assert not weak.diagnostics
        assert weak.linearity is Linearity.NONLINEAR

    def test_missing_initial_value_counts_every_component(self):
        case = SpeciesVector(initial=False)
        result = AnalysisContext(case.task).classification
        assert counts(result)["c, order 0"] == (0, 3)
        assert warnings(result.diagnostics)


# ---------------------------------------------------- advection and diffusion


def channel_transport(diffusion=True):
    """∂ₜc + w·∇c - div(D ∇c) + k c = f with a given velocity w(x).

    ∂Omega = Γ_in ∪ Γ_out ∪ Γ_wall; c = c_in on Γ_in, zero diffusive flux elsewhere.
    Without diffusion only the inflow condition is given."""
    geo = geometry()
    c = concentration(geo, "c")
    w, d, k, f = fn("w", geo.x, 2), fn("D", None), fn("k", None), fn("f", geo.x)
    parts = [Part(f"Gamma_{n}", geo.boundary) for n in ("in", "out", "wall")]
    lhs = dt(c, geo.t) + dot(w, grad(c, geo.x)) + k * c
    constraints = [geo.dirichlet(c, fn("c_in", geo.x * geo.t), parts[0])]
    if diffusion:
        lhs = lhs - div(d * grad(c, geo.x), geo.x)
        constraints += [geo.zero_flux(d, c, part) for part in parts[1:]]
    constraints = [Eq(lhs, f).on(geo.space_time), *constraints, geo.initial_value(c)]
    problem = Problem(
        tuple(constraints),
        time=geo.t,
        partitions=(Partition(geo.boundary, tuple(parts)),),
    )
    return geo, (c, w, d, k, f), problem.task(unknown=[c])


class TestAdvectionDiffusionReaction:
    def test_classification(self):
        _, _, task = channel_transport()
        ctx = AnalysisContext(task)
        assert ctx.classification.pde_types == {PdeType.PARABOLIC}
        assert kinds(ctx.classification) == [DIRICHLET, NEUMANN, NEUMANN, INITIAL]
        assert set(counts(ctx.classification).values()) == {(1, 1)}
        assert not ctx.nonlinear

    def test_weak_form(self):
        # F = ∫ ∂ₜc v + ∫ (w·∇c) v + ∫ D ∇c·∇v + ∫ k c v - ∫ f v. The transport term
        # is not integrated by parts; Γ_in is essential, Γ_out and Γ_wall carry no flux.
        geo, (c, w, d, k, f), task = channel_transport()
        weak = weak_form(task)
        expected = Expect(geo, weak, c).mass(c).diffusion(d, c)
        expected.reactions([(-1, dot(w, grad(c, geo.x))), (-1, k * c), (+1, f)])
        assert terms_of(weak, c) == expected.terms
        assert len(weak.essential) == 1
        assert weak.linearity is Linearity.LINEAR
        assert not weak.diagnostics

    def test_without_diffusion_it_is_transport(self):
        # ∂ₜc + w·∇c + k c = f: first order, only inflow data.
        geo, (c, w, _, k, f), task = channel_transport(diffusion=False)
        ctx = AnalysisContext(task)
        assert ctx.classification.pde_types == {PdeType.HYPERBOLIC_TRANSPORT}
        assert any("flow enters" in d.message for d in ctx.classification.diagnostics)
        weak = weak_form(task)
        expected = Expect(geo, weak, c).mass(c)
        expected.reactions([(-1, dot(w, grad(c, geo.x))), (-1, k * c), (+1, f)])
        assert terms_of(weak, c) == expected.terms
        assert all(not t.measure.is_boundary for t in residual_of(weak, c).terms)

    def test_velocity_from_a_stokes_flow(self):
        # -Δu + ∇p = 0, div u = 0 (steady), u = 0 on ∂Omega;
        # ∂ₜc + u·∇c - div(D ∇c) = 0, zero flux. The flow drives c, c does not act back:
        # blocks (u, p) saddle point, then c; u·∇c is a product of unknowns.
        geo = geometry()
        u, p = fn("u", geo.x, 2), fn("p", geo.x)
        c, d = concentration(geo, "c"), fn("D", None)
        problem = Problem(
            (
                Eq(-lap(u, geo.x) + grad(p, geo.x), 0).on(geo.omega),
                Eq(div(u, geo.x), 0).on(geo.omega),
                geo.species_equation(c, d, [(-1, dot(u, grad(c, geo.x)))]),
                geo.dirichlet(u, 0),
                geo.zero_flux(d, c),
                geo.initial_value(c),
            ),
            time=geo.t,
        )
        task = problem.task(unknown=[u, p, c])
        ctx = AnalysisContext(task)
        result = ctx.classification
        assert [f.value for f in result.blocks] == [
            PdeType.SADDLE_POINT,
            PdeType.PARABOLIC,
        ]
        assert block_names(ctx) == [{"u", "p"}, {"c"}]
        assert [s.linearity for s in ctx.splits[:3]] == [
            Linearity.LINEAR,
            Linearity.LINEAR,
            Linearity.NONLINEAR,
        ]
        assert counts(result) == {"∂Omega": (3, 3), "c, order 0": (1, 1)}
        weak = weak_form(task)
        expected = Expect(geo, weak, c).mass(c).diffusion(d, c)
        expected.reactions([(-1, dot(u, grad(c, geo.x)))])
        assert terms_of(weak, c) == expected.terms
        assert weak.spaces == {
            u: FunctionSpace.H1,
            p: FunctionSpace.L2,
            c: FunctionSpace.H1,
        }
        assert not weak.diagnostics


# ------------------------------------------------ cross-diffusion, chemotaxis


def shigesada_kawasaki_teramoto():
    """∂ₜc₁ - Δ((d₁ + a₁₂ c₂) c₁) = 0, ∂ₜc₂ - Δ(d₂ c₂) = 0, zero total flux."""
    geo = geometry()
    c1, c2 = concentration(geo, "c1"), concentration(geo, "c2")
    d1, d2, a12 = fn("d1", None), fn("d2", None), fn("a12", None)
    pressure = {c1: (d1 + a12 * c2) * c1, c2: d2 * c2}
    constraints = [
        Eq(dt(s, geo.t) - lap(q, geo.x), 0).on(geo.space_time)
        for s, q in pressure.items()
    ]
    constraints += [geo.zero_flux(None, q) for q in pressure.values()]
    constraints += [geo.initial_value(s, 1) for s in pressure]
    problem = Problem(tuple(constraints), time=geo.t)
    return geo, pressure, problem.task(unknown=list(pressure))


class TestCrossDiffusion:
    def test_weak_form(self):
        # ∫ -Δq v = ∫ ∇q·∇v - ∮ ∂ₙq v and ∂ₙq = 0 is the zero total flux:
        # F[v₁] = ∫ ∂ₜc₁ v + ∫ ∇((d₁ + a₁₂ c₂) c₁)·∇v,  F[v₂] = ∫ ∂ₜc₂ v + ∫ ∇(d₂ c₂)·∇v
        geo, pressure, task = shigesada_kawasaki_teramoto()
        weak = weak_form(task)
        for s, q in pressure.items():
            expected = Expect(geo, weak, s).mass(s)
            expected.add(1, inner(grad(q, geo.x), grad(weak.tests[s], geo.x)))
            assert terms_of(weak, s) == expected.terms
        assert not weak.diagnostics
        assert weak.linearity is Linearity.NONLINEAR

    def test_classification_and_coupling(self):
        # c₁ depends on c₂, but not the other way: two blocks, c₂ first.
        _, _, task = shigesada_kawasaki_teramoto()
        ctx = AnalysisContext(task)
        assert ctx.classification.pde_types == {PdeType.PARABOLIC}
        assert kinds(ctx.classification) == [NEUMANN, NEUMANN, INITIAL, INITIAL]
        assert block_names(ctx) == [{"c2"}, {"c1"}]
        assert [s.linearity for s in ctx.splits[:2]] == [
            Linearity.NONLINEAR,
            Linearity.LINEAR,
        ]
        assert not warnings(ctx.classification.diagnostics)


def keller_segel(equation, condition):
    """∂ₜρ - div(D ∇ρ - χ ρ ∇c) = 0, ∂ₜc - Δc + c - ρ = 0, zero flux for both.

    `equation` writes the ρ flux as one divergence ("joined") or two ("split");
    `condition` writes the zero total flux as one normal flux or two."""
    geo = geometry()
    rho, c = concentration(geo, "rho"), concentration(geo, "c")
    d, chi = fn("D", None), fn("chi", None)
    diffusive, drift = d * grad(rho, geo.x), chi * rho * grad(c, geo.x)
    if equation == "joined":
        flux_div = div(diffusive - drift, geo.x)
    else:
        flux_div = div(diffusive, geo.x) - div(drift, geo.x)
    n, boundary = geo.normal, geo.boundary
    if condition == "joined":
        no_flux = dot(Restrict(diffusive - drift, boundary), n)
    else:
        no_flux = dot(Restrict(diffusive, boundary), n) - dot(
            Restrict(drift, boundary), n
        )
    problem = Problem(
        (
            Eq(dt(rho, geo.t) - flux_div, 0).on(geo.space_time),
            Eq(dt(c, geo.t) - lap(c, geo.x) + c - rho, 0).on(geo.space_time),
            Eq(no_flux, 0).on(boundary),
            geo.zero_flux(None, c),
            geo.initial_value(rho, 1),
            geo.initial_value(c),
        ),
        time=geo.t,
    )
    return geo, (rho, c, diffusive, drift), problem.task(unknown=[rho, c])


class TestChemotaxis:
    @pytest.mark.parametrize("form", ["joined", "split"])
    def test_weak_form(self, form):
        # F[v_ρ] = ∫ ∂ₜρ v + ∫ D ∇ρ·∇v - ∫ χ ρ ∇c·∇v   (zero total flux: no ds)
        # F[v_c] = ∫ ∂ₜc w + ∫ ∇c·∇w + ∫ c w - ∫ ρ w
        geo, (rho, c, diffusive, drift), task = keller_segel(form, form)
        weak = weak_form(task)
        v = weak.tests[rho]
        expected = Expect(geo, weak, rho).mass(rho)
        expected.add(1, inner(diffusive, grad(v, geo.x)))
        expected.add(-1, inner(drift, grad(v, geo.x)))
        assert terms_of(weak, rho) == expected.terms
        signal = Expect(geo, weak, c).mass(c).diffusion(None, c)
        signal.reactions([(-1, c), (+1, rho)])
        assert terms_of(weak, c) == signal.terms
        assert not weak.diagnostics

    def test_classification(self):
        _, _, task = keller_segel("joined", "joined")
        ctx = AnalysisContext(task)
        assert ctx.classification.pde_types == {PdeType.PARABOLIC}
        assert block_names(ctx) == [{"rho", "c"}]
        assert ctx.splits[0].linearity is Linearity.NONLINEAR  # χ ρ ∇c
        assert ctx.splits[1].linearity is Linearity.LINEAR
        assert kinds(ctx.classification) == [NEUMANN, NEUMANN, INITIAL, INITIAL]

    @pytest.mark.parametrize(
        "equation, condition", [("joined", "split"), ("split", "joined")]
    )
    def test_flux_written_differently_from_the_equation_is_matched(
        self, equation, condition
    ):
        # The equation has one divergence, the condition states the flux as two
        # normal fluxes (or the other way round). As monomials they are the same,
        # so the zero total flux drops the ∮ term, and nothing is kept raw.
        _, (rho, *_), task = keller_segel(equation, condition)
        weak = weak_form(task)
        boundary = [t for t in residual_of(weak, rho).terms if t.measure.is_boundary]
        assert not boundary
        assert not warnings(weak.diagnostics)


# --------------------------------------------- fourth order: Cahn-Hilliard


def test_cahn_hilliard_conditions_follow_the_equation_order():
    # ∂ₜc - Δμ = 0, μ = c³ - c - γ Δc (order 4, m = 2): ∂ₙc = 0 is essential,
    # ∂ₙμ = 0 natural, and two conditions per point are needed.
    # ∫ -Δμ v = -∫ μ Δv + ∮ μ ∂ₙv - ∮ ∂ₙμ v, so
    # F = ∫ ∂ₜc v - ∫ c³ Δv + ∫ c Δv + ∫ γ Δc Δv  (∂ₙμ = 0 drops ∮ ∂ₙμ v, and the
    # essential ∂ₙc = 0 makes ∂ₙv = 0, which drops ∮ μ ∂ₙv).
    geo = geometry()
    c, gamma = concentration(geo, "c"), fn("gamma", None)
    mu = c**3 - c - gamma * lap(c, geo.x)
    problem = Problem(
        (
            Eq(dt(c, geo.t) - lap(mu, geo.x), 0).on(geo.space_time),
            geo.zero_flux(None, c),
            Eq(dot(Restrict(grad(mu, geo.x), geo.boundary), geo.normal), 0).on(
                geo.boundary
            ),
            geo.initial_value(c),
        ),
        time=geo.t,
    )
    task = problem.task(unknown=[c])
    result = AnalysisContext(task).classification
    assert kinds(result) == [DIRICHLET, NEUMANN, INITIAL]
    assert counts(result) == {"∂Omega": (2, 2), "c, order 0": (1, 1)}
    assert result.space_of == {c: FunctionSpace.H2}
    weak = weak_form(task)
    v = weak.tests[c]
    hessian_v = div(grad(v, geo.x), geo.x)
    expected = Expect(geo, weak, c).mass(c)
    expected.add(-1, inner(c**3, hessian_v)).add(1, inner(c, hessian_v))
    expected.add(1, inner(gamma * div(grad(c, geo.x), geo.x), hessian_v))
    assert terms_of(weak, c) == expected.terms
    assert len(weak.essential) == 1
    assert weak.spaces == {c: FunctionSpace.H2}
    assert not warnings(weak.diagnostics)


# ------------------------------------------------------------- conservation


def test_conserved_total_mass_in_a_steady_problem_is_global():
    # -div(D ∇c) = f with zero flux fixes c only up to a constant; ∫ c = M fixes it.
    # F = ∫ D ∇c·∇v - ∫ f v, and ∫ c = M stays next to the form.
    geo = geometry()
    c = fn("c", geo.x)
    d, f, total = fn("D", None), fn("f", geo.x), fn("M", None)
    problem = Problem(
        (
            Eq(-div(d * grad(c, geo.x), geo.x), f).on(geo.omega),
            geo.zero_flux(d, c),
            Eq(integral(c, geo.omega), total).on(None),
        )
    )
    task = problem.task(unknown=[c])
    result = AnalysisContext(task).classification
    assert result.pde_types == {PdeType.ELLIPTIC}
    assert kinds(result) == [NEUMANN, GLOBAL]
    weak = weak_form(task)
    expected = Expect(geo, weak, c).diffusion(d, c).reactions([(+1, f)])
    assert terms_of(weak, c) == expected.terms
    assert len(weak.constraints) == 1
    assert not weak.diagnostics


def test_conserved_total_mass_of_all_species_is_a_global_condition():
    # A + B -> C with zero flux conserves ∫ (a + b + 2c). Stated as a condition it
    # holds at every time and must be kept next to the form, not tested as an equation.
    case = MassAction()
    geo = case.geo
    total = fn("M", None)
    conserved = integral(case.a + case.b + 2 * case.c, geo.omega)
    problem = Problem(
        (*case.problem.constraints, Eq(conserved, total).on(None)), time=geo.t
    )
    task = problem.task(unknown=[case.a, case.b, case.c])
    result = AnalysisContext(task).classification
    assert GLOBAL in kinds(result)
    assert [f.value for f in result.equations] == [PdeType.PARABOLIC] * 3
    weak = weak_form(task)
    assert Severity.ERROR not in severities(weak)
    assert len(weak.constraints) == 4  # three initial values and the total mass


def test_initial_time_derivative_of_a_first_order_species_is_surplus():
    geo = geometry()
    b, d = concentration(geo, "b"), fn("D", None)
    problem = Problem(
        (
            geo.species_equation(b, d, [(-1, fn("k", None) * b)]),
            geo.zero_flux(d, b),
            geo.initial_value(b),
            Eq(Restrict(dt(b, geo.t), geo.initial), 0).on(geo.initial),
        ),
        time=geo.t,
    )
    result = AnalysisContext(problem.task(unknown=[b])).classification
    assert warnings(result.diagnostics)
