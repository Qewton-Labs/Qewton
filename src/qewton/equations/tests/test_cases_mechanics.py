"""Solid mechanics in 2D and 3D: linear elasticity, elastodynamics and plates.

Each case builds a problem, classifies it and compiles its weak form. The expected
weak forms are derived by hand in the comments. With the Cauchy stress

    σ(u) = 2μ ε(u) + λ tr(ε(u)) I,    ε(u) = sym(∇u),

testing -div σ = f with v and integrating by parts gives

    ∫ σ(u) : ∇v dx - ∫ f·v dx - ∮ (σ(u)·n)·v ds = 0.

The integration by parts splits σ at its top-level sums, so ∫ σ : ∇v appears as one
term per summand of σ. The boundary integral is dropped where u is clamped in every
component (v = 0 there), replaced by the data of a traction or spring condition, and
kept as it is (with a warning) otherwise.
"""

from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pytest

from qewton.geometries.discrete.point_cloud import PointCloud
from qewton.config.variables import Variable
from qewton.equations import (
    TimeVariable,
    AnalysisContext,
    Boundary,
    Domain,
    Eq,
    FunctionSpace,
    FunctionSymbol,
    Index,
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
    grad,
    identity,
    inner,
    lap,
    sym,
    tr,
    transpose,
    weak_form,
)
from qewton.equations.analysis import ConditionKind, CountScope, PdeType, BatchMode
from qewton.equations.diagnostics import Severity
from qewton.equations.expr import Linearity

DIRICHLET, NEUMANN, ROBIN, INITIAL = (
    ConditionKind.DIRICHLET,
    ConditionKind.NEUMANN,
    ConditionKind.ROBIN,
    ConditionKind.INITIAL,
)
DIMS = [2, 3]


def scalar(name, inputs=None):
    return FunctionSymbol(Variable(name, dim=1), inputs)


@dataclass
class Body:  # pylint: disable=too-many-public-methods
    """An elastic body Omega in `dim` dimensions, optionally over a time interval I.

    The boundary is split into the parts `names` (or left whole if there are none).
    The unknown displacement u, the load f and the traction data t_N are vectors."""

    dim: int
    transient: bool = False
    names: tuple[str, ...] = ()
    v: FunctionSymbol | None = field(default=None, init=False)

    @cached_property
    def x(self):
        return Variable("x", dim=self.dim)

    @cached_property
    def t(self):
        return TimeVariable() if self.transient else None

    @property
    def inputs(self):
        return self.x * self.t if self.transient else self.x

    @property
    def omega(self):
        return Domain("Omega", ambient=self.x)

    @property
    def boundary(self):
        return Boundary(self.omega)

    @property
    def n(self):
        return Normal(self.boundary)

    @property
    def parts(self):
        return tuple(Part(name, self.boundary) for name in self.names)

    def part(self, name):
        return Part(name, self.boundary)

    def vector(self, name, inputs="default"):
        inputs = self.inputs if inputs == "default" else inputs
        return FunctionSymbol(Variable(name, dim=self.dim), inputs)

    @cached_property
    def u(self):
        return self.vector("u")

    @cached_property
    def f(self):
        return self.vector("f")

    @cached_property
    def traction(self):
        return self.vector("t_N")

    @cached_property
    def mu(self):
        return scalar("mu")

    @cached_property
    def lam(self):
        return scalar("lam")

    @property
    def strain(self):
        return sym(grad(self.u, self.x))

    def stress_terms(self, mu=None, lam=None):
        """The summands of σ: 2μ ε and λ tr(ε) I."""
        mu = self.mu if mu is None else mu
        lam = self.lam if lam is None else lam
        eps = self.strain
        return 2 * mu * eps, lam * tr(eps) * identity(self.dim)

    @property
    def stress(self):
        first, second = self.stress_terms()
        return first + second

    def where(self, spatial):
        """`spatial` in space, times I for a transient body."""
        if self.transient:
            return Product((spatial, Domain("I", ambient=self.t)))
        return spatial

    @property
    def initial(self):
        return Product((self.omega, Slice(self.t, 0.0)))

    def clamp(self, spatial, value=0):
        on = self.where(spatial)
        return Eq(Restrict(self.u, on), value).on(on)

    def traction_condition(self, spatial, data=None, stress=None):
        """σ·n = data on `spatial`."""
        on = self.where(spatial)
        stress = self.stress if stress is None else stress
        data = self.traction if data is None else data
        return Eq(dot(Restrict(stress, on), self.n), data).on(on)

    def balance(self, stress=None, mass=None):
        """[mass] - div σ = f on Omega (times I); mass is ρ ∂ₜₜu for dynamics."""
        stress = self.stress if stress is None else stress
        lhs = -div(stress, self.x)
        if mass is not None:
            lhs = mass + lhs
        return Eq(lhs, self.f).on(self.where(self.omega))

    def analyse(self, problem, **roles):
        """Classify and compile `problem` for u; remember the test function v."""
        classification, weak = analyse(problem, self.u, **roles)
        self.v = weak.tests[self.u]
        return classification, weak

    def problem(self, *constraints, **kwargs):
        if self.parts:
            kwargs.setdefault("partitions", (Partition(self.boundary, self.parts),))
        return Problem(constraints, **kwargs)

    # Expected weak-form terms -------------------------------------------------------

    def bulk_terms(self, stress_terms=None):
        """+ ∫ σ_i : ∇v dx for each summand σ_i of σ, and - ∫ f·v dx."""
        stress_terms = self.stress_terms() if stress_terms is None else stress_terms
        found = [(1, inner(s, grad(self.v, self.x)), self.omega) for s in stress_terms]
        return found + [(-1, inner(self.f, self.v), self.omega)]

    def raw_traction(self, region, stress=None):
        """- ∮ (σ|·n)·v ds on `region`: the boundary integral kept as it is."""
        stress = self.stress if stress is None else stress
        flux = dot(Restrict(stress, region), self.n)
        return (-1, inner(flux, self.v), region)


def residual(weak, test="v_u"):
    (found,) = [r for r in weak.residuals if r.test.variable.name == test]
    return found


def form(weak, test="v_u"):
    """The terms of a residual as (sign, integrand, set) with their multiplicity."""
    terms = residual(weak, test).terms
    return Counter((t.sign, t.integrand, t.measure.on) for t in terms)


def warnings(diagnostics):
    return [str(d) for d in diagnostics if d.severity is Severity.WARNING]


def analyse(problem, unknown, **roles):
    """The classification and the weak form of `problem` with `unknown` unknown."""
    task = problem.task(unknown=[unknown], **roles)
    return AnalysisContext(task).classification, weak_form(task)


def kinds(classification):
    return [fact.value for fact in classification.conditions]


def counts(classification):
    return {str(fact.subject): fact.value for fact in classification.counts}


def own_warnings(classification):
    """Classification warnings, without the ones about data that has no value."""
    return [w for w in warnings(classification.diagnostics) if "neither" not in w]


# Statics: clamped, traction, mixed, spring, roller, free -------------------------


@pytest.mark.parametrize("dim", DIMS)
class TestClampedBody:
    """-div σ = f, u = g on the whole boundary."""

    def build(self, dim, data):
        body = Body(dim)
        value = body.vector("g", body.x) if data else 0
        problem = body.problem(body.balance(), body.clamp(body.boundary, value))
        return body, *body.analyse(problem)

    def test_is_elliptic_in_vector_h1(self, dim):
        body, classification, _ = self.build(dim, data=False)
        assert classification.pde_types == {PdeType.ELLIPTIC}
        assert kinds(classification) == [DIRICHLET]
        assert counts(classification) == {str(body.boundary): (dim, dim)}
        assert list(classification.space_of.values()) == [FunctionSpace.H1]
        assert not own_warnings(classification)

    @pytest.mark.parametrize("data", [False, True], ids=["zero", "given"])
    def test_weak_form_has_no_boundary_term(self, dim, data):
        # v = 0 on ∂Ω kills ∮ (σn)·v whatever g is:
        # ∫ 2μ ε(u):∇v + ∫ λ tr(ε(u)) I:∇v - ∫ f·v = 0.
        body, _, weak = self.build(dim, data)
        assert form(weak) == Counter(body.bulk_terms())
        assert len(weak.essential) == 1
        assert not weak.constraints
        assert not weak.diagnostics
        assert weak.linearity is Linearity.LINEAR

    def test_test_function_is_a_vector_in_vector_h1(self, dim):
        body, _, weak = self.build(dim, data=False)
        (u,) = weak.unknowns
        v = weak.tests[u]
        assert (v.variable.name, v.variable.dim, v.inputs) == ("v_u", dim, body.x)
        assert weak.spaces == {u: FunctionSpace.H1}

    def test_clamp_written_per_component(self, dim):
        # u_i = 0 for every i fixes all components: the boundary term goes as well.
        body = Body(dim)
        boundary = body.boundary
        clamps = [
            Eq(Index(Restrict(body.u, boundary), i), 0).on(boundary) for i in range(dim)
        ]
        problem = body.problem(body.balance(), *clamps)
        classification, weak = body.analyse(problem)
        assert kinds(classification) == [DIRICHLET] * dim
        assert counts(classification) == {str(boundary): (dim, dim)}
        assert form(weak) == Counter(body.bulk_terms())
        assert len(weak.essential) == dim
        assert not weak.diagnostics


@pytest.mark.parametrize("dim", DIMS)
class TestClampedAndTraction:
    """u = 0 on Gamma_D, σ·n = t_N on Gamma_N."""

    def build(self, dim, condition=None):
        """`condition(body, gamma_n)` builds the condition on Gamma_N."""
        body = Body(dim, names=("Gamma_D", "Gamma_N"))
        gamma_d, gamma_n = body.parts
        if condition is None:
            built = body.traction_condition(gamma_n)
        else:
            built = condition(body, gamma_n).on(gamma_n)
        problem = body.problem(body.balance(), body.clamp(gamma_d), built)
        return body, *body.analyse(problem)

    def test_kinds_and_counts_per_part(self, dim):
        _, classification, _ = self.build(dim)
        assert kinds(classification) == [DIRICHLET, NEUMANN]
        assert counts(classification) == {"Gamma_D": (dim, dim), "Gamma_N": (dim, dim)}
        assert not own_warnings(classification)

    def test_traction_is_substituted(self, dim):
        # -∮_{Γ_N} (σn)·v = -∮_{Γ_N} t_N·v; Γ_D drops out since v = 0 there.
        body, _, weak = self.build(dim)
        gamma_n = body.part("Gamma_N")
        expected = body.bulk_terms() + [(-1, inner(body.traction, body.v), gamma_n)]
        assert form(weak) == Counter(expected)
        assert [str(c.on) for c in weak.essential] == ["Gamma_D"]
        assert not weak.diagnostics

    def test_traction_data_on_the_left(self, dim):
        # t_N = σn is the same condition: still -∮ t_N·v.
        def flipped(body, gamma_n):
            return Eq(body.traction, dot(Restrict(body.stress, gamma_n), body.n))

        body, _, weak = self.build(dim, flipped)
        gamma_n = body.part("Gamma_N")
        expected = body.bulk_terms() + [(-1, inner(body.traction, body.v), gamma_n)]
        assert form(weak) == Counter(expected)
        assert not weak.diagnostics

    def test_traction_free_adds_nothing(self, dim):
        # σn = 0: the boundary integral is zero.
        def free(body, gamma_n):
            return Eq(dot(Restrict(body.stress, gamma_n), body.n), 0)

        body, _, weak = self.build(dim, free)
        assert form(weak) == Counter(body.bulk_terms())
        assert not weak.diagnostics

    def test_traction_written_as_n_dot_sigma_is_kept_raw(self, dim):
        # n·σ equals σ·n only because σ is symmetric, which the compiler does not
        # know; it keeps the raw boundary integral and warns.
        def transposed(body, gamma_n):
            return Eq(dot(body.n, Restrict(body.stress, gamma_n)), body.traction)

        body, classification, weak = self.build(dim, transposed)
        gamma_n = body.part("Gamma_N")
        assert kinds(classification) == [DIRICHLET, NEUMANN]
        assert form(weak) == Counter(body.bulk_terms() + [body.raw_traction(gamma_n)])
        assert any("Gamma_N" in w for w in warnings(weak.diagnostics))


def test_three_parts_clamped_loaded_and_free():
    # Γ_D clamped, Γ_N loaded, Γ_F has no condition at all (a free edge left implicit):
    # the count for Γ_F is short and its boundary integral is kept with a warning.
    body = Body(2, names=("Gamma_D", "Gamma_N", "Gamma_F"))
    gamma_d, gamma_n, gamma_f = body.parts
    problem = body.problem(
        body.balance(), body.clamp(gamma_d), body.traction_condition(gamma_n)
    )
    classification, weak = body.analyse(problem)
    assert counts(classification) == {
        "Gamma_D": (2, 2),
        "Gamma_N": (2, 2),
        "Gamma_F": (0, 2),
    }
    assert any("Gamma_F" in w for w in own_warnings(classification))
    expected = body.bulk_terms() + [
        (-1, inner(body.traction, body.v), gamma_n),
        body.raw_traction(gamma_f),
    ]
    assert form(weak) == Counter(expected)
    assert [w for w in warnings(weak.diagnostics) if "Gamma_F" in w]
    assert "there is no condition on it" in " ".join(warnings(weak.diagnostics))


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("varying_k", [False, True], ids=["k", "k(x)"])
def test_spring_support_is_robin(dim, varying_k):
    # σn + k u = 0 on ∂Ω: σn = -k u, so -∮ (σn)·v = +∮ k u·v.
    body = Body(dim)
    k = scalar("k", body.x if varying_k else None)
    boundary = body.boundary
    stress = dot(Restrict(body.stress, boundary), body.n)
    spring = Eq(stress + k * Restrict(body.u, boundary), 0)
    problem = body.problem(body.balance(), spring.on(boundary))
    classification, weak = body.analyse(problem)
    assert kinds(classification) == [ROBIN]
    assert counts(classification) == {str(boundary): (dim, dim)}
    expected = body.bulk_terms() + [
        (1, inner(k * Restrict(body.u, boundary), body.v), boundary)
    ]
    assert form(weak) == Counter(expected)
    assert not weak.essential
    assert not weak.diagnostics


@pytest.mark.parametrize("dim", DIMS)
class TestRoller:
    """u·n = 0 alone: only the normal component is fixed."""

    def build(self, dim):
        body = Body(dim)
        boundary = body.boundary
        roller = Eq(dot(Restrict(body.u, boundary), body.n), 0).on(boundary)
        problem = body.problem(body.balance(), roller)
        return body, *body.analyse(problem)

    def test_partial_essential_condition_is_counted_once(self, dim):
        body, classification, _ = self.build(dim)
        assert kinds(classification) == [DIRICHLET]
        # The tangential conditions are missing: 1 of dim given.
        assert counts(classification) == {str(body.boundary): (1, dim)}
        assert any("1 given" in w for w in own_warnings(classification))

    def test_boundary_term_is_not_dropped_silently(self, dim):
        # v·n = 0 does not make v vanish: -∮ (σn)·v stays, with a warning.
        body, _, weak = self.build(dim)
        expected = body.bulk_terms() + [body.raw_traction(body.boundary)]
        assert form(weak) == Counter(expected)
        assert len(weak.essential) == 1
        assert warnings(weak.diagnostics)


def test_symmetry_plane_fixes_one_component():
    # u_1 = 0 on Γ_D (a symmetry plane), σn = 0 on Γ_N. Only one component is fixed
    # on Γ_D, so ∮_{Γ_D} (σn)·v stays (with a warning); Γ_N adds nothing.
    body = Body(2, names=("Gamma_D", "Gamma_N"))
    gamma_d, gamma_n = body.parts
    problem = body.problem(
        body.balance(),
        Eq(Index(Restrict(body.u, gamma_d), 0), 0).on(gamma_d),
        body.traction_condition(gamma_n, data=0),
    )
    classification, weak = body.analyse(problem)
    assert kinds(classification) == [DIRICHLET, NEUMANN]
    assert counts(classification) == {"Gamma_D": (1, 2), "Gamma_N": (2, 2)}
    assert form(weak) == Counter(body.bulk_terms() + [body.raw_traction(gamma_d)])
    assert [w for w in warnings(weak.diagnostics) if "Gamma_D" in w]


@pytest.mark.parametrize("dim", DIMS)
def test_free_body_keeps_the_boundary_integral(dim):
    # No condition at all: the classification warns, and the weak form keeps
    # -∮ (σn)·v as it is instead of assuming σn = 0.
    body = Body(dim)
    classification, weak = body.analyse(body.problem(body.balance()))
    assert not kinds(classification)
    assert any("No boundary conditions" in w for w in own_warnings(classification))
    assert form(weak) == Counter(body.bulk_terms() + [body.raw_traction(body.boundary)])
    assert any("there is no condition" in w for w in warnings(weak.diagnostics))


# The Navier–Lamé form -μΔu - (λ+μ)∇(div u) = f ------------------------------------


def navier_lame(body):
    mu, lam, u, x = body.mu, body.lam, body.u, body.x
    return Eq(-(mu * lap(u, x) + (lam + mu) * grad(div(u, x), x)), body.f)


def navier_lame_bulk(body):
    # ∫ -μΔu·v = +∫ μ ∇u:∇v - ∮ μ ∂ₙu·v, and
    # ∫ -(λ+μ)∇(div u)·v = +∫ (λ+μ) div u div v - ∮ (λ+μ) div u (n·v).
    # The constant factors are carried by the test function.
    u, v, x, mu, lam = body.u, body.v, body.x, body.mu, body.lam
    return [
        (1, inner(grad(u, x), mu * grad(v, x)), body.omega),
        (1, inner(div(u, x), (lam + mu) * div(v, x)), body.omega),
        (-1, inner(body.f, v), body.omega),
    ]


@pytest.mark.parametrize("dim", DIMS)
def test_navier_lame_clamped(dim):
    body = Body(dim)
    problem = body.problem(navier_lame(body).on(body.omega), body.clamp(body.boundary))
    classification, weak = body.analyse(problem)
    assert classification.pde_types == {PdeType.ELLIPTIC}
    assert counts(classification) == {str(body.boundary): (dim, dim)}
    assert form(weak) == Counter(navier_lame_bulk(body))
    assert not weak.diagnostics


def test_navier_lame_pseudo_traction_is_substituted():
    # The natural condition of the Navier–Lamé form: μ ∂ₙu + (λ+μ)(div u) n = t_N.
    # Its boundary integral is -∮ [μ ∂ₙu + (λ+μ)(div u) n]·v = -∮ t_N·v.
    body = Body(2, names=("Gamma_D", "Gamma_N"))
    gamma_d, gamma_n = body.parts
    mu, lam, u, x, n = body.mu, body.lam, body.u, body.x, body.n
    pseudo = (
        mu * dot(Restrict(grad(u, x), gamma_n), n)
        + (lam + mu) * Restrict(div(u, x), gamma_n) * n
    )
    problem = body.problem(
        navier_lame(body).on(body.omega),
        body.clamp(gamma_d),
        Eq(pseudo, body.traction).on(gamma_n),
    )
    classification, weak = body.analyse(problem)
    assert kinds(classification) == [DIRICHLET, NEUMANN]
    assert not weak.diagnostics
    expected = navier_lame_bulk(body) + [(-1, inner(body.traction, body.v), gamma_n)]
    assert form(weak) == Counter(expected)


# Coefficients: heterogeneous, thermal, nonlinear, batched ------------------------


def engineering(body):
    """E(x), ν and the Lamé parameters μ = E / (2(1+ν)), λ = E ν / ((1+ν)(1-2ν))."""
    young, poisson = scalar("E", body.x), scalar("nu")
    mu = young / (2 * (1 + poisson))
    lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    return young, poisson, body.stress_terms(mu, lam)


@pytest.mark.parametrize("dim", DIMS)
def test_heterogeneous_young_modulus(dim):
    # μ(x) = E(x) / (2(1+ν)), λ(x) = E(x) ν / ((1+ν)(1-2ν)); the form is unchanged:
    # ∫ 2μ(x) ε:∇v + ∫ λ(x) tr ε I:∇v - ∫ f·v, still linear.
    body = Body(dim)
    _, _, stress_terms = engineering(body)
    stress = stress_terms[0] + stress_terms[1]
    problem = body.problem(body.balance(stress), body.clamp(body.boundary))
    classification, weak = body.analyse(problem)
    assert classification.pde_types == {PdeType.ELLIPTIC}
    assert form(weak) == Counter(body.bulk_terms(stress_terms))
    assert weak.linearity is Linearity.LINEAR
    assert not weak.diagnostics


@pytest.mark.parametrize("dim", DIMS)
def test_thermal_strain_is_a_load(dim):
    # σ = 2μ ε + λ tr(ε) I - (3λ+2μ) α T I with a given temperature T(x).
    # ∫ σ:∇v = ∫ 2μ ε:∇v + ∫ λ tr ε I:∇v - ∫ (3λ+2μ) α T I:∇v; the last term has no
    # unknown, so it is part of the load. The traction condition states the whole
    # σn (thermal part included), so it is still -∮ t_N·v.
    body = Body(dim, names=("Gamma_D", "Gamma_N"))
    gamma_d, gamma_n = body.parts
    alpha, temperature = scalar("alpha"), scalar("T", body.x)
    thermal = (3 * body.lam + 2 * body.mu) * alpha * temperature * identity(dim)
    stress = body.stress - thermal
    problem = body.problem(
        body.balance(stress),
        body.clamp(gamma_d),
        body.traction_condition(gamma_n, stress=stress),
    )
    classification, weak = body.analyse(problem)
    assert classification.pde_types == {PdeType.ELLIPTIC}
    thermal_term = (-1, inner(thermal, grad(body.v, body.x)), body.omega)
    expected = body.bulk_terms() + [
        thermal_term,
        (-1, inner(body.traction, body.v), gamma_n),
    ]
    assert form(weak) == Counter(expected)
    sources = [t.integrand for t in weak.source_terms(residual(weak))]
    assert thermal_term[1] in sources
    assert weak.linearity is Linearity.LINEAR
    assert not weak.diagnostics


@pytest.mark.parametrize("dim", DIMS)
def test_strain_stiffening_material_is_nonlinear(dim):
    # σ = (1 + ε:ε) ε: still a divergence form, ∫ (1 + ε:ε) ε : ∇v - ∫ f·v.
    body = Body(dim)
    eps = body.strain
    stress = (1 + inner(eps, eps)) * eps
    problem = body.problem(body.balance(stress), body.clamp(body.boundary))
    classification, weak = body.analyse(problem)
    assert classification.pde_types == {PdeType.ELLIPTIC}
    assert form(weak) == Counter(body.bulk_terms([stress]))
    assert weak.linearity is Linearity.NONLINEAR
    assert not weak.diagnostics


def test_saint_venant_kirchhoff_with_free_traction():
    # F = I + ∇u, E = (FᵀF - I)/2, S = λ tr(E) I + 2μ E, P = F S; -div P = f.
    # P n = 0 on Γ_N: ∫ P:∇v - ∫ f·v = 0, nonlinear.
    body = Body(2, names=("Gamma_D", "Gamma_N"))
    gamma_d, gamma_n = body.parts
    deformation = identity(2) + grad(body.u, body.x)
    green = 0.5 * (dot(transpose(deformation), deformation) - identity(2))
    second = body.lam * tr(green) * identity(2) + 2 * body.mu * green
    first = dot(deformation, second)
    problem = body.problem(
        body.balance(first),
        body.clamp(gamma_d),
        body.traction_condition(gamma_n, data=0, stress=first),
    )
    classification, weak = body.analyse(problem)
    assert kinds(classification) == [DIRICHLET, NEUMANN]
    assert form(weak) == Counter(body.bulk_terms([first]))
    assert weak.linearity is Linearity.NONLINEAR
    assert not weak.diagnostics


@pytest.mark.parametrize("dim", DIMS)
def test_lame_parameters_as_a_batch(dim):
    # Constant μ and λ enter the operator linearly: affine batch axes reaching u.
    # The weak form does not change.
    body = Body(dim)
    problem = body.problem(body.balance(), body.clamp(body.boundary))
    roles = {
        "varying": {body.mu: np.ones(4), body.lam: np.ones(4)},
        "fixed": {
            body.f: 1.0,
            body.omega: PointCloud(
                body.omega.ambient, np.random.rand(4, body.omega.ambient.dim)
            ),
        },
    }
    task = problem.task(unknown=[body.u], **roles)
    batching = AnalysisContext(task).batching
    modes = {entry.owner.variable.name: entry for entry in batching.entries}
    assert set(modes) == {"mu", "lam"}
    for entry in modes.values():
        assert entry.mode is BatchMode.OPERATOR_AFFINE
        assert entry.reaches == (body.u,)
        assert entry.constraint_indices == (0,)
    weak = weak_form(task)
    body.v = weak.tests[body.u]
    assert form(weak) == Counter(body.bulk_terms())


@pytest.mark.parametrize(
    "varying, mode",
    [
        # ν enters through ν / ((1+ν)(1-2ν)): not affine.
        ("nu", BatchMode.OPERATOR_NONLINEAR),
        # E(x) is differentiated by div; the batching counts that as not separable
        # (by its documented rule), although the bilinear form is linear in E.
        ("E", BatchMode.OPERATOR_NONLINEAR),
    ],
)
def test_engineering_constants_as_a_batch(varying, mode):
    body = Body(2)
    young, poisson, (first, second) = engineering(body)
    problem = body.problem(body.balance(first + second), body.clamp(body.boundary))
    samples = {"nu": (poisson, np.ones(3)), "E": (young, np.ones((3, 5)))}
    symbol, value = samples[varying]
    other = young if varying == "nu" else poisson
    other_value = np.ones(5) if varying == "nu" else 0.3
    task = problem.task(
        unknown=[body.u],
        varying={symbol: value},
        fixed={
            other: other_value,
            body.f: 1.0,
            body.omega: PointCloud(
                body.omega.ambient, np.random.rand(4, body.omega.ambient.dim)
            ),
        },
    )
    (entry,) = AnalysisContext(task).batching.entries
    assert entry.owner == symbol
    assert entry.mode is mode
    assert entry.reaches == (body.u,)


# Elastodynamics ---------------------------------------------------------------------


def dynamic_body(dim, names=()):
    return Body(dim, transient=True, names=names)


def inertia(body, rho):
    return rho * dt(dt(body.u, body.t), body.t)


def initial(body, order, name):
    """∂ₜ^order u = name at t = 0."""
    value = body.u
    for _ in range(order):
        value = dt(value, body.t)
    return Eq(Restrict(value, body.initial), body.vector(name, body.x)).on(body.initial)


def clamped_dynamics(dim, initial_orders, rho=None):
    body = dynamic_body(dim)
    rho = scalar("rho", body.x) if rho is None else rho
    data = [initial(body, order, f"u{i}") for i, order in enumerate(initial_orders)]
    problem = body.problem(
        body.balance(mass=inertia(body, rho)), body.clamp(body.boundary), *data
    )
    return body, rho, *body.analyse(problem)


@pytest.mark.parametrize("dim", DIMS)
class TestElastodynamics:
    """ρ ∂ₜₜu - div σ = f, u = 0 on ∂Ω × I, u and ∂ₜu at t = 0."""

    def test_is_hyperbolic_and_needs_two_initial_conditions(self, dim):
        body, _, classification, _ = clamped_dynamics(dim, (0, 1))
        assert classification.pde_types == {PdeType.HYPERBOLIC_WAVE}
        assert kinds(classification) == [DIRICHLET, INITIAL, INITIAL]
        assert counts(classification) == {
            str(body.boundary): (dim, dim),
            "u, order 0": (dim, dim),
            "u, order 1": (dim, dim),
        }
        assert list(classification.space_of.values()) == [FunctionSpace.H1]
        assert not own_warnings(classification)

    def test_weak_form_in_space(self, dim):
        # ∫ ρ ∂ₜₜu·v + ∫ σ:∇v - ∫ f·v = 0; v depends on x only, the initial data stay.
        body, rho, _, weak = clamped_dynamics(dim, (0, 1))
        expected = [(1, inner(inertia(body, rho), body.v), body.omega)]
        assert form(weak) == Counter(expected + body.bulk_terms())
        assert len(weak.essential) == 1
        assert len(weak.constraints) == 2
        assert weak.time == body.t
        assert not weak.diagnostics

    def test_missing_velocity_warns(self, dim):
        _, _, classification, weak = clamped_dynamics(dim, (0,))
        assert counts(classification)["u, order 1"] == (0, dim)
        assert any("u, order 1" in w for w in own_warnings(classification))
        assert len(weak.constraints) == 1

    def test_twice_the_displacement_warns(self, dim):
        _, _, classification, _ = clamped_dynamics(dim, (0, 0, 1))
        assert counts(classification)["u, order 0"] == (2 * dim, dim)
        assert any("u, order 0" in w for w in own_warnings(classification))


def test_initial_acceleration_is_surplus():
    _, _, classification, _ = clamped_dynamics(2, (0, 1, 2))
    assert own_warnings(classification)


@pytest.mark.parametrize("dim", DIMS)
def test_density_and_stiffness_depending_on_space_and_time(dim):
    # ρ(x) and μ(x, t): the form keeps them inside the integrals, unchanged.
    body = dynamic_body(dim)
    rho = scalar("rho", body.x)
    mu = scalar("mu", body.x * body.t)
    stress_terms = body.stress_terms(mu=mu)
    problem = body.problem(
        body.balance(stress_terms[0] + stress_terms[1], inertia(body, rho)),
        body.clamp(body.boundary),
        initial(body, 0, "u0"),
        initial(body, 1, "u1"),
    )
    classification, weak = body.analyse(problem)
    assert classification.pde_types == {PdeType.HYPERBOLIC_WAVE}
    expected = [(1, inner(inertia(body, rho), body.v), body.omega)]
    assert form(weak) == Counter(expected + body.bulk_terms(stress_terms))
    assert not weak.diagnostics


def test_kelvin_voigt_damping():
    # σ = 2μ ε(u) + η ε(∂ₜu): ∫ ∂ₜₜu·v + ∫ 2μ ε(u):∇v + ∫ η ε(∂ₜu):∇v - ∫ f·v.
    body = dynamic_body(2)
    eta = scalar("eta")
    viscous = eta * sym(grad(dt(body.u, body.t), body.x))
    elastic = 2 * body.mu * body.strain
    problem = body.problem(
        body.balance(elastic + viscous, dt(dt(body.u, body.t), body.t)),
        body.clamp(body.boundary),
        initial(body, 0, "u0"),
        initial(body, 1, "u1"),
    )
    classification, weak = body.analyse(problem)
    assert not own_warnings(classification)
    expected = [(1, inner(dt(dt(body.u, body.t), body.t), body.v), body.omega)]
    assert form(weak) == Counter(expected + body.bulk_terms([elastic, viscous]))
    assert not weak.diagnostics


def test_quasi_static_loading_in_time_is_elliptic():
    # -div σ = f(x, t) without inertia: elliptic at each time, no initial data needed.
    body = dynamic_body(2)
    problem = body.problem(body.balance(), body.clamp(body.boundary))
    classification, weak = body.analyse(problem)
    assert classification.pde_types == {PdeType.ELLIPTIC}
    assert not [f for f in classification.counts if f.scope is CountScope.INITIAL]
    assert form(weak) == Counter(body.bulk_terms())


def _dynamics_with(body, condition):
    return body.problem(
        body.balance(mass=dt(dt(body.u, body.t), body.t)),
        *condition,
        initial(body, 0, "u0"),
        initial(body, 1, "u1"),
    )


def test_dynamic_traction_on_a_side_is_substituted():
    # -∮_{Γ_N} (σn)·v = -∮_{Γ_N} t_N(x, t)·v.
    body = dynamic_body(2, names=("Gamma_D", "Gamma_N"))
    gamma_d, gamma_n = body.parts
    problem = _dynamics_with(
        body, (body.clamp(gamma_d), body.traction_condition(gamma_n))
    )
    classification, weak = body.analyse(problem)
    assert kinds(classification) == [DIRICHLET, NEUMANN, INITIAL, INITIAL]
    expected = [(1, inner(dt(dt(body.u, body.t), body.t), body.v), body.omega)]
    expected += body.bulk_terms() + [(-1, inner(body.traction, body.v), gamma_n)]
    assert not weak.diagnostics
    assert form(weak) == Counter(expected)


def test_dynamic_spring_support_is_substituted():
    # σn + k u = 0 on ∂Ω × I: +∮ k u·v.
    body = dynamic_body(2)
    side = body.where(body.boundary)
    k = scalar("k")
    spring = Eq(dot(Restrict(body.stress, side), body.n) + k * Restrict(body.u, side), 0)
    problem = _dynamics_with(body, (spring.on(side),))
    classification, weak = body.analyse(problem)
    assert kinds(classification) == [ROBIN, INITIAL, INITIAL]
    expected = [(1, inner(dt(dt(body.u, body.t), body.t), body.v), body.omega)]
    expected += body.bulk_terms()
    expected += [(1, inner(k * Restrict(body.u, side), body.v), body.boundary)]
    assert not weak.diagnostics
    assert len(residual(weak).terms) == len(expected)


# Kirchhoff plate: D Δ²w = q -----------------------------------------------------------


def plate(*conditions):
    """D Δ²w = q on Omega with the given boundary conditions built from (w, ∂Ω, n)."""
    x = Variable("x", dim=2)
    omega = Domain("Omega", ambient=x)
    boundary = Boundary(omega)
    w, q, rigidity = scalar("w", x), scalar("q", x), scalar("D")
    built = [c(w, x, boundary, Normal(boundary)) for c in conditions]
    problem = Problem((Eq(rigidity * lap(lap(w, x), x), q).on(omega), *built))
    classification, weak = analyse(problem, w)
    v = weak.tests[w]
    # ∫ Δ²w v = ∫ Δw Δv + ∮ ∂ₙΔw v - ∮ Δw ∂ₙv; D stays on the test function.
    bulk = [
        (1, inner(div(grad(w, x), x), rigidity * div(grad(v, x), x)), omega),
        (-1, inner(q, v), omega),
    ]
    return classification, weak, bulk


def deflection(w, _x, boundary, _n):
    return Eq(Restrict(w, boundary), 0).on(boundary)


def slope(w, x, boundary, n):
    return Eq(dot(Restrict(grad(w, x), boundary), n), 0).on(boundary)


def moment(w, x, boundary, _n):
    return Eq(Restrict(lap(w, x), boundary), 0).on(boundary)


@pytest.mark.parametrize(
    "second, kind",
    [(slope, DIRICHLET), (moment, NEUMANN)],
    ids=["clamped", "simply_supported"],
)
def test_plate_edges(second, kind):
    # Clamped: w = ∂ₙw = 0 make v and ∂ₙv vanish. Simply supported: w = 0 kills
    # ∮ ∂ₙΔw v and Δw = 0 the other boundary integral. Either way only the bulk is
    # left, in H2.
    classification, weak, bulk = plate(deflection, second)
    assert kinds(classification) == [DIRICHLET, kind]
    assert [f.value for f in classification.counts] == [(2, 2)]
    assert not own_warnings(classification)
    assert form(weak, "v_w") == Counter(bulk)
    assert list(weak.spaces.values()) == [FunctionSpace.H2]
    assert len(weak.essential) == (2 if kind is DIRICHLET else 1)
    assert not weak.diagnostics


def test_plate_with_only_the_deflection_fixed():
    # w = 0 alone: one of two conditions; ∮ Δw ∂ₙv is neither dropped nor stated.
    classification, weak, bulk = plate(deflection)
    assert [f.value for f in classification.counts] == [(1, 2)]
    assert own_warnings(classification)
    terms = form(weak, "v_w")
    assert sum(terms.values()) == len(bulk) + 1
    assert all(terms[b] == 1 for b in bulk)
    assert warnings(weak.diagnostics)
