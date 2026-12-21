"""The test catalog: complete tasks of common kinds, each with what its analyses
find.

Every case builds its task from the public API: on the unit square of `meshes` with
its marked sides and cells, a grid of times, and arrays where data is given as
values.
"""

# pylint: disable=invalid-name  # names mirror the notation: Omega, I, Gamma
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pytest

from qewton.config.axes import BatchAxes
from qewton.config.variables import TimeVariable, Variable
from qewton.geometries import GridGeometry, Interval
from qewton.problems.equations import (
    ArrayData,
    BatchKind,
    Boundary,
    Complementary,
    Direction,
    Domain,
    DomainData,
    Eq,
    FunctionSymbol,
    Interface,
    Jump,
    Nonlinearity,
    Normal,
    PdeType,
    Periodic,
    Problem,
    Shift,
    Slice,
    Task,
    boundary_parts,
    d,
    div,
    domain,
    dot,
    grad,
    lap,
    subdomains,
)
from qewton.problems.equations.tests.meshes import unit_square

x, s = Variable("x", dim=2), Variable("s", dim=1)
t = TimeVariable()
Omega = domain(unit_square(x, name="Omega"))
I = domain(GridGeometry(t, np.linspace(0.0, 1.0, 10)[:, None], name="I"))
bottom, right, top, left = boundary_parts(Omega)
lower, upper = subdomains(Omega)
start, end = Omega * Slice(t, 0.0), Omega * Slice(t, 1.0)


def scalar(name: str, inputs: Variable | None) -> FunctionSymbol:
    """A scalar function."""
    return FunctionSymbol(Variable(name, dim=1), inputs)


def on_mesh(*batch: BatchAxes) -> ArrayData:
    """Values of a function of x at the 4 points of the mesh, per instance of
    `batch`."""
    sizes = tuple(5 for _ in batch)
    return ArrayData(np.zeros((*sizes, 4, 1)), batch=batch, on=Omega)


def in_time(*batch: BatchAxes, noisy: bool = False) -> ArrayData:
    """Values of a function of x and t at the mesh points and the 10 times."""
    sizes = tuple(5 for _ in batch)
    return ArrayData(np.zeros((*sizes, 4, 10, 1)), batch=batch, on=Omega * I, noisy=noisy)


@dataclass(frozen=True)
class Case:
    """A task of the catalog and what its analyses find.

    Args:
        name: The name of the case.
        build: Builds the task.
        direction: Its direction.
        types: The type of each bulk equation with an unknown, in order.
        nonlinearity: The nonlinearity of each; all linear if empty.
        batch_kind: Its batch kind.
        gaps: The lines of its coverage; none if complete.
        defects: Known defects: the aspect a test checks, with the reason it fails.

    Attributes:
        name (str): The name.
        build (callable): Builds the task.
        direction (Direction): The direction.
        types (tuple of PdeType): The types.
        nonlinearity (tuple of Nonlinearity): The nonlinearities.
        batch_kind (BatchKind): The batch kind.
        gaps (tuple of str): The coverage lines.
        defects (dict): The known defects by aspect.
    """

    name: str
    build: Callable[[], Task]
    direction: Direction
    types: tuple[PdeType, ...]
    nonlinearity: tuple[Nonlinearity, ...] = ()
    batch_kind: BatchKind = BatchKind.SINGLE
    gaps: tuple[str, ...] = ()
    defects: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not self.nonlinearity:
            linear = (Nonlinearity.LINEAR,) * len(self.types)
            object.__setattr__(self, "nonlinearity", linear)

    def __str__(self) -> str:
        return self.name


# region stationary


def poisson(open_side: bool = False) -> Task:
    """-∇·(nu ∇u) = f, u = 0 on the bottom and left, ∂u/∂n = 0 on the top and,
    unless `open_side`, on the right."""
    u, f, nu = scalar("u", x), scalar("f", x), scalar("nu", None)
    sides = (top,) if open_side else (top, right)
    problem = Problem(
        [
            Eq(-div(nu * grad(u, x), x), f, on=Omega),
            Eq(u, 0, on=bottom),
            Eq(u, 0, on=left),
            *(Eq(dot(grad(u, x), Normal(side)), 0, on=side) for side in sides),
        ]
    )
    return problem.task(unknowns=[u], given={f: on_mesh(), nu: 1.0})


def stokes() -> Task:
    """-Δv + ∇p = g, ∇·v = 0, v = 0 on the boundary."""
    v, p = FunctionSymbol(Variable("v", dim=2), x), scalar("p", x)
    g = FunctionSymbol(Variable("g", dim=2), x)
    problem = Problem(
        [
            Eq(-lap(v, x) + grad(p, x), g, on=Omega),
            Eq(div(v, x), 0, on=Omega),
            Eq(v, 0, on=Boundary(Omega)),
        ]
    )
    return problem.task(unknowns=[v, p], given={g: (0.0, 0.0)})


def obstacle() -> Task:
    """-Δu - f ≥ 0 and u - psi ≥ 0, one of them 0 everywhere; u = 0 on the
    boundary."""
    u, f, psi = scalar("u", x), scalar("f", x), scalar("psi", x)
    problem = Problem(
        [
            Complementary(-lap(u, x) - f, u - psi, on=Omega),
            Eq(u, 0, on=Boundary(Omega)),
        ]
    )
    return problem.task(unknowns=[u], given={f: 1.0, psi: on_mesh()})


def transmission() -> Task:
    """-∇·(k ∇u) = f on the lower cells, -Δu = f on the upper ones, u and its normal
    derivative continuous across the interface, u = 0 on the boundary."""
    u, f, k = scalar("u", x), scalar("f", x), scalar("k", x)
    Gamma = Interface(lower, upper)
    problem = Problem(
        [
            Eq(-div(k * grad(u, x), x), f, on=lower),
            Eq(-lap(u, x), f, on=upper),
            Eq(Jump(u, Gamma), 0, on=Gamma),
            Eq(Jump(dot(grad(u, x), Normal(Gamma)), Gamma), 0, on=Gamma),
            Eq(u, 0, on=Boundary(Omega)),
        ],
        interfaces=[Gamma],
    )
    return problem.task(unknowns=[u], given={f: 1.0, k: on_mesh()})


def periodic() -> Task:
    """-Δu = f, periodic from the left to the right side, u = 0 on the bottom and
    top."""
    u, f = scalar("u", x), scalar("f", x)
    problem = Problem(
        [
            Eq(-lap(u, x), f, on=Omega),
            Eq(Shift(u, x, (1.0, 0.0)), u, on=left),
            Eq(u, 0, on=bottom),
            Eq(u, 0, on=top),
        ],
        periodic=[Periodic(left, right, x, (1.0, 0.0))],
    )
    return problem.task(unknowns=[u], given={f: on_mesh()})


# endregion

# region evolution


def heat(
    *,
    unknown: tuple[str, ...] = (),
    observed: bool = False,
    batch: BatchAxes | None = None,
) -> Task:
    """∂_t u - ∇·(nu ∇u) = f, u = 0 on the boundary, u = u0 at t = 0.

    Args:
        unknown: The functions besides u to find: "nu", "u0".
        observed: Whether u is observed, at the final time if u0 is unknown.
        batch: Batch axes along which f and the observations vary.
    """
    u, f, nu, u0 = (
        scalar("u", x * t),
        scalar("f", x * t),
        scalar("nu", None),
        scalar("u0", x),
    )
    problem = Problem(
        [
            Eq(d(u, t) - div(nu * grad(u, x), x), f, on=Omega * I),
            Eq(u, 0, on=Boundary(Omega) * I),
            Eq(u, u0, on=start),
        ]
    )
    functions = {"nu": nu, "u0": u0}
    batches = () if batch is None else (batch,)
    given = {f: in_time(*batches), nu: 0.1, u0: on_mesh()}
    for name in unknown:
        del given[functions[name]]
    data = {}
    if observed:
        final = ArrayData(np.zeros((*(5 for _ in batches), 4, 1)), batch=batches, on=end)
        data = {u: final if "u0" in unknown else in_time(*batches, noisy=True)}
    unknowns = [u, *(functions[name] for name in unknown)]
    return problem.task(unknowns=unknowns, given=given, observed=data)


def drawn_coefficient() -> Task:
    """The heat equation with nu drawn from [0.1, 1] per instance."""
    u, f, nu, u0 = (
        scalar("u", x * t),
        scalar("f", x * t),
        scalar("nu", None),
        scalar("u0", x),
    )
    problem = Problem(
        [
            Eq(d(u, t) - nu * lap(u, x), f, on=Omega * I),
            Eq(u, 0, on=Boundary(Omega) * I),
            Eq(u, u0, on=start),
        ]
    )
    nu_values = DomainData(Interval(nu.variable, 0.1, 1.0), batch=BatchAxes(None))
    return problem.task(unknowns=[u], given={f: 0.0, nu: nu_values, u0: on_mesh()})


def wave() -> Task:
    """∂_t²u - Δu = 0, u = 0 on the boundary, u and ∂_t u given at t = 0."""
    u, u0, u1 = scalar("u", x * t), scalar("u0", x), scalar("u1", x)
    problem = Problem(
        [
            Eq(d(d(u, t), t) - lap(u, x), 0, on=Omega * I),
            Eq(u, 0, on=Boundary(Omega) * I),
            Eq(u, u0, on=start),
            Eq(d(u, t), u1, on=start),
        ]
    )
    return problem.task(unknowns=[u], given={u0: on_mesh(), u1: 0.0})


def advection() -> Task:
    """∂_t u + b·∇u = 0, u = 0 at the left side, u = u0 at t = 0."""
    u, u0 = scalar("u", x * t), scalar("u0", x)
    b = FunctionSymbol(Variable("b", dim=2), None)
    problem = Problem(
        [
            Eq(d(u, t) + dot(b, grad(u, x)), 0, on=Omega * I),
            Eq(u, 0, on=left * I),
            Eq(u, u0, on=start),
        ]
    )
    return problem.task(unknowns=[u], given={b: (1.0, 0.0), u0: on_mesh()})


def burgers() -> Task:
    """∂_t u + u ∂_s u = nu ∂_s²u on a line, u = 0 at s = 0 and s = 1, u = u0 at
    t = 0."""
    line = Domain("L", ambient=s)
    u, u0, nu = scalar("u", s * t), scalar("u0", s), scalar("nu", None)
    problem = Problem(
        [
            Eq(d(u, t) + u * d(u, s) - nu * d(d(u, s), s), 0, on=line * I),
            Eq(u, 0, on=Slice(s, 0.0) * I),
            Eq(u, 0, on=Slice(s, 1.0) * I),
            Eq(u, u0, on=line * Slice(t, 0.0)),
        ]
    )
    return problem.task(unknowns=[u], given={u0: 0.0, nu: 0.01})


def navier_stokes() -> Task:
    """∂_t v + (∇v) v - Δv + ∇p = 0, ∇·v = 0, v = 0 on the boundary, v = v0 at
    t = 0."""
    v, p = FunctionSymbol(Variable("v", dim=2), x * t), scalar("p", x * t)
    v0 = FunctionSymbol(Variable("v0", dim=2), x)
    problem = Problem(
        [
            Eq(d(v, t) + dot(grad(v, x), v) - lap(v, x) + grad(p, x), 0, on=Omega * I),
            Eq(div(v, x), 0, on=Omega * I),
            Eq(v, 0, on=Boundary(Omega) * I),
            Eq(v, v0, on=start),
        ]
    )
    return problem.task(unknowns=[v, p], given={v0: (0.0, 0.0)})


def delay() -> Task:
    """∂_t u(t) = -u(t - 1) on I, with the history u = phi on H."""
    u, phi = scalar("u", t), scalar("phi", t)
    history = Domain("H", ambient=t)
    problem = Problem(
        [
            Eq(d(u, t), -Shift(u, t, -1.0), on=I),
            Eq(u, phi, on=history),
        ]
    )
    return problem.task(unknowns=[u], given={phi: 1.0})


def data_only() -> Task:
    """u learned from f without equations, from pairs of instances."""
    u, f = scalar("u", x * t), scalar("f", x * t)
    batch = BatchAxes(None)
    problem = Problem([], functions=[f, u])
    observed = {u: in_time(batch, noisy=True)}
    return problem.task(unknowns=[u], given={f: in_time(batch)}, observed=observed)


# endregion

E, P, H = PdeType.ELLIPTIC, PdeType.PARABOLIC, PdeType.HYPERBOLIC
FORWARD, INVERSE = Direction.FORWARD, Direction.INVERSE

CASES = (
    Case("poisson", poisson, FORWARD, (E,)),
    Case(
        "poisson with an open side",
        lambda: poisson(open_side=True),
        Direction.UNDERDETERMINED,
        (E,),
        gaps=("u: no boundary constraint on right",),
    ),
    Case("stokes", stokes, FORWARD, (E, PdeType.OTHER)),
    Case("obstacle", obstacle, FORWARD, (E,)),
    Case("transmission", transmission, FORWARD, (E, E)),
    Case("periodic", periodic, FORWARD, (E,)),
    Case("heat", heat, FORWARD, (P,)),
    Case("wave", wave, FORWARD, (H,)),
    Case("advection", advection, FORWARD, (H,)),
    Case("burgers", burgers, FORWARD, (P,), (Nonlinearity.SEMILINEAR,)),
    Case(
        "navier-stokes",
        navier_stokes,
        FORWARD,
        (P, PdeType.OTHER),
        (Nonlinearity.SEMILINEAR, Nonlinearity.LINEAR),
    ),
    Case(
        "delay",
        delay,
        FORWARD,
        (PdeType.ORDINARY, PdeType.ALGEBRAIC),
        defects={
            "direction": "a history on a time domain is not counted as initial data",
            "coverage": "a history on a time domain is not counted as initial data",
        },
    ),
    Case(
        "parameter study",
        drawn_coefficient,
        FORWARD,
        (P,),
        batch_kind=BatchKind.PARAMETER_STUDY,
    ),
    Case(
        "operator learning",
        lambda: heat(observed=True, batch=BatchAxes(None)),
        FORWARD,
        (P,),
        batch_kind=BatchKind.OPERATOR_LEARNING,
    ),
    Case(
        "coefficient identification",
        lambda: heat(unknown=("nu",), observed=True),
        INVERSE,
        (P,),
        (Nonlinearity.QUASILINEAR,),
    ),
    Case(
        "initial-value identification",
        lambda: heat(unknown=("u0",), observed=True),
        INVERSE,
        (P,),
    ),
    Case(
        "data only",
        data_only,
        Direction.DATA_DRIVEN,
        (),
        batch_kind=BatchKind.OPERATOR_LEARNING,
    ),
)


def cases(aspect: str) -> list:
    """The catalog as test parameters; a case with a known defect in `aspect` is
    expected to fail, for its reason."""
    return [
        pytest.param(
            case,
            id=case.name,
            marks=(
                [pytest.mark.xfail(strict=True, reason=case.defects[aspect])]
                if aspect in case.defects
                else []
            ),
        )
        for case in CASES
    ]
