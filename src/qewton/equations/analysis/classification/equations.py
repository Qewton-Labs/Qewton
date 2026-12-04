"""PDE type of every bulk equation, and of every coupled block.

The type is read from the highest derivative orders of the unknowns in an equation:
t for the time axis and s for all other axes. The sign of the leading terms is not
checked, so -u_t - lap u = 0 is called parabolic although it is ill-posed forward in
time. The rules are, for an even space order s = 2m ≥ 2:

    t = 0:  s = 0 algebraic, s = 1 first-order stationary, s = 2m elliptic
            (Poisson, the biharmonic and polyharmonic equations)
    t > 0:  s = 0 ODE, (1, 1) transport, (1, 2m) parabolic (heat, Cahn-Hilliard,
            Swift-Hohenberg), (2, 2) wave, (2, 2m ≥ 4) and (1, odd s ≥ 3) dispersive
            (beams and plates in time, KdV)

Anything else is UNCLASSIFIED. Without a time variable every axis counts as space.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

from qewton.config.variables import Variable
from qewton.equations.analysis.classification.facts import Finding, FindingKind
from qewton.equations.analysis.classification.rows import Region, Row
from qewton.equations.analysis.structure.coupling import CouplingBlock, CouplingGraph
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.model.constraints import Constraint, Relation


class PdeType(Enum):
    """The type of an equation or of a coupled block (see the module docstring)."""

    ALGEBRAIC = "algebraic"
    ODE = "ode"
    ELLIPTIC = "elliptic"
    PARABOLIC = "parabolic"
    HYPERBOLIC_WAVE = "hyperbolic (wave)"
    HYPERBOLIC_TRANSPORT = "hyperbolic (transport)"
    DISPERSIVE = "dispersive"
    FIRST_ORDER_STATIONARY = "first-order stationary"
    SADDLE_POINT = "saddle point"
    UNCLASSIFIED = "unclassified"


@dataclass(frozen=True)
class EquationType(Finding):
    """The PDE type of the bulk equation `row`."""

    rule = FindingKind.PDE_TYPE

    row: Row
    type: PdeType
    why: str

    @property
    def subject(self) -> Constraint:
        return self.row.constraint

    @property
    def value(self) -> PdeType:
        return self.type

    @property
    def constraints(self) -> tuple[int, ...]:
        return (self.row.index,)


@dataclass(frozen=True)
class Inequality(Finding):
    """The relation of a constraint that is an inequality or a complementarity."""

    rule = FindingKind.RELATION

    row: Row
    relation: Relation
    why: str

    @property
    def subject(self) -> Constraint:
        return self.row.constraint

    @property
    def value(self) -> Relation:
        return self.relation

    @property
    def constraints(self) -> tuple[int, ...]:
        return (self.row.index,)


@dataclass(frozen=True)
class BlockType(Finding):
    """The type of a strongly coupled block: its `unknowns`, the indices of its
    `equations`, and the `multiplier` that makes it a saddle point, if any."""

    rule = FindingKind.BLOCK_TYPE

    unknowns: tuple[FunctionSymbol, ...]
    equations: tuple[int, ...]
    type: PdeType
    why: str
    multiplier: FunctionSymbol | None = None

    @property
    def subject(self) -> str:
        return ", ".join(sorted(u.name for u in self.unknowns))

    @property
    def value(self) -> PdeType:
        return self.type

    @property
    def constraints(self) -> tuple[int, ...]:
        return self.equations


_BY_ORDERS = {
    (0, 0): PdeType.ALGEBRAIC,
    (0, 1): PdeType.FIRST_ORDER_STATIONARY,
    (2, 2): PdeType.HYPERBOLIC_WAVE,
    (1, 1): PdeType.HYPERBOLIC_TRANSPORT,
}

# The type of a block of several equations is the first of these that occurs in it.
_PRIORITY = (
    PdeType.HYPERBOLIC_WAVE,
    PdeType.HYPERBOLIC_TRANSPORT,
    PdeType.DISPERSIVE,
    PdeType.PARABOLIC,
    PdeType.ELLIPTIC,
    PdeType.ODE,
    PdeType.FIRST_ORDER_STATIONARY,
    PdeType.ALGEBRAIC,
    PdeType.UNCLASSIFIED,
)


def pde_type(t: int, s: int) -> PdeType:
    """The type for time order `t` and space order `s`."""
    if (t, s) in _BY_ORDERS:
        return _BY_ORDERS[(t, s)]
    even = s >= 2 and s % 2 == 0
    rules = (
        (t > 0 and s == 0, PdeType.ODE),
        (t == 0 and even, PdeType.ELLIPTIC),
        (t == 1 and even, PdeType.PARABOLIC),
        ((t == 2 and even) or (t == 1 and s >= 3), PdeType.DISPERSIVE),
    )
    return next((kind for applies, kind in rules if applies), PdeType.UNCLASSIFIED)


def equation_types(
    rows: tuple[Row, ...], time: Variable | None
) -> tuple[EquationType, ...]:
    """The PDE type of each bulk equation among `rows`; `time` is the time
    coordinate or None."""
    found = []
    for row in rows:
        if row.region is not Region.BULK:
            continue
        t, s = row.top_time_order(time), row.top_space_order(time)
        why = f"highest time order {t}, highest space order {s}"
        found.append(EquationType(row, pde_type(t, s), why))
    return tuple(found)


def relations(rows: tuple[Row, ...]) -> tuple[Inequality, ...]:
    """The relation of each constraint that is an inequality or a complementarity,
    in the domain (an obstacle), on a boundary (contact) or without a set."""
    found = []
    for row in rows:
        relation = row.constraint.rel
        if relation is not Relation.EQ:
            where = "" if row.region is Region.BULK else f" ({row.region.value})"
            note = f"the relation is '{relation.value}'{where}: a variational inequality"
            found.append(Inequality(row, relation, note))
    return tuple(found)


def _saddle_multiplier(
    block: CouplingBlock, by_index: dict[int, Row]
) -> FunctionSymbol | None:
    """An unknown absent from at least one, but fewer, scalar equations of the block
    than the other unknowns have components.

    Such an unknown acts as a Lagrange multiplier: the equations without it are
    constraints on the other unknowns, e.g. div u = 0 in the Stokes system. The
    first such unknown, in order of the block's components, is returned.
    """
    symbols = block.symbols
    if len(symbols) < 2:
        return None
    for q in symbols:
        free = sum(1 for e in block.equations if q not in by_index[e.constraint].orders)
        others = sum(1 for u in block.unknowns if u.symbol != q)
        if 0 < free < others:
            return q
    return None


def block_types(
    rows: tuple[Row, ...], graph: CouplingGraph, equations: Iterable[EquationType]
) -> tuple[BlockType, ...]:
    """The type of each coupled block with a bulk equation: SADDLE_POINT if it has a
    multiplier, else the dominant type among its `equations`."""
    by_index = {row.index: row for row in rows}
    kinds = {e.row.index: e.type for e in equations}
    result = []
    for block in graph.blocks:
        indices = tuple(sorted({e.constraint for e in block.equations}))
        bulk = [kinds[i] for i in indices if i in kinds]
        if not bulk:
            continue
        multiplier = _saddle_multiplier(block, by_index)
        if multiplier is not None:
            why = f"{multiplier.name} only appears in some of the equations"
            result.append(
                BlockType(block.symbols, indices, PdeType.SADDLE_POINT, why, multiplier)
            )
            continue
        kind = next(k for k in _PRIORITY if k in bulk)
        why = f"dominant type of equations {', '.join(str(i + 1) for i in indices)}"
        result.append(BlockType(block.symbols, indices, kind, why))
    return tuple(result)
