"""The kinds of boundary, interface, initial and global conditions.

Every condition is about one unknown, its principal unknown (see `traces`): the one
with the derivatives of highest order. ν∂ₙu − p n = h is about u, k(T)∂ₙT = q about T,
and (1 + c²)∂ₙμ = 0 about μ, with c in a coefficient.

Trace character. Whether a trace is essential or natural depends on the function space
of the unknown (`FunctionSpace.is_essential`): for u in Hᵏ the traces of order below k
are essential, for H(div) the normal trace, for H(curl) the tangential one, and for L2
none. A condition on a boundary or an interface is ESSENTIAL if the occurrences of its
principal unknown are all essential traces, NATURAL if they are all natural, and MIXED
if both occur; other unknowns in it are coupling data (`TraceCharacter`). For a
second-order equation this is "values against derivatives"; for the biharmonic
equation ∂ₙu = 0 is essential and Δu = 0 natural; a pressure in L2 is always natural,
so a traction condition is natural.

Kinds (`ConditionKind`) follow from the region of the condition and its character. On
a boundary an essential condition is DIRICHLET, a natural one NEUMANN and a mixed one
ROBIN, unless its set is the second set of a declared `Periodic`: then it is PERIODIC.
On an interface an essential condition is an INTERFACE_VALUE, any other an
INTERFACE_FLUX. Conditions on a time slice, or the history of a delay equation, are
INITIAL; conditions without a set are GLOBAL. A boundary or interface condition without
an unknown, such as g|Γ = 0 for data g, is a relation between data (DATA): it is
neither counted nor used by the weak form. Inequalities get a kind by the same rule.

`read_conditions` gives the `ConditionData` of every constraint that is not a bulk
equation; whether there are enough of them is in `counts.py`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

from qewton.config.variables import Variable
from qewton.equations.analysis.classification.complementarities import with_contacts
from qewton.equations.analysis.classification.findings import Finding
from qewton.equations.analysis.classification.rows import Region, Row
from qewton.equations.analysis.classification.spaces import SpaceGuesses
from qewton.equations.analysis.classification.traces import ConditionTraces, TraceKind
from qewton.equations.expr import FunctionSymbol, Monomial
from qewton.equations.model import Constraint, Problem, Relation


class TraceCharacter(Enum):
    """Whether a condition states essential traces of its unknown, natural ones, or
    both (see the module docstring)."""

    ESSENTIAL = "essential"
    NATURAL = "natural"
    MIXED = "essential and natural"

    @property
    def essential(self) -> bool:
        """Whether a condition of this character is imposed on the function space."""
        return self is TraceCharacter.ESSENTIAL

    @property
    def natural(self) -> bool:
        """Whether a condition of this character states a natural trace, which the
        weak form takes in through its boundary terms."""
        return self is not TraceCharacter.ESSENTIAL


class ConditionKind(Enum):
    """The kind of a constraint that is not a bulk equation (see the module
    docstring)."""

    DIRICHLET = "Dirichlet"
    NEUMANN = "Neumann"
    ROBIN = "Robin"
    PERIODIC = "periodic"
    INTERFACE_VALUE = "interface value"
    INTERFACE_FLUX = "interface flux"
    INITIAL = "initial"
    GLOBAL = "global"
    DATA = "data only"

    @classmethod
    def of(
        cls, region: Region, character: TraceCharacter | None, periodic: bool
    ) -> ConditionKind:
        """The kind of a condition in `region` with the trace character `character`
        (None without an unknown) that is, or is not, on the second set of a
        declared `Periodic`."""
        if region in _BY_REGION:
            return _BY_REGION[region]
        if character is None:
            return cls.DATA
        if periodic:
            return cls.PERIODIC
        return _BY_CHARACTER[(region, character)]


_BY_REGION = {
    Region.GLOBAL: ConditionKind.GLOBAL,
    Region.INITIAL: ConditionKind.INITIAL,
}

_BY_CHARACTER = {
    (Region.BOUNDARY, TraceCharacter.ESSENTIAL): ConditionKind.DIRICHLET,
    (Region.BOUNDARY, TraceCharacter.NATURAL): ConditionKind.NEUMANN,
    (Region.BOUNDARY, TraceCharacter.MIXED): ConditionKind.ROBIN,
    (Region.INTERFACE, TraceCharacter.ESSENTIAL): ConditionKind.INTERFACE_VALUE,
    (Region.INTERFACE, TraceCharacter.NATURAL): ConditionKind.INTERFACE_FLUX,
    (Region.INTERFACE, TraceCharacter.MIXED): ConditionKind.INTERFACE_FLUX,
}

_REGION_REASONS = {
    Region.GLOBAL: "it holds without a set",
    Region.INITIAL: "it fixes the unknown at the start time",
}


@dataclass(frozen=True)
class ConditionData(Finding):
    """What the classification knows about one condition that is not a bulk equation.

    `traces` are its terms and principal unknown, `character` the trace character of
    a condition on a boundary or an interface with an unknown (None otherwise),
    `periodic` whether its set is the second set of a declared `Periodic`, `why` the
    reason for its kind, and `components` the number of scalar conditions it states
    for its principal unknown. `contact` holds, for an equality a · b = 0 whose
    factors are the non-negative sides of two inequalities on the same set
    ((u·n - g) σₙ = 0 next to u·n ≤ g and σₙ ≤ 0), the sides a and b: it is a
    complementarity written out, not an equality condition.
    """

    row: Row
    traces: ConditionTraces
    character: TraceCharacter | None
    periodic: bool
    why: str
    components: int
    contact: tuple[tuple[Monomial, ...], ...] = ()

    @property
    def subject(self) -> Constraint:
        return self.row.constraint

    @property
    def kind(self) -> ConditionKind:
        """Its kind, from its region, trace character and periodicity."""
        return ConditionKind.of(self.row.region, self.character, self.periodic)

    @property
    def value(self) -> ConditionKind:
        return self.kind

    @property
    def constraint_indices(self) -> tuple[int, ...]:
        return (self.row.constraint_index,)

    @property
    def unknown(self) -> FunctionSymbol | None:
        """The principal unknown, None for a condition on data only."""
        return self.traces.unknown

    @property
    def equality(self) -> bool:
        """Whether it is an equality condition, which the weak form may use."""
        return self.row.constraint.rel is Relation.EQ and not self.contact

    @property
    def complementarity(self) -> bool:
        """Whether it is a complementarity, written with ⊥ or as an equality of a
        product (see `contact`)."""
        return self.row.constraint.rel is Relation.COMPLEMENTARITY or bool(self.contact)

    @property
    def boundary_character(self) -> TraceCharacter | None:
        """The trace character of an equality condition on a boundary that is not
        periodic, by which the weak form treats it; None for any other condition."""
        if not self.equality or self.periodic or self.row.region is not Region.BOUNDARY:
            return None
        return self.character

    @property
    def essential(self) -> bool:
        """Whether it is an essential equality condition on a boundary (Dirichlet),
        imposed on the function space."""
        character = self.boundary_character
        return character is not None and character.essential

    @property
    def natural(self) -> bool:
        """Whether it is an equality condition on a boundary that states natural
        traces (Neumann or Robin), taken in through the boundary terms."""
        character = self.boundary_character
        return character is not None and character.natural


def essential_traces(items: Iterable[ConditionData], symbol: FunctionSymbol) -> Counter:
    """How many components of each (order, kind) of trace of `symbol` the essential
    conditions among `items` fix."""
    fixed: Counter = Counter()
    for item in items:
        if item.essential and item.unknown == symbol and item.traces.kind is not None:
            fixed[(item.traces.order, item.traces.kind)] += item.components
    return fixed


def _character(traces: ConditionTraces, spaces: SpaceGuesses) -> TraceCharacter:
    """The trace character of a condition, from the traces of its principal unknown
    in that unknown's space."""
    unknown = traces.unknown
    assert unknown is not None
    space = spaces.of(unknown)
    essential = {space.is_essential(o.order, o.kind) for o in traces.of(unknown)}
    if essential == {True, False}:
        return TraceCharacter.MIXED
    return TraceCharacter.ESSENTIAL if True in essential else TraceCharacter.NATURAL


def _components(row: Row, traces: ConditionTraces, time: Variable | None) -> int:
    """The scalar conditions stated: n×u and tangential(u, n) have d components but
    fix d - 1; u·τ fixes the one it has."""
    if traces.unknown is None or traces.kind is not TraceKind.TANGENTIAL:
        return row.components
    dim = traces.unknown.spatial_dim(time)
    if dim < 2 or row.components % dim:
        return row.components
    return row.components // dim * (dim - 1)


def _reason(
    row: Row,
    traces: ConditionTraces,
    character: TraceCharacter | None,
    periodic: bool,
    spaces: SpaceGuesses,
) -> str:
    """Why the condition `row` has its kind."""
    if row.region in _REGION_REASONS:
        return _REGION_REASONS[row.region]
    if character is None or traces.unknown is None:
        return "it has no unknown: a relation between data"
    if row.region is Region.INTERFACE:
        return f"it relates {character.value} traces of the unknown across the interface"
    if periodic:
        return "its set is declared periodic"
    unknown = traces.unknown
    return (
        f"it states {character.value} traces of {unknown.name} in "
        f"{spaces.of(unknown).value}"
    )


def _read(
    problem: Problem, row: Row, traces: ConditionTraces, spaces: SpaceGuesses
) -> ConditionData:
    """The data of the condition `row`."""
    traced = row.region in (Region.BOUNDARY, Region.INTERFACE)
    character = (
        _character(traces, spaces) if traced and traces.unknown is not None else None
    )
    periodic = row.region is Region.BOUNDARY and any(
        p.second in row.constraint.factors for p in problem.periodic
    )
    return ConditionData(
        row,
        traces,
        character,
        periodic,
        _reason(row, traces, character, periodic, spaces),
        _components(row, traces, problem.time),
    )


def read_conditions(
    problem: Problem,
    rows: Iterable[Row],
    traces: Mapping[int, ConditionTraces],
    spaces: SpaceGuesses,
) -> tuple[ConditionData, ...]:
    """The kind, traces and size of each constraint among `rows` that is not a bulk
    equation; `traces` holds the traces and principal unknown of each by constraint
    index, `spaces` the first-guess spaces of the unknowns."""
    found = [
        _read(problem, row, traces[row.constraint_index], spaces)
        for row in rows
        if row.region is not Region.BULK
    ]
    return with_contacts(found)
