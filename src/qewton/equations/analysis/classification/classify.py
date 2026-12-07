"""Classification: what kind of problem is this?

    result = AnalysisContext(task).classification
    result.pde_types              # e.g. {PdeType.PARABOLIC}
    result.blocks_of(PdeType.PARABOLIC)
    print(result)

The result holds typed findings (see `findings.py`): the type of each bulk equation
(`EquationType`), the relation of each inequality (`Inequality`), the type of each
coupled block (`BlockType`), the kind of each condition that is not a bulk equation
(`ConditionData`), the condition counts (`ConditionCount`), and a first guess of the
function space of each unknown (`SpaceGuess`). Missing or surplus conditions are
warnings in `diagnostics`.

Code that uses the result reads the typed fields and the query methods; the display
interface of the findings (`subject`, `value`, `why`) is for reports.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from qewton.equations.analysis.classification.counts import (
    ConditionCount,
    ConditionCounter,
)
from qewton.equations.analysis.classification.equations import (
    BlockType,
    EquationType,
    Inequality,
    PdeType,
    block_types,
    equation_types,
    relations,
)
from qewton.equations.analysis.classification.findings import Finding
from qewton.equations.analysis.classification.kinds import (
    ConditionData,
    ConditionKind,
    read_conditions,
)
from qewton.equations.analysis.classification.needs import UnknownNeeds
from qewton.equations.analysis.classification.rows import Row
from qewton.equations.analysis.classification.spaces import (
    FunctionSpace,
    SpaceGuesses,
)
from qewton.equations.analysis.classification.traces import ConditionTraces
from qewton.equations.analysis.structure.coupling import CouplingGraph
from qewton.equations.diagnostics import Diagnostic
from qewton.equations.expr import FunctionSymbol
from qewton.equations.model import Problem, Relation


@dataclass(frozen=True)
class Classification:
    """The classification of a task.

    `equations` holds the PDE type of each bulk equation and `relations` the relation
    of each inequality or complementarity. `blocks` holds the type of each coupled
    block, `conditions` the kind, traces and principal unknown of each constraint
    that is not a bulk equation, `counts` the conditions given and needed per place
    and unknown, and `spaces` a first guess of the function space of each unknown in
    a bulk equation.
    """

    equations: tuple[EquationType, ...]
    relations: tuple[Inequality, ...]
    blocks: tuple[BlockType, ...]
    conditions: tuple[ConditionData, ...]
    counts: tuple[ConditionCount, ...]
    spaces: SpaceGuesses
    diagnostics: tuple[Diagnostic, ...]

    @property
    def pde_types(self) -> frozenset[PdeType]:
        """The types of all coupled blocks."""
        return frozenset(b.type for b in self.blocks)

    def blocks_of(self, kind: PdeType) -> tuple[BlockType, ...]:
        """The coupled blocks of type `kind`."""
        return tuple(b for b in self.blocks if b.type is kind)

    @property
    def coupled(self) -> bool:
        """Whether a coupled block holds several unknowns."""
        return any(len(b.unknowns) > 1 for b in self.blocks)

    @property
    def space_order(self) -> int:
        """The highest spatial derivative order of an unknown in a bulk equation."""
        return max((e.row.top_space_order for e in self.equations), default=0)

    @property
    def time_order(self) -> int:
        """The highest time derivative order of an unknown in a bulk equation."""
        return max((e.row.top_time_order for e in self.equations), default=0)

    @property
    def condition_kind_of(self) -> dict[int, ConditionKind]:
        """The kind of each condition, by the index of its normalized constraint."""
        return {c.row.constraint_index: c.kind for c in self.conditions}

    @property
    def complementarities(self) -> tuple[int, ...]:
        """The indices of the constraints that are complementarities, written with ⊥
        or as an equality of a product (see `ConditionData.contact`)."""
        found = {
            r.row.constraint_index
            for r in self.relations
            if r.relation is Relation.COMPLEMENTARITY
        }
        found |= {c.row.constraint_index for c in self.conditions if c.complementarity}
        return tuple(sorted(found))

    def space(self, symbol: FunctionSymbol) -> FunctionSpace:
        """The first-guess function space of the unknown `symbol`; H1 for an unknown
        in no bulk equation (see `SpaceGuesses.of`)."""
        return self.spaces.of(symbol)

    @property
    def space_of(self) -> dict[FunctionSymbol, FunctionSpace]:
        """The first-guess function space of each unknown in a bulk equation."""
        return self.spaces.by_unknown

    @property
    def missing_conditions(self) -> int:
        """The conditions needed but not given, summed over the counts and the
        unknowns in each."""
        return sum(c.missing for c in self.counts)

    def __str__(self) -> str:
        sections: Iterable[tuple[str, Iterable[Finding]]] = (
            ("equations", self.equations + self.relations),
            ("blocks", self.blocks),
            ("conditions", self.conditions),
            ("counts", self.counts),
            ("function spaces", self.spaces),
        )
        lines = []
        for title, found in sections:
            lines.append(f"{title}:")
            lines.extend(f"  {finding}" for finding in found)
        lines.extend(str(d) for d in self.diagnostics)
        return "\n".join(lines)


def build_classification(
    problem: Problem,
    rows: tuple[Row, ...],
    graph: CouplingGraph,
    spaces: SpaceGuesses,
    components: Mapping[FunctionSymbol, int],
    partners: Mapping[int, FunctionSymbol],
    traces: Mapping[int, ConditionTraces],
) -> Classification:
    """Classify the equations, conditions and unknowns of a normalized problem.

    `rows` are the rows of `problem` (see `build_rows`), `graph` its coupling graph,
    `spaces` the first-guess spaces of the unknowns (see `function_spaces`),
    `components` the number of components of each unknown, `partners` the unknown
    each bulk equation is paired with (see `pairing`) and `traces` the traces and
    principal unknown of each other row (see `conditions_traces`).
    """
    equations = equation_types(rows)
    conditions = read_conditions(problem, rows, traces, spaces)
    needs = UnknownNeeds(problem, rows, spaces, components)
    counted = ConditionCounter(problem, rows, conditions, needs, partners).counted()
    return Classification(
        equations=equations,
        relations=relations(rows),
        blocks=block_types(rows, graph, equations),
        conditions=conditions,
        counts=tuple(count for count, _ in counted),
        spaces=spaces,
        diagnostics=tuple(n for _, notes in counted for n in notes)
        + needs.notes(conditions),
    )
