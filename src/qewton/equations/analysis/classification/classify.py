"""classify: what kind of problem is this?

    result = classify(task)       # or AnalysisContext(task).classification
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

from qewton.equations.analysis.classification.conditions import (
    ConditionAnalysis,
    ConditionCount,
    ConditionData,
    ConditionKind,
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
from qewton.equations.analysis.classification.rows import Row
from qewton.equations.analysis.classification.spaces import (
    FunctionSpace,
    SpaceGuess,
    function_spaces,
)
from qewton.equations.analysis.classification.traces import ConditionTraces
from qewton.equations.analysis.structure.coupling import CouplingGraph
from qewton.equations.diagnostics import Diagnostic
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.model.problem import Problem


@dataclass(frozen=True)
class Classification:
    """The classification of a task.

    `equations` holds the PDE type of each bulk equation and `relations` the relation
    of each inequality or complementarity. `blocks` holds the type of each coupled
    block, `conditions` the kind, traces and principal unknown of each constraint
    that is not a bulk equation, `counts` the conditions given and needed per place
    and unknown, and `spaces` a first guess of the function space of each unknown.
    """

    equations: tuple[EquationType, ...]
    relations: tuple[Inequality, ...]
    blocks: tuple[BlockType, ...]
    conditions: tuple[ConditionData, ...]
    counts: tuple[ConditionCount, ...]
    spaces: tuple[SpaceGuess, ...]
    diagnostics: tuple[Diagnostic, ...]

    @property
    def pde_types(self) -> frozenset[PdeType]:
        """The types of all coupled blocks."""
        return frozenset(b.type for b in self.blocks)

    def blocks_of(self, kind: PdeType) -> tuple[BlockType, ...]:
        """The coupled blocks of type `kind`."""
        return tuple(b for b in self.blocks if b.type is kind)

    @property
    def condition_kind_of(self) -> dict[int, ConditionKind]:
        """The kind of each condition, by the index of its normalized constraint."""
        return {c.row.index: c.kind for c in self.conditions}

    @property
    def space_of(self) -> dict[FunctionSymbol, FunctionSpace]:
        """The first-guess function space of each unknown in a bulk equation."""
        return {g.symbol: g.space for g in self.spaces}

    @property
    def missing_conditions(self) -> int:
        """The conditions needed but not given, summed over the counts and the
        unknowns in each."""
        return sum(c.missing for c in self.counts)

    def __str__(self) -> str:
        sections: Iterable[tuple[str, tuple[Finding, ...]]] = (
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
    sizes: Mapping[FunctionSymbol, int],
    partner: Mapping[int, FunctionSymbol],
    traces: Mapping[int, ConditionTraces],
) -> Classification:
    """Classify the equations, conditions and unknowns of a normalized problem.

    `rows` are the rows of `problem` (see `build_rows`), `graph` its coupling graph,
    `sizes` the number of components of each unknown, `partner` the unknown each
    bulk equation is paired with (see `pairing`) and `traces` the traces and
    principal unknown of each other row (see `conditions_traces`).
    """
    equations = equation_types(rows, problem.time)
    spaces = function_spaces(rows, problem.time)
    conditions = ConditionAnalysis(
        problem, rows, {g.symbol: g.space for g in spaces}, sizes, traces, partner
    )
    return Classification(
        equations=equations,
        relations=relations(rows),
        blocks=block_types(rows, graph, equations),
        conditions=conditions.data,
        counts=conditions.counts,
        spaces=spaces,
        diagnostics=conditions.diagnostics,
    )
