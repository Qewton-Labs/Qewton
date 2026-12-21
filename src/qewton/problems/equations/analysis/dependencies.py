"""`DependencyAnalysis`: which bulk equations determine which unknowns, and what each
unknown depends on."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from qewton.problems.equations.analysis.kinds import ConstraintKind, KindAnalysis
from qewton.problems.equations.analysis.normal_forms import NormalizationAnalysis
from qewton.problems.equations.analysis.orders import OrdersAnalysis
from qewton.problems.equations.analysis.report import Analysis, Report, numbers_text
from qewton.problems.equations.expressions import FunctionSymbol
from qewton.problems.equations.geometry import SetNode
from qewton.problems.equations.problem import NormalConstraint

Slot = tuple[FunctionSymbol, int, SetNode]  # a component of an unknown on a set
Row = tuple[int, int]  # a component of a bulk equation, by the index of the equation


class DependencyAnalysis(Analysis):
    """Which bulk equations determine which unknowns, and what every unknown depends
    on.

    The bulk equations are matched to the unknowns they contain, component by
    component on the set each holds on: an equation with n components determines n
    components of unknowns there, and equations on different sets, such as the
    subdomains of a transmission problem, determine an unknown on each. Among the
    unknowns of an equation, the one differentiated to the highest order is
    preferred, so the heat equation determines u rather than an unknown coefficient
    of it. An unknown depends on every function of the equations that determine it
    and of the other constraints it occurs in (conditions, and bulk equations that
    determine no unknown), and on everything these depend on. An unknown that no
    equation determines depends on none of them: it is found from observations, as
    an unknown coefficient or initial value. An unknown in no constraint depends on
    every given function, as when it is learned from data alone.

    Attributes:
        functions (tuple of tuple of FunctionSymbol): One per constraint, in order:
            the functions of its normal form.
        determined_by (dict): Each unknown with the indices of the bulk equations
            that determine a component of it.
        open (tuple of FunctionSymbol): The unknowns in no bulk equation, or with a
            component that no equation determines on a set they have bulk equations
            on, such as an unknown coefficient.
        depends_on (dict): Each unknown with the functions it depends on, unknown
            and given, in the order of the problem.
        blocks (tuple of tuple of FunctionSymbol): The unknowns grouped into those
            that depend on each other, each block after those it depends on.
    """

    title = "dependencies"

    def __init__(self, report: Report):
        super().__init__(report)
        unknowns = self.task.unknowns
        forms = report[NormalizationAnalysis].forms
        self.functions = tuple(_functions(form) for form in forms)
        candidates = self._candidates(report)
        regions = {i: forms[i].holds_on for i in candidates}
        matched = _match(candidates, self._rows(report, forms), regions)
        self.determined_by = {
            u: tuple(sorted({i for (w, _, _), (i, _) in matched.items() if w is u}))
            for u in unknowns
        }
        self.open = tuple(
            u for u in unknowns if _is_open(u, candidates, regions, matched)
        )
        reached = _reached(self._direct(matched))
        order = self.task.problem.symbols()
        self.depends_on = {
            u: tuple(f for f in order if f in reached[u] and f is not u) for u in unknowns
        }
        self.blocks = _blocks(unknowns, reached)

    def _candidates(self, report: Report) -> dict[int, list[FunctionSymbol]]:
        # The unknowns of each bulk equation, those of highest derivative order first.
        orders = report[OrdersAnalysis].orders
        return {
            i: sorted(
                (f for f in self.functions[i] if f in self.task.unknowns),
                key=lambda f, i=i: -orders[i][f].order,
            )
            for i in report[KindAnalysis].of_kind(ConstraintKind.BULK)
        }

    @staticmethod
    def _rows(report: Report, forms: Sequence[NormalConstraint]) -> dict[int, int]:
        # The number of components of each bulk equation.
        return {
            i: _components(forms[i])
            for i in report[KindAnalysis].of_kind(ConstraintKind.BULK)
        }

    def _direct(self, matched: Mapping[Slot, Row]) -> dict[FunctionSymbol, set]:
        # The functions each unknown depends on directly: an unknown that an equation
        # determines on the functions of that equation and of every other constraint
        # it is in that determines no unknown.
        direct: dict[FunctionSymbol, set] = {u: set() for u in self.task.unknowns}
        for index, functions in enumerate(self.functions):
            determined = {u for (u, _, _), (i, _) in matched.items() if i == index}
            for unknown in determined or (
                f for f in functions if self.determined_by.get(f)
            ):
                direct[unknown].update(functions)
        constrained = {f for functions in self.functions for f in functions}
        for unknown, found in direct.items():
            if unknown not in constrained:
                found.update(self.task.given)
        return direct

    def __str__(self) -> str:
        lines = []
        for unknown in self.task.unknowns:
            line = f"{unknown}: {self._source_text(unknown)}"
            if self.depends_on[unknown]:
                names = ", ".join(str(f) for f in self.depends_on[unknown])
                line += f"; depends on {names}"
            lines.append(line)
        if len(self.task.unknowns) > 1:
            blocks = (", ".join(str(u) for u in block) for block in self.blocks)
            lines.append(f"blocks: {' | '.join(blocks)}")
        return "\n".join(lines)

    def _source_text(self, unknown: FunctionSymbol) -> str:
        # The equations that determine an unknown, e.g. "equation 1, partly open".
        indices = self.determined_by[unknown]
        if not indices:
            return "open"
        noun = "equation" if len(indices) == 1 else "equations"
        text = f"{noun} {numbers_text(indices)}"
        return f"{text}, partly open" if unknown in self.open else text


def _functions(form: NormalConstraint) -> tuple[FunctionSymbol, ...]:
    # The functions of a constraint in normal form, in order of appearance.
    return tuple(dict.fromkeys(s for term in form.terms for s in term.expr.symbols()))


def _components(form: NormalConstraint) -> int:
    # The number of components of a constraint: those of a side that is no number.
    shapes = (side.shape for side in form.origin.sides if side.number is None)
    return math.prod(next(shapes, ()))


def _size(unknown: FunctionSymbol) -> int:
    # The number of components of an unknown.
    return math.prod(unknown.shape)


def _is_open(
    unknown: FunctionSymbol,
    candidates: Mapping[int, Sequence[FunctionSymbol]],
    regions: Mapping[int, SetNode],
    matched: Mapping[Slot, Row],
) -> bool:
    # Whether an unknown is in no bulk equation, or has a component that no
    # equation determines on a set it has bulk equations on.
    sets = {regions[i] for i, found in candidates.items() if unknown in found}
    components = range(_size(unknown))
    return not sets or any(
        (unknown, k, r) not in matched for r in sets for k in components
    )


def _match(
    candidates: Mapping[int, Sequence[FunctionSymbol]],
    rows: Mapping[int, int],
    regions: Mapping[int, SetNode],
) -> dict[Slot, Row]:
    # A matching of as many components of the equations to components of their
    # unknowns on the set of the equation as possible, by augmenting paths; a free
    # component of the first candidate is taken first.
    taken: dict[Slot, Row] = {}

    def slots(row: Row) -> list[Slot]:
        index = row[0]
        return [
            (u, k, regions[index]) for u in candidates[index] for k in range(_size(u))
        ]

    def place(row: Row, seen: set[Slot]) -> bool:
        free = next((slot for slot in slots(row) if slot not in taken), None)
        if free is not None:
            taken[free] = row
            return True
        for slot in slots(row):
            if slot not in seen:
                seen.add(slot)
                if place(taken[slot], seen):
                    taken[slot] = row
                    return True
        return False

    for index, count in rows.items():
        for component in range(count):
            place((index, component), set())
    return taken


def _reached(direct: Mapping[FunctionSymbol, set]) -> dict[FunctionSymbol, set]:
    # Everything each unknown depends on, directly or through other unknowns.
    reached = {}
    for unknown in direct:
        found: set = set()
        pending = [unknown]
        while pending:
            for function in direct[pending.pop()] - found:
                found.add(function)
                if function in direct:
                    pending.append(function)
        reached[unknown] = found
    return reached


def _blocks(
    unknowns: Sequence[FunctionSymbol], reached: Mapping[FunctionSymbol, set]
) -> tuple[tuple[FunctionSymbol, ...], ...]:
    # The unknowns that depend on each other, a block after those it depends on.
    blocks: list[tuple[FunctionSymbol, ...]] = []
    for unknown in unknowns:
        if not any(unknown in block for block in blocks):
            blocks.append(
                tuple(
                    v
                    for v in unknowns
                    if v is unknown or (v in reached[unknown] and unknown in reached[v])
                )
            )

    def upstream(block: tuple[FunctionSymbol, ...]) -> int:
        # How many unknowns the block depends on, itself included.
        return len({f for f in reached[block[0]] if f in reached} | set(block))

    return tuple(sorted(blocks, key=upstream))
