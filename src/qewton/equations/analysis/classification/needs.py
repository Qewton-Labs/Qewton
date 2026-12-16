"""What each unknown needs on a boundary, and notes on unknowns that need care.

On every part of the boundary of its domain, an unknown needs as many conditions as
its space has essential trace components (`FunctionSpace.conditions`): k per
component for Hᵏ, one for H(div), d - 1 for H(curl), none for L2. An unknown with
first derivatives only in a space with full traces is transported: it needs data only
where the flow enters, which is not counted, and a note says so. An unknown that only
appears differentiated, with no condition that fixes its value, is determined at most
up to a constant, and a note says that too.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from qewton.equations.analysis.classification.kinds import ConditionData, ConditionKind
from qewton.equations.analysis.classification.rows import Region, Row
from qewton.equations.analysis.classification.spaces import FunctionSpace, SpaceGuesses
from qewton.equations.analysis.classification.traces import occurrences
from qewton.equations.diagnostics import Diagnostic, info, warning
from qewton.equations.expr import FunctionSymbol
from qewton.equations.model import Problem


class UnknownNeeds:
    """The boundary conditions each unknown of one normalized problem needs.

    `rows` are the rows of `problem`, `spaces` the first-guess spaces of its unknowns,
    and `components` the number of components of each unknown, in task order.
    """

    def __init__(
        self,
        problem: Problem,
        rows: tuple[Row, ...],
        spaces: SpaceGuesses,
        components: Mapping[FunctionSymbol, int],
    ) -> None:
        self.problem = problem
        self.rows = rows
        self.spaces = spaces
        self.components = components

    def space(self, symbol: FunctionSymbol) -> FunctionSpace:
        """The first-guess space of `symbol`."""
        return self.spaces.of(symbol)

    def bulk_rows(self, symbol: FunctionSymbol) -> list[Row]:
        """The bulk equations `symbol` occurs in."""
        return [r for r in self.rows if r.region is Region.BULK and symbol in r.unknowns]

    def bulk_order(self, symbol: FunctionSymbol) -> int:
        """The highest spatial order of `symbol` in a bulk equation."""
        return max((r.space_order(symbol) for r in self.bulk_rows(symbol)), default=0)

    def transport(self, symbol: FunctionSymbol) -> bool:
        """Whether `symbol` has first derivatives only in a space with full traces,
        as in a transport equation: it needs data only where the flow enters, which
        is not counted."""
        return self.space(symbol).full_traces and self.bulk_order(symbol) < 2

    def need(self, symbol: FunctionSymbol) -> int:
        """Boundary conditions per point; none for transported unknowns."""
        if self.transport(symbol):
            return 0
        return self.space(symbol).conditions(
            self.components[symbol], symbol.spatial_dim(self.problem.time)
        )

    def notes(self, conditions: Iterable[ConditionData]) -> tuple[Diagnostic, ...]:
        """Notes on transported unknowns and on unknowns fixed only up to a constant,
        given the data of the `conditions`."""
        return self._transport_notes() + self._constant_notes(conditions)

    def _transport_notes(self) -> tuple[Diagnostic, ...]:
        """Remind that transported unknowns need data only where the flow enters,
        which is not checked; warn if there is none at all."""
        moved = [s for s in self.components if self.transport(s) and self.bulk_rows(s)]
        if not moved:
            return ()
        names = ", ".join(s.name for s in moved)
        if self.problem.periodic or any(r.region is Region.BOUNDARY for r in self.rows):
            return (
                info(
                    f"Transport equation for {names}: boundary data is only needed "
                    "where the flow enters; the flow direction is not checked."
                ),
            )
        return (
            warning(
                f"Transport equation for {names} without inflow boundary data or "
                "periodicity."
            ),
        )

    def _constant_notes(
        self, conditions: Iterable[ConditionData]
    ) -> tuple[Diagnostic, ...]:
        """A note for each unknown that only appears differentiated, with no
        condition that fixes its value: a pure Neumann problem, or the pressure of a
        flow with velocity conditions everywhere. It is determined at most up to a
        constant."""
        periodic = {
            c.row.constraint_index for c in conditions if c.kind is ConditionKind.PERIODIC
        }
        notes = []
        for symbol in self.components:
            bulk = self.bulk_rows(symbol)
            if not bulk or any(r.time_order(symbol) for r in bulk):
                continue
            fixing = [
                r
                for r in self.rows
                if symbol in r.unknowns
                and r.constraint_index not in periodic
                and r.region is not Region.INITIAL
                and self._fixes_value(r, symbol)
            ]
            if not fixing:
                notes.append(
                    info(
                        f"{symbol.name} only appears differentiated and no condition "
                        "fixes its value: it is determined at most up to a constant.",
                        symbol,
                    )
                )
        return tuple(notes)

    def _fixes_value(self, row: Row, symbol: FunctionSymbol) -> bool:
        """Whether `symbol` occurs undifferentiated (in space) in the row."""
        time = self.problem.time
        return any(
            o.order == 0
            for side in row.constraint.sides
            for o in occurrences(side, frozenset({symbol}), time)
        )
