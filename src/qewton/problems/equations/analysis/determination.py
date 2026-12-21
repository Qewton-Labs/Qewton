"""`DeterminationAnalysis`: how the task determines each unknown, by its equations
or with observations."""

from __future__ import annotations

from enum import Enum

from qewton.problems.equations.analysis.coverage import CoverageAnalysis
from qewton.problems.equations.analysis.dependencies import DependencyAnalysis
from qewton.problems.equations.analysis.report import Analysis, Report
from qewton.problems.equations.expressions import FunctionSymbol


class Determined(str, Enum):
    """How the task determines an unknown.

    - EQUATIONS: by its equations and conditions alone.
    - OBSERVATIONS: only with observations, of it or of an unknown that depends on
      it, as it is open in the equations or lacks constraints.
    - NOT: not at all: it is open or lacks constraints, and no observation reaches
      it.
    """

    EQUATIONS = "by its equations"
    OBSERVATIONS = "by observations"
    NOT = "not determined"

    def __str__(self) -> str:
        return self.value


class DeterminationAnalysis(Analysis):
    """How the task determines each unknown (see `Determined`).

    An unknown is determined by its equations if it is not open (see
    `DependencyAnalysis`) and lacks no constraint (see `CoverageAnalysis`).
    Otherwise observations determine it if it is observed, or an unknown that
    depends on it is; references never count.

    Attributes:
        determined (dict): Each unknown with how it is determined.
        observed_by (dict): Each unknown with the observed unknowns that reach it:
            itself and those that depend on it.
    """

    title = "determination"

    def __init__(self, report: Report):
        super().__init__(report)
        unknowns = self.task.unknowns
        depends_on = report[DependencyAnalysis].depends_on
        self.observed_by = {
            u: tuple(
                w
                for w in unknowns
                if w in self.task.observed and (w is u or u in depends_on[w])
            )
            for u in unknowns
        }
        self.determined = {u: self._how(u) for u in unknowns}

    def _how(self, unknown: FunctionSymbol) -> Determined:
        # How the equations and the observations determine an unknown.
        if not self._lacks(unknown):
            return Determined.EQUATIONS
        if self.observed_by[unknown]:
            return Determined.OBSERVATIONS
        return Determined.NOT

    def _lacks(self, unknown: FunctionSymbol) -> list[str]:
        # Why the equations alone do not determine an unknown.
        found = ["open"] if unknown in self.report[DependencyAnalysis].open else []
        return found + [str(gap) for gap in self.report[CoverageAnalysis].of(unknown)]

    def of_kind(self, how: Determined) -> tuple[FunctionSymbol, ...]:
        """The unknowns determined in one way.

        Args:
            how: The way.

        Returns:
            tuple of FunctionSymbol: The unknowns, in order.
        """
        return tuple(u for u, found in self.determined.items() if found is how)

    def __str__(self) -> str:
        return "\n".join(f"{u}: {self._text(u)}" for u in self.task.unknowns)

    def _text(self, unknown: FunctionSymbol) -> str:
        # How an unknown is determined, why not by its equations alone, and the
        # observed unknowns that reach it, e.g. "by observations (open); observed: u".
        lacks = "; ".join(self._lacks(unknown))
        text = f"{self.determined[unknown]}" + (f" ({lacks})" if lacks else "")
        observed = ", ".join(str(w) for w in self.observed_by[unknown])
        return text + (f"; observed: {observed}" if observed else "")
