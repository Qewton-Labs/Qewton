"""`NormalizationAnalysis`: the constraints in normal form, which the other analyses
read."""

from __future__ import annotations

from qewton.problems.equations.analysis.report import Analysis, Report
from qewton.problems.equations.problem import NormalConstraint


class NormalizationAnalysis(Analysis):
    """The constraints of the problem in normal form (see `NormalConstraint`), so
    that terms that cancel count for nothing.

    Attributes:
        forms (tuple of NormalConstraint): One per constraint, in order.
    """

    title = "normal forms"

    def __init__(self, report: Report):
        super().__init__(report)
        constraints = self.task.problem.constraints
        self.forms = tuple(NormalConstraint.of(c) for c in constraints)

    def __str__(self) -> str:
        return "\n".join(f"{i}. {form}" for i, form in enumerate(self.forms, start=1))
