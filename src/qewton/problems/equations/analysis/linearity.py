"""`LinearityAnalysis`: how the constraints depend on the unknowns."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from functools import reduce

from qewton.problems.equations.analysis.normal_forms import NormalizationAnalysis
from qewton.problems.equations.analysis.report import (
    Analysis,
    Report,
    function_text,
)
from qewton.problems.equations.expressions import FunctionSymbol, Linearity, Term
from qewton.problems.equations.problem import NormalConstraint


@dataclass(frozen=True)
class Split:
    """The terms of a constraint in normal form, split by whether they contain an
    unknown.

    Args:
        operator: The terms with an unknown.
        source: The terms without one.
        nonlinear: The operator terms that are nonlinear in the unknowns.
        linearity: How the constraint depends on the unknowns.

    Attributes:
        operator (tuple of Term): The terms with an unknown.
        source (tuple of Term): The terms without one: the data.
        nonlinear (tuple of Term): The nonlinear operator terms, e.g. u·∇_x u.
        linearity (Linearity): LINEAR, AFFINE (linear with a source), NONLINEAR, or
            NONE without unknowns.
    """

    operator: tuple[Term, ...]
    source: tuple[Term, ...]
    nonlinear: tuple[Term, ...]
    linearity: Linearity

    @classmethod
    def of(cls, form: NormalConstraint, unknowns: Collection[FunctionSymbol]) -> Split:
        """The split of a constraint.

        Args:
            form: The constraint in normal form.
            unknowns: The unknowns.

        Returns:
            Split: Its terms, split.
        """
        found = [(term, term.expr.linearity(unknowns)) for term in form.terms]
        return cls(
            operator=tuple(term for term, kind in found if kind.involved),
            source=tuple(term for term, kind in found if not kind.involved),
            nonlinear=tuple(t for t, kind in found if kind is Linearity.NONLINEAR),
            linearity=reduce(Linearity.plus, (kind for _, kind in found), Linearity.ZERO),
        )

    def __str__(self) -> str:
        """The linearity, with the nonlinear terms without their coefficients, e.g.
        "nonlinear: u·u"."""
        if not self.nonlinear:
            return str(self.linearity)
        terms = (str(Term(1.0, t.factors).expr) for t in self.nonlinear)
        return f"{self.linearity}: {', '.join(terms)}"


class LinearityAnalysis(Analysis):
    """How the constraints depend on the unknowns of the task, and the given
    functions that are coefficients of their operator.

    Attributes:
        splits (tuple of Split): One per constraint, in order.
        linearity (Linearity): Of all constraints together: nonlinear if one is,
            affine if one has a source.
        coefficients (tuple of FunctionSymbol): The given functions in operator
            terms, such as nu in -nu·Δu, in order of appearance.
    """

    title = "linearity"

    def __init__(self, report: Report):
        super().__init__(report)
        unknowns = self.task.unknowns
        forms = report[NormalizationAnalysis].forms
        self.splits = tuple(Split.of(form, unknowns) for form in forms)
        kinds = (split.linearity for split in self.splits)
        self.linearity = reduce(Linearity.plus, kinds, Linearity.ZERO)
        found = (
            symbol
            for split in self.splits
            for term in split.operator
            for symbol in term.expr.symbols()
        )
        self.coefficients = tuple(dict.fromkeys(s for s in found if s not in unknowns))

    def __str__(self) -> str:
        lines = [f"{i}. {split}" for i, split in enumerate(self.splits, start=1)]
        lines.append(f"system: {self.linearity}")
        if self.coefficients:
            texts = (function_text(c) for c in self.coefficients)
            lines.append(f"coefficients: {', '.join(texts)}")
        return "\n".join(lines)
