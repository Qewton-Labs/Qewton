"""Normal form of constraints: one description for constraints that differ only in
how they are written.

A constraint becomes `Σ cᵢ·tᵢ = 0` or `Σ cᵢ·tᵢ ≤ 0` (a complementarity keeps its two
sides): a restriction to a set the constraint holds on is dropped, both sides are
written as sums of terms (see `TermSum`), and the relation forms the residual and
scales it (see `Relation.normal_form`), ≥ turned into ≤.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from qewton.problems.equations.expressions import Expr, Term, TermSum
from qewton.problems.equations.geometry import SetNode
from qewton.problems.equations.problem.constraints import Constraint, Relation


@dataclass(frozen=True)
class NormalConstraint:
    """A constraint in normal form; normal forms compare without the constraint
    they came from.

    Args:
        relation: The relation: =, ≤ or ⊥.
        sides: One residual compared with 0, or the two sides of a
            complementarity.
        holds_on: The set it holds on; None for a constraint that holds globally.
        origin: The constraint as written.

    Attributes:
        relation (Relation): The relation.
        sides (tuple of TermSum): The sides.
        holds_on (SetNode or None): The set.
        origin (Constraint): The constraint as written.
        terms (tuple of Term): The terms of all sides.
    """

    relation: Relation
    sides: tuple[TermSum, ...]
    holds_on: SetNode | None
    origin: Constraint = field(compare=False, repr=False)

    @classmethod
    def of(cls, constraint: Constraint) -> NormalConstraint:
        """The normal form of `constraint`.

        Args:
            constraint: The constraint as written.

        Returns:
            NormalConstraint: Its normal form.
        """
        where = constraint.holds_on
        lhs, rhs = (TermSum.of(_within(side, where)) for side in constraint.sides)
        relation, sides = constraint.relation.normal_form(lhs, rhs)
        return cls(relation, sides, where, constraint)

    @property
    def terms(self) -> tuple[Term, ...]:
        return tuple(term for side in self.sides for term in side.terms)

    def __str__(self) -> str:
        """The normal form, e.g. "∇_x·∇_x u + f = 0 on Omega"."""
        left, right = (*(str(side) for side in self.sides), "0")[:2]
        where = "globally" if self.holds_on is None else f"on {self.holds_on}"
        return f"{left} {self.relation} {right} {where}"


def _within(side: Expr, where: SetNode | None) -> Expr:
    # `side` with the restrictions that change nothing on `where` dropped.
    if where is None:
        return side
    return side.transform(lambda node: node.within(where))
