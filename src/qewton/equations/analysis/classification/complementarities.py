"""Complementarities among the conditions: written with ⊥, or as an equality.

A complementarity a ⊥ b states a ≥ 0, b ≥ 0 and a · b = 0. It can also be written out:
an equality a · b = 0 whose factors are the non-negative sides of two inequalities on
the same set, as (u·n - g) σₙ = 0 next to u·n ≤ g and σₙ ≤ 0, is the same Signorini
condition (`ConditionData.contact`). An inequality that is one side of a
complementarity states part of it, not a condition of its own (`stated`).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import TYPE_CHECKING

from qewton.equations.expr import Monomial, expand
from qewton.equations.model import Relation

if TYPE_CHECKING:
    from qewton.equations.analysis.classification.kinds import ConditionData

Sides = tuple[Monomial, ...]


def nonnegative_sides(item: ConditionData) -> list[Sides]:
    """The expressions an inequality or a complementarity states to be non-negative
    (up to sign), as monomials; the factors of a complementarity written out."""
    if item.contact:
        return list(item.contact)
    constraint = item.row.constraint
    keep = frozenset(item.row.unknowns)
    if constraint.rel is Relation.COMPLEMENTARITY:
        return [expand(constraint.lhs, keep), expand(constraint.rhs, keep)]
    return [expand(constraint.lhs - constraint.rhs, keep)]


def _product_of(item: ConditionData, bounds: list[Sides]) -> tuple[Sides, ...]:
    """The two `bounds` whose product the equality `item` states, or ()."""
    keep = frozenset(item.row.unknowns)
    constraint = item.row.constraint
    written = expand(constraint.lhs - constraint.rhs, keep)
    for i, first in enumerate(bounds):
        for second in bounds[i + 1 :]:
            product = expand(Monomial.sum(first) * Monomial.sum(second), keep)
            if Monomial.proportional(written, product):
                return (first, second)
    return ()


def with_contacts(found: list[ConditionData]) -> tuple[ConditionData, ...]:
    """`found` with the equalities that are complementarities written out marked
    (see `ConditionData.contact`)."""
    result = []
    for item in found:
        constraint = item.row.constraint
        if constraint.rel is Relation.EQ and constraint.on is not None:
            bounds = [
                nonnegative_sides(other)[0]
                for other in found
                if other.row.constraint.rel.bounds
                and other.row.constraint.on == constraint.on
            ]
            pair = _product_of(item, bounds)
            if pair:
                item = replace(item, contact=pair)
        result.append(item)
    return tuple(result)


def stated(items: Iterable[ConditionData]) -> int:
    """The scalar conditions `items` state: equalities and complementarities with
    their components; an inequality too, unless it is a side of a complementarity
    among them, as u ≥ 0 is of u ⊥ ∂ₙu (it states part of the same Signorini
    condition)."""
    items = list(items)
    sides = [side for i in items if i.complementarity for side in nonnegative_sides(i)]
    total = 0
    for item in items:
        if item.row.constraint.rel.bounds:
            (bound,) = nonnegative_sides(item)
            if any(Monomial.proportional(bound, side) for side in sides):
                continue
        total += item.components
    return total
