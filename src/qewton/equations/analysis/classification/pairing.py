"""Pairing each bulk equation with the unknown it determines.

The partner of an equation is the unknown whose test function it is tested with in
the weak form, whose initial data it needs, and whose batch axes it passes on. An
equation with k scalar components pairs with an unknown with k components. The
choice is a weighted assignment: of all pairings of the most equations, the one with
the highest total score, where a pair scores, in this order of importance,

1. if the unknown appears in the equation;
2. if the equation has a time derivative of it (it is the unknown's evolution
   equation: ∂ₜc − Δc + kc − s = 0 determines c, ∂ₜs = kc − s determines s);
3. the unknown's spatial derivative order in the equation;
4. for an unknown that does not appear (a multiplier, such as the pressure for
   div u = 0): if it appears in another bulk equation on the same domain.

The assignment is solved exactly (Hungarian method), so it does not depend on the
names or the order of the unknowns, except between pairings with equal scores.

Equations on different parts of one domain that contain the same unknowns are one
equation with a piecewise definition, and share their partner.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from qewton.config.variables import Variable
from qewton.equations.analysis.classification.assignment import assignment
from qewton.equations.analysis.classification.rows import Row
from qewton.equations.expr import FunctionSymbol

# A pair's score, by criterion in order of importance: (paired, present, evolution,
# spatial order, neighbour). `_weight` turns it into one number such that every
# criterion outweighs the sum of all lower ones over any assignment.
Score = tuple[int, int, int, int, int]


def _score(
    row: Row,
    unknown: FunctionSymbol,
    time: Variable | None,
    domains: Mapping[FunctionSymbol, set],
) -> Score:
    if unknown in row.unknowns:
        evolution = int(row.time_order(unknown) > 0)
        return (1, 1, evolution, row.space_order(unknown), 0)
    here = row.constraint.spatial_factor(time)
    near = here is not None and here in domains.get(unknown, set())
    return (1, 0, 0, 0, int(near))


def _weight(score: Score, base: int) -> float:
    """The score as one number in base `base`; with `base` above the number of
    pairs times the largest criterion value, the sums over an assignment compare
    criterion by criterion."""
    value = 0
    for part in score:
        value = value * base + part
    return float(value)


def _weights(scores: list[list[Score | None]]) -> list[list[float | None]]:
    """The weights of the assignment from the `scores` of each row (one list per
    row, one entry per unknown, None where they cannot pair)."""
    columns = len(scores[0]) if scores else 0
    largest = max((max(s) for r in scores for s in r if s is not None), default=0)
    base = (min(len(scores), columns) + 1) * (largest + 1)
    return [[None if s is None else _weight(s, base) for s in r] for r in scores]


def _group_key(row: Row, time: Variable | None) -> object:
    domain = row.constraint.spatial_factor(time)
    if domain is not None and domain.whole != domain:
        return (domain.whole, frozenset(row.unknowns), row.components)
    return row.constraint_index


def pair(
    rows: Sequence[Row],
    unknowns: Sequence[FunctionSymbol],
    components: Mapping[FunctionSymbol, int],
    time: Variable | None,
) -> dict[int, FunctionSymbol]:
    """The partner of each row, by constraint index. Rows without a partner are left
    out.

    `rows` are the bulk equations to pair, `components` the number of components of
    each unknown, and `time` the time coordinate or None.
    """
    domains: dict[FunctionSymbol, set] = {}
    for row in rows:
        here = row.constraint.spatial_factor(time)
        for symbol in row.unknowns:
            domains.setdefault(symbol, set()).add(here)
    leaders: dict[object, Row] = {}
    for row in rows:
        leaders.setdefault(_group_key(row, time), row)
    chosen = list(leaders.values())
    scores = [
        [
            _score(row, u, time, domains) if components.get(u) == row.components else None
            for u in unknowns
        ]
        for row in chosen
    ]
    partners = {
        chosen[i].constraint_index: unknowns[j] for i, j in assignment(_weights(scores))
    }
    leader = {row.constraint_index: leaders[_group_key(row, time)] for row in rows}
    return {
        index: partners[first.constraint_index]
        for index, first in leader.items()
        if first.constraint_index in partners
    }
