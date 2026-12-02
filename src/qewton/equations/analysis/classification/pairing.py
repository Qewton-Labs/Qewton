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
from qewton.equations.analysis.classification.rows import Row
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.geometry.sets import Part, SetNode, base_domain, spatial_domain

# Weights of the score; each level outweighs everything below it, and any pair
# outweighs every score, so the largest pairing is chosen first.
_PAIR = 1_000_000.0
_PRESENT = 1_000.0
_EVOLUTION = 100.0
_ORDER = 10.0
_NEIGHBOUR = 1.0


def _domain(row: Row, time: Variable | None) -> SetNode | None:
    domain = spatial_domain(row.constraint.on, time)
    return base_domain(domain) if domain is not None else None


def _score(
    row: Row,
    unknown: FunctionSymbol,
    time: Variable | None,
    domains: Mapping[FunctionSymbol, set],
) -> float:
    if unknown in row.orders:
        evolution = _EVOLUTION if row.time_order(unknown, time) > 0 else 0.0
        order = _ORDER * row.space_order(unknown, time)
        return _PAIR + _PRESENT + evolution + order
    here = spatial_domain(row.constraint.on, time)
    near = here is not None and here in domains.get(unknown, set())
    return _PAIR + (_NEIGHBOUR if near else 0.0)


def _group_key(row: Row, time: Variable | None) -> object:
    domain = spatial_domain(row.constraint.on, time)
    if isinstance(domain, Part):
        return (base_domain(domain), frozenset(row.orders), row.components)
    return row.index


def assignment(weights: Sequence[Sequence[float | None]]) -> list[tuple[int, int]]:
    """The pairs (row, column) of a maximum-weight assignment; None forbids a pair.

    Every row and column is used at most once. With the weights of `_score`, the
    largest assignment is found first, and among those the heaviest.
    """
    rows = len(weights)
    columns = len(weights[0]) if rows else 0
    if not rows or not columns:
        return []
    transpose = rows > columns
    matrix = [list(r) for r in (zip(*weights) if transpose else weights)]
    forbidden = 1e12
    cost = [[forbidden if w is None else -w for w in r] for r in matrix]
    pairs = _hungarian(cost)
    found = [(i, j) for i, j in pairs if matrix[i][j] is not None]
    return [(j, i) for i, j in found] if transpose else found


def _hungarian(cost: list[list[float]]) -> list[tuple[int, int]]:
    """A minimum-cost assignment of every row; needs no more rows than columns."""
    # The classic potentials method; the names follow the usual presentation.
    # pylint: disable=too-many-locals
    n, m = len(cost), len(cost[0])
    inf = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    owner = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        owner[0] = i
        j0 = 0
        least = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = owner[j0], inf, 0
            for j in range(1, m + 1):
                if not used[j]:
                    current = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if current < least[j]:
                        least[j], way[j] = current, j0
                    if least[j] < delta:
                        delta, j1 = least[j], j
            for j in range(m + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    least[j] -= delta
            j0 = j1
            if owner[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            owner[j0] = owner[j1]
            j0 = j1
    return [(owner[j] - 1, j - 1) for j in range(1, m + 1) if owner[j]]


def pair(
    rows: Sequence[Row],
    unknowns: Sequence[FunctionSymbol],
    sizes: Mapping[FunctionSymbol, int],
    time: Variable | None,
) -> dict[int, FunctionSymbol]:
    """The partner of each row, by row index. Rows without a partner are left out.

    `rows` are the bulk equations to pair, `sizes` the number of components of each
    unknown.
    """
    domains: dict[FunctionSymbol, set] = {}
    for row in rows:
        here = spatial_domain(row.constraint.on, time)
        for symbol in row.orders:
            domains.setdefault(symbol, set()).add(here)
    leaders: dict[object, Row] = {}
    for row in rows:
        leaders.setdefault(_group_key(row, time), row)
    chosen = list(leaders.values())
    weights = [
        [
            _score(row, u, time, domains) if sizes.get(u) == row.components else None
            for u in unknowns
        ]
        for row in chosen
    ]
    partner = {chosen[i].index: unknowns[j] for i, j in assignment(weights)}
    return {
        row.index: partner[leaders[_group_key(row, time)].index]
        for row in rows
        if leaders[_group_key(row, time)].index in partner
    }
