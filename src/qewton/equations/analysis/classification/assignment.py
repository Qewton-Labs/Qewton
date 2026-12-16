"""Maximum-weight assignment: pairing rows with columns so the total weight is
largest (the Hungarian method)."""

from __future__ import annotations

from collections.abc import Sequence


def assignment(weights: Sequence[Sequence[float | None]]) -> list[tuple[int, int]]:
    """The pairs (row, column) of a maximum-weight assignment; None forbids a pair.

    Every row and column is used at most once. A forbidden pair costs more than any
    assignment gains, so the result has as many allowed pairs as possible, and among
    those the largest total weight.
    """
    rows = len(weights)
    columns = len(weights[0]) if rows else 0
    if not rows or not columns:
        return []
    transpose = rows > columns
    matrix = [list(r) for r in (zip(*weights) if transpose else weights)]
    heaviest = max((abs(w) for r in matrix for w in r if w is not None), default=0.0)
    forbidden = (heaviest + 1.0) * (min(rows, columns) + 1)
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
