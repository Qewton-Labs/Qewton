"""Coordinates are config `Variable`s with a positive integer dim; the time
coordinate is a `TimeVariable`.

What a variable is made of comes from `Variable` itself: `x[0].quantity` is x, and
`(x * t).quantities` is (x, t). This module adds what the equations require of a
variable: `coordinate_factors`, which stands each component for its coordinate,
`value_shape`, the shape of a value of a variable, and `coordinates_text`, the form
messages print coordinates in.
"""

from __future__ import annotations

from collections.abc import Iterable

from qewton.config.variables import Variable

Shape = tuple[int, ...]


class TimeVariable(Variable):
    """The time coordinate: a one-dimensional `Variable`, named "t" by default.

        t = TimeVariable()
        u = FunctionSymbol(Variable("u", dim=1), x * t)

    A problem whose coordinates include a TimeVariable is time dependent in it (see
    `Problem.time`): time derivatives decide the type of an equation, conditions on
    a time slice are initial conditions, and constraints without time are lifted to
    hold at every time. A problem has at most one. A coordinate meant as an ordinary
    axis, such as t in a space-time formulation or the variable s of a memory
    integral over past times, is a plain `Variable`.
    """

    def __init__(self, name: str = "t"):
        super().__init__(name, dim=1)


def value_shape(dim: int | tuple[int, ...] | None) -> Shape | None:
    """The shape of a value whose Variable has dimension `dim`: () for 1, (n,) for n,
    a tuple as given, and None for an undeclared dimension."""
    if dim is None:
        return None
    if isinstance(dim, tuple):
        return dim
    return () if dim == 1 else (dim,)


def coordinates_text(coordinates: Iterable[Variable]) -> str:
    """Coordinates as messages show them: their names, sorted and comma-separated,
    e.g. "t, x"."""
    return ", ".join(sorted(str(coordinate.name) for coordinate in coordinates))


def check_coordinate(var: object) -> Variable:
    """Return `var` if it can be a coordinate, otherwise raise ValueError.

    Missing dims and tuple dims (several coordinates at once) are rejected.
    """
    if not isinstance(var, Variable):
        raise ValueError(f"Expected a Variable, got {type(var).__name__}.")
    if not isinstance(var.dim, int) or var.dim < 1:
        raise ValueError(
            f"Coordinate {var.name!r} needs a positive integer dim, got dim={var.dim!r}."
        )
    return var


def check_coordinate_product(var: object) -> Variable:
    """Return `var` if it is one coordinate or a product of coordinates, e.g. x * t.

    The leaves are the coordinate components, in order. Anything else raises ValueError.
    """
    if not isinstance(var, Variable):
        raise ValueError(f"Expected a Variable, got {type(var).__name__}.")
    if not isinstance(var.dim, int) or var.dim < 1:
        raise ValueError(f"{var.name!r} is not a coordinate or a product of coordinates.")
    if any(leaf.dim != 1 for leaf in var.leaves):
        raise ValueError(f"{var.name!r} is not a coordinate or a product of coordinates.")
    return var


def coordinate_factors(var: Variable) -> tuple[Variable, ...]:
    """The coordinates a product is made of: (x, t) for x * t, and (x,) for x.

    A component such as x_1 stands for its coordinate x.
    """
    return tuple(quantity.quantity for quantity in var.quantities)
