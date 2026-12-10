"""Coordinates: config `Variable`s with a positive integer dim, and the time
coordinate `TimeVariable`.

A function depends on a coordinate or a product of coordinates (`x * t`), and a
derivative is taken along one; `coordinate_factors` splits a product into its
coordinates. `value_shape` gives the shape of a value of a variable, e.g. of the
output of a function, and `coordinate_value` checks a value of a coordinate, such as
the position of a slice or a periodic offset.
"""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Real

from qewton.config.variables import Variable

Shape = tuple[int, ...]


class TimeVariable(Variable):
    """The time coordinate: a one-dimensional `Variable`, named "t" by default.

    A problem whose coordinates include a TimeVariable is time dependent in it:
    time derivatives decide the order in time, and a condition on a slice of it is
    an initial condition. A problem has at most one. A coordinate meant as an
    ordinary axis, such as the variable of a memory integral, is a plain `Variable`.

    Args:
        name: The name of the coordinate.
    """

    def __init__(self, name: str = "t"):
        super().__init__(name, dim=1)


def value_shape(dim: int | tuple[int, ...]) -> Shape:
    """The shape of a value of a variable of dimension `dim`: () for 1, (n,) for n,
    and a tuple as given."""
    if isinstance(dim, tuple):
        return dim
    return () if dim == 1 else (dim,)


def coordinate_value(axis: Variable, value: object) -> float | tuple[float, ...]:
    """A value of the coordinate `axis`, e.g. the position of a slice or an offset.

    Args:
        axis: A coordinate.
        value: A number for a one-dimensional coordinate, else a sequence of
            `axis.dim` numbers (Python or numpy).

    Returns:
        float or tuple of float: The value as Python floats.

    Raises:
        TypeError: For a value that is not made of numbers.
        ValueError: For a value of the wrong length.
    """
    entries = list(value) if isinstance(value, (list, tuple)) else [value]
    if not all(isinstance(v, Real) and not isinstance(v, bool) for v in entries):
        raise TypeError(f"A value of {axis.name!r} is made of numbers, got {value!r}.")
    shape = (len(entries),) if isinstance(value, (list, tuple)) else ()
    expected = value_shape(axis.dim)
    if shape != expected:
        needed = f"{expected[0]} numbers" if expected else "a number"
        raise ValueError(f"A value of {axis.name!r} needs {needed}, got {value!r}.")
    numbers = tuple(float(v) for v in entries)
    return numbers if shape else numbers[0]


def coordinates_text(coordinates: Iterable[Variable]) -> str:
    """Coordinates as messages show them: their names, sorted and comma-separated,
    e.g. "t, x"."""
    return ", ".join(sorted(str(coordinate.name) for coordinate in coordinates))


def check_coordinate(variable: object) -> Variable:
    """`variable`, if it can be a coordinate: a Variable with a positive integer dim.

    Raises:
        ValueError: If it is no such Variable.
    """
    if not isinstance(variable, Variable):
        raise ValueError(f"A coordinate is a Variable, got {type(variable).__name__}.")
    if not isinstance(variable.dim, int) or variable.dim < 1:
        raise ValueError(
            f"The coordinate {variable.name!r} needs a positive integer dim, got "
            f"dim={variable.dim!r}."
        )
    return variable


def check_coordinate_product(variable: object) -> Variable:
    """`variable`, if it is a coordinate or a product of coordinates such as x * t.

    Raises:
        ValueError: If it is neither.
    """
    check_coordinate(variable)
    if any(leaf.dim != 1 for leaf in variable.leaves):  # type: ignore[union-attr]
        raise ValueError(
            f"{variable.name!r} is no coordinate or product of coordinates."  # type: ignore
        )
    return variable  # type: ignore[return-value]


def coordinate_factors(variable: Variable) -> tuple[Variable, ...]:
    """The coordinates a product is made of, (x, t) for x * t and (x,) for x; a
    component such as x_1 stands for its coordinate x."""
    return tuple(dict.fromkeys(quantity.whole for quantity in variable.quantities))
