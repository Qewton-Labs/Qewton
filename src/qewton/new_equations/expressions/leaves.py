"""The leaves of the expression tree: functions, coordinates, constants, and the
normals and tangents of boundaries."""

from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass
from numbers import Integral
from typing import ClassVar

from qewton.config.variables import Variable, nested_numbers
from qewton.new_equations.expressions.base import Expr
from qewton.new_equations.expressions.derivatives import Path
from qewton.new_equations.expressions.errors import ShapeError
from qewton.new_equations.expressions.linearity import Linearity
from qewton.new_equations.expressions.notation import Precedence, number_text
from qewton.new_equations.geometry.sets import (
    SetNode,
    check_coordinate,
    check_coordinate_product,
    check_set,
)


# Subclasses implement _shape and __str__.
class Leaf(Expr):  # pylint: disable=abstract-method
    """An expression without sub-expressions; it depends on no function unless it is
    one.

    Notes:
        Subclasses implement `_shape` and `__str__`.
    """

    def children(self) -> tuple[Expr, ...]:
        return ()

    def with_children(self, new: tuple[Expr, ...]) -> Expr:
        if new:
            raise ValueError(f"{type(self).__name__} has no sub-expressions.")
        return self

    def linearity(self, functions: Collection[FunctionSymbol]) -> Linearity:
        return Linearity.NONE


@dataclass(frozen=True, eq=False)
class FunctionSymbol(Leaf):
    """A function such as u or f; two symbols are different functions even if
    named alike.

    Args:
        variable: The name and output of the function: dim 1 for a scalar, n for a
            vector of n components, a tuple for a matrix.
        inputs: The coordinates the function depends on, a coordinate or a product
            such as x * t in the order of its input layout; None for a constant.

    Attributes:
        variable (Variable): The name and output.
        inputs (Variable or None): The coordinates it depends on.
        name (str): The name of `variable`.

    Raises:
        TypeError: If `variable` or `inputs` is no Variable.
        ValueError: For an output without positive dims, or inputs that are no
            coordinates.
    """

    variable: Variable
    inputs: Variable | None

    def __post_init__(self):
        if not isinstance(self.variable, Variable):
            raise TypeError(f"Expected a Variable, got {type(self.variable).__name__}.")
        shape = self.variable.value_shape
        if shape is None or any(size < 1 for size in shape):
            raise ValueError(
                f"The function {self.variable.name!r} needs an output dim of positive "
                f"sizes, e.g. Variable({self.variable.name!r}, dim=1); got "
                f"dim={self.variable.dim!r}."
            )
        if self.inputs is not None:
            if not isinstance(self.inputs, Variable):
                raise TypeError(
                    "The inputs are a coordinate or a product such as x * t, got "
                    f"{type(self.inputs).__name__}."
                )
            check_coordinate_product(self.inputs)
        super().__post_init__()

    @property
    def name(self) -> str:
        return str(self.variable.name)

    def symbols(self) -> tuple[FunctionSymbol, ...]:
        return (self,)

    def derivative_paths(self) -> Iterator[tuple[FunctionSymbol, Path]]:
        yield self, ()

    def _shape(self) -> tuple[int, ...]:
        return self.variable.value_shape  # type: ignore[return-value]

    def _free_coordinates(self) -> frozenset[Variable]:
        if self.inputs is None:
            return frozenset()
        return frozenset(q.quantity for q in self.inputs.quantities)

    def linearity(self, functions: Collection[FunctionSymbol]) -> Linearity:
        return Linearity.LINEAR if self in functions else Linearity.NONE

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Coord(Leaf):
    """The coordinate function x -> x_i: component `component` (from 0) of the
    coordinate `variable`. A component variable such as `x[1]` is stored as its
    coordinate and position, so `Coord(x[1], 0) == Coord(x, 1)`.

    Args:
        variable: A coordinate, or a component of one.
        component: The component, from 0.

    Attributes:
        variable (Variable): The coordinate.
        component (int): The component, from 0.

    Raises:
        TypeError: For a component that is no integer.
        ValueError: For a variable that is no coordinate, or a component out of
            range.
    """

    variable: Variable
    component: int

    def __post_init__(self):
        check_coordinate(self.variable)
        if not isinstance(self.component, Integral) or isinstance(self.component, bool):
            raise TypeError(
                f"Expected an integer component, got {type(self.component).__name__}."
            )
        if not 0 <= self.component < self.variable.dim:  # type: ignore[operator]
            raise ValueError(
                f"Component {self.component} is out of range for {self.variable.name!r} "
                f"of dim {self.variable.dim}."
            )
        coordinate = self.variable.quantity
        offset = next(
            (i for i, c in enumerate(coordinate.children) if c is self.variable), 0
        )
        object.__setattr__(self, "variable", coordinate)
        object.__setattr__(self, "component", offset + int(self.component))
        super().__post_init__()

    def _shape(self) -> tuple[int, ...]:
        return ()

    def _free_coordinates(self) -> frozenset[Variable]:
        return frozenset({self.variable})

    def __str__(self) -> str:
        if self.variable.is_leaf:
            return str(self.variable.name)
        return str(self.variable.children[self.component].name)


@dataclass(frozen=True)
class Const(Leaf):
    """A number, vector or matrix of fixed values, e.g. 1.0 or (0, -9.81).

    Constants compare by value. Data given later, such as a coefficient matrix, is a
    `FunctionSymbol` instead.

    Args:
        value: A number, or (nested) lists or tuples of numbers; Python or numpy
            numbers.

    Attributes:
        value (float or tuple): The value, as nested tuples of floats.
        is_zero (bool): Whether every entry is zero.

    Raises:
        TypeError: For a value that is not made of numbers.
        ValueError: For a ragged or empty value.
    """

    value: float | tuple

    def __post_init__(self):
        value, shape = nested_numbers(self.value)
        if 0 in shape:
            raise ValueError("A constant vector or matrix cannot be empty.")
        object.__setattr__(self, "value", value)
        super().__post_init__()

    @classmethod
    def identity(cls, n: int) -> Const:
        """The n × n identity matrix.

        Args:
            n: The size.

        Returns:
            Const: The matrix.
        """
        return cls(tuple(tuple(float(i == j) for j in range(n)) for i in range(n)))

    def _shape(self) -> tuple[int, ...]:
        return nested_numbers(self.value)[1]

    @property
    def number(self) -> float | None:
        return None if isinstance(self.value, tuple) else self.value

    @property
    def is_zero(self) -> bool:
        return set(_entries(self.value)) == {0.0}

    def linearity(self, functions: Collection[FunctionSymbol]) -> Linearity:
        return Linearity.ZERO if self.is_zero else Linearity.NONE

    @property
    def signed(self) -> bool:
        number = self.number
        return number is not None and number < 0

    @property
    def precedence(self) -> Precedence:
        return Precedence.PREFIX if self.signed else Precedence.ATOM

    def unsigned_text(self) -> str:
        return number_text(-self.value) if self.signed else str(self)  # type: ignore

    def __str__(self) -> str:
        return number_text(self.value)


def _entries(value: float | tuple) -> Iterator[float]:
    # The numbers of a nested value.
    if isinstance(value, tuple):
        for item in value:
            yield from _entries(item)
    else:
        yield value


@dataclass(frozen=True)
class FrameVector(Leaf):
    """A unit vector field on a boundary or an interface `of`: its normal or a
    tangent.

    Args:
        of: A boundary, an interface, or a part of either, in one coordinate.

    Attributes:
        of (SetNode): The set.
        symbol (str): The symbol of the vector, e.g. "n".

    Raises:
        ValueError: For a set without normal.
        ShapeError: For a set in more than one coordinate.

    Notes:
        Subclasses set `symbol`.
    """

    symbol: ClassVar[str]

    of: SetNode

    def __post_init__(self):
        check_set(self.of)
        if not self.of.has_normal:
            raise ValueError(
                f"{type(self).__name__} lives on a boundary, an interface or a part of "
                f"either, not on {self.of}."
            )
        super().__post_init__()

    def _shape(self) -> tuple[int, ...]:
        coordinates = self.of.coordinates
        if len(coordinates) != 1:
            raise ShapeError(
                f"{type(self).__name__} of {self.of} needs a set in one coordinate, "
                f"got {len(coordinates)}."
            )
        return (coordinates[0].dim,)  # type: ignore[return-value]

    def _free_coordinates(self) -> frozenset[Variable]:
        return self.of.free_coordinates

    def __str__(self) -> str:
        return f"{self.symbol}_{{{self.of}}}"


@dataclass(frozen=True)
class Normal(FrameVector):
    """The outward unit normal of a boundary, or of an interface from its first
    side into its second."""

    symbol: ClassVar[str] = "n"


@dataclass(frozen=True)
class Tangent(FrameVector):
    """The unit tangent of the boundary of a two-dimensional domain: the normal
    turned counterclockwise, (-n₂, n₁). Elsewhere `tangential(v, n)` gives the
    tangential part of a vector."""

    symbol: ClassVar[str] = "τ"

    def _shape(self) -> tuple[int, ...]:
        shape = super()._shape()
        if shape != (2,):
            raise ShapeError(
                f"A tangent exists on the boundary of a two-dimensional domain only, "
                f"not in {shape[0]} dimensions; use tangential(v, n) instead."
            )
        return shape


def as_expr(value: object) -> Expr:
    """`value` as an expression: an expression itself, a constant for numbers and
    (nested) lists or tuples of them, the coordinate function for a one-dimensional
    coordinate or a component such as `x[0]`.

    Args:
        value: The value.

    Returns:
        Expr: The expression.

    Raises:
        TypeError: For anything else.
    """
    if isinstance(value, Expr):
        return value
    if isinstance(value, Variable):
        if value.dim != 1:
            raise TypeError(
                f"The coordinate {value.name!r} has dim {value.dim!r}; use one of its "
                "components, e.g. x[0]."
            )
        return Coord(value, 0)
    return Const(value)  # type: ignore[arg-type]
