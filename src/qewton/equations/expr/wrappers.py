"""Nodes that wrap one expression: evaluate it on a set, integrate it, shift it, or
take one of its components."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace

from qewton.config.variables import Variable
from qewton.equations.expr.base import Coordinates, Expr, SymbolShapes
from qewton.equations.expr.leaves import Const, FunctionSymbol, as_expr
from qewton.equations.expr.linearity import Linearity
from qewton.equations.expr.shapes import AxisError, ShapeError, Solver
from qewton.equations.geometry import (
    SetNode,
    Shape,
    check_coordinate,
    check_set,
    coordinates_text,
    value_shape,
)
from qewton.equations.scalars import is_integer, is_real


@dataclass(frozen=True)
class Wrapper(Expr):
    """A node around one sub-expression `expr`, the first field of every subclass.

    By default it has the shape of `expr` and passes a known shape on to it; the
    coordinates and the linearity follow `expr` through the defaults of `Expr`.
    """

    expr: Expr

    def __post_init__(self):
        if not isinstance(self.expr, Expr):
            raise TypeError(f"Expected an expression, got {type(self.expr).__name__}.")

    def children(self) -> tuple[Expr, ...]:
        return (self.expr,)

    def with_children(self, new: tuple[Expr, ...]) -> Expr:
        return replace(self, expr=new[0])  # type: ignore[type-var]

    def _shape(self, shapes: SymbolShapes) -> Shape | None:
        return self.expr.shape_with(shapes)

    def require_shape(self, target: Shape, solver: Solver) -> None:
        self.expr.require_shape(target, solver)


@dataclass(frozen=True)
class Restrict(Wrapper):
    """`expr` evaluated on the set `on`, e.g. the trace of u on Gamma_D."""

    on: SetNode

    def __post_init__(self):
        super().__post_init__()
        check_set(self.on)

    def sets(self) -> tuple[SetNode, ...]:
        return (self.on,)

    def _free_coordinates(self) -> Coordinates:
        # A slice fixes its coordinate; any other set keeps the coordinates.
        return self.expr.free_coordinates - self.on.sliced_coordinates


@dataclass(frozen=True)
class Integral(Wrapper):
    """The integral of `expr` over the set `over`, e.g. the mean of a pressure."""

    over: SetNode

    def __post_init__(self):
        super().__post_init__()
        check_set(self.over)

    def sets(self) -> tuple[SetNode, ...]:
        return (self.over,)

    def _free_coordinates(self) -> Coordinates:
        return self.expr.free_coordinates - self.over.coordinates

    def _couples_along(self, unknowns: Collection[FunctionSymbol]) -> frozenset[Variable]:
        # The integrand couples the points of `over` along the coordinates an
        # unknown in it depends on.
        return frozenset(
            axis.quantity
            for symbol in self.expr.symbols()
            if symbol in unknowns
            for axis in symbol.free_coordinates & self.over.coordinates
        )


@dataclass(frozen=True)
class Shift(Wrapper):
    """`expr` evaluated at a shifted coordinate: u(t - 1), or u(x + (L, 0)).

    `axis` is a coordinate and `offset` is how far it moves: a number for a
    one-dimensional axis, a vector for a multi-component one. The offset is the same
    everywhere, so it may be a constant or a constant function such as a delay tau,
    but not depend on any coordinate. Delays and periodic conditions use this.
    """

    axis: Variable
    offset: Expr

    def __post_init__(self):
        super().__post_init__()
        check_coordinate(self.axis)
        object.__setattr__(self, "offset", as_expr(self.offset))
        if self.offset.free_coordinates:
            raise ValueError(
                "A shift offset must be constant: it cannot depend on "
                f"{coordinates_text(self.offset.free_coordinates)}."
            )
        self._check()

    @property
    def is_advance(self) -> bool:
        """Whether the shift looks ahead along its axis: a positive number as the
        offset, as in u(t + 1)."""
        match self.offset:
            case Const(value=value):
                return is_real(value) and value > 0
        return False

    @property
    def offset_shape(self) -> Shape:
        """The shape the offset needs: a number for a one-dimensional axis, a vector
        of its length otherwise."""
        return value_shape(self.axis.dim)  # type: ignore[return-value]

    def coordinates(self) -> tuple[Variable, ...]:
        return (self.axis.quantity,)

    def children(self) -> tuple[Expr, ...]:
        return (self.expr, self.offset)

    def with_children(self, new: tuple[Expr, ...]) -> Expr:
        return Shift(new[0], self.axis, new[1])

    def _shape(self, shapes: SymbolShapes) -> Shape | None:
        offset = self.offset.shape_with(shapes)
        expected = self.offset_shape
        if offset is not None and offset != expected:
            raise ShapeError(
                f"In {self}: the offset needs shape {expected}, got {offset}."
            )
        return self.expr.shape_with(shapes)

    def _free_coordinates(self) -> Coordinates:
        operand = self.expr.free_coordinates
        axis = self.axis.quantity
        if axis not in operand:
            raise AxisError(
                f"Cannot shift along {axis.name!r}: {self.expr} depends on "
                f"{{{coordinates_text(operand)}}}."
            )
        return operand

    def linearity(self, unknowns: frozenset[FunctionSymbol]) -> Linearity:
        # A delay that depends on an unknown makes the term nonlinear.
        if self.offset.linearity(unknowns) is not Linearity.NONE:
            return Linearity.NONLINEAR
        return self.expr.linearity(unknowns)

    def _couples_along(self, unknowns: Collection[FunctionSymbol]) -> frozenset[Variable]:
        if self.expr.contains(unknowns):
            return frozenset({self.axis.quantity})
        return frozenset()

    def require_operand_shapes(self, solver: Solver) -> None:
        self.offset.require_shape(self.offset_shape, solver)


@dataclass(frozen=True)
class Index(Wrapper):
    """Component `index` of the first output axis of `expr`: u[0], or A[0][1].

    It removes the leading axis of the shape, so a vector gives a scalar and a matrix
    gives a row. The component must exist, which is checked once the shape is known.
    Several axes are indexed one after another, and `A[0, 1]` builds that chain.
    """

    index: int

    def __post_init__(self):
        super().__post_init__()
        if not is_integer(self.index):
            raise TypeError(
                f"Expected an integer index, got {type(self.index).__name__}."
            )
        object.__setattr__(self, "index", int(self.index))
        if self.index < 0:
            raise ValueError(f"Component indices count from 0, got {self.index}.")
        self._check()

    def _shape(self, shapes: SymbolShapes) -> Shape | None:
        operand = self.expr.shape_with(shapes)
        if operand is None:
            return None
        if not operand:
            raise ShapeError(
                f"Cannot take component {self.index} of the scalar {self.expr}."
            )
        if self.index >= operand[0]:
            raise ShapeError(
                f"Component {self.index} is out of range for {self.expr} of shape "
                f"{operand}."
            )
        return operand[1:]

    def require_shape(self, target: Shape, solver: Solver) -> None:
        """Nothing follows: a component does not say how many components there are."""
