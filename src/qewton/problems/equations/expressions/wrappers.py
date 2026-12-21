"""Nodes around one expression: evaluate it on a set, integrate or average it over
one, take its jump across an interface, shift it along a coordinate, or take one of
its components."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace
from numbers import Integral as Integer

from qewton.config.variables import Variable
from qewton.problems.equations.expressions.base import Expr
from qewton.problems.equations.expressions.errors import AxisError, ShapeError
from qewton.problems.equations.expressions.leaves import FunctionSymbol, as_expr
from qewton.problems.equations.expressions.linearity import Linearity
from qewton.problems.equations.expressions.notation import Precedence
from qewton.problems.equations.geometry.sets import (
    Interface,
    SetNode,
    check_coordinate,
    check_set,
    coordinates_text,
)


# Subclasses implement __str__.
@dataclass(frozen=True)
class Wrapper(Expr):  # pylint: disable=abstract-method
    """A node around one expression `expr`, the first field of every subclass; by
    default it has the shape of `expr` and depends linearly on it.

    Args:
        expr: The expression; numbers and one-dimensional coordinates are taken as
            expressions.

    Attributes:
        expr (Expr): The expression.

    Notes:
        Subclasses implement `__str__` and check their own fields before calling
        `__post_init__` of this class.
    """

    expr: Expr

    def __post_init__(self):
        object.__setattr__(self, "expr", as_expr(self.expr))
        super().__post_init__()

    def children(self) -> tuple[Expr, ...]:
        return (self.expr,)

    def with_children(self, new: tuple[Expr, ...]) -> Expr:
        return replace(self, expr=new[0])

    def _shape(self) -> tuple[int, ...]:
        return self.expr.shape


@dataclass(frozen=True)
class Restrict(Wrapper):
    """`expr` evaluated on the set `on`, e.g. the trace of u on Gamma_D; on a slice
    it no longer varies with the sliced coordinate.

    Args:
        expr: The expression.
        on: The set.

    Attributes:
        on (SetNode): The set.
    """

    on: SetNode

    def __post_init__(self):
        check_set(self.on)
        super().__post_init__()

    def _free_coordinates(self) -> frozenset[Variable]:
        return self.expr.free_coordinates - self.on.sliced_coordinates

    @property
    def acts_along(self) -> frozenset[Variable]:
        return frozenset(self.on.coordinates)

    def within(self, where: SetNode) -> Expr:
        return self.expr if where.lies_in(self.on) else self

    def __str__(self) -> str:
        return f"{self.expr.operand_text(Precedence.ATOM)}|_{{{self.on}}}"


@dataclass(frozen=True)
class Integral(Wrapper):
    """The integral of `expr` over the set `over`; it no longer varies with the
    coordinates of `over`.

    Args:
        expr: The integrand.
        over: The set.

    Attributes:
        over (SetNode): The set.
    """

    over: SetNode

    def __post_init__(self):
        check_set(self.over)
        super().__post_init__()

    def _free_coordinates(self) -> frozenset[Variable]:
        return self.expr.free_coordinates - set(self.over.coordinates)

    @property
    def acts_along(self) -> frozenset[Variable]:
        return frozenset(self.over.coordinates)

    @property
    def couples_along(self) -> frozenset[Variable]:
        return self.acts_along

    def of_constant(self) -> Expr | float:
        return Integral(1, self.over)

    @property
    def precedence(self) -> Precedence:
        return Precedence.PREFIX

    def __str__(self) -> str:
        return f"∫_{{{self.over}}} {self.expr.right_operand_text(Precedence.PREFIX)}"


@dataclass(frozen=True)
class Mean(Integral):
    """The average of `expr` over the set `over`: its integral divided by the
    integral of 1."""

    def of_constant(self) -> Expr | float:
        return 1.0

    def expanded(self) -> Expr:
        return Integral(self.expr, self.over) / Integral(1, self.over)

    def __str__(self) -> str:
        return f"mean_{{{self.over}}} {self.expr.right_operand_text(Precedence.PREFIX)}"


@dataclass(frozen=True)
class Jump(Wrapper):
    """The jump of `expr` across the interface `across`: its trace from the second
    side minus its trace from the first.

    Args:
        expr: The expression.
        across: The interface.

    Attributes:
        across (Interface): The interface.

    Raises:
        TypeError: If `across` is no interface.
    """

    across: Interface

    def __post_init__(self):
        if not isinstance(self.across, Interface):
            raise TypeError(
                f"A jump is taken across an interface, got {type(self.across).__name__}."
            )
        super().__post_init__()

    def expanded(self) -> Expr:
        first, second = (
            Restrict(Restrict(self.expr, side), self.across) for side in self.across.sides
        )
        return second - first

    def __str__(self) -> str:
        return f"⟦{self.expr}⟧_{{{self.across}}}"


@dataclass(frozen=True)
class Shift(Wrapper):
    """`expr` evaluated at a shifted coordinate: u(t - 1), or u(x + (1, 0)); delays
    and periodic conditions use it.

    Args:
        expr: The expression.
        axis: The coordinate it shifts, or a component of one.
        offset: How far: a number for an axis of dim 1, else a vector of its dim; a
            constant, or a function without inputs such as a delay tau.

    Attributes:
        axis (Variable): The coordinate it shifts.
        offset (Expr): How far.

    Raises:
        ValueError: For an axis that is no coordinate, or an offset that varies with
            coordinates.
        ShapeError: For an offset of another shape than a value of `axis`.
        AxisError: If `expr` does not vary with `axis`.
    """

    axis: Variable
    offset: Expr

    def __post_init__(self):
        check_coordinate(self.axis)
        object.__setattr__(self, "offset", as_expr(self.offset))
        if self.offset.free_coordinates:
            raise ValueError(
                "A shift is the same everywhere, so its offset cannot vary with "
                f"{coordinates_text(self.offset.free_coordinates)}."
            )
        super().__post_init__()

    def children(self) -> tuple[Expr, ...]:
        return (self.expr, self.offset)

    def with_children(self, new: tuple[Expr, ...]) -> Expr:
        return replace(self, expr=new[0], offset=new[1])

    def _shape(self) -> tuple[int, ...]:
        if self.offset.shape != self.axis.value_shape:
            raise ShapeError(
                f"In {self}: an offset along {self.axis.name!r} needs shape "
                f"{self.axis.value_shape}, got {self.offset.shape}."
            )
        return self.expr.shape

    def _free_coordinates(self) -> frozenset[Variable]:
        found = self.expr.free_coordinates
        if self.axis.quantity not in found:
            raise AxisError(
                f"Cannot shift {self.expr} along {self.axis.name!r}: it varies with "
                f"{{{coordinates_text(found)}}} only."
            )
        return found

    @property
    def acts_along(self) -> frozenset[Variable]:
        return frozenset({self.axis.quantity})

    @property
    def couples_along(self) -> frozenset[Variable]:
        return self.acts_along

    def linearity(self, functions: Collection[FunctionSymbol]) -> Linearity:
        if self.offset.linearity(functions).involved:
            return Linearity.NONLINEAR
        return self.expr.linearity(functions)

    def __str__(self) -> str:
        if self.offset.signed:
            moved = f"{self.axis.name} - {self.offset.unsigned_text()}"
        else:
            moved = (
                f"{self.axis.name} + {self.offset.right_operand_text(Precedence.PRODUCT)}"
            )
        return f"{self.expr.operand_text(Precedence.ATOM)}({moved})"


@dataclass(frozen=True)
class Index(Wrapper):
    """Component `index` of the first axis of `expr`: u[0] of a vector, a row A[0]
    of a matrix.

    Args:
        expr: The expression.
        index: The component, from 0.

    Attributes:
        index (int): The component.

    Raises:
        TypeError: For an index that is no integer.
        ShapeError: For a scalar, or an index out of range.
    """

    index: int

    def __post_init__(self):
        if not isinstance(self.index, Integer) or isinstance(self.index, bool):
            raise TypeError(
                f"Expected an integer index, got {type(self.index).__name__}."
            )
        object.__setattr__(self, "index", int(self.index))
        super().__post_init__()

    def _shape(self) -> tuple[int, ...]:
        shape = self.expr.shape
        if not shape:
            raise ShapeError(f"Cannot take a component of the scalar {self.expr}.")
        if not 0 <= self.index < shape[0]:
            raise ShapeError(
                f"Component {self.index} is out of range for {self.expr} of shape "
                f"{shape}."
            )
        return shape[1:]

    def __str__(self) -> str:
        return f"{self.expr.operand_text(Precedence.ATOM)}[{self.index}]"
