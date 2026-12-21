"""`Apply`: an operator applied to its operands."""

from __future__ import annotations

from dataclasses import dataclass

from qewton.config.variables import Variable
from qewton.problems.equations.expressions.base import Expr
from qewton.problems.equations.expressions.derivatives import Differentiation
from qewton.problems.equations.expressions.errors import AxisError, ShapeError
from qewton.problems.equations.expressions.leaves import as_expr
from qewton.problems.equations.expressions.linearity import OpLinearity
from qewton.problems.equations.expressions.notation import Precedence
from qewton.problems.equations.expressions.operators import Operator
from qewton.problems.equations.geometry.sets import (
    check_coordinate_product,
    coordinates_text,
)


@dataclass(frozen=True)
class Apply(Expr):
    """An operator applied to its operands, e.g. grad(u, x) or u + 1; the operator
    decides the shape, the dependence on the operands and the text.

    Args:
        op: The operator.
        operands: Its operands; numbers and one-dimensional coordinates are taken
            as expressions.
        along: For a derivative, the coordinates it is taken along: a coordinate,
            a component of one, or a product such as x * t.

    Attributes:
        op (Operator): The operator.
        operands (tuple of Expr): Its operands.
        along (Variable or None): The coordinates it is taken along.
        along_coordinates (frozenset of Variable): The coordinates `along` is made
            of, x for its component x_1; empty without `along`.

    Raises:
        TypeError: For an operator that is no Operator.
        ValueError: For the wrong number of operands, or `along` missing for a
            derivative or given to another operator.
        ShapeError: If the shapes of the operands do not fit the operator.
        AxisError: For a derivative along a coordinate the operand does not
            depend on.
    """

    op: Operator
    operands: tuple[Expr, ...]
    along: Variable | None = None

    def __post_init__(self):
        if not isinstance(self.op, Operator):
            raise TypeError(f"Expected an Operator, got {type(self.op).__name__}.")
        object.__setattr__(self, "operands", tuple(as_expr(o) for o in self.operands))
        if len(self.operands) != self.op.arity:
            raise ValueError(
                f"{self.op.name} takes {self.op.arity} operands, got "
                f"{len(self.operands)}."
            )
        self._check_along()
        super().__post_init__()

    def _check_along(self) -> None:
        # A derivative needs the coordinates it is taken along; nothing else takes
        # them.
        name = self.op.name
        if self.op.differentiates and self.along is None:
            raise ValueError(
                f"{name} needs the coordinates it is taken along: {name}(u, x)."
            )
        if not self.op.differentiates and self.along is not None:
            raise ValueError(f"{name} takes no coordinates; it does not differentiate.")
        if self.along is not None:
            check_coordinate_product(self.along)

    @property
    def along_coordinates(self) -> frozenset[Variable]:
        if self.along is None:
            return frozenset()
        return frozenset(q.quantity for q in self.along.quantities)

    def children(self) -> tuple[Expr, ...]:
        return self.operands

    def with_children(self, new: tuple[Expr, ...]) -> Expr:
        return Apply(self.op, tuple(new), self.along)

    def _shape(self) -> tuple[int, ...]:
        try:
            return self.op.result_shape(self.operands, self.along)
        except ShapeError as error:
            raise ShapeError(f"In {self}: {error}") from error

    def _free_coordinates(self) -> frozenset[Variable]:
        found = super()._free_coordinates()
        missing = self.along_coordinates - found
        if missing:
            raise AxisError(
                f"In {self}: the operand does not depend on {coordinates_text(missing)}, "
                "so the derivative is zero."
            )
        return found

    @property
    def combines(self) -> OpLinearity:
        return self.op.linearity

    def summands(self) -> tuple[tuple[Expr, int], ...] | None:
        # pylint: disable-next=assignment-from-no-return
        return self.op.summands(self.operands)

    @property
    def multiplies(self) -> bool:
        return self.op.multiplies

    @property
    def commutative(self) -> bool:
        return self.op.commutative

    @property
    def acts_along(self) -> frozenset[Variable]:
        return self.along_coordinates

    def of_constant(self) -> Expr | float:
        return self.op.of_constant()

    def differentiation(self) -> Differentiation | None:
        if not self.op.differentiates:
            return None
        directions = frozenset(self.along.leaves)  # type: ignore[union-attr]
        return Differentiation(self.op.order, self.along_coordinates, directions)

    def expanded(self) -> Expr:
        # pylint: disable-next=assignment-from-no-return
        expansion = self.op.expansion(self.operands, self.along)
        return self if expansion is None else expansion

    def __str__(self) -> str:
        return self.op.text(self.operands, self.along)

    @property
    def precedence(self) -> Precedence:
        return self.op.precedence

    @property
    def signed(self) -> bool:
        return self.op.signed(self.operands)

    def unsigned_text(self) -> str:
        return self.op.unsigned_text(self.operands, self.along)

    def reciprocal_of(self) -> Expr | None:
        return self.op.reciprocal_of(self.operands)
