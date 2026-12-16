"""`Apply`: an operator from the registry (`ops.py`) applied to its arguments."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from qewton.config.variables import Variable
from qewton.equations.expr.base import Coordinates, Expr, SymbolShapes
from qewton.equations.expr.derivatives import Differentiation
from qewton.equations.expr.linearity import OpLinearity
from qewton.equations.expr.ops import Operator
from qewton.equations.expr.shapes import AxisError, ShapeError, Solver
from qewton.equations.geometry import (
    Shape,
    check_coordinate_product,
    coordinate_factors,
    coordinates_text,
)


@dataclass(frozen=True)
class Apply(Expr):
    """An operator applied to its arguments, e.g. grad(u, x) or u + 1.

    `args` are the expression arguments in order. An operator that differentiates
    has one more argument at the end: the coordinates it differentiates along, a
    coordinate product, e.g. x or x * t.
    What it does with shapes, orders and linearity is up to its `Operator`.
    """

    op: Operator
    args: tuple[Expr | Variable, ...]

    def __post_init__(self):
        if not isinstance(self.op, Operator):
            raise TypeError(f"Expected an Operator, got {type(self.op).__name__}.")
        arity = self.op.arity
        expected = arity + (1 if self.op.differentiates else 0)
        if len(self.args) != expected:
            raise ValueError(
                f"{self.op.name} takes {expected} arguments, got {len(self.args)}."
            )
        for arg in self.args[:arity]:
            if not isinstance(arg, Expr):
                raise TypeError(
                    f"{self.op.name} takes expressions, got {type(arg).__name__}."
                )
        if self.op.differentiates:
            check_coordinate_product(self.args[arity])
        self._check()

    @property
    def operands(self) -> tuple[Expr, ...]:
        """The expression arguments, without the derivative coordinates."""
        return self.args[: self.op.arity]  # type: ignore[return-value]

    @property
    def along(self) -> Variable | None:
        """The coordinates differentiated along, e.g. x for grad(u, x), or None."""
        return self.args[self.op.arity] if self.op.differentiates else None  # type: ignore

    def coordinates(self) -> tuple[Variable, ...]:
        return () if self.along is None else coordinate_factors(self.along)

    def children(self) -> tuple[Expr, ...]:
        return self.operands

    def with_children(self, new: tuple[Expr, ...]) -> Expr:
        # The derivative coordinates are not expressions and stay where they are.
        rest = () if self.along is None else (self.along,)
        return Apply(self.op, tuple(new) + rest)

    def _shape(self, shapes: SymbolShapes) -> Shape | None:
        operand_shapes = tuple(arg.shape_with(shapes) for arg in self.operands)
        if any(shape is None for shape in operand_shapes):
            return None
        try:
            return self.op.result_shape(operand_shapes, self.along)  # type: ignore
        except ShapeError as error:
            raise ShapeError(f"In {self}: {error}") from error

    def _free_coordinates(self) -> Coordinates:
        result = super()._free_coordinates()
        if self.along is not None:
            missing = frozenset(coordinate_factors(self.along)) - result
            if missing:
                raise AxisError(
                    f"Cannot differentiate along {{{coordinates_text(missing)}}} in "
                    f"{self}: the operand depends on {{{coordinates_text(result)}}}, so "
                    "the derivative is zero."
                )
        return result

    def signed_terms(self, sign: int = 1) -> Iterator[tuple[Expr, int]]:
        summands = self.op.summands(self.operands)
        if not summands:
            yield self, sign
            return
        for term, term_sign in summands:
            yield from term.signed_terms(sign * term_sign)

    def expanded(self) -> Expr:
        # pylint: disable-next=assignment-from-none
        expansion = self.op.expansion(self.operands, self.along)
        return self if expansion is None else expansion

    def differentiation(self) -> Differentiation | None:
        if not self.op.differentiates:
            return None
        return Differentiation(self.op.order, frozenset(self.coordinates()))

    @property
    def combines(self) -> OpLinearity:
        return self.op.linearity

    def require_shape(self, target: Shape, solver: Solver) -> None:
        try:
            self.op.infer_operands(self.operands, self.along, target, solver)
        except ShapeError as error:
            raise ShapeError(f"In {self}: {error}") from error

    def require_operand_shapes(self, solver: Solver) -> None:
        self.op.require_operands(self.operands, solver)
