"""What expressions say about shapes and coordinates: the errors raised when they do
not fit together, and `Solver`, what shape inference offers the nodes.

A shape is a `Shape` (see `geometry/coordinates.py`): () for a scalar, (n,) for a
vector, (n, m) for a matrix.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from qewton.equations.geometry import Shape

if TYPE_CHECKING:
    from qewton.equations.expr.base import Expr
    from qewton.equations.expr.leaves import FunctionSymbol


class ShapeError(ValueError):
    """Raised when the arguments of an operator have incompatible shapes."""


class AxisError(ValueError):
    """Raised when an expression or constraint uses coordinates inconsistently."""


class Solver(Protocol):
    """What operators and nodes may ask of shape inference."""

    def known(self, expr: Expr) -> Shape | None:
        """The shape of `expr` if it is already determined, else None."""

    def back(self, expr: Expr, target: Shape) -> None:
        """Record that `expr` has shape `target`."""

    def record(self, symbol: FunctionSymbol, shape: Shape) -> None:
        """Record that the function `symbol`, whose shape is not declared, has
        `shape`; raises ShapeError if it already has another one."""
