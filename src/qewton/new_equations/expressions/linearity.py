"""How an expression depends on given functions (`Linearity`) and how an operator
depends on its arguments (`OpLinearity`)."""

from __future__ import annotations

from collections.abc import Iterable
from enum import Enum
from functools import reduce


class Linearity(str, Enum):
    """How an expression depends on some functions, e.g. the unknowns.

    - ZERO: the expression is the constant 0.
    - NONE: none of the functions occurs, e.g. f or 2.
    - LINEAR: linear in them, e.g. nu·∇u.
    - AFFINE: linear plus a part without them, e.g. u + f.
    - NONLINEAR: anything else, e.g. u·u or sin(u).
    """

    ZERO = "zero"
    NONE = "none"
    LINEAR = "linear"
    AFFINE = "affine"
    NONLINEAR = "nonlinear"

    def __str__(self) -> str:
        return self.value

    @property
    def involved(self) -> bool:
        """Whether one of the functions occurs."""
        return self in (Linearity.LINEAR, Linearity.AFFINE, Linearity.NONLINEAR)

    def plus(self, other: Linearity) -> Linearity:
        """The dependence of a sum of an expression of this and one of `other`.

        Args:
            other: The dependence of the other summand.

        Returns:
            Linearity: The dependence of the sum.
        """
        if self is Linearity.ZERO:
            return other
        if other is Linearity.ZERO:
            return self
        if Linearity.NONLINEAR in (self, other):
            return Linearity.NONLINEAR
        if not self.involved and not other.involved:
            return Linearity.NONE
        if self is other is Linearity.LINEAR:
            return Linearity.LINEAR
        return Linearity.AFFINE

    def times(self, other: Linearity) -> Linearity:
        """The dependence of a product of an expression of this and one of `other`.

        Args:
            other: The dependence of the other factor.

        Returns:
            Linearity: The dependence of the product: a factor without the functions
                scales the other; two factors with them give a nonlinear product.
        """
        if Linearity.ZERO in (self, other):
            return Linearity.ZERO
        if not self.involved:
            return other
        if not other.involved:
            return self
        return Linearity.NONLINEAR


class OpLinearity(str, Enum):
    """How an operator depends on its arguments.

    - LINEAR: linear in all arguments jointly, like a sum or a derivative.
    - MULTILINEAR: linear in each argument alone, like a product.
    - NONLINEAR: neither, like sin.
    """

    LINEAR = "linear"
    MULTILINEAR = "multilinear"
    NONLINEAR = "nonlinear"

    def __str__(self) -> str:
        return self.value

    def of_result(self, arguments: Iterable[Linearity]) -> Linearity:
        """The dependence of the result, from that of each argument.

        Args:
            arguments: The dependence of each argument, in order.

        Returns:
            Linearity: The dependence of the result.
        """
        parts = list(arguments)
        if self is OpLinearity.LINEAR:
            return reduce(Linearity.plus, parts, Linearity.ZERO)
        if self is OpLinearity.MULTILINEAR:
            return reduce(Linearity.times, parts)
        if any(part.involved for part in parts):
            return Linearity.NONLINEAR
        return Linearity.NONE
