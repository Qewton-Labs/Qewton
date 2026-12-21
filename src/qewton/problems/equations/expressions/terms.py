"""Expressions as sums of terms, so that an expression has one form however it is
written: `TermSum.of(expr)` gives Σ cᵢ·tᵢ, each term a number times a product of
factors.

The form follows from what the nodes declare:

- composite nodes are expanded first, e.g. lap(u, x) to div(grad(u, x), x) and u**2
  to u * u;
- numbers become coefficients, zero constants vanish;
- sums and negations add their children with their signs;
- products multiply the terms of their operands, so that their factors join;
- a node linear in its first child is applied to each term of it; a scalar factor
  that varies with none of the coordinates the node acts along leaves it, as nu
  leaves div(nu * grad(u, x), x), and a term without other factors becomes the
  node's image of a constant (0 for a derivative);
- a multilinear node such as dot is applied to each pair of terms of its operands,
  whose scalar factors leave it, and a commutative one orders its operands;
- anything else is a factor of its own, with its children in this form.

Terms with the same factors are added, those with coefficient zero dropped, and the
terms put in order (see `Term.sort_key`). A node is applied term by term only where
every term has the node's operand shape; a sum that broadcasts a scalar keeps the
node whole.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import reduce
from typing import ClassVar

from qewton.config.variables import Variable
from qewton.problems.equations.expressions.base import Expr
from qewton.problems.equations.expressions.leaves import Const, as_expr
from qewton.problems.equations.expressions.linearity import OpLinearity
from qewton.problems.equations.expressions.operators import add, mul, neg


@dataclass(frozen=True)
class Term:
    """coefficient · factor₁ ⋯ factorₖ, the factors in canonical order: the scalar
    ones by their text, a non-scalar one last.

    Args:
        coefficient: The number in front, kept to `DIGITS` significant digits.
        factors: The factors; none for a constant.

    Attributes:
        coefficient (float): The number in front.
        factors (tuple of Expr): The factors.
        core (Expr or None): The non-scalar factor; None for a scalar term.
        scalars (tuple of Expr): The scalar factors.
        shape (tuple of int): The shape of the term.
        order (int): The highest derivative order of a function in the term.
        expr (Expr): The term as an expression.
        DIGITS (int): The significant digits of a coefficient.
    """

    DIGITS: ClassVar[int] = 12

    coefficient: float
    factors: tuple[Expr, ...] = ()

    def __post_init__(self):
        object.__setattr__(
            self, "coefficient", float(f"{self.coefficient:.{self.DIGITS}g}")
        )
        ordered = sorted(self.factors, key=lambda f: (f.shape != (), str(f)))
        object.__setattr__(self, "factors", tuple(ordered))

    @property
    def core(self) -> Expr | None:
        if self.factors and self.factors[-1].shape != ():
            return self.factors[-1]
        return None

    @property
    def scalars(self) -> tuple[Expr, ...]:
        return self.factors if self.core is None else self.factors[:-1]

    @property
    def shape(self) -> tuple[int, ...]:
        return () if self.core is None else self.core.shape

    @property
    def order(self) -> int:
        paths = (path for f in self.factors for _, path in f.derivative_paths())
        return max((sum(step.order for step in path) for path in paths), default=0)

    @property
    def expr(self) -> Expr:
        if not self.factors:
            return Const(self.coefficient)
        product = reduce(mul, self.factors)
        if self.coefficient == 1:
            return product
        if self.coefficient == -1:
            return neg(product)
        return mul(self.coefficient, product)

    def times(self, other: Term) -> Term:
        """The product of this term and `other`.

        Args:
            other: The other term.

        Returns:
            Term: The product.
        """
        return Term(self.coefficient * other.coefficient, self.factors + other.factors)

    def scaled(self, value: float) -> Term:
        """This term times the number `value`.

        Args:
            value: The number.

        Returns:
            Term: The scaled term.
        """
        return Term(self.coefficient * value, self.factors)

    def split(self, along: frozenset[Variable]) -> tuple[Term, tuple[Expr, ...]]:
        """The part of this term that can leave a node acting along `along`, and the
        factors that stay inside it.

        Args:
            along: The coordinates the node acts along.

        Returns:
            tuple: The coefficient with the scalar factors that vary with none of
                `along`, then the other factors.
        """
        leaving = tuple(f for f in self.scalars if not f.free_coordinates & along)
        staying = tuple(f for f in self.factors if f not in leaving)
        return Term(self.coefficient, leaving), staying

    def sort_key(self) -> tuple:
        """The key that orders terms: highest derivative order first, then terms
        with functions, then more factors first, then by text; constants last.

        Returns:
            tuple: The key.
        """
        has_functions = any(f.symbols() for f in self.factors)
        text = "·".join(str(f) for f in self.factors)
        return (-self.order, not has_functions, -len(self.factors), text)


@dataclass(frozen=True)
class TermSum:
    """Σ cᵢ·tᵢ: terms with distinct factors and nonzero coefficients, in canonical
    order (see `Term.sort_key`).

    Args:
        terms: The terms; terms with the same factors are added.

    Attributes:
        terms (tuple of Term): The terms.
        leading (Term or None): The first term; None for the sum zero.
        expr (Expr): The sum as an expression.
        TOLERANCE (float): The coefficients below which a term counts as zero.
    """

    TOLERANCE: ClassVar[float] = 1e-12

    terms: tuple[Term, ...] = ()

    def __post_init__(self):
        total: dict[tuple[Expr, ...], float] = {}
        for term in self.terms:
            total[term.factors] = total.get(term.factors, 0.0) + term.coefficient
        combined = (Term(c, factors) for factors, c in total.items())
        kept = (term for term in combined if abs(term.coefficient) > self.TOLERANCE)
        object.__setattr__(self, "terms", tuple(sorted(kept, key=Term.sort_key)))

    @classmethod
    def of(cls, expr: Expr) -> TermSum:
        """The sum of terms of `expr` (see the module docstring).

        Args:
            expr: The expression.

        Returns:
            TermSum: Its terms.
        """
        expr = _fully_expanded(expr)
        if expr.is_zero:
            return cls()
        if expr.number is not None:
            return cls((Term(expr.number),))
        return cls._of_node(expr)

    @classmethod
    def _of_node(cls, expr: Expr) -> TermSum:
        # The terms of an expanded expression that is no number, by what it declares.
        summands = expr.summands()
        if summands is not None:
            return cls.sum(cls.of(child).scaled(sign) for child, sign in summands)
        if expr.multiplies:
            first, second = (cls.of(child) for child in expr.children())
            return first.times(second)
        if expr.children() and expr.combines is OpLinearity.LINEAR:
            return cls._linear(expr)
        if expr.combines is OpLinearity.MULTILINEAR:
            return cls._multilinear(expr)
        return cls._whole(expr)

    @classmethod
    def sum(cls, sums: Iterable[TermSum]) -> TermSum:
        """The sum of `sums`.

        Args:
            sums: The sums to add.

        Returns:
            TermSum: Their sum.
        """
        return cls(tuple(term for found in sums for term in found.terms))

    @classmethod
    def _factor(cls, expr: Expr) -> TermSum:
        # `expr` as one factor.
        return cls((Term(1.0, (expr,)),))

    @classmethod
    def _whole(cls, expr: Expr) -> TermSum:
        # `expr` as one factor, with its children in this form.
        children = tuple(cls.of(child).expr for child in expr.children())
        return cls._factor(expr.with_children(children) if children else expr)

    @classmethod
    def _linear(cls, expr: Expr) -> TermSum:
        # A node linear in its first child, applied to each term of that child.
        operand, *parameters = expr.children()
        inner = cls.of(operand)
        if any(term.shape != operand.shape for term in inner.terms):
            return cls._whole(expr)
        rest = tuple(cls.of(parameter).expr for parameter in parameters)
        found = []
        for term in inner.terms:
            outside, staying = term.split(expr.acts_along)
            if staying:
                applied = expr.with_children((Term(1.0, staying).expr, *rest))
                found.append(cls((outside,)).times(cls._factor(applied)))
            else:
                found.append(cls((outside,)).times(cls._image_of_constant(expr)))
        return cls.sum(found)

    @classmethod
    def _image_of_constant(cls, expr: Expr) -> TermSum:
        # What a linear node gives for the constant 1: a number, or one factor.
        image = as_expr(expr.of_constant())
        if image.number is not None:
            return cls((Term(image.number),))
        return cls._factor(image)

    @classmethod
    def _multilinear(cls, expr: Expr) -> TermSum:
        # A pointwise node of two operands, applied to each pair of their terms.
        first, second = (cls.of(child) for child in expr.children())
        if any(term.core is None for term in first.terms + second.terms):
            return cls._whole(expr)
        found = []
        for a in first.terms:
            for b in second.terms:
                cores = (a.core, b.core)
                if expr.commutative:
                    cores = tuple(sorted(cores, key=str))
                outside = Term(a.coefficient * b.coefficient, a.scalars + b.scalars)
                found.append(
                    cls((outside,)).times(cls._factor(expr.with_children(cores)))
                )
        return cls.sum(found)

    @property
    def leading(self) -> Term | None:
        return self.terms[0] if self.terms else None

    @property
    def expr(self) -> Expr:
        if not self.terms:
            return Const(0)
        return reduce(add, (term.expr for term in self.terms))

    def scaled(self, value: float) -> TermSum:
        """This sum times the number `value`.

        Args:
            value: The number.

        Returns:
            TermSum: The scaled sum.
        """
        return TermSum(tuple(term.scaled(value) for term in self.terms))

    def times(self, other: TermSum) -> TermSum:
        """The product of this sum and `other`, term by term.

        Args:
            other: The other sum.

        Returns:
            TermSum: The product.
        """
        return TermSum(tuple(a.times(b) for a in self.terms for b in other.terms))

    def minus(self, other: TermSum) -> TermSum:
        """This sum minus `other`.

        Args:
            other: The other sum.

        Returns:
            TermSum: The difference.
        """
        return TermSum.sum((self, other.scaled(-1.0)))

    def with_leading_one(self, keep_sign: bool) -> TermSum:
        """This sum divided by the coefficient of its leading term, or by its
        magnitude where the sign must stay, as for an inequality.

        Args:
            keep_sign: Whether to divide by the magnitude only.

        Returns:
            TermSum: The scaled sum; zero stays zero.
        """
        if self.leading is None:
            return self
        divisor = self.leading.coefficient
        return self.scaled(1.0 / (abs(divisor) if keep_sign else divisor))

    def __str__(self) -> str:
        """The sum in mathematical notation."""
        return str(self.expr)


def _fully_expanded(expr: Expr) -> Expr:
    # The node written with basic operators, expanded until it no longer changes.
    expanded = expr.expanded()
    while expanded is not expr:
        expr, expanded = expanded, expanded.expanded()
    return expr
