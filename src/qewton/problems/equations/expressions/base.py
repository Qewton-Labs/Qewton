"""`Expr`: the base class of every expression node.

A node class says in its own methods what it is made of and what follows from that:
its children, its shape, the coordinates it varies with, how it depends on given
functions, the derivative it takes, the same node in more basic operators, and its
text. Building a node checks its shape and coordinates at once.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterator
from functools import cached_property
from typing import TYPE_CHECKING

from qewton.config.variables import Variable
from qewton.problems.equations.expressions import operators
from qewton.problems.equations.expressions.derivatives import (
    DerivativeOrders,
    Differentiation,
    Path,
)
from qewton.problems.equations.expressions.linearity import Linearity, OpLinearity
from qewton.problems.equations.expressions.notation import Precedence

if TYPE_CHECKING:
    from qewton.problems.equations.expressions.leaves import FunctionSymbol
    from qewton.problems.equations.geometry.sets import SetNode


# The interface every node answers, so it has many methods.
class Expr(ABC):  # pylint: disable=too-many-public-methods
    """An expression: a side of an equation, or a part of one.

    Expressions are immutable and compare by structure; a function compares by
    identity. Python operators build expressions: `u + 1`, `2 * u`, `u / nu`,
    `u**2`, `-u`, and `u[0]` for a component.

    Attributes:
        shape (tuple of int): The shape of the value: () for a scalar, (n,) for a
            vector, (n, m) for a matrix.
        free_coordinates (frozenset of Variable): The coordinates the value varies
            with, e.g. {x, t}.
        number (float or None): The value of a constant number; None for anything
            else.
        is_zero (bool): Whether the value is zero everywhere: a zero constant.
        multiplies (bool): Whether the value is the product of the children, so
            that their factors join, as for u * v.
        commutative (bool): Whether the two children can be swapped, as for
            inner(A, B).
        acts_along (frozenset of Variable): The coordinates along which a node that
            is linear in its first child combines the values of different points:
            a scalar factor that varies with none of them can leave it, as nu
            leaves grad(nu * u, x). Empty for a node that acts pointwise.
        couples_along (frozenset of Variable): The coordinates along which the node
            couples values at distant points, as an integral or a shift does;
            empty for a local node, such as a derivative or a trace.
        precedence (Precedence): How tightly the expression binds as an operand.
        signed (bool): Whether its text starts with a minus sign, as -u and -2 do.

    Raises:
        ShapeError: If the shapes of the parts do not fit together.
        AxisError: If the parts use coordinates inconsistently.

    Notes:
        Subclasses implement `children`, `with_children`, `_shape` and `__str__`.
        They override `_free_coordinates` if they add or remove coordinates,
        `combines` or `linearity` if they do not depend linearly on their children,
        `differentiation` if they take a derivative, `expanded` if they can be
        written with more basic operators, and `precedence`, `signed` and
        `unsigned_text` if their text needs it. A node that combines its children
        linearly is a sum (`summands`) or linear in its first child, the other
        children being parameters such as the offset of a shift; it overrides
        `acts_along` and `of_constant` where it does not act pointwise, and
        `couples_along` where it is not local.
    """

    def __post_init__(self):
        # Building a node computes its shape and coordinates, which raise if the
        # parts do not fit.
        _ = self.shape
        _ = self.free_coordinates

    # region Structure
    @abstractmethod
    def children(self) -> tuple[Expr, ...]:
        """The direct sub-expressions, without coordinates and sets.

        Returns:
            tuple of Expr: The children, in order.
        """

    @abstractmethod
    def with_children(self, new: tuple[Expr, ...]) -> Expr:
        """This node rebuilt around other sub-expressions.

        Args:
            new: The new children, in the order of `children`.

        Returns:
            Expr: The rebuilt node.
        """

    def walk(self) -> Iterator[Expr]:
        """This node and all its sub-expressions, depth first.

        Yields:
            Expr: The nodes, this one first.
        """
        yield self
        for child in self.children():
            yield from child.walk()

    def transform(self, rewrite: Callable[[Expr], Expr]) -> Expr:
        """This expression rebuilt bottom-up, `rewrite` applied to every node after
        its children; an unchanged tree comes back as the same object.

        Args:
            rewrite: The rewrite of one node.

        Returns:
            Expr: The rewritten expression.
        """
        old = self.children()
        new = tuple(child.transform(rewrite) for child in old)
        same = all(n is o for n, o in zip(new, old))
        return rewrite(self if same else self.with_children(new))

    def symbols(self) -> tuple[FunctionSymbol, ...]:
        """The functions in this expression.

        Returns:
            tuple of FunctionSymbol: The functions, in order of first appearance.
        """
        found = (symbol for child in self.children() for symbol in child.symbols())
        return tuple(dict.fromkeys(found))

    # endregion

    # region Shape and coordinates
    @abstractmethod
    def _shape(self) -> tuple[int, ...]:
        """The shape of the value, from the shapes of the children; raises
        ShapeError if they do not fit."""

    @cached_property
    def shape(self) -> tuple[int, ...]:
        return self._shape()

    def _free_coordinates(self) -> frozenset[Variable]:
        """The coordinates the value varies with: those of the children, unless the
        node adds or removes some."""
        return frozenset().union(*(child.free_coordinates for child in self.children()))

    @cached_property
    def free_coordinates(self) -> frozenset[Variable]:
        return self._free_coordinates()

    # endregion

    @property
    def number(self) -> float | None:
        return None

    @property
    def is_zero(self) -> bool:
        return False

    # region Algebra
    def summands(self) -> tuple[tuple[Expr, int], ...] | None:
        """The children with their signs, if this node is their signed sum.

        Returns:
            tuple or None: Each child with +1 or -1, ((u, 1), (v, -1)) for u - v;
                None for a node that is no sum.
        """
        return None

    @property
    def multiplies(self) -> bool:
        return False

    @property
    def commutative(self) -> bool:
        return False

    @property
    def acts_along(self) -> frozenset[Variable]:
        return frozenset()

    @property
    def couples_along(self) -> frozenset[Variable]:
        return frozenset()

    def of_constant(self) -> Expr | float:
        """What this node, linear in its first child, gives for the constant 1 as
        that child.

        Returns:
            Expr or float: 1 for a node that acts pointwise, 0 for a derivative,
                the integral of 1 for an integral.
        """
        return 1.0

    # endregion

    # region Dependence on functions
    @property
    def combines(self) -> OpLinearity:
        """How this node depends on its children; linearly by default.

        Returns:
            OpLinearity: The dependence.
        """
        return OpLinearity.LINEAR

    def linearity(self, functions: Collection[FunctionSymbol]) -> Linearity:
        """How this expression depends on `functions`, e.g. the unknowns.

        Args:
            functions: The functions.

        Returns:
            Linearity: The dependence.
        """
        parts = [child.linearity(functions) for child in self.children()]
        return self.combines.of_result(parts)

    def nonlocal_coordinates(
        self, functions: Collection[FunctionSymbol]
    ) -> frozenset[Variable]:
        """The coordinates along which this expression couples values of `functions`
        at distant points (see `couples_along`).

        Args:
            functions: The functions, e.g. the unknowns.

        Returns:
            frozenset of Variable: The coordinates; empty if it is local in them.
        """
        found = frozenset().union(
            *(child.nonlocal_coordinates(functions) for child in self.children())
        )
        if self.couples_along and any(s in functions for s in self.symbols()):
            found |= self.couples_along
        return found

    # endregion

    # region Derivatives
    def differentiation(self) -> Differentiation | None:
        """The derivative this node takes of its operands.

        Returns:
            Differentiation or None: The derivative; None for a node that takes
                none.
        """
        return None

    def derivative_paths(self) -> Iterator[tuple[FunctionSymbol, Path]]:
        """Every occurrence of a function in this expression, with the derivatives
        on the path from this node to it.

        Yields:
            tuple: The function, then its derivatives, outermost first.
        """
        step = self.differentiation()  # pylint: disable=assignment-from-none
        above: Path = () if step is None else (step,)
        for child in self.children():
            for symbol, path in child.derivative_paths():
                yield symbol, above + path

    def derivative_orders(self) -> dict[FunctionSymbol, DerivativeOrders]:
        """How often each function in this expression is differentiated, and along
        what (see `DerivativeOrders`).

        Returns:
            dict: The orders of each function, in order of first appearance.
        """
        paths: dict[FunctionSymbol, list[Path]] = {}
        for symbol, path in self.derivative_paths():
            paths.setdefault(symbol, []).append(path)
        return {symbol: DerivativeOrders.of(found) for symbol, found in paths.items()}

    # endregion

    def within(self, where: SetNode) -> Expr:
        """This node as part of a constraint that holds on `where`.

        Args:
            where: The set the constraint holds on.

        Returns:
            Expr: The node itself; for a restriction to a set `where` lies in, its
                expression, since the restriction changes nothing there.
        """
        del where
        return self

    def expanded(self) -> Expr:
        """This node written with more basic operators, e.g. lap(u, x) as
        div(grad(u, x), x); its children stay as they are.

        Returns:
            Expr: The expansion; the node itself if it is basic.
        """
        return self

    # region Text
    @abstractmethod
    def __str__(self) -> str:
        """The expression in mathematical notation, e.g. "-∇_x·(nu·∇_x u)"."""

    @property
    def precedence(self) -> Precedence:
        return Precedence.ATOM

    @property
    def signed(self) -> bool:
        return False

    def unsigned_text(self) -> str:
        """The text without its leading minus sign, for a signed expression: "u"
        for -u, so that u + (-v) reads u - v.

        Returns:
            str: The text; the full text for an expression that is not signed.
        """
        return str(self)

    def reciprocal_of(self) -> Expr | None:
        """The expression this one is the reciprocal of, so that u·v^(-1) reads
        u / v.

        Returns:
            Expr or None: v for v^(-1); None for anything else.
        """
        return None

    def operand_text(self, minimum: Precedence) -> str:
        """The text as an operand that needs at least the precedence `minimum`: in
        parentheses if it binds looser.

        Args:
            minimum: The precedence the operand needs.

        Returns:
            str: The text.
        """
        text = str(self)
        return f"({text})" if self.precedence < minimum else text

    def right_operand_text(self, minimum: Precedence) -> str:
        """The text as the right operand of +, -, · or of a minus sign: as
        `operand_text`, and also in parentheses if it is signed, as in u·(-2).

        Args:
            minimum: The precedence the operand needs.

        Returns:
            str: The text.
        """
        if self.signed and self.precedence >= minimum:
            return f"({self})"
        return self.operand_text(minimum)

    # endregion

    # region Building expressions
    def __add__(self, other: object) -> Expr:
        """The sum `self + other`."""
        return operators.add(self, other)

    def __radd__(self, other: object) -> Expr:
        """The sum `other + self`."""
        return operators.add(other, self)

    def __sub__(self, other: object) -> Expr:
        """The difference `self - other`."""
        return operators.sub(self, other)

    def __rsub__(self, other: object) -> Expr:
        """The difference `other - self`."""
        return operators.sub(other, self)

    def __mul__(self, other: object) -> Expr:
        """The product `self * other`; one factor is a scalar."""
        return operators.mul(self, other)

    def __rmul__(self, other: object) -> Expr:
        """The product `other * self`; one factor is a scalar."""
        return operators.mul(other, self)

    def __truediv__(self, other: object) -> Expr:
        """The quotient `self / other`: the product with the power -1 of `other`."""
        return operators.mul(self, operators.power(other, -1))

    def __rtruediv__(self, other: object) -> Expr:
        """The quotient `other / self`: `other` times the power -1 of `self`."""
        return operators.mul(other, operators.power(self, -1))

    def __pow__(self, other: object) -> Expr:
        """The power `self**other` of a scalar."""
        return operators.power(self, other)

    def __rpow__(self, other: object) -> Expr:
        """The power `other**self` of a scalar."""
        return operators.power(other, self)

    def __neg__(self) -> Expr:
        """The negation `-self`."""
        return operators.neg(self)

    # Without this, Python would iterate over an expression through `__getitem__`.
    __iter__ = None

    def __getitem__(self, index: int | tuple[int, ...]) -> Expr:
        """A component: `u[0]` of a vector, `A[0, 1]` of a matrix, the same as
        `A[0][1]`.

        Args:
            index: The index along the first axis, or one per leading axis.

        Returns:
            Expr: The component.
        """
        # The wrappers build on this module, so the component node is imported here.
        # pylint: disable-next=import-outside-toplevel,cyclic-import
        from qewton.problems.equations.expressions.wrappers import Index

        result = self
        for position in index if isinstance(index, tuple) else (index,):
            result = Index(result, position)
        return result

    # endregion
