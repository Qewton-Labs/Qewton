"""`Expr`: the base class of every expression node.

A node class says in its own methods what it is made of and what follows from that:

- structure: `children`, `with_children`, `sets`, `coordinates`, from which `walk`,
  `transform`, `symbols` and `contains` follow;
- its output shape: `_shape(shapes)`, read through `shape` and `shape_with`;
- the coordinates it varies with: `_free_coordinates()`, read through
  `free_coordinates`;
- how it depends on given unknowns: `linearity(unknowns)`;
- the terms of the sum it is: `signed_terms()`;
- the derivative it takes, `differentiation()`, from which `derivative_paths`,
  `derivative_orders` and `differentiated_coordinates` follow, and the coordinates
  it couples distant points along, `nonlocal_coordinates`;
- the same expression in more basic operators: `expanded()`;
- what a known result shape says about its operands, for shape inference:
  `require_shape` and `require_operand_shapes`.

The base class has a default for everything except `_shape`. A new node class
defines `_shape`, and a printer in `printing/text.py`, without which `str(node)`
raises. Building a node checks its shape and coordinates at once (`_check`).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping
from functools import cached_property
from typing import TYPE_CHECKING

from qewton.config.variables import Variable
from qewton.equations.expr.derivatives import DerivativeOrders, Differentiation, Path
from qewton.equations.expr.linearity import Linearity, OpLinearity
from qewton.equations.expr.ops import OPS
from qewton.equations.expr.shapes import Solver
from qewton.equations.geometry import SetNode, Shape
from qewton.equations.printable import Printable

if TYPE_CHECKING:
    from qewton.equations.expr.leaves import FunctionSymbol

Coordinates = frozenset[Variable]
SymbolShapes = Mapping["FunctionSymbol", Shape]


# pylint: disable-next=too-many-public-methods
class Expr(Printable):
    """Base class of expressions: the sides of equations, conditions and so on."""

    # region Structure
    def children(self) -> tuple[Expr, ...]:
        """The direct sub-expressions. Coordinates and sets are not included."""
        return ()

    def with_children(self, new: tuple[Expr, ...]) -> Expr:
        """This node rebuilt around new sub-expressions, in the order of `children()`."""
        if new:
            raise ValueError(f"{type(self).__name__} has no sub-expressions.")
        return self

    def sets(self) -> tuple[SetNode, ...]:
        """The sets this node itself refers to, not those of its sub-expressions."""
        return ()

    def coordinates(self) -> tuple[Variable, ...]:
        """The coordinates this node itself uses, not those of its sub-expressions."""
        return ()

    def walk(self) -> Iterator[Expr]:
        """This node and all its sub-expressions, depth first."""
        yield self
        for child in self.children():
            yield from child.walk()

    def transform(self, rewrite: Callable[[Expr], Expr]) -> Expr:
        """This expression rebuilt bottom-up, with `rewrite` applied to every node
        after its children. Unchanged nodes are reused, so an unchanged tree comes back
        as the same object."""
        old = self.children()
        new = tuple(child.transform(rewrite) for child in old)
        same = all(n is o for n, o in zip(new, old))
        return rewrite(self if same else self.with_children(new))

    def symbols(self) -> tuple[FunctionSymbol, ...]:
        """The functions in this expression, in order of first appearance."""
        found = (symbol for child in self.children() for symbol in child.symbols())
        return tuple(dict.fromkeys(found))

    def contains(self, symbols: Collection[FunctionSymbol]) -> bool:
        """Whether one of `symbols` occurs in this expression."""
        return any(symbol in symbols for symbol in self.symbols())

    # endregion

    # region Shape
    def _shape(self, shapes: SymbolShapes) -> Shape | None:
        """The output shape of this node; every node class defines it.

        `shapes` gives the shapes of symbols whose shape is not declared. Returns
        None while the shape of a symbol in the node is unknown, and raises
        ShapeError where known shapes do not fit together.
        """
        raise NotImplementedError(f"{type(self).__name__} does not define its shape.")

    @cached_property
    def shape(self) -> Shape | None:
        """The output shape from the declared shapes alone: () for a scalar, (n,) for
        a vector, None while the shape of a symbol in it is not declared."""
        return self._shape({})

    def shape_with(self, shapes: SymbolShapes) -> Shape | None:
        """The output shape when the undeclared symbols have the given `shapes`."""
        known = self.shape
        if known is not None or not shapes:
            return known
        return self._shape(shapes)

    # endregion

    # region Coordinates
    def _free_coordinates(self) -> Coordinates:
        """The coordinates this node varies with. By default those of its children;
        a node that adds or removes coordinates overrides this."""
        return frozenset().union(*(child.free_coordinates for child in self.children()))

    @cached_property
    def free_coordinates(self) -> Coordinates:
        """The coordinates the value of this expression varies with, e.g. {x, t}.

        A function depends on its declared inputs, a constant on none; restricting to
        a slice removes the sliced coordinate, integrating over a set its coordinates.
        """
        return self._free_coordinates()

    # endregion

    # region Sums
    def signed_terms(self, sign: int = 1) -> Iterator[tuple[Expr, int]]:
        """The expression cut at its top-level sums: each term with its sign (+1 or
        -1), the sign of the whole being `sign`. An expression that is no sum is its
        own single term."""
        yield self, sign

    # endregion

    # region Rewriting
    def expanded(self) -> Expr:
        """This node written with more basic operators, e.g. lap(u, x) as
        div(grad(u, x), x); the node itself by default. Its children stay as they are."""
        return self

    # endregion

    # region Derivatives and coupling
    def differentiation(self) -> Differentiation | None:
        """The derivative this node takes of its operands; None for a node that takes
        none, the default."""
        return None

    def derivative_paths(self) -> Iterator[tuple[FunctionSymbol, Path]]:
        """Every occurrence of a function in this expression, with the derivatives
        on the path from this node to it, outermost first."""
        # pylint: disable-next=assignment-from-none
        step = self.differentiation()
        above: Path = () if step is None else (step,)
        for child in self.children():
            for symbol, path in child.derivative_paths():
                yield symbol, above + path

    def derivative_orders(self) -> dict[FunctionSymbol, DerivativeOrders]:
        """How often each function in this expression is differentiated, and along
        what (see `expr/derivatives.py`), in order of first appearance."""
        paths: dict[FunctionSymbol, list[Path]] = {}
        for symbol, path in self.derivative_paths():
            paths.setdefault(symbol, []).append(path)
        return {symbol: DerivativeOrders.of(found) for symbol, found in paths.items()}

    def differentiated_coordinates(
        self, unknowns: Collection[FunctionSymbol]
    ) -> frozenset[Variable]:
        """The coordinates some derivative in this expression of an expression with
        one of `unknowns` is taken along."""
        # pylint: disable-next=assignment-from-none
        step = self.differentiation()
        own = step.along if step is not None and self.contains(unknowns) else frozenset()
        return own.union(
            *(child.differentiated_coordinates(unknowns) for child in self.children())
        )

    def nonlocal_coordinates(
        self, unknowns: Collection[FunctionSymbol]
    ) -> frozenset[Variable]:
        """The coordinates along which this expression couples values of one of
        `unknowns` at distant points: those an integral over them, or a shift along
        them, acts on."""
        return self._couples_along(unknowns).union(
            *(child.nonlocal_coordinates(unknowns) for child in self.children())
        )

    def _couples_along(self, unknowns: Collection[FunctionSymbol]) -> frozenset[Variable]:
        """The coordinates along which this node itself couples values of one of
        `unknowns` at distant points; none by default."""
        del unknowns
        return frozenset()

    # endregion

    # region Dependence on unknowns
    @property
    def combines(self) -> OpLinearity:
        """How this node depends on its children: linearly by default, which fits
        restrictions, integrals and components; an operator node uses its operator's."""
        return OpLinearity.LINEAR

    def linearity(self, unknowns: frozenset[FunctionSymbol]) -> Linearity:
        """How this expression depends on `unknowns`, from the dependence of its
        children and `combines`."""
        parts = [child.linearity(unknowns) for child in self.children()]
        return self.combines.of_result(parts)

    # endregion

    # region Shape inference
    def require_shape(self, target: Shape, solver: Solver) -> None:
        """Record what this node having shape `target` says about the symbols in it.

        By default nothing: the result does not determine the operands.
        """

    def require_operand_shapes(self, solver: Solver) -> None:
        """Record the shapes this node needs of its operands, whatever its result.

        By default none.
        """

    # endregion

    def _check(self) -> None:
        """Raise ShapeError or AxisError now if the known shapes or coordinates do
        not fit; node classes call this at the end of `__post_init__`."""
        _ = self.shape
        _ = self.free_coordinates

    # region Building expressions
    def __add__(self, other):
        return OPS.add(self, other)

    def __radd__(self, other):
        return OPS.add(other, self)

    def __sub__(self, other):
        return OPS.sub(self, other)

    def __rsub__(self, other):
        return OPS.sub(other, self)

    def __mul__(self, other):
        return OPS.mul(self, other)

    def __rmul__(self, other):
        return OPS.mul(other, self)

    # Division is multiplication by a power of -1, so there is no separate operator.
    def __truediv__(self, other):
        return self * OPS.pow(other, -1)

    def __rtruediv__(self, other):
        return OPS.mul(other, self**-1)

    def __pow__(self, other):
        return OPS.pow(self, other)

    def __rpow__(self, other):
        return OPS.pow(other, self)

    def __neg__(self):
        return OPS.neg(self)

    # Without this, Python would try to iterate over `u` through `__getitem__`.
    __iter__ = None

    def __getitem__(self, index: int | tuple[int, ...]) -> Expr:
        """Components of a vector or tensor: `u[0]`, or `A[0, 1]` for `A[0][1]`."""
        # pylint: disable-next=import-outside-toplevel,cyclic-import
        from qewton.equations.expr.wrappers import Index

        result = self
        for position in index if isinstance(index, tuple) else (index,):
            result = Index(result, position)
        return result

    # endregion
