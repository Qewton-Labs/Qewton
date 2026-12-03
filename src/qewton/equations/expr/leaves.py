"""The leaves of the expression tree: functions, coordinates, constants, and the
normals and tangents of boundaries."""

from __future__ import annotations

from dataclasses import dataclass

from qewton.config.variables import Variable
from qewton.equations.expr.base import Axes, Expr, SymbolShapes
from qewton.equations.expr.ops import Linearity, Shape, ShapeError, Solver, value_shape
from qewton.equations.geometry.coordinates import (
    check_coordinate,
    check_coordinate_product,
    coordinate_factors,
)
from qewton.equations.geometry.sets import SetNode, has_normal, set_free_axes
from qewton.equations.numbers import is_integer, is_real, plain


@dataclass(frozen=True, eq=False)
class FunctionSymbol(Expr):
    """A function such as u or f. Two symbols are different functions even if named alike.

    `variable` gives the name and the output: dim 1 is a scalar, n a vector of n
    components, a tuple a tensor, and None a shape the analysis infers.
    `inputs` is always given: the product of the coordinates the function depends
    on, e.g. x * t, in the order of the input layout. None means the function is a
    constant. Inputs are never inferred: a function that is not differentiated along
    x may be constant, or may depend on x, and usage cannot tell the two apart.
    """

    variable: Variable
    inputs: Variable | None

    def __post_init__(self):
        if not isinstance(self.variable, Variable):
            raise TypeError(f"Expected a Variable, got {type(self.variable).__name__}.")
        dim = self.variable.dim
        dims = dim if isinstance(dim, tuple) else (dim,)
        if dim is not None and not all(isinstance(d, int) and d >= 1 for d in dims):
            raise ValueError(
                f"The output {self.variable.name!r} needs positive dims, got {dim!r}."
            )
        if self.inputs is not None:
            if not isinstance(self.inputs, Variable):
                raise TypeError(
                    "Inputs must be a Variable such as x * t, got "
                    f"{type(self.inputs).__name__}."
                )
            if self.inputs.dim == 0:
                raise ValueError(
                    "A constant has inputs=None, not a zero-dimensional Variable."
                )
            check_coordinate_product(self.inputs)

    @property
    def name(self) -> str:
        """The name of the function, e.g. "u"."""
        return str(self.variable.name)

    def coordinates(self) -> tuple[Variable, ...]:
        return coordinate_factors(self.inputs) if self.inputs is not None else ()

    def symbols(self) -> tuple[FunctionSymbol, ...]:
        return (self,)

    def _shape(self, shapes: SymbolShapes) -> Shape | None:
        if self.variable.dim is None:
            return shapes.get(self)
        return value_shape(self.variable.dim)

    def _free_axes(self) -> Axes:
        return frozenset(self.coordinates())

    def linearity(self, unknowns: frozenset[FunctionSymbol]) -> Linearity:
        return Linearity.LINEAR if self in unknowns else Linearity.NONE

    def require_shape(self, target: Shape, solver: Solver) -> None:
        if self.shape is None:
            solver.record(self, target)


@dataclass(frozen=True)
class Coord(Expr):
    """The coordinate function x -> x_i: component `component` (from 0) of the
    coordinate `variable`.

    A component variable such as `x[1]` is stored as its coordinate and index, so
    `Coord(x[1], 0) == Coord(x, 1)`.
    """

    variable: Variable
    component: int

    def __post_init__(self):
        check_coordinate(self.variable)
        if not is_integer(self.component):
            raise TypeError(
                f"Expected an integer component, got {type(self.component).__name__}."
            )
        if not 0 <= self.component < self.variable.dim:
            raise ValueError(
                f"Component {self.component} is out of range for {self.variable.name!r} "
                f"with dim {self.variable.dim}."
            )
        whole = self.variable.whole
        if whole is not self.variable:
            position = next(i for i, c in enumerate(whole.children) if c is self.variable)
            object.__setattr__(self, "variable", whole)
            object.__setattr__(self, "component", position + int(self.component))
        else:
            object.__setattr__(self, "component", int(self.component))

    def coordinates(self) -> tuple[Variable, ...]:
        return (self.variable.whole,)

    def _shape(self, shapes: SymbolShapes) -> Shape | None:
        return ()

    def _free_axes(self) -> Axes:
        return frozenset(self.coordinates())


@dataclass(frozen=True)
class Const(Expr):
    """A number, vector or matrix with fixed values, such as -Δu = 1.0 or g = (0, -9.81).

    `value` is a number or nested lists or tuples of numbers (Python or numpy). It is
    stored as nested tuples of Python numbers, so constants hash and compare by value.
    The shape follows the nesting: () for a number, (n,) for a vector, (n, m) for a
    matrix. Data supplied later, such as a coefficient matrix, is a FunctionSymbol
    instead.
    """

    value: float | tuple

    def __post_init__(self):
        object.__setattr__(self, "value", self._freeze(self.value))
        self._value_shape(self.value)  # raises for ragged nesting

    @classmethod
    def full(cls, shape: Shape, value: float) -> Const:
        """The constant of the given shape with every entry `value`."""
        if not shape:
            return cls(value)
        return cls(cls._filled(shape, value))

    @classmethod
    def identity(cls, n: int) -> Const:
        """The n × n identity matrix."""
        return cls(
            tuple(tuple(1.0 if i == j else 0.0 for j in range(n)) for i in range(n))
        )

    @property
    def is_zero(self) -> bool:
        """Whether every entry is zero."""
        return self._all(self.value, lambda v: v == 0)

    @staticmethod
    def _filled(shape: Shape, value: float) -> float | tuple:
        if not shape:
            return value
        return tuple(Const._filled(shape[1:], value) for _ in range(shape[0]))

    @staticmethod
    def _all(value: float | tuple, test) -> bool:
        if isinstance(value, tuple):
            return all(Const._all(item, test) for item in value)
        return test(value)

    @staticmethod
    def _freeze(value: object) -> float | tuple:
        """The value as nested tuples of Python numbers."""
        if is_real(value):
            return plain(value)  # type: ignore[arg-type]
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"A constant must be numbers in nested lists, got {value!r}.")
        if not value:
            raise ValueError("A constant vector or matrix cannot be empty.")
        return tuple(Const._freeze(item) for item in value)

    @staticmethod
    def _value_shape(value: int | float | tuple) -> Shape:
        """The shape of a frozen value; raises for ragged nesting."""
        if not isinstance(value, tuple):
            return ()
        shapes = {Const._value_shape(item) for item in value}
        if len(shapes) != 1:
            raise ValueError(f"A constant must be rectangular, got {value!r}.")
        return (len(value),) + shapes.pop()

    def _shape(self, shapes: SymbolShapes) -> Shape | None:
        return self._value_shape(self.value)


@dataclass(frozen=True)
class FrameVector(Expr):
    """A unit vector field of a boundary or interface `of`: its normal or tangent."""

    of: SetNode

    def __post_init__(self):
        if not has_normal(self.of):
            raise ValueError(
                f"A {type(self).__name__.lower()} only exists on a boundary, a part of "
                "one, or an interface."
            )

    def sets(self) -> tuple[SetNode, ...]:
        return (self.of,)

    def _shape(self, shapes: SymbolShapes) -> Shape | None:
        axes = self.of.axes
        if len(axes) != 1:
            raise ShapeError(
                f"A {type(self).__name__.lower()} needs a single coordinate, "
                f"got {len(axes)}."
            )
        (axis,) = axes
        return (axis.dim,)

    def _free_axes(self) -> Axes:
        return set_free_axes(self.of)


@dataclass(frozen=True)
class Normal(FrameVector):
    """The outward unit normal of a boundary, or of an interface (first to second)."""


@dataclass(frozen=True)
class Tangent(FrameVector):
    """The unit tangent of the boundary of a two-dimensional domain: the normal turned
    counterclockwise, τ = (-n₂, n₁), so that the domain lies to the left.

    In three dimensions a boundary has no single tangent; write the tangential part
    of a vector with `tangential(v, boundary)` instead.
    """

    def __post_init__(self):
        super().__post_init__()
        if self.shape not in (None, (2,)):
            raise ShapeError(
                f"A tangent vector exists on the boundary of a two-dimensional domain "
                f"only, not in {self.shape}; use tangential(v, boundary) for the "
                "tangential part of a vector."
            )


def as_expr(value: object) -> Expr:
    """Return `value` as an expression.

    Python and numpy numbers, lists and tuples become a Const. A one-dimensional
    coordinate, or a component such as `x[0]`, becomes its Coord.
    """
    if isinstance(value, Expr):
        return value
    if isinstance(value, Variable):
        if value.dim != 1:
            raise TypeError(
                f"{value.name!r} has dim {value.dim!r}; use Coord({value.name}, i) "
                "for one of its components."
            )
        return Coord(value, 0)
    if is_real(value) or isinstance(value, (list, tuple)):
        return Const(value)
    raise TypeError(f"Cannot use {value!r} in an expression.")
