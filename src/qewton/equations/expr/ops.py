"""Operators and their registry.

An `Operator` says how many expression arguments it takes, whether derivative axes
follow them, its derivative order, its linearity, and how shapes go through it. Each
kind of operator is a subclass (`Gradient`, `Sum`, ...) with these as class
attributes and methods; the operators themselves are instances in the registry.

`OPS` holds every operator: by name (`OPS["grad"]`, e.g. to load saved expressions),
and, for the built-in ones, as attributes (`OPS.grad`), which is how code refers to
them. Calling an operator builds the expression: `OPS.grad(u, x)`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from enum import Enum
from typing import TYPE_CHECKING, Protocol

from qewton.config.variables import Variable

if TYPE_CHECKING:
    from qewton.equations.expr.base import Expr
    from qewton.equations.expr.leaves import FunctionSymbol

Shape = tuple[int, ...]


def value_shape(dim: int | tuple[int, ...] | None) -> Shape | None:
    """The shape of a value whose Variable has dimension `dim`: () for 1, (n,) for n,
    a tuple as given, and None for an undeclared dimension."""
    if dim is None:
        return None
    if isinstance(dim, tuple):
        return dim
    return () if dim == 1 else (dim,)


class ShapeError(ValueError):
    """Raised when the arguments of an operator have incompatible shapes."""


class AxisError(ValueError):
    """Raised when an expression or constraint uses coordinates inconsistently."""


class Linearity(str, Enum):
    """How an expression depends on a set of unknowns.

    - NONE: no unknown occurs.
    - LINEAR: a linear function of the unknowns, e.g. nu * grad(u).
    - AFFINE: linear plus something that does not depend on them, e.g. u + 1.
    - NONLINEAR: anything else, e.g. u * u or sin(u).
    """

    NONE = "none"
    LINEAR = "linear"
    AFFINE = "affine"
    NONLINEAR = "nonlinear"

    def __str__(self) -> str:
        return self.value

    def plus(self, other: Linearity) -> Linearity:
        """The dependence of the sum of two expressions."""
        if Linearity.NONLINEAR in (self, other):
            return Linearity.NONLINEAR
        if self is Linearity.NONE:
            return other
        if other is Linearity.NONE:
            return self
        return Linearity.LINEAR if self is other is Linearity.LINEAR else Linearity.AFFINE


class OpLinearity(str, Enum):
    """How an operator depends on its arguments.

    - LINEAR: linear in every argument jointly, like a sum or a derivative.
    - MULTILINEAR: linear in each argument alone, like a product.
    - NONLINEAR: neither, like sin.
    """

    LINEAR = "linear"
    MULTILINEAR = "multilinear"
    NONLINEAR = "nonlinear"

    def __str__(self) -> str:
        return self.value

    def of_result(self, arguments: list[Linearity]) -> Linearity:
        """The dependence of the result, given that of each expression argument."""
        involved = [part for part in arguments if part is not Linearity.NONE]
        if not involved:
            return Linearity.NONE
        if self is OpLinearity.NONLINEAR:
            return Linearity.NONLINEAR
        if self is OpLinearity.MULTILINEAR:
            return Linearity.NONLINEAR if len(involved) > 1 else involved[0]
        result = Linearity.NONE
        for part in arguments:
            result = result.plus(part)
        # A term without unknowns next to one with is a constant offset.
        if len(involved) < len(arguments) and result is Linearity.LINEAR:
            return Linearity.AFFINE
        return result


class Solver(Protocol):
    """What operators and nodes may ask of shape inference."""

    def known(self, expr: Expr) -> Shape | None:
        """The shape of `expr` if it is already determined, else None."""

    def back(self, expr: Expr, target: Shape) -> None:
        """Record that `expr` has shape `target`."""

    def record(self, symbol: FunctionSymbol, shape: Shape) -> None:
        """Record that the function `symbol`, whose shape is not declared, has
        `shape`; raises ShapeError if it already has another one."""


class Operator:
    """One operator. A kind of operator is a subclass that states:

    - `arity`: the number of expression arguments;
    - `takes_axes`: whether a coordinate product follows them, e.g. x in grad(u, x);
    - `order`: the derivative order along each coordinate of those axes;
    - `linearity`: how it depends on its arguments;
    - `result_shape`: the result shape from the argument shapes;
    - `infer_operands`: what a known result shape says about the arguments, for
      shape inference; by default nothing;
    - `require_operands`: shapes the arguments need whatever the result; by default
      none.

    An operator defined as an attribute of `OperatorRegistry` takes the attribute's
    name; one defined elsewhere is given its name and registered.
    """

    arity: int = 1
    takes_axes: bool = False
    order: int = 0
    linearity: OpLinearity = OpLinearity.LINEAR

    def __init__(self, name: str = "") -> None:
        self.name = name

    def __set_name__(self, owner: type, name: str) -> None:
        """Take the name of the class attribute this operator is defined as."""
        if self.name and self.name != name:
            raise ValueError(f"The operator {self.name!r} is defined as {name!r}.")
        self.name = name

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"

    def __call__(self, *args: object) -> Expr:
        """The expression applying this operator, e.g. `OPS.grad(u, x)`. Python
        numbers and one-dimensional coordinates are accepted as expressions; the
        derivative axes follow the expression arguments as they are."""
        # Apply and the leaves build on this module, so they are imported on use.
        # pylint: disable-next=import-outside-toplevel,cyclic-import
        from qewton.equations.expr.apply import Apply

        # pylint: disable-next=import-outside-toplevel,cyclic-import
        from qewton.equations.expr.leaves import as_expr

        operands = tuple(as_expr(arg) for arg in args[: self.arity])
        return Apply(self, operands + args[self.arity :])

    def result_shape(  # pylint: disable=unused-argument
        self, shapes: tuple[Shape, ...], axes: Variable | None
    ) -> Shape:
        """The result shape; raises ShapeError if the argument shapes do not fit.
        By default the shape of the first argument."""
        return shapes[0]

    def infer_operands(
        self,
        operands: tuple[Expr, ...],
        axes: Variable | None,
        target: Shape,
        solver: Solver,
    ) -> None:
        """Record what a result of shape `target` says about the operands."""

    def require_operands(self, operands: tuple[Expr, ...], solver: Solver) -> None:
        """Record the shapes the operands need, whatever the result."""


class BinaryOperator(Operator):
    """An operator of two expression arguments.

    Shape inference asks `operand_shape` for an operand whose shape is open while
    the other one's is known.
    """

    arity = 2

    def infer_operands(self, operands, axes, target, solver):
        first, second = operands
        for operand, other in ((first, second), (second, first)):
            shape = solver.known(other)
            if shape is not None and solver.known(operand) is None:
                # pylint: disable-next=assignment-from-no-return
                found = self.operand_shape(shape, target)
                if found is not None:
                    solver.back(operand, found)

    def operand_shape(self, other: Shape, target: Shape) -> Shape | None:
        """The shape of one operand, given the shape of the `other` operand and of
        the result `target`; None if they do not determine it, the default."""
        del other, target


class Sum(BinaryOperator):
    """u + v or u - v: equal shapes, where a scalar fits any shape."""

    def result_shape(self, shapes, axes):
        first, second = shapes
        if second in (first, ()):
            return first
        if first == ():
            return second
        raise ShapeError(f"Cannot combine shapes {first} and {second} elementwise.")

    def operand_shape(self, other, target):
        # With the other side scalar, or a scalar result, the open side is the
        # result. Otherwise it could be a broadcast scalar, so nothing is decided.
        return target if other == () or not target else None


class Product(BinaryOperator):
    """u * v: one factor is a scalar, and the result has the shape of the other."""

    linearity = OpLinearity.MULTILINEAR

    def result_shape(self, shapes, axes):
        first, second = shapes
        if first == ():
            return second
        if second == ():
            return first
        raise ShapeError(
            f"{self.name} needs one scalar factor, got {first} and {second}. "
            "Use dot or inner for two vectors."
        )

    def operand_shape(self, other, target):
        # The open factor is the result if the other is a scalar, else a scalar.
        return target if other == () else ()


class Contraction(BinaryOperator):
    """dot(A, b): the last axis of the first argument against the first axis of the
    second. The result does not say how its axes split between the arguments, so
    nothing is inferred."""

    linearity = OpLinearity.MULTILINEAR

    def result_shape(self, shapes, axes):
        first, second = shapes
        if not first or not second:
            raise ShapeError(
                f"{self.name} needs two non-scalar arguments, got {first} and {second}."
            )
        if first[-1] != second[0]:
            raise ShapeError(
                f"{self.name} contracts the last axis of {first} with the first axis "
                f"of {second}."
            )
        return first[:-1] + second[1:]


class InnerProduct(BinaryOperator):
    """inner(u, v): equal shapes, contracted to a scalar."""

    linearity = OpLinearity.MULTILINEAR

    def result_shape(self, shapes, axes):
        first, second = shapes
        if first != second:
            raise ShapeError(f"{self.name} needs equal shapes, got {first} and {second}.")
        return ()

    def operand_shape(self, other, target):
        return other


class CrossProduct(BinaryOperator):
    """cross(a, b): two 3-vectors give a 3-vector."""

    linearity = OpLinearity.MULTILINEAR

    def result_shape(self, shapes, axes):
        if shapes != ((3,), (3,)):
            first, second = shapes
            raise ShapeError(
                f"{self.name} needs two 3-vectors, got {first} and {second}."
            )
        return (3,)

    def require_operands(self, operands, solver):
        for operand in operands:
            solver.back(operand, (3,))


class TangentialPart(BinaryOperator):
    """tangential(v, n): the part v - (v·n) n of a vector across the unit normal n."""

    linearity = OpLinearity.MULTILINEAR

    def result_shape(self, shapes, axes):
        vector, normal = shapes
        if len(normal) != 1 or vector != normal:
            raise ShapeError(
                f"{self.name} needs a vector of the normal's shape {normal}, "
                f"got {vector}."
            )
        return vector

    def infer_operands(self, operands, axes, target, solver):
        solver.back(operands[0], target)


class Transpose(Operator):
    """transpose(A): the two axes of a matrix swapped."""

    def result_shape(self, shapes, axes):
        if len(shapes[0]) != 2:
            raise ShapeError(f"{self.name} needs a matrix, got shape {shapes[0]}.")
        return shapes[0][::-1]

    def infer_operands(self, operands, axes, target, solver):
        if len(target) != 2:
            raise ShapeError(f"a transpose is a matrix, got {target}.")
        solver.back(operands[0], target[::-1])


class MatrixTrace(Operator):
    """tr(A): the sum of the diagonal of a square matrix."""

    def result_shape(self, shapes, axes):
        shape = shapes[0]
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ShapeError(f"{self.name} needs a square matrix, got shape {shape}.")
        return ()


class ScalarFunction(Operator):
    """sin(u), exp(u), u**v: scalar arguments and a scalar result.

    `name` is needed for an operator registered with `OPS.register`; `arity` is the
    number of arguments.
    """

    linearity = OpLinearity.NONLINEAR

    def __init__(self, name: str = "", *, arity: int = 1) -> None:
        super().__init__(name)
        self.arity = arity

    def result_shape(self, shapes, axes):
        if any(shape != () for shape in shapes):
            raise ShapeError(f"Expected scalar arguments, got shapes {shapes}.")
        return ()

    def require_operands(self, operands, solver):
        for operand in operands:
            solver.back(operand, ())


class ShapePreserving(Operator):
    """An operator whose result has the shape of its operand, e.g. -v."""

    def infer_operands(self, operands, axes, target, solver):
        solver.back(operands[0], target)


class Derivative(Operator):
    """An operator differentiating along the coordinates that follow its operand;
    `axes` is never None for it."""

    takes_axes = True
    order = 1


class PartialDerivative(Derivative, ShapePreserving):
    """d(u, t): the derivative along one coordinate."""

    def result_shape(self, shapes, axes):
        if axes.dim != 1:
            raise ShapeError(
                f"{self.name} needs a single coordinate; use grad for several."
            )
        return shapes[0]


class Laplacian(Derivative, ShapePreserving):
    """lap(u, x): the sum of the second derivatives, of the shape of u."""

    order = 2


class Gradient(Derivative):
    """grad(u, x): a new last axis of the length of the coordinates."""

    def result_shape(self, shapes, axes):
        return shapes[0] + (axes.dim,)

    def infer_operands(self, operands, axes, target, solver):
        dim = axes.dim
        if not target or target[-1] != dim:
            raise ShapeError(f"a gradient along {dim} ends in {dim}, got {target}.")
        solver.back(operands[0], target[:-1])


class Divergence(Derivative):
    """div(v, x): the last axis, of the length of the coordinates, is summed away."""

    def result_shape(self, shapes, axes):
        shape, dim = shapes[0], axes.dim
        if not shape or shape[-1] != dim:
            raise ShapeError(
                f"{self.name} needs a last axis of length {dim}, got shape {shape}."
            )
        return shape[:-1]

    def infer_operands(self, operands, axes, target, solver):
        solver.back(operands[0], target + (axes.dim,))


class Curl(Derivative):
    """curl(v, x): a 3-vector along three coordinates."""

    def result_shape(self, shapes, axes):
        if shapes[0] != (3,) or axes.dim != 3:
            raise ShapeError(f"{self.name} needs a 3-vector and three coordinates.")
        return (3,)


class OperatorRegistry(Mapping[str, Operator]):
    """Every operator by name. The built-in ones are also attributes: `OPS.grad`.

    Code refers to an operator by its attribute (`expr.op is OPS.lap`), never by its
    name, so pylint and editors flag a misspelled one. A built-in operator is one more
    attribute below, and its name is the attribute's name. An operator defined
    elsewhere is registered once:

        TANH = OPS.register(ScalarFunction(name="tanh"))

    after which it is also `OPS["tanh"]` and `OPS.tanh`.
    """

    add = Sum()
    sub = Sum()
    neg = ShapePreserving()
    mul = Product()
    dot = Contraction()
    inner = InnerProduct()
    cross = CrossProduct()
    tangential = TangentialPart()
    transpose = Transpose()
    tr = MatrixTrace()
    pow = ScalarFunction(arity=2)
    exp = ScalarFunction()
    sin = ScalarFunction()
    cos = ScalarFunction()
    d = PartialDerivative()
    grad = Gradient()
    div = Divergence()
    curl = Curl()
    lap = Laplacian()

    def __init__(self) -> None:
        self._operators: dict[str, Operator] = {
            op.name: op for op in vars(type(self)).values() if isinstance(op, Operator)
        }

    def register(self, op: Operator) -> Operator:
        """Add an operator defined outside this class, and return it."""
        if not op.name:
            raise ValueError(
                "An operator needs a name, e.g. ScalarFunction(name='tanh')."
            )
        if op.name in self._operators:
            raise ValueError(f"Operator {op.name!r} is already registered.")
        if hasattr(self, op.name):
            raise ValueError(f"{op.name!r} cannot name an operator: OPS uses it.")
        self._operators[op.name] = op
        setattr(self, op.name, op)
        return op

    def __getitem__(self, name: str) -> Operator:
        return self._operators[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._operators)

    def __len__(self) -> int:
        return len(self._operators)


OPS = OperatorRegistry()
