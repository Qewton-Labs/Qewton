"""Operators and their registry.

An `Operator` says how many expression arguments it takes, whether derivative
coordinates follow them, its derivative order, its linearity, its algebraic
properties, and how shapes go through it. Each kind of operator is a subclass
(`Gradient`, `Sum`, ...) with these as class attributes and methods; the operators
themselves are instances in the registry.

`OPS` holds every operator by name (`OPS["grad"]`, e.g. to load saved expressions);
the built-in ones are also its attributes (`OPS.grad`), which is how code refers to
them. Calling an operator builds the expression: `OPS.grad(u, x)`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING

from qewton.config.variables import Variable
from qewton.equations.expr.linearity import OpLinearity
from qewton.equations.expr.shapes import ShapeError
from qewton.equations.geometry import Shape

if TYPE_CHECKING:
    from qewton.equations.expr.base import Expr
    from qewton.equations.expr.shapes import Solver


class Operator:
    """One operator. A kind of operator is a subclass that states:

    - `arity`: the number of expression arguments;
    - `differentiates`: whether a coordinate product follows them, the coordinates
      differentiated along, e.g. x in grad(u, x);
    - `order`: the derivative order along each of those coordinates;
    - `linearity`: how it depends on its arguments;
    - `commutative`: whether two scalar arguments may be swapped;
    - `scales`: whether a number as one argument scales the other, as in 2·u;
    - `contracts_vectors`: whether two vectors give their scalar product, as dot
      and inner do;
    - `summands`: the terms of a sum with their signs; empty for an operator
      that is no sum;
    - `expansion`: the same expression in more basic operators, as lap(u, x) is
      div(grad(u, x), x); None for an operator that is basic;
    - `result_shape`: the result shape from the argument shapes;
    - `infer_operands`: what a known result shape says about the arguments, for
      shape inference; by default nothing;
    - `require_operands`: shapes the arguments need whatever the result; by default
      none.

    An operator defined as an attribute of `OperatorRegistry` takes the attribute's
    name; one defined elsewhere is given its name and registered.
    """

    arity: int = 1
    differentiates: bool = False
    order: int = 0
    linearity: OpLinearity = OpLinearity.LINEAR
    commutative: bool = False
    scales: bool = False
    contracts_vectors: bool = False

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
        derivative coordinates follow the expression arguments as they are."""
        # Apply and the leaves build on this module, so they are imported on use.
        # pylint: disable-next=import-outside-toplevel,cyclic-import
        from qewton.equations.expr.apply import Apply

        # pylint: disable-next=import-outside-toplevel,cyclic-import
        from qewton.equations.expr.leaves import as_expr

        operands = tuple(as_expr(arg) for arg in args[: self.arity])
        return Apply(self, operands + args[self.arity :])

    def summands(self, operands: tuple[Expr, ...]) -> tuple[tuple[Expr, int], ...]:
        """The terms of the sum this operator forms of `operands`, each with its sign
        (+1 or -1); empty if it forms no sum."""
        del operands
        return ()

    def expansion(  # pylint: disable=unused-argument
        self, operands: tuple[Expr, ...], along: Variable | None
    ) -> Expr | None:
        """This operator applied to `operands` (and differentiating along `along`),
        written with more basic operators; None if it is basic, the default."""
        return None

    def result_shape(  # pylint: disable=unused-argument
        self, shapes: tuple[Shape, ...], along: Variable | None
    ) -> Shape:
        """The result shape; raises ShapeError if the argument shapes do not fit.
        By default the shape of the first argument."""
        return shapes[0]

    def infer_operands(
        self,
        operands: tuple[Expr, ...],
        along: Variable | None,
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

    def infer_operands(self, operands, along, target, solver):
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
    """u + v, or u - v with `sign` -1: equal shapes, where a scalar fits any shape."""

    def __init__(self, name: str = "", *, sign: int = 1) -> None:
        super().__init__(name)
        self.sign = sign

    def summands(self, operands):
        first, second = operands
        return ((first, 1), (second, self.sign))

    def result_shape(self, shapes, along):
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
    commutative = True
    scales = True

    def result_shape(self, shapes, along):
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
    contracts_vectors = True

    def result_shape(self, shapes, along):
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
    commutative = True
    scales = True
    contracts_vectors = True

    def result_shape(self, shapes, along):
        first, second = shapes
        if first != second:
            raise ShapeError(f"{self.name} needs equal shapes, got {first} and {second}.")
        return ()

    def operand_shape(self, other, target):
        return other


class CrossProduct(BinaryOperator):
    """cross(a, b): two 3-vectors give a 3-vector."""

    linearity = OpLinearity.MULTILINEAR

    def result_shape(self, shapes, along):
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

    def result_shape(self, shapes, along):
        vector, normal = shapes
        if len(normal) != 1 or vector != normal:
            raise ShapeError(
                f"{self.name} needs a vector of the normal's shape {normal}, "
                f"got {vector}."
            )
        return vector

    def infer_operands(self, operands, along, target, solver):
        solver.back(operands[0], target)


class Transpose(Operator):
    """transpose(A): the two axes of a matrix swapped."""

    def result_shape(self, shapes, along):
        if len(shapes[0]) != 2:
            raise ShapeError(f"{self.name} needs a matrix, got shape {shapes[0]}.")
        return shapes[0][::-1]

    def infer_operands(self, operands, along, target, solver):
        if len(target) != 2:
            raise ShapeError(f"a transpose is a matrix, got {target}.")
        solver.back(operands[0], target[::-1])


class MatrixTrace(Operator):
    """tr(A): the sum of the diagonal of a square matrix."""

    def result_shape(self, shapes, along):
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

    def result_shape(self, shapes, along):
        if any(shape != () for shape in shapes):
            raise ShapeError(f"Expected scalar arguments, got shapes {shapes}.")
        return ()

    def require_operands(self, operands, solver):
        for operand in operands:
            solver.back(operand, ())


class ShapePreserving(Operator):
    """An operator whose result has the shape of its operand, e.g. -v."""

    def infer_operands(self, operands, along, target, solver):
        solver.back(operands[0], target)


class Negation(ShapePreserving):
    """-u: the operand with its sign flipped, a sum of one negative term."""

    def summands(self, operands):
        return ((operands[0], -1),)


class Derivative(Operator):
    """An operator differentiating along the coordinates that follow its operand;
    `along` is never None for it."""

    differentiates = True
    order = 1


class PartialDerivative(Derivative, ShapePreserving):
    """d(u, t): the derivative along one coordinate."""

    def result_shape(self, shapes, along):
        if along.dim != 1:
            raise ShapeError(
                f"{self.name} needs a single coordinate; use grad for several."
            )
        return shapes[0]


class Laplacian(Derivative, ShapePreserving):
    """lap(u, x): the sum of the second derivatives, of the shape of u; it is
    div(grad(u, x), x)."""

    order = 2

    def expansion(self, operands, along):
        return OPS.div(OPS.grad(operands[0], along), along)


class Gradient(Derivative):
    """grad(u, x): a new last axis of the length of the coordinates."""

    def result_shape(self, shapes, along):
        return shapes[0] + (along.dim,)

    def infer_operands(self, operands, along, target, solver):
        dim = along.dim
        if not target or target[-1] != dim:
            raise ShapeError(f"a gradient along {dim} ends in {dim}, got {target}.")
        solver.back(operands[0], target[:-1])


class Divergence(Derivative):
    """div(v, x): the last axis, of the length of the coordinates, is summed away."""

    def result_shape(self, shapes, along):
        shape, dim = shapes[0], along.dim
        if not shape or shape[-1] != dim:
            raise ShapeError(
                f"{self.name} needs a last axis of length {dim}, got shape {shape}."
            )
        return shape[:-1]

    def infer_operands(self, operands, along, target, solver):
        solver.back(operands[0], target + (along.dim,))


class Curl(Derivative):
    """curl(v, x): a 3-vector along three coordinates."""

    def result_shape(self, shapes, along):
        if shapes[0] != (3,) or along.dim != 3:
            raise ShapeError(f"{self.name} needs a 3-vector and three coordinates.")
        return (3,)


class OperatorRegistry(Mapping[str, Operator]):
    """Every operator by name. The built-in ones are also attributes: `OPS.grad`.

    Code refers to a built-in operator by its attribute (`expr.op is OPS.lap`), never
    by its name, so pylint and editors flag a misspelled one. A built-in operator is
    one more attribute below, and its name is the attribute's name. An operator
    defined elsewhere is registered once and referred to by the object `register`
    returns:

        TANH = OPS.register(ScalarFunction(name="tanh"))

    after which it is also `OPS["tanh"]`.
    """

    add = Sum()
    sub = Sum(sign=-1)
    neg = Negation()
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
        self._operators[op.name] = op
        return op

    def __getitem__(self, name: str) -> Operator:
        return self._operators[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._operators)

    def __len__(self) -> int:
        return len(self._operators)


OPS = OperatorRegistry()
