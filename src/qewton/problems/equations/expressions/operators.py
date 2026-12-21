"""Operators and their registry `OPS`.

An operator says how many operands it takes, its derivative order, how it depends
on its operands, how shapes go through it, how it is written with more basic
operators and how it is printed. Each kind of operator is a class; the operators
themselves are instances, registered in `OPS` under their name. Calling an operator
builds the expression: `grad(u, x)` applies the gradient to u along x.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, TypeVar

from qewton.config.variables import Variable
from qewton.problems.equations.expressions.errors import ShapeError
from qewton.problems.equations.expressions.linearity import OpLinearity
from qewton.problems.equations.expressions.notation import (
    Precedence,
    subscript,
    superscript,
)

if TYPE_CHECKING:
    from qewton.problems.equations.expressions.base import Expr

Shape = tuple[int, ...]
Operands = tuple["Expr", ...]


class Operator:
    """An operator such as + or grad.

    Calling it builds the expression `Apply(operator, operands, along)`: the first
    `arity` arguments are the operands, and a derivative takes the coordinates it
    differentiates along last, a coordinate or a product such as x * t. Python
    numbers and one-dimensional coordinates are taken as expressions.

    Args:
        name: The name, under which `OPS` finds it.

    Attributes:
        name (str): The name.
        arity (int): The number of operands.
        order (int): The derivative order along each coordinate it differentiates
            along; 0 for an operator that does not differentiate.
        differentiates (bool): Whether it takes a derivative.
        linearity (OpLinearity): How it depends on its operands.
        multiplies (bool): Whether its result is the product of its operands, so
            that their factors join.
        commutative (bool): Whether its two operands can be swapped.
        precedence (Precedence): How tightly its result binds as an operand.

    Notes:
        Subclasses set `arity`, `order`, `linearity`, `multiplies`, `commutative`
        and `precedence`, and override `result_shape` (by default the shape of the
        first operand), `expansion` (by default none) and `text` (by default
        `name(operands)`). A linear operator of several operands is a sum and
        overrides `summands`. An operator whose text can start with a minus sign
        overrides `signed` and `unsigned_text`.
    """

    arity: int = 1
    order: int = 0
    linearity: OpLinearity = OpLinearity.LINEAR
    multiplies: bool = False
    commutative: bool = False
    precedence: Precedence = Precedence.ATOM

    def __init__(self, name: str):
        if not name:
            raise ValueError("An operator needs a name.")
        self.name = name

    def __repr__(self) -> str:
        """The class and name, e.g. "Gradient('grad')"."""
        return f"{type(self).__name__}({self.name!r})"

    def __call__(self, *args: object) -> Expr:
        """The expression applying this operator, e.g. `grad(u, x)`.

        Args:
            *args: The operands, then for a derivative the coordinates it is taken
                along.

        Returns:
            Expr: The expression.
        """
        # Apply builds on this module, so it is imported here.
        # pylint: disable-next=import-outside-toplevel,cyclic-import
        from qewton.problems.equations.expressions.apply import Apply

        operands, rest = args[: self.arity], args[self.arity :]
        if len(rest) > 1:
            raise ValueError(f"{self.name} takes {self.arity} operands, got {len(args)}.")
        along = rest[0] if rest else None
        return Apply(self, operands, along)  # type: ignore[arg-type]

    @property
    def differentiates(self) -> bool:
        return self.order > 0

    def result_shape(self, operands: Operands, along: Variable | None) -> Shape:
        """The shape of the result.

        Args:
            operands: The operands.
            along: The coordinates it differentiates along, or None.

        Returns:
            tuple of int: The shape.

        Raises:
            ShapeError: If the shapes of the operands do not fit.
        """
        del along
        return operands[0].shape

    def expansion(self, operands: Operands, along: Variable | None) -> Expr | None:
        """This operator applied to `operands`, written with more basic operators.

        Args:
            operands: The operands.
            along: The coordinates it differentiates along, or None.

        Returns:
            Expr or None: The expression; None for a basic operator.
        """
        del operands, along

    def text(self, operands: Operands, along: Variable | None) -> str:
        """The text of this operator applied to `operands`.

        Args:
            operands: The operands.
            along: The coordinates it differentiates along, or None.

        Returns:
            str: The text, by default `name(operands)`.
        """
        arguments = [str(operand) for operand in operands]
        if along is not None:
            arguments.append(str(along.name))
        return f"{self.name}({', '.join(arguments)})"

    def signed(self, operands: Operands) -> bool:
        """Whether the text of this operator applied to `operands` starts with a
        minus sign.

        Args:
            operands: The operands.

        Returns:
            bool: False by default.
        """
        del operands
        return False

    def unsigned_text(self, operands: Operands, along: Variable | None) -> str:
        """The text without its leading minus sign (see `signed`).

        Args:
            operands: The operands.
            along: The coordinates it differentiates along, or None.

        Returns:
            str: The text; the full text if it is not signed.
        """
        return self.text(operands, along)

    def summands(self, operands: Operands) -> tuple[tuple[Expr, int], ...] | None:
        """The operands with their signs, if the result is their signed sum.

        Args:
            operands: The operands.

        Returns:
            tuple or None: Each operand with +1 or -1; None by default.
        """
        del operands

    def of_constant(self) -> float:
        """What this linear operator of one operand gives for the constant 1.

        Returns:
            float: 1 by default.
        """
        return 1.0

    def reciprocal_of(self, operands: Operands) -> Expr | None:
        """The expression this operator applied to `operands` is the reciprocal of.

        Args:
            operands: The operands.

        Returns:
            Expr or None: v for v^(-1); None by default.
        """
        del operands


class Sum(Operator):
    """u + v, or u - v with `sign` -1: equal shapes, where a scalar fits any shape.

    Args:
        name: The name.
        sign: +1 for a sum, -1 for a difference.

    Attributes:
        sign (int): +1 for a sum, -1 for a difference.
    """

    arity = 2
    precedence = Precedence.SUM

    def __init__(self, name: str, sign: int = 1):
        super().__init__(name)
        self.sign = sign

    def result_shape(self, operands, along):
        first, second = (operand.shape for operand in operands)
        if second in (first, ()):
            return first
        if first == ():
            return second
        raise ShapeError(f"Cannot add shapes {first} and {second}.")

    def summands(self, operands):
        first, second = operands
        return ((first, 1), (second, self.sign))

    def text(self, operands, along):
        first, second = operands
        left = first.operand_text(Precedence.SUM)
        if self.sign > 0 and second.signed:
            return f"{left} - {second.unsigned_text()}"
        symbol = "+" if self.sign > 0 else "-"
        return f"{left} {symbol} {second.right_operand_text(Precedence.PRODUCT)}"


class Negation(Operator):
    """-u: the operand with its sign flipped."""

    precedence = Precedence.PREFIX

    def text(self, operands, along):
        return f"-{self.unsigned_text(operands, along)}"

    def summands(self, operands):
        return ((operands[0], -1),)

    def signed(self, operands):
        return True

    def unsigned_text(self, operands, along):
        return operands[0].right_operand_text(Precedence.PREFIX)


class Multiplication(Operator):
    """u * v: one factor is a scalar, and the result has the shape of the other."""

    arity = 2
    linearity = OpLinearity.MULTILINEAR
    multiplies = True
    precedence = Precedence.PRODUCT

    def result_shape(self, operands, along):
        first, second = (operand.shape for operand in operands)
        if first == ():
            return second
        if second == ():
            return first
        raise ShapeError(
            f"{self.name} needs a scalar factor, got shapes {first} and {second}; use "
            "dot or inner for two vectors."
        )

    def text(self, operands, along):
        return self._text(operands[0].operand_text(Precedence.PRODUCT), operands[1])

    def signed(self, operands):
        return operands[0].signed

    def unsigned_text(self, operands, along):
        return self._text(operands[0].unsigned_text(), operands[1])

    @staticmethod
    def _text(left: str, second: Expr) -> str:
        # u / v for u·v^(-1), else u·v.
        divisor = second.reciprocal_of()
        if divisor is not None:
            return f"{left} / {divisor.right_operand_text(Precedence.PREFIX)}"
        return f"{left}·{second.right_operand_text(Precedence.PREFIX)}"


class ScalarFunction(Operator):
    """A function of scalars with a scalar value, e.g. sin(u).

    Args:
        name: The name.
        arity: The number of operands.
    """

    linearity = OpLinearity.NONLINEAR

    def __init__(self, name: str, arity: int = 1):
        super().__init__(name)
        self.arity = arity

    def result_shape(self, operands, along):
        shapes = tuple(operand.shape for operand in operands)
        if any(shape != () for shape in shapes):
            raise ShapeError(f"{self.name} needs scalars, got shapes {shapes}.")
        return ()


class Power(ScalarFunction):
    """u**v of scalars; u / v is u·v^(-1)."""

    precedence = Precedence.POWER

    def __init__(self, name: str):
        super().__init__(name, arity=2)

    def text(self, operands, along):
        base, exponent = operands
        number = exponent.number
        raised = None if number is None else superscript(number)
        if raised is None:
            raised = f"^{exponent.operand_text(Precedence.ATOM)}"
        return base.operand_text(Precedence.ATOM) + raised

    def expansion(self, operands, along):
        # A whole positive exponent is a repeated product, so u**2 is u * u.
        base, exponent = operands
        count = exponent.number
        if count is None or count < 1 or not float(count).is_integer():
            return None
        result = base
        for _ in range(int(count) - 1):
            result = mul(result, base)
        return result

    def reciprocal_of(self, operands):
        base, exponent = operands
        return base if exponent.number == -1 else None


class Contraction(Operator):
    """dot(A, b): the last axis of A against the first axis of b."""

    arity = 2
    linearity = OpLinearity.MULTILINEAR

    def result_shape(self, operands, along):
        first, second = (operand.shape for operand in operands)
        if not first or not second:
            raise ShapeError(
                f"{self.name} needs two non-scalars, got shapes {first} and {second}."
            )
        if first[-1] != second[0]:
            raise ShapeError(
                f"{self.name} contracts the last axis of {first} with the first axis "
                f"of {second}, which differ in length."
            )
        return first[:-1] + second[1:]


class InnerProduct(Operator):
    """inner(A, B): two values of equal shape, contracted to a scalar."""

    arity = 2
    linearity = OpLinearity.MULTILINEAR
    commutative = True

    def result_shape(self, operands, along):
        first, second = (operand.shape for operand in operands)
        if first != second:
            raise ShapeError(f"{self.name} needs equal shapes, got {first} and {second}.")
        return ()


class CrossProduct(Operator):
    """cross(a, b): two 3-vectors give a 3-vector."""

    arity = 2
    linearity = OpLinearity.MULTILINEAR

    def result_shape(self, operands, along):
        shapes = tuple(operand.shape for operand in operands)
        if shapes != ((3,), (3,)):
            raise ShapeError(f"{self.name} needs two 3-vectors, got shapes {shapes}.")
        return (3,)


class TangentialPart(Operator):
    """tangential(v, n): the part v - (v·n) n of a vector across the unit normal n;
    linear in v."""

    arity = 2
    linearity = OpLinearity.MULTILINEAR

    def result_shape(self, operands, along):
        vector, normal = (operand.shape for operand in operands)
        if len(normal) != 1 or vector != normal:
            raise ShapeError(
                f"{self.name} needs a vector of the normal's shape {normal}, got "
                f"{vector}."
            )
        return vector


class Transpose(Operator):
    """transpose(A): the axes of a matrix swapped."""

    def result_shape(self, operands, along):
        shape = operands[0].shape
        if len(shape) != 2:
            raise ShapeError(f"{self.name} needs a matrix, got shape {shape}.")
        return shape[::-1]


class MatrixTrace(Operator):
    """tr(A): the sum of the diagonal of a square matrix."""

    def result_shape(self, operands, along):
        shape = operands[0].shape
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ShapeError(f"{self.name} needs a square matrix, got shape {shape}.")
        return ()


class SymmetricPart(Operator):
    """sym(A): (A + Aᵀ)/2 of a square matrix, e.g. the strain sym(grad(u, x))."""

    def result_shape(self, operands, along):
        shape = operands[0].shape
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ShapeError(f"{self.name} needs a square matrix, got shape {shape}.")
        return shape

    def expansion(self, operands, along):
        matrix = operands[0]
        return 0.5 * (matrix + transpose(matrix))


class Derivative(Operator):
    """An operator that differentiates along coordinates, printed before its
    operand, e.g. ∇_x u.

    Attributes:
        symbol (str): The symbol, e.g. "∇".
        separator (str): What stands between the symbol and the operand, e.g. "·"
            for the divergence.
    """

    order = 1
    precedence = Precedence.PREFIX
    symbol: str = "∂"
    separator: str = " "

    def of_constant(self) -> float:
        return 0.0

    def text(self, operands, along):
        operand = operands[0].right_operand_text(Precedence.PREFIX)
        return f"{self.symbol}{subscript(str(along.name))}{self.separator}{operand}"


class PartialDerivative(Derivative):
    """d(u, t): the derivative along one coordinate or one component of one."""

    def result_shape(self, operands, along):
        if along.dim != 1:
            raise ShapeError(
                f"{self.name} differentiates along one dimension, got "
                f"{along.name!r} of dim {along.dim}; use grad for several."
            )
        return operands[0].shape


class Gradient(Derivative):
    """grad(u, x): a new last axis of the length of the coordinates."""

    symbol = "∇"

    def result_shape(self, operands, along):
        return operands[0].shape + (along.dim,)


class Divergence(Derivative):
    """div(v, x): the last axis, of the length of the coordinates, summed away."""

    symbol = "∇"
    separator = "·"

    def result_shape(self, operands, along):
        shape, dim = operands[0].shape, along.dim
        if not shape or shape[-1] != dim:
            raise ShapeError(
                f"{self.name} needs a last axis of length {dim}, got shape {shape}."
            )
        return shape[:-1]


class Curl(Derivative):
    """curl(v, x): a 3-vector along three coordinates."""

    symbol = "∇"
    separator = "×"

    def result_shape(self, operands, along):
        if operands[0].shape != (3,) or along.dim != 3:
            raise ShapeError(f"{self.name} needs a 3-vector and three coordinates.")
        return (3,)


class Laplacian(Derivative):
    """lap(u, x): the sum of the second derivatives, div(grad(u, x), x); it keeps
    the shape of u."""

    order = 2
    symbol = "Δ"

    def expansion(self, operands, along):
        return div(grad(operands[0], along), along)


OperatorT = TypeVar("OperatorT", bound=Operator)


class OperatorRegistry(Mapping[str, Operator]):
    """Every registered operator by name, e.g. `OPS["grad"]`."""

    def __init__(self):
        self._operators: dict[str, Operator] = {}

    def register(self, operator: OperatorT) -> OperatorT:
        """Add an operator.

        Args:
            operator: The operator.

        Returns:
            Operator: The operator itself.

        Raises:
            ValueError: If an operator of its name is registered already.
        """
        if operator.name in self._operators:
            raise ValueError(f"An operator {operator.name!r} is registered already.")
        self._operators[operator.name] = operator
        return operator

    def __getitem__(self, name: str) -> Operator:
        """The operator registered as `name`."""
        return self._operators[name]

    def __iter__(self) -> Iterator[str]:
        """The names of the registered operators."""
        return iter(self._operators)

    def __len__(self) -> int:
        """The number of registered operators."""
        return len(self._operators)


OPS = OperatorRegistry()

add = OPS.register(Sum("add"))
sub = OPS.register(Sum("sub", sign=-1))
neg = OPS.register(Negation("neg"))
mul = OPS.register(Multiplication("mul"))
power = OPS.register(Power("power"))
dot = OPS.register(Contraction("dot"))
inner = OPS.register(InnerProduct("inner"))
cross = OPS.register(CrossProduct("cross"))
tangential = OPS.register(TangentialPart("tangential"))
transpose = OPS.register(Transpose("transpose"))
tr = OPS.register(MatrixTrace("tr"))
sym = OPS.register(SymmetricPart("sym"))
exp = OPS.register(ScalarFunction("exp"))
sin = OPS.register(ScalarFunction("sin"))
cos = OPS.register(ScalarFunction("cos"))
d = OPS.register(PartialDerivative("d"))
grad = OPS.register(Gradient("grad"))
div = OPS.register(Divergence("div"))
curl = OPS.register(Curl("curl"))
lap = OPS.register(Laplacian("lap"))
