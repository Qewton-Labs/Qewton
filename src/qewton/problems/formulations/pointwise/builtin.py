"""The built-in lowerings: one for every expression class and every operator of
`OPS`, computing it at points or raising, naming why it is not.

| Node | Computed as |
|---|---|
| `FunctionSymbol` | the input of its Variable, e.g. a model output |
| `Coord` | the coordinate input, or its component |
| `Const` | the number; vector and matrix constants raise |
| `Normal` | the input `normals` of shape (n,), on the set of the normal |
| `Restrict` | the value of its expression, on the set of the restriction |
| `Index` | the component of the value |
| `Integral`, `Mean`, `Jump`, `Shift`, `Tangent` | raise |

| Operator | Computed as |
|---|---|
| add, sub, neg, mul, power | arithmetic |
| sin, cos, exp | `Sin`, `Cos`, `Exp`, or `math` for a number |
| dot, inner | `dot` of two vectors |
| grad | `gradient` of a scalar, `jac` of a vector along as many coordinates |
| div | `div` of a vector, `matrix_div` of a matrix |
| lap | `laplacian` of a scalar, `matrix_div` of `jac` of a vector |
| curl | `rot` of a 3-vector |
| d | a component of `gradient`, of a scalar |
| cross, tangential, transpose, tr, sym | raise |

A derivative reads the coordinate it is taken along as an input; along a product of
coordinates such as x * t it raises.
"""

# pylint: disable=missing-class-docstring  # the module table documents each class
from __future__ import annotations

import math
from typing import Any, ClassVar

from qewton.algorithms.building_blocks.math import Cos, Exp, Sin
from qewton.config.variables import Variable
from qewton.problems.equations import (
    OPS,
    Apply,
    Const,
    Coord,
    FunctionSymbol,
    Index,
    Integral,
    Jump,
    Normal,
    Restrict,
    SetNode,
    Shift,
    Tangent,
)
from qewton.problems.formulations.pointwise.lowering import (
    Evaluation,
    NodeLowering,
    OperatorLowering,
    UnsupportedNode,
    UnsupportedOperator,
)

# region nodes


class ApplyValue(NodeLowering):
    """An operator applied to its operands, computed by the lowering of the
    operator (see `OperatorLowering`)."""

    computes = (Apply,)

    def inputs(self, node: Apply, holds_on: SetNode) -> tuple[Variable, ...]:
        return OperatorLowering.of(node.op).inputs(node, holds_on)

    def value(self, node: Apply, evaluation: Evaluation) -> Any:
        return OperatorLowering.of(node.op).value(node, evaluation)


class FunctionValue(NodeLowering):
    computes = (FunctionSymbol,)

    def inputs(self, node: FunctionSymbol, holds_on: SetNode) -> tuple[Variable, ...]:
        return (node.variable,)

    def value(self, node: FunctionSymbol, evaluation: Evaluation) -> Any:
        return evaluation.input(node.variable)


class CoordinateValue(NodeLowering):
    computes = (Coord,)

    def inputs(self, node: Coord, holds_on: SetNode) -> tuple[Variable, ...]:
        return (node.variable,)

    def value(self, node: Coord, evaluation: Evaluation) -> Any:
        coordinate = evaluation.input(node.variable)
        if node.variable.dim == 1:
            return coordinate
        return coordinate[..., node.component : node.component + 1]


class ConstantValue(NodeLowering):
    computes = (Const,)

    def inputs(self, node: Const, holds_on: SetNode) -> tuple[Variable, ...]:
        if node.number is None:
            raise ValueError(
                f"{node}: vector and matrix constants are not computed at points yet; "
                "write the equation per component, with numbers."
            )
        return ()

    def value(self, node: Const, evaluation: Evaluation) -> Any:
        return node.number


class NormalValue(NodeLowering):
    """The outward unit normal, the input `normals` of a boundary sampler, at the
    points of a set on which it is defined.

    Attributes:
        input_name (str): The name of the normals input, the name of the normals
            output of a point sampler (see
            :class:`~qewton.data.dataloaders.sampler.point_sampler.PointSampler`).
    """

    computes = (Normal,)
    input_name: ClassVar[str] = "normals"

    @staticmethod
    def variable(node: Normal) -> Variable:
        """The input of the normals of `node`.

        Args:
            node: The normal.

        Returns:
            Variable: `normals`, with as many components as the normal.
        """
        return Variable(NormalValue.input_name, dim=node.shape[0])

    def inputs(self, node: Normal, holds_on: SetNode) -> tuple[Variable, ...]:
        if not holds_on.is_subset_of(node.of):
            raise ValueError(
                f"{node} is the normal of {node.of}, but the points lie on {holds_on}; "
                f"use the normal of the set of the constraint, Normal({holds_on})."
            )
        return (self.variable(node),)

    def value(self, node: Normal, evaluation: Evaluation) -> Any:
        return evaluation.input(self.variable(node))


class RestrictedValue(NodeLowering):
    computes = (Restrict,)

    def inputs(self, node: Restrict, holds_on: SetNode) -> tuple[Variable, ...]:
        if not holds_on.is_subset_of(node.on):
            raise ValueError(
                f"{node} takes values on {node.on}, away from the points on {holds_on}; "
                "such a coupling of distant points is not computed at single points."
            )
        return ()

    def value(self, node: Restrict, evaluation: Evaluation) -> Any:
        return evaluation.of(node.expr)


class ComponentValue(NodeLowering):
    computes = (Index,)

    def value(self, node: Index, evaluation: Evaluation) -> Any:
        whole = evaluation.of(node.expr)
        i = node.index
        if len(node.expr.shape) == 1:
            return whole[..., i : i + 1]
        rest = (slice(None),) * (len(node.expr.shape) - 1)
        return whole[(Ellipsis, i, *rest)]


class NonlocalValue(UnsupportedNode):
    computes = (Integral, Jump, Shift)
    reason = (
        "it couples distant points, so it is not computed at single points; a weak "
        "formulation takes it."
    )


class TangentValue(UnsupportedNode):
    computes = (Tangent,)
    reason = "tangents are not computed at points yet; write it with the normal."


# endregion

# region operators


class SumValue(OperatorLowering):
    computes = (OPS["add"], OPS["sub"], OPS["neg"])

    def value(self, node: Apply, evaluation: Evaluation) -> Any:
        summands = node.summands() or ()
        total = None
        for operand, sign in summands:
            term = evaluation.of(operand)
            if total is None:
                total = term if sign > 0 else -term
            else:
                total = total + term if sign > 0 else total - term
        return total


class ProductValue(OperatorLowering):
    computes = (OPS["mul"],)

    def value(self, node: Apply, evaluation: Evaluation) -> Any:
        first, second = (evaluation.of(operand) for operand in node.operands)
        return first * second


class PowerValue(OperatorLowering):
    computes = (OPS["power"],)

    def value(self, node: Apply, evaluation: Evaluation) -> Any:
        base, exponent = (evaluation.of(operand) for operand in node.operands)
        return base**exponent


class ScalarFunctionValue(OperatorLowering):
    """A function of a scalar: its building block for a traced value, its `math`
    function for a number.

    Attributes:
        functions (dict): Each operator with its `math` function and its building
            block.
    """

    functions: ClassVar[dict] = {
        OPS["sin"]: (math.sin, Sin),
        OPS["cos"]: (math.cos, Cos),
        OPS["exp"]: (math.exp, Exp),
    }
    computes = tuple(functions)

    def value(self, node: Apply, evaluation: Evaluation) -> Any:
        number_function, block = self.functions[node.op]
        operand = evaluation.of(node.operands[0])
        if isinstance(operand, (int, float)):
            return number_function(operand)
        return block()(operand)


class ContractionValue(OperatorLowering):
    computes = (OPS["dot"], OPS["inner"])

    def inputs(self, node: Apply, holds_on: SetNode) -> tuple[Variable, ...]:
        if any(len(operand.shape) != 1 for operand in node.operands):
            raise ValueError(
                f"{node}: only the contraction of two vectors is computed at points "
                "yet; write it per row, e.g. dot(A[0], b)."
            )
        return ()

    def value(self, node: Apply, evaluation: Evaluation) -> Any:
        first, second = (evaluation.of(operand) for operand in node.operands)
        return first.dot(second)


class DerivativeValue(
    OperatorLowering, register=False
):  # pylint: disable=abstract-method
    """A derivative along one coordinate or a component of one, which it reads as
    an input of the residual.

    Attributes:
        takes_components (bool): Whether it is taken along a component of a
            coordinate too, not only along a whole coordinate.

    Notes:
        Subclasses set `computes` and implement `value`; they set
        `takes_components` and override `check` to refuse operands they do not
        compute.
    """

    takes_components: ClassVar[bool] = False

    def inputs(self, node: Apply, holds_on: SetNode) -> tuple[Variable, ...]:
        along = node.along
        if along.is_composite:
            raise ValueError(
                f"{node} differentiates along the product {along.name}; write one "
                "derivative per coordinate."
            )
        if along.quantity is not along and not self.takes_components:
            raise ValueError(
                f"{node} differentiates along the component {along.name}; take it "
                f"along {along.quantity.name}, or use d(..., {along.name})."
            )
        self.check(node)
        return (along.quantity,)

    def check(self, node: Apply) -> None:
        """Raise if the operand of `node` is not computed.

        Args:
            node: The derivative.

        Raises:
            ValueError: By default never.
        """
        del node

    @staticmethod
    def coordinate(node: Apply, evaluation: Evaluation) -> Any:
        """The value of the coordinate `node` is taken along, a whole coordinate
        even for a derivative along a component.

        Args:
            node: The derivative.
            evaluation: The evaluation.

        Returns:
            The value of the coordinate.
        """
        return evaluation.input(node.along.quantity)

    @staticmethod
    def per_component(node: Apply) -> str:
        """The fix for an operand that is not a scalar: one derivative per
        component.

        Args:
            node: The derivative.

        Returns:
            str: The fix.
        """
        operand = node.operands[0]
        return f"write it per component of {operand}, e.g. with {operand}[0]."


class GradientValue(DerivativeValue):
    computes = (OPS["grad"],)

    def check(self, node: Apply) -> None:
        shape = node.operands[0].shape
        if shape in ((), (node.along.dim,)):
            return
        raise ValueError(
            f"{node}: the gradient is computed at points of a scalar, or of a vector "
            f"with as many components as {node.along.name}; {self.per_component(node)}"
        )

    def value(self, node: Apply, evaluation: Evaluation) -> Any:
        operand = evaluation.of(node.operands[0])
        coordinate = self.coordinate(node, evaluation)
        if node.operands[0].shape == ():
            return operand.gradient(coordinate)
        return operand.jac(coordinate)


class DivergenceValue(DerivativeValue):
    computes = (OPS["div"],)

    def value(self, node: Apply, evaluation: Evaluation) -> Any:
        operand = evaluation.of(node.operands[0])
        coordinate = self.coordinate(node, evaluation)
        if len(node.operands[0].shape) == 1:
            return operand.div(coordinate)
        return operand.matrix_div(coordinate)


class LaplacianValue(DerivativeValue):
    computes = (OPS["lap"],)

    def check(self, node: Apply) -> None:
        shape = node.operands[0].shape
        if shape in ((), (node.along.dim,)):
            return
        raise ValueError(
            f"{node}: the Laplacian is computed at points of a scalar, or of a vector "
            f"with as many components as {node.along.name}; {self.per_component(node)}"
        )

    def value(self, node: Apply, evaluation: Evaluation) -> Any:
        operand = evaluation.of(node.operands[0])
        coordinate = self.coordinate(node, evaluation)
        if node.operands[0].shape == ():
            return operand.laplacian(coordinate)
        return operand.jac(coordinate).matrix_div(coordinate)


class CurlValue(DerivativeValue):
    computes = (OPS["curl"],)

    def value(self, node: Apply, evaluation: Evaluation) -> Any:
        operand = evaluation.of(node.operands[0])
        return operand.rot(self.coordinate(node, evaluation))


class PartialValue(DerivativeValue):
    computes = (OPS["d"],)
    takes_components = True

    def check(self, node: Apply) -> None:
        if node.operands[0].shape != ():
            raise ValueError(
                f"{node}: the partial derivative is computed at points of a scalar; "
                f"{self.per_component(node)}"
            )

    def value(self, node: Apply, evaluation: Evaluation) -> Any:
        operand = evaluation.of(node.operands[0])
        gradient = operand.gradient(self.coordinate(node, evaluation))
        along = node.along
        if along.quantity is along:
            return gradient
        position = along.quantity.get_slice(along)
        return gradient[..., position]


class UnsupportedAlgebra(UnsupportedOperator):
    computes = (
        OPS["cross"],
        OPS["tangential"],
        OPS["transpose"],
        OPS["tr"],
        OPS["sym"],
    )
    reason = "this operator is not computed at points yet; write it with components."


# endregion
