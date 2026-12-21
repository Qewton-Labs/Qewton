"""How each kind of expression node is computed at the points of a residual.

`NodeLowering` is the family of classes that compute the nodes of some expression
classes, `OperatorLowering` the family of those that compute the operators an
`Apply` node applies. Defining a subclass registers it for what it names in
`computes`; a subclass of a registered lowering replaces it. A node that cannot be
computed at single points, such as an integral, has a lowering that raises and
names what to do instead (`UnsupportedNode`, `UnsupportedOperator`).

`Evaluation` computes an expression from the values of a residual's inputs, each
node once. The values are those a residual is traced with (see
:class:`~qewton.graphs.graphs.TrackingObject`) or Python numbers; the batch axes
come first and a value of shape () has one feature, so u of shape () is a value of
shape (..., 1), a vector of shape (n,) one of shape (..., n).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

from qewton.config.registry import Registered
from qewton.config.variables import Variable
from qewton.problems.equations import Apply, Expr, Operator, SetNode


class NodeLowering(Registered, ABC):
    """How the nodes of some expression classes are computed at the points of a
    residual.

    Attributes:
        computes (tuple of type): The expression classes it computes. A subclass of
            one of them is computed by it too, unless a lowering names that
            subclass.

    Notes:
        Subclasses set `computes` and implement `value`. They override `inputs` if
        the node reads inputs of the residual itself, or cannot be computed at the
        points of every set.
    """

    registry: ClassVar[dict[str, type[NodeLowering]]] = {}

    computes: ClassVar[tuple[type[Expr], ...]] = ()

    @classmethod
    def _validate(cls, others: dict[str, type]) -> None:
        taken = {key: other for other in others.values() for key in other.computes}
        for key in cls.computes:
            if key in taken:
                raise TypeError(
                    f"{key.__name__} is computed by {taken[key].__name__} already; "
                    "subclass that lowering to replace it."
                )

    @classmethod
    def of(cls, node: Expr) -> NodeLowering:
        """The lowering that computes `node`: the one registered for its class, or
        for the nearest base class.

        Args:
            node: The node.

        Returns:
            NodeLowering: The lowering.

        Raises:
            ValueError: If no lowering computes the class of `node`.
        """
        table = {
            key: lowering
            for lowering in cls.registry.values()
            for key in lowering.computes
        }
        for kind in type(node).__mro__:
            if kind in table:
                return table[kind]()
        raise ValueError(
            f"No lowering computes {type(node).__name__} nodes such as {node}; define a "
            "NodeLowering for them."
        )

    def inputs(self, node: Expr, holds_on: SetNode) -> tuple[Variable, ...]:
        """The inputs of the residual that `node` reads itself, not through its
        children.

        Args:
            node: The node.
            holds_on: The set the points of the residual lie on.

        Returns:
            tuple of Variable: The inputs; none by default.

        Raises:
            ValueError: If the node cannot be computed at the points of `holds_on`.
        """
        del node, holds_on
        return ()

    @abstractmethod
    def value(self, node: Expr, evaluation: Evaluation) -> Any:
        """The value of `node` at the points of `evaluation`.

        Args:
            node: The node.
            evaluation: The evaluation, which gives the values of the inputs and of
                the children.

        Returns:
            The value: a traced value, or a Python number for a constant.
        """


class OperatorLowering(Registered, ABC):
    """How the operators of `OPS` that an `Apply` node applies are computed at the
    points of a residual.

    Attributes:
        computes (tuple of Operator): The operators it computes.

    Notes:
        Subclasses set `computes` and implement `value`. They override `inputs` if
        the operator reads inputs of the residual itself, as a derivative reads the
        coordinates it is taken along, or cannot be computed for every operand.
    """

    registry: ClassVar[dict[str, type[OperatorLowering]]] = {}

    computes: ClassVar[tuple[Operator, ...]] = ()

    @classmethod
    def _validate(cls, others: dict[str, type]) -> None:
        taken = {key: other for other in others.values() for key in other.computes}
        for key in cls.computes:
            if key in taken:
                raise TypeError(
                    f"{key.name} is computed by {taken[key].__name__} already; "
                    "subclass that lowering to replace it."
                )

    @classmethod
    def of(cls, operator: Operator) -> OperatorLowering:
        """The lowering that computes `operator`.

        Args:
            operator: The operator.

        Returns:
            OperatorLowering: The lowering.

        Raises:
            ValueError: If no lowering computes `operator`.
        """
        for lowering in cls.registry.values():
            if operator in lowering.computes:
                return lowering()
        raise ValueError(
            f"No lowering computes the operator {operator.name}; define an "
            "OperatorLowering for it."
        )

    def inputs(self, node: Apply, holds_on: SetNode) -> tuple[Variable, ...]:
        """The inputs of the residual that `node` reads itself, not through its
        operands.

        Args:
            node: The node, which applies an operator this lowering computes.
            holds_on: The set the points of the residual lie on.

        Returns:
            tuple of Variable: The inputs; none by default.

        Raises:
            ValueError: If the node cannot be computed at the points of `holds_on`.
        """
        del node, holds_on
        return ()

    @abstractmethod
    def value(self, node: Apply, evaluation: Evaluation) -> Any:
        """The value of `node` at the points of `evaluation`.

        Args:
            node: The node, which applies an operator this lowering computes.
            evaluation: The evaluation, which gives the values of the inputs and of
                the operands.

        Returns:
            The value: a traced value, or a Python number for a constant.
        """


class UnsupportedNode(NodeLowering, register=False):
    """A lowering of nodes that are not computed at single points; it raises,
    naming why.

    Attributes:
        reason (str): Why, and what to do instead.

    Notes:
        Subclasses set `computes` and `reason`.
    """

    reason: ClassVar[str] = ""

    def inputs(self, node: Expr, holds_on: SetNode) -> tuple[Variable, ...]:
        raise ValueError(f"{node}: {self.reason}")

    def value(self, node: Expr, evaluation: Evaluation) -> Any:
        raise ValueError(f"{node}: {self.reason}")


class UnsupportedOperator(OperatorLowering, register=False):
    """A lowering of operators that are not computed at single points yet; it
    raises, naming why.

    Attributes:
        reason (str): Why, and what to do instead.

    Notes:
        Subclasses set `computes` and `reason`.
    """

    reason: ClassVar[str] = ""

    def inputs(self, node: Apply, holds_on: SetNode) -> tuple[Variable, ...]:
        raise ValueError(f"{node}: {self.reason}")

    def value(self, node: Apply, evaluation: Evaluation) -> Any:
        raise ValueError(f"{node}: {self.reason}")


class Evaluation:
    """The values of the nodes of expressions at the points of one residual, each
    computed once from the values of the residual's inputs.

    Args:
        values: The value of each input.
    """

    def __init__(self, values: Mapping[Variable, Any]):
        self._values = dict(values)
        self._computed: dict[Expr, Any] = {}

    def input(self, variable: Variable) -> Any:
        """The value of an input.

        Args:
            variable: The input.

        Returns:
            Its value.

        Raises:
            KeyError: If `variable` is no input of the residual.
        """
        if variable not in self._values:
            raise KeyError(f"{variable.name} is no input of the residual.")
        return self._values[variable]

    def of(self, expr: Expr) -> Any:
        """The value of `expr`.

        Args:
            expr: An expression made of nodes that read only inputs of the
                residual.

        Returns:
            Its value: a traced value, or a Python number for a constant.
        """
        if expr not in self._computed:
            self._computed[expr] = NodeLowering.of(expr).value(expr, self)
        return self._computed[expr]
