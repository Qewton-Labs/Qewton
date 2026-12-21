"""`Signature`: what a model of an unknown takes and returns."""

from __future__ import annotations

from dataclasses import dataclass

from qewton.config.variables import Variable
from qewton.graphs.nodes import Node
from qewton.problems.equations import FunctionSymbol


@dataclass(frozen=True)
class Signature:
    """What a model of an unknown takes and returns: the coordinates the unknown
    depends on, in its input order, and the unknown's own Variable.

    Args:
        unknown: The unknown.

    Attributes:
        unknown (FunctionSymbol): The unknown.
        inputs (tuple of Variable): The coordinates, in the order of the unknown's
            inputs, e.g. (x, t) for u(x, t).
        output (Variable): The Variable of the unknown.

    Raises:
        ValueError: For an unknown without inputs, a constant to determine.
    """

    unknown: FunctionSymbol

    def __post_init__(self):
        if self.unknown.inputs is None:
            raise ValueError(
                f"{self.unknown} is a constant; models of constants to determine come "
                "with inverse problems later."
            )

    @property
    def inputs(self) -> tuple[Variable, ...]:
        return tuple(self.unknown.inputs.quantities)  # type: ignore[union-attr]

    @property
    def output(self) -> Variable:
        return self.unknown.variable

    def check(self, model: Node) -> None:
        """Raise if `model` does not take the inputs of the unknown or does not
        return the unknown.

        Args:
            model: The model, e.g. an FCN.

        Raises:
            ValueError: If the Variables of the model's input ports are not the
                inputs, or none of its outputs is the unknown's Variable; the error
                names the arguments to build it with.
        """
        taken = _quantities(
            port.data_configuration.variables for port in model.input_ports
        )
        returned = _quantities(
            port.data_configuration.variables for port in model.output_ports
        )
        if set(taken) != set(self.inputs):
            raise ValueError(
                f"A model of {self.unknown} takes {_names(self.inputs)}, but this one "
                f"takes {_names(taken)}; build it with "
                f"in_neurons={' * '.join(str(v.name) for v in self.inputs)}."
            )
        if self.output not in returned:
            raise ValueError(
                f"A model of {self.unknown} returns {self.output.name}, but this one "
                f"returns {_names(returned)}; build it with "
                f"out_neurons={self.output.name}, the Variable of {self.unknown}."
            )

    def __str__(self) -> str:
        """The signature as a map, e.g. "(x, t) -> u"."""
        return f"{_names(self.inputs)} -> {self.output.name}"


def _quantities(variables) -> tuple[Variable, ...]:
    # The quantities the Variables bundle, in order.
    return tuple(q for variable in variables for q in variable.quantities)


def _names(variables) -> str:
    # The names of Variables, e.g. "(x, t)".
    return "(" + ", ".join(str(v.name) for v in variables) + ")"
