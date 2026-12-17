"""What the plan checks for derivatives when a graph is set up (planned).

A derivative fails early, with a ValueError naming the problem, if its u
does not depend on its x, if its mode evaluates the steps between them
again and one of them cannot run again, if x is not floating, or if its
mode is no mode of the operator.
"""

from __future__ import annotations

import pytest

from qewton.algorithms.building_blocks.derivatives import Gradient, Laplacian
from qewton.algorithms.building_blocks.math import Sin
from qewton.backends.grad import DifferentiationMode
from qewton.config import dtypes as qd
from qewton.graphs.control_nodes.graph_node import FromFunctionNode
from qewton.graphs.control_nodes.wrapper_node import FunctionWrappingNode
from qewton.graphs.graphs import Graph


def _set_up(function) -> None:
    """Sets up a graph with the traced function."""
    graph = Graph()
    graph.add_node(FromFunctionNode(function))
    graph.setup()


def test_a_derivative_of_a_value_that_does_not_depend_on_x_fails():
    def residual(x, y):
        return Sin()(y).gradient(x)

    with pytest.raises(ValueError, match="does not depend on"):
        _set_up(residual)


def test_a_mode_that_evaluates_again_fails_on_a_node_that_cannot_run_again():
    opaque = FunctionWrappingNode(lambda x: x * 2.0)

    def residual(x):
        return opaque(x).gradient(x, DifferentiationMode.FORWARD)

    with pytest.raises(ValueError, match="cannot run again"):
        _set_up(residual)


def test_reverse_mode_on_values_differentiates_through_a_node_that_cannot_run_again():
    import torch

    opaque = FunctionWrappingNode(lambda x: x**2)
    node = FromFunctionNode(lambda x: opaque(x).gradient(x, DifferentiationMode.REVERSE))
    x = torch.tensor([[1.0], [2.0]])
    torch.testing.assert_close(node(x), 2 * x)


def test_an_operator_rejects_modes_of_another_order():
    with pytest.raises(ValueError, match="differentiates in"):
        Laplacian(differentiation=DifferentiationMode.FORWARD)
    with pytest.raises(ValueError, match="differentiates in"):
        Gradient(differentiation=DifferentiationMode.FORWARD_OVER_REVERSE)


def test_a_derivative_with_respect_to_integers_fails():
    from qewton.config import BatchAxes, DataConfiguration, FeatureAxes, Variable
    from qewton.config.axes import AxesDim
    from qewton.graphs.nodes import Node, OutputPort

    class Integers(Node):
        def __init__(self):
            super().__init__(name="integers")
            config = DataConfiguration(BatchAxes(AxesDim(3)), FeatureAxes(Variable("i", 1)), element_dtype=qd.Int64)
            self._output_ports = [OutputPort(config, node=self, name="out")]

        def forward(self):
            return None

    source = Integers()
    gradient = Gradient()
    graph = Graph()
    graph.connect(source.output_ports[0], gradient.u_port)
    graph.connect(source.output_ports[0], gradient.x_port)
    with pytest.raises(ValueError, match="floating"):
        graph.setup()
