"""Nodes that compute the same in NumPy as in any deep learning backend, for
tests of graphs with nodes computing on the host."""

from typing import Annotated

import qewton
from qewton.algorithms.building_blocks.custom_derivative import CustomDerivative
from qewton.backends import TensorType
from qewton.config.axes import EllipsisAxes

#: Outputs with the axes of the input: each element is computed from its own.
ELEMENTWISE = qewton.DataConfiguration(EllipsisAxes())


class CubicRuleRule(CustomDerivative):
    """The rule of `CubicRule`, with a rule."""

    def forward(
        self, x: TensorType, y: TensorType, c: TensorType, given: TensorType, w: TensorType
    ) -> tuple[TensorType, TensorType, TensorType]:
        return 6.0 * x * c * w, 0.0 * w, (0.5 + 3.0 * x * x) * w

    def vjp(self, x, y, c, given, w, of_x, of_y, of_c, a, b, d):
        return (
            6.0 * c * w * a + 6.0 * x * w * d, None, 6.0 * x * w * a, None,
            6.0 * x * c * a + (0.5 + 3.0 * x * x) * d,
        )


class CubicRule(CustomDerivative):
    """The rule of `Cubic`; its own is a node with a rule, so `Cubic` is
    differentiated three times (a Laplacian and the gradient of a loss)."""

    def __init__(self, backend):
        super().__init__(backend=backend)
        self.vjp = CubicRuleRule(backend=backend)

    def forward(self, x: TensorType, y: TensorType, c: TensorType) -> TensorType:
        return (0.5 + 3.0 * x * x) * c


class Cubic(CustomDerivative):
    """0.5·x + x³ in any backend; counts its calls."""

    def __init__(self, backend, name="cubic"):
        super().__init__(name=name, backend=backend)
        self.vjp = CubicRule(backend=backend)
        self.calls = 0

    def forward(self, x: Annotated[TensorType, ELEMENTWISE]) -> Annotated[TensorType, ELEMENTWISE]:
        self.calls += 1
        return 0.5 * x + x * x * x


class Square(CustomDerivative):
    def __init__(self, backend, name="square"):
        super().__init__(name=name, backend=backend)

    def forward(self, x: Annotated[TensorType, ELEMENTWISE]) -> Annotated[TensorType, ELEMENTWISE]:
        return x * x

    def vjp(self, x, y, c):
        return 2.0 * x * c


class NoRule(qewton.Node):
    def __init__(self, backend, name="no rule"):
        super().__init__(name=name, backend=backend)

    def forward(self, x: Annotated[TensorType, ELEMENTWISE]) -> Annotated[TensorType, ELEMENTWISE]:
        return x + 1.0
