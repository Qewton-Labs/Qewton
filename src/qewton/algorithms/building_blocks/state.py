from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Any

from qewton.backends.base import ComputingBackend, TensorType
from qewton.backends.moving import BackendData
from qewton.backends.selection import backend_or_in_use
from qewton.config.axes import AxesDim, EllipsisAxes, FeatureAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.graphs.nodes import Node


class StateNode(Node[TensorType]):
    """A value that runs of a graph change, e.g. the running statistics of
    a batch normalization: the counterpart of a
    :class:`~qewton.algorithms.building_blocks.parameters.ParameterNode`,
    whose value the optimizer sets.

    The node outputs its value. A node reading it declares the output that
    carries the new value (`Updates` in the output's annotation); after a
    run, the graph assigns the last new value to this node. The value is
    never differentiated with respect to.

    Args:
        initial_value (TensorType): The value before the first run, a tensor
            of `backend`.
        name (str): Name of the node. Defaults to "StateNode".
        backend (type[ComputingBackend[TensorType]]): Defaults to the backend
            in use.
    """

    initial_value: BackendData[TensorType]
    _value: BackendData[TensorType]

    def __init__(
        self,
        initial_value: TensorType,
        name: str = "StateNode",
        backend: type[ComputingBackend[TensorType]] | None = None,
    ) -> None:
        backend = backend_or_in_use(backend)
        if not isinstance(initial_value, backend.default_dtype):
            raise ValueError(
                f"The initial value of {name} must be a tensor of {backend.__name__}, "
                f"got {type(initial_value).__name__}; build it with backend.build_tensor."
            )
        self.initial_value = initial_value
        self._value = initial_value
        super().__init__(name, backend=backend)
        self.output = self.output_ports[0]

    def output_config(self) -> DataConfiguration:
        shape = tuple(self.backend.math.shape(self.initial_value))
        return DataConfiguration(
            EllipsisAxes(),
            FeatureAxes(shape=tuple(AxesDim(s) for s in shape)),
        )

    def forward(self) -> Annotated[TensorType, StateNode.output_config]:
        return self._value

    @property
    def value(self) -> TensorType:
        """The current value (the bound one inside :meth:`bound_to`)."""
        return self._value

    def assign(self, value: TensorType) -> None:
        """The value becomes `value`; inside :meth:`bound_to`, only the bound
        one."""
        self._value = value

    @contextmanager
    def bound_to(self, value: Any) -> Iterator[None]:
        """Inside, the node outputs `value` and runs assign to it instead of
        its own value, e.g. while a backend differentiates the losses;
        afterwards its own value is restored."""
        own = self._value
        self._value = value
        try:
            yield
        finally:
            self._value = own

    @property
    def state_nodes(self) -> list[StateNode]:
        return [self]

    def reset(self) -> None:
        self._value = self.initial_value

    def to(self, device) -> None:
        self._value = self.backend.to(self._value, device)

    @property
    def memory_consumption(self) -> int:
        return self.backend.memory_consumption(self._value)
