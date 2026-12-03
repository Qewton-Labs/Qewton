from __future__ import annotations
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Annotated

from qewton.backends.base import DeepLearningBackend, TensorType
from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.optim.parameters.trainable_parameters import TrainableParameters
from qewton.config.data_configurations import DataConfiguration
from qewton.config.axes import AxesDim, EllipsisAxes, FeatureAxes
from qewton.graphs.nodes import Node, NodeState
from qewton.backends.selection import backend_or_in_use


class ParameterNode(Node[TensorType]):

    def __init__(
        self,
        shape: tuple[int | HyperParameter, ...],
        initial_value=None,
        name: str = "ParameterNode",
        backend: type[DeepLearningBackend] | None = None,
    ) -> None:
        backend = backend_or_in_use(backend)
        self.shape = tuple(
            HyperParameter.from_value(s, f"shape_{i}") for i, s in enumerate(shape)
        )
        self._trainable_parameter: Any | None = None
        self.initial_value = initial_value
        self.backend: DeepLearningBackend
        super().__init__(name, state=NodeState.UNINITIALIZED, backend=backend)
        self.output = self.output_ports[0]

    def build(self) -> None:
        if self.initial_value is not None:
            if not isinstance(self.initial_value, self.backend.default_dtype):
                raise ValueError(
                    f"The initial value of {self.name} must be a tensor of "
                    f"{self.backend.__name__}, got {type(self.initial_value).__name__}; "
                    f"build it with backend.build_tensor."
                )
            self._trainable_parameter = self.backend.param.initialize(
                self.backend.math.shape(self.initial_value), self.initial_value
            )
        else:
            int_shape = tuple(hp.value for hp in self.shape)
            self._trainable_parameter = self.backend.param.initialize(int_shape)

    def set_trainable_parameter(self, new_value: TrainableParameters) -> None:
        if self.state == NodeState.FIXED:
            raise ValueError("Cannot set trainable parameter when node is fixed.")
        self._trainable_parameter = new_value.parameters

    def output_config(self):
        return DataConfiguration(
            EllipsisAxes(),
            FeatureAxes(shape=tuple(AxesDim(hp) for hp in self.shape)),
            dtype=self.backend.default_dtype,  # type: ignore
        )

    def run(self) -> None:
        pass  # value is set once in setup

    def forward(self) -> Annotated[TensorType, ParameterNode.output_config]:
        return self._trainable_parameter  # type: ignore

    def reset(self):
        if not self.state == NodeState.FIXED:
            self._state = NodeState.UNINITIALIZED
            self._trainable_parameter = None

    def fix_node_state(self) -> None:
        if not self._state == NodeState.UNINITIALIZED:
            self._trainable_parameter = self.backend.param.requires_grad(
                self._trainable_parameter, False
            )
        super().fix_node_state()

    def set_state(self, new_state: NodeState):
        super().set_state(new_state)
        if new_state == NodeState.FIXED:
            self.fix_node_state()

    @property
    def trainable_parameters(self):
        params = None if self.state == NodeState.FIXED else self._trainable_parameter
        return TrainableParameters(self, params)

    @contextmanager
    def bound_to(self, value) -> Iterator[None]:
        """Inside, the node outputs `value` instead of its parameter."""
        own = self._trainable_parameter
        self._trainable_parameter = value
        try:
            yield
        finally:
            self._trainable_parameter = own

    @property
    def memory_consumption(self) -> int:
        if self._trainable_parameter is None:
            return 0
        return self.backend.memory_consumption(self._trainable_parameter)

    def _parameters_to_save(self):
        return TrainableParameters(self, self._trainable_parameter)

    def to(self, device):
        if not self._state == NodeState.UNINITIALIZED:
            self._trainable_parameter = self.backend.param.to(
                self._trainable_parameter, device=device
            )
