from __future__ import annotations
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Annotated

from qewton.backends.base import DeepLearningBackend, TensorType
from qewton.backends.moving import BackendData, Move, memory_of
from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.optim.parameters.trainable_parameters import TrainableParameters
from qewton.config.data_configurations import DataConfiguration
from qewton.config.axes import AxesDim, EllipsisAxes, FeatureAxes
from qewton.graphs.nodes import Node, NodeState
from qewton.backends.selection import backend_or_in_use
from qewton.config import dtypes as qd
from qewton.algorithms.building_blocks.initializers import Fans, Initializer, XavierNormal


class ParameterNode(Node[TensorType]):
    """A trainable tensor, the output of the node.

    Its initial values are drawn by `init` from a key of its own: from the
    seed of the outermost graph planned with it (`Graph.seed`) and its path
    there, the names of the GraphNodes around it and its own name, with the
    n-th node of the same path numbered n in the order of the plan. So a
    parameter gets the same values however the model is built and whatever
    other parameters there are, and, in portable mode
    (`set_random_mode`), in every backend. The values are drawn when the
    graph is set up (`Graph.setup`), else when first needed; a parameter
    never planned in a graph draws from a seed of the backend's global
    generator.

    Args:
        shape: The shape of the tensor.
        init: How the initial values are drawn; Xavier normal with gain 1
            by default. Ignored if `initial_value` is given.
        fans: The axes of `shape` counting inputs and outputs, for
            initializers scaled by them.
        dtype: The dtype of the initial values.
        initial_value: The initial values themselves, a tensor of the
            backend, instead of drawing them (e.g. trained weights).
        name: The name of the node, part of the path of its key.
        backend: The backend; the one in use by default.
    """

    #: A constant folded into the seed for the keys of initial values, so
    #: they differ from the keys of runs (`Graph.run_key`).
    INITIAL_VALUES = 0x494E4954

    initial_value: BackendData[TensorType | None]
    #: The parameter, moved by `_moved_with` as it stays a parameter.
    _trainable_parameter: TensorType | None

    def __init__(
        self,
        shape: tuple[int | HyperParameter, ...],
        init: Initializer = XavierNormal(),
        fans: Fans = Fans(),
        dtype: type = qd.Float32,
        initial_value=None,
        name: str = "ParameterNode",
        backend: type[DeepLearningBackend] | None = None,
    ) -> None:
        backend = backend_or_in_use(backend)
        self.shape = tuple(
            HyperParameter.from_value(s, f"shape_{i}") for i, s in enumerate(shape)
        )
        self._trainable_parameter = None
        self.init = init
        self.fans = fans
        self.dtype = dtype
        self.initial_value = initial_value
        # The key of the initial values, (seed, number of the path), and the
        # number of GraphNodes between the node and the graph that gave it.
        self._initial_key: tuple[int, int] | None = None
        self._initial_depth = -1
        self.backend: DeepLearningBackend
        super().__init__(name, state=NodeState.UNINITIALIZED, backend=backend)
        self.output = self.output_ports[0]

    def load(self, serializer, data_config: dict) -> None:
        super().load(serializer, data_config)
        # files saved before keyed initial values: their values are drawn
        for attribute, value in (("init", XavierNormal()), ("fans", Fans()), ("dtype", qd.Float32),
                                 ("_initial_key", None), ("_initial_depth", -1)):
            self.__dict__.setdefault(attribute, value)

    def build(self) -> None:
        """Take `initial_value`; without one, the values are drawn when
        first needed (see the class)."""
        if self.initial_value is None:
            self._trainable_parameter = None
            return
        if not isinstance(self.initial_value, self.backend.default_dtype):
            raise ValueError(
                f"The initial value of {self.name} must be a tensor of "
                f"{self.backend.__name__}, got {type(self.initial_value).__name__}; "
                f"build it with backend.build_tensor."
            )
        self._trainable_parameter = self.backend.param.initialize(self.initial_value)

    def key_initial_values(self, graph, number: int, depth: int, draw: bool) -> None:
        """Draw the initial values from the seed of `graph` and `number`,
        unless they are drawn or a graph further out gave the key; with
        `draw`, now."""
        if self._trainable_parameter is not None or depth < self._initial_depth:
            return
        self._initial_key = (graph.run_seed(self.backend), number)
        self._initial_depth = depth
        if draw:
            self._parameter()

    @property
    def has_values(self) -> bool:
        """Whether the values are given or drawn (see the class)."""
        return self._trainable_parameter is not None

    def initial_values(self, variant: int | None = None) -> Any:
        """The initial values drawn from the key of this node (see the
        class), on its device. With `variant`, the number folded into the
        key: further draws independent of these and of each other, e.g. one
        per member of a `Vectorized` node."""
        random = self.backend.random
        with self._placement(()):
            seed, number = self._initial_key or (random.seed(), 0)
            key = random.fold_in(random.fold_in(random.key(seed), self.INITIAL_VALUES), number)
            if variant is not None:
                key = random.fold_in(key, variant)
            with random.keyed(key):
                values = self.init.values(self.backend, tuple(hp.value for hp in self.shape), self.dtype, self.fans)
        if self._device is not None:  # a library drawing on the host (torch)
            values = self.backend.param.to(values, self._device)
        return values

    def _parameter(self) -> Any:
        """The tensor, drawn first if it is due (see the class)."""
        if self._trainable_parameter is None and self.state != NodeState.UNINITIALIZED:
            self._trainable_parameter = self._drawn()
        return self._trainable_parameter

    def _drawn(self) -> Any:
        parameter = self.backend.param.initialize(self.initial_values())
        return self.backend.param.requires_grad(parameter, False) if self.state == NodeState.FIXED else parameter

    def set_trainable_parameter(self, new_value: TrainableParameters) -> None:
        if self.state == NodeState.FIXED:
            raise ValueError("Cannot set trainable parameter when node is fixed.")
        self._trainable_parameter = new_value.parameters

    def output_config(self):
        return DataConfiguration(
            EllipsisAxes(),
            FeatureAxes(shape=tuple(AxesDim(hp) for hp in self.shape)),
        )

    def run(self) -> None:
        pass  # value is set once in setup

    def forward(self) -> Annotated[TensorType, ParameterNode.output_config]:
        return self._parameter()  # type: ignore

    def reset(self):
        if not self.state == NodeState.FIXED:
            self._state = NodeState.UNINITIALIZED
            self._trainable_parameter = None

    def fix_node_state(self) -> None:
        if not self._state == NodeState.UNINITIALIZED and self._trainable_parameter is not None:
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
        params = None if self.state == NodeState.FIXED else self._parameter()
        return TrainableParameters(self, params)

    @contextmanager
    def bound_to(self, value) -> Iterator[None]:
        """Inside, the node outputs `value` instead of its parameter."""
        own = self._parameter()
        self._trainable_parameter = value
        try:
            yield
        finally:
            self._trainable_parameter = own

    @property
    def memory_consumption(self) -> int:
        """The bytes of the parameter and of its initial value, once if it
        is its initial value (drawn first if due)."""
        parameter = self._parameter()
        own = 0 if parameter is None or parameter is self.initial_value else self.backend.memory_consumption(parameter)
        return memory_of(self) + own

    def _parameters_to_save(self):
        return TrainableParameters(self, self._parameter())

    def _moved_with(self, move: Move) -> None:
        """Move the parameter as well (see :meth:`Node.to`): to another
        device as a parameter; to another backend as a parameter of it
        (fixed if the node is FIXED), values not drawn yet then drawn by it
        from the same key. Moved to another backend, the parameter and its
        initial value are copies, in memory of their own: an optimizer
        writes the parameter in place, which must not change the tensor of
        the old backend.

        Raises:
            ValueError: If the move is to a backend that is no deep learning
                backend.
        """
        target = move.target
        if target is not None and not issubclass(target, DeepLearningBackend):
            raise ValueError(
                f"{self.name} cannot move to {target.__name__}: parameters need a deep "
                "learning backend."
            )
        source = self.backend
        super()._moved_with(move)
        parameter = self._trainable_parameter
        if parameter is None:
            return
        # the parameter may be its initial value (torch), moved with it already
        as_initial = move.moved_as(parameter)
        if move.changes_backend(source):
            if self.initial_value is not None:
                self.initial_value = target.copy(self.initial_value)
            value = self.initial_value if as_initial is not None else target.copy(move.tensor(parameter))
            parameter = target.param.initialize(value)
            if self.state == NodeState.FIXED:
                parameter = target.param.requires_grad(parameter, False)
        elif move.device is not None:
            parameter = source.param.to(parameter, device=move.device)
            if as_initial is not None:
                self.initial_value = parameter
        self._trainable_parameter = parameter
