"""
Base classes for data loading and node-based data sampling in the graph.
"""

from typing import TYPE_CHECKING

from qewton.graphs.nodes import NodeState
from qewton.graphs.node_properties import NodeProperty
from qewton.backends import Backend, TensorType
from qewton.backends.moving import Move
from qewton.backends.parallel import check_ranks
from qewton.backends.profile import Component
from qewton.config.axes import Axes
from qewton.config.devices import cpu
from qewton.config.saving.saving import Transient

from qewton.optim.base import EvaluationPhase
from qewton.optim.parameters.helpers import HyperParameterState
from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.optim.parameters.number_hyperparameter import (
    DiscreteHyperparameter,
)
from qewton.optim.parameters.categorical_hyperparameter import (
    CategoricalHyperparameter,
)
from qewton.graphs.nodes import Node

if TYPE_CHECKING:
    # Deferred - qewton.visualization transitively imports qewton.optim,
    # which imports GraphBasedTrainer, and qewton.visualization.plots.graph
    # itself imports DataNode from this module, so a module-level import
    # here would be circular.
    from qewton.visualization.axes import ControlAxis
    from qewton.visualization.layout import Layout
    from qewton.visualization.plots.data import DataPlot


class PhaseBatchSize(HyperParameter):
    """The batch size of a DataNode in its current EvaluationPhase, see
    :attr:`DataNode.current_batch_size`. A dim bound to it (e.g. the batch
    axes of the outputs) follows the phase. It is derived from the batch
    sizes of the node, so it is neither tuned nor set.

    Args:
        node (DataNode): The node whose batch size this is.
    """

    def __init__(self, node: "DataNode") -> None:
        self.node = node
        super().__init__(
            parameter_range=(None, None),
            initial_value=None,
            state=HyperParameterState.FIXED,
            name="current_batch_size",
        )

    @property
    def value(self) -> int:
        return self.node.current_batch_size

    def set_value(self, new_value):
        raise RuntimeError(
            "The batch size of the current phase follows the phase; set "
            "batch_size, validation_batch_size or test_batch_size instead."
        )


class DataNode(Node[TensorType]):
    """A source of the graph: a node without inputs that gives samples.

    Data that exists is a :class:`~qewton.data.datasets.DataSet` for a
    :class:`~qewton.data.dataloaders.data_loader.DataLoader`. A subclass of
    DataNode makes its samples itself: it declares its output ports and
    :attr:`sample_axes`, and :meth:`samples` makes `n` samples on
    :attr:`device`. The part of a rank is taken here::

        class Noise(DataNode):
            properties = DataNode.properties | {NodeProperty.RANDOM}

            def __init__(self, n):
                super().__init__(batch_size=n)
                self.axes = BatchAxes(AxesDim(self._phase_batch_size))
                config = DataConfiguration(self.axes, FeatureAxes(Z))
                self._output_ports = [OutputPort(config, self, name="z")]

            @property
            def sample_axes(self):
                return self.axes

            def samples(self, n):
                return self.backend.random.normal((n, Z.dim), device=self.device)

    A data node is only `STATEFUL`: every run gives the next batch or new
    samples, drawn with its own random numbers outside the backend's
    compiled functions.

    Args:
        batch_size (int | DiscreteHyperparameter | CategoricalHyperparameter):
            Number of samples per batch in training, and in every phase
            without a batch size of its own.
        name (str, optional): Display name of the node. Defaults to "DataNode".
        state (NodeState, optional): Initial state of the node.
            Defaults to NodeState.FIXED.
        backend (type[Backend] | None, optional): Computing backend
            (e.g., TorchBackend). Defaults to the backend in use.
        validation_batch_size (int | DiscreteHyperparameter |
            CategoricalHyperparameter | None, optional): Number of samples
            per batch in validation. Defaults to None, i.e. `batch_size`.
        test_batch_size (int | DiscreteHyperparameter |
            CategoricalHyperparameter | None, optional): Number of samples
            per batch in testing. Defaults to None, i.e. `batch_size`.
    """

    properties = frozenset({NodeProperty.STATEFUL})
    component = Component.DATA
    #: Where it provides data; a node never placed provides it on the CPU.
    _placement = Transient(cpu)
    #: (rank, world): the part of its samples it provides (`provide_part`).
    _part = Transient((0, 1))
    #: Whether the parts of the samples it provided last are of the same
    #: size on every rank.
    equal_parts = Transient(True)

    def __init__(
        self,
        batch_size: int | DiscreteHyperparameter | CategoricalHyperparameter,
        name: str = "DataNode",
        state: NodeState = NodeState.FIXED,
        backend: type[Backend[TensorType]] | None = None,
        validation_batch_size: (
            int | DiscreteHyperparameter | CategoricalHyperparameter | None
        ) = None,
        test_batch_size: (
            int | DiscreteHyperparameter | CategoricalHyperparameter | None
        ) = None,
    ) -> None:
        self._batch_size = HyperParameter.from_value(batch_size, name="batch_size")
        # A phase without a batch size of its own shares the training
        # HyperParameter, so it follows changes of it (e.g. while tuning).
        self._validation_batch_size = (
            self._batch_size
            if validation_batch_size is None
            else HyperParameter.from_value(
                validation_batch_size, name="validation_batch_size"
            )
        )
        self._test_batch_size = (
            self._batch_size
            if test_batch_size is None
            else HyperParameter.from_value(test_batch_size, name="test_batch_size")
        )
        self._phase_batch_size = PhaseBatchSize(self)
        self._is_cached = False
        if backend is None:
            backend = Backend
        super().__init__(name, state, backend=backend)

    @property
    def batch_size(self) -> int:
        """The number of samples per batch in training."""
        return self._batch_size.value

    @property
    def validation_batch_size(self) -> int:
        """The number of samples per batch in validation; `batch_size` if
        none was given."""
        return self._validation_batch_size.value

    @property
    def test_batch_size(self) -> int:
        """The number of samples per batch in testing; `batch_size` if none
        was given."""
        return self._test_batch_size.value

    @property
    def current_batch_size(self) -> int:
        """The number of samples per batch in the current mode."""
        return self.batch_size_in(self.mode)

    def batch_size_in(self, phase: EvaluationPhase) -> int:
        """The number of samples per batch in `phase`: the validation or
        test batch size in those phases, else `batch_size`."""
        if phase == EvaluationPhase.VALIDATION:
            return self.validation_batch_size
        if phase == EvaluationPhase.TEST:
            return self.test_batch_size
        return self.batch_size

    def __len__(self) -> int:
        """The number of batches until the samples repeat; 1 for a source
        without an end."""
        return 1

    @property
    def training_batches(self) -> int:
        """The number of batches of an epoch of training."""
        return len(self)

    def batch_sizes_in(self, phase: EvaluationPhase, first: int = 0) -> list[int]:
        """The sizes of the batches of one pass through the data of `phase`,
        from the batch of step `first` on; one batch for a source without
        an end (e.g. a sampler, which draws the points of every batch)."""
        return [self.batch_size_in(phase)]

    def samples(self, n: int) -> TensorType | tuple[TensorType, ...]:
        """`n` samples for the current step (:attr:`step`) and phase
        (:attr:`mode`), on :attr:`device`: the first axis of every value
        counts them.

        A node with `NodeProperty.RANDOM` draws them with
        ``self.backend.random``, from the key of the run; `n` is then the
        rank's part. Any other gives the samples of all ranks, the same on
        each.

        Returns:
            The value of the output port, or a tuple of one value per port.
        """
        raise NotImplementedError(f"{type(self).__name__} does not make samples.")

    @property
    def draws_its_part(self) -> bool:
        """Whether a rank draws its part of the samples on its own; else it
        takes the part from the samples of all ranks."""
        return NodeProperty.RANDOM in self.properties

    def forward(self) -> TensorType | tuple[TensorType, ...]:
        """The samples of one batch; in a run placed over several ranks the
        rank's part of them."""
        n = self.current_batch_size
        if self._part == (0, 1) or self.sample_axes is None:
            return self.samples(n)
        if self.draws_its_part:
            part = self._part_of(n)
            return self.samples(part.stop - part.start)
        values = self.samples(n)
        if not isinstance(values, tuple):
            return values[self._part_of(self.backend.math.shape(values)[0])]
        part = self._part_of(self.backend.math.shape(values[0])[0])
        return tuple(value[part] for value in values)

    def provide_part(self, rank: int, world: int) -> None:
        """Provide only the part of rank `rank` of `world` ranks of the
        samples of every batch: an equal, contiguous part along
        `sample_axes` (rank 0 the first). Follows from the placement of the
        node (:meth:`to`); `provide_part(0, 1)` provides all."""
        self._part = (rank, world)

    def _moved_with(self, move: Move) -> None:
        """As :meth:`Node._moved_with`; placed over several ranks, the node
        provides the part of this rank from now on, else all samples."""
        world = 1 if move.placement is None else move.placement.world
        if world > 1:
            check_ranks(self.backend, move.placement)
        super()._moved_with(move)
        if move.placement is None:
            return
        part = (self.backend.parallel.rank(), world) if world > 1 else (0, 1)
        if part != self._part:
            self.provide_part(*part)

    def _part_of(self, n: int) -> slice:
        """The positions of this node's part among `n` samples: consecutive
        parts, rank 0 first, the first ``n % world`` ranks one sample more.

        Raises:
            ValueError: If `n` is less than the number of ranks (a rank
                would get no sample).
        """
        rank, world = self._part
        if n < world:
            raise ValueError(f"{self.name} provides {n} samples, fewer than its {world} ranks.")
        size, rest = divmod(n, world)
        self.equal_parts = not rest
        start = rank * size + min(rank, rest)
        return slice(start, start + size + (rank < rest))

    @property
    def sample_axes(self) -> Axes | None:
        """The axes along which the node provides independent samples (a
        batch of data, sampled points): a run placed over several ranks
        (:class:`~qewton.config.devices.DataParallel`) divides their dim
        across the ranks. None if the node provides no samples."""
        return None

    @property
    def is_cached(self):
        return self._is_cached

    @property
    def hyperparameters(self) -> list[HyperParameter]:
        parameters = [
            self._batch_size,
            self._validation_batch_size,
            self._test_batch_size,
        ]
        # Each shared HyperParameter once; by id, since == builds a condition.
        return list({id(p): p for p in parameters}.values())

    def cache(self, n_batches: int = -1):
        pass

    def clear_cache(self):
        pass

    def provides_data_in_phase(
        self, phase: EvaluationPhase  # pylint: disable=unused-argument
    ) -> bool:
        """Checks whether this node can provide data in the EvaluationPhase.

        Args:
            phase (EvaluationPhase): The evaluation phase to check for
                data provision capability.

        Returns:
            bool: If True (the default), the node can provide data in the
                specified phase, otherwise, False.
        """
        return True

    def visualize(
        self,
        mode: EvaluationPhase = EvaluationPhase.VALIDATION,
        plot_type: "type[DataPlot] | None" = None,
        controls: "list[ControlAxis]" = (),
        default_control: "type[ControlAxis] | None" = None,
        **plot_kwargs,
    ) -> "Layout":
        """Run this node on its own (a DataNode is always a graph source,
        so it needs no Graph) and build a layout showing every output port.

        Args:
            mode: The EvaluationPhase this node is run in; it determines
                which split supplies the batch.
            plot_type: Passed to
                :func:`~qewton.visualization.auto.auto_plot` for every port.
            controls: Control axes for chosen dimensions, passed to
                auto_plot for every port that has them.
            default_control: Control axis class for every other dimension
                not drawn; None for auto_plot's default. Every control is
                shared by all ports whose data has its axes or Variable (see
                :class:`~qewton.visualization.auto.AutoPlots`).
            **plot_kwargs: Passed to auto_plot for every port.

        Returns:
            Layout: The plots arranged by
                :func:`~qewton.visualization.layout.auto_layout`.

        Raises:
            ValueError: If this node provides no data in `mode`.
        """
        from qewton.visualization.auto import AutoPlots
        from qewton.visualization.layout import auto_layout

        if not self.provides_data_in_phase(mode):
            raise ValueError(
                f"{self} provides no data in {mode} - pass a mode whose "
                "split/dataset is non-empty (see provides_data_in_phase())."
            )

        self.set_mode(mode)
        values = self()
        if len(self.output_ports) == 1:
            values = (values,)

        if default_control is not None:
            plot_kwargs["default_control"] = default_control
        plots = AutoPlots(controls)
        for port, value in zip(self.output_ports, values):
            plots.add(
                self.backend.to_numpy(value),
                port.data_configuration,
                plot_type,
                **plot_kwargs,
            )
        return auto_layout(plots.plots)
