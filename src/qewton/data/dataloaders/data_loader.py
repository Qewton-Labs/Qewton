"""The DataLoader: batches, shuffles and splits a DataSet for the graph."""

from typing import Any

import numpy as np

from qewton.backends import Backend, TensorType
from qewton.backends.moving import Move, on_device
from qewton.backends.transfer import CompletedTransfer, Transfer
from qewton.config.axes import BatchAxes, AxesDim
from qewton.config.data_configurations import DataConfiguration
from qewton.config.dtypes import Int64
from qewton.backends.parallel import agreed
from qewton.config.saving.saving import Transient
from qewton.data.dataloaders.base import DataNode
from qewton.data.dataloaders.phase_batches import Batch, PhaseBatches
from qewton.data.datasets import DataSet
from qewton.graphs.nodes import NodeState, OutputPort, InputPort
from qewton.optim.base import EvaluationPhase
from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.optim.parameters.number_hyperparameter import (
    DiscreteHyperparameter,
)
from qewton.optim.parameters.categorical_hyperparameter import (
    CategoricalHyperparameter,
)


class DataLoader(DataNode[TensorType]):
    """Standard DataLoader module for batching, shuffling, and splitting datasets.

    This node acts as a source in the computation graph, providing batches of
    data to connected algorithms.

    Batch n of a phase holds the same samples whenever it is asked for: they
    follow from the seed of the order, the phase and n. In a graph
    run, step n of a phase (see :meth:`~qewton.graphs.graphs.Graph.run`)
    takes batch n; called on its own, the loader takes the batch after the
    last one of the phase. Each phase counts on its own. The number of
    batches of an epoch follows from the batch size, so changing it while a
    phase runs starts the count in other epochs.

    When a batch is taken, the next one is gathered and started on its way
    to the device (see :class:`~qewton.backends.transfer.TransferBackend`),
    so it is copied while the step runs. The loader keeps these two batches
    of each phase, so a repeated step, e.g. another evaluation of an L-BFGS
    step, gathers nothing.

    A data set with groups (:attr:`~qewton.data.datasets.DataSet.groups`)
    gives batches of one group each, e.g. samples on one mesh. A subclass
    that overrides :meth:`epoch_batches` puts them together in its own way.

    In training, the samples left after the last full batch of an epoch
    are skipped (`drop_last`), so all training batches have one shape and
    a compiled training step is compiled once; they come in a later epoch,
    as the order is shuffled. The smaller batches at the end of a group are
    never skipped: a group smaller than a batch would never be trained on.

    Args:
        data_set (DataSet): The source dataset, split into Train/Validation/
            Test according to `splitting_ratio`.
        batch_size (int | DiscreteHyperparameter | CategoricalHyperparameter):
            Number of samples per batch in training, and in every phase
            without a batch size of its own.
        splitting_ratio (tuple[float, float, float], optional): Proportions
            for (Train, Validation, Test) splits of `data_set`. Ignored for
            the Test split when `test_data_set` is given. Defaults to
            (1.0, 0.0, 0.0).
        shuffle_data (bool | CategoricalHyperparameter, optional): Whether
            the samples are shuffled before they are split and those of
            training again for every epoch. The other phases have the same
            batches in every epoch, so every validation sees the same ones;
            to predict, the loader gives all samples of `data_set` as they
            are ordered there. Defaults to True.
        shuffle_seed (int | None, optional): Seed of the order of the
            samples. None (default) draws it from the backend's generator
            when the loader is created, so `set_seed` determines it.
        backend (type[Backend] | None, optional): The backend used for data
            types and device transfers. Defaults to that of `data_set`.
        name (str, optional): Name of this data loader. Defaults to "DataLoader".
        test_data_set (DataSet | None, optional): A separate dataset used
            for the Test split instead of the portion of `data_set` that
            `splitting_ratio` would otherwise reserve for it. Must provide
            the same variables as `data_set`. Defaults to None.
        validation_batch_size (int | DiscreteHyperparameter |
            CategoricalHyperparameter | None, optional): Number of samples
            per batch in the Validation split. Defaults to None, i.e.
            `batch_size`.
        test_batch_size (int | DiscreteHyperparameter |
            CategoricalHyperparameter | None, optional): Number of samples
            per batch in the Test split. Defaults to None, i.e. `batch_size`.
        drop_last (bool, optional): Whether training skips the samples left
            after the last full batch of an epoch (validation, test and
            data sets with groups take all). Defaults to True.

    Raises:
        ValueError: At the first training batch, if `drop_last` and the
            training split has fewer samples than one batch.
    """

    #: The data sets move to another backend with the loader but keep
    #: their devices (see `_moved_with`).
    data_set: DataSet
    test_data_set: DataSet | None
    #: What it holds on its device; started anew on another device.
    _on_device = Transient(factory=lambda: LoaderDeviceState())

    def __init__(
        self,
        data_set: DataSet,
        batch_size: int | DiscreteHyperparameter | CategoricalHyperparameter,
        splitting_ratio: tuple[float, float, float] = (1.0, 0.0, 0.0),
        shuffle_data: bool | CategoricalHyperparameter = True,
        shuffle_seed: int | None = None,
        backend: type[Backend[TensorType]] | None = None,
        name: str = "DataLoader",
        test_data_set: DataSet | None = None,
        validation_batch_size: (
            int | DiscreteHyperparameter | CategoricalHyperparameter | None
        ) = None,
        test_batch_size: (
            int | DiscreteHyperparameter | CategoricalHyperparameter | None
        ) = None,
        drop_last: bool = True,
    ):
        self.drop_last = drop_last
        if backend is None:
            backend = data_set.backend
        self.data_set = data_set
        self.test_data_set = test_data_set
        self.splitting_ratio = splitting_ratio
        self.shuffle_data = HyperParameter.from_value(shuffle_data, "shuffle_data")
        self.shuffle_seed = shuffle_seed
        # draws the splits, and with the phase and the epoch every order
        self._order_seed = self._seed_of_order(shuffle_seed, backend)
        # the samples of the data sets in the order they are split in; never
        # changed, so a sample stays in its split
        self.permutation = np.arange(0)
        self.test_permutation = np.arange(0)
        # per phase: the number of its next batch
        self._next_batch: dict[EvaluationPhase, int] = {}
        if self.data_set.data_set_loaded:
            self._setup_iteration()

        super().__init__(
            batch_size=batch_size,
            name=name,
            state=NodeState.UNINITIALIZED,
            backend=backend,
            validation_batch_size=validation_batch_size,
            test_batch_size=test_batch_size,
        )

        batch_sizes_of_data_set = [self.batch_size, self.validation_batch_size]
        if self.test_data_set is not None:
            assert (
                len(self.test_data_set) >= self.test_batch_size
            ), "Batch can not be larger than the test dataset size."
            assert (
                self.test_data_set.names == self.data_set.names
            ), "test_data_set must provide the same variables as data_set."
        else:
            batch_sizes_of_data_set.append(self.test_batch_size)
        largest_batch_size = max(batch_sizes_of_data_set)

        # Build output ports based on dataset configurations. All outputs
        # share one batch axes, bound to the batch size of the current phase.
        self._output_ports = []
        self.batch_axes = BatchAxes(AxesDim(self._phase_batch_size))
        for name, config in zip(self.data_set.names, self.data_set.data_configs):
            if config.axes:
                config = self._batched(config, largest_batch_size)
            self._output_ports.append(OutputPort(config, self, name=name))

    def _batched(self, config: DataConfiguration, largest_batch_size: int) -> DataConfiguration:
        """`config` of all samples as that of a batch."""
        samples, *axes = config.axes
        assert isinstance(samples, BatchAxes), "In DataSets, \
            the first axes should be the batch axes."
        assert len(samples.shape) == 1, "Multi-dimensional \
            batch axes not supported for batching."
        size = samples.shape[0].size
        assert (
            size is None or size >= largest_batch_size
        ), "Batch can not be larger than dataset size."
        return DataConfiguration(self.batch_axes, *axes)

    @staticmethod
    def _seed_of_order(shuffle_seed: int | None, backend) -> int:
        """`shuffle_seed`, else one drawn from the backend's generator (so
        `set_seed` determines the order), without a backend from the
        operating system."""
        if shuffle_seed is not None:
            return shuffle_seed
        if backend is None:
            return int(np.random.SeedSequence().generate_state(1)[0])
        return backend.random.seed()

    def _setup_iteration(self):
        """Draws the splits of the samples for the evaluation phases; every
        phase starts with its first batch."""
        self._next_batch = {}
        self._on_device = LoaderDeviceState()
        rng = np.random.default_rng(self._order_seed)
        shuffled = self.shuffle_data.value
        n = len(self.data_set)
        self.permutation = rng.permutation(n) if shuffled else np.arange(n)
        if self.test_data_set is not None:
            n = len(self.test_data_set)
            self.test_permutation = rng.permutation(n) if shuffled else np.arange(n)

    def samples_in(self, phase: EvaluationPhase) -> np.ndarray:
        """The indices of the samples of `phase` in its data set
        (:meth:`data_set_in`), in the order they were split in; to predict
        all samples, in the order of the data set."""
        train, validation, _ = self.splitting_ratio
        n = len(self.permutation)
        train_end = int(train * n)
        validation_end = train_end + int(validation * n)
        if phase == EvaluationPhase.TRAIN:
            return self.permutation[:train_end]
        if phase == EvaluationPhase.VALIDATION:
            return self.permutation[train_end:validation_end]
        if phase == EvaluationPhase.TEST:
            if self.test_data_set is not None:
                return self.test_permutation
            return self.permutation[validation_end:]
        return np.arange(n)

    def data_set_in(self, phase: EvaluationPhase) -> DataSet:
        """The data set the batches of `phase` come from."""
        if phase == EvaluationPhase.TEST and self.test_data_set is not None:
            return self.test_data_set
        return self.data_set

    def epoch_batches(
        self,
        samples: np.ndarray,
        batch_size: int,
        phase: EvaluationPhase,
        epoch: int,
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        """Which samples come together in the batches of an epoch.

        By default an epoch takes every sample once, in training shuffled
        if the loader shuffles, in batches of `batch_size` and smaller last ones (see
        `drop_last` and :attr:`~qewton.data.datasets.DataSet.groups`).
        Override it to put batches together in another way::

            class BalancedLoader(DataLoader):
                # training batches with as many samples of each class
                def __init__(self, data_set, labels, **settings):
                    super().__init__(data_set, **settings)
                    self.labels = labels  # the class of every sample

                def epoch_batches(self, samples, batch_size, phase, epoch, rng):
                    if phase != EvaluationPhase.TRAIN:
                        return super().epoch_batches(samples, batch_size, phase, epoch, rng)
                    labels = self.labels[samples]
                    classes = np.unique(labels)
                    n = batch_size // len(classes)
                    return [
                        np.concatenate([rng.choice(samples[labels == c], n) for c in classes])
                        for _ in range(len(samples) // batch_size)
                    ]

        Batches may leave out samples and repeat them, and differ in size (a
        compiling backend compiles once per size). Every epoch of a phase
        needs the same number of batches. The result must follow from the
        arguments and the loader, with random numbers from `rng` only: then
        a step repeats its batch, and all ranks have the same batches.

        Args:
            samples (np.ndarray): The indices of the samples of the phase in
                its data set (:meth:`data_set_in`); not to be changed.
            batch_size (int): The batch size of the phase.
            phase (EvaluationPhase): The phase.
            epoch (int): The number of the epoch in the phase, from 0.
            rng (np.random.Generator): Random numbers of this epoch.

        Returns:
            list[np.ndarray]: The samples of each batch, entries of
                `samples`, in the order the batches are taken.
        """
        groups = self.data_set_in(phase).groups
        shuffled = self.shuffle_data.value and phase == EvaluationPhase.TRAIN
        if shuffled:
            positions = np.arange(len(samples))
            rng.shuffle(positions)
            samples = samples[positions]
        if groups is None:
            batches = self._cut(samples, batch_size)
            if self.drop_last and phase == EvaluationPhase.TRAIN and len(samples) % batch_size:
                del batches[-1]
            return batches
        samples = samples[np.argsort(groups[samples], kind="stable")]
        groups = groups[samples]
        parts = np.split(samples, np.flatnonzero(groups[1:] != groups[:-1]) + 1)
        batches = [batch for part in parts for batch in self._cut(part, batch_size)]
        if shuffled:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        return batches

    @staticmethod
    def _cut(samples: np.ndarray, batch_size: int) -> list[np.ndarray]:
        """`samples` in batches of `batch_size` and a smaller last one."""
        return [samples[i : i + batch_size] for i in range(0, len(samples), batch_size)]

    def _batches(self, phase: EvaluationPhase, samples: np.ndarray, batch_size: int) -> PhaseBatches:
        """The batches of `samples` in `phase`."""

        def batches_of(epoch: int) -> list[np.ndarray]:
            rng = np.random.default_rng((self._order_seed, phase.value, epoch))
            return self.epoch_batches(samples, batch_size, phase, epoch, rng)

        return PhaseBatches(samples, batches_of)

    def __len__(self):
        """The number of training batches the whole data set gives, with the
        smaller last ones."""
        samples = np.arange(len(self.data_set))
        return len(self._batches(EvaluationPhase.PREDICT, samples, self.batch_size))

    @property
    def training_batches(self) -> int:
        """The number of batches of an epoch of training."""
        if len(self.permutation) == 0:
            self.build()
        train = EvaluationPhase.TRAIN
        return len(self._batches(train, self.samples_in(train), self.batch_size))

    @property
    def input_ports(self) -> list[InputPort]:
        return []

    @property
    def output_ports(self) -> list[OutputPort]:
        return self._output_ports

    @property
    def hyperparameters(self) -> list[HyperParameter]:
        return [*super().hyperparameters, self.shuffle_data]

    def build(self) -> None:
        if not self.data_set.data_set_loaded:
            self.data_set.setup()
            self._setup_iteration()

    def forward(self):
        """The batch of the current step of the current phase on the device
        (None if the phase has no samples); starts the next one."""
        state = self._phase_state(self.mode)
        if state is None:
            return None
        n = self._take()
        started = state.started
        current = started.get(n) or self._start(state, n)
        # the next batch starts before this one is waited for: a transfer
        # that waits for the device's queue (TensorFlow) then waits only for
        # the steps before this one
        state.started = {n: current, n + 1: started.get(n + 1) or self._start(state, n + 1)}
        self._part_of(current.size)  # tells whether the parts are equal
        values = current.values()
        return values if len(values) > 1 else values[0]

    def _take(self) -> int:
        """The number of the batch of this run: the step of the graph run,
        else the batch after the last one of the phase."""
        n = self.step if self.step is not None else self._next_batch.get(self.mode, 0)
        self._next_batch[self.mode] = n + 1
        return n

    def batch_sizes_in(self, phase: EvaluationPhase, first: int = 0) -> list[int]:
        state = self._phase_state(phase)
        if state is None:
            return []
        batches = [state.batches.batch(first + i) for i in range(len(state.batches))]
        return [batch.stop - batch.start for batch in batches]

    def _phase_state(self, phase: EvaluationPhase) -> "_PhaseState | None":
        """What the loader holds of `phase`, made anew when what
        determines its batches changed; None if the phase has no samples.

        Raises:
            ValueError: If the phase has fewer samples than one batch and
                `drop_last` skips them, or one of its batches has fewer
                samples than there are ranks.
        """
        batch_size = self.batch_size_in(phase)
        settings = (batch_size, self.shuffle_data.value, self.drop_last)
        state = self._on_device.phases.get(phase)
        if state is not None and state.settings == settings:
            return state
        samples = self.samples_in(phase)
        if len(samples) == 0:
            return None
        batches = self._batches(phase, samples, batch_size)
        if len(batches) == 0:
            raise ValueError(
                f"{self.name} has {len(samples)} training samples, fewer than one batch of "
                f"{batch_size}; lower the batch size or pass drop_last=False."
            )
        self._part_of(batches.smallest)  # raises here, not in the middle of an epoch
        state = _PhaseState(settings, self.data_set_in(phase), batches)
        self._on_device.phases[phase] = state
        return state

    def _start(self, state: "_PhaseState", n: int) -> "_StartedBatch":
        """Gathers the rank's part of batch `n` and starts it on its way to
        the device."""
        batch = state.batches.batch(n)
        size = batch.stop - batch.start
        part = self._part_of(size)
        order = state.placed_order(batch)
        values = state.data_set.get_batch(order[batch.start + part.start : batch.start + part.stop])
        tensors = [isinstance(value, self.backend.default_dtype) for value in values]
        moving = [value for value, is_tensor in zip(values, tensors) if is_tensor]
        if self.device is None or not moving:
            transfer = CompletedTransfer(moving)
        else:
            transfer = self.backend.transfer.start(moving, self.device)
        others = [None if is_tensor else self._placed(value) for value, is_tensor in zip(values, tensors)]
        return _StartedBatch(size, transfer, tensors, others)

    def _placed(self, value: Any) -> Any:
        """`value` (no tensor, e.g. a mesh) on the device, brought there once
        and kept: the batches of a group share it."""
        if self.device is None:
            return value
        objects = self._on_device.objects
        if id(value) not in objects:
            objects[id(value)] = (value, on_device(value, self.device))
        return objects[id(value)][1]

    @property
    def runs_in_step(self) -> bool:
        """Whether the batch is gathered inside a compiled training step: if
        the data are arrays on the device of the loader (see
        :attr:`DataSet.arrays`); data in host memory is gathered and moved on
        the host, ahead of the step."""
        arrays = self.data_set.arrays
        if not arrays:
            return False
        device = self.backend.device_of(arrays[0])
        return self.device is None or self.device == device

    def step_inputs(self) -> tuple[tuple, tuple]:
        """The data arrays (fixed) and the order of the epoch on the device,
        the position of the batch in it and the positions within a batch
        (varying); counts the batch as :meth:`forward` does."""
        state = self._phase_state(self.mode)
        batch = state.batches.batch(self._take())
        part = self._part_of(batch.stop - batch.start)
        arrays = state.data_set.arrays
        device = self.backend.device_of(arrays[0])
        order = state.placed_order(batch)
        if isinstance(order, np.ndarray):
            order = self.backend.build_tensor(order, dtype=Int64, device=device)
            state.keep_order(batch, order)
        return tuple(arrays), (
            order,
            self._position(batch.start + part.start, device),
            self._positions(part.stop - part.start, device),
        )

    def forward_in_step(self, fixed: tuple, varying: tuple):
        """The batch gathered from the data arrays at the positions of the
        order: as :meth:`forward`, in operations that can be traced."""
        order, position, positions = varying
        math = self.backend.math
        indices = math.take(order, position + positions, axis=0)
        batch = [math.take(data, indices, axis=0) for data in fixed]
        return tuple(batch) if len(batch) > 1 else batch[0]

    def _position(self, start: int, device):
        """`start` on `device`, made once per start (a copy to the device
        each step would wait for the device in some backends)."""
        key = ("start", start, device)
        positions = self._on_device.positions
        if key not in positions:
            positions[key] = self.backend.build_tensor(start, dtype=Int64, device=device)
        return positions[key]

    def _positions(self, size: int, device):
        """0, ..., size - 1 on `device`, made once per size."""
        key = ("range", size, device)
        positions = self._on_device.positions
        if key not in positions:
            positions[key] = self.backend.math.arange(size, dtype=Int64, device=device)
        return positions[key]

    @property
    def sample_axes(self) -> BatchAxes:
        return self.batch_axes

    def provide_part(self, rank: int, world: int) -> None:
        """As :meth:`DataNode.provide_part`; the ranks agree on the orders
        (those of rank 0), so their parts make up every batch."""
        super().provide_part(rank, world)
        self._on_device = LoaderDeviceState()
        seed = agreed(self.backend, self._order_seed)
        if seed != self._order_seed:
            self._order_seed = seed
            if self.data_set.data_set_loaded:
                self._setup_iteration()

    def _moved_with(self, move: Move) -> None:
        """Move the loader (see :meth:`Node.to`): what was started or placed
        on its device before (`LoaderDeviceState`) is dropped and made anew.
        Its data sets move to another backend with it but stay on their
        devices: the loader gives its batches to its own device. The next
        batch stays the next one."""
        source = self.backend
        changes_backend = move.changes_backend(source)
        if changes_backend or (move.device is not None and move.device != self.device):
            self._on_device = LoaderDeviceState()
        super()._moved_with(move)
        if changes_backend:
            with move.devices_kept():
                for data_set in (self.data_set, self.test_data_set):
                    move.value(data_set, source)

    def upgrade(self, version: int) -> None:
        """See :meth:`~qewton.graphs.nodes.Node.upgrade`; files before
        version 5 hold a position in an order shuffled in place. The splits
        keep their samples, every phase starts with its first batch.

        Args:
            version: The format version of the file.
        """
        if version < 5:
            for name in ("_rng", "_phase_rngs", "_progress", "_phase_data_sets", "_permutation_splits"):
                self.__dict__.pop(name, None)
            self.permutation = np.asarray(self.permutation, dtype=np.int64)
            self.test_permutation = np.asarray(self.test_permutation, dtype=np.int64)
            self._next_batch = {}
        super().upgrade(version)

    def cache(self, n_batches=-1):
        return

    def provides_data_in_phase(self, phase: EvaluationPhase) -> bool:
        if phase == EvaluationPhase.TRAIN:
            return self.splitting_ratio[0] > 0.0
        if phase == EvaluationPhase.VALIDATION:
            return self.splitting_ratio[1] > 0.0
        if phase == EvaluationPhase.TEST:
            return self.test_data_set is not None or self.splitting_ratio[2] > 0.0
        return True  # to predict: all samples


class LoaderDeviceState:
    """What a DataLoader holds on its device: its batches per phase
    (`phases`), positions of a batch (`positions`) and the objects of its
    batches that are no tensors, each with the original (`objects`). Made
    anew from the loader when needed and bound to the device and its
    streams, it is neither saved nor copied: a copy (pickled, e.g. for
    another process) starts empty."""

    def __init__(self) -> None:
        self.phases: dict[EvaluationPhase, _PhaseState] = {}
        self.positions: dict[tuple, Any] = {}
        self.objects: dict[int, tuple[Any, Any]] = {}

    def __reduce__(self):
        return LoaderDeviceState, ()


class _PhaseState:
    """The batches of one phase and what of them is on the device.

    Attributes:
        settings: What determined the batches; others need a new state.
        data_set: Where the samples come from.
        batches: Which samples each batch holds.
        started: The batches started, by number.
    """

    def __init__(self, settings: tuple, data_set: DataSet, batches: PhaseBatches) -> None:
        self.settings = settings
        self.data_set = data_set
        self.batches = batches
        self.started: dict[int, _StartedBatch] = {}
        self._orders: dict[int, Any] = {}

    def placed_order(self, batch: Batch) -> Any:
        """The order of the epoch of `batch` placed by the data set (see
        `DataSet.placed_indices`), once per epoch."""
        if batch.epoch not in self._orders:
            self.keep_order(batch, self.data_set.placed_indices(batch.order))
        return self._orders[batch.epoch]

    def keep_order(self, batch: Batch, order: Any) -> None:
        """Keep `order` as that of the epoch of `batch`, and that of one
        other epoch (the next batch may be the first of the next)."""
        self._orders[batch.epoch] = order
        if len(self._orders) > 2:
            del self._orders[next(iter(self._orders))]


class _StartedBatch:
    """A batch (this rank's part of its `size` samples) on its way to the
    device: its tensors with `transfer`; `others` holds the values that are
    no tensors, `tensors` tells which are."""

    def __init__(self, size: int, transfer: Transfer, tensors: list[bool], others: list) -> None:
        self.size = size
        self._transfer: Transfer | None = transfer
        self._tensors, self._others = tensors, others
        self._values: tuple = ()

    def values(self) -> tuple:
        """The values in the order of the ports, ready on the device."""
        if self._transfer is not None:
            moved = iter(self._transfer.result())
            self._values = tuple(
                next(moved) if is_tensor else other for is_tensor, other in zip(self._tensors, self._others)
            )
            self._transfer = None
        return self._values
