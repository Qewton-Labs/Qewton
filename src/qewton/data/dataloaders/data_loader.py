"""The DataLoader: batches, shuffles and splits a DataSet for the graph."""

from typing import Any, NamedTuple
import json
import math
import numpy as np

from qewton.backends import Backend, TensorType
from qewton.backends.transfer import CompletedTransfer, Transfer
from qewton.config.axes import BatchAxes, AxesDim
from qewton.config.data_configurations import DataConfiguration
from qewton.config.dtypes import Int64
from qewton.config.saving.loading import Deserializer
from qewton.data.dataloaders.base import DataNode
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

    When a batch is taken, the next one is gathered and started on its way
    to the device (see :class:`~qewton.backends.transfer.TransferBackend`),
    so it is copied while the step runs. It is used if the next run
    asks for the same batch, i.e. in the same phase with the same batch
    size; otherwise it is dropped. This keeps one more batch in memory.

    In a graph run, each step of a phase (see
    :meth:`~qewton.graphs.graphs.Graph.run`) takes the next batch; a
    repeated step, e.g. another evaluation of an L-BFGS step, gets the same
    batch again.

    In training, the samples left after the last full batch of an epoch
    are skipped (`drop_last`), so all training batches have one shape and
    a compiled training step is compiled once; they come in a later epoch,
    as the order is shuffled.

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
            to shuffle the indices at the start of an epoch. Defaults to True.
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
            after the last full batch of an epoch (validation and test take
            all). Defaults to True.

    Raises:
        ValueError: At the first training batch, if `drop_last` and the
            training split has fewer samples than one batch.
    """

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
        # the seed of the orders: of the first order, and of the reshuffles
        # of each phase (independent, so a phase does not change another)
        self._order_seed = self._seed_of_order(shuffle_seed, backend)
        self._rng = np.random.default_rng(self._order_seed)
        self._phase_rngs: dict[EvaluationPhase, np.random.Generator] = {}
        self.permutation = []
        self.test_permutation = []
        self._permutation_splits = {}
        self._phase_data_sets = {}
        # per phase: the position in its split, the batch started ahead and
        # the step of the last batch with the batch
        self._progress: dict[EvaluationPhase, int] = {}
        self._next_batches: dict[EvaluationPhase, _StartedBatch] = {}
        self._last_batches: dict[EvaluationPhase, tuple[int, Any]] = {}
        self._placed_splits: dict[EvaluationPhase, Any] = {}
        self._step_positions: dict = {}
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
            assert [c.variable_name for c in self.test_data_set.data_configs] == [
                c.variable_name for c in self.data_set.data_configs
            ], "test_data_set must provide the same variables as data_set."
        else:
            batch_sizes_of_data_set.append(self.test_batch_size)
        largest_batch_size = max(batch_sizes_of_data_set)

        # Build output ports based on dataset configurations. All outputs
        # share one batch axes, bound to the batch size of the current phase.
        self._output_ports = []
        self.batch_axes = BatchAxes(AxesDim(self._phase_batch_size))
        for config in self.data_set.data_configs:
            axes = list(config.axes)
            assert isinstance(axes[0], BatchAxes), "In DataSets, \
                the first axes should be the batch axes."
            assert len(axes[0].shape) == 1, "Multi-dimensional \
                batch axes not supported for batching."
            assert (
                axes[0].shape[0].size >= largest_batch_size
            ), "Batch can not be larger than dataset size."
            axes[0] = self.batch_axes
            new_config = DataConfiguration(
                *axes, dtype=backend.default_dtype if backend else Any
            )
            self._output_ports.append(
                OutputPort(
                    new_config,
                    self,
                    name=config.variable_name,
                )
            )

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

    def _set_permutation(self):
        """Resets the data permutation based on shuffling settings."""
        if self.shuffle_data.value:
            self.permutation = self._rng.permutation(len(self.data_set))
            if self.test_data_set is not None:
                self.test_permutation = self._rng.permutation(len(self.test_data_set))
        else:
            self.permutation = np.arange(len(self.data_set))
            if self.test_data_set is not None:
                self.test_permutation = np.arange(len(self.test_data_set))

    def _setup_iteration(self):
        """Draws the order of the samples and splits it for the evaluation
        phases (Train, Val, Test).
        """
        self._progress = {}
        self._next_batches = {}
        self._last_batches = {}
        self._placed_splits = {}
        self._set_permutation()
        self._split_permutation()

    def _split_permutation(self):
        """Splits the order of the samples for the evaluation phases. The
        splits are views of `permutation`: reshuffling one changes the order
        of all samples too."""
        n_samples = len(self.permutation)
        r_train, r_val, _ = self.splitting_ratio

        train_end = int(r_train * n_samples)
        val_end = train_end + int(r_val * n_samples)

        if self.test_data_set is not None:
            test_indices = self.test_permutation
            test_data_set = self.test_data_set
        else:
            test_indices = self.permutation[val_end:n_samples]
            test_data_set = self.data_set

        self._permutation_splits = {
            EvaluationPhase.TRAIN: self.permutation[0:train_end],
            EvaluationPhase.VALIDATION: self.permutation[train_end:val_end],
            EvaluationPhase.TEST: test_indices,
            EvaluationPhase.ALWAYS: self.permutation[0:n_samples],
        }
        self._phase_data_sets = {
            EvaluationPhase.TRAIN: self.data_set,
            EvaluationPhase.VALIDATION: self.data_set,
            EvaluationPhase.TEST: test_data_set,
            EvaluationPhase.ALWAYS: self.data_set,
        }

    def __len__(self):
        return math.ceil(len(self.data_set) / self.batch_size)

    @property
    def training_batches(self) -> int:
        samples = int(self.splitting_ratio[0] * len(self.data_set))
        if self.drop_last:
            return samples // self.batch_size
        return math.ceil(samples / self.batch_size)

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
        """Executes the data loading for one batch.

        Returns the batch at the current position of the split of the
        current phase on the device, advances the position (reshuffling the
        split once it is exhausted) and starts the next batch. Each phase
        keeps its own position: a validation run in between does not move
        the training data. In the step of the last batch of the phase
        (:meth:`~qewton.graphs.nodes.Node.set_step`), returns that batch
        again.
        """
        split_indices = self._permutation_splits[self.mode]
        if len(split_indices) == 0:
            return
        last = self._last_batches.get(self.mode)
        if self.step is not None and last is not None and last[0] == self.step:
            return last[1]
        start = self._batch_start(split_indices)
        started = self._start_batch(start)
        self._batch_done(split_indices, start + len(started.indices))
        # the next batch starts before this one is waited for: a transfer
        # that waits for the device's queue (TensorFlow) then waits only for
        # the steps before this one
        self._next_batches[self.mode] = self._start_batch(self._progress[self.mode])
        batch = started.transfer.result()
        batch = tuple(batch) if len(batch) > 1 else batch[0]
        if self.step is not None:
            self._last_batches[self.mode] = (self.step, batch)
        return batch

    def _batch_start(self, split_indices: np.ndarray) -> int:
        """Where the next batch of the current split starts; at the end of
        the split, the split starts again (reshuffled)."""
        if self._progress.get(self.mode, 0) >= self._end_of(split_indices):
            self._restart_split(split_indices)
        return self._progress.get(self.mode, 0)

    def _batch_done(self, split_indices: np.ndarray, stop: int) -> None:
        """The batch up to `stop` is taken: the position moves there, and at
        the end of the split the split starts again (reshuffled; a batch
        must be taken from the order before)."""
        self._progress[self.mode] = stop
        if stop >= self._end_of(split_indices):
            self._restart_split(split_indices)

    def _end_of(self, split_indices: np.ndarray) -> int:
        """Where the batches of the current split end: in training with
        `drop_last` after the last full batch."""
        if not self.drop_last or self.mode != EvaluationPhase.TRAIN:
            return len(split_indices)
        end = len(split_indices) - len(split_indices) % self.current_batch_size
        if end == 0:
            raise ValueError(
                f"{self.name} has {len(split_indices)} training samples, fewer than one batch of "
                f"{self.current_batch_size}; lower the batch size or pass drop_last=False."
            )
        return end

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
        return self._device is None or self._device == device

    def step_inputs(self) -> tuple[tuple, tuple]:
        """The data arrays (fixed) and the order of the split on the device,
        the position of the batch in it and the positions within a batch
        (varying); advances the position as :meth:`forward` does."""
        split_indices = self._permutation_splits[self.mode]
        start = self._batch_start(split_indices)
        size = min(self.current_batch_size, len(split_indices) - start)
        order = self._order_on_device()
        self._batch_done(split_indices, start + size)
        device = self.backend.device_of(order)
        return tuple(self._phase_data_sets[self.mode].arrays), (
            order, self._position(start, device), self._positions(size, device)
        )

    def forward_in_step(self, fixed: tuple, varying: tuple):
        """The batch gathered from the data arrays at the positions of the
        order: as :meth:`forward`, in operations that can be traced."""
        order, position, positions = varying
        math = self.backend.math
        indices = math.take(order, position + positions, axis=0)
        batch = [math.take(data, indices, axis=0) for data in fixed]
        return tuple(batch) if len(batch) > 1 else batch[0]

    def _order_on_device(self):
        """The order of the current split as tensor on the device of the
        data, made once per order."""
        order = self._placed_split()
        if isinstance(order, np.ndarray):
            device = self.backend.device_of(self._phase_data_sets[self.mode].arrays[0])
            order = self.backend.build_tensor(order, dtype=Int64, device=device)
            self._placed_splits[self.mode] = order
        return order

    def _position(self, start: int, device):
        """`start` on `device`, made once per start (a copy to the device
        each step would wait for the device in some backends)."""
        key = ("start", start, device)
        if key not in self._step_positions:
            self._step_positions[key] = self.backend.build_tensor(start, dtype=Int64, device=device)
        return self._step_positions[key]

    def _positions(self, size: int, device):
        """0, ..., size - 1 on `device`, made once per size."""
        key = ("range", size, device)
        if key not in self._step_positions:
            self._step_positions[key] = self.backend.math.arange(size, dtype=Int64, device=device)
        return self._step_positions[key]

    def _restart_split(self, split_indices: np.ndarray) -> None:
        self._progress[self.mode] = 0
        if self.shuffle_data.value:
            if self.mode not in self._phase_rngs:
                order = np.random.SeedSequence(self._order_seed, spawn_key=(self.mode.value,))
                self._phase_rngs[self.mode] = np.random.default_rng(order)
            self._phase_rngs[self.mode].shuffle(split_indices)
            # splits are views of one permutation: every order changed
            self._placed_splits = {}

    def _start_batch(self, start: int) -> "_StartedBatch":
        """The batch of the current split from position `start`: the one
        the phase started before if it has the same data set and indices,
        else a new one."""
        stop = start + self.current_batch_size
        indices = self._permutation_splits[self.mode][start:stop].copy()
        data_set = self._phase_data_sets[self.mode]
        started = self._next_batches.pop(self.mode, None)
        if (
            started is not None
            and started.data_set is data_set
            and np.array_equal(started.indices, indices)
        ):
            return started
        values = data_set.get_batch(self._placed_split()[start:stop])
        if self._device is None:
            transfer = CompletedTransfer(values)
        else:
            transfer = self.backend.transfer.start(values, self._device)
        return _StartedBatch(data_set, indices, transfer)

    def _placed_split(self):
        """The order of the current split placed by its data set (see
        `DataSet.placed_indices`), once per order."""
        if self.mode not in self._placed_splits:
            data_set = self._phase_data_sets[self.mode]
            order = self._permutation_splits[self.mode]
            self._placed_splits[self.mode] = data_set.placed_indices(order)
        return self._placed_splits[self.mode]

    def to(self, device):
        """Move the loader to `device`: what was started or placed on the
        device before (the next batch, the placed orders, the batch of the
        last step, the positions of a batch) is dropped and made anew on the
        new device."""
        if device != self._device:
            self.__dict__.update(_empty_device_state())
        super().to(device)

    def __getstate__(self):
        # a started batch is bound to its device stream and is started anew;
        # placed orders are placed anew
        return {**self.__dict__, **_empty_device_state()}

    def _collect_serializable_attributes(self) -> tuple[list, list]:
        # As for pickling, what is bound to the device is not saved. The
        # splits are split from the order again on load: saved, they would
        # be loaded as copies, no longer views of one order.
        state = self.__getstate__()
        del state["_permutation_splits"]
        # A numpy Generator can not be saved: the states of the bit
        # generators are, so a loaded loader shuffles on where this one
        # stopped. They are saved as JSON text, since a dict is only filled
        # after load() is called.
        state["_rng"] = json.dumps(self._rng.bit_generator.state)
        state["_phase_rngs"] = json.dumps(
            [
                [phase.value, rng.bit_generator.state]
                for phase, rng in self._phase_rngs.items()
            ]
        )
        return list(state), list(state.values())

    def load(self, serializer: Deserializer, data_config: dict) -> None:
        super().load(serializer, data_config)
        self._rng = _generator(json.loads(self._rng))
        self._phase_rngs = {
            EvaluationPhase(phase): _generator(state)
            for phase, state in json.loads(self._phase_rngs)
        }
        self._permutation_splits = {}
        # a loader that was set up has an order (an array; else an empty list)
        if len(self.permutation) > 0:
            self._split_permutation()

    def cache(self, n_batches=-1):
        return

    def provides_data_in_phase(self, phase: EvaluationPhase) -> bool:
        if phase == EvaluationPhase.TRAIN:
            return self.splitting_ratio[0] > 0.0
        if phase == EvaluationPhase.VALIDATION:
            return self.splitting_ratio[1] > 0.0
        if phase == EvaluationPhase.TEST:
            return self.test_data_set is not None or self.splitting_ratio[2] > 0.0
        if phase == EvaluationPhase.ALWAYS:
            return (
                self.splitting_ratio[0] > 0.0
                and self.splitting_ratio[1] > 0.0
                and (self.test_data_set is not None or self.splitting_ratio[2] > 0.0)
            )
        return False


def _empty_device_state() -> dict:
    """The state of a DataLoader bound to its device, empty: the started
    next batches, the batches of the last steps, the placed orders and the
    positions of a batch."""
    return {"_next_batches": {}, "_last_batches": {}, "_placed_splits": {}, "_step_positions": {}}


def _generator(state: dict) -> np.random.Generator:
    """A numpy Generator whose bit generator is in `state`."""
    rng = np.random.default_rng()
    rng.bit_generator.state = state
    return rng


class _StartedBatch(NamedTuple):
    """A batch started by a DataLoader: its data set, its indices and the
    transfer bringing it to the device."""

    data_set: DataSet
    indices: np.ndarray
    transfer: Transfer
