"""The MeshDataLoader: batches of samples on one mesh each, with the mesh."""

import numpy as np

from qewton.backends import Backend, TensorType
from qewton.config.data_configurations import DataConfiguration
from qewton.data.dataloaders.data_loader import DataLoader, _StartedBatch
from qewton.data.datasets import DataSet
from qewton.data.datasets.mesh_data.meshdataset import MeshDataset
from qewton.geometries.discrete.meshes.mesh import Mesh
from qewton.graphs.nodes import OutputPort
from qewton.optim.base import EvaluationPhase
from qewton.optim.parameters.number_hyperparameter import DiscreteHyperparameter
from qewton.optim.parameters.categorical_hyperparameter import CategoricalHyperparameter


class MeshDataLoader(DataLoader[TensorType]):
    """A DataLoader whose batches each hold samples of one mesh, for models
    that work on the graph of the mesh (e.g. a multiscale GNN): one mesh,
    and so one hierarchy, per batch.

    Every pass over a split (an epoch) shuffles the samples of each mesh,
    cuts them into batches of the batch size, and shuffles the order of the
    batches. The last batch of a mesh is smaller (50 samples in batches of 16
    give 16, 16, 16 and 2). Without shuffling, the batches come mesh
    by mesh, in the order of the samples.

    After the ports of the data set's variables comes the port `mesh`, with
    the :class:`~qewton.geometries.discrete.meshes.mesh.Mesh` of the batch.
    a node takes it with an input annotated ``mesh: Mesh``.

    From its data sets, the loader uses, besides the interface of
    :class:`~qewton.data.datasets.DataSet`:

    - ``meshes``: the list of meshes;
    - ``mesh_index``: an integer array with the index in ``meshes`` of the
      mesh of every sample.

    Args:
        data_set (MeshDataset): The source data set, split into Train/
            Validation/Test according to `splitting_ratio`.
        batch_size: The largest number of samples per batch in training,
            and in every phase without a batch size of its own.
        splitting_ratio: Proportions of the (Train, Validation, Test) splits
            of `data_set`. Defaults to (1.0, 0.0, 0.0).
        shuffle_data: Whether to shuffle the batches every epoch. Defaults to
            True.
        shuffle_seed: Seed of the order of the samples. None (default) draws
            it from the backend's generator, so `set_seed` determines it.
        backend: The backend of the data. Defaults to that of `data_set`.
        name: The name of the loader. Defaults to "MeshDataLoader".
        test_data_set (MeshDataset | None): A separate data set for the Test
            split. Defaults to None.
        validation_batch_size: The largest number of samples per batch in
            validation. Defaults to None, i.e. `batch_size`.
        test_batch_size: The largest number of samples per batch in testing.
            Defaults to None, i.e. `batch_size`.

    Raises:
        TypeError: If `data_set` or `test_data_set` is not a MeshDataset.
        ValueError: If a variable of `data_set` is named "mesh".
    """

    def __init__(
        self,
        data_set: MeshDataset,
        batch_size: int | DiscreteHyperparameter | CategoricalHyperparameter,
        splitting_ratio: tuple[float, float, float] = (1.0, 0.0, 0.0),
        shuffle_data: bool | CategoricalHyperparameter = True,
        shuffle_seed: int | None = None,
        backend: type[Backend[TensorType]] | None = None,
        name: str = "MeshDataLoader",
        test_data_set: MeshDataset | None = None,
        validation_batch_size: (
            int | DiscreteHyperparameter | CategoricalHyperparameter | None
        ) = None,
        test_batch_size: (
            int | DiscreteHyperparameter | CategoricalHyperparameter | None
        ) = None,
    ):
        for argument, value in (("data_set", data_set), ("test_data_set", test_data_set)):
            if value is not None and not isinstance(value, MeshDataset):
                raise TypeError(
                    f"{type(self).__name__} needs a MeshDataset as {argument}, "
                    f"got {type(value).__name__}."
                )
        if "mesh" in [config.variable_name for config in data_set.data_configs]:
            raise ValueError(
                f"{type(self).__name__} outputs the mesh of a batch on the port 'mesh', "
                "so no variable of the data set may be named 'mesh'."
            )
        super().__init__(
            data_set=data_set,
            batch_size=batch_size,
            splitting_ratio=splitting_ratio,
            shuffle_data=shuffle_data,
            shuffle_seed=shuffle_seed,
            backend=backend,
            name=name,
            test_data_set=test_data_set,
            validation_batch_size=validation_batch_size,
            test_batch_size=test_batch_size,
            drop_last=False,
        )
        self.mesh_port = OutputPort(DataConfiguration(dtype=Mesh), self, name="mesh")
        self._output_ports.append(self.mesh_port)

    def _arrange(
        self, split_indices: np.ndarray, rng: np.random.Generator | None
    ) -> None:
        """Group the split by mesh, keeping the order within each mesh, cut
        each group into batches and, with `rng`, shuffle the batches."""
        if len(split_indices) == 0:
            return
        mesh_index = self._phase_data_sets[self.mode].mesh_index
        by_mesh = split_indices[np.argsort(mesh_index[split_indices], kind="stable")]
        group_starts = np.flatnonzero(np.diff(mesh_index[by_mesh])) + 1
        bounds = [0, *group_starts.tolist(), len(by_mesh)]
        size = self.current_batch_size
        batches = [
            by_mesh[start : min(start + size, end)]
            for begin, end in zip(bounds[:-1], bounds[1:])
            for start in range(begin, end, size)
        ]
        if rng is not None:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        split_indices[:] = np.concatenate(batches)

    def _batch_stop(self, split_indices: np.ndarray, start: int) -> int:
        """The end of the batch from `start`: after the batch size, or before
        the first sample of another mesh."""
        stop = super()._batch_stop(split_indices, start)
        mesh_index = self._phase_data_sets[self.mode].mesh_index
        meshes = mesh_index[split_indices[start:stop]]
        other = np.flatnonzero(meshes != meshes[0])
        return start + int(other[0]) if len(other) > 0 else stop

    def _batch_values(self, started: _StartedBatch) -> list:
        """The values of the batch, then its mesh. The mesh does not take
        part in the transfer, which moves tensors only: it was moved by
        :meth:`to`."""
        data_set = started.data_set
        mesh = data_set.meshes[int(data_set.mesh_index[started.indices[0]])]
        return [*started.transfer.result(), mesh]

    @staticmethod
    def _batch_count(data_set: DataSet, indices: np.ndarray, batch_size: int) -> int:
        """The number of batches of a pass over the samples `indices`."""
        counts = np.bincount(data_set.mesh_index[indices], minlength=len(data_set.meshes))
        return int(np.sum(-(-counts // batch_size)))

    def __len__(self) -> int:
        """The number of training batches of a pass over the whole data set."""
        return self._batch_count(
            self.data_set, np.arange(len(self.data_set)), self.batch_size
        )

    @property
    def training_batches(self) -> int:
        """The number of batches of a pass over the training split."""
        if not self._permutation_splits:
            self.build()
        train = self._permutation_splits[EvaluationPhase.TRAIN]
        return self._batch_count(self.data_set, train, self.batch_size)

    def to(self, device):
        """Move the loader and the meshes of its data sets, with their cached
        hierarchies, to `device`."""
        super().to(device)
        for data_set in (self.data_set, self.test_data_set):
            if data_set is not None:
                for mesh in data_set.meshes:
                    mesh.to(device)
