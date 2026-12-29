"""Base class definitions for all datasets."""

from typing import Any
from abc import ABC, abstractmethod

import numpy as np

from qewton.backends.base import ComputingBackend
from qewton.config.data_configurations import DataConfiguration
from qewton.config.saving.saving import Serializable


class DataSet(ABC, Serializable):
    """Samples of data, taken in batches by a
    :class:`~qewton.data.dataloaders.data_loader.DataLoader`.

    A subclass gives the data its form: `data_configs`, `__len__` and
    `get_batch`. If not every sample can share a batch with every other
    (e.g. samples on different meshes), it also gives their `groups`.
    Order, splits, parts per rank and the way to the device are the
    loader's::

        class MeshDataSet(DataSet):
            def __init__(self, meshes, values, mesh_of_sample):
                self.backend = meshes[0].backend
                self.meshes, self.values = meshes, values
                self.mesh_of_sample = mesh_of_sample

            @property
            def data_configs(self):
                return [
                    DataConfiguration(BatchAxes(None), POINTS, FeatureAxes(U)),
                    DataConfiguration(dtype=Mesh),
                ]

            @property
            def names(self):
                return ["u", "mesh"]

            @property
            def groups(self):
                return self.mesh_of_sample  # a batch lies on one mesh

            def __len__(self):
                return len(self.values)

            def get_batch(self, idcs):
                values = self.backend.math.stack([self.values[i] for i in idcs])
                return [values, self.meshes[self.mesh_of_sample[idcs[0]]]]

    Attributes:
        backend (type[ComputingBackend]): The backend of its data.
    """

    backend: "type[ComputingBackend]"

    @property
    @abstractmethod
    def data_configs(self) -> list[DataConfiguration]:
        """The configuration of each data object over all samples, the first
        axes the `BatchAxes` of the samples; without axes (e.g.
        ``DataConfiguration(dtype=Mesh)``) for an object a batch holds
        once."""

    @property
    def names(self) -> list[str]:
        """The name of each data object, which its port at a loader gets: by
        default that of its variable."""
        return [config.variable_name for config in self.data_configs]

    @property
    def groups(self) -> np.ndarray | None:
        """The group of every sample, if a batch may hold samples of one
        group only; None (default) if any samples may share a batch."""
        return None

    @abstractmethod
    def __len__(self) -> int:
        """The number of samples."""

    @abstractmethod
    def get_batch(self, idcs) -> list[Any]:
        """The samples at `idcs`.

        Args:
            idcs (np.ndarray): Indices of samples, of one group if the data
                set has `groups`; or in the form :meth:`placed_indices`
                gives them.

        Returns:
            list[Any]: One item per data object, in the order of
                `data_configs`. An object that is no tensor (e.g. a mesh)
                is brought to the device of a loader once, so it must not
                change afterwards.
        """

    def __getitem__(self, idx) -> list[Any]:
        """The samples at `idx` (a number, slice or array of indices); a
        number gives a sample without its batch axis."""
        if isinstance(idx, (int, np.integer)):
            batch = self.get_batch(np.arange(len(self))[[idx]])
            return [item[0] if config.axes else item for item, config in zip(batch, self.data_configs)]
        return self.get_batch(np.arange(len(self))[idx])

    @property
    def arrays(self) -> list | None:
        """The data as arrays of the backend on one device, if
        :meth:`get_batch` takes items along their first axis (so a batch can
        be gathered inside a compiled step); None (default) otherwise."""
        return None

    def placed_indices(self, order):
        """The indices `order` placed where :meth:`get_batch` gathers with
        them fastest, e.g. on the device of the data. Slices of the result
        are valid indices of :meth:`get_batch`; a loader places the order of
        its samples once per epoch instead of once per batch.

        Args:
            order (np.ndarray): Indices of samples.

        Returns:
            The indices in the form :meth:`get_batch` takes; `order` itself
                unless overridden.
        """
        return order

    def get_continuous_batch(self, start_idx, end_idx) -> list[Any]:
        """The samples from `start_idx` up to (not including) `end_idx`, in
        the form of :meth:`get_batch`."""
        return self.get_batch(np.arange(start_idx, end_idx))

    def load_complete_data(self, variable=None, data_item=None):
        """All samples: a list of the data objects, or one of them.

        Args:
            variable (str, optional): The name of the data object to return.
            data_item (int, optional): The number of the data object to
                return.
        """
        data = self.get_continuous_batch(0, len(self))
        if variable is not None:
            data_item = self.names.index(variable)
        return data if data_item is None else data[data_item]

    def setup(self):
        """Optional setup method for subclasses to override."""
        pass

    @property
    def metadata(self) -> dict:
        """Optional metadata associated with the dataset (e.g., HDF5 attributes)."""
        return {}

    @property
    def data_set_loaded(self) -> bool:
        """Check if the dataset is fully loaded into memory.

        Returns:
            bool: True if all data objects are loaded, False otherwise.
        """
        return True
