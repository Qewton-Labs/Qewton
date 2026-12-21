"""Base class definitions for all datasets."""

from typing import Any
from abc import ABC, abstractmethod


from qewton.backends.base import ComputingBackend
from qewton.config.data_configurations import DataConfiguration
from qewton.config.saving.saving import Serializable


class DataSet(ABC, Serializable):
    """Abstract base class for all datasets.

    A DataSet provides a standard interface for accessing data samples,
    batches, and configuration metadata. It supports both eager and lazy loading.

    Attributes:
        backend (type[ComputingBackend]): The backend of its data.
    """

    backend: "type[ComputingBackend]"

    @property
    @abstractmethod
    def data_configs(self) -> list[DataConfiguration]:
        """Returns the data configurations for the data stored in this dataset."""
        pass

    @abstractmethod
    def __len__(self):
        return 0

    @abstractmethod
    def __getitem__(self, idx):
        """Access data at a specific index."""
        pass

    @abstractmethod
    def get_batch(self, idcs) -> list[Any]:
        """Retrieve a batch of data given a list of indices.

        Args:
            idcs (list[int]): Indices of the samples to retrieve.

        Returns:
            list[Any]: A list where each element corresponds to a data object
                (e.g., input tensors, targets).
        """
        pass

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

    @abstractmethod
    def get_continuous_batch(self, start_idx, end_idx) -> list[Any]:
        """Retrieve a continuous slice of data.

        Args:
            start_idx (int): Starting index.
            end_idx (int): Ending index.

        Returns:
            list[Any]: Sliced data objects.
        """
        pass

    @abstractmethod
    def load_complete_data(self, variable=None, data_item=None):
        """Fully load the data into memory.
        Many subclasses provide *lazy* slicing, where data is only read from the
        disk when needed.

        This returns the whole dataset at once.
        """
        return self[:]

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
