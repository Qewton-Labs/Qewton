from abc import ABC, abstractmethod
from typing import Generic

from qewton.backends.base import Backend, TensorType
from qewton.config.devices import Device
from qewton.config.dtypes import Int64


class Transfer(ABC, Generic[TensorType]):
    """Values on their way to a device, started by `TransferBackend.start`.

    Starting a transfer returns at once; the values are moved while the
    caller goes on, e.g. while a training step runs. `result` returns them,
    ready to use on the device."""

    @abstractmethod
    def result(self) -> list[TensorType]:
        """The values on the device, in the order they were given."""


class CompletedTransfer(Transfer[TensorType]):
    """A transfer that was done when it was started."""

    def __init__(self, values: list[TensorType]):
        self._values = values

    def result(self) -> list[TensorType]:
        return self._values


class TransferBackend(Backend[TensorType], protocol=True):
    """Moves values to a device while the caller goes on; `Backend.to` moves
    them at once."""

    @staticmethod
    def index_dtype(n: int) -> type:
        """The dtype of indices into `n` items moved to a device (e.g. the
        order of a data set): Int64, unless the backend copies a narrower
        one without waiting."""
        return Int64

    @staticmethod
    @abstractmethod
    def start(values: list[TensorType], device: Device | str) -> Transfer[TensorType]:
        """Starts moving `values` to `device`.

        Args:
            values: The values, e.g. a batch of inputs and targets.
            device: The device they are used on.

        Returns:
            Transfer: The values on their way; a backend that cannot move
                them while the caller goes on returns a `CompletedTransfer`.
        """
