import numpy as np

from qewton.backends.transfer import CompletedTransfer, Transfer, TransferBackend
from qewton.config.devices import Device, cpu


class NumpyTransferBackend(TransferBackend[np.ndarray]):
    """NumPy knows only the CPU, where its values already are."""

    @staticmethod
    def start(values: list[np.ndarray], device: Device | str) -> Transfer[np.ndarray]:
        if device not in (cpu, "cpu"):
            raise ValueError(f"NumPyBackend does not support the device {device}.")
        return CompletedTransfer(values)
