import numpy as np

from qewton.backends.profile import MemoryStats, ProfileBackend
from qewton.config.devices import Device


class NumpyProfileBackend(ProfileBackend[np.ndarray]):
    """NumPy computes on the CPU before a call returns and reports no
    memory."""

    @staticmethod
    def wait(values: list[np.ndarray]) -> None:
        pass

    @staticmethod
    def memory(device: Device) -> MemoryStats | None:
        return None

    @staticmethod
    def reset_peak(device: Device) -> bool:
        return False

    @staticmethod
    def is_out_of_memory(error: BaseException) -> bool:
        return isinstance(error, MemoryError)

    @staticmethod
    def environment(device: Device) -> dict[str, str]:
        return {"numpy": np.__version__}
