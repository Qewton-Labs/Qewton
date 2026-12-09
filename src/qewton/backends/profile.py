from abc import abstractmethod
from dataclasses import dataclass

from qewton.backends.base import Backend, TensorType
from qewton.config.devices import Device


@dataclass(frozen=True)
class MemoryStats:
    """The memory a backend holds for values on a device, in bytes.

    Args:
        in_use: Bytes held now.
        peak: Most bytes held since the last reset of the peak
            (`ProfileBackend.reset_peak`), or since the backend started where
            it cannot reset its peak.
    """

    in_use: int
    peak: int


class ProfileBackend(Backend[TensorType], protocol=True):
    """Measures the work of a backend: waits for it, reads the memory it
    holds on a device and names the environment it runs in."""

    @staticmethod
    @abstractmethod
    def wait(values: list[TensorType]) -> None:
        """Returns once `values` are computed and the work queued before
        them on their devices has run. Values of a backend that computes
        while the caller goes on (a GPU) are otherwise not done when the
        call that made them returns."""

    @staticmethod
    @abstractmethod
    def memory(device: Device) -> MemoryStats | None:
        """The memory the backend holds for values on `device`, or None where
        it does not report it (e.g. on the CPU)."""

    @staticmethod
    @abstractmethod
    def reset_peak(device: Device) -> bool:
        """Starts a new peak at the memory held now on `device`.

        Returns:
            bool: Whether the peak was reset; False where the backend cannot
                reset it (its peak then is the peak since it started).
        """

    @staticmethod
    @abstractmethod
    def is_out_of_memory(error: BaseException) -> bool:
        """Whether `error` says that the backend ran out of device memory."""

    @staticmethod
    @abstractmethod
    def environment(device: Device) -> dict[str, str]:
        """The versions of the backend's libraries and the model of
        `device`, by name (e.g. ``{"torch": "2.12.0", "device":
        "NVIDIA RTX A6000"}``)."""
