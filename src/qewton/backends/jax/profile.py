import jax
import jaxlib

from qewton.backends.jax.device import get_jax_device
from qewton.backends.profile import MemoryStats, ProfileBackend
from qewton.config.devices import CUDA, Device


class JaxProfileBackend(ProfileBackend[jax.Array]):
    """JAX cannot reset its peak memory: it is the peak since the start."""

    @staticmethod
    def wait(values: list[jax.Array]) -> None:
        jax.block_until_ready(values)

    @staticmethod
    def memory(device: Device) -> MemoryStats | None:
        if not isinstance(device, CUDA):
            return None
        stats = get_jax_device(device).memory_stats()
        if stats is None:
            return None
        return MemoryStats(stats["bytes_in_use"], stats["peak_bytes_in_use"])

    @staticmethod
    def reset_peak(device: Device) -> bool:
        return False

    @staticmethod
    def is_out_of_memory(error: BaseException) -> bool:
        return isinstance(error, jax.errors.JaxRuntimeError) and "RESOURCE_EXHAUSTED" in str(error)

    @staticmethod
    def environment(device: Device) -> dict[str, str]:
        found = {"jax": jax.__version__, "jaxlib": jaxlib.__version__}
        if isinstance(device, CUDA):
            found["device"] = get_jax_device(device).device_kind
        return found
