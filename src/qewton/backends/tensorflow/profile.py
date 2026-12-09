import tensorflow as tf

from qewton.backends.profile import MemoryStats, ProfileBackend
from qewton.config.devices import CUDA, Device


class TensorflowProfileBackend(ProfileBackend[tf.Tensor]):
    """Memory is that of TensorFlow's GPU allocator."""

    @staticmethod
    def wait(values: list[tf.Tensor]) -> None:
        if values:
            tf.test.experimental.sync_devices()

    @staticmethod
    def memory(device: Device) -> MemoryStats | None:
        if not isinstance(device, CUDA):
            return None
        info = tf.config.experimental.get_memory_info(f"GPU:{device.index}")
        return MemoryStats(info["current"], info["peak"])

    @staticmethod
    def reset_peak(device: Device) -> bool:
        if not isinstance(device, CUDA):
            return False
        tf.config.experimental.reset_memory_stats(f"GPU:{device.index}")
        return True

    @staticmethod
    def is_out_of_memory(error: BaseException) -> bool:
        return isinstance(error, tf.errors.ResourceExhaustedError)

    @staticmethod
    def environment(device: Device) -> dict[str, str]:
        found = {"tensorflow": tf.__version__}
        if isinstance(device, CUDA):
            gpu = tf.config.list_physical_devices("GPU")[device.index]
            found["cuda"] = str(tf.sysconfig.get_build_info().get("cuda_version"))
            found["device"] = tf.config.experimental.get_device_details(gpu).get("device_name", gpu.name)
        return found
