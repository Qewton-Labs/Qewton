from pathlib import Path
import numpy as np

from qewton.backends.numpy.dtypes import DTYPES
from qewton.config.dtypes import Float32

from qewton.backends.base import ComputingBackend
from qewton.backends.precision import Float32Precision
from qewton.backends.selection import register_backend
from qewton.backends.numpy.math import NumpyMathBackend
from qewton.backends.numpy.random import NumpyRandomBackend
from qewton.backends.numpy.linalg import NumpyLinAlgBackend
from qewton.backends.numpy.transfer import NumpyTransferBackend
from qewton.backends.numpy.profile import NumpyProfileBackend
from qewton.backends.numpy.parallel import NumpyParallelBackend
from qewton.config.devices import Device, cpu


class NumPyBackend(ComputingBackend[np.ndarray]):
    default_dtype = np.ndarray
    on_host = True

    math = NumpyMathBackend
    random = NumpyRandomBackend
    linalg = NumpyLinAlgBackend
    transfer = NumpyTransferBackend
    profile = NumpyProfileBackend
    parallel = NumpyParallelBackend

    dtypes = DTYPES

    @classmethod
    def from_numpy(cls, data, dtype=Float32):
        return data.astype(DTYPES.native(dtype))

    @classmethod
    def build_tensor(cls, data, dtype=Float32, device: Device | str = cpu) -> np.ndarray:
        cls._check_device(device)
        return np.array(data, dtype=DTYPES.native(dtype))

    @classmethod
    def get_device(cls, device):
        return "cpu"  # NumPy always operates on CPU

    @classmethod
    def available_devices(cls):
        return [cpu]

    @classmethod
    def compile(cls, function, differentiated):
        return function  # NumPy runs eagerly

    @classmethod
    def device_of(cls, data) -> Device:
        return cpu

    @classmethod
    def to(cls, data, device):
        cls._check_device(device)
        return data

    @classmethod
    def _check_device(cls, device) -> None:
        if device not in (cpu, "cpu"):
            raise ValueError(f"NumPyBackend does not support the device {device}.")

    @classmethod
    def move_to_same_device(cls, data, reference):
        return data  # always on cpu

    @classmethod
    def cast_dtype(cls, data: np.ndarray, dtype):
        return data.astype(DTYPES.native(dtype))

    @classmethod
    def to_numpy(cls, data: np.ndarray) -> np.ndarray:
        return data

    @classmethod
    def exchanged(cls, data: np.ndarray) -> np.ndarray:
        # other libraries take dense memory only (TensorFlow raises, JAX
        # misreads other strides), which NumPy exports only if it may be written
        data = np.ascontiguousarray(data)
        return data if data.flags.writeable else data.copy()

    @classmethod
    def from_exchanged(cls, exchanged) -> np.ndarray:
        return np.from_dlpack(exchanged)

    @classmethod
    def copy(cls, data: np.ndarray) -> np.ndarray:
        return np.array(data, copy=True)

    @classmethod
    def save_data(cls, data, path: str | Path):
        path = Path(path)
        if path.suffix != ".npy":
            path = path.with_suffix(".npy")
        np.save(path, data)

    @classmethod
    def load_data(cls, path: str | Path):
        path = Path(path)
        if path.suffix != ".npy":
            path = path.with_suffix(".npy")
        return np.load(path, allow_pickle=True)

    @classmethod
    def memory_consumption(cls, data) -> int:
        """Returns the memory consumption of the given data in bytes.

        Args:
            data (np.ndarray): The data to calculate the memory consumption of.
        """
        return data.nbytes

    @classmethod
    def apply_float32_precision(cls, precision: Float32Precision) -> None:
        # NumPy computes on the CPU in full precision only.
        return None

    @classmethod
    def apply_cpu_threads(cls, threads: int) -> None:
        # NumPy's own operations use one thread; its BLAS reads its threads
        # from the environment (OMP_NUM_THREADS, ...) when NumPy is imported.
        return None

    @classmethod
    def apply_determinism(cls, deterministic: bool) -> None:
        # NumPy computes deterministically.
        return None


register_backend(NumPyBackend)
