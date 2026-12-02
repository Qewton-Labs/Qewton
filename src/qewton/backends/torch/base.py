import importlib.util
from pathlib import Path
import torch

# Triton (loaded by torch for compiling, e.g. when the first optimizer is
# created) crashes the process if TensorFlow's native libraries are loaded
# before it; loading it with torch keeps both usable in one process.
if importlib.util.find_spec("triton") is not None:
    import triton  # noqa: F401

from qewton.backends.torch.device import get_torch_device
from qewton.config.devices import Device, cpu, cuda
from qewton.backends.torch.dtypes import DTYPES
from qewton.config.dtypes import Float32
from qewton.backends.base import DeepLearningBackend
from qewton.backends.torch.grad import TorchGradBackend
from qewton.backends.torch.nn import TorchNNBackend
from qewton.backends.torch.optim import TorchOptimBackend
from qewton.backends.torch.linalg import TorchLinAlgBackend
from qewton.backends.torch.param import TorchParameterBackend
from qewton.backends.torch.math import TorchMathBackend
from qewton.backends.torch.random import TorchRandomBackend


class TorchBackend(DeepLearningBackend[torch.Tensor]):
    """
    The Backend that implements all functionalities in PyTorch.
    """

    math = TorchMathBackend
    nn = TorchNNBackend
    grad = TorchGradBackend
    optim = TorchOptimBackend
    linalg = TorchLinAlgBackend
    param = TorchParameterBackend
    random = TorchRandomBackend

    default_dtype = torch.Tensor

    dtypes = DTYPES

    @classmethod
    def to(cls, data: torch.Tensor, device):
        return data.to(cls.get_device(device))

    @classmethod
    def move_to_same_device(cls, data, reference) -> torch.Tensor:
        if hasattr(reference, "device"):
            device = reference.device
            return data.to(device)
        return data

    @classmethod
    def from_numpy(cls, data, dtype=Float32):
        return torch.from_numpy(data).to(DTYPES.native(dtype))

    @classmethod
    def get_device(cls, device: Device):
        return get_torch_device(device)

    @classmethod
    def device_of(cls, data: torch.Tensor) -> Device:
        if data.device.type == "cuda":
            return cuda(data.device.index)
        if data.device.type == "cpu":
            return cpu
        raise ValueError(f"TorchBackend does not support the device {data.device}.")

    @classmethod
    def build_tensor(
        cls, data, dtype=Float32, device: Device | str = cpu
    ) -> torch.Tensor:
        converted_type = DTYPES.native(dtype)
        if isinstance(data, torch.Tensor):
            return data.to(dtype=converted_type)
        return torch.tensor(data, dtype=converted_type, device=cls.get_device(device))

    @classmethod
    def cast_dtype(cls, data: torch.Tensor, dtype):
        return data.type(DTYPES.native(dtype))

    @classmethod
    def to_numpy(cls, data: torch.Tensor):
        return data.detach().cpu().numpy()

    @classmethod
    def save_data(cls, data, path: str | Path):
        path = Path(path)
        if path.suffix != ".pt":
            path = path.with_suffix(".pt")
        return torch.save(data, path)

    @classmethod
    def load_data(cls, path: str | Path):
        path = Path(path)
        if path.suffix != ".pt":
            path = path.with_suffix(".pt")
        return torch.load(path, weights_only=True)

    @classmethod
    def memory_consumption(cls, data) -> int:
        return data.element_size() * data.numel()
