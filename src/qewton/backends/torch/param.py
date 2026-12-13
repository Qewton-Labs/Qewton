import torch
from qewton.backends.param import ParameterBackend
from qewton.backends.torch.device import get_torch_device


class TorchParameterBackend(ParameterBackend[torch.Tensor]):
    @staticmethod
    def initialize(tensor: torch.Tensor) -> torch.Tensor:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Torch can only work with torch.Tensors, but got {type(tensor)} instead.")
        return tensor.requires_grad_(True)

    @staticmethod
    def to(data: torch.Tensor, device) -> torch.Tensor:
        new_data = data.to(get_torch_device(device=device)).detach()
        new_data.requires_grad = data.requires_grad
        return new_data

    @staticmethod
    def requires_grad(data, requires_grad: bool) -> torch.Tensor:
        if isinstance(data, torch.Tensor):
            data.requires_grad = requires_grad
        return data
