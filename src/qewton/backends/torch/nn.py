from typing import Literal

import torch
from qewton.backends.nn import NNBackend


class TorchNNBackend(NNBackend[torch.Tensor]):
    """Torch implementations of neural network operations."""

    relu = torch.nn.functional.relu
    sigmoid = torch.nn.functional.sigmoid
    tanh = torch.nn.functional.tanh
    @staticmethod
    def softmax(x: torch.Tensor, /, dim: int = -1) -> torch.Tensor:
        return torch.nn.functional.softmax(x, dim=dim)
    gelu = torch.nn.functional.gelu
    softplus = torch.nn.functional.softplus

    @staticmethod
    def linear(
        x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, /
    ) -> torch.Tensor:
        if bias is not None and x.ndim == 2 and weight.ndim == 2 and bias.ndim == 1:
            # one addmm on the weight as it is (torch's linear takes it as
            # (out, in) and copies the transposed gradient back)
            return torch.addmm(bias, x, weight)
        product = torch.matmul(x, weight)
        return product if bias is None else product + bias

    conv1d = torch.nn.functional.conv1d
    conv2d = torch.nn.functional.conv2d
    conv3d = torch.nn.functional.conv3d

    max_pool1d = torch.nn.functional.max_pool1d
    max_pool2d = torch.nn.functional.max_pool2d
    max_pool3d = torch.nn.functional.max_pool3d

    avg_pool1d = torch.nn.functional.avg_pool1d
    avg_pool2d = torch.nn.functional.avg_pool2d
    avg_pool3d = torch.nn.functional.avg_pool3d

    @staticmethod
    def batch_norm1d(x, running_mean, running_var, weight=None, bias=None, training=False,
                     momentum=0.1, eps=1e-5):
        return _batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps)

    batch_norm2d = batch_norm1d
    batch_norm3d = batch_norm1d

    @staticmethod
    def interpolate(
        x: torch.Tensor,
        size: int | tuple[int] | tuple[int, int] | tuple[int, int, int] | None = None,
        scale_factor: float | tuple[float] | None = None,
        mode: Literal[
            "nearest", "linear", "bilinear", "bicubic", "trilinear"
        ] = "nearest",
        align_corners: bool = False,
    ) -> torch.Tensor:
        if mode in ("nearest", "area", "nearest-exact"):
            align_corners = None
        return torch.nn.functional.interpolate(x, size, scale_factor, mode, align_corners)


def _batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps):
    """`F.batch_norm` on copies of the running statistics, which it updates
    in training; returned with the output."""
    if training and running_mean is not None:
        running_mean, running_var = running_mean.clone(), running_var.clone()
    out = torch.nn.functional.batch_norm(
        x, running_mean, running_var, weight, bias, training, momentum, eps
    )
    return out, running_mean, running_var
