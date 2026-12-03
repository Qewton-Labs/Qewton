from collections.abc import Callable
from typing import Any

import torch

from qewton.backends.grad import DifferentiationMode, GradBackend


class TorchGradBackend(GradBackend[torch.Tensor]):
    """Differentiation in PyTorch.

    Reverse mode uses autograd on the values at hand, so nothing is computed
    again; forward mode and reverse mode on functions without values at hand
    use `torch.func`, which evaluates the function again.
    """

    @staticmethod
    def vjp(f: Callable, x: torch.Tensor, u: Any = None) -> tuple[torch.Tensor, Callable]:
        if u is not None:
            return u, lambda cotangent: _autograd(u, x, cotangent)
        u, pullback = torch.func.vjp(f, x)
        return u, lambda cotangent: pullback(cotangent)[0]

    @staticmethod
    def jvp(f: Callable, x: torch.Tensor, tangent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.func.jvp(f, (x,), (tangent,))

    @staticmethod
    def track(x: torch.Tensor) -> torch.Tensor:
        if not x.requires_grad:
            x.requires_grad_(True)
        return x

    @staticmethod
    def replays(mode: DifferentiationMode) -> bool:
        return mode in (DifferentiationMode.FORWARD, DifferentiationMode.FORWARD_OVER_REVERSE)

    @staticmethod
    def auto_mode(order: int, x_size: int | None, u_size: int | None) -> DifferentiationMode:
        # Reverse mode on the values computes nothing again; in eager torch
        # it is faster than forward mode, which evaluates the path again.
        return DifferentiationMode.REVERSE if order == 1 else DifferentiationMode.REVERSE_OVER_REVERSE


def _autograd(u: torch.Tensor, x: torch.Tensor, cotangent: torch.Tensor) -> torch.Tensor:
    """The vector-Jacobian product by autograd, keeping the graph for higher
    derivatives; zeros where u does not depend on x."""
    if not u.requires_grad:
        return torch.zeros_like(x)
    result = torch.autograd.grad(u, x, cotangent, create_graph=True, retain_graph=True, allow_unused=True)[0]
    return torch.zeros_like(x) if result is None else result
