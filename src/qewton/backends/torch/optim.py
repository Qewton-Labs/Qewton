import gc
from collections.abc import Callable
from typing import Any

import torch

from qewton.backends.optim import OptimBackend


class TorchOptimBackend(OptimBackend[torch.Tensor]):
    """Optimization with `torch.optim`: the parameter values are torch's leaf
    tensors, differentiated by `backward` and updated in place.

    Adam and SGD update all parameters in one fused kernel (`fused=True`)
    when every parameter is a floating tensor on a GPU, unless `fused` or
    `foreach` is given."""

    @staticmethod
    def adam(parameters: list, lr: float, **options: Any) -> torch.optim.Optimizer:
        return torch.optim.Adam(parameters, lr, **_fused_if_possible(parameters, options))

    @staticmethod
    def sgd(parameters: list, lr: float, **options: Any) -> torch.optim.Optimizer:
        return torch.optim.SGD(parameters, lr, **_fused_if_possible(parameters, options))

    @staticmethod
    def lbfgs(parameters: list, lr: float, **options: Any) -> torch.optim.Optimizer:
        return torch.optim.LBFGS(parameters, lr, **options)

    @staticmethod
    def step_lr(optimizer: Any, step_size: int, gamma: float) -> Any:
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size, gamma)

    @staticmethod
    def exponential_lr(optimizer: Any, gamma: float) -> Any:
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma)

    @staticmethod
    def cosine_annealing_lr(optimizer: Any, T_max: int, eta_min: float = 0.0) -> Any:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max, eta_min)

    @staticmethod
    def optimization_step(
        optimizer: torch.optim.Optimizer, values: list, states: list, losses_of: Callable
    ) -> tuple[dict[str, torch.Tensor], list, list]:
        last: dict[str, torch.Tensor] = {}
        current = list(states)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            losses, new_states = losses_of(values, current)
            last.clear()
            last.update(losses)
            current[:] = [state.detach() for state in new_states]
            total = sum(last.values())
            total.backward()
            return total

        # every torch optimizer takes the closure; L-BFGS calls it repeatedly
        optimizer.step(closure)
        return dict(last), values, current

    @staticmethod
    def scheduler_step(scheduler: Any) -> None:
        scheduler.step()

    @staticmethod
    def cleanup() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


def _fused_if_possible(parameters: list, options: dict[str, Any]) -> dict[str, Any]:
    """`options` with `fused=True` if torch can fuse the update of
    `parameters` and the caller chose no implementation."""
    if "fused" in options or "foreach" in options:
        return options
    fusable = bool(parameters) and all(
        p.is_cuda and p.is_floating_point() for p in parameters
    )
    return {**options, "fused": True} if fusable else options
