import gc
from collections.abc import Callable
from typing import Any

import torch

from qewton.backends.optim import OptimBackend


class TorchOptimBackend(OptimBackend[torch.Tensor]):
    """Optimization with `torch.optim`: the parameter values are torch's leaf
    tensors, differentiated by `backward` and updated in place."""

    @staticmethod
    def adam(parameters: list, lr: float, **options: Any) -> torch.optim.Optimizer:
        return torch.optim.Adam(parameters, lr, **options)

    @staticmethod
    def sgd(parameters: list, lr: float, **options: Any) -> torch.optim.Optimizer:
        return torch.optim.SGD(parameters, lr, **options)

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
        optimizer: torch.optim.Optimizer, values: list, losses_of: Callable[[list], dict]
    ) -> dict[str, torch.Tensor]:
        last: dict[str, torch.Tensor] = {}

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            last.clear()
            last.update(losses_of(values))
            total = sum(last.values())
            total.backward()
            return total

        # every torch optimizer takes the closure; L-BFGS calls it repeatedly
        optimizer.step(closure)
        return dict(last)

    @staticmethod
    def scheduler_step(scheduler: Any) -> None:
        scheduler.step()

    @staticmethod
    def cleanup() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
