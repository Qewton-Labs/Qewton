from abc import abstractmethod
from collections.abc import Callable
from typing import Any

from qewton.backends.base import Backend, TensorType


class OptimBackend(Backend[TensorType], protocol=True):
    """Optimizers, learning rate schedulers and the optimization step of a
    backend.

    The optimizers and schedulers are those of the library, made from the
    parameter values and an optimizer. A step gets the losses as a function
    of the parameter values (`losses_of`), so that every backend can
    differentiate them in its own way: by the values' own gradients (torch)
    or as a function (JAX, TF).
    """

    @staticmethod
    @abstractmethod
    def adam(parameters: list, lr: float, **options: Any) -> Any:
        """An Adam optimizer of the parameter values."""

    @staticmethod
    @abstractmethod
    def sgd(parameters: list, lr: float, **options: Any) -> Any:
        """A stochastic gradient descent optimizer of the parameter values."""

    @staticmethod
    @abstractmethod
    def lbfgs(parameters: list, lr: float, **options: Any) -> Any:
        """An L-BFGS optimizer of the parameter values."""

    @staticmethod
    @abstractmethod
    def step_lr(optimizer: Any, step_size: int, gamma: float) -> Any:
        """A schedule multiplying the learning rate by `gamma` every
        `step_size` steps."""

    @staticmethod
    @abstractmethod
    def exponential_lr(optimizer: Any, gamma: float) -> Any:
        """A schedule multiplying the learning rate by `gamma` every step."""

    @staticmethod
    @abstractmethod
    def cosine_annealing_lr(optimizer: Any, T_max: int, eta_min: float = 0.0) -> Any:
        """A schedule lowering the learning rate along a cosine to `eta_min`
        within `T_max` steps."""

    @staticmethod
    @abstractmethod
    def optimization_step(
        optimizer: Any, values: list, losses_of: Callable[[list], dict[str, TensorType]]
    ) -> dict[str, TensorType]:
        """One step of `optimizer` on the parameter `values`.

        Args:
            optimizer: An optimizer of this backend for `values`.
            values: The parameter values.
            losses_of: The losses by name as a function of parameter values.

        Returns:
            dict: The losses of the step, by name.
        """

    @staticmethod
    @abstractmethod
    def scheduler_step(scheduler: Any) -> None:
        """Advance a learning rate schedule by one step."""

    @staticmethod
    @abstractmethod
    def cleanup() -> None:
        """Release memory the library keeps after an optimization phase."""
