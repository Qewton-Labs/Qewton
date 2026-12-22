import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum
from math import prod
from typing import Any, NamedTuple

from qewton.backends.base import Backend, TensorType
from qewton.backends.profile import Component, Scope


class Compilation(Enum):
    """How a training step is compiled, the same in every backend.

    - `STEP`: the whole step (losses with the derivatives inside, gradient,
      update) as one program: JAX `jax.jit`, TF XLA, torch `torch.compile`
      of the gradient by `torch.func`, recorded with the update as a CUDA
      graph on a GPU. Fastest steps; compiling takes longest, in torch the
      longer the larger the graph.
    - `REGIONS`: the regions of traceable nodes compiled one by one
      (`ComputingBackend.compile`), gradient and update around them; torch
      on a GPU records the step as a CUDA graph. Compiles quickly.
    - `NONE`: eagerly, operation by operation.

    A step that cannot run as `STEP` (a node is not traceable, or the
    backend's compiler fails on it) runs as `REGIONS`, with a warning naming
    the reason.
    """

    NONE = "none"
    REGIONS = "regions"
    STEP = "step"

    @classmethod
    def of(cls, compile: "bool | Compilation") -> "Compilation":
        """`compile` as a Compilation: True is `STEP`, False `NONE`."""
        if isinstance(compile, Compilation):
            return compile
        return cls.STEP if compile else cls.NONE


class RunInputs(NamedTuple):
    """What an optimization step takes from outside its function, prepared
    on the host before it.

    Attributes:
        fixed: Values that are the same objects in every step (e.g. data
            arrays): a backend may read them in place.
        varying: Values of the step (e.g. a batch from the host, a position
            in the data, constraint weights).
        keys: The keys of the step's random draws: keys of the backend where
            they live on the host (torch, portable keys), else the data the
            step derives them from (see `random.fold_data`).
        All are nested lists of arrays.
        equal_parts: Whether the values the step divides across the ranks
            of a parallel run have the same shapes on every rank; true on
            one rank.
    """

    fixed: list
    varying: list
    keys: list
    equal_parts: bool = True


class StepFunction(ABC):
    """One optimization step as a function `(values, states, inputs) ->
    (losses, values, states)`, made by `OptimBackend.step_function`."""

    def __init__(self) -> None:
        #: How often the step was compiled so far: traced and compiled, or
        #: recorded (a torch CUDA graph), once per shape of its inputs; a
        #: step that runs eagerly is never compiled.
        self.compilations = 0

    @abstractmethod
    def __call__(self, values: list, states: list, inputs: RunInputs) -> tuple[dict, list, list]:
        """The losses by name, the parameter values and the states after
        the step (see `OptimBackend.step_function`)."""

    @staticmethod
    def averaged(gradients: list, backend: type) -> list:
        """`gradients` averaged over the ranks of a parallel run, as one
        flat buffer per dtype (a buffer of mixed dtypes would turn real
        gradients complex): every rank then makes the same update. The
        losses of a run over several ranks combine their reductions with
        the derivative times the number of ranks (`Combination.combine`),
        so the average is the gradient of the losses over all samples. On
        one rank, `gradients` themselves."""
        world = backend.parallel.world()
        if world == 1 or not gradients:
            return gradients
        math = backend.math
        by_dtype: dict = {}
        for index, gradient in enumerate(gradients):
            by_dtype.setdefault(backend.dtype_of(gradient), []).append(index)
        averaged = list(gradients)
        for indices in by_dtype.values():
            shapes = [math.shape(gradients[i]) for i in indices]
            flat = math.concatenate([math.reshape(gradients[i], (-1,)) for i in indices])
            with backend.profile.scope(Scope(Component.COMMUNICATION)):
                flat = backend.parallel.all_reduce(flat) / world
            start = 0
            for i, shape in zip(indices, shapes):
                size = prod(shape)
                averaged[i] = math.reshape(flat[start:start + size], shape)
                start += size
        return averaged

    def traced(self, function: Callable) -> Callable:
        """`function`, counting each of its runs in Python in
        `compilations`: a compiled function (`jax.jit`, `tf.function`) runs
        in Python only to be traced."""

        def counted(*args):
            self.compilations += 1
            return function(*args)

        return counted


class Schedule:
    """A learning rate schedule of an optimizer with `learning_rate` and
    `base_lr` (those of TensorFlow and JAX, :class:`~qewton.backends.lbfgs.LBFGS`):
    after `k` steps the learning rate is `rate(base_lr, k)`."""

    def __init__(self, optimizer: Any, rate: Callable[[float, int], float]) -> None:
        self.optimizer = optimizer
        self.rate = rate
        self.steps = 0

    def step(self) -> None:
        self.steps += 1
        self.optimizer.learning_rate = self.rate(self.optimizer.base_lr, self.steps)


def without_implementation(options: dict[str, Any]) -> dict[str, Any]:
    """`options` without torch's choices of implementation (`fused`,
    `foreach`), which do not apply to other backends."""
    return {k: v for k, v in options.items() if k not in ("fused", "foreach")}


class OptimBackend(Backend[TensorType], protocol=True):
    """Optimizers, learning rate schedulers and the optimization step of a
    backend.

    The optimizers and schedulers are those of the library, made from the
    parameter values and an optimizer. A step gets the losses as a function
    of the parameter values, the states and the run inputs (`losses_of`),
    so that every backend can differentiate and compile it in its own way.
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

    # The schedules are torch's, as a `Schedule` unless a backend has its own.

    @staticmethod
    def step_lr(optimizer: Any, step_size: int, gamma: float) -> Any:
        """A schedule multiplying the learning rate by `gamma` every
        `step_size` steps."""
        return Schedule(optimizer, lambda lr, k: lr * gamma ** (k // step_size))

    @staticmethod
    def exponential_lr(optimizer: Any, gamma: float) -> Any:
        """A schedule multiplying the learning rate by `gamma` every step."""
        return Schedule(optimizer, lambda lr, k: lr * gamma**k)

    @staticmethod
    def cosine_annealing_lr(optimizer: Any, T_max: int, eta_min: float = 0.0) -> Any:
        """A schedule lowering the learning rate along a cosine to `eta_min`
        within `T_max` steps."""
        return Schedule(optimizer, lambda lr, k: eta_min + (lr - eta_min) * (1 + math.cos(math.pi * k / T_max)) / 2)

    @staticmethod
    @abstractmethod
    def step_function(
        optimizer: Any,
        losses_of: Callable[[list, list, Any], tuple[dict[str, TensorType], list]],
        compilation: Compilation,
    ) -> StepFunction:
        """One step of `optimizer` as a function `(values, states, inputs)
        -> (losses, values, states)`.

        Args:
            optimizer: An optimizer of this backend for the parameter values.
            losses_of: The losses by name and the states after the
                evaluation, as a function of the parameter values, the states
                (of the StateNodes) and the run inputs (:class:`RunInputs`). An evaluation starts from the states of the previous
                one; states are not differentiated.
            compilation: `STEP`: `losses_of` is pure and traceable, and
                the backend compiles the step as a whole (function, gradient
                and update) once per shape of the inputs; `REGIONS`:
                `losses_of` runs compiled regions itself, the backend runs
                the step around them eagerly (torch on a GPU records it);
                `NONE`: eagerly.

        Returns:
            StepFunction: The step: from the parameter values, the states
            before it and the run inputs to the losses by name, the parameter
            values after it (the given objects where the backend updates them
            in place, e.g. torch; new arrays in JAX) and the states after its
            last evaluation. The losses stay on the device. It counts its
            compilations (`StepFunction.compilations`).
        """

    @staticmethod
    def scheduler_step(scheduler: Any) -> None:
        """Advance a learning rate schedule by one step."""
        scheduler.step()

    @staticmethod
    @abstractmethod
    def state_size(optimizer: Any) -> int:
        """The bytes of the optimizer's state (moments, history), without
        the parameter values."""

    @staticmethod
    @abstractmethod
    def cleanup() -> None:
        """Release memory the library keeps after an optimization phase."""
