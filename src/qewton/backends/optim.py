import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from math import prod
from typing import Any, NamedTuple

import numpy as np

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


class Losses(NamedTuple):
    """The losses of an evaluation.

    Attributes:
        total: What a step minimizes. Only this is differentiated.
        by_name: The losses to record, by name: those `total` is made of,
            each without its weight, and others.
    """

    total: Any
    by_name: dict[str, Any]

    def mapped(self, function: Callable) -> "Losses":
        """The losses with `function` applied to each."""
        return Losses(function(self.total), {name: function(loss) for name, loss in self.by_name.items()})


class StepFunction(ABC):
    """One optimization step as a function `(values, states, inputs) ->
    (losses, values, states)`, made by `OptimBackend.step_function`."""

    def __init__(self) -> None:
        #: How often the step was compiled so far: traced and compiled, or
        #: recorded (a torch CUDA graph), once per shape of its inputs; a
        #: step that runs eagerly is never compiled.
        self.compilations = 0

    @abstractmethod
    def __call__(self, values: list, states: list, inputs: RunInputs) -> tuple[Losses, list, list]:
        """The losses, the parameter values and the states after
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


_RESET = "reset the optimization phase (`reset`) to start it anew."


@dataclass
class OptimizerState:
    """The state of an optimizer in torch's terms, as NumPy arrays, the
    same in every backend (`OptimBackend.state_of`): an optimizer of
    another backend for the same parameters loads it and goes on as the
    first would, as all backends compute torch's algorithms. Arrays of a
    parameter are those of its real view (`view_as_real` for a complex
    one). The learning rate is not part of it: it comes from the
    optimization phase and its schedule."""

    def check(self, shapes: list[tuple[int, ...]]) -> None:
        """Raise unless this is a state for parameters whose real views
        have `shapes`."""

    @staticmethod
    def _check_per_parameter(name: str, arrays: list | None, shapes: list[tuple[int, ...]]) -> None:
        if arrays is None:
            return
        found = [None if a is None else tuple(np.shape(a)) for a in arrays]
        if len(found) != len(shapes) or any(f is not None and f != s for f, s in zip(found, shapes)):
            raise ValueError(f"The optimizer state holds {name} of shapes {found}, the parameters "
                             f"have {shapes}; {_RESET}")


@dataclass
class AdamState(OptimizerState):
    """The state of Adam (and AMSGrad), one array per parameter; the
    moments are None before the first step."""

    #: The steps taken.
    step: int = 0
    exp_avg: list[np.ndarray] | None = None
    exp_avg_sq: list[np.ndarray] | None = None
    #: The maximum of `exp_avg_sq` so far; with `amsgrad` only.
    max_exp_avg_sq: list[np.ndarray] | None = None

    def check(self, shapes: list[tuple[int, ...]]) -> None:
        self._check_per_parameter("exp_avg", self.exp_avg, shapes)
        self._check_per_parameter("exp_avg_sq", self.exp_avg_sq, shapes)
        self._check_per_parameter("max_exp_avg_sq", self.max_exp_avg_sq, shapes)


@dataclass
class SGDState(OptimizerState):
    """The state of SGD: a momentum buffer per parameter; None before the
    first step or without momentum."""

    momentum_buffer: list[np.ndarray | None] | None = None

    def check(self, shapes: list[tuple[int, ...]]) -> None:
        self._check_per_parameter("momentum_buffer", self.momentum_buffer, shapes)


@dataclass
class LBFGSState(OptimizerState):
    """The state of L-BFGS, as in `torch.optim.LBFGS`: vectors of the flat
    parameters (the real views, one after another). Everything but the
    counts is None before the first step."""

    func_evals: int = 0
    n_iter: int = 0
    #: The last direction and step size.
    d: np.ndarray | None = None
    t: float | None = None
    #: The history of changes of the gradient and of the parameters,
    #: oldest first, and their inverse products.
    old_dirs: list[np.ndarray] = field(default_factory=list)
    old_stps: list[np.ndarray] = field(default_factory=list)
    ro: list[float] = field(default_factory=list)
    H_diag: float | None = None
    prev_flat_grad: np.ndarray | None = None
    prev_loss: float | None = None

    @property
    def started(self) -> bool:
        """Whether a step was taken."""
        return self.d is not None

    def check(self, shapes: list[tuple[int, ...]]) -> None:
        size = sum(int(np.prod(s)) for s in shapes)
        if self.prev_flat_grad is not None and np.size(self.prev_flat_grad) != size:
            raise ValueError(f"The L-BFGS state is of {np.size(self.prev_flat_grad)} parameters, the "
                             f"optimizer has {size}; {_RESET}")


def check_state(state: OptimizerState, expected: type[OptimizerState],
                shapes: list[tuple[int, ...]]) -> None:
    """Raise unless `state` is a state of `expected` for parameters whose
    real views have `shapes`, e.g. before an optimizer loads it."""
    if not isinstance(state, expected):
        raise ValueError(f"The optimizer state is a {type(state).__name__}, the optimizer needs "
                         f"a {expected.__name__}; {_RESET}")
    state.check(shapes)


def lbfgs_history_to_lists(old_dirs: np.ndarray, old_stps: np.ndarray, ro: np.ndarray) -> tuple:
    """The history of :class:`~qewton.backends.lbfgs.LBFGS` (fixed size,
    oldest first, unused entries zero) as torch's lists of the entries
    taken; a taken entry has `ro` > 0."""
    taken = int(np.count_nonzero(ro))
    start = len(ro) - taken
    return list(old_dirs[start:]), list(old_stps[start:]), [float(r) for r in ro[start:]]


def lbfgs_history_to_arrays(old_dirs: list, old_stps: list, ro: list, size: int, n: int,
                            dtype: Any) -> tuple:
    """torch's lists of history entries as the fixed history of
    :class:`~qewton.backends.lbfgs.LBFGS` with `size` entries of `n`
    values, the newest last; the oldest are dropped beyond `size`."""
    dirs, stps = np.zeros((size, n), dtype), np.zeros((size, n), dtype)
    ros = np.zeros((size,), dtype)
    taken = min(len(ro), size)
    if taken:
        dirs[size - taken:] = np.stack(old_dirs[-taken:])
        stps[size - taken:] = np.stack(old_stps[-taken:])
        ros[size - taken:] = ro[-taken:]
    return dirs, stps, ros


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

    #: Whether a step compiled as a whole (`Compilation.STEP`) may compute
    #: on several devices.
    steps_over_devices: bool = True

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
        losses_of: Callable[[list, list, Any], tuple[Losses, list]],
        compilation: Compilation,
    ) -> StepFunction:
        """One step of `optimizer` as a function `(values, states, inputs)
        -> (losses, values, states)`.

        Args:
            optimizer: An optimizer of this backend for the parameter values.
            losses_of: The :class:`Losses` and the states after the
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
            before it and the run inputs to the losses, the parameter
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
    def state_of(optimizer: Any) -> OptimizerState:
        """The state of `optimizer` (an :class:`AdamState`,
        :class:`SGDState` or :class:`LBFGSState`), the same in every
        backend: an optimizer of another backend for the same parameters
        loads it (:meth:`load_state`)."""

    @staticmethod
    @abstractmethod
    def load_state(optimizer: Any, state: OptimizerState, values: list) -> None:
        """Make :meth:`state_of` of another optimizer for the same
        parameters, maybe of another backend, the state of `optimizer`,
        on the device of the parameter `values` (those `optimizer`
        optimizes).

        Raises:
            ValueError: If `state` is of another kind of optimizer or of
                parameters of other shapes (`check_state`).
        """

    @staticmethod
    def schedule_steps(scheduler: Any) -> int:
        """The steps a learning rate schedule has taken."""
        return scheduler.steps

    @staticmethod
    def set_schedule_steps(scheduler: Any, steps: int) -> None:
        """Let a learning rate schedule go on after `steps` steps (e.g. of a
        schedule of another backend), its optimizer's learning rate set to
        the one after them."""
        scheduler.steps = steps
        scheduler.optimizer.learning_rate = scheduler.rate(scheduler.optimizer.base_lr, steps)

    @staticmethod
    @abstractmethod
    def state_size(optimizer: Any) -> int:
        """The bytes of the optimizer's state (moments, history), without
        the parameter values."""

    @staticmethod
    @abstractmethod
    def cleanup() -> None:
        """Release memory the library keeps after an optimization phase."""
