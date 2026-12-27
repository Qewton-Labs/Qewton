import gc
import warnings
from collections.abc import Callable
from typing import Any

import tensorflow as tf

from qewton.backends.lbfgs import LBFGS
from qewton.backends.optim import (
    AdamState, Compilation, LBFGSState, OptimBackend, OptimizerState, SGDState, StepFunction, check_state,
    without_implementation)
from qewton.backends.profile import Component, Scope
from qewton.backends.tensorflow.profile import TensorflowProfileBackend
from qewton.backends.tensorflow.device import on_device_of
from qewton.backends.tensorflow.math import TensorflowMathBackend
from qewton.backends.tensorflow.parallel import TensorflowParallelBackend, in_replica


class TensorflowOptimizer:
    """An optimizer for a list of parameter values, with torch's formulas.

    The values are tensors; `apply` returns the new values from the
    gradients, in plain TensorFlow operations, so it runs inside a
    compiled step too. Complex values are optimized as pairs of real and
    imaginary part, as torch's optimizers do (`view_as_real`). The
    optimizer's own state (moments, the number of steps, the learning
    rate) lives in `tf.Variable`s, changed in place, so a step allocates
    only the new values. `learning_rate` may change between steps
    (schedules).
    """

    def __init__(self, values: list, lr: float) -> None:
        self._lr = tf.Variable(lr, dtype=tf.float64, trainable=False)
        self.base_lr = lr
        self.steps = tf.Variable(0, dtype=tf.int64, trainable=False)
        #: `apply` compiled, for steps that run eagerly.
        self.update = tf.function(self.apply, autograph=False)

    @property
    def learning_rate(self) -> float:
        return float(self._lr.numpy())

    @learning_rate.setter
    def learning_rate(self, lr: float) -> None:
        self._lr.assign(lr)

    def apply(self, values: list, gradients: list) -> list:
        """The values after a step with `gradients`."""
        self.steps.assign_add(1)
        reals = self._apply([_as_real(v) for v in values], [_as_real(g) for g in gradients])
        return [_like(r, v) for r, v in zip(reals, values)]

    def _apply(self, reals: list, gradients: list) -> list:
        raise NotImplementedError


class TensorflowAdam(TensorflowOptimizer):
    """torch's Adam (AMSGrad with `amsgrad`; `weight_decay` added to the
    gradient, L2)."""

    def __init__(self, values: list, lr: float, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, amsgrad: bool = False) -> None:
        super().__init__(values, lr)
        self.betas, self.eps, self.weight_decay, self.amsgrad = betas, eps, weight_decay, amsgrad
        reals = [_as_real(v) for v in values]
        self.m = [tf.Variable(tf.zeros_like(r), trainable=False) for r in reals]
        self.v = [tf.Variable(tf.zeros_like(r), trainable=False) for r in reals]
        self.v_max = [tf.Variable(tf.zeros_like(r), trainable=False) for r in reals] if amsgrad else []

    def _apply(self, reals, gradients):
        beta1, beta2 = self.betas
        step = tf.cast(self.steps, tf.float64)
        step_size = self._lr / (1 - beta1**step)
        correction = tf.sqrt(1 - beta2**step)
        new = []
        for i, (p, g) in enumerate(zip(reals, gradients)):
            if self.weight_decay:
                g = g + self.weight_decay * p
            m = self.m[i].assign(self.m[i] + (1 - beta1) * (g - self.m[i]))
            v = self.v[i].assign(beta2 * self.v[i] + (1 - beta2) * g * g)
            if self.amsgrad:
                v = self.v_max[i].assign(tf.maximum(self.v_max[i], v))
            denominator = tf.sqrt(v) / tf.cast(correction, p.dtype) + self.eps
            new.append(p - tf.cast(step_size, p.dtype) * m / denominator)
        return new


class TensorflowSGD(TensorflowOptimizer):
    """torch's SGD with momentum, dampening, Nesterov momentum and
    `weight_decay` (L2)."""

    def __init__(self, values: list, lr: float, momentum: float = 0.0, dampening: float = 0.0,
                 weight_decay: float = 0.0, nesterov: bool = False) -> None:
        super().__init__(values, lr)
        self.momentum, self.dampening = momentum, dampening
        self.weight_decay, self.nesterov = weight_decay, nesterov
        self.buffers = [tf.Variable(tf.zeros_like(_as_real(v)), trainable=False) for v in values] if momentum else []

    def _apply(self, reals, gradients):
        first = tf.equal(self.steps, 1)
        new = []
        for i, (p, g) in enumerate(zip(reals, gradients)):
            if self.weight_decay:
                g = g + self.weight_decay * p
            if self.momentum:
                # the first step starts the buffer with the gradient
                buffer = tf.where(first, g, self.momentum * self.buffers[i] + (1 - self.dampening) * g)
                buffer = self.buffers[i].assign(buffer)
                g = g + self.momentum * buffer if self.nesterov else buffer
            new.append(p - tf.cast(self._lr, p.dtype) * g)
        return new


def _gradient_of(losses_of: Callable) -> Callable:
    """The summed losses, their gradient with respect to the values, the
    losses and the states after the evaluation, as a function of values,
    states and inputs (`GradientTape`)."""

    def evaluate(values: list, states: list, inputs) -> tuple:
        with TensorflowProfileBackend.scope(Scope(Component.GRADIENT)):
            return gradient(values, states, inputs)

    def gradient(values: list, states: list, inputs) -> tuple:
        with tf.GradientTape() as tape:
            for value in values:
                if value.dtype.is_floating or value.dtype.is_complex:
                    tape.watch(value)
            losses, new_states = losses_of(values, states, inputs)
            total = sum(losses.values())
        gradients = tape.gradient(total, values, unconnected_gradients=tf.UnconnectedGradients.ZERO)
        gradients = StepFunction.averaged(list(gradients), _tensorflow())
        return total, gradients, losses, [tf.stop_gradient(state) for state in new_states]

    return evaluate


def _tensorflow() -> type:
    from qewton.backends.tensorflow.base import TensorflowBackend

    return TensorflowBackend


class _XlaOrEager:
    """`function` compiled by XLA (`tf.function(jit_compile=True)`); if XLA
    cannot compile it at the first call (e.g. a NumPy node, which runs on
    the host), it runs as `tf.function` without XLA, with a warning. On
    several ranks it runs in the rank's replica (`in_replica`), so its
    collectives communicate, as `tf.function` without XLA: collectives in
    XLA functions crash the process (TF 2.20, NCCL; GPUs of compute
    capability 6.1 and 8.6).

    After the first call, it calls the concrete function traced for the
    shapes and dtypes of the arguments: `tf.function` itself builds and
    compares the trace types of all arguments at every call (about half of
    the host time of a small step). Arguments with a value that cannot be
    told apart this way (unhashable, e.g. a NumPy array) go through
    `tf.function`."""

    def __init__(self, function: Callable) -> None:
        self._function = in_replica(function)
        self._compiled = tf.function(
            self._function, jit_compile=TensorflowParallelBackend.world() == 1, autograph=False
        )
        self._checked = False
        self._concrete: dict[tuple, Callable] = {}

    def __call__(self, *args):
        if self._checked:
            key = tuple(_signature_of(value) for value in tf.nest.flatten(args))
            try:
                concrete = self._concrete.get(key)
            except TypeError:  # unhashable
                return self._compiled(*args)
            if concrete is None:
                concrete = self._concrete[key] = self._compiled.get_concrete_function(*args)
            return concrete(*args)
        try:
            result = self._compiled(*args)
        except (tf.errors.InvalidArgumentError, tf.errors.UnimplementedError) as error:
            warnings.warn(
                f"XLA cannot compile the training step, it runs as tf.function without XLA: "
                f"{str(error).splitlines()[0]}",
                RuntimeWarning,
                stacklevel=2,
            )
            self._compiled = tf.function(self._function, autograph=False)
            result = self._compiled(*args)
        self._checked = True
        return result


def _signature_of(value: Any) -> Any:
    """What tells the traces of a compiled function apart for an argument:
    shape and dtype of a tensor, a variable itself, else the value."""
    if isinstance(value, tf.Variable):
        return id(value)
    if isinstance(value, tf.Tensor):
        return (value.dtype, tuple(value.shape))
    return value


class TensorflowStep(StepFunction):
    """A step of a `TensorflowOptimizer`: the gradient of the summed losses
    (`GradientTape`) and the update. Compiled, the whole step is one
    function compiled by XLA; else the gradient runs eagerly and the update
    as `tf.function`.

    Compiled, the parameter values live in variables of the step, as in
    TensorFlow's own training (every argument of a compiled function costs
    time at each call, a variable much less): the values a step returned
    are read in place by the next one, other values are assigned first.
    """

    def __init__(self, optimizer: TensorflowOptimizer, losses_of: Callable, compiled: bool) -> None:
        super().__init__()
        self.optimizer = optimizer
        self._evaluate = _gradient_of(losses_of)
        self._step = _XlaOrEager(self.traced(self._run)) if compiled else None
        self._variables: list[tf.Variable] = []
        self._returned: list = []

    def _run(self, states: list, inputs):
        values = [variable.read_value() for variable in self._variables]
        _, gradients, losses, states = self._evaluate(values, states, inputs)
        with TensorflowProfileBackend.scope(Scope(Component.OPTIMIZER)):
            new = self.optimizer.apply(values, gradients)
        for variable, value in zip(self._variables, new):
            variable.assign(value)
        return losses, new, states

    def _hold(self, values: list) -> None:
        """The variables hold `values`: those returned by the last step
        already do."""
        if not self._variables:
            for value in values:
                with tf.device(value.device):
                    self._variables.append(tf.Variable(value, trainable=False))
        elif len(values) != len(self._returned) or any(v is not r for v, r in zip(values, self._returned)):
            for variable, value in zip(self._variables, values):
                variable.assign(value)

    def __call__(self, values: list, states: list, inputs) -> tuple[dict, list, list]:
        with on_device_of(values):
            if self._step is not None:
                self._hold(list(values))
                losses, self._returned, states = self._step(list(states), inputs)
                return losses, list(self._returned), states
            _, gradients, losses, states = self._evaluate(list(values), list(states), inputs)
            with TensorflowProfileBackend.scope(Scope(Component.OPTIMIZER)):
                return losses, self.optimizer.update(list(values), gradients), states


class TensorflowLBFGSStep(StepFunction):
    """A step of torch's L-BFGS (:class:`~qewton.backends.lbfgs.LBFGS`): its
    loop runs on the host and calls the summed losses and their gradient as
    a function of the parameter values, compiled by XLA when compiled. Every evaluation, also in the
    line search, starts from the states of the previous one (as torch's
    closure)."""

    def __init__(self, optimizer: LBFGS, losses_of: Callable, compiled: bool) -> None:
        super().__init__()
        self.optimizer = optimizer
        evaluate = _gradient_of(losses_of)
        self._evaluate = _XlaOrEager(self.traced(evaluate)) if compiled else evaluate

    def __call__(self, values: list, states: list, inputs) -> tuple[dict, list, list]:
        shapes = [_as_real(v).shape for v in values]
        last = {"states": list(states)}

        def unflat(flat: tf.Tensor) -> list:
            parts = tf.split(flat, [s.num_elements() for s in shapes])
            return [_like(tf.reshape(p, s), v) for p, s, v in zip(parts, shapes, values)]

        def loss_and_grad(flat: tf.Tensor) -> tuple[float, tf.Tensor]:
            total, gradients, last["losses"], last["states"] = self._evaluate(unflat(flat), last["states"], inputs)
            with TensorflowProfileBackend.scope(Scope(Component.WAIT)):  # the loss on the host
                return float(total), _flat(gradients)

        with on_device_of(values), TensorflowProfileBackend.scope(Scope(Component.OPTIMIZER)):
            values = unflat(self.optimizer.update(_flat(values), loss_and_grad))
        return last["losses"], values, last["states"]


class TensorflowOptimBackend(OptimBackend[tf.Tensor]):
    """Optimization with torch's algorithms in TensorFlow: the parameter
    values are tensors, a step differentiates the summed losses as a
    function of them (`GradientTape`) and returns the new values. Options
    take torch's names (`betas`, `weight_decay`, `momentum`, `max_iter`, ...)."""

    @staticmethod
    def adam(parameters: list, lr: float, **options: Any) -> TensorflowAdam:
        with on_device_of(parameters):  # its state where the steps run
            return TensorflowAdam(parameters, lr, **without_implementation(options))

    @staticmethod
    def sgd(parameters: list, lr: float, **options: Any) -> TensorflowSGD:
        with on_device_of(parameters):  # its state where the steps run
            return TensorflowSGD(parameters, lr, **without_implementation(options))

    @staticmethod
    def lbfgs(parameters: list, lr: float, **options: Any) -> LBFGS:
        # the arithmetic of an update op by op would cost about a dispatch per history entry
        return LBFGS(TensorflowMathBackend, lr, compile=_XlaOrEager, **options)

    @staticmethod
    def step_function(optimizer: TensorflowOptimizer | LBFGS, losses_of: Callable,
                      compilation: Compilation) -> StepFunction:
        compiled = compilation is Compilation.STEP
        if isinstance(optimizer, LBFGS):
            return TensorflowLBFGSStep(optimizer, losses_of, compiled)
        return TensorflowStep(optimizer, losses_of, compiled)

    @staticmethod
    def state_size(optimizer: TensorflowOptimizer | LBFGS) -> int:
        return sum(int(tf.size(leaf)) * leaf.dtype.size for leaf in tf.nest.flatten(vars(optimizer))
                   if isinstance(leaf, (tf.Tensor, tf.Variable)))

    @staticmethod
    def state_of(optimizer: TensorflowOptimizer | LBFGS) -> OptimizerState:
        # read to the host: without, TensorFlow copies through its first GPU
        with tf.device("/CPU:0"):
            if isinstance(optimizer, LBFGS):
                return optimizer.exported_state(lambda value: value.numpy())
            steps = int(optimizer.steps.numpy())
            arrays = lambda variables: [v.numpy() for v in variables] if steps else None  # noqa: E731
            if isinstance(optimizer, TensorflowAdam):
                return AdamState(step=steps, exp_avg=arrays(optimizer.m), exp_avg_sq=arrays(optimizer.v),
                                 max_exp_avg_sq=arrays(optimizer.v_max) if optimizer.amsgrad else None)
            return SGDState(arrays(optimizer.buffers) if optimizer.buffers else None)

    @staticmethod
    def load_state(optimizer: TensorflowOptimizer | LBFGS, state: OptimizerState, values: list) -> None:
        expected = (LBFGSState if isinstance(optimizer, LBFGS)
                    else AdamState if isinstance(optimizer, TensorflowAdam) else SGDState)
        check_state(state, expected, [tuple(_as_real(v).shape) for v in values])
        with on_device_of(values):
            if isinstance(state, LBFGSState):
                optimizer.load_exported_state(state, tf.constant)
                return
            if isinstance(state, AdamState):
                started = state.exp_avg is not None
                maximum = state.max_exp_avg_sq
                for i in range(len(optimizer.m)):
                    optimizer.m[i].assign(state.exp_avg[i] if started else tf.zeros_like(optimizer.m[i]))
                    optimizer.v[i].assign(state.exp_avg_sq[i] if started else tf.zeros_like(optimizer.v[i]))
                    if optimizer.amsgrad:
                        source = maximum[i] if started and maximum is not None else optimizer.v[i]
                        optimizer.v_max[i].assign(source)
                optimizer.steps.assign(state.step if started else 0)
                return
            buffers = state.momentum_buffer
            for i, variable in enumerate(optimizer.buffers):
                buffer = None if buffers is None else buffers[i]
                variable.assign(tf.zeros_like(variable) if buffer is None else buffer)
            # the first step starts the buffers with the gradient
            optimizer.steps.assign(1 if buffers is not None and optimizer.buffers else 0)

    @staticmethod
    def cleanup() -> None:
        gc.collect()


def _as_real(value: tf.Tensor) -> tf.Tensor:
    """A complex value as real tensor with real and imaginary part in a last
    axis of 2; a real value unchanged."""
    if value.dtype.is_complex:
        return tf.stack([tf.math.real(value), tf.math.imag(value)], axis=-1)
    return value


def _like(real: tf.Tensor, value: tf.Tensor) -> tf.Tensor:
    """`real` (from `_as_real`) in the dtype of `value`."""
    if value.dtype.is_complex:
        return tf.complex(real[..., 0], real[..., 1])
    return real


def _flat(values: list) -> tf.Tensor:
    return tf.concat([tf.reshape(_as_real(v), (-1,)) for v in values], axis=0)

