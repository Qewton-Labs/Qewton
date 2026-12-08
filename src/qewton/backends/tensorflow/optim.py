import gc
import math
from collections.abc import Callable
from typing import Any

import tensorflow as tf

from qewton.backends.lbfgs import LBFGS
from qewton.backends.optim import OptimBackend
from qewton.backends.tensorflow.math import TensorflowMathBackend

#: Evaluates the summed losses at parameter values: (total, gradients).
Evaluate = Callable[[list], tuple[tf.Tensor, list]]


class TensorflowOptimizer:
    """An optimizer for a list of parameter values, with torch's formulas.

    The values are tensors; a step evaluates the losses through `evaluate`
    and returns new values. Complex values are optimized as pairs of real
    and imaginary part, as torch's optimizers do (`view_as_real`). The
    optimizer's own state (moments) lives in `tf.Variable`s, updated in
    place by a `tf.function`, so a step allocates only the new values.
    `learning_rate` may change between steps (schedules).
    """

    def __init__(self, values: list, lr: float) -> None:
        self.learning_rate = lr
        self.base_lr = lr
        self.steps = 0

    def step(self, values: list, evaluate: Evaluate) -> list:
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

    def step(self, values: list, evaluate: Evaluate) -> list:
        _, gradients = evaluate(values)
        self.steps += 1
        reals = self._update(
            [_as_real(v) for v in values], [_as_real(g) for g in gradients],
            tf.constant(self.learning_rate, tf.float64), tf.constant(self.steps, tf.float64),
        )
        return [_like(r, v) for r, v in zip(reals, values)]

    @tf.function
    def _update(self, reals, gradients, lr, step):
        beta1, beta2 = self.betas
        step_size = lr / (1 - beta1**step)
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

    def step(self, values: list, evaluate: Evaluate) -> list:
        _, gradients = evaluate(values)
        self.steps += 1
        reals = self._update([_as_real(v) for v in values], [_as_real(g) for g in gradients],
                             tf.constant(self.learning_rate, tf.float64), self.steps == 1)
        return [_like(r, v) for r, v in zip(reals, values)]

    @tf.function
    def _update(self, reals, gradients, lr, first: bool):
        new = []
        for i, (p, g) in enumerate(zip(reals, gradients)):
            if self.weight_decay:
                g = g + self.weight_decay * p
            if self.momentum:
                # the first step starts the buffer with the gradient
                buffer = g if first else self.momentum * self.buffers[i] + (1 - self.dampening) * g
                buffer = self.buffers[i].assign(buffer)
                g = g + self.momentum * buffer if self.nesterov else buffer
            new.append(p - tf.cast(lr, p.dtype) * g)
        return new


class TensorflowLBFGS(LBFGS):
    """torch's L-BFGS (:class:`~qewton.backends.lbfgs.LBFGS`) on TensorFlow
    tensors. Every evaluation of the losses, also in the line search,
    passes its states on (as torch's closure)."""

    def __init__(self, values: list, lr: float = 1.0, **options: Any) -> None:
        super().__init__(TensorflowMathBackend, lr, **options)

    def step(self, values: list, evaluate: Evaluate) -> list:
        shapes = [_as_real(v).shape for v in values]

        def unflat(flat: tf.Tensor) -> list:
            parts = tf.split(flat, [s.num_elements() for s in shapes])
            return [_like(tf.reshape(p, s), v) for p, s, v in zip(parts, shapes, values)]

        def loss_and_grad(flat: tf.Tensor) -> tuple[float, tf.Tensor]:
            total, gradients = evaluate(unflat(flat))
            return float(total), _flat(gradients)

        return unflat(self.update(_flat(values), loss_and_grad))


class TensorflowSchedule:
    """A learning rate schedule of a `TensorflowOptimizer`: after `k` steps
    the learning rate is `rate(base_lr, k)`."""

    def __init__(self, optimizer: TensorflowOptimizer, rate: Callable[[float, int], float]):
        self.optimizer = optimizer
        self.rate = rate
        self.steps = 0

    def step(self) -> None:
        self.steps += 1
        self.optimizer.learning_rate = self.rate(self.optimizer.base_lr, self.steps)


class TensorflowOptimBackend(OptimBackend[tf.Tensor]):
    """Optimization with torch's algorithms in TensorFlow: the parameter
    values are tensors, a step differentiates the summed losses as a
    function of them (`GradientTape`) and returns the new values. Options
    take torch's names (`betas`, `weight_decay`, `momentum`, `max_iter`, ...)."""

    @staticmethod
    def adam(parameters: list, lr: float, **options: Any) -> TensorflowAdam:
        return TensorflowAdam(parameters, lr, **_without_implementation(options))

    @staticmethod
    def sgd(parameters: list, lr: float, **options: Any) -> TensorflowSGD:
        return TensorflowSGD(parameters, lr, **_without_implementation(options))

    @staticmethod
    def lbfgs(parameters: list, lr: float, **options: Any) -> TensorflowLBFGS:
        return TensorflowLBFGS(parameters, lr, **options)

    @staticmethod
    def step_lr(optimizer: TensorflowOptimizer, step_size: int, gamma: float) -> TensorflowSchedule:
        return TensorflowSchedule(optimizer, lambda lr, k: lr * gamma ** (k // step_size))

    @staticmethod
    def exponential_lr(optimizer: TensorflowOptimizer, gamma: float) -> TensorflowSchedule:
        return TensorflowSchedule(optimizer, lambda lr, k: lr * gamma**k)

    @staticmethod
    def cosine_annealing_lr(optimizer: TensorflowOptimizer, T_max: int, eta_min: float = 0.0) -> TensorflowSchedule:
        return TensorflowSchedule(
            optimizer, lambda lr, k: eta_min + (lr - eta_min) * (1 + math.cos(math.pi * k / T_max)) / 2
        )

    @staticmethod
    def optimization_step(
        optimizer: TensorflowOptimizer, values: list, states: list, losses_of: Callable
    ) -> tuple[dict[str, tf.Tensor], list, list]:
        last: dict[str, tf.Tensor] = {}
        current = list(states)

        def evaluate(values: list) -> tuple[tf.Tensor, list]:
            with tf.GradientTape() as tape:
                for value in values:
                    if value.dtype.is_floating or value.dtype.is_complex:
                        tape.watch(value)
                losses, new_states = losses_of(values, current)
                total = sum(losses.values())
            gradients = tape.gradient(total, values, unconnected_gradients=tf.UnconnectedGradients.ZERO)
            last.clear()
            last.update(losses)
            current[:] = [tf.stop_gradient(state) for state in new_states]
            return total, gradients

        values = optimizer.step(list(values), evaluate)
        return dict(last), values, current

    @staticmethod
    def scheduler_step(scheduler: TensorflowSchedule) -> None:
        scheduler.step()

    @staticmethod
    def cleanup() -> None:
        gc.collect()


def _without_implementation(options: dict[str, Any]) -> dict[str, Any]:
    """`options` without torch's choices of implementation (`fused`,
    `foreach`), which do not apply."""
    return {k: v for k, v in options.items() if k not in ("fused", "foreach")}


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

