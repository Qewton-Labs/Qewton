import gc
import inspect
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import optax

from qewton.backends.optim import OptimBackend


class JaxOptimizer:
    """An optax optimizer with its state for a list of parameter values.

    Complex values are optimized as pairs of real and imaginary part, as
    torch's optimizers do (`view_as_real`). The learning rate is a
    hyperparameter of the state (`optax.inject_hyperparams`),
    so schedules can change it between steps. A step with
    `iterations` > 1 repeats the update on the new values until the largest
    gradient component is at most `tolerance_grad` (L-BFGS: `max_iter`
    updates per step, as torch's).
    """

    def __init__(self, make: Callable[..., optax.GradientTransformation], values: list,
                 lr: float, iterations: int = 1, tolerance_grad: float = 0.0, **options: Any):
        # only the learning rate is a hyperparameter of the state
        static = tuple(name for name in inspect.signature(make).parameters if name != "learning_rate")
        self.transformation = optax.inject_hyperparams(make, static_args=static)(learning_rate=lr, **options)
        self.state = self.transformation.init([_as_real(v) for v in values])
        self.base_lr = lr
        self.iterations = iterations
        self.tolerance_grad = tolerance_grad
        self.line_search = options.get("line_search_fn") is not None
        self._update = jax.jit(self._apply)

    @property
    def learning_rate(self) -> float:
        return float(self.state.hyperparams["learning_rate"])

    @learning_rate.setter
    def learning_rate(self, lr: float) -> None:
        self.state.hyperparams["learning_rate"] = jnp.asarray(lr, self.state.hyperparams["learning_rate"].dtype)

    def _apply(self, values, gradients, state, value, value_fn=None):
        extra = {} if value_fn is None else {"value": value, "grad": gradients, "value_fn": value_fn}
        updates, state = self.transformation.update(gradients, state, values, **extra)
        return optax.apply_updates(values, updates), state


class JaxSchedule:
    """A learning rate schedule of a `JaxOptimizer`: after `k` steps the
    learning rate is `rate(base_lr, k)`."""

    def __init__(self, optimizer: JaxOptimizer, rate: Callable[[float, int], float]):
        self.optimizer = optimizer
        self.rate = rate
        self.steps = 0

    def step(self) -> None:
        self.steps += 1
        self.optimizer.learning_rate = self.rate(self.optimizer.base_lr, self.steps)


def _adam(learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False):
    # torch adds the weight decay to the gradient (L2), before the moments
    adam = optax.amsgrad if amsgrad else optax.adam
    return optax.chain(optax.add_decayed_weights(weight_decay), adam(learning_rate, *betas, eps))


def _sgd(learning_rate, momentum=0.0, nesterov=False, weight_decay=0.0, dampening=0.0):
    if dampening:
        raise ValueError("JaxOptimBackend does not support SGD with dampening.")
    return optax.chain(
        optax.add_decayed_weights(weight_decay),
        optax.sgd(learning_rate, momentum or None, nesterov),
    )


def _lbfgs(learning_rate, history_size=100, line_search_fn=None):
    # torch's default: steps of the learning rate, no line search
    if line_search_fn not in (None, "strong_wolfe"):
        raise ValueError(f"JaxOptimBackend does not support the line search {line_search_fn!r}.")
    linesearch = optax.scale_by_zoom_linesearch(25) if line_search_fn else None
    return optax.lbfgs(learning_rate, memory_size=history_size, linesearch=linesearch)


class JaxOptimBackend(OptimBackend[jax.Array]):
    """Optimization with optax: the parameter values are arrays, a step
    differentiates the summed losses as a function of them
    (`jax.value_and_grad`) and returns the updated values. Options take
    torch's names (`betas`, `weight_decay`, `momentum`, `max_iter`, ...)."""

    @staticmethod
    def adam(parameters: list, lr: float, **options: Any) -> JaxOptimizer:
        return JaxOptimizer(_adam, parameters, lr, **options)

    @staticmethod
    def sgd(parameters: list, lr: float, **options: Any) -> JaxOptimizer:
        return JaxOptimizer(_sgd, parameters, lr, **options)

    @staticmethod
    def lbfgs(parameters: list, lr: float, **options: Any) -> JaxOptimizer:
        iterations = options.pop("max_iter", 20)
        tolerance_grad = options.pop("tolerance_grad", 1e-7)
        return JaxOptimizer(_lbfgs, parameters, lr, iterations, tolerance_grad, **options)

    @staticmethod
    def step_lr(optimizer: JaxOptimizer, step_size: int, gamma: float) -> JaxSchedule:
        return JaxSchedule(optimizer, lambda lr, k: lr * gamma ** (k // step_size))

    @staticmethod
    def exponential_lr(optimizer: JaxOptimizer, gamma: float) -> JaxSchedule:
        return JaxSchedule(optimizer, lambda lr, k: lr * gamma**k)

    @staticmethod
    def cosine_annealing_lr(optimizer: JaxOptimizer, T_max: int, eta_min: float = 0.0) -> JaxSchedule:
        return JaxSchedule(
            optimizer, lambda lr, k: eta_min + (lr - eta_min) * (1 + math.cos(math.pi * k / T_max)) / 2
        )

    @staticmethod
    def optimization_step(
        optimizer: JaxOptimizer, values: list, states: list, losses_of: Callable
    ) -> tuple[dict[str, jax.Array], list, list]:
        def total(reals: list, states: list):
            losses, new_states = losses_of([_like(r, v) for r, v in zip(reals, values)], states)
            return sum(losses.values()), (losses, jax.lax.stop_gradient(new_states))

        value_and_grad = jax.value_and_grad(total, has_aux=True)
        reals = [_as_real(v) for v in values]
        for iteration in range(optimizer.iterations):
            (value, (losses, new_states)), gradients = value_and_grad(reals, states)
            if iteration and _largest(gradients) <= optimizer.tolerance_grad:
                break
            if optimizer.line_search:
                # the line search evaluates the losses (at these states, which
                # it does not change): not jitted
                reals, optimizer.state = optimizer._apply(
                    reals, gradients, optimizer.state, value, lambda r: total(r, states)[0])
            else:
                reals, optimizer.state = optimizer._update(reals, gradients, optimizer.state, value)
            states = new_states
        values = [_like(r, v) for r, v in zip(reals, values)]
        return losses, values, states

    @staticmethod
    def scheduler_step(scheduler: JaxSchedule) -> None:
        scheduler.step()

    @staticmethod
    def cleanup() -> None:
        gc.collect()
        jax.clear_caches()


def _largest(gradients: list) -> float:
    """The largest absolute component of `gradients`."""
    return max(float(jnp.max(jnp.abs(g))) for g in gradients)


def _as_real(value: jax.Array) -> jax.Array:
    """A complex value as real array with real and imaginary part in a last
    axis of 2; a real value unchanged."""
    if jnp.iscomplexobj(value):
        return jnp.stack([value.real, value.imag], axis=-1)
    return value


def _like(real: jax.Array, value: jax.Array) -> jax.Array:
    """`real` (from `_as_real`) in the dtype of `value`."""
    if jnp.iscomplexobj(value):
        return jax.lax.complex(real[..., 0], real[..., 1]).astype(value.dtype)
    return real
