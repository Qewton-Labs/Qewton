import gc
import inspect
import itertools
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import optax

from qewton.backends.jax.math import JaxMathBackend
from qewton.backends.lbfgs import LBFGS
from qewton.backends.optim import OptimBackend


class JaxOptimizer:
    """An optax optimizer with its state for a list of parameter values.

    Complex values are optimized as pairs of real and imaginary part, as
    torch's optimizers do (`view_as_real`). The learning rate is a
    hyperparameter of the state (`optax.inject_hyperparams`),
    so schedules can change it between steps.
    """

    def __init__(self, make: Callable[..., optax.GradientTransformation], values: list,
                 lr: float, **options: Any):
        # only the learning rate is a hyperparameter of the state
        static = tuple(name for name in inspect.signature(make).parameters if name != "learning_rate")
        self.transformation = optax.inject_hyperparams(make, static_args=static)(learning_rate=lr, **options)
        self.state = self.transformation.init([_as_real(v) for v in values])
        self.base_lr = lr
        self._update = jax.jit(self._apply)

    @property
    def learning_rate(self) -> float:
        return float(self.state.hyperparams["learning_rate"])

    @learning_rate.setter
    def learning_rate(self, lr: float) -> None:
        self.state.hyperparams["learning_rate"] = jnp.asarray(lr, self.state.hyperparams["learning_rate"].dtype)

    def _apply(self, values, gradients, state):
        updates, state = self.transformation.update(gradients, state, values)
        return optax.apply_updates(values, updates), state


class JaxLBFGS(LBFGS):
    """torch's L-BFGS (:class:`~qewton.backends.lbfgs.LBFGS`) on JAX
    arrays; its evaluations run the graph as every other step, so the line
    search traces nothing."""

    def __init__(self, values: list, lr: float = 1.0, **options: Any) -> None:
        super().__init__(JaxMathBackend, lr, **options)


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
    def lbfgs(parameters: list, lr: float, **options: Any) -> JaxLBFGS:
        return JaxLBFGS(parameters, lr, **options)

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
        if not isinstance(optimizer, JaxLBFGS):
            (_, (losses, states)), gradients = value_and_grad(reals, states)
            reals, optimizer.state = optimizer._update(reals, gradients, optimizer.state)
        else:
            shapes = [r.shape for r in reals]
            sizes = [math.prod(shape) for shape in shapes]
            last = {}

            def loss_and_grad(flat: jax.Array) -> tuple[float, jax.Array]:
                parts = jnp.split(flat, list(itertools.accumulate(sizes))[:-1])
                (value, (losses, new_states)), gradients = value_and_grad(
                    [p.reshape(shape) for p, shape in zip(parts, shapes)], last.get("states", states))
                last.update(losses=losses, states=new_states)
                return float(value), jnp.concatenate([g.reshape(-1) for g in gradients])

            flat = optimizer.update(jnp.concatenate([r.reshape(-1) for r in reals]), loss_and_grad)
            parts = jnp.split(flat, list(itertools.accumulate(sizes))[:-1])
            reals = [p.reshape(shape) for p, shape in zip(parts, shapes)]
            losses, states = last["losses"], last["states"]
        values = [_like(r, v) for r, v in zip(reals, values)]
        return losses, values, states

    @staticmethod
    def scheduler_step(scheduler: JaxSchedule) -> None:
        scheduler.step()

    @staticmethod
    def cleanup() -> None:
        gc.collect()
        jax.clear_caches()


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
