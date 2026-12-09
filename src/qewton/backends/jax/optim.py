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
from qewton.backends.jax.profile import JaxProfileBackend, JaxProgram
from qewton.backends.optim import OptimBackend, StepFunction
from qewton.backends.profile import Component, Scope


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
        self._update = JaxProgram(self._apply, "update")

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


def _total_of(losses_of: Callable) -> Callable:
    """The summed losses as a function of the real parameter values (see
    `_as_real`) like `values`, with the losses and the states after the
    evaluation as auxiliary results."""

    def total(reals: list, values: list, states: list, inputs):
        losses, new_states = losses_of([_like(r, v) for r, v in zip(reals, values)], states, inputs)
        return sum(losses.values()), (losses, jax.lax.stop_gradient(new_states))

    return jax.value_and_grad(total, has_aux=True)


def _computing_on(values: list):
    """The context an eager step runs in: on the device of the parameter
    `values`. Eagerly, JAX makes the seed of a gradient on its default
    device, a GPU, and copies to and fro for a step on the CPU."""
    return jax.default_device(next(iter(values[0].devices())))


class JaxStep(StepFunction):
    """A step of a `JaxOptimizer`: the gradient of the summed losses
    (`jax.value_and_grad`) and the optax update. Compiled, the whole step
    is one `jax.jit` function, with the parameter values and the optimizer
    state donated, so their buffers are reused; else the gradient runs
    eagerly and the update compiled."""

    def __init__(self, optimizer: JaxOptimizer, losses_of: Callable, compiled: bool) -> None:
        super().__init__()
        self.optimizer = optimizer
        self._value_and_grad = _total_of(losses_of)
        self._step = JaxProgram(self.traced(self._run), "step", donate_argnums=(0, 1)) if compiled else None

    def _run(self, values: list, state, states: list, inputs):
        return self._parts(values, state, states, inputs, self.optimizer._apply)

    def _parts(self, values: list, state, states: list, inputs, update: Callable):
        """The step with the optimizer's `update` (compiled or not)."""
        reals = [_as_real(v) for v in values]
        with JaxProfileBackend.scope(Scope(Component.GRADIENT)):
            (_, (losses, states)), gradients = self._value_and_grad(reals, values, states, inputs)
        with JaxProfileBackend.scope(Scope(Component.OPTIMIZER)):
            reals, state = update(reals, gradients, state)
        return losses, [_like(r, v) for r, v in zip(reals, values)], state, states

    def __call__(self, values: list, states: list, inputs) -> tuple[dict, list, list]:
        optimizer = self.optimizer
        if self._step is not None:
            losses, values, optimizer.state, states = self._step(values, optimizer.state, states, inputs)
        else:
            with _computing_on(values):
                losses, values, optimizer.state, states = self._parts(
                    values, optimizer.state, states, inputs, optimizer._update)
        return losses, values, states


class JaxLBFGSStep(StepFunction):
    """A step of `JaxLBFGS`: its loop runs on the host and calls the summed
    losses and their gradient as a function of the flat parameters, one
    `jax.jit` function when compiled. Every evaluation starts from the
    states of the previous one."""

    def __init__(self, optimizer: JaxLBFGS, losses_of: Callable, compiled: bool) -> None:
        super().__init__()
        self.optimizer = optimizer
        self._value_and_grad = _total_of(losses_of)
        self._evaluate = JaxProgram(self.traced(self._run), "evaluation") if compiled else self._eager

    def _eager(self, flat: jax.Array, values: list, states: list, inputs):
        with _computing_on(values):
            return self._run(flat, values, states, inputs)

    def _run(self, flat: jax.Array, values: list, states: list, inputs):
        reals = _unflat(flat, [_as_real(v).shape for v in values])
        with JaxProfileBackend.scope(Scope(Component.GRADIENT)):
            (total, (losses, states)), gradients = self._value_and_grad(reals, values, states, inputs)
        return total, _flat(gradients), losses, states

    def __call__(self, values: list, states: list, inputs) -> tuple[dict, list, list]:
        last = {"states": states}

        def loss_and_grad(flat: jax.Array) -> tuple[float, jax.Array]:
            total, gradient, last["losses"], last["states"] = self._evaluate(flat, values, last["states"], inputs)
            return float(total), gradient

        with JaxProfileBackend.scope(Scope(Component.OPTIMIZER)):
            flat = self.optimizer.update(_flat([_as_real(v) for v in values]), loss_and_grad)
        reals = _unflat(flat, [_as_real(v).shape for v in values])
        return last["losses"], [_like(r, v) for r, v in zip(reals, values)], last["states"]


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
    def step_function(optimizer: JaxOptimizer | JaxLBFGS, losses_of: Callable, compiled: bool) -> StepFunction:
        if isinstance(optimizer, JaxLBFGS):
            return JaxLBFGSStep(optimizer, losses_of, compiled)
        return JaxStep(optimizer, losses_of, compiled)

    @staticmethod
    def scheduler_step(scheduler: JaxSchedule) -> None:
        scheduler.step()

    @staticmethod
    def state_size(optimizer: JaxOptimizer | JaxLBFGS) -> int:
        return sum(leaf.nbytes for leaf in jax.tree_util.tree_leaves(optimizer.state)
                   if isinstance(leaf, jax.Array))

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


def _flat(arrays: list) -> jax.Array:
    return jnp.concatenate([a.reshape(-1) for a in arrays])


def _unflat(flat: jax.Array, shapes: list) -> list:
    """`flat` split into arrays of `shapes`."""
    sizes = [math.prod(shape) for shape in shapes]
    parts = jnp.split(flat, list(itertools.accumulate(sizes))[:-1])
    return [p.reshape(shape) for p, shape in zip(parts, shapes)]


def _like(real: jax.Array, value: jax.Array) -> jax.Array:
    """`real` (from `_as_real`) in the dtype of `value`."""
    if jnp.iscomplexobj(value):
        return jax.lax.complex(real[..., 0], real[..., 1]).astype(value.dtype)
    return real
