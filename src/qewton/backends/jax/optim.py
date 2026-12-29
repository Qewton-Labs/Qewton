import gc
import inspect
import itertools
import math
import warnings
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from qewton.backends.jax.device import on_device_of
from qewton.backends.jax.math import JaxMathBackend
from qewton.backends.lbfgs import LBFGS
from qewton.backends.jax.profile import JaxProfileBackend, JaxProgram
from qewton.backends.optim import (
    AdamState, Compilation, LBFGSState, OptimBackend, OptimizerState, RunInputs, SGDState, StepFunction,
    check_state, without_implementation)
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
        #: The kind of its state (`OptimBackend.state_of`), and the options.
        self.state_type: type[OptimizerState] = AdamState if make is _adam else SGDState
        self.options = options
        # only the learning rate is a hyperparameter of the state
        static = tuple(name for name in inspect.signature(make).parameters if name != "learning_rate")
        self.transformation = optax.inject_hyperparams(make, static_args=static)(learning_rate=lr, **options)
        self.state = self.transformation.init([_as_real(v) for v in values])
        self.base_lr = lr
        #: `apply` compiled, for steps that run eagerly.
        self.update = JaxProgram(self.apply, "update")

    @property
    def learning_rate(self) -> float:
        return float(self.state.hyperparams["learning_rate"])

    @learning_rate.setter
    def learning_rate(self, lr: float) -> None:
        self.state.hyperparams["learning_rate"] = jnp.asarray(lr, self.state.hyperparams["learning_rate"].dtype)

    def apply(self, values, gradients, state):
        """The values and the state after a step with `gradients`."""
        updates, state = self.transformation.update(gradients, state, values)
        return optax.apply_updates(values, updates), state


def _total_of(losses_of: Callable) -> Callable:
    """The summed losses as a function of the real parameter values (see
    `_as_real`) like `values`, with the losses and the states after the
    evaluation as auxiliary results."""

    def total(reals: list, values: list, states: list, inputs):
        losses, new_states = losses_of([_like(r, v) for r, v in zip(reals, values)], states, inputs)
        return sum(losses.values()), (losses, jax.lax.stop_gradient(new_states))

    value_and_grad = jax.value_and_grad(total, has_aux=True)

    def averaged(*args):
        result, gradients = value_and_grad(*args)
        return result, StepFunction.averaged(gradients, _jax())

    return averaged


def _jax() -> type:
    from qewton.backends.jax.base import JaxBackend

    return JaxBackend


def _over_ranks(inputs: RunInputs) -> RunInputs | None:
    """`inputs` for a step compiled over all ranks, which is one program
    for every rank: None if the ranks' parts are of unequal size (their
    shapes differ), with a warning; the step then runs eagerly."""
    if inputs.equal_parts:
        return inputs._replace(equal_parts=None)  # no array of the step
    warnings.warn(
        "A training batch does not divide into parts of equal size for the ranks: in JAX, "
        "its steps run eagerly. A batch size divisible by the number of ranks keeps them compiled.",
        RuntimeWarning,
        stacklevel=3,
    )
    return None


class JaxStep(StepFunction):
    """A step of a `JaxOptimizer`: the gradient of the summed losses
    (`jax.value_and_grad`) and the optax update. Compiled, the whole step
    is one `jax.jit` function, with the parameter values and the optimizer
    state donated, so their buffers are reused; else the gradient runs
    eagerly and the update compiled. Over several ranks, the compiled step
    is one program for all of them: a step whose ranks' parts are of
    unequal size runs eagerly (see `RunInputs.equal_parts`)."""

    def __init__(self, optimizer: JaxOptimizer, losses_of: Callable, compiled: bool) -> None:
        super().__init__()
        self.optimizer = optimizer
        self._value_and_grad = _total_of(losses_of)
        self._step = JaxProgram(self.traced(self._run), "step", over_ranks=True, donate_argnums=(0, 1)) if compiled else None

    def _run(self, values: list, state, states: list, inputs):
        return self._parts(values, state, states, inputs, self.optimizer.apply)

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
        compiled = None if self._step is None else _over_ranks(inputs)
        if compiled is not None:
            losses, values, optimizer.state, states = self._step(values, optimizer.state, states, compiled)
        else:
            with on_device_of(values):
                losses, values, optimizer.state, states = self._parts(
                    values, optimizer.state, states, inputs, optimizer.update)
        return losses, values, states


class JaxLBFGSStep(StepFunction):
    """A step of torch's L-BFGS (:class:`~qewton.backends.lbfgs.LBFGS`): its
    loop runs on the host and calls the summed losses and their gradient as
    a function of the flat parameters, one `jax.jit` function when
    compiled, so the line search traces nothing; eager in a step whose
    ranks' parts are of unequal size (see `JaxStep`). Every evaluation
    starts from the states of the previous one."""

    def __init__(self, optimizer: LBFGS, losses_of: Callable, compiled: bool) -> None:
        super().__init__()
        self.optimizer = optimizer
        self._value_and_grad = _total_of(losses_of)
        self._compiled = JaxProgram(self.traced(self._run), "evaluation", over_ranks=True) if compiled else None

    def _eager(self, flat: jax.Array, values: list, states: list, inputs):
        with on_device_of(values):
            return self._run(flat, values, states, inputs)

    def _run(self, flat: jax.Array, values: list, states: list, inputs):
        reals = _unflat(flat, [_as_real(v).shape for v in values])
        with JaxProfileBackend.scope(Scope(Component.GRADIENT)):
            (total, (losses, states)), gradients = self._value_and_grad(reals, values, states, inputs)
        return total, _flat(gradients), losses, states

    def __call__(self, values: list, states: list, inputs) -> tuple[dict, list, list]:
        last = {"states": states}
        compiled = None if self._compiled is None else _over_ranks(inputs)
        evaluate, inputs = (self._eager, inputs) if compiled is None else (self._compiled, compiled)

        def loss_and_grad(flat: jax.Array) -> tuple[float, jax.Array]:
            total, gradient, last["losses"], last["states"] = evaluate(flat, values, last["states"], inputs)
            with JaxProfileBackend.scope(Scope(Component.WAIT)):  # the loss on the host
                return float(total), gradient

        with JaxProfileBackend.scope(Scope(Component.OPTIMIZER)):
            flat = self.optimizer.update(_flat([_as_real(v) for v in values]), loss_and_grad)
        reals = _unflat(flat, [_as_real(v).shape for v in values])
        return last["losses"], [_like(r, v) for r, v in zip(reals, values)], last["states"]


def _scale_by_amsgrad(b1: float, b2: float, eps: float) -> optax.GradientTransformation:
    """torch's AMSGrad: the maximum is taken of the second moments themselves and
    bias-corrected afterwards. optax's `amsgrad` takes it of the bias-corrected
    moments, which steps differently. The state keeps optax's type, with `nu_max`
    holding torch's `max_exp_avg_sq`."""

    def init(params):
        zeros = lambda: jax.tree.map(jnp.zeros_like, params)  # noqa: E731
        return optax.ScaleByAmsgradState(count=jnp.zeros([], jnp.int32), mu=zeros(), nu=zeros(), nu_max=zeros())

    def update(updates, state, params=None):
        del params
        count = state.count + 1
        mu = jax.tree.map(lambda g, m: b1 * m + (1 - b1) * g, updates, state.mu)
        nu = jax.tree.map(lambda g, v: b2 * v + (1 - b2) * jnp.square(g), updates, state.nu)
        nu_max = jax.tree.map(jnp.maximum, state.nu_max, nu)

        def step(m, v):
            correction_1 = 1 - b1 ** count.astype(m.dtype)
            correction_2 = 1 - b2 ** count.astype(m.dtype)
            return (m / correction_1) / (jnp.sqrt(v) / jnp.sqrt(correction_2) + eps)

        return jax.tree.map(step, mu, nu_max), optax.ScaleByAmsgradState(count, mu, nu, nu_max)

    return optax.GradientTransformation(init, update)


def _adam(learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False):
    # torch adds the weight decay to the gradient (L2), before the moments
    adam = (optax.chain(_scale_by_amsgrad(*betas, eps), optax.scale_by_learning_rate(learning_rate)) if amsgrad
            else optax.adam(learning_rate, *betas, eps))
    return optax.chain(optax.add_decayed_weights(weight_decay), adam)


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

    steps_over_devices = False  # XLA compiles a function for one device

    @staticmethod
    def adam(parameters: list, lr: float, **options: Any) -> JaxOptimizer:
        with on_device_of(parameters):  # its state where the steps run
            return JaxOptimizer(_adam, parameters, lr, **without_implementation(options))

    @staticmethod
    def sgd(parameters: list, lr: float, **options: Any) -> JaxOptimizer:
        with on_device_of(parameters):  # its state where the steps run
            return JaxOptimizer(_sgd, parameters, lr, **without_implementation(options))

    @staticmethod
    def lbfgs(parameters: list, lr: float, **options: Any) -> LBFGS:
        # the arithmetic of an update op by op would cost about a dispatch per history entry
        return LBFGS(JaxMathBackend, lr, compile=lambda direction: JaxProgram(direction, "lbfgs"), **options)

    @staticmethod
    def step_function(optimizer: JaxOptimizer | LBFGS, losses_of: Callable,
                      compilation: Compilation) -> StepFunction:
        compiled = compilation is Compilation.STEP
        if isinstance(optimizer, LBFGS):
            return JaxLBFGSStep(optimizer, losses_of, compiled)
        return JaxStep(optimizer, losses_of, compiled)

    @staticmethod
    def state_size(optimizer: JaxOptimizer | LBFGS) -> int:
        return sum(leaf.nbytes for leaf in jax.tree_util.tree_leaves(optimizer.state)
                   if isinstance(leaf, jax.Array))

    @staticmethod
    def state_of(optimizer: JaxOptimizer | LBFGS) -> OptimizerState:
        if isinstance(optimizer, LBFGS):
            return optimizer.exported_state(lambda value: np.asarray(value).copy())
        arrays = lambda leaves: [np.asarray(leaf).copy() for leaf in leaves]  # noqa: E731
        if optimizer.state_type is AdamState:
            moments = _found(optimizer.state, (optax.ScaleByAdamState, optax.ScaleByAmsgradState))
            step = int(moments.count)
            if step == 0:
                return AdamState()
            maximum = arrays(moments.nu_max) if isinstance(moments, optax.ScaleByAmsgradState) else None
            return AdamState(step=step, exp_avg=arrays(moments.mu), exp_avg_sq=arrays(moments.nu),
                             max_exp_avg_sq=maximum)
        trace = _found(optimizer.state, (optax.TraceState,))
        started = int(optimizer.state.count) > 0
        return SGDState(arrays(trace.trace) if trace is not None and started else None)

    @staticmethod
    def load_state(optimizer: JaxOptimizer | LBFGS, state: OptimizerState, values: list) -> None:
        expected = LBFGSState if isinstance(optimizer, LBFGS) else optimizer.state_type
        check_state(state, expected, [tuple(_as_real(v).shape) for v in values])
        with on_device_of(values):  # what it makes, where the steps run
            device = next(iter(values[0].devices()))
            # from the host to the device, not through JAX's default device
            put = lambda array: jax.device_put(array, device)  # noqa: E731
            if isinstance(state, LBFGSState):
                optimizer.load_exported_state(state, put)
                return
            reals = [_as_real(v) for v in values]
            if isinstance(state, AdamState):
                step = state.step if state.exp_avg is not None else 0
                old = _found(optimizer.state, (optax.ScaleByAdamState, optax.ScaleByAmsgradState))
                moment = lambda arrays: (  # noqa: E731
                    [jnp.zeros_like(r) for r in reals] if arrays is None
                    else [put(a).astype(r.dtype) for a, r in zip(arrays, reals)])
                fields = {"count": jnp.asarray(step, old.count.dtype), "mu": moment(state.exp_avg),
                          "nu": moment(state.exp_avg_sq)}
                if isinstance(old, optax.ScaleByAmsgradState):
                    maximum = state.max_exp_avg_sq
                    if maximum is None:
                        maximum = state.exp_avg_sq
                    fields["nu_max"] = moment(maximum)
                new = old._replace(**fields)
            else:
                old = _found(optimizer.state, (optax.TraceState,))
                buffers = state.momentum_buffer
                step = 1 if buffers is not None else 0
                new = None
                if old is not None:
                    new = old._replace(trace=[
                        jnp.zeros_like(r) if buffers is None or b is None else put(b).astype(r.dtype)
                        for b, r in zip(buffers if buffers is not None else [None] * len(reals), reals)])
            state_tree = optimizer.state._replace(count=jnp.asarray(step, optimizer.state.count.dtype))
            optimizer.state = _replaced(state_tree, old, new) if new is not None else state_tree

    @staticmethod
    def cleanup() -> None:
        gc.collect()
        jax.clear_caches()


def _found(tree: Any, kinds: tuple) -> Any:
    """The first state of one of `kinds` in an optax state `tree` (states
    of chains and `inject_hyperparams` are tuples), None if there is none."""
    if isinstance(tree, kinds):
        return tree
    if isinstance(tree, tuple):
        for item in tree:
            found = _found(item, kinds)
            if found is not None:
                return found
    return None


def _replaced(tree: Any, old: Any, new: Any) -> Any:
    """`tree` with the state `old` (found by `_found`) replaced by `new`."""
    if tree is old:
        return new
    if isinstance(tree, tuple):
        items = [_replaced(item, old, new) for item in tree]
        return type(tree)(*items) if hasattr(tree, "_fields") else type(tree)(items)
    return tree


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
