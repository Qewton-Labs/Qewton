from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from qewton.backends.grad import DifferentiationMode, GradBackend


class JaxGradBackend(GradBackend[jax.Array]):
    """Differentiation in JAX: transformations of functions, which evaluate
    the function again (there is no tape of values at hand)."""

    @staticmethod
    def vjp(f: Callable, x: jax.Array, u: Any = None, has_aux: bool = False) -> tuple:
        u, pullback, *aux = jax.vjp(f, x, has_aux=has_aux)
        return (u, lambda cotangent: pullback(cotangent)[0], *aux)

    @staticmethod
    def jvp(f: Callable, x: jax.Array, tangent: jax.Array, has_aux: bool = False) -> tuple:
        return jax.jvp(f, (x,), (tangent,), has_aux=has_aux)

    @staticmethod
    def custom_vjp(f: Callable, vjp: Callable) -> Callable:
        @jax.custom_vjp
        def with_rule(*inputs):
            return f(*inputs)

        def forward(*inputs):
            # with the rule: a second derivative differentiates the outputs kept here
            outputs = with_rule(*inputs)
            return outputs, (inputs, outputs)

        def backward(residuals, cotangents):
            inputs, outputs = residuals
            return tuple(_cotangent(x, c) for x, c in zip(inputs, vjp(inputs, outputs, cotangents)))

        with_rule.defvjp(forward, backward)
        return with_rule

    @staticmethod
    def track(x: jax.Array) -> jax.Array:
        return x

    @staticmethod
    def constant(x: jax.Array) -> jax.Array:
        return jax.lax.stop_gradient(x)

    @staticmethod
    def replays(mode: DifferentiationMode) -> bool:
        return True

    @staticmethod
    def auto_mode(order: int, x_size: int | None, u_size: int | None) -> DifferentiationMode:
        # one pass per input direction (forward) or per output component
        # (reverse); for second order, reverse over reverse: in a jitted
        # training step 1.2-1.9x faster than forward over reverse
        # (Laplacian, 2-5 dimensions; backends DECISIONS)
        if order == 2:
            return DifferentiationMode.REVERSE_OVER_REVERSE
        if x_size is not None and u_size is not None and x_size <= u_size:
            return DifferentiationMode.FORWARD
        return DifferentiationMode.REVERSE


def _cotangent(x, cotangent):
    """The cotangent of input x: zeros for None, JAX's empty cotangent
    for values that are not floating."""
    if not jnp.issubdtype(jnp.result_type(x), jnp.inexact):
        return np.zeros(jnp.shape(x), jax.dtypes.float0)
    return jnp.zeros_like(x) if cotangent is None else cotangent
