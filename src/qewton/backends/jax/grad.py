from collections.abc import Callable
from typing import Any

import jax

from qewton.backends.grad import DifferentiationMode, GradBackend


class JaxGradBackend(GradBackend[jax.Array]):
    """Differentiation in JAX: transformations of functions, which evaluate
    the function again (there is no tape of values at hand)."""

    @staticmethod
    def vjp(f: Callable, x: jax.Array, u: Any = None) -> tuple[jax.Array, Callable]:
        u, pullback = jax.vjp(f, x)
        return u, lambda cotangent: pullback(cotangent)[0]

    @staticmethod
    def jvp(f: Callable, x: jax.Array, tangent: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.jvp(f, (x,), (tangent,))

    @staticmethod
    def track(x: jax.Array) -> jax.Array:
        return x

    @staticmethod
    def replays(mode: DifferentiationMode) -> bool:
        return True

    @staticmethod
    def auto_mode(order: int, x_size: int | None, u_size: int | None) -> DifferentiationMode:
        # one pass per input direction (forward) or per output component
        # (reverse); for second order, forward over reverse as jax.hessian
        if order == 2:
            return DifferentiationMode.FORWARD_OVER_REVERSE
        if x_size is not None and u_size is not None and x_size <= u_size:
            return DifferentiationMode.FORWARD
        return DifferentiationMode.REVERSE
