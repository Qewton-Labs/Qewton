from collections.abc import Callable
from typing import Any

import tensorflow as tf

from qewton.backends.grad import DifferentiationMode, GradBackend


class TensorflowGradBackend(GradBackend[tf.Tensor]):
    """Differentiation in TensorFlow: reverse mode records the function on a
    `GradientTape`, forward mode on a `ForwardAccumulator`; both evaluate
    the function again (values at hand carry no tape)."""

    @staticmethod
    def vjp(f: Callable, x: tf.Tensor, u: Any = None) -> tuple[tf.Tensor, Callable]:
        # persistent: the pullback is called once per output component;
        # tapes outside record the pullback, so it differentiates again
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x)
            u = f(x)

        def pullback(cotangent: tf.Tensor) -> tf.Tensor:
            return tape.gradient(u, x, output_gradients=cotangent,
                                 unconnected_gradients=tf.UnconnectedGradients.ZERO)

        return u, pullback

    @staticmethod
    def jvp(f: Callable, x: tf.Tensor, tangent: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        with tf.autodiff.ForwardAccumulator(x, tangent) as accumulator:
            u = f(x)
        return u, accumulator.jvp(u, unconnected_gradients=tf.UnconnectedGradients.ZERO)

    @staticmethod
    def custom_vjp(f: Callable, vjp: Callable) -> Callable:
        @tf.custom_gradient
        def with_rule(*inputs):
            outputs = f(*inputs)

            def backward(*cotangents):
                given = cotangents if isinstance(outputs, (tuple, list)) else cotangents[0]
                return [tf.zeros_like(x) if c is None else c for x, c in zip(inputs, vjp(inputs, outputs, given))]

            return outputs, backward

        return with_rule

    @staticmethod
    def track(x: tf.Tensor) -> tf.Tensor:
        return x

    @staticmethod
    def replays(mode: DifferentiationMode) -> bool:
        return True

    @staticmethod
    def auto_mode(order: int, x_size: int | None, u_size: int | None) -> DifferentiationMode:
        # one pass per input direction (forward) or per output component
        # (reverse); for second order, forward over reverse
        if order == 2:
            return DifferentiationMode.FORWARD_OVER_REVERSE
        if x_size is not None and u_size is not None and x_size <= u_size:
            return DifferentiationMode.FORWARD
        return DifferentiationMode.REVERSE
