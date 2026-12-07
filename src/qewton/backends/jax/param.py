import math

import jax
import jax.numpy as jnp

from qewton.backends.jax.device import get_jax_device
from qewton.backends.jax.random import KEYS
from qewton.backends.param import ParameterBackend


class JaxParameterBackend(ParameterBackend[jax.Array]):
    """Parameters in JAX are plain arrays: they are differentiated as inputs
    of functions, so there is no gradient flag."""

    @staticmethod
    def initialize(shape=None, tensor=None) -> jax.Array:
        if tensor is not None:
            if not isinstance(tensor, jax.Array):
                raise TypeError(f"JAX can only work with jax.Arrays, but got {type(tensor)} instead.")
            return tensor
        if shape is None:
            raise ValueError("Either 'shape' or 'tensor' must be provided to initialize.")
        if len(shape) <= 1:
            return jnp.zeros(shape, jnp.float32)
        # Xavier normal with gain 5/3, fans as torch counts them
        receptive = math.prod(shape[2:])
        fan_in, fan_out = shape[1] * receptive, shape[0] * receptive
        std = 5.0 / 3.0 * math.sqrt(2.0 / (fan_in + fan_out))
        return std * jax.random.normal(KEYS.next(), shape, jnp.float32)

    @staticmethod
    def to(data: jax.Array, device) -> jax.Array:
        return jax.device_put(data, get_jax_device(device))

    @staticmethod
    def requires_grad(data, requires_grad: bool) -> jax.Array:
        return data
