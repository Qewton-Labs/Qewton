import jax
import jax.numpy as jnp

from qewton.backends.jax.device import get_jax_device
from qewton.backends.jax.random import JaxRandomBackend
from qewton.backends.param import ParameterBackend, initial_weights
from qewton.config.devices import cpu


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
            return jnp.zeros(shape, jnp.float32, device=get_jax_device(cpu))
        return initial_weights(JaxRandomBackend, shape)

    @staticmethod
    def to(data: jax.Array, device) -> jax.Array:
        return jax.device_put(data, get_jax_device(device))

    @staticmethod
    def requires_grad(data, requires_grad: bool) -> jax.Array:
        return data
