import jax

from qewton.backends.jax.device import get_jax_device
from qewton.backends.param import ParameterBackend


class JaxParameterBackend(ParameterBackend[jax.Array]):
    """Parameters in JAX are plain arrays: they are differentiated as inputs
    of functions, so there is no gradient flag."""

    @staticmethod
    def initialize(tensor: jax.Array) -> jax.Array:
        if not isinstance(tensor, jax.Array):
            raise TypeError(f"JAX can only work with jax.Arrays, but got {type(tensor)} instead.")
        return tensor

    @staticmethod
    def to(data: jax.Array, device) -> jax.Array:
        return jax.device_put(data, get_jax_device(device))

    @staticmethod
    def requires_grad(data, requires_grad: bool) -> jax.Array:
        return data
