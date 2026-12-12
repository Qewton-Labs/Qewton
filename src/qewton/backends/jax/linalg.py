import jax
import jax.numpy as jnp

from qewton.backends.linalg import LinAlgBackend


class JaxLinAlgBackend(LinAlgBackend[jax.Array]):

    @staticmethod
    def svd(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        U, S, V = jnp.linalg.svd(x)
        return U, S, V.T

    @staticmethod
    def pca(x: jax.Array, q=None) -> tuple[jax.Array, jax.Array, jax.Array]:
        U, S, Vh = jnp.linalg.svd(x, full_matrices=False)
        return U[:, :q], S[:q], Vh.T[:, :q]

    @staticmethod
    def norm(x: jax.Array, order=None, axis=None, keepdims=False) -> jax.Array:
        return jnp.linalg.norm(x, ord=order, axis=axis, keepdims=keepdims)

    @staticmethod
    def det(x: jax.Array) -> jax.Array:
        return jnp.linalg.det(x)

    @staticmethod
    def inv(x: jax.Array) -> jax.Array:
        return jnp.linalg.inv(x)
