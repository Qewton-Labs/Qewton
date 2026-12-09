import contextlib
from typing import Any, Optional

import jax
import jax.numpy as jnp

from qewton.backends.jax.device import get_jax_device
from qewton.backends.jax.dtypes import DTYPES
from qewton.backends.random import RandomBackend
from qewton.config.devices import Device, cpu


class KeyStream:
    """The random keys JAX draws from: one key, split for every draw, as
    NumPy and torch keep one global generator. `seed` starts it anew."""

    def __init__(self, seed: int = 0):
        self._key = None
        self._seed = seed

    def seed(self, seed: int) -> None:
        self._key = jax.random.key(seed)

    def next(self) -> jax.Array:
        if self._key is None:
            self.seed(self._seed)
        self._key, key = jax.random.split(self._key)
        return key

    @contextlib.contextmanager
    def starting_at(self, key: jax.Array):
        """The keys split from `key` (traced inside `jit`), then the stream
        as before."""
        if self._key is None:
            self.seed(self._seed)
        saved, self._key = self._key, key
        try:
            yield
        finally:
            self._key = saved


KEYS = KeyStream()


def _shape(shape: Any) -> tuple:
    if shape is None:
        return ()
    return tuple(shape) if isinstance(shape, (tuple, list)) else (int(shape),)


def _float(dtype: Any):
    native = DTYPES.native(dtype)
    return jnp.float32 if native is None else native


def _on(device: Device | str):
    """The context drawing on `device`: new arrays are placed there, and
    the next key (drawn arrays follow it)."""
    return jax.default_device(get_jax_device(device))


def _key() -> jax.Array:
    """The next key, on the default device (inside `_on`)."""
    return jax.device_put(KEYS.next(), jax.config.jax_default_device)


class JaxRandomBackend(RandomBackend[jax.Array]):
    """Random numbers from `jax.random`, drawn with the keys of `KEYS`."""

    @staticmethod
    def _set_seed(seed: int):
        KEYS.seed(seed)

    @staticmethod
    def _key(seed: int | None = None) -> jax.Array:
        return KEYS.next() if seed is None else jax.random.key(seed)

    @staticmethod
    def _split(key: jax.Array, n: int = 2) -> tuple:
        return tuple(jax.random.split(key, n))

    @staticmethod
    def _fold_in(key: jax.Array, data: int) -> jax.Array:
        return jax.random.fold_in(key, data)

    @staticmethod
    def _fold_data(n: int):
        return jnp.asarray(n, jnp.uint32)

    @staticmethod
    def _keyed(key: jax.Array):
        return KEYS.starting_at(key)

    @staticmethod
    def _normal(shape: Any, mean: float = 0.0, std: float = 1.0, dtype: Any = None,
               device: Device | str = cpu) -> jax.Array:
        with _on(device):
            dtype = _float(dtype)
            return (mean + std * jax.random.normal(_key(), _shape(shape), dtype)).astype(dtype)

    @staticmethod
    def _standard_normal(shape: Any, dtype: Any = None, device: Device | str = cpu) -> jax.Array:
        with _on(device):
            return jax.random.normal(_key(), _shape(shape), _float(dtype))

    @staticmethod
    def _uniform(shape: Any, low: float = 0.0, high: float = 1.0, dtype: Any = None,
                device: Device | str = cpu) -> jax.Array:
        with _on(device):
            return jax.random.uniform(_key(), _shape(shape), _float(dtype), low, high)

    @staticmethod
    def _randint(low: int, high: Optional[int] = None, shape: Any = None, dtype: Any = None,
                device: Device | str = cpu) -> jax.Array:
        if high is None:
            low, high = 0, low
        native = DTYPES.native(dtype)
        with _on(device):
            return jax.random.randint(_key(), _shape(shape), low, high,
                                      jnp.int64 if native is None else native)

    @staticmethod
    def _choice(a: Any, shape: Any = None, replace: bool = True, p: Any = None,
               device: Device | str = cpu) -> jax.Array:
        target = get_jax_device(device)
        with _on(device):
            # the population and its weights are moved to the device, as in torch
            a = a if isinstance(a, int) else jax.device_put(jnp.asarray(a), target)
            p = None if p is None else jax.device_put(jnp.asarray(p), target)
            return jax.random.choice(_key(), a, _shape(shape), replace=replace, p=p)

    @staticmethod
    def _permutation(x: Any, device: Device | str = cpu) -> jax.Array:
        with _on(device):
            return jax.random.permutation(_key(), x if isinstance(x, int) else jnp.asarray(x))

    @staticmethod
    def _exponential(shape: Any, scale: float = 1.0, dtype: Any = None,
                    device: Device | str = cpu) -> jax.Array:
        with _on(device):
            dtype = _float(dtype)
            return (scale * jax.random.exponential(_key(), _shape(shape), dtype)).astype(dtype)

    @staticmethod
    def _multivariate_normal(mean: Any, cov: Any, shape: Any = None, dtype: Any = None,
                            device: Device | str = cpu) -> jax.Array:
        with _on(device):
            dtype = _float(dtype)
            mean, cov = jnp.asarray(mean, dtype), jnp.asarray(cov, dtype)
            return jax.random.multivariate_normal(_key(), mean, cov, _shape(shape) or None, dtype)

    @staticmethod
    def _shuffle(x: Any, axis: int = 0) -> jax.Array:
        with jax.default_device(*x.devices()):
            return jnp.take(x, jax.random.permutation(_key(), x.shape[axis]), axis=axis)

    @staticmethod
    def _binomial(n: int | Any, p: float | Any, shape: Any = None, dtype: Any = None,
                 device: Device | str = cpu) -> jax.Array:
        native = DTYPES.native(dtype)
        with _on(device):
            samples = jax.random.binomial(_key(), n, p, _shape(shape) or None)
            return samples.astype(jnp.int64 if native is None else native)

    @staticmethod
    def _poisson(lam: float | Any, shape: Any = None, dtype: Any = None,
                device: Device | str = cpu) -> jax.Array:
        native = DTYPES.native(dtype)
        with _on(device):
            samples = jax.random.poisson(_key(), lam, _shape(shape) or None)
            return samples.astype(jnp.int64 if native is None else native)

    @staticmethod
    def _gamma(shape_param: float | Any, scale: float | Any = 1.0, shape: Any = None,
              dtype: Any = None, device: Device | str = cpu) -> jax.Array:
        with _on(device):
            dtype = _float(dtype)
            samples = jax.random.gamma(_key(), shape_param, _shape(shape) or None, dtype)
            return (scale * samples).astype(dtype)

    @staticmethod
    def _beta(a: float | Any, b: float | Any, shape: Any = None, dtype: Any = None,
             device: Device | str = cpu) -> jax.Array:
        with _on(device):
            return jax.random.beta(_key(), a, b, _shape(shape) or None, _float(dtype))

    @staticmethod
    def _lognormal(mean: float = 0.0, sigma: float = 1.0, shape: Any = None, dtype: Any = None,
                  device: Device | str = cpu) -> jax.Array:
        with _on(device):
            dtype = _float(dtype)
            return jnp.exp(mean + sigma * jax.random.normal(_key(), _shape(shape), dtype)).astype(dtype)

    @staticmethod
    def _gumbel(loc: float = 0.0, scale: float = 1.0, shape: Any = None, dtype: Any = None,
               device: Device | str = cpu) -> jax.Array:
        with _on(device):
            dtype = _float(dtype)
            return (loc + scale * jax.random.gumbel(_key(), _shape(shape), dtype)).astype(dtype)
