import contextlib
from abc import abstractmethod
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, ClassVar, Optional

import numpy as np

from qewton.backends.base import Backend, TensorType
from qewton.config.devices import Device, cpu

if TYPE_CHECKING:
    from qewton.backends.portable_random import PortableRandom


def shape_of(shape: Any) -> tuple[int, ...]:
    """A `shape` argument of a draw as tuple: None is (), a number one axis."""
    if shape is None:
        return ()
    if isinstance(shape, Iterable):
        return tuple(int(n) for n in shape)
    return (int(shape),)


class RandomBackend(Backend[TensorType], protocol=True):
    """A Backend that implements random number generation.
    Method selection and behavior inspired by numpy.random to unify
    usage across different backends.

    Draws come from the backend's global generator (`set_seed`), or inside
    `keyed(key)` from `key`: the same key gives the same draws, whatever
    was drawn before (keys of the backend: `key`, `split`, `fold_in`). The
    same key gives different numbers in different backends, except in
    portable mode (`qewton.backends.set_seed(seed, portable=True)`), where
    every method draws from a `PortableRandom` instead of the backend's
    own implementation (the methods starting with `_`).
    """

    #: The generator of portable mode while it is on, else None.
    portable: ClassVar["PortableRandom | None"] = None
    #: Whether the backend's own keys are values on the host (`HostKeys`).
    host_keys: ClassVar[bool] = False

    @classmethod
    def keys_on_host(cls) -> bool:
        """Whether keys are values on the host: the backend's own
        (`host_keys`) or portable keys; else they are values of the backend."""
        return cls.host_keys or cls.portable is not None

    @classmethod
    def set_seed(cls, seed: int) -> None:
        """Sets the seed of the global generator (and of the portable one
        in portable mode)."""
        cls._set_seed(seed)
        if cls.portable is not None:
            cls.portable.set_seed(seed)

    @staticmethod
    @abstractmethod
    def _set_seed(seed: int) -> None:
        """Sets the seed of the backend's own global generator."""

    @classmethod
    def key(cls, seed: int | None = None) -> Any:
        """A key from `seed`; None draws the key from the global generator
        (so `set_seed` determines it)."""
        if cls.portable is not None:
            return cls.portable.key(seed)
        return cls._key(seed)

    @staticmethod
    @abstractmethod
    def _key(seed: int | None = None) -> Any:
        """`key` of the backend."""

    @classmethod
    def split(cls, key: Any, n: int = 2) -> tuple:
        """`n` new keys from `key`, independent of each other and of it."""
        if cls.portable is not None:
            return cls.portable.split(key, n)
        return cls._split(key, n)

    @staticmethod
    @abstractmethod
    def _split(key: Any, n: int = 2) -> tuple:
        """`split` of the backend."""

    @classmethod
    def fold_in(cls, key: Any, data: int) -> Any:
        """A new key from `key` and an integer of 32 bits (e.g. a step or
        the number of a node)."""
        if cls.portable is not None:
            return cls.portable.fold_in(key, data)
        return cls._fold_in(key, data)

    @staticmethod
    @abstractmethod
    def _fold_in(key: Any, data: int) -> Any:
        """`fold_in` of the backend."""

    @staticmethod
    def fold_data(n: int) -> Any:
        """`n` as data of `fold_in` passed into a compiled function, where
        keys are values of the backend (JAX, TF, see `keys_on_host`): a value
        of the backend, so the function derives its keys from it without
        being compiled again for every `n`; `n` itself where keys live on
        the host."""
        return n

    @classmethod
    def keyed(cls, key: Any) -> contextlib.AbstractContextManager:
        """The context in which the draws of this backend come from `key`,
        one after the other, instead of the global generator, which stays
        as it is. Usable inside compiled functions where the key is a
        value of the backend (JAX, TF)."""
        if cls.portable is not None:
            return cls.portable.keyed(key)
        return cls._keyed(key)

    @staticmethod
    @abstractmethod
    def _keyed(key: Any) -> contextlib.AbstractContextManager:
        """`keyed` of the backend."""

    @classmethod
    def normal(cls, shape: Any, mean: float = 0.0, std: float = 1.0, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """Samples from a normal (Gaussian) distribution."""
        if cls.portable is not None:
            return cls.portable.normal(shape, mean, std, dtype, device)
        return cls._normal(shape, mean, std, dtype, device)

    @staticmethod
    @abstractmethod
    def _normal(shape: Any, mean: float = 0.0, std: float = 1.0, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """`normal` of the backend."""

    @classmethod
    def standard_normal(cls, shape: Any, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """Samples from a standard normal distribution (mean=0, std=1)."""
        return cls.normal(shape, 0.0, 1.0, dtype, device)

    @classmethod
    def uniform(cls, shape: Any, low: float = 0.0, high: float = 1.0, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """Samples from a uniform distribution over [low, high)."""
        if cls.portable is not None:
            return cls.portable.uniform(shape, low, high, dtype, device)
        return cls._uniform(shape, low, high, dtype, device)

    @staticmethod
    @abstractmethod
    def _uniform(shape: Any, low: float = 0.0, high: float = 1.0, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """`uniform` of the backend."""

    @classmethod
    def seed(cls) -> int:
        """A seed (31 bits) drawn from the global generator, so `set_seed`
        determines it, e.g. of keys made later."""
        return int(cls.randint(0, 2**31 - 1))

    @classmethod
    def randint(cls, low: int, high: Optional[int] = None, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """Samples from a discrete uniform distribution over [low, high)."""
        if cls.portable is not None:
            return cls.portable.randint(low, high, shape, dtype, device)
        return cls._randint(low, high, shape, dtype, device)

    @staticmethod
    @abstractmethod
    def _randint(low: int, high: Optional[int] = None, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """`randint` of the backend."""

    @classmethod
    def choice(cls, a: Any, shape: Any = None, replace: bool = True, p: Any = None, device: Device | str = cpu) -> TensorType:
        """Generates a random sample from a given 1-D array or integer."""
        if cls.portable is not None:
            return cls.portable.choice(a, shape, replace, p, device)
        return cls._choice(a, shape, replace, p, device)

    @staticmethod
    @abstractmethod
    def _choice(a: Any, shape: Any = None, replace: bool = True, p: Any = None, device: Device | str = cpu) -> TensorType:
        """`choice` of the backend."""

    @classmethod
    def permutation(cls, x: Any, device: Device | str = cpu) -> TensorType:
        """Randomly permute a sequence, or return a permuted range."""
        if cls.portable is not None:
            return cls.portable.permutation(x, device)
        return cls._permutation(x, device)

    @staticmethod
    @abstractmethod
    def _permutation(x: Any, device: Device | str = cpu) -> TensorType:
        """`permutation` of the backend."""

    @classmethod
    def exponential(cls, shape: Any, scale: float = 1.0, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """Samples from an exponential distribution."""
        if cls.portable is not None:
            return cls.portable.exponential(shape, scale, dtype, device)
        return cls._exponential(shape, scale, dtype, device)

    @staticmethod
    @abstractmethod
    def _exponential(shape: Any, scale: float = 1.0, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """`exponential` of the backend."""

    @classmethod
    def multivariate_normal(cls, mean: Any, cov: Any, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """Samples from a multivariate normal distribution."""
        if cls.portable is not None:
            return cls.portable.multivariate_normal(mean, cov, shape, dtype, device)
        return cls._multivariate_normal(mean, cov, shape, dtype, device)

    @staticmethod
    @abstractmethod
    def _multivariate_normal(mean: Any, cov: Any, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """`multivariate_normal` of the backend."""

    @classmethod
    def shuffle(cls, x: Any, axis: int = 0) -> TensorType:
        """`x` with its entries along `axis` in random order."""
        if cls.portable is not None:
            return cls.portable.shuffle(x, axis)
        return cls._shuffle(x, axis)

    @staticmethod
    @abstractmethod
    def _shuffle(x: Any, axis: int = 0) -> TensorType:
        """`shuffle` of the backend."""

    @classmethod
    def binomial(cls, n: int | Any, p: float | Any, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """Samples from a binomial distribution."""
        if cls.portable is not None:
            return cls.portable.binomial(n, p, shape, dtype, device)
        return cls._binomial(n, p, shape, dtype, device)

    @staticmethod
    @abstractmethod
    def _binomial(n: int | Any, p: float | Any, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """`binomial` of the backend."""

    @classmethod
    def poisson(cls, lam: float | Any, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """Samples from a Poisson distribution."""
        if cls.portable is not None:
            return cls.portable.poisson(lam, shape, dtype, device)
        return cls._poisson(lam, shape, dtype, device)

    @staticmethod
    @abstractmethod
    def _poisson(lam: float | Any, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """`poisson` of the backend."""

    @classmethod
    def gamma(cls, shape_param: float | Any, scale: float | Any = 1.0, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """Samples from a Gamma distribution."""
        if cls.portable is not None:
            return cls.portable.gamma(shape_param, scale, shape, dtype, device)
        return cls._gamma(shape_param, scale, shape, dtype, device)

    @staticmethod
    @abstractmethod
    def _gamma(shape_param: float | Any, scale: float | Any = 1.0, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """`gamma` of the backend."""

    @classmethod
    def beta(cls, a: float | Any, b: float | Any, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """Samples from a Beta distribution."""
        if cls.portable is not None:
            return cls.portable.beta(a, b, shape, dtype, device)
        return cls._beta(a, b, shape, dtype, device)

    @staticmethod
    @abstractmethod
    def _beta(a: float | Any, b: float | Any, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """`beta` of the backend."""

    @classmethod
    def lognormal(cls, mean: float = 0.0, sigma: float = 1.0, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """Samples from a log-normal distribution."""
        if cls.portable is not None:
            return cls.portable.lognormal(mean, sigma, shape, dtype, device)
        return cls._lognormal(mean, sigma, shape, dtype, device)

    @staticmethod
    @abstractmethod
    def _lognormal(mean: float = 0.0, sigma: float = 1.0, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """`lognormal` of the backend."""

    @classmethod
    def gumbel(cls, loc: float = 0.0, scale: float = 1.0, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """Samples from a Gumbel distribution."""
        if cls.portable is not None:
            return cls.portable.gumbel(loc, scale, shape, dtype, device)
        return cls._gumbel(loc, scale, shape, dtype, device)

    @staticmethod
    @abstractmethod
    def _gumbel(loc: float = 0.0, scale: float = 1.0, shape: Any = None, dtype: Any = None, device: Device | str = cpu) -> TensorType:
        """`gumbel` of the backend."""


class HostKeys:
    """Keys as two unsigned 64-bit integers in a NumPy array, mixed by
    NumPy's `SeedSequence`: the keys of backends that draw from a global
    generator seeded from the key (torch, NumPy)."""

    @staticmethod
    def key(seed: int) -> np.ndarray:
        return np.random.SeedSequence(seed).generate_state(2, np.uint64)

    @staticmethod
    def split(key: np.ndarray, n: int) -> tuple:
        words = np.random.SeedSequence([int(w) for w in key]).generate_state(2 * n, np.uint64)
        return tuple(words.reshape(n, 2))

    @staticmethod
    def fold_in(key: np.ndarray, data: int) -> np.ndarray:
        return np.random.SeedSequence([int(w) for w in key] + [int(data) & 0xFFFFFFFF]).generate_state(2, np.uint64)

    @staticmethod
    def seed_words(key: np.ndarray) -> np.ndarray:
        """The key as four 32-bit words (a seed of NumPy's legacy generator)."""
        return np.asarray(key, np.uint64).view(np.uint32)
