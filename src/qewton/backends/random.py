import contextlib
from abc import abstractmethod
from typing import Any, Optional

import numpy as np

from qewton.backends.base import Backend, TensorType
from qewton.config.devices import Device, cpu


class RandomBackend(Backend[TensorType], protocol=True):
    """A Backend that implements random number generation.
    Method selection and behavior inspired by numpy.random to unify
    usage across different backends.

    Draws come from the backend's global generator (`set_seed`), or inside
    `keyed(key)` from `key`: the same key gives the same draws, whatever
    was drawn before (keys of the backend: `key`, `split`, `fold_in`). The
    same key gives different numbers in different backends.
    """

    @staticmethod
    @abstractmethod
    def set_seed(seed: int):
        """Sets the seed for the random number generator."""

    @staticmethod
    @abstractmethod
    def key(seed: int | None = None) -> Any:
        """A key from `seed`; None draws the key from the global generator
        (so `set_seed` determines it)."""

    @staticmethod
    @abstractmethod
    def split(key: Any, n: int = 2) -> tuple:
        """`n` new keys from `key`, independent of each other and of it."""

    @staticmethod
    @abstractmethod
    def fold_in(key: Any, data: int) -> Any:
        """A new key from `key` and an integer of 32 bits (e.g. a step or
        the number of a node)."""

    @staticmethod
    @abstractmethod
    def keyed(key: Any) -> contextlib.AbstractContextManager:
        """The context in which the draws of this backend come from `key`,
        one after the other, instead of the global generator, which stays
        as it is. Usable inside compiled functions where the key is a
        value of the backend (JAX, TF)."""

    @staticmethod
    @abstractmethod
    def normal(
        shape: Any,
        mean: float = 0.0,
        std: float = 1.0,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> TensorType:
        """Samples from a normal (Gaussian) distribution."""

    @staticmethod
    @abstractmethod
    def standard_normal(
        shape: Any, dtype: Any = None, device: Device | str = cpu
    ) -> TensorType:
        """Samples from a standard normal distribution (mean=0, std=1)."""

    @staticmethod
    @abstractmethod
    def uniform(
        shape: Any,
        low: float = 0.0,
        high: float = 1.0,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> TensorType:
        """Samples from a uniform distribution over [low, high)."""

    @staticmethod
    @abstractmethod
    def randint(
        low: int,
        high: Optional[int] = None,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> TensorType:
        """Samples from a discrete uniform distribution over [low, high)."""

    @staticmethod
    @abstractmethod
    def choice(
        a: Any,
        shape: Any = None,
        replace: bool = True,
        p: Any = None,
        device: Device | str = cpu,
    ) -> TensorType:
        """Generates a random sample from a given 1-D array or integer."""

    @staticmethod
    @abstractmethod
    def permutation(x: Any, device: Device | str = cpu) -> TensorType:
        """Randomly permute a sequence, or return a permuted range."""

    @staticmethod
    @abstractmethod
    def exponential(
        shape: Any, scale: float = 1.0, dtype: Any = None, device: Device | str = cpu
    ) -> TensorType:
        """Samples from an exponential distribution."""

    @staticmethod
    @abstractmethod
    def multivariate_normal(
        mean: Any,
        cov: Any,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> TensorType:
        """Samples from a multivariate normal distribution."""

    @staticmethod
    @abstractmethod
    def shuffle(x: Any, axis: int = 0) -> TensorType:
        """Modify a sequence in-place by shuffling its contents."""

    @staticmethod
    @abstractmethod
    def binomial(
        n: int | Any,
        p: float | Any,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> TensorType:
        """Samples from a binomial distribution."""

    @staticmethod
    @abstractmethod
    def poisson(
        lam: float | Any,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> TensorType:
        """Samples from a Poisson distribution."""

    @staticmethod
    @abstractmethod
    def gamma(
        shape_param: float | Any,
        scale: float | Any = 1.0,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> TensorType:
        """Samples from a Gamma distribution."""

    @staticmethod
    @abstractmethod
    def beta(
        a: float | Any,
        b: float | Any,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> TensorType:
        """Samples from a Beta distribution."""

    @staticmethod
    @abstractmethod
    def lognormal(
        mean: float = 0.0,
        sigma: float = 1.0,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> TensorType:
        """Samples from a log-normal distribution."""

    @staticmethod
    @abstractmethod
    def gumbel(
        loc: float = 0.0,
        scale: float = 1.0,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> TensorType:
        """Samples from a Gumbel distribution."""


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
