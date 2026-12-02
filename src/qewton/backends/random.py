from abc import abstractmethod
from typing import Any, Optional
from qewton.backends.base import Backend, TensorType
from qewton.config.devices import Device, cpu


class RandomBackend(Backend[TensorType], protocol=True):
    """A Backend that implements random number generation.
    Method selection and behavior inspired by numpy.random to unify
    usage across different backends.
    """

    @staticmethod
    @abstractmethod
    def set_seed(seed: int):
        """Sets the seed for the random number generator."""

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
