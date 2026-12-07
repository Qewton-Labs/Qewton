import contextlib
from typing import Any, Optional
import numpy as np

from qewton.backends.random import HostKeys, RandomBackend
from qewton.config.devices import Device, cpu


from qewton.backends.numpy.dtypes import DTYPES

class NumpyRandomBackend(RandomBackend[np.ndarray]):

    @staticmethod
    def _set_seed(seed: int):
        np.random.seed(seed)

    @staticmethod
    def _key(seed: int | None = None) -> np.ndarray:
        return HostKeys.key(int(np.random.randint(0, 2**63, dtype=np.int64)) if seed is None else seed)

    @staticmethod
    def _split(key: np.ndarray, n: int = 2) -> tuple:
        return HostKeys.split(key, n)

    @staticmethod
    def _fold_in(key: np.ndarray, data: int) -> np.ndarray:
        return HostKeys.fold_in(key, data)

    @staticmethod
    @contextlib.contextmanager
    def _keyed(key: np.ndarray):
        """The global generator seeded from `key`, restored afterwards."""
        state = np.random.get_state()
        np.random.seed(HostKeys.seed_words(key))
        try:
            yield
        finally:
            np.random.set_state(state)

    @staticmethod
    def _normal(
        shape: Any,
        mean: float = 0.0,
        std: float = 1.0,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> np.ndarray:
        """Samples from a normal (Gaussian) distribution."""
        dtype = DTYPES.native(dtype)
        result = np.random.normal(loc=mean, scale=std, size=shape)
        return result.astype(np.float32 if dtype is None else dtype)

    @staticmethod
    def _standard_normal(
        shape: Any, dtype: Any = None, device: Device | str = cpu
    ) -> np.ndarray:
        """Samples from a standard normal distribution (mean=0, std=1)."""
        dtype = DTYPES.native(dtype)
        result = np.random.standard_normal(size=shape)
        return result.astype(np.float32 if dtype is None else dtype)

    @staticmethod
    def _uniform(
        shape: Any,
        low: float = 0.0,
        high: float = 1.0,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> np.ndarray:
        """Samples from a uniform distribution over [low, high)."""
        dtype = DTYPES.native(dtype)
        result = np.random.uniform(low=low, high=high, size=shape)
        return result.astype(np.float32 if dtype is None else dtype)

    @staticmethod
    def _randint(
        low: int,
        high: Optional[int] = None,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> np.ndarray:
        dtype = DTYPES.native(dtype)
        if dtype is None:
            dtype = np.int64
        result = np.random.randint(low, high=high, size=shape, dtype=dtype)
        return result

    @staticmethod
    def _choice(
        a: Any,
        shape: Any = None,
        replace: bool = True,
        p: Any = None,
        device: Device | str = cpu,
    ) -> np.ndarray:
        result = np.random.choice(a, size=shape, replace=replace, p=p)
        return result

    @staticmethod
    def _permutation(x: Any, device: Device | str = cpu) -> np.ndarray:
        """Randomly permute a sequence, or return a permuted range."""
        return np.random.permutation(x)

    @staticmethod
    def _exponential(
        shape: Any, scale: float = 1.0, dtype: Any = None, device: Device | str = cpu
    ) -> np.ndarray:
        """Samples from an exponential distribution."""
        dtype = DTYPES.native(dtype)
        result = np.random.exponential(scale=scale, size=shape)
        return result.astype(np.float32 if dtype is None else dtype)

    @staticmethod
    def _multivariate_normal(
        mean: Any,
        cov: Any,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> np.ndarray:
        """Samples from a multivariate normal distribution."""
        dtype = DTYPES.native(dtype)
        result = np.random.multivariate_normal(mean=mean, cov=cov, size=shape)
        return result.astype(np.float32 if dtype is None else dtype)

    @staticmethod
    def _shuffle(x: Any, axis: int = 0) -> np.ndarray:
        """`x` with its entries along `axis` in random order."""
        return np.take(x, np.random.permutation(x.shape[axis]), axis=axis)
    @staticmethod
    def _binomial(
        n: int | Any,
        p: float | Any,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> np.ndarray:
        """Samples from a binomial distribution."""
        dtype = DTYPES.native(dtype)
        result = np.random.binomial(n=n, p=p, size=shape)
        return result.astype(np.int64 if dtype is None else dtype)

    @staticmethod
    def _poisson(
        lam: float | Any,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> np.ndarray:
        """Samples from a Poisson distribution."""
        dtype = DTYPES.native(dtype)
        result = np.random.poisson(lam=lam, size=shape)
        return result.astype(np.int64 if dtype is None else dtype)

    @staticmethod
    def _gamma(
        shape_param: float | Any,
        scale: float | Any = 1.0,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> np.ndarray:
        """Samples from a Gamma distribution."""
        dtype = DTYPES.native(dtype)
        # Note: np.random.gamma uses 'shape' for the distribution's shape parameter.
        result = np.random.gamma(shape=shape_param, scale=scale, size=shape)
        return result.astype(np.float32 if dtype is None else dtype)

    @staticmethod
    def _beta(
        a: float | Any,
        b: float | Any,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> np.ndarray:
        """Samples from a Beta distribution."""
        dtype = DTYPES.native(dtype)
        result = np.random.beta(a=a, b=b, size=shape)
        return result.astype(np.float32 if dtype is None else dtype)

    @staticmethod
    def _lognormal(
        mean: float = 0.0,
        sigma: float = 1.0,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> np.ndarray:
        """Samples from a log-normal distribution."""
        dtype = DTYPES.native(dtype)
        result = np.random.lognormal(mean=mean, sigma=sigma, size=shape)
        return result.astype(np.float32 if dtype is None else dtype)

    @staticmethod
    def _gumbel(
        loc: float = 0.0,
        scale: float = 1.0,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> np.ndarray:
        """Samples from a Gumbel distribution."""
        dtype = DTYPES.native(dtype)
        result = np.random.gumbel(loc=loc, scale=scale, size=shape)
        return result.astype(np.float32 if dtype is None else dtype)
