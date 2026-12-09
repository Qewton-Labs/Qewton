import contextlib
from typing import Any, Optional

import numpy as np
import torch

from qewton.backends.random import HostKeys, RandomBackend
from qewton.backends.torch.device import get_torch_device
from qewton.config.devices import Device, cpu


from qewton.backends.torch.dtypes import DTYPES

class TorchRandomBackend(RandomBackend[torch.Tensor]):
    host_keys = True

    @staticmethod
    def _set_seed(seed: int):
        """Sets the seed for the random number generator."""
        torch.random.manual_seed(seed)

    @staticmethod
    def _key(seed: int | None = None) -> torch.Tensor:
        """Keys are two integers on the CPU (`HostKeys`)."""
        if seed is None:
            seed = int(torch.randint(0, 2**62, ()).item())
        return _tensor(HostKeys.key(seed))

    @staticmethod
    def _split(key: torch.Tensor, n: int = 2) -> tuple:
        return tuple(_tensor(k) for k in HostKeys.split(_words(key), n))

    @staticmethod
    def _fold_in(key: torch.Tensor, data: int) -> torch.Tensor:
        return _tensor(HostKeys.fold_in(_words(key), data))

    @staticmethod
    @contextlib.contextmanager
    def _keyed(key: torch.Tensor):
        """The global generators (CPU and every GPU) seeded from `key`,
        restored afterwards; torch has no draws from keys. While a CUDA
        graph is recorded, the draws come from the CUDA generator as it is:
        a recorded step seeds it from its run inputs before each replay (see
        `TorchGraphStep`)."""
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            yield
            return
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(TorchRandomBackend.seed_of(key))
            yield

    @staticmethod
    def seed_of(key: torch.Tensor) -> int:
        """The seed of the generators the draws from `key` come from (see
        `keyed`)."""
        return int(_words(key)[0] >> np.uint64(1))

    @staticmethod
    def _normal(
        shape: Any,
        mean: float = 0.0,
        std: float = 1.0,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> torch.Tensor:
        """Samples from a normal (Gaussian) distribution."""
        dtype = DTYPES.native(dtype)
        return torch.normal(
            mean=mean,
            std=std,
            size=shape,
            device=get_torch_device(device),
            dtype=dtype,
        )

    @staticmethod
    def _standard_normal(
        shape: Any, dtype: Any = None, device: Device | str = cpu
    ) -> torch.Tensor:
        """Samples from a standard normal distribution (mean=0, std=1)."""
        dtype = DTYPES.native(dtype)
        return torch.randn(shape, device=get_torch_device(device), dtype=dtype)

    @staticmethod
    def _uniform(
        shape: Any,
        low: float = 0.0,
        high: float = 1.0,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> torch.Tensor:
        """Samples from a uniform distribution over [low, high)."""
        dtype = DTYPES.native(dtype)
        return low + (high - low) * torch.rand(
            shape, device=get_torch_device(device), dtype=dtype
        )

    @staticmethod
    def _randint(
        low: int,
        high: Optional[int] = None,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> torch.Tensor:
        """Samples from a discrete uniform distribution over [low, high)."""
        dtype = DTYPES.native(dtype)
        if high is None:
            high = low
            low = 0
        if shape is None:
            shape = ()
        return torch.randint(
            low, high, size=shape, device=get_torch_device(device), dtype=dtype
        )

    @staticmethod
    def _choice(
        a: Any,
        shape: Any = None,
        replace: bool = True,
        p: Any = None,
        device: Device | str = cpu,
    ) -> torch.Tensor:
        """Generates a random sample from a given 1-D array or integer."""
        torch_device = get_torch_device(device)
        if isinstance(shape, int):
            shape = (shape,)
        if isinstance(a, int):
            a_tensor = torch.arange(a, device=torch_device)
        else:
            a_tensor = torch.as_tensor(a, device=torch_device)

        num_elements = a_tensor.size(0)
        num_samples = 1 if shape is None else torch.Size(shape).numel()

        if p is not None:
            p_tensor = torch.as_tensor(p, device=torch_device)
            indices = torch.multinomial(p_tensor, num_samples, replacement=replace)
        else:
            if replace:
                indices = torch.randint(
                    0, num_elements, (num_samples,), device=torch_device
                )
            else:
                indices = torch.randperm(num_elements, device=torch_device)[:num_samples]

        samples = a_tensor[indices]
        if shape is not None:
            samples = samples.reshape(shape)
        return samples

    @staticmethod
    def _permutation(x: Any, device: Device | str = cpu) -> torch.Tensor:
        """Randomly permute a sequence, or return a permuted range."""
        torch_device = get_torch_device(device)
        if isinstance(x, int):
            return torch.randperm(x, device=torch_device)

        x_tensor = torch.as_tensor(x, device=torch_device)
        return x_tensor[torch.randperm(x_tensor.size(0), device=torch_device)]

    @staticmethod
    def _exponential(
        shape: Any, scale: float = 1.0, dtype: Any = None, device: Device | str = cpu
    ) -> torch.Tensor:
        """Samples from an exponential distribution."""
        dtype = DTYPES.native(dtype)
        return torch.empty(
            shape, device=get_torch_device(device), dtype=dtype
        ).exponential_(1.0 / scale)

    @staticmethod
    def _multivariate_normal(
        mean: Any,
        cov: Any,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> torch.Tensor:
        """Samples from a multivariate normal distribution."""
        dtype = DTYPES.native(dtype)
        torch_device = get_torch_device(device)
        dtype = torch.float32 if dtype is None else dtype
        mean_t = torch.as_tensor(mean, device=torch_device, dtype=dtype)
        cov_t = torch.as_tensor(cov, device=torch_device, dtype=dtype)
        dist = torch.distributions.MultivariateNormal(mean_t, cov_t)
        if shape is None:
            return dist.sample()
        if isinstance(shape, int):
            shape = (shape,)
        return dist.sample(torch.Size(shape))

    @staticmethod
    def _shuffle(x: Any, axis: int = 0) -> torch.Tensor:
        """`x` with its entries along `axis` in random order."""
        indices = torch.randperm(x.size(axis), device=x.device)
        return x.index_select(axis, indices)

    @staticmethod
    def _binomial(
        n: int | Any,
        p: float | Any,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> torch.Tensor:
        """Samples from a binomial distribution."""
        dtype = DTYPES.native(dtype)
        torch_device = get_torch_device(device)
        n_t = torch.as_tensor(n, device=torch_device)
        p_t = torch.as_tensor(p, device=torch_device)
        dist = torch.distributions.Binomial(total_count=n_t, probs=p_t)
        res = dist.sample(torch.Size(shape) if shape is not None else ())
        return res.to(torch.int64 if dtype is None else dtype)

    @staticmethod
    def _poisson(
        lam: float | Any,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> torch.Tensor:
        """Samples from a Poisson distribution."""
        dtype = DTYPES.native(dtype)
        torch_device = get_torch_device(device)
        rate = torch.full(shape if shape is not None else (), lam, device=torch_device)
        res = torch.poisson(rate)
        return res.to(torch.int64 if dtype is None else dtype)

    @staticmethod
    def _gamma(
        shape_param: float | Any,
        scale: float | Any = 1.0,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> torch.Tensor:
        """Samples from a Gamma distribution."""
        dtype = DTYPES.native(dtype)
        torch_device = get_torch_device(device)
        dist = torch.distributions.Gamma(
            concentration=torch.as_tensor(shape_param, device=torch_device),
            rate=torch.as_tensor(1.0 / scale, device=torch_device),
        )
        res = dist.sample(torch.Size(shape) if shape is not None else ())
        if dtype is not None:
            res = res.to(dtype)
        return res

    @staticmethod
    def _beta(
        a: float | Any,
        b: float | Any,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> torch.Tensor:
        """Samples from a Beta distribution."""
        dtype = DTYPES.native(dtype)
        torch_device = get_torch_device(device)
        dist = torch.distributions.Beta(
            torch.as_tensor(a, device=torch_device),
            torch.as_tensor(b, device=torch_device),
        )
        res = dist.sample(torch.Size(shape) if shape is not None else ())
        if dtype is not None:
            res = res.to(dtype)
        return res

    @staticmethod
    def _lognormal(
        mean: float = 0.0,
        sigma: float = 1.0,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> torch.Tensor:
        """Samples from a log-normal distribution."""
        dtype = DTYPES.native(dtype)
        torch_device = get_torch_device(device)
        return torch.empty(
            shape if shape is not None else (), device=torch_device, dtype=dtype
        ).log_normal_(mean, sigma)

    @staticmethod
    def _gumbel(
        loc: float = 0.0,
        scale: float = 1.0,
        shape: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> torch.Tensor:
        """Samples from a Gumbel distribution."""
        dtype = DTYPES.native(dtype)
        torch_device = get_torch_device(device)
        dist = torch.distributions.Gumbel(
            torch.as_tensor(loc, device=torch_device),
            torch.as_tensor(scale, device=torch_device),
        )
        res = dist.sample(torch.Size(shape) if shape is not None else ())
        if dtype is not None:
            res = res.to(dtype)
        return res


def _tensor(words: np.ndarray) -> torch.Tensor:
    """A key of `HostKeys` as a tensor (int64 holds the bits of uint64)."""
    return torch.from_numpy(np.asarray(words, np.uint64).view(np.int64).copy())


def _words(key: torch.Tensor) -> np.ndarray:
    return key.detach().cpu().numpy().view(np.uint64)
