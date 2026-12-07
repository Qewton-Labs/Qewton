"""Random numbers equal in every backend (portable mode, PLAN D11)."""

from __future__ import annotations

import contextlib
import math
from typing import Any

import numpy as np

from qewton.config import dtypes as qd
from qewton.config.devices import Device, cpu

#: 32 bits, the words Threefry computes with (held in int64 values).
_WORD = 0xFFFFFFFF
#: The rotations of Threefry-2x32, for even and odd groups of four rounds.
_ROTATIONS = ((13, 15, 26, 6), (17, 29, 16, 24))


class PortableRandom:
    """The generator of portable mode: every backend draws the same numbers
    for the same seed or key.

    Bits come from Threefry-2x32 (20 rounds, the generator of JAX), computed
    with the integer operations of the backend's `math` on 32-bit words in
    int64 values; keys are pairs of such words. Uniform numbers are formed
    from the bits exactly; the other distributions transform them in
    float64 (Box–Muller, logarithms), rounded to the dtype asked for, so
    they agree up to the last bits of float64. Draws need the same seeds,
    keys and order in every backend; they are slower than the backend's own
    generator (the reason portable mode is not the default).

    Not available: binomial, Poisson, gamma and beta numbers (their
    samplers reject and draw again; raises ValueError).

    Args:
        backend: The ComputingBackend whose values it draws.
        seed: The seed of the global key.
    """

    def __init__(self, backend: type, seed: int) -> None:
        self.backend = backend
        self._global = self.key(seed)
        self._keyed: list[Any] = []

    # region keys

    def set_seed(self, seed: int) -> None:
        self._global = self.key(seed)

    def key(self, seed: int | None = None) -> Any:
        """The key of `seed`, its high and low 32 bits; None: the next key."""
        if seed is None:
            return self._next_key()
        seed = int(seed)
        return self._words([(seed >> 32) & _WORD, seed & _WORD])

    def split(self, key: Any, n: int = 2) -> tuple:
        first, second = self._threefry(key, self._counter(n, key), self._zeros(n, key))
        keys = self.backend.math.stack([first, second], axis=-1)
        return tuple(keys[i] for i in range(n))

    def fold_in(self, key: Any, data: int) -> Any:
        first, second = self._threefry(key, self._zeros(1, key), self._words([int(data) & _WORD], key))
        return self.backend.math.concatenate([first, second])

    @contextlib.contextmanager
    def keyed(self, key: Any):
        self._keyed.append(key)
        try:
            yield
        finally:
            self._keyed.pop()

    def _next_key(self) -> Any:
        """A key split from the innermost `keyed` key, else from the global."""
        if self._keyed:
            self._keyed[-1], key = self.split(self._keyed[-1])
        else:
            self._global, key = self.split(self._global)
        return key

    # endregion
    # region draws

    def uniform(self, shape: Any, low: float = 0.0, high: float = 1.0, dtype: Any = None,
                device: Device | str = cpu) -> Any:
        with self.backend.on(device):
            return self._cast(low + (high - low) * self._uniform(_count(shape), device), shape, dtype)

    def normal(self, shape: Any, mean: float = 0.0, std: float = 1.0, dtype: Any = None,
               device: Device | str = cpu) -> Any:
        with self.backend.on(device):
            dtype = qd.Float32 if dtype is None else dtype
            if dtype in (qd.Complex64, qd.Complex128):
                # real and imaginary part each with half the variance (torch, JAX)
                parts = self._normal(2 * _count(shape), device) * (std / math.sqrt(2.0))
                n = _count(shape)
                real = self.backend.cast_dtype(parts[:n], dtype)
                imaginary = self.backend.cast_dtype(parts[n:], dtype)
                return self.backend.math.reshape(real + imaginary * 1j + mean, _shape(shape))
            return self._cast(mean + std * self._normal(_count(shape), device), shape, dtype)

    def standard_normal(self, shape: Any, dtype: Any = None, device: Device | str = cpu) -> Any:
        with self.backend.on(device):
            return self.normal(shape, 0.0, 1.0, dtype, device)

    def randint(self, low: int, high: int | None = None, shape: Any = None, dtype: Any = None,
                device: Device | str = cpu) -> Any:
        with self.backend.on(device):
            if high is None:
                low, high = 0, low
            values = low + self._below(high - low, _count(shape), device)
            return self.backend.cast_dtype(self.backend.math.reshape(values, _shape(shape)),
                                           qd.Int64 if dtype is None else dtype)

    def permutation(self, x: Any, device: Device | str = cpu) -> Any:
        with self.backend.on(device):
            if isinstance(x, int):
                return self._order(x, device)
            values = x if self._is_value(x) else self.backend.build_tensor(np.asarray(x), _dtype_of(x), device)
            return self.backend.math.take(values, self._order(int(values.shape[0]), device), axis=0)

    def shuffle(self, x: Any, axis: int = 0) -> Any:
        with self.backend.on(self.backend.device_of(x)):
            order = self._order(int(x.shape[axis]), self.backend.device_of(x))
            return self.backend.math.take(x, order, axis=axis)

    def choice(self, a: Any, shape: Any = None, replace: bool = True, p: Any = None,
               device: Device | str = cpu) -> Any:
        with self.backend.on(device):
            math_ = self.backend.math
            population = None if isinstance(a, int) else (
                a if self._is_value(a) else self.backend.build_tensor(np.asarray(a), _dtype_of(a), device))
            n = a if population is None else int(population.shape[0])
            count = 1 if shape is None else _count(shape)
            if p is None and replace:
                index = self._below(n, count, device)
            elif p is None:
                index = self._order(n, device)[:count]
            else:
                weights = self.backend.build_tensor(np.asarray(self._numpy(p), np.float64), qd.Float64, device)
                if replace:
                    cdf = math_.cumsum(weights)
                    u = self._uniform(count, device) * cdf[-1]
                    index = math_.minimum(math_.searchsorted(cdf, u, side="right"), n - 1)
                else:
                    # the largest weighted Gumbel scores: weighted, without replacement
                    scores = math_.log(weights) - math_.log(-math_.log(self._open_uniform(n, device)))
                    index = math_.argsort(-scores)[:count]
            index = math_.reshape(self.backend.cast_dtype(index, qd.Int64), () if shape is None else _shape(shape))
            return index if population is None else math_.take(population, index, axis=0)

    def exponential(self, shape: Any, scale: float = 1.0, dtype: Any = None,
                    device: Device | str = cpu) -> Any:
        with self.backend.on(device):
            return self._cast(-scale * self.backend.math.log(self._open_uniform(_count(shape), device)), shape, dtype)

    def lognormal(self, mean: float = 0.0, sigma: float = 1.0, shape: Any = None, dtype: Any = None,
                  device: Device | str = cpu) -> Any:
        with self.backend.on(device):
            return self._cast(self.backend.math.exp(mean + sigma * self._normal(_count(shape), device)), shape, dtype)

    def gumbel(self, loc: float = 0.0, scale: float = 1.0, shape: Any = None, dtype: Any = None,
               device: Device | str = cpu) -> Any:
        with self.backend.on(device):
            log = self.backend.math.log
            return self._cast(loc - scale * log(-log(self._open_uniform(_count(shape), device))), shape, dtype)

    def multivariate_normal(self, mean: Any, cov: Any, shape: Any = None, dtype: Any = None,
                            device: Device | str = cpu) -> Any:
        """The factor of `cov` is computed on the host (NumPy)."""
        with self.backend.on(device):
            mean = np.asarray(self._numpy(mean), np.float64)
            factor = np.linalg.cholesky(np.asarray(self._numpy(cov), np.float64))
            sample_shape = _shape(shape) + mean.shape
            z = self.backend.math.reshape(self._normal(_count(sample_shape), device), sample_shape)
            to = lambda array: self.backend.build_tensor(array, qd.Float64, device)  # noqa: E731
            values = to(mean) + self.backend.math.einsum("...j,ij->...i", z, to(factor))
            return self.backend.cast_dtype(values, qd.Float32 if dtype is None else dtype)

    def binomial(self, *args, **kwargs):
        raise ValueError(_REJECTION.format("binomial"))

    def poisson(self, *args, **kwargs):
        raise ValueError(_REJECTION.format("Poisson"))

    def gamma(self, *args, **kwargs):
        raise ValueError(_REJECTION.format("gamma"))

    def beta(self, *args, **kwargs):
        raise ValueError(_REJECTION.format("beta"))

    # endregion
    # region bits

    def _bits(self, count: int, device: Device | str) -> tuple[Any, Any]:
        """Two words of random bits per number, from the next key."""
        key = self._next_key()
        counter = self.backend.math.arange(count, dtype=qd.Int64, device=device)
        return self._threefry(key, counter, counter * 0)

    def _threefry(self, key: Any, x0: Any, x1: Any) -> tuple[Any, Any]:
        """Threefry-2x32 of the counters (x0, x1) under `key`."""
        math_ = self.backend.math
        key = self.backend.move_to_same_device(key, x0)
        k0, k1 = key[0], key[1]
        schedule = (k0, k1, math_.bitwise_xor(math_.bitwise_xor(k0, k1), 0x1BD11BDA))

        def add(a, b):
            return math_.bitwise_and(a + b, _WORD)

        def rotate(v, r):
            return math_.bitwise_or(math_.bitwise_and(math_.left_shift(v, r), _WORD), math_.right_shift(v, 32 - r))

        x0, x1 = add(x0, schedule[0]), add(x1, schedule[1])
        for group in range(5):
            for r in _ROTATIONS[group % 2]:
                x0 = add(x0, x1)
                x1 = math_.bitwise_xor(rotate(x1, r), x0)
            x0 = add(x0, schedule[(group + 1) % 3])
            x1 = add(x1, schedule[(group + 2) % 3] + group + 1)
        return x0, x1

    def _uniform(self, count: int, device: Device | str) -> Any:
        """Uniform float64 numbers of [0, 1): 53 random bits each, exact."""
        high, low = self._bits(count, device)
        math_ = self.backend.math
        mantissa = math_.bitwise_or(math_.left_shift(high, 21), math_.right_shift(low, 11))
        return self.backend.cast_dtype(mantissa, qd.Float64) * 2.0**-53

    def _open_uniform(self, count: int, device: Device | str) -> Any:
        """Uniform float64 numbers of (0, 1), for logarithms."""
        return self._uniform(count, device) + 2.0**-54

    def _normal(self, count: int, device: Device | str) -> Any:
        """Standard normal float64 numbers (Box–Muller)."""
        u = self._open_uniform(2 * count, device)
        math_ = self.backend.math
        return math_.sqrt(-2.0 * math_.log(u[:count])) * math_.cos(2.0 * math.pi * u[count:])

    def _below(self, n: int, count: int, device: Device | str) -> Any:
        """Integers of [0, n) (int64), n at most 2³¹: the high bits of a
        word times n."""
        if n > 2**31:
            raise ValueError(f"Portable mode draws integers from ranges up to 2**31, not {n}.")
        word, _ = self._bits(count, device)
        return self.backend.math.right_shift(word * n, 32)

    def _order(self, n: int, device: Device | str) -> Any:
        """A random order of n numbers: the order of distinct random keys."""
        word, _ = self._bits(n, device)
        keys = word * n + self.backend.math.arange(n, dtype=qd.Int64, device=device)
        return self.backend.cast_dtype(self.backend.math.argsort(keys), qd.Int64)

    # endregion

    def _cast(self, values: Any, shape: Any, dtype: Any) -> Any:
        values = self.backend.math.reshape(values, _shape(shape))
        return self.backend.cast_dtype(values, qd.Float32 if dtype is None else dtype)

    def _words(self, words: list[int], like: Any = None) -> Any:
        device = cpu if like is None else self.backend.device_of(like)
        return self.backend.build_tensor(np.asarray(words, np.int64), qd.Int64, device)

    def _counter(self, n: int, like: Any) -> Any:
        return self.backend.math.arange(n, dtype=qd.Int64, device=self.backend.device_of(like))

    def _zeros(self, n: int, like: Any) -> Any:
        return self.backend.math.zeros((n,), dtype=qd.Int64, device=self.backend.device_of(like))

    def _is_value(self, x: Any) -> bool:
        return isinstance(x, self.backend.default_dtype) if isinstance(self.backend.default_dtype, type) else False

    def _numpy(self, x: Any) -> Any:
        return self.backend.to_numpy(x) if self._is_value(x) else x


_REJECTION = "Portable mode draws no {} numbers (their samplers reject and draw again); use the backend's generator."


def _shape(shape: Any) -> tuple:
    if shape is None:
        return ()
    if isinstance(shape, int):
        return (shape,)
    return tuple(int(n) for n in shape)


def _count(shape: Any) -> int:
    return math.prod(_shape(shape))


def _dtype_of(x: Any) -> Any:
    """The Qewton dtype of a population given as a list or array."""
    kind = np.asarray(x).dtype
    if np.issubdtype(kind, np.integer):
        return qd.Int64
    if kind == np.bool_:
        return qd.Bool
    return qd.Float64 if kind == np.float64 else qd.Float32
