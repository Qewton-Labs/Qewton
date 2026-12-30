import contextlib
import math
from typing import Any, Optional

import tensorflow as tf

from qewton.backends.random import RandomBackend, shape_of
from qewton.backends.tensorflow.device import get_tf_device
from qewton.backends.tensorflow.dtypes import DTYPES, as_tensor
from qewton.config.devices import Device, cpu

#: The generator every draw takes its numbers from, as NumPy and torch
#: keep one global generator; `set_seed` starts it anew. Made at the first
#: draw: a variable starts TensorFlow, which then takes no configuration
#: (e.g. `set_cpu_threads`) anymore.
_GENERATOR: tf.random.Generator | None = None


def generator() -> tf.random.Generator:
    """The global generator, made on the CPU (outside any function being
    traced) at the first call."""
    global _GENERATOR
    if _GENERATOR is None:
        with tf.init_scope(), tf.device("/CPU:0"):
            _GENERATOR = tf.random.Generator.from_seed(0)
    return _GENERATOR


def _drawing_on(device: Device | str):
    """The context a draw onto `device` runs in: there, as TensorFlow
    would draw on its first GPU otherwise. Normal numbers of the CPU and of
    a GPU differ in their last bits."""
    return tf.device(get_tf_device(device))


#: The keys of the `keyed` contexts entered, innermost last; each draw
#: inside takes a seed split from the innermost one. Keys are derived on
#: the device they are on (outside compiled functions the CPU, where TF's
#: stateless draws read their seed also on a GPU): a key copied between
#: the host and a GPU waits until the GPU has run everything queued.
_KEYS: list[tf.Tensor] = []


def _seed() -> tf.Tensor:
    """The seed of one stateless draw: split from the key of the innermost
    `keyed` context, else from the global generator."""
    if not _KEYS:
        with tf.device("/CPU:0"):  # where the generator and the stateless draws read seeds
            return generator().make_seeds(1)[:, 0]
    with tf.device(_KEYS[-1].device):
        _KEYS[-1], seed = tf.unstack(tf.random.experimental.stateless_split(_KEYS[-1], 2))
    return seed


def _open(u: tf.Tensor) -> tf.Tensor:
    """Uniform numbers of [0, 1) moved into (0, 1), for logarithms."""
    return tf.maximum(u, tf.experimental.numpy.finfo(u.dtype.as_numpy_dtype).tiny)


def _parameter_shape(shape: Any, *parameters: Any) -> tuple:
    """`shape`, or the broadcast shape of the parameters where it is None."""
    if shape is not None:
        return shape_of(shape)
    result = ()
    for p in parameters:
        result = tuple(tf.broadcast_static_shape(tf.TensorShape(result), tf.TensorShape(tf.shape(p).numpy())))
    return result


def _normal(shape: tuple, mean: float, std: float, dtype) -> tf.Tensor:
    """Normal numbers of `dtype`; complex ones, as in torch and JAX, with
    real and imaginary part each of half the variance."""
    if not dtype.is_complex:
        return tf.random.stateless_normal(shape, _seed(), mean, std, dtype)
    part = dtype.real_dtype
    scale = std / 2**0.5
    return tf.complex(tf.random.stateless_normal(shape, _seed(), 0.0, scale, part),
                      tf.random.stateless_normal(shape, _seed(), 0.0, scale, part)) \
        + as_tensor(mean, dtype)


class _StepNumbers:
    """The step numbers passed into compiled steps (`fold_data`), counted
    on the device: a number one above a recent one is computed there from
    it. A number from the host (a constant, or a copy of one to the GPU)
    waits until the GPU has run everything queued, so the host could not
    run ahead of the device. The last `KEPT` numbers are kept, so trainings
    that alternate count on too."""

    #: A few alternating trainings (e.g. trials of a tuning); not measured.
    #: Beyond, a number is a constant again: slower, never wrong. Each kept
    #: number is one int64 on the device.
    KEPT = 8

    def __init__(self) -> None:
        #: number -> (its value, the value 1 on the same device)
        self._recent: dict[int, tuple[tf.Tensor, tf.Tensor]] = {}

    def of(self, n: int) -> tf.Tensor:
        if n not in self._recent:
            before = self._recent.get(n - 1)
            if before is not None:
                self._recent[n] = (before[0] + before[1], before[1])
            else:
                self._recent[n] = (tf.constant(n, tf.int64), tf.constant(1, tf.int64))
            if len(self._recent) > self.KEPT:
                del self._recent[next(iter(self._recent))]
        return self._recent[n][0]


_STEP_NUMBERS = _StepNumbers()


class TensorflowRandomBackend(RandomBackend[tf.Tensor]):
    """Random numbers from TensorFlow's stateless draws, seeded from one
    `tf.random.Generator` (Philox) or, inside `keyed`, from the key."""

    @staticmethod
    def _set_seed(seed: int):
        generator().reset_from_seed(seed)

    @staticmethod
    def _key(seed: int | None = None) -> tf.Tensor:
        """Keys are seeds of the stateless draws: two int64 numbers."""
        if seed is None:
            return _seed()
        with tf.device("/CPU:0"):
            return tf.random.experimental.stateless_fold_in(tf.constant([0, 0], tf.int64), seed)

    @staticmethod
    def _split(key: tf.Tensor, n: int = 2) -> tuple:
        with tf.device(key.device):
            return tuple(tf.unstack(tf.random.experimental.stateless_split(key, n)))

    @staticmethod
    def _fold_in(key: tf.Tensor, data: int) -> tf.Tensor:
        with tf.device(key.device):
            return tf.random.experimental.stateless_fold_in(key, data)

    @staticmethod
    def fold_data(n: int):
        return _STEP_NUMBERS.of(n)

    @staticmethod
    @contextlib.contextmanager
    def _keyed(key: tf.Tensor):
        _KEYS.append(key)
        try:
            yield
        finally:
            _KEYS.pop()

    @staticmethod
    def _normal(shape: Any, mean: float = 0.0, std: float = 1.0, dtype: Any = None,
               device: Device | str = cpu) -> tf.Tensor:
        with _drawing_on(device):
            return _normal(shape_of(shape), mean, std, DTYPES.native(dtype, tf.float32))

    @staticmethod
    def _uniform(shape: Any, low: float = 0.0, high: float = 1.0, dtype: Any = None,
                device: Device | str = cpu) -> tf.Tensor:
        with _drawing_on(device):
            return tf.random.stateless_uniform(shape_of(shape), _seed(), low, high, DTYPES.native(dtype, tf.float32))

    @staticmethod
    def _randint(low: int, high: Optional[int] = None, shape: Any = None, dtype: Any = None,
                device: Device | str = cpu) -> tf.Tensor:
        with _drawing_on(device):
            if high is None:
                low, high = 0, low
            return tf.random.stateless_uniform(shape_of(shape), _seed(), low, high, DTYPES.native(dtype, tf.int64))

    @staticmethod
    def _choice(a: Any, shape: Any = None, replace: bool = True, p: Any = None,
               device: Device | str = cpu) -> tf.Tensor:
        with _drawing_on(device):
            population = None if isinstance(a, int) else tf.convert_to_tensor(a)
            n = a if population is None else int(population.shape[0])
            shape = shape_of(shape)
            count = math.prod(shape)
            if p is None and replace:
                index = tf.random.stateless_uniform((count,), _seed(), 0, n, tf.int64)
            elif p is None:
                index = tf.argsort(tf.random.stateless_uniform((n,), _seed()))[:count]
            else:
                logits = tf.math.log(tf.cast(tf.convert_to_tensor(p), tf.float64))
                if replace:
                    index = tf.random.stateless_categorical(logits[None], count, _seed(), tf.int64)[0]
                else:
                    # the largest of the perturbed logits: weighted, without replacement
                    gumbel = -tf.math.log(-tf.math.log(_open(tf.random.stateless_uniform((n,), _seed(), dtype=tf.float64))))
                    index = tf.math.top_k(logits + gumbel, count).indices
            index = tf.reshape(tf.cast(index, tf.int64), shape)
            return index if population is None else tf.gather(population, index)

    @staticmethod
    def _permutation(x: Any, device: Device | str = cpu) -> tf.Tensor:
        with _drawing_on(device):
            if isinstance(x, int):
                return tf.cast(tf.argsort(tf.random.stateless_uniform((x,), _seed())), tf.int64)
            x = tf.convert_to_tensor(x)
            return tf.gather(x, tf.argsort(tf.random.stateless_uniform((int(x.shape[0]),), _seed())))

    @staticmethod
    def _exponential(shape: Any, scale: float = 1.0, dtype: Any = None,
                    device: Device | str = cpu) -> tf.Tensor:
        with _drawing_on(device):
            dtype = DTYPES.native(dtype, tf.float32)
            u = tf.random.stateless_uniform(shape_of(shape), _seed(), dtype=dtype)
            return -scale * tf.math.log1p(-u)

    @staticmethod
    def _multivariate_normal(mean: Any, cov: Any, shape: Any = None, dtype: Any = None,
                            device: Device | str = cpu) -> tf.Tensor:
        with _drawing_on(device):
            dtype = DTYPES.native(dtype, tf.float32)
            mean = tf.cast(tf.convert_to_tensor(mean), dtype)
            cov = tf.cast(tf.convert_to_tensor(cov), dtype)
            z = tf.random.stateless_normal(shape_of(shape) + tuple(mean.shape), _seed(), dtype=dtype)
            return mean + tf.linalg.matvec(tf.linalg.cholesky(cov), z)

    @staticmethod
    def _shuffle(x: Any, axis: int = 0) -> tf.Tensor:
        order = tf.argsort(tf.random.stateless_uniform((int(x.shape[axis]),), _seed()))
        with tf.device(x.device):
            return tf.gather(x, order, axis=axis)

    @staticmethod
    def _binomial(n: int | Any, p: float | Any, shape: Any = None, dtype: Any = None,
                 device: Device | str = cpu) -> tf.Tensor:
        with _drawing_on(device):
            shape = _parameter_shape(shape, n, p)
            counts = tf.broadcast_to(as_tensor(n, tf.float64), shape)
            probs = tf.broadcast_to(tf.cast(p, tf.float64), shape)
            samples = tf.random.stateless_binomial(shape, _seed(), counts, probs, output_dtype=tf.int64)
            # drawn on the CPU (TensorFlow has no GPU kernel for it): copied there
            return tf.identity(tf.cast(samples, DTYPES.native(dtype, tf.int64)))

    @staticmethod
    def _poisson(lam: float | Any, shape: Any = None, dtype: Any = None,
                device: Device | str = cpu) -> tf.Tensor:
        with _drawing_on(device):
            shape = _parameter_shape(shape, lam)
            lam = tf.broadcast_to(as_tensor(lam, tf.float64), shape)
            samples = tf.random.stateless_poisson(shape, _seed(), lam, tf.int64)
            # drawn on the CPU (TensorFlow has no GPU kernel for it): copied there
            return tf.identity(tf.cast(samples, DTYPES.native(dtype, tf.int64)))

    @staticmethod
    def _gamma(shape_param: float | Any, scale: float | Any = 1.0, shape: Any = None,
              dtype: Any = None, device: Device | str = cpu) -> tf.Tensor:
        with _drawing_on(device):
            dtype = DTYPES.native(dtype, tf.float32)
            shape = _parameter_shape(shape, shape_param, scale)
            alpha = tf.broadcast_to(as_tensor(shape_param, dtype), shape)
            samples = tf.random.stateless_gamma(shape, _seed(), alpha, dtype=dtype)
            return as_tensor(scale, dtype) * samples

    @staticmethod
    def _beta(a: float | Any, b: float | Any, shape: Any = None, dtype: Any = None,
             device: Device | str = cpu) -> tf.Tensor:
        with _drawing_on(device):
            dtype = DTYPES.native(dtype, tf.float32)
            shape = _parameter_shape(shape, a, b)
            x = tf.random.stateless_gamma(shape, _seed(), tf.broadcast_to(as_tensor(a, dtype), shape), dtype=dtype)
            y = tf.random.stateless_gamma(shape, _seed(), tf.broadcast_to(as_tensor(b, dtype), shape), dtype=dtype)
            return x / (x + y)

    @staticmethod
    def _lognormal(mean: float = 0.0, sigma: float = 1.0, shape: Any = None, dtype: Any = None,
                  device: Device | str = cpu) -> tf.Tensor:
        with _drawing_on(device):
            return tf.exp(tf.random.stateless_normal(shape_of(shape), _seed(), mean, sigma, DTYPES.native(dtype, tf.float32)))

    @staticmethod
    def _gumbel(loc: float = 0.0, scale: float = 1.0, shape: Any = None, dtype: Any = None,
               device: Device | str = cpu) -> tf.Tensor:
        with _drawing_on(device):
            u = _open(tf.random.stateless_uniform(shape_of(shape), _seed(), dtype=DTYPES.native(dtype, tf.float32)))
            return loc - scale * tf.math.log(-tf.math.log(u))
