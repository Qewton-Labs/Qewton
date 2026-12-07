from typing import Any, Optional

import tensorflow as tf

from qewton.backends.random import RandomBackend
from qewton.backends.tensorflow.device import get_tf_device
from qewton.backends.tensorflow.dtypes import DTYPES, as_tensor
from qewton.config.devices import Device, cpu

with tf.device("/CPU:0"):
    #: The generator every draw takes its numbers from, as NumPy and torch
    #: keep one global generator; `set_seed` starts it anew.
    GENERATOR = tf.random.Generator.from_seed(0)


def _shape(shape: Any) -> tuple:
    if shape is None:
        return ()
    if isinstance(shape, (tuple, list, tf.TensorShape)):
        return tuple(int(s) for s in shape)
    return (int(shape),)


def _float(dtype: Any):
    native = DTYPES.native(dtype)
    return tf.float32 if native is None else native


def _int(dtype: Any):
    native = DTYPES.native(dtype)
    return tf.int64 if native is None else native


def _on(device: Device | str, value: tf.Tensor) -> tf.Tensor:
    """`value` (drawn where the generator lives) on `device`."""
    with tf.device(get_tf_device(device)):
        return tf.identity(value)


def _seed() -> tf.Tensor:
    """A seed for one of TensorFlow's stateless draws, from the generator."""
    return GENERATOR.make_seeds(1)[:, 0]


def _open(u: tf.Tensor) -> tf.Tensor:
    """Uniform numbers of [0, 1) moved into (0, 1), for logarithms."""
    return tf.maximum(u, tf.experimental.numpy.finfo(u.dtype.as_numpy_dtype).tiny)


def _parameter_shape(shape: Any, *parameters: Any) -> tuple:
    """`shape`, or the broadcast shape of the parameters where it is None."""
    if shape is not None:
        return _shape(shape)
    result = ()
    for p in parameters:
        result = tuple(tf.broadcast_static_shape(tf.TensorShape(result), tf.TensorShape(tf.shape(p).numpy())))
    return result


def _normal(shape: tuple, mean: float, std: float, dtype) -> tf.Tensor:
    """Normal numbers of `dtype`; complex ones, as in torch and JAX, with
    real and imaginary part each of half the variance."""
    if not dtype.is_complex:
        return GENERATOR.normal(shape, mean, std, dtype)
    part = dtype.real_dtype
    scale = std / 2**0.5
    return tf.complex(GENERATOR.normal(shape, 0.0, scale, part), GENERATOR.normal(shape, 0.0, scale, part)) \
        + as_tensor(mean, dtype)


class TensorflowRandomBackend(RandomBackend[tf.Tensor]):
    """Random numbers from one `tf.random.Generator` (Philox); draws that
    the generator has no method for take a seed from it for TensorFlow's
    stateless functions."""

    @staticmethod
    def set_seed(seed: int):
        GENERATOR.reset_from_seed(seed)

    @staticmethod
    def normal(shape: Any, mean: float = 0.0, std: float = 1.0, dtype: Any = None,
               device: Device | str = cpu) -> tf.Tensor:
        return _on(device, _normal(_shape(shape), mean, std, _float(dtype)))

    @staticmethod
    def standard_normal(shape: Any, dtype: Any = None, device: Device | str = cpu) -> tf.Tensor:
        return _on(device, _normal(_shape(shape), 0.0, 1.0, _float(dtype)))

    @staticmethod
    def uniform(shape: Any, low: float = 0.0, high: float = 1.0, dtype: Any = None,
                device: Device | str = cpu) -> tf.Tensor:
        return _on(device, GENERATOR.uniform(_shape(shape), low, high, _float(dtype)))

    @staticmethod
    def randint(low: int, high: Optional[int] = None, shape: Any = None, dtype: Any = None,
                device: Device | str = cpu) -> tf.Tensor:
        if high is None:
            low, high = 0, low
        return _on(device, GENERATOR.uniform(_shape(shape), low, high, _int(dtype)))

    @staticmethod
    def choice(a: Any, shape: Any = None, replace: bool = True, p: Any = None,
               device: Device | str = cpu) -> tf.Tensor:
        population = None if isinstance(a, int) else tf.convert_to_tensor(a)
        n = a if population is None else int(population.shape[0])
        shape = _shape(shape)
        count = 1
        for s in shape:
            count *= s
        if p is None and replace:
            index = GENERATOR.uniform((count,), 0, n, tf.int64)
        elif p is None:
            index = tf.argsort(GENERATOR.uniform((n,)))[:count]
        else:
            logits = tf.math.log(tf.cast(tf.convert_to_tensor(p), tf.float64))
            if replace:
                index = tf.random.stateless_categorical(logits[None], count, _seed(), tf.int64)[0]
            else:
                # the largest of the perturbed logits: weighted, without replacement
                gumbel = -tf.math.log(-tf.math.log(_open(GENERATOR.uniform((n,), dtype=tf.float64))))
                index = tf.math.top_k(logits + gumbel, count).indices
        index = tf.reshape(tf.cast(index, tf.int64), shape)
        return _on(device, index if population is None else tf.gather(population, index))

    @staticmethod
    def permutation(x: Any, device: Device | str = cpu) -> tf.Tensor:
        if isinstance(x, int):
            return _on(device, tf.cast(tf.argsort(GENERATOR.uniform((x,))), tf.int64))
        x = tf.convert_to_tensor(x)
        return _on(device, tf.gather(x, tf.argsort(GENERATOR.uniform((int(x.shape[0]),)))))

    @staticmethod
    def exponential(shape: Any, scale: float = 1.0, dtype: Any = None,
                    device: Device | str = cpu) -> tf.Tensor:
        dtype = _float(dtype)
        u = GENERATOR.uniform(_shape(shape), dtype=dtype)
        return _on(device, -scale * tf.math.log1p(-u))

    @staticmethod
    def multivariate_normal(mean: Any, cov: Any, shape: Any = None, dtype: Any = None,
                            device: Device | str = cpu) -> tf.Tensor:
        dtype = _float(dtype)
        mean = tf.cast(tf.convert_to_tensor(mean), dtype)
        cov = tf.cast(tf.convert_to_tensor(cov), dtype)
        z = GENERATOR.normal(_shape(shape) + tuple(mean.shape), dtype=dtype)
        return _on(device, mean + tf.linalg.matvec(tf.linalg.cholesky(cov), z))

    @staticmethod
    def shuffle(x: Any, axis: int = 0) -> tf.Tensor:
        order = tf.argsort(GENERATOR.uniform((int(x.shape[axis]),)))
        with tf.device(x.device):
            return tf.gather(x, order, axis=axis)

    @staticmethod
    def binomial(n: int | Any, p: float | Any, shape: Any = None, dtype: Any = None,
                 device: Device | str = cpu) -> tf.Tensor:
        shape = _parameter_shape(shape, n, p)
        counts = tf.broadcast_to(as_tensor(n, tf.float64), shape)
        probs = tf.broadcast_to(tf.cast(p, tf.float64), shape)
        samples = GENERATOR.binomial(shape, counts, probs, dtype=tf.int64)
        return _on(device, tf.cast(samples, _int(dtype)))

    @staticmethod
    def poisson(lam: float | Any, shape: Any = None, dtype: Any = None,
                device: Device | str = cpu) -> tf.Tensor:
        shape = _parameter_shape(shape, lam)
        lam = tf.broadcast_to(as_tensor(lam, tf.float64), shape)
        samples = tf.random.stateless_poisson(shape, _seed(), lam, tf.int64)
        return _on(device, tf.cast(samples, _int(dtype)))

    @staticmethod
    def gamma(shape_param: float | Any, scale: float | Any = 1.0, shape: Any = None,
              dtype: Any = None, device: Device | str = cpu) -> tf.Tensor:
        dtype = _float(dtype)
        shape = _parameter_shape(shape, shape_param, scale)
        alpha = tf.broadcast_to(as_tensor(shape_param, dtype), shape)
        samples = tf.random.stateless_gamma(shape, _seed(), alpha, dtype=dtype)
        return _on(device, as_tensor(scale, dtype) * samples)

    @staticmethod
    def beta(a: float | Any, b: float | Any, shape: Any = None, dtype: Any = None,
             device: Device | str = cpu) -> tf.Tensor:
        dtype = _float(dtype)
        shape = _parameter_shape(shape, a, b)
        x = tf.random.stateless_gamma(shape, _seed(), tf.broadcast_to(as_tensor(a, dtype), shape), dtype=dtype)
        y = tf.random.stateless_gamma(shape, _seed(), tf.broadcast_to(as_tensor(b, dtype), shape), dtype=dtype)
        return _on(device, x / (x + y))

    @staticmethod
    def lognormal(mean: float = 0.0, sigma: float = 1.0, shape: Any = None, dtype: Any = None,
                  device: Device | str = cpu) -> tf.Tensor:
        return _on(device, tf.exp(GENERATOR.normal(_shape(shape), mean, sigma, _float(dtype))))

    @staticmethod
    def gumbel(loc: float = 0.0, scale: float = 1.0, shape: Any = None, dtype: Any = None,
               device: Device | str = cpu) -> tf.Tensor:
        u = _open(GENERATOR.uniform(_shape(shape), dtype=_float(dtype)))
        return _on(device, loc - scale * tf.math.log(-tf.math.log(u)))
