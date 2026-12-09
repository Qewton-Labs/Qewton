import math
from typing import Any, Literal

import numpy as np
import tensorflow as tf

from qewton.backends.nn import NNBackend
from qewton.backends.tensorflow.dtypes import as_tensor


def _tuple(value: Any, n: int) -> tuple:
    return tuple(value) if isinstance(value, (tuple, list)) else (value,) * n


def _last(x: tf.Tensor) -> tf.Tensor:
    """Channels first (torch's layout) to channels last (TensorFlow's)."""
    return tf.transpose(x, [0, *range(2, x.ndim), 1])


def _first(x: tf.Tensor) -> tf.Tensor:
    """Channels last to channels first."""
    return tf.transpose(x, [0, x.ndim - 1, *range(1, x.ndim - 1)])


def _every(x: tf.Tensor, stride: tuple) -> tf.Tensor:
    """Every `stride`-th entry along the spatial axes (channels last)."""
    return x[(slice(None), *(slice(None, None, s) for s in stride), slice(None))]


def _conv(x, weight, bias, stride, padding, dilation, groups, n: int):
    """A convolution in torch's layout: x (batch, in, *space), weight
    (out, in / groups, *kernel)."""
    stride, dilation = _tuple(stride, n), _tuple(dilation, n)
    if groups == 1 and all(k == 1 for k in weight.shape[2:]) and not any(_tuple(padding, n)):
        # kernel 1: a matrix product over the channels (under XLA several
        # times faster than its convolution, SPEC findings W17e)
        x = x[(slice(None), slice(None), *(slice(None, None, s) for s in stride))]
        out = tf.einsum("bi...,oi->bo...", x, tf.reshape(weight, weight.shape[:2]))
        if bias is not None:
            out = out + tf.reshape(bias, [-1] + [1] * n)
        return out
    pads = [[0, 0]] + [[p, p] for p in _tuple(padding, n)] + [[0, 0]]
    inputs = tf.pad(_last(x), pads)
    # TensorFlow's filters: (*kernel, in / groups, out)
    filters = tf.transpose(weight, [*range(2, weight.ndim), 1, 0])
    # strides and dilations together are not supported: stride 1, then every s-th
    both = any(d > 1 for d in dilation) and any(s > 1 for s in stride)

    def one(inputs, filters):
        out = tf.nn.convolution(inputs, filters, 1 if both else stride, "VALID", dilations=dilation)
        return _every(out, stride) if both else out

    if groups == 1:
        out = one(inputs, filters)
    else:
        inputs_of = tf.split(inputs, groups, axis=-1)
        filters_of = tf.split(filters, groups, axis=-1)
        out = tf.concat([one(i, f) for i, f in zip(inputs_of, filters_of)], axis=-1)
    if bias is not None:
        out = out + bias
    return _first(out)


def _pool_padding(sizes, kernel, stride, padding, dilation, ceil_mode):
    """The (low, high) padding per spatial axis, with torch's ceil mode: one
    more window if it starts inside the input or the left padding."""
    pads = []
    for size, k, s, p, d in zip(sizes, kernel, stride, padding, dilation):
        span = d * (k - 1) + 1
        windows = (size + 2 * p - span) / s + 1
        count = math.ceil(windows) if ceil_mode else math.floor(windows)
        if ceil_mode and (count - 1) * s >= size + p:
            count -= 1
        high = (count - 1) * s + span - size - p
        pads.append((p, max(high, 0)))
    return pads


def _pool(x, kind, kernel, stride, dilation):
    """Windows of `kind` ("MAX" or "AVG") over x (channels last, padded)."""
    if x.dtype == tf.float64 and len(kernel) == 3:
        # TensorFlow's 3D pooling has no float64 kernel
        return _strided_pool(x, kind, kernel, stride, dilation)
    both = any(d > 1 for d in dilation) and any(s > 1 for s in stride)
    out = tf.nn.pool(x, kernel, kind, 1 if both else stride, "VALID", dilations=dilation)
    return _every(out, stride) if both else out


def _strided_pool(x, kind, kernel, stride, dilation):
    """Windows of `kind` over x (channels last, padded) as a reduction over
    one strided slice per kernel offset."""
    sizes = x.shape[1:-1]
    counts = [(size - d * (k - 1) - 1) // s + 1 for size, k, s, d in zip(sizes, kernel, stride, dilation)]
    result = None
    for offset in np.ndindex(*kernel):
        index = tuple(slice(o * d, o * d + (c - 1) * s + 1, s) for o, d, c, s in zip(offset, dilation, counts, stride))
        window = x[(slice(None), *index, slice(None))]
        result = window if result is None else (tf.maximum(result, window) if kind == "MAX" else result + window)
    return result if kind == "MAX" else result / math.prod(kernel)


def _max_pool(x, kernel_size, stride, padding, dilation, ceil_mode, n: int):
    kernel = _tuple(kernel_size, n)
    stride = kernel if stride is None else _tuple(stride, n)
    dilation = _tuple(dilation, n)
    pads = _pool_padding(x.shape[2:], kernel, stride, _tuple(padding, n), dilation, ceil_mode)
    lowest = -math.inf if x.dtype.is_floating else x.dtype.min
    padded = tf.pad(_last(x), [[0, 0], *pads, [0, 0]], constant_values=lowest)
    return _first(_pool(padded, "MAX", kernel, stride, dilation))


def _avg_pool(x, kernel_size, stride, padding, ceil_mode, count_include_pad, n: int):
    kernel = _tuple(kernel_size, n)
    stride = kernel if not stride else _tuple(stride, n)
    padding = _tuple(padding, n)
    ones = (1,) * n
    pads = _pool_padding(x.shape[2:], kernel, stride, padding, ones, ceil_mode)
    size = math.prod(kernel)
    sums = _pool(tf.pad(_last(x), [[0, 0], *pads, [0, 0]]), "AVG", kernel, stride, ones) * size
    # torch divides by the window inside the input and its explicit
    # padding (or inside the input only), never by the ceil mode's extra
    inside = tf.ones((1, *x.shape[2:], 1), x.dtype)
    counted = tf.pad(inside, [[0, 0], *[[p, p] for p in padding], [0, 0]],
                     constant_values=1 if count_include_pad else 0)
    extra = [[0, 0]] + [[0, high - low] for low, high in pads] + [[0, 0]]
    counts = _pool(tf.pad(counted, extra), "AVG", kernel, stride, ones) * size
    return _first(sums / counts)


def _batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps):
    """Batch normalization over all axes but the features (axis 1), with the
    running statistics after it (as torch: updated in training by
    `momentum`, with the unbiased variance)."""
    axes = [0, *range(2, x.ndim)]
    shape = (1, -1) + (1,) * (x.ndim - 2)
    if training:
        mean, var = tf.nn.moments(x, axes)
        if running_mean is not None:
            count = x.shape.num_elements() // x.shape[1]
            unbiased = tf.stop_gradient(var * (count / max(count - 1, 1)))
            running_mean = (1 - momentum) * running_mean + momentum * tf.stop_gradient(mean)
            running_var = (1 - momentum) * running_var + momentum * unbiased
    else:
        mean, var = running_mean, running_var
    out = (x - tf.reshape(mean, shape)) / tf.sqrt(tf.reshape(var, shape) + eps)
    if weight is not None:
        out = out * tf.reshape(weight, shape)
    if bias is not None:
        out = out + tf.reshape(bias, shape)
    return out, running_mean, running_var


def _source(new: int, old: int, align_corners: bool) -> tf.Tensor:
    """torch's source position of every output index along an axis."""
    index = tf.range(new, dtype=tf.float64)
    if align_corners:
        return index * ((old - 1) / (new - 1) if new > 1 else 0.0)
    return tf.maximum((index + 0.5) * (old / new) - 0.5, 0.0)


def _linear(x, size, align_corners):
    """Linear interpolation along every spatial axis, as torch."""
    out = x
    for axis, (old, new) in enumerate(zip(x.shape[2:], size), start=2):
        position = _source(new, old, align_corners)
        low = tf.minimum(tf.cast(tf.floor(position), tf.int32), old - 1)
        high = tf.minimum(low + 1, old - 1)
        weight = tf.reshape(tf.cast(position - tf.cast(low, tf.float64), x.dtype), (-1,) + (1,) * (x.ndim - 1 - axis))
        out = tf.gather(out, low, axis=axis) * (1 - weight) + tf.gather(out, high, axis=axis) * weight
    return out


def _cubic(x, size, align_corners):
    """Cubic convolution (a = -0.75) along every spatial axis with indices
    clamped to the input, as torch's bicubic."""
    a = -0.75
    out = x
    for axis, (old, new) in enumerate(zip(x.shape[2:], size), start=2):
        index = tf.range(new, dtype=tf.float64)
        position = index * ((old - 1) / (new - 1) if new > 1 else 0.0) if align_corners \
            else (index + 0.5) * (old / new) - 0.5
        base = tf.floor(position)
        t = position - base
        weights = [
            ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a,
            ((a + 2) * t - (a + 3)) * t * t + 1,
            ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1,
            ((a * (2 - t) - 5 * a) * (2 - t) + 8 * a) * (2 - t) - 4 * a,
        ]
        shape = (-1,) + (1,) * (x.ndim - 1 - axis)
        total = 0
        for offset, weight in zip((-1, 0, 1, 2), weights):
            source = tf.clip_by_value(tf.cast(base, tf.int32) + offset, 0, old - 1)
            total = total + tf.gather(out, source, axis=axis) * tf.reshape(tf.cast(weight, x.dtype), shape)
        out = total
    return out


class TensorflowNNBackend(NNBackend[tf.Tensor]):
    """Neural network operations of TensorFlow in torch's layout (channels
    first); convolutions and pooling run channels last, as TensorFlow does
    on every device."""

    relu = tf.nn.relu
    sigmoid = tf.sigmoid
    tanh = tf.tanh

    @staticmethod
    def gelu(x: Any, /) -> tf.Tensor:
        # exact, with the constant in the dtype of x
        return 0.5 * x * (1 + tf.math.erf(x / as_tensor(math.sqrt(2.0), x.dtype)))

    @staticmethod
    def softmax(x: Any, /, dim: int = -1) -> tf.Tensor:
        return tf.nn.softmax(x, axis=dim)

    softplus = tf.nn.softplus

    @staticmethod
    def linear(x: Any, weight: Any, bias: Any = None, /) -> tf.Tensor:
        product = tf.matmul(x, weight) if x.ndim == 2 else tf.experimental.numpy.matmul(x, weight)
        return product if bias is None else product + bias

    @staticmethod
    def conv1d(x, /, weight, bias=None, stride=1, padding=0, dilation=1, groups=1) -> tf.Tensor:
        return _conv(x, weight, bias, stride, padding, dilation, groups, 1)

    @staticmethod
    def conv2d(x, /, weight, bias=None, stride=1, padding=0, dilation=1, groups=1) -> tf.Tensor:
        return _conv(x, weight, bias, stride, padding, dilation, groups, 2)

    @staticmethod
    def conv3d(x, /, weight, bias=None, stride=1, padding=0, dilation=1, groups=1) -> tf.Tensor:
        return _conv(x, weight, bias, stride, padding, dilation, groups, 3)

    @staticmethod
    def max_pool1d(x, /, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False) -> tf.Tensor:
        return _max_pool(x, kernel_size, stride, padding, dilation, ceil_mode, 1)

    @staticmethod
    def max_pool2d(x, /, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False) -> tf.Tensor:
        return _max_pool(x, kernel_size, stride, padding, dilation, ceil_mode, 2)

    @staticmethod
    def max_pool3d(x, /, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False) -> tf.Tensor:
        return _max_pool(x, kernel_size, stride, padding, dilation, ceil_mode, 3)

    @staticmethod
    def avg_pool1d(x, /, kernel_size, stride=0, padding=0, ceil_mode=False, count_include_pad=True) -> tf.Tensor:
        return _avg_pool(x, kernel_size, stride, padding, ceil_mode, count_include_pad, 1)

    @staticmethod
    def avg_pool2d(x, /, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True) -> tf.Tensor:
        return _avg_pool(x, kernel_size, stride, padding, ceil_mode, count_include_pad, 2)

    @staticmethod
    def avg_pool3d(x, /, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True) -> tf.Tensor:
        return _avg_pool(x, kernel_size, stride, padding, ceil_mode, count_include_pad, 3)

    @staticmethod
    def batch_norm1d(x, running_mean, running_var, weight=None, bias=None, training=False,
                     momentum=0.1, eps=1e-5) -> tf.Tensor:
        return _batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps)

    @staticmethod
    def batch_norm2d(x, running_mean, running_var, weight=None, bias=None, training=False,
                     momentum=0.1, eps=1e-5) -> tf.Tensor:
        return _batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps)

    @staticmethod
    def batch_norm3d(x, running_mean, running_var, weight=None, bias=None, training=False,
                     momentum=0.1, eps=1e-5) -> tf.Tensor:
        return _batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps)

    @staticmethod
    def interpolate(
        x: Any,
        size: int | tuple[int, ...] | None = None,
        scale_factor: float | tuple[float, ...] | None = None,
        mode: Literal["nearest", "linear", "bilinear", "bicubic", "trilinear"] = "nearest",
        align_corners: bool | None = False,
    ) -> tf.Tensor:
        n = x.ndim - 2
        if size is None:
            size = tuple(int(math.floor(s * f)) for s, f in zip(x.shape[2:], _tuple(scale_factor, n)))
        size = _tuple(size, n)
        if mode == "nearest":
            # torch's nearest: source index floor(i * in / out)
            out = x
            for axis, (old, new) in enumerate(zip(x.shape[2:], size), start=2):
                index = tf.cast(tf.floor(tf.range(new, dtype=tf.float64) * (old / new)), tf.int32)
                out = tf.gather(out, tf.minimum(index, old - 1), axis=axis)
            return out
        if mode == "bicubic":
            return _cubic(x, size, bool(align_corners))
        return _linear(x, size, bool(align_corners))
