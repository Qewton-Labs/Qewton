import math
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax import lax

from qewton.backends.nn import NNBackend


def _tuple(value: Any, n: int) -> tuple:
    return tuple(value) if isinstance(value, (tuple, list)) else (value,) * n


def _conv(x, weight, bias, stride, padding, dilation, groups, n: int):
    """A convolution in torch's layout: x (batch, in, *space), weight
    (out, in / groups, *kernel)."""
    space = "DHW"[3 - n:]
    numbers = (f"NC{space}", f"OI{space}", f"NC{space}")
    padding = [(p, p) for p in _tuple(padding, n)]
    out = lax.conv_general_dilated(
        x, weight, _tuple(stride, n), padding,
        rhs_dilation=_tuple(dilation, n), dimension_numbers=numbers,
        feature_group_count=groups, precision=None,
    )
    if bias is not None:
        out = out + bias.reshape((1, -1) + (1,) * n)
    return out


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


def _max_pool(x, kernel_size, stride, padding, dilation, ceil_mode, n: int):
    kernel = _tuple(kernel_size, n)
    stride = kernel if stride is None else _tuple(stride, n)
    dilation = _tuple(dilation, n)
    pads = _pool_padding(x.shape[2:], kernel, stride, _tuple(padding, n), dilation, ceil_mode)
    return lax.reduce_window(
        x, -jnp.inf, lax.max, (1, 1) + kernel, (1, 1) + stride,
        [(0, 0), (0, 0)] + pads, window_dilation=(1, 1) + dilation,
    )


def _avg_pool(x, kernel_size, stride, padding, ceil_mode, count_include_pad, n: int):
    kernel = _tuple(kernel_size, n)
    stride = kernel if not stride else _tuple(stride, n)
    padding = _tuple(padding, n)
    pads = _pool_padding(x.shape[2:], kernel, stride, padding, (1,) * n, ceil_mode)
    window = ((1, 1) + kernel, (1, 1) + stride, [(0, 0), (0, 0)] + pads)
    sums = lax.reduce_window(x, 0.0, lax.add, *window)
    # torch divides by the window inside the input and its explicit
    # padding (or inside the input only), never by the ceil mode's extra
    inside = jnp.ones(x.shape[2:], x.dtype)
    counted = jnp.pad(inside, [(p, p) for p in padding], constant_values=1 if count_include_pad else 0)
    extra = [(0, high - low) for low, high in pads]
    counts = lax.reduce_window(jnp.pad(counted, extra), 0.0, lax.add, kernel, stride, "VALID")
    return sums / counts


def _batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps):
    """Batch normalization over all axes but the features (axis 1), with the
    running statistics after it (as torch: updated in training by
    `momentum`, with the unbiased variance)."""
    axes = (0,) + tuple(range(2, x.ndim))
    shape = (1, -1) + (1,) * (x.ndim - 2)
    if training:
        mean, var = jnp.mean(x, axes), jnp.var(x, axes)
        if running_mean is not None:
            count = x.size // x.shape[1]
            unbiased = jax.lax.stop_gradient(var * count / max(count - 1, 1))
            running_mean = (1 - momentum) * running_mean + momentum * jax.lax.stop_gradient(mean)
            running_var = (1 - momentum) * running_var + momentum * unbiased
    else:
        mean, var = running_mean, running_var
    out = (x - mean.reshape(shape)) / jnp.sqrt(var.reshape(shape) + eps)
    if weight is not None:
        out = out * weight.reshape(shape)
    if bias is not None:
        out = out + bias.reshape(shape)
    return out, running_mean, running_var


def _linear_aligned(x, size):
    """Linear interpolation along every spatial axis with the corner values
    kept (torch's align_corners=True): output i samples i (n_in - 1) / (n_out - 1)."""
    out = x
    for axis, (old, new) in enumerate(zip(x.shape[2:], size), start=2):
        position = jnp.arange(new) * ((old - 1) / (new - 1) if new > 1 else 0.0)
        low = jnp.clip(jnp.floor(position).astype(jnp.int32), 0, old - 1)
        high = jnp.minimum(low + 1, old - 1)
        weight = (position - low).astype(x.dtype).reshape((-1,) + (1,) * (x.ndim - 1 - axis))
        out = jnp.take(out, low, axis=axis) * (1 - weight) + jnp.take(out, high, axis=axis) * weight
    return out


class JaxNNBackend(NNBackend[jax.Array]):
    """Neural network operations of JAX (`jax.nn`, `lax`) in torch's layout
    (channels first)."""

    relu = jax.nn.relu
    sigmoid = jax.nn.sigmoid
    tanh = jnp.tanh

    @staticmethod
    def gelu(x: Any, /) -> jax.Array:
        return jax.nn.gelu(x, approximate=False)

    @staticmethod
    def softmax(x: Any, /, dim: int = -1) -> jax.Array:
        return jax.nn.softmax(x, axis=dim)

    softplus = jax.nn.softplus

    @staticmethod
    def linear(x: Any, weight: Any, bias: Any = None, /) -> jax.Array:
        product = jnp.matmul(x, weight)
        return product if bias is None else product + bias

    @staticmethod
    def conv1d(x, /, weight, bias=None, stride=1, padding=0, dilation=1, groups=1) -> jax.Array:
        return _conv(x, weight, bias, stride, padding, dilation, groups, 1)

    @staticmethod
    def conv2d(x, /, weight, bias=None, stride=1, padding=0, dilation=1, groups=1) -> jax.Array:
        return _conv(x, weight, bias, stride, padding, dilation, groups, 2)

    @staticmethod
    def conv3d(x, /, weight, bias=None, stride=1, padding=0, dilation=1, groups=1) -> jax.Array:
        return _conv(x, weight, bias, stride, padding, dilation, groups, 3)

    @staticmethod
    def max_pool1d(x, /, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False) -> jax.Array:
        return _max_pool(x, kernel_size, stride, padding, dilation, ceil_mode, 1)

    @staticmethod
    def max_pool2d(x, /, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False) -> jax.Array:
        return _max_pool(x, kernel_size, stride, padding, dilation, ceil_mode, 2)

    @staticmethod
    def max_pool3d(x, /, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False) -> jax.Array:
        return _max_pool(x, kernel_size, stride, padding, dilation, ceil_mode, 3)

    @staticmethod
    def avg_pool1d(x, /, kernel_size, stride=0, padding=0, ceil_mode=False, count_include_pad=True) -> jax.Array:
        return _avg_pool(x, kernel_size, stride, padding, ceil_mode, count_include_pad, 1)

    @staticmethod
    def avg_pool2d(x, /, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True) -> jax.Array:
        return _avg_pool(x, kernel_size, stride, padding, ceil_mode, count_include_pad, 2)

    @staticmethod
    def avg_pool3d(x, /, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True) -> jax.Array:
        return _avg_pool(x, kernel_size, stride, padding, ceil_mode, count_include_pad, 3)

    @staticmethod
    def batch_norm1d(x, running_mean, running_var, weight=None, bias=None, training=False,
                     momentum=0.1, eps=1e-5) -> jax.Array:
        return _batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps)

    @staticmethod
    def batch_norm2d(x, running_mean, running_var, weight=None, bias=None, training=False,
                     momentum=0.1, eps=1e-5) -> jax.Array:
        return _batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps)

    @staticmethod
    def batch_norm3d(x, running_mean, running_var, weight=None, bias=None, training=False,
                     momentum=0.1, eps=1e-5) -> jax.Array:
        return _batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps)

    @staticmethod
    def interpolate(
        x: Any,
        size: int | tuple[int, ...] | None = None,
        scale_factor: float | tuple[float, ...] | None = None,
        mode: Literal["nearest", "linear", "bilinear", "bicubic", "trilinear"] = "nearest",
        align_corners: bool | None = False,
    ) -> jax.Array:
        n = x.ndim - 2
        if size is None:
            size = tuple(int(math.floor(s * f)) for s, f in zip(x.shape[2:], _tuple(scale_factor, n)))
        size = _tuple(size, n)
        if mode == "nearest":
            # torch's nearest: source index floor(i * in / out)
            out = x
            for axis, (old, new) in enumerate(zip(x.shape[2:], size), start=2):
                index = jnp.floor(jnp.arange(new) * (old / new)).astype(jnp.int32)
                out = jnp.take(out, jnp.minimum(index, old - 1), axis=axis)
            return out
        if align_corners:
            if mode == "bicubic":
                raise ValueError("JaxNNBackend does not support 'bicubic' interpolation with align_corners=True.")
            return _linear_aligned(x, size)
        method = {"linear": "linear", "bilinear": "linear", "trilinear": "linear", "bicubic": "cubic"}[mode]
        return jax.image.resize(x, x.shape[:2] + size, method, antialias=False)
