from typing import Any
import jax
import jax.numpy as jnp
import numpy as np
from qewton.backends.math import MathBackend
from qewton.config.devices import Device, cpu


from qewton.backends.jax.device import get_jax_device
from qewton.backends.jax.dtypes import DTYPES

class JaxMathBackend(MathBackend[jax.Array]):
    """`jax.numpy` implementation of the MathBackend. New arrays are placed
    on the requested device."""

    add = jnp.add
    multiply = jnp.multiply
    subtract = jnp.subtract
    matmul = jnp.matmul
    rot90 = jnp.rot90
    einsum = jnp.einsum

    # Unary operations
    negative = jnp.negative
    square = jnp.square
    sqrt = jnp.sqrt
    abs = jnp.abs
    absolute = jnp.absolute
    fabs = jnp.fabs
    sign = jnp.sign

    # Exponential and Logarithmic
    exp = jnp.exp
    expm1 = jnp.expm1
    log = jnp.log
    log10 = jnp.log10
    log1p = jnp.log1p
    log2 = jnp.log2
    logaddexp = jnp.logaddexp
    logaddexp2 = jnp.logaddexp2

    # Trigonometric
    sin = jnp.sin
    cos = jnp.cos
    tan = jnp.tan
    arcsin = jnp.arcsin
    arccos = jnp.arccos
    arctan = jnp.arctan
    arctan2 = jnp.arctan2
    sinh = jnp.sinh
    cosh = jnp.cosh
    tanh = jnp.tanh
    arcsinh = jnp.arcsinh
    arccosh = jnp.arccosh
    arctanh = jnp.arctanh
    hypot = jnp.hypot
    deg2rad = jnp.deg2rad
    rad2deg = jnp.rad2deg

    # Rounding and Comparison
    ceil = jnp.ceil
    floor = jnp.floor
    round = jnp.round
    trunc = jnp.trunc
    maximum = jnp.maximum
    minimum = jnp.minimum
    fmax = jnp.fmax
    fmin = jnp.fmin
    clip = jnp.clip
    real = jnp.real
    imag = jnp.imag

    # Logic
    equal = jnp.equal
    not_equal = jnp.not_equal
    greater = jnp.greater
    greater_equal = jnp.greater_equal
    less = jnp.less
    less_equal = jnp.less_equal
    isnan = jnp.isnan
    isinf = jnp.isinf
    isfinite = jnp.isfinite
    isneginf = jnp.isneginf
    isposinf = jnp.isposinf
    isreal = jnp.isreal
    isin = jnp.isin
    logical_not = jnp.logical_not
    logical_and = jnp.logical_and
    logical_or = jnp.logical_or
    logical_xor = jnp.logical_xor
    isclose = jnp.isclose
    allclose = jnp.allclose
    delete = jnp.delete

    # Array Manipulation
    reshape = jnp.reshape
    copy = jnp.copy
    squeeze = jnp.squeeze
    ravel = jnp.ravel
    moveaxis = jnp.moveaxis
    swapaxes = jnp.swapaxes
    transpose = jnp.transpose
    flip = jnp.flip
    fliplr = jnp.fliplr
    flipud = jnp.flipud
    roll = jnp.roll
    broadcast_to = jnp.broadcast_to
    concatenate = jnp.concatenate
    stack = jnp.stack
    array_split = jnp.array_split
    vstack = jnp.vstack
    hstack = jnp.hstack
    dstack = jnp.dstack
    hsplit = jnp.hsplit
    vsplit = jnp.vsplit
    dsplit = jnp.dsplit
    expand_dims = jnp.expand_dims
    append = jnp.append
    repeat = jnp.repeat
    tile = jnp.tile
    @staticmethod
    def pad(x: Any, pad_width: Any, mode: str = "constant", constant_values: Any = None) -> jax.Array:
        if mode != "constant":
            return jnp.pad(x, pad_width, mode)
        return jnp.pad(x, pad_width, constant_values=0 if constant_values is None else constant_values)
    nonzero = jnp.nonzero
    count_nonzero = jnp.count_nonzero
    split = jnp.split
    shape = jnp.shape

    # Linear Algebra
    diag = jnp.diag
    diagflat = jnp.diagflat
    diagonal = jnp.diagonal
    dot = jnp.dot
    vdot = jnp.vdot
    inner = jnp.inner
    outer = jnp.outer
    kron = jnp.kron
    tensordot = jnp.tensordot
    trace = jnp.trace
    @staticmethod
    def tri(N: int, M: int | None = None, k: int = 0, dtype: Any = None) -> jax.Array:
        return jnp.tri(N, M, k, dtype=_real(dtype))
    tril = jnp.tril
    triu = jnp.triu
    @staticmethod
    def identity(n: int, dtype: Any = None) -> jax.Array:
        return jnp.identity(n, dtype=_real(dtype))
    meshgrid = jnp.meshgrid
    cross = jnp.cross

    # Others
    diff = jnp.diff
    take_along_axis = jnp.take_along_axis
    sort = jnp.sort
    argsort = jnp.argsort

    @staticmethod
    def where(condition: Any, x1: Any = None, x2: Any = None) -> jax.Array:
        if x1 is None and x2 is None:
            return jnp.where(condition)
        if x1 is not None and x2 is None:
            x2 = 0
        return jnp.where(condition, x1, x2)

    ptp = jnp.ptp
    nan_to_num = jnp.nan_to_num
    unique = jnp.unique
    argpartition = jnp.argpartition
    unravel_index = jnp.unravel_index
    @staticmethod
    def corrcoef(x: Any) -> jax.Array:
        return jnp.corrcoef(x).astype(x.dtype)
    correlate = jnp.correlate
    select = jnp.select
    slogdet = jnp.linalg.slogdet
    vectorize = jnp.vectorize
    power = jnp.power
    divide = jnp.divide
    true_divide = jnp.true_divide
    floor_divide = jnp.floor_divide
    mod = jnp.mod
    fmod = jnp.fmod
    reciprocal = jnp.reciprocal
    cbrt = jnp.cbrt
    angle = jnp.angle
    conj = jnp.conj
    conjugate = jnp.conjugate
    i0 = jnp.i0
    sinc = jnp.sinc
    gcd = jnp.gcd
    lcm = jnp.lcm
    ldexp = jnp.ldexp
    nextafter = jnp.nextafter
    signbit = jnp.signbit
    bitwise_and = jnp.bitwise_and
    bitwise_or = jnp.bitwise_or
    bitwise_xor = jnp.bitwise_xor
    bitwise_not = jnp.bitwise_not
    bitwise_invert = jnp.invert
    left_shift = jnp.left_shift
    right_shift = jnp.right_shift
    heaviside = jnp.heaviside
    bartlett = jnp.bartlett
    hamming = jnp.hamming
    hanning = jnp.hanning
    blackman = jnp.blackman
    kaiser = jnp.kaiser
    ndim = jnp.ndim
    size = jnp.size
    @staticmethod
    def cumsum(x: Any, axis: Any = None, dtype: Any = None) -> jax.Array:
        return jnp.cumsum(x, axis=axis, dtype=DTYPES.native(dtype))
    @staticmethod
    def cumprod(x: Any, axis: Any = None, dtype: Any = None) -> jax.Array:
        return jnp.cumprod(x, axis=axis, dtype=DTYPES.native(dtype))
    take = jnp.take

    # Reduction - wrappers to handle argument mapping
    mean = jnp.mean
    max = jnp.max
    min = jnp.min
    sum = jnp.sum
    @staticmethod
    def prod(x: Any, axis: Any = None, keepdims: bool = False, dtype: Any = None) -> jax.Array:
        return jnp.prod(x, axis=axis, keepdims=keepdims, dtype=DTYPES.native(dtype))
    std = jnp.std
    var = jnp.var
    all = jnp.all
    any = jnp.any
    amax = jnp.amax
    amin = jnp.amin
    median = jnp.median
    argmax = jnp.argmax
    argmin = jnp.argmin
    nanargmax = jnp.nanargmax
    nanargmin = jnp.nanargmin
    nanmax = jnp.nanmax
    nanmean = jnp.nanmean
    nanmedian = jnp.nanmedian
    nanmin = jnp.nanmin
    nanprod = jnp.nanprod
    nanstd = jnp.nanstd
    nansum = jnp.nansum
    nanvar = jnp.nanvar
    nanpercentile = jnp.nanpercentile
    nanquantile = jnp.nanquantile
    percentile = jnp.percentile
    quantile = jnp.quantile
    average = jnp.average

    # Factories
    @staticmethod
    def ones(shape: Any, dtype: Any = None, device: Device | str = cpu) -> jax.Array:
        with _computing_on(device):
            return jnp.ones(shape, _real(dtype), device=get_jax_device(device))

    @staticmethod
    def ones_like(x: Any, dtype: Any = None, device: Device | str | None = None) -> jax.Array:
        return jnp.ones_like(x, DTYPES.native(dtype), device=_device_or_none(device))

    @staticmethod
    def zeros(shape: Any, dtype: Any = None, device: Device | str = cpu) -> jax.Array:
        with _computing_on(device):
            return jnp.zeros(shape, _real(dtype), device=get_jax_device(device))

    @staticmethod
    def zeros_like(x: Any, dtype: Any = None, device: Device | str | None = None) -> jax.Array:
        return jnp.zeros_like(x, DTYPES.native(dtype), device=_device_or_none(device))

    @staticmethod
    def empty(shape: Any, dtype: Any = None, device: Device | str = cpu) -> jax.Array:
        # JAX has no uninitialized memory: zeros
        with _computing_on(device):
            return jnp.zeros(shape, _real(dtype), device=get_jax_device(device))

    @staticmethod
    def empty_like(x: Any, dtype: Any = None, device: Device | str | None = None) -> jax.Array:
        return jnp.zeros_like(x, DTYPES.native(dtype), device=_device_or_none(device))

    @staticmethod
    def full(
        shape: Any, fill_value: Any, dtype: Any = None, device: Device | str = cpu
    ) -> jax.Array:
        dtype = DTYPES.native(dtype)
        if dtype is None and isinstance(fill_value, float):
            dtype = jnp.float32
        with _computing_on(device):
            return jnp.full(shape, fill_value, dtype, device=get_jax_device(device))

    @staticmethod
    def full_like(
        x: Any, fill_value: Any, dtype: Any = None, device: Device | str | None = None
    ) -> jax.Array:
        return jnp.full_like(x, fill_value, DTYPES.native(dtype), device=_device_or_none(device))

    @staticmethod
    def eye(
        N: int,
        M: int | None = None,
        k: int = 0,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> jax.Array:
        with _computing_on(device):
            return jnp.eye(N, M, k, _real(dtype), device=get_jax_device(device))

    @staticmethod
    def linspace(
        start: Any,
        stop: Any,
        num: int = 50,
        endpoint: bool = True,
        retstep: bool = False,
        dtype: Any = None,
        axis: int = 0,
        device: Device | str = cpu,
    ) -> jax.Array:
        with _computing_on(device):
            return jnp.linspace(start, stop, num, endpoint, retstep, _real(dtype), axis,
                                device=get_jax_device(device))

    @staticmethod
    def logspace(
        start: Any,
        stop: Any,
        num: int = 50,
        endpoint: bool = True,
        base: float = 10.0,
        dtype: Any = None,
        axis: int = 0,
        device: Device | str = cpu,
    ) -> jax.Array:
        with _computing_on(device):
            return jax.device_put(
                jnp.logspace(start, stop, num, endpoint, base, _real(dtype), axis), get_jax_device(device)
            )

    @staticmethod
    def arange(
        start: Any,
        stop: Any = None,
        step: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> jax.Array:
        dtype = DTYPES.native(dtype)
        if dtype is None and any(isinstance(v, float) for v in (start, stop, step)):
            dtype = jnp.float32
        with _computing_on(device):
            return jnp.arange(start, stop, step, dtype, device=get_jax_device(device))

    @staticmethod
    def geomspace(
        start: Any,
        stop: Any,
        num: int = 50,
        endpoint: bool = True,
        dtype: Any = None,
        axis: int = 0,
    ) -> jax.Array:
        return jnp.geomspace(start, stop, num, endpoint, _real(dtype), axis)

    # API mismatch wrappers
    @staticmethod
    def digitize(x: Any, bins: Any) -> jax.Array:
        return jnp.digitize(x, bins).astype(jnp.int64)

    @staticmethod
    def searchsorted(sorted_sequence: Any, values: Any, side: str = "left") -> jax.Array:
        return jnp.searchsorted(sorted_sequence, values, side).astype(jnp.int64)

    @staticmethod
    def histogram(x: Any, bins: int = 10, range: Any = None) -> tuple[jax.Array, jax.Array]:
        counts, edges = jnp.histogram(x, bins, range)
        return counts.astype(jnp.int64), edges

    @staticmethod
    def view(x: Any, dtype: Any = None) -> jax.Array:
        # NumPy's view: the last axis changes its length by the size ratio
        dtype = jnp.dtype(DTYPES.native(dtype))
        old, new = x.dtype.itemsize, dtype.itemsize
        if new < old:
            out = jax.lax.bitcast_convert_type(x, dtype)
            return out.reshape(x.shape[:-1] + (-1,))
        if new > old:
            x = x.reshape(x.shape[:-1] + (-1, new // old))
        return jax.lax.bitcast_convert_type(x, dtype)

    @staticmethod
    def slice(x: Any, slice_config: Any) -> jax.Array:
        return x[slice_config]

    @staticmethod
    def set_at(x: jax.Array, index: Any, value: Any) -> jax.Array:
        return x.at[index].set(value)

    @staticmethod
    def unsqueeze(x: Any, axis: Any = None) -> jax.Array:
        return jnp.expand_dims(x, axis=axis)

    @staticmethod
    def bincount(
        x: Any, weights: Any = None, minlength: int = 0, sparse: bool = False
    ) -> jax.Array:
        if sparse:
            raise NotImplementedError("Sparse bincount is not supported by JaxBackend.")
        return jnp.bincount(x, weights=weights, minlength=minlength)

    @staticmethod
    def divide_no_nan(x1: Any, x2: Any) -> jax.Array:
        return jnp.where(x2 != 0, jnp.divide(x1, x2), 0)

    @staticmethod
    def trapezoid(y: Any, x: Any = None, dx: float = 1.0, axis: int = -1) -> jax.Array:
        return jnp.trapezoid(y, x=x, dx=dx, axis=axis)

    @staticmethod
    def flatten(x: Any, start_dim: int = 0, end_dim: int = -1) -> jax.Array:
        shape = x.shape
        if end_dim < 0:
            end_dim = len(shape) + end_dim
        if start_dim == 0 and end_dim == len(shape) - 1:
            return x.ravel()
        new_shape = shape[:start_dim] + (-1,) + shape[end_dim + 1 :]
        return x.reshape(new_shape)

    bitwise_left_shift = jnp.left_shift
    bitwise_right_shift = jnp.right_shift
    exp2 = jnp.exp2
    @staticmethod
    def vander(x: Any, N: int | None = None, increasing: bool = False) -> jax.Array:
        return jnp.vander(x, N, increasing).astype(x.dtype)

    @staticmethod
    def nancumsum(x: Any, axis: Any = None, dtype: Any = None) -> jax.Array:
        return jnp.nancumsum(x, axis=axis, dtype=DTYPES.native(dtype))

    @staticmethod
    def nancumprod(x: Any, axis: Any = None, dtype: Any = None) -> jax.Array:
        return jnp.nancumprod(x, axis=axis, dtype=DTYPES.native(dtype))

    @staticmethod
    def narrow(x: Any, dim: int, start: int, length: int) -> jax.Array:
        index = [slice(None)] * x.ndim
        index[dim] = slice(start, start + length)
        return x[tuple(index)]

    @staticmethod
    def unflatten(x: Any, axis: int, sizes: tuple[int, ...]) -> jax.Array:
        axis = axis % x.ndim
        return x.reshape(x.shape[:axis] + tuple(sizes) + x.shape[axis + 1 :])

    @staticmethod
    def rfftn(x: Any, s: Any = None, dim: Any = None, norm: Any = None) -> jax.Array:
        return jnp.fft.rfftn(x, s=s, axes=dim, norm=norm)

    @staticmethod
    def irfftn(x: Any, s: Any = None, dim: Any = None, norm: Any = None) -> jax.Array:
        return jnp.fft.irfftn(x, s=s, axes=dim, norm=norm)

    @staticmethod
    def fftshift(x: Any, dim: Any = None) -> jax.Array:
        return jnp.fft.fftshift(x, axes=dim)

    @staticmethod
    def ifftshift(x: Any, dim: Any = None) -> jax.Array:
        return jnp.fft.ifftshift(x, axes=dim)


def _real(dtype: Any) -> Any:
    """Float32 where no dtype is given, as in every backend."""
    native = DTYPES.native(dtype)
    return jnp.float32 if native is None else native


def _device_or_none(device: Device | str | None):
    return None if device is None else get_jax_device(device)


def _computing_on(device: Device | str):
    """The context a factory runs in: computing on `device`. Given only
    ``device=``, JAX computes some factories (e.g. `arange`) on its default
    device, a GPU, and copies the result."""
    return jax.default_device(get_jax_device(device))
