from typing import Any
import numpy as np
from qewton.backends.math import MathBackend
from qewton.config.devices import Device, cpu


from qewton.backends.numpy.dtypes import DTYPES


class NumpyMathBackend(MathBackend[np.ndarray]):
    """NumPy implementation of the MathBackend."""

    add = np.add
    multiply = np.multiply
    subtract = np.subtract
    matmul = np.matmul
    rot90 = np.rot90
    einsum = np.einsum

    # Unary operations
    negative = np.negative
    square = np.square
    sqrt = np.sqrt
    abs = np.abs
    absolute = np.absolute
    fabs = np.fabs
    sign = np.sign

    # Exponential and Logarithmic
    exp = np.exp
    expm1 = np.expm1
    log = np.log
    log10 = np.log10
    log1p = np.log1p
    log2 = np.log2
    logaddexp = np.logaddexp
    logaddexp2 = np.logaddexp2

    # Trigonometric
    sin = np.sin
    cos = np.cos
    tan = np.tan
    arcsin = np.arcsin
    arccos = np.arccos
    arctan = np.arctan
    arctan2 = np.arctan2
    sinh = np.sinh
    cosh = np.cosh
    tanh = np.tanh
    arcsinh = np.arcsinh
    arccosh = np.arccosh
    arctanh = np.arctanh
    hypot = np.hypot
    deg2rad = np.deg2rad
    rad2deg = np.rad2deg

    # Rounding and Comparison
    ceil = np.ceil
    floor = np.floor
    round = np.round
    trunc = np.trunc
    maximum = np.maximum
    minimum = np.minimum
    fmax = np.fmax
    fmin = np.fmin
    clip = np.clip
    real = np.real
    imag = np.imag

    # Logic
    equal = np.equal
    not_equal = np.not_equal
    greater = np.greater
    greater_equal = np.greater_equal
    less = np.less
    less_equal = np.less_equal
    isnan = np.isnan
    isinf = np.isinf
    isfinite = np.isfinite
    isneginf = np.isneginf
    isposinf = np.isposinf
    isreal = np.isreal
    isin = np.isin
    logical_not = np.logical_not
    logical_and = np.logical_and
    logical_or = np.logical_or
    logical_xor = np.logical_xor
    isclose = np.isclose
    allclose = np.allclose
    delete = np.delete

    # Array Manipulation
    reshape = np.reshape
    copy = np.copy
    squeeze = np.squeeze
    ravel = np.ravel
    moveaxis = np.moveaxis
    swapaxes = np.swapaxes
    transpose = np.transpose
    flip = np.flip
    fliplr = np.fliplr
    flipud = np.flipud
    roll = np.roll
    broadcast_to = np.broadcast_to
    concatenate = np.concatenate
    stack = np.stack
    array_split = np.array_split
    vstack = np.vstack
    hstack = np.hstack
    dstack = np.dstack

    @staticmethod
    def vmap(f: Any, in_axes: tuple, out_axes: int = 0) -> Any:
        def batched(*args):
            sizes = {
                np.shape(a)[axis] for a, axis in zip(args, in_axes) if axis is not None
            }
            if len(sizes) != 1:
                raise ValueError(
                    f"The mapped arguments need one number of members, got {sorted(sizes)}."
                )
            outs = [
                f(
                    *(
                        a if axis is None else np.take(a, m, axis=axis)
                        for a, axis in zip(args, in_axes)
                    )
                )
                for m in range(sizes.pop())
            ]
            return _stacked(outs, out_axes)

        return batched

    hsplit = np.hsplit
    vsplit = np.vsplit
    dsplit = np.dsplit
    expand_dims = np.expand_dims
    append = np.append
    repeat = np.repeat
    tile = np.tile
    pad = np.pad
    nonzero = np.nonzero
    count_nonzero = np.count_nonzero
    split = np.split
    shape = np.shape

    # Linear Algebra
    diag = np.diag
    diagflat = np.diagflat
    diagonal = np.diagonal
    dot = np.dot
    vdot = np.vdot
    inner = np.inner
    outer = np.outer
    kron = np.kron
    tensordot = np.tensordot
    trace = np.trace

    @staticmethod
    def tri(N: int, M: int | None = None, k: int = 0, dtype: Any = None) -> np.ndarray:
        dtype = DTYPES.native(dtype, np.float32)
        return np.tri(N, M, k, dtype=dtype)

    tril = np.tril
    triu = np.triu

    @staticmethod
    def identity(n: int, dtype: Any = None) -> np.ndarray:
        dtype = DTYPES.native(dtype, np.float32)
        return np.identity(n, dtype=dtype)

    meshgrid = np.meshgrid
    cross = np.cross

    # Others
    diff = np.diff
    take_along_axis = np.take_along_axis
    sort = np.sort
    argsort = np.argsort

    @staticmethod
    def where(condition: Any, x1: Any = None, x2: Any = None) -> np.ndarray:
        if x1 is None and x2 is None:
            return np.where(condition)
        if x1 is not None and x2 is None:
            x2 = 0
        return np.where(condition, x1, x2)

    ptp = np.ptp
    nan_to_num = np.nan_to_num
    digitize = np.digitize
    searchsorted = np.searchsorted
    unique = np.unique
    argpartition = np.argpartition
    unravel_index = np.unravel_index

    @staticmethod
    def corrcoef(x: Any) -> np.ndarray:
        return np.corrcoef(x).astype(x.dtype)

    correlate = np.correlate
    select = np.select
    slogdet = np.linalg.slogdet
    vectorize = np.vectorize
    power = np.power
    divide = np.divide
    true_divide = np.true_divide
    floor_divide = np.floor_divide
    mod = np.mod
    fmod = np.fmod
    reciprocal = np.reciprocal
    cbrt = np.cbrt
    angle = np.angle
    conj = np.conj
    conjugate = np.conjugate
    i0 = np.i0
    sinc = np.sinc
    gcd = np.gcd
    lcm = np.lcm
    ldexp = np.ldexp
    nextafter = np.nextafter
    signbit = np.signbit
    bitwise_and = np.bitwise_and
    bitwise_or = np.bitwise_or
    bitwise_xor = np.bitwise_xor
    bitwise_not = np.bitwise_not
    bitwise_invert = np.invert
    left_shift = np.left_shift
    right_shift = np.right_shift
    heaviside = np.heaviside
    bartlett = np.bartlett
    hamming = np.hamming
    hanning = np.hanning
    blackman = np.blackman
    kaiser = np.kaiser
    ndim = np.ndim
    size = np.size
    histogram = np.histogram

    @staticmethod
    def cumsum(x: Any, axis: Any = None, dtype: Any = None) -> np.ndarray:
        return np.cumsum(x, axis=axis, dtype=DTYPES.native(dtype))

    @staticmethod
    def cumprod(x: Any, axis: Any = None, dtype: Any = None) -> np.ndarray:
        return np.cumprod(x, axis=axis, dtype=DTYPES.native(dtype))

    take = np.take

    # Reduction - wrappers to handle argument mapping
    mean = np.mean
    max = np.max
    min = np.min
    sum = np.sum

    @staticmethod
    def prod(
        x: Any, axis: Any = None, keepdims: bool = False, dtype: Any = None
    ) -> np.ndarray:
        return np.prod(x, axis=axis, keepdims=keepdims, dtype=DTYPES.native(dtype))

    std = np.std
    var = np.var
    all = np.all
    any = np.any
    amax = np.amax
    amin = np.amin
    median = np.median
    argmax = np.argmax
    argmin = np.argmin
    nanargmax = np.nanargmax
    nanargmin = np.nanargmin
    nanmax = np.nanmax
    nanmean = np.nanmean
    nanmedian = np.nanmedian
    nanmin = np.nanmin
    nanprod = np.nanprod
    nanstd = np.nanstd
    nansum = np.nansum
    nanvar = np.nanvar
    nanpercentile = np.nanpercentile
    nanquantile = np.nanquantile
    percentile = np.percentile
    quantile = np.quantile
    average = np.average

    # Factories
    @staticmethod
    def ones(shape: Any, dtype: Any = None, device: Device | str = cpu) -> np.ndarray:
        dtype = DTYPES.native(dtype, np.float32)
        return np.ones(shape, dtype=dtype)

    @staticmethod
    def ones_like(x: Any, dtype: Any = None, device: Device | str = cpu) -> np.ndarray:
        dtype = DTYPES.native(dtype)
        return np.ones_like(x, dtype=dtype)

    @staticmethod
    def zeros(shape: Any, dtype: Any = None, device: Device | str = cpu) -> np.ndarray:
        dtype = DTYPES.native(dtype, np.float32)
        return np.zeros(shape, dtype=dtype)

    @staticmethod
    def zeros_like(x: Any, dtype: Any = None, device: Device | str = cpu) -> np.ndarray:
        dtype = DTYPES.native(dtype)
        return np.zeros_like(x, dtype=dtype)

    @staticmethod
    def empty(shape: Any, dtype: Any = None, device: Device | str = cpu) -> np.ndarray:
        dtype = DTYPES.native(dtype, np.float32)
        return np.empty(shape, dtype=dtype)

    @staticmethod
    def empty_like(x: Any, dtype: Any = None, device: Device | str = cpu) -> np.ndarray:
        dtype = DTYPES.native(dtype)
        return np.empty_like(x, dtype=dtype)

    @staticmethod
    def full(
        shape: Any, fill_value: Any, dtype: Any = None, device: Device | str = cpu
    ) -> np.ndarray:
        dtype = DTYPES.native(dtype)
        if dtype is None and isinstance(fill_value, float):
            dtype = np.float32
        return np.full(shape, fill_value, dtype=dtype)

    @staticmethod
    def full_like(
        x: Any, fill_value: Any, dtype: Any = None, device: Device | str = cpu
    ) -> np.ndarray:
        dtype = DTYPES.native(dtype)
        return np.full_like(x, fill_value, dtype=dtype)

    @staticmethod
    def eye(
        N: int,
        M: int | None = None,
        k: int = 0,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> np.ndarray:
        dtype = DTYPES.native(dtype, np.float32)
        return np.eye(N, M=M, k=k, dtype=dtype)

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
    ) -> np.ndarray:
        dtype = DTYPES.native(dtype, np.float32)
        return np.linspace(
            start,
            stop,
            num=num,
            endpoint=endpoint,
            retstep=retstep,
            dtype=dtype,
            axis=axis,
        )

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
    ) -> np.ndarray:
        dtype = DTYPES.native(dtype, np.float32)
        return np.logspace(
            start, stop, num=num, endpoint=endpoint, base=base, dtype=dtype, axis=axis
        )

    @staticmethod
    def arange(
        start: Any,
        stop: Any = None,
        step: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> np.ndarray:
        dtype = DTYPES.native(dtype)
        if dtype is None and any(isinstance(v, float) for v in (start, stop, step)):
            dtype = np.float32
        return np.arange(start, stop=stop, step=step, dtype=dtype)

    @staticmethod
    def geomspace(
        start: Any,
        stop: Any,
        num: int = 50,
        endpoint: bool = True,
        dtype: Any = None,
        axis: int = 0,
    ) -> np.ndarray:
        dtype = DTYPES.native(dtype, np.float32)
        return np.geomspace(
            start, stop, num=num, endpoint=endpoint, dtype=dtype, axis=axis
        )

    # API mismatch wrappers
    @staticmethod
    def view(x: Any, dtype: Any = None) -> np.ndarray:
        dtype = DTYPES.native(dtype)
        return x.view(dtype=dtype)

    @staticmethod
    def slice(x: Any, slice_config: Any) -> np.ndarray:
        return x[slice_config]

    @staticmethod
    def set_at(x: np.ndarray, index: Any, value: Any) -> np.ndarray:
        x[index] = value
        return x

    @staticmethod
    def unsqueeze(x: Any, axis: Any = None) -> np.ndarray:
        return np.expand_dims(x, axis=axis)

    @staticmethod
    def bincount(
        x: Any, weights: Any = None, minlength: int = 0, sparse: bool = False
    ) -> np.ndarray:
        if sparse:
            raise NotImplementedError("Sparse bincount is not supported by NumPyBackend.")
        return np.bincount(x, weights=weights, minlength=minlength)

    @staticmethod
    def divide_no_nan(x1: Any, x2: Any) -> np.ndarray:
        return np.where(x2 != 0, np.divide(x1, x2), 0)

    @staticmethod
    def trapezoid(y: Any, x: Any = None, dx: float = 1.0, axis: int = -1) -> np.ndarray:
        # np.trapezoid was added in 1.25.0, older versions use np.trapz
        func = getattr(np, "trapezoid", getattr(np, "trapz"))
        return func(y, x=x, dx=dx, axis=axis)

    @staticmethod
    def flatten(x: Any, start_dim: int = 0, end_dim: int = -1) -> np.ndarray:
        shape = x.shape
        if end_dim < 0:
            end_dim = len(shape) + end_dim
        if start_dim == 0 and end_dim == len(shape) - 1:
            return x.ravel()
        new_shape = shape[:start_dim] + (-1,) + shape[end_dim + 1 :]
        return x.reshape(new_shape)

    bitwise_left_shift = np.left_shift
    bitwise_right_shift = np.right_shift
    exp2 = np.exp2

    @staticmethod
    def vander(x: Any, N: int | None = None, increasing: bool = False) -> np.ndarray:
        return np.vander(x, N, increasing).astype(x.dtype)

    @staticmethod
    def nancumsum(x: Any, axis: Any = None, dtype: Any = None) -> np.ndarray:
        return np.nancumsum(x, axis=axis, dtype=DTYPES.native(dtype))

    @staticmethod
    def nancumprod(x: Any, axis: Any = None, dtype: Any = None) -> np.ndarray:
        return np.nancumprod(x, axis=axis, dtype=DTYPES.native(dtype))

    @staticmethod
    def narrow(x: Any, dim: int, start: int, length: int) -> np.ndarray:
        index = [slice(None)] * x.ndim
        index[dim] = slice(start, start + length)
        return x[tuple(index)]

    @staticmethod
    def unflatten(x: Any, axis: int, sizes: tuple[int, ...]) -> np.ndarray:
        axis = axis % x.ndim
        return x.reshape(x.shape[:axis] + tuple(sizes) + x.shape[axis + 1 :])

    @staticmethod
    def rfftn(x: Any, s: Any = None, dim: Any = None, norm: Any = None) -> np.ndarray:
        return np.fft.rfftn(x, s=s, axes=dim, norm=norm)

    @staticmethod
    def irfftn(x: Any, s: Any = None, dim: Any = None, norm: Any = None) -> np.ndarray:
        return np.fft.irfftn(x, s=s, axes=dim, norm=norm)

    @staticmethod
    def fftshift(x: Any, dim: Any = None) -> np.ndarray:
        return np.fft.fftshift(x, axes=dim)

    @staticmethod
    def ifftshift(x: Any, dim: Any = None) -> np.ndarray:
        return np.fft.ifftshift(x, axes=dim)


def _stacked(outs: list, axis: int) -> Any:
    """The outputs of the members stacked along `axis`, keeping their
    structure (a tuple, list or dict of arrays)."""
    first = outs[0]
    if isinstance(first, dict):
        return {k: _stacked([o[k] for o in outs], axis) for k in first}
    if isinstance(first, (tuple, list)):
        return type(first)(
            _stacked([o[i] for o in outs], axis) for i in range(len(first))
        )
    return np.stack(outs, axis=axis)
