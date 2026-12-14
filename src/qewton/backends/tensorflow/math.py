from typing import Any

import numpy as np
import tensorflow as tf
import tensorflow.experimental.numpy as tnp

from qewton.backends.math import MathBackend
from qewton.backends.tensorflow.device import get_tf_device, on_device_of
from qewton.backends.tensorflow.dtypes import DTYPES, as_tensor
from qewton.backends.unsupported import Unsupported
from qewton.config.devices import Device, cpu


class TensorflowMathBackend(MathBackend[tf.Tensor]):
    """`tf.experimental.numpy` implementation of the MathBackend, with
    TensorFlow ops where it has no function. New tensors are placed on the
    requested device."""

    add = tnp.add
    multiply = tnp.multiply
    subtract = tnp.subtract
    matmul = tnp.matmul
    rot90 = tnp.rot90
    einsum = tnp.einsum

    # Unary operations
    negative = tnp.negative
    square = tnp.square
    sqrt = tnp.sqrt
    abs = tnp.abs
    absolute = tnp.absolute
    fabs = tnp.fabs
    sign = tnp.sign

    # Exponential and Logarithmic
    exp = tnp.exp
    expm1 = tnp.expm1
    log = tnp.log
    log10 = tnp.log10
    log1p = tnp.log1p
    log2 = tnp.log2
    logaddexp = tnp.logaddexp
    logaddexp2 = tnp.logaddexp2

    # Trigonometric
    sin = tnp.sin
    cos = tnp.cos
    tan = tnp.tan
    arcsin = tnp.arcsin
    arccos = tnp.arccos
    arctan = tnp.arctan
    arctan2 = tnp.arctan2
    sinh = tnp.sinh
    cosh = tnp.cosh
    tanh = tnp.tanh
    arcsinh = tnp.arcsinh
    arccosh = tnp.arccosh
    arctanh = tnp.arctanh
    hypot = tnp.hypot
    deg2rad = tnp.deg2rad
    rad2deg = tnp.rad2deg

    # Rounding and Comparison
    ceil = tnp.ceil
    floor = tnp.floor
    round = tnp.round
    maximum = tnp.maximum
    minimum = tnp.minimum

    @staticmethod
    def clip(x: Any, x_min: Any = None, x_max: Any = None) -> tf.Tensor:
        return tnp.clip(x, x_min, x_max)

    real = tnp.real
    imag = tnp.imag

    @staticmethod
    def trunc(x: Any) -> tf.Tensor:
        return tf.where(x < 0, tf.math.ceil(x), tf.math.floor(x))

    @staticmethod
    def fmax(x1: Any, x2: Any) -> tf.Tensor:
        # NaN only where both are NaN
        x1, x2 = _operands(x1, x2)
        return tf.where(tf.math.is_nan(x1), x2, tf.where(tf.math.is_nan(x2), x1, tf.maximum(x1, x2)))

    @staticmethod
    def fmin(x1: Any, x2: Any) -> tf.Tensor:
        x1, x2 = _operands(x1, x2)
        return tf.where(tf.math.is_nan(x1), x2, tf.where(tf.math.is_nan(x2), x1, tf.minimum(x1, x2)))

    # Logic
    equal = tnp.equal
    not_equal = tnp.not_equal
    greater = tnp.greater
    greater_equal = tnp.greater_equal
    less = tnp.less
    less_equal = tnp.less_equal
    isnan = tnp.isnan
    isinf = tnp.isinf
    isfinite = tnp.isfinite
    isneginf = tnp.isneginf
    isposinf = tnp.isposinf
    isreal = tnp.isreal
    logical_not = tnp.logical_not
    logical_and = tnp.logical_and
    logical_or = tnp.logical_or
    logical_xor = tnp.logical_xor
    allclose = tnp.allclose

    @staticmethod
    def isclose(x1: Any, x2: Any, rtol: float = 1e-5, atol: float = 1e-8, equal_nan: bool = False) -> tf.Tensor:
        x1, x2 = _operands(x1, x2)
        close = tf.abs(x1 - x2) <= atol + rtol * tf.abs(x2)
        # infinities are close to themselves only
        infinite = tf.logical_or(tf.math.is_inf(x1), tf.math.is_inf(x2))
        close = tf.where(infinite, tf.equal(x1, x2), close)
        if equal_nan:
            close = tf.logical_or(close, tf.logical_and(tf.math.is_nan(x1), tf.math.is_nan(x2)))
        return close

    @staticmethod
    def isin(x1: Any, x2: Any, assume_unique: bool = False, invert: bool = False) -> tf.Tensor:
        x2 = tf.reshape(tf.cast(tf.convert_to_tensor(x2), x1.dtype), (-1,))
        found = tf.reduce_any(tf.equal(x1[..., None], x2), axis=-1)
        return tf.logical_not(found) if invert else found

    @staticmethod
    def delete(x: Any, obj: Any, axis: int | None = None) -> tf.Tensor:
        if axis is None:
            x, axis = tf.reshape(x, (-1,)), 0
        keep = np.ones(int(x.shape[axis]), bool)
        keep[obj] = False
        return tf.gather(x, np.flatnonzero(keep), axis=axis)

    # Array Manipulation

    @staticmethod
    def reshape(x: Any, shape: Any) -> tf.Tensor:
        return tnp.reshape(x, shape)

    copy = tnp.copy
    squeeze = tnp.squeeze
    ravel = tnp.ravel
    moveaxis = tnp.moveaxis
    swapaxes = tnp.swapaxes
    transpose = tnp.transpose
    flip = tnp.flip
    fliplr = tnp.fliplr
    flipud = tnp.flipud
    roll = tnp.roll
    broadcast_to = tnp.broadcast_to
    concatenate = tnp.concatenate
    stack = tnp.stack
    vstack = tnp.vstack
    hstack = tnp.hstack
    dstack = tnp.dstack

    @staticmethod
    def vmap(f: Any, in_axes: tuple, out_axes: int = 0) -> Any:
        # tf.vectorized_map maps axis 0 only: the mapped arguments are moved
        # there. Its gradient is that of each member, mapped again: XLA (TF
        # 2.20) compiles a step anew on every call when the gradient runs
        # through vectorized_map itself.
        mapped = [i for i, axis in enumerate(in_axes) if axis is not None]

        def batched(*args):
            structure = []

            def outputs(values, members):
                """The flat outputs of one member; an output taken unchanged
                from outside becomes an op of the mapped function."""
                full = list(values)
                for i, member in zip(mapped, members):
                    full[i] = member
                out = f(*full)
                structure[:] = [out]
                return [tf.identity(o) for o in tf.nest.flatten(out)], full

            @tf.custom_gradient
            def run(*values):
                members = tuple(values[i] for i in mapped)
                out = tf.vectorized_map(lambda m: outputs(values, m)[0], members)
                differentiable = [k for k, o in enumerate(out) if o.dtype.is_floating or o.dtype.is_complex]
                sources = [i for i, v in enumerate(values) if v.dtype.is_floating or v.dtype.is_complex]

                def grad(*dys, variables=None):
                    variables = list(variables or [])

                    def member_grad(members_and_dys):
                        member, dy = members_and_dys
                        with tf.GradientTape() as tape:
                            tape.watch([values[i] for i in sources if i not in mapped] + list(member))
                            ys, full = outputs(values, member)
                        return tape.gradient(
                            [ys[k] for k in differentiable], [full[i] for i in sources] + variables,
                            output_gradients=list(dy), unconnected_gradients=tf.UnconnectedGradients.ZERO,
                        )

                    dy = tuple(tf.zeros_like(out[k]) if dys[k] is None else dys[k] for k in differentiable)
                    found = tf.vectorized_map(member_grad, (members, dy))
                    grads = [None] * len(values)
                    for g, i in zip(found, sources):
                        grads[i] = g if i in mapped else tf.reduce_sum(g, axis=0)
                    if not variables:
                        return grads
                    return grads, [tf.reduce_sum(g, axis=0) for g in found[len(sources):]]

                return out, grad

            moved = [tnp.moveaxis(a, in_axes[i], 0) if i in mapped else a for i, a in enumerate(args)]
            out = run(*moved)
            out = tf.nest.pack_sequence_as(structure[0], list(out))
            return tf.nest.map_structure(lambda o: tnp.moveaxis(o, 0, out_axes), out)

        return batched
    hsplit = tnp.hsplit
    vsplit = tnp.vsplit
    dsplit = tnp.dsplit
    expand_dims = tnp.expand_dims
    append = tnp.append
    repeat = tnp.repeat

    @staticmethod
    def tile(x: Any, repeats: Any) -> tf.Tensor:
        return tnp.tile(x, repeats)

    nonzero = tnp.nonzero
    count_nonzero = tnp.count_nonzero
    split = tnp.split

    @staticmethod
    def array_split(x: Any, indices_or_sections: Any, axis: int = 0) -> list[tf.Tensor]:
        if isinstance(indices_or_sections, int):
            length, sections = int(x.shape[axis]), indices_or_sections
            sizes = [length // sections + 1] * (length % sections) + [length // sections] * (
                sections - length % sections)
            return tf.split(x, sizes, axis=axis)
        return tnp.split(x, indices_or_sections, axis)

    @staticmethod
    def pad(x: Any, pad_width: Any, mode: str = "constant", constant_values: Any = None) -> tf.Tensor:
        # NumPy's forms of pad_width: one int, one pair, or a pair per axis
        pad_width = np.broadcast_to(np.asarray(pad_width, np.int64), (x.ndim, 2))
        if mode != "constant":
            return tnp.pad(x, pad_width, mode)
        return tnp.pad(x, pad_width, mode, constant_values=0 if constant_values is None else constant_values)

    @staticmethod
    def shape(x: Any) -> tuple:
        return tuple(x.shape)

    # Linear Algebra
    diag = tnp.diag
    diagflat = tnp.diagflat
    diagonal = tnp.diagonal
    dot = tnp.dot
    vdot = tnp.vdot
    inner = tnp.inner
    outer = tnp.outer
    kron = tnp.kron
    tensordot = tnp.tensordot
    trace = tnp.trace

    @staticmethod
    def tri(N: int, M: int | None = None, k: int = 0, dtype: Any = None) -> tf.Tensor:
        return tnp.tri(N, M, k, dtype=DTYPES.native(dtype, tf.float32))

    tril = tnp.tril
    triu = tnp.triu

    @staticmethod
    def identity(n: int, dtype: Any = None) -> tf.Tensor:
        return tnp.identity(n, dtype=DTYPES.native(dtype, tf.float32))

    meshgrid = tnp.meshgrid
    cross = tnp.cross

    @staticmethod
    def slogdet(x: Any) -> tuple[tf.Tensor, tf.Tensor]:
        sign, logabsdet = tf.linalg.slogdet(x)
        return sign, logabsdet

    # Others
    diff = tnp.diff
    take_along_axis = tnp.take_along_axis
    sort = tnp.sort
    argsort = tnp.argsort

    @staticmethod
    def argpartition(x: Any, kth: int, axis: int = -1) -> tf.Tensor:
        # a full sort is a partition around every k
        return tf.argsort(x, axis=axis, stable=True)

    @staticmethod
    def where(condition: Any, x1: Any = None, x2: Any = None) -> tf.Tensor:
        if x1 is None and x2 is None:
            return tnp.where(condition)
        if x1 is not None and x2 is None:
            x2 = 0
        return tnp.where(condition, x1, x2)

    ptp = tnp.ptp

    @staticmethod
    def nan_to_num(x: Any, nan: float = 0.0, posinf: Any = None, neginf: Any = None) -> tf.Tensor:
        if not x.dtype.is_floating:
            return x
        info = np.finfo(x.dtype.as_numpy_dtype)
        x = tf.where(tf.math.is_nan(x), as_tensor(nan, x.dtype), x)
        x = tf.where(x == np.inf, as_tensor(info.max if posinf is None else posinf, x.dtype), x)
        return tf.where(x == -np.inf, as_tensor(info.min if neginf is None else neginf, x.dtype), x)

    @staticmethod
    def unique(
        x: Any,
        sorted: bool = True,
        return_index: bool = False,
        return_inverse: bool = False,
        return_counts: bool = False,
        axis: int | None = None,
    ) -> Any:
        # the slices along `axis` (single values if None) as rows, sorted
        # lexicographically by stable sorts from the last column to the first
        flat = axis is None
        if flat:
            rows, axis = tf.reshape(x, (-1, 1)), 0
        else:
            axis = axis % x.ndim
            rows = tf.reshape(tnp.moveaxis(x, axis, 0), (int(x.shape[axis]), -1))
        order = tf.range(tf.shape(rows)[0], dtype=tf.int64)
        for column in reversed(range(int(rows.shape[1]))):
            order = tf.gather(order, tf.argsort(tf.gather(rows[:, column], order), stable=True))
        ordered = tf.gather(rows, order)
        new = tf.concat([[True], tf.reduce_any(ordered[1:] != ordered[:-1], axis=1)], axis=0)
        group = tf.cumsum(tf.cast(new, tf.int64)) - 1
        n_unique = tf.reduce_sum(tf.cast(new, tf.int64))
        uniques = tf.boolean_mask(ordered, new)
        if flat:
            uniques = tf.reshape(uniques, (-1,))
        else:
            rest = [size for a, size in enumerate(x.shape) if a != axis]
            uniques = tnp.moveaxis(tf.reshape(uniques, (-1, *rest)), 0, axis)
        result = [uniques]
        if return_index:
            # stable sorts keep the first occurrence first in its group
            result.append(tf.math.unsorted_segment_min(order, group, n_unique))
        if return_inverse:
            inverse = tf.scatter_nd(order[:, None], group, tf.shape(order, out_type=tf.int64))
            # NumPy: the shape of x for all values, one per slice along an axis
            result.append(tf.reshape(inverse, x.shape) if flat else inverse)
        if return_counts:
            result.append(tf.math.bincount(group, minlength=n_unique, dtype=tf.int64))
        return result[0] if len(result) == 1 else tuple(result)

    @staticmethod
    def unravel_index(indices: Any, shape: Any) -> tuple[tf.Tensor, ...]:
        indices = tf.cast(tf.convert_to_tensor(indices), tf.int64)
        unraveled = tf.unravel_index(tf.reshape(indices, (-1,)), tf.constant(shape, tf.int64))
        return tuple(tf.reshape(row, indices.shape) for row in tf.unstack(unraveled))

    @staticmethod
    def corrcoef(x: Any) -> tf.Tensor:
        x = x if x.ndim > 1 else x[None]
        centered = x - tf.reduce_mean(x, axis=1, keepdims=True)
        covariance = tf.matmul(centered, centered, transpose_b=True)
        scale = tf.sqrt(tf.linalg.diag_part(covariance))
        correlation = covariance / scale[:, None] / scale[None, :]
        correlation = tf.clip_by_value(correlation, -1, 1)
        return correlation if correlation.shape[0] > 1 else correlation[0, 0]

    select = tnp.select
    power = tnp.power
    divide = tnp.divide
    true_divide = tnp.true_divide
    floor_divide = tnp.floor_divide
    mod = tnp.mod

    @staticmethod
    def fmod(x1: Any, x2: Any) -> tf.Tensor:
        # the remainder of the division rounded toward zero, as C's fmod
        x1, x2 = _operands(x1, x2)
        return tf.truncatemod(x1, x2)

    reciprocal = tnp.reciprocal
    cbrt = tnp.cbrt

    @staticmethod
    def angle(x: Any) -> tf.Tensor:
        if x.dtype.is_complex:
            return tf.math.angle(x)
        return tf.where(x < 0, as_tensor(np.pi, x.dtype), tf.zeros_like(x))

    conj = tnp.conj
    conjugate = tnp.conjugate

    @staticmethod
    def i0(x: Any) -> tf.Tensor:
        return tf.math.bessel_i0(x)

    sinc = tnp.sinc
    gcd = tnp.gcd
    lcm = tnp.lcm

    @staticmethod
    def ldexp(x1: Any, x2: Any) -> tf.Tensor:
        return x1 * tf.pow(as_tensor(2, x1.dtype), as_tensor(x2, x1.dtype))

    nextafter = tnp.nextafter
    signbit = tnp.signbit
    bitwise_and = tnp.bitwise_and
    bitwise_or = tnp.bitwise_or
    bitwise_xor = tnp.bitwise_xor
    bitwise_not = tnp.bitwise_not

    @staticmethod
    def bitwise_invert(x: Any) -> tf.Tensor:
        return tnp.bitwise_not(x)

    @staticmethod
    def left_shift(x: Any, y: Any) -> tf.Tensor:
        x, y = _operands(x, y)
        return tf.bitwise.left_shift(x, as_tensor(y, x.dtype))

    @staticmethod
    def right_shift(x: Any, y: Any) -> tf.Tensor:
        x, y = _operands(x, y)
        return tf.bitwise.right_shift(x, as_tensor(y, x.dtype))

    bitwise_left_shift = left_shift
    bitwise_right_shift = right_shift
    heaviside = tnp.heaviside
    ndim = tnp.ndim

    @staticmethod
    def size(x: Any) -> int:
        return x.shape.num_elements()

    @staticmethod
    def cumsum(x: Any, axis: Any = None, dtype: Any = None) -> tf.Tensor:
        return tnp.cumsum(x, axis=axis, dtype=DTYPES.native(dtype))

    @staticmethod
    def cumprod(x: Any, axis: Any = None, dtype: Any = None) -> tf.Tensor:
        return tnp.cumprod(x, axis=axis, dtype=DTYPES.native(dtype))

    @staticmethod
    def nancumsum(x: Any, axis: Any = None, dtype: Any = None) -> tf.Tensor:
        return tnp.cumsum(tf.where(tf.math.is_nan(x), tf.zeros_like(x), x), axis=axis,
                          dtype=DTYPES.native(dtype))

    @staticmethod
    def nancumprod(x: Any, axis: Any = None, dtype: Any = None) -> tf.Tensor:
        return tnp.cumprod(tf.where(tf.math.is_nan(x), tf.ones_like(x), x), axis=axis,
                           dtype=DTYPES.native(dtype))

    @staticmethod
    def take(x: Any, indices: Any, axis: Any = None) -> tf.Tensor:
        # tf.gather, not tnp.take: tnp.take clips the indices with a value
        # copied from the host, which waits until the GPU has run everything
        # queued (as does a size read with tf.shape: hence the static size if
        # known); negative indices count from the end, as in NumPy. On the
        # device of x: constants made on the GPU for data on the CPU wait too
        x = tf.convert_to_tensor(x)
        with on_device_of([x]):
            if axis is None:
                x, axis = tf.reshape(x, [-1]), 0
            indices = tf.convert_to_tensor(indices)
            if indices.dtype.is_integer and not indices.dtype.is_unsigned:
                size = x.shape[axis]
                if size is None:
                    size = tf.shape(x, out_type=indices.dtype)[axis]
                indices = tf.where(indices < 0, indices + tf.cast(size, indices.dtype), indices)
            return tf.gather(x, indices, axis=axis)

    # Reduction
    mean = tnp.mean

    @staticmethod
    def max(x: Any, axis: Any = None, keepdims: bool = False, initial: Any = None) -> tf.Tensor:
        result = tnp.max(x, axis=axis, keepdims=keepdims)
        return result if initial is None else tnp.maximum(result, initial)

    @staticmethod
    def min(x: Any, axis: Any = None, keepdims: bool = False, initial: Any = None) -> tf.Tensor:
        result = tnp.min(x, axis=axis, keepdims=keepdims)
        return result if initial is None else tnp.minimum(result, initial)

    sum = tnp.sum

    @staticmethod
    def prod(x: Any, axis: Any = None, keepdims: bool = False, dtype: Any = None) -> tf.Tensor:
        return tnp.prod(x, axis=axis, keepdims=keepdims, dtype=DTYPES.native(dtype))

    std = tnp.std
    var = tnp.var
    all = tnp.all
    any = tnp.any
    amax = tnp.amax
    amin = tnp.amin

    @staticmethod
    def argmax(x: Any, axis: Any = None, keepdims: bool = False) -> tf.Tensor:
        return _kept(tnp.argmax(x, axis), x, axis, keepdims)

    @staticmethod
    def argmin(x: Any, axis: Any = None, keepdims: bool = False) -> tf.Tensor:
        return _kept(tnp.argmin(x, axis), x, axis, keepdims)

    nanmean = tnp.nanmean
    nanprod = tnp.nanprod
    nansum = tnp.nansum
    average = tnp.average

    @staticmethod
    def nanargmax(x: Any, axis: Any = None, keepdims: bool = False) -> tf.Tensor:
        return TensorflowMathBackend.argmax(tf.where(tf.math.is_nan(x), as_tensor(-np.inf, x.dtype), x),
                                            axis, keepdims)

    @staticmethod
    def nanargmin(x: Any, axis: Any = None, keepdims: bool = False) -> tf.Tensor:
        return TensorflowMathBackend.argmin(tf.where(tf.math.is_nan(x), as_tensor(np.inf, x.dtype), x),
                                            axis, keepdims)

    @staticmethod
    def nanmax(x: Any, axis: Any = None, keepdims: bool = False) -> tf.Tensor:
        return _nan_reduced(tnp.max, -np.inf, x, axis, keepdims)

    @staticmethod
    def nanmin(x: Any, axis: Any = None, keepdims: bool = False) -> tf.Tensor:
        return _nan_reduced(tnp.min, np.inf, x, axis, keepdims)

    @staticmethod
    def nanvar(x: Any, axis: Any = None, keepdims: bool = False) -> tf.Tensor:
        deviation = x - tnp.nanmean(x, axis=axis, keepdims=True)
        return tnp.nanmean(deviation * tnp.conj(deviation), axis=axis, keepdims=keepdims)

    @staticmethod
    def nanstd(x: Any, axis: Any = None, keepdims: bool = False) -> tf.Tensor:
        return tf.sqrt(TensorflowMathBackend.nanvar(x, axis, keepdims))

    @staticmethod
    def quantile(x: Any, q: Any, axis: Any = None, method: str = "linear", keepdims: bool = False) -> tf.Tensor:
        return _quantile(x, q, axis, method, keepdims, ignore_nan=False)

    @staticmethod
    def nanquantile(x: Any, q: Any, axis: Any = None, method: str = "linear",
                    keepdims: bool = False) -> tf.Tensor:
        return _quantile(x, q, axis, method, keepdims, ignore_nan=True)

    @staticmethod
    def percentile(x: Any, q: Any, axis: Any = None, method: str = "linear", keepdims: bool = False) -> tf.Tensor:
        return _quantile(x, _fraction(q), axis, method, keepdims, ignore_nan=False)

    @staticmethod
    def nanpercentile(x: Any, q: Any, axis: Any = None, method: str = "linear",
                      keepdims: bool = False) -> tf.Tensor:
        return _quantile(x, _fraction(q), axis, method, keepdims, ignore_nan=True)

    @staticmethod
    def median(x: Any, axis: Any = None, keepdims: bool = False) -> tf.Tensor:
        return _quantile(x, 0.5, axis, "linear", keepdims, ignore_nan=False)

    @staticmethod
    def nanmedian(x: Any, axis: Any = None, keepdims: bool = False) -> tf.Tensor:
        return _quantile(x, 0.5, axis, "linear", keepdims, ignore_nan=True)

    # Factories
    @staticmethod
    def ones(shape: Any, dtype: Any = None, device: Device | str = cpu) -> tf.Tensor:
        with tf.device(get_tf_device(device)):
            return tnp.ones(shape, DTYPES.native(dtype, tf.float32))

    @staticmethod
    def ones_like(x: Any, dtype: Any = None, device: Device | str | None = None) -> tf.Tensor:
        with tf.device(_device_of(x, device)):
            return tnp.ones_like(x, DTYPES.native(dtype))

    @staticmethod
    def zeros(shape: Any, dtype: Any = None, device: Device | str = cpu) -> tf.Tensor:
        with tf.device(get_tf_device(device)):
            return tnp.zeros(shape, DTYPES.native(dtype, tf.float32))

    @staticmethod
    def zeros_like(x: Any, dtype: Any = None, device: Device | str | None = None) -> tf.Tensor:
        with tf.device(_device_of(x, device)):
            return tnp.zeros_like(x, DTYPES.native(dtype))

    @staticmethod
    def empty(shape: Any, dtype: Any = None, device: Device | str = cpu) -> tf.Tensor:
        # TensorFlow has no uninitialized memory: zeros
        with tf.device(get_tf_device(device)):
            return tnp.zeros(shape, DTYPES.native(dtype, tf.float32))

    @staticmethod
    def empty_like(x: Any, dtype: Any = None, device: Device | str | None = None) -> tf.Tensor:
        with tf.device(_device_of(x, device)):
            return tnp.zeros_like(x, DTYPES.native(dtype))

    @staticmethod
    def full(shape: Any, fill_value: Any, dtype: Any = None, device: Device | str = cpu) -> tf.Tensor:
        dtype = DTYPES.native(dtype)
        if dtype is None and isinstance(fill_value, float):
            dtype = tf.float32
        with tf.device(get_tf_device(device)):
            return tnp.full(shape, fill_value, dtype)

    @staticmethod
    def full_like(x: Any, fill_value: Any, dtype: Any = None, device: Device | str | None = None) -> tf.Tensor:
        with tf.device(_device_of(x, device)):
            return tnp.full_like(x, fill_value, DTYPES.native(dtype))

    @staticmethod
    def eye(N: int, M: int | None = None, k: int = 0, dtype: Any = None,
            device: Device | str = cpu) -> tf.Tensor:
        with tf.device(get_tf_device(device)):
            return tnp.eye(N, M, k, DTYPES.native(dtype, tf.float32))

    @staticmethod
    def linspace(start: Any, stop: Any, num: int = 50, endpoint: bool = True, retstep: bool = False,
                 dtype: Any = None, axis: int = 0, device: Device | str = cpu) -> tf.Tensor:
        dtype = DTYPES.native(dtype, tf.float32)
        with tf.device(get_tf_device(device)):
            # in float64, cast at the end, as NumPy
            points = tf.linspace(tf.cast(start, tf.float64), tf.cast(stop, tf.float64), num + (not endpoint), axis=axis)
            if not endpoint:
                points = tnp.take(points, tf.range(num), axis=axis)
            points = tf.cast(points, dtype)
            if retstep:
                return points, (stop - start) / ((num - 1) if endpoint else num)
            return points

    @staticmethod
    def logspace(start: Any, stop: Any, num: int = 50, endpoint: bool = True, base: float = 10.0,
                 dtype: Any = None, axis: int = 0, device: Device | str = cpu) -> tf.Tensor:
        with tf.device(get_tf_device(device)):
            return tnp.logspace(start, stop, num, endpoint, base, DTYPES.native(dtype, tf.float32), axis)

    @staticmethod
    def arange(start: Any, stop: Any = None, step: Any = None, dtype: Any = None,
               device: Device | str = cpu) -> tf.Tensor:
        dtype = DTYPES.native(dtype)
        if dtype is None:
            # NumPy's types: int64 for integers, float32 for any float
            floats = any(isinstance(v, float) for v in (start, stop, step))
            dtype = tf.float32 if floats else tf.int64
        with tf.device(get_tf_device(device)):
            return tnp.arange(start, stop, 1 if step is None else step, dtype)

    @staticmethod
    def geomspace(start: Any, stop: Any, num: int = 50, endpoint: bool = True, dtype: Any = None,
                  axis: int = 0) -> tf.Tensor:
        return tnp.geomspace(start, stop, num, endpoint, DTYPES.native(dtype, tf.float32), axis)

    # API mismatch wrappers
    @staticmethod
    def digitize(x: Any, bins: Any) -> tf.Tensor:
        # increasing bins: i with bins[i - 1] <= x < bins[i]
        return _searchsorted(tf.cast(tf.convert_to_tensor(bins), x.dtype), x, "right")

    @staticmethod
    def searchsorted(sorted_sequence: Any, values: Any, side: str = "left") -> tf.Tensor:
        values = tf.convert_to_tensor(values)
        return _searchsorted(tf.cast(tf.convert_to_tensor(sorted_sequence), values.dtype), values, side)

    @staticmethod
    def histogram(x: Any, bins: int = 10, range: Any = None) -> tuple[tf.Tensor, tf.Tensor]:
        low, high = (tf.reduce_min(x), tf.reduce_max(x)) if range is None else range
        limits = tf.cast(tf.stack([low, high]), x.dtype)
        # NumPy counts the values inside the range only
        inside = tf.boolean_mask(x, tf.logical_and(x >= limits[0], x <= limits[1]))
        counts = tf.cast(tf.histogram_fixed_width(inside, limits, nbins=bins), tf.int64)
        return counts, tf.linspace(limits[0], limits[1], bins + 1)

    @staticmethod
    def view(x: Any, dtype: Any = None) -> tf.Tensor:
        # NumPy's view: the last axis changes its length by the size ratio
        dtype = tf.as_dtype(DTYPES.native(dtype))
        old, new = x.dtype.size, dtype.size
        if new < old:
            out = tf.bitcast(x, dtype)
            return tf.reshape(out, (*x.shape[:-1], -1))
        if new > old:
            x = tf.reshape(x, (*x.shape[:-1], -1, new // old))
        return tf.bitcast(x, dtype)

    @staticmethod
    def slice(x: Any, slice_config: Any) -> tf.Tensor:
        return x[slice_config]

    @staticmethod
    def set_at(x: tf.Tensor, index: Any, value: Any) -> tf.Tensor:
        # the positions of the entries `index` selects, then a scatter
        positions = tf.reshape(tf.range(x.shape.num_elements(), dtype=tf.int64), x.shape)[index]
        value = tf.broadcast_to(as_tensor(value, x.dtype), tf.shape(positions))
        flat = tf.tensor_scatter_nd_update(
            tf.reshape(x, (-1,)), tf.reshape(positions, (-1, 1)), tf.reshape(value, (-1,))
        )
        return tf.reshape(flat, x.shape)

    @staticmethod
    def unsqueeze(x: Any, axis: Any = None) -> tf.Tensor:
        return tnp.expand_dims(x, axis)

    @staticmethod
    def bincount(x: Any, weights: Any = None, minlength: int = 0, sparse: bool = False) -> tf.Tensor:
        if sparse:
            raise NotImplementedError("Sparse bincount is not supported by TensorflowBackend.")
        if weights is None:
            return tf.math.bincount(x, minlength=minlength, dtype=tf.int64)
        # weighted counts as sums per value (TensorFlow's GPU bincount has no weights)
        n = tf.maximum(tf.cast(tf.reduce_max(x), tf.int64) + 1, minlength) if x.shape.num_elements() else minlength
        return tf.math.unsorted_segment_sum(weights, x, n)

    @staticmethod
    def divide_no_nan(x1: Any, x2: Any) -> tf.Tensor:
        x1, x2 = _operands(x1, x2)
        nonzero = tf.not_equal(x2, 0)
        return tf.where(nonzero, x1 / tf.where(nonzero, x2, tf.ones_like(x2)), tf.zeros_like(x1 / tf.ones_like(x2)))

    @staticmethod
    def trapezoid(y: Any, x: Any = None, dx: float = 1.0, axis: int = -1) -> tf.Tensor:
        axis = axis % y.ndim
        low = tnp.take(y, tf.range(int(y.shape[axis]) - 1), axis=axis)
        high = tnp.take(y, tf.range(1, int(y.shape[axis])), axis=axis)
        if x is None:
            widths = dx
        else:
            widths = tnp.diff(tf.convert_to_tensor(x), axis=-1 if x.ndim == 1 else axis)
            if x.ndim == 1:
                widths = tf.reshape(widths, (-1,) + (1,) * (y.ndim - 1 - axis))
        return tnp.sum(widths * (low + high) / 2, axis=axis)

    @staticmethod
    def flatten(x: Any, start_dim: int = 0, end_dim: int = -1) -> tf.Tensor:
        shape = tuple(x.shape)
        end_dim = end_dim % len(shape) if shape else 0
        return tf.reshape(x, shape[:start_dim] + (-1,) + shape[end_dim + 1:])

    exp2 = tnp.exp2

    @staticmethod
    def vander(x: Any, N: int | None = None, increasing: bool = False) -> tf.Tensor:
        return tf.cast(tnp.vander(x, N, increasing), x.dtype)

    @staticmethod
    def narrow(x: Any, dim: int, start: int, length: int) -> tf.Tensor:
        index = [slice(None)] * x.ndim
        index[dim] = slice(start, start + length)
        return x[tuple(index)]

    @staticmethod
    def unflatten(x: Any, axis: int, sizes: tuple[int, ...]) -> tf.Tensor:
        axis = axis % x.ndim
        shape = tuple(x.shape)
        return tf.reshape(x, shape[:axis] + tuple(sizes) + shape[axis + 1:])

    @staticmethod
    def rfftn(x: Any, s: Any = None, dim: Any = None, norm: Any = None) -> tf.Tensor:
        dims = _fft_dims(x, s, dim)
        sizes = list(s) if s is not None else [int(x.shape[d]) for d in dims]
        inner = _to_end(x, dims)
        out = _RFFT[len(dims)](inner, fft_length=sizes)
        return _from_end(out * _scale(sizes, norm, out.dtype, inverse=False), dims)

    @staticmethod
    def irfftn(x: Any, s: Any = None, dim: Any = None, norm: Any = None) -> tf.Tensor:
        dims = _fft_dims(x, s, dim)
        sizes = list(s) if s is not None else (
            [int(x.shape[d]) for d in dims[:-1]] + [2 * (int(x.shape[dims[-1]]) - 1)])
        inner = _to_end(x, dims)
        out = _IRFFT[len(dims)](inner, fft_length=sizes)
        return _from_end(out * _scale(sizes, norm, out.dtype, inverse=True), dims)

    @staticmethod
    def fftshift(x: Any, dim: Any = None) -> tf.Tensor:
        return tf.signal.fftshift(x, axes=dim)

    @staticmethod
    def ifftshift(x: Any, dim: Any = None) -> tf.Tensor:
        return tf.signal.ifftshift(x, axes=dim)

    # Not provided, as in torch: windows, cross-correlation of sequences,
    # and vectorize, which wraps Python functions.
    bartlett = Unsupported()
    blackman = Unsupported()
    hamming = Unsupported()
    hanning = Unsupported()
    kaiser = Unsupported()
    correlate = Unsupported()
    vectorize = Unsupported()


def _device_of(x: Any, device: Device | str | None) -> str:
    """The TensorFlow device of `device`, or that of `x` if None."""
    if device is not None:
        return get_tf_device(device)
    return getattr(x, "device", "") or ""


def _operands(x1: Any, x2: Any) -> tuple[tf.Tensor, tf.Tensor]:
    """Both operands as tensors; a Python number takes the other's dtype."""
    if not isinstance(x1, tf.Tensor):
        x1 = as_tensor(x1, x2.dtype)
    if not isinstance(x2, tf.Tensor):
        x2 = as_tensor(x2, x1.dtype)
    return x1, x2


def _kept(result: tf.Tensor, x: Any, axis: Any, keepdims: bool) -> tf.Tensor:
    """`result` of a reduction of x along `axis`, with the axis kept as 1 if `keepdims`."""
    if not keepdims:
        return result
    if axis is None:
        return tf.reshape(result, (1,) * x.ndim)
    return tf.expand_dims(result, axis)


def _fraction(percent: Any) -> Any:
    """Percentages as fractions, in float64 where they are Python numbers."""
    return percent / 100 if isinstance(percent, tf.Tensor) else np.asarray(percent, np.float64) / 100


def _searchsorted(sequence: tf.Tensor, values: tf.Tensor, side: str) -> tf.Tensor:
    """The positions of `values` (any shape) in the 1-D `sequence`."""
    flat = tf.reshape(values, (1, -1))
    positions = tf.searchsorted(sequence[None], flat, side=side, out_type=tf.int64)
    return tf.reshape(positions, tf.shape(values))


def _nan_reduced(reduce, neutral, x, axis, keepdims):
    """`reduce` of x without its NaNs; NaN where there is nothing else."""
    nan = tf.math.is_nan(x)
    reduced = reduce(tf.where(nan, as_tensor(neutral, x.dtype), x), axis=axis, keepdims=keepdims)
    only_nan = tnp.all(nan, axis=axis, keepdims=keepdims)
    return tf.where(only_nan, as_tensor(np.nan, x.dtype), reduced)


def _quantile(x, q, axis, method, keepdims, ignore_nan):
    """NumPy's quantiles of x along `axis` (all axes if None); with
    `ignore_nan`, of the values that are no NaN."""
    q = q if isinstance(q, tf.Tensor) else tf.constant(np.asarray(q, np.float64))
    dtype = x.dtype if x.dtype.is_floating else tf.float64
    x = tf.cast(x, dtype)
    if axis is None:
        moved, kept_shape = tf.reshape(x, (-1,)), (1,) * x.ndim
    else:
        axis = axis % x.ndim
        moved = tnp.moveaxis(x, axis, -1)
        kept_shape = tuple(1 if a == axis else s for a, s in enumerate(x.shape))
    nan = tf.math.is_nan(moved)
    if ignore_nan:
        # NaNs last, counted out
        values = tf.sort(tf.where(nan, as_tensor(np.inf, dtype), moved), axis=-1)
        count = tf.reduce_sum(tf.cast(tf.logical_not(nan), dtype), axis=-1, keepdims=True)
    else:
        values = tf.sort(moved, axis=-1)
        count = tf.fill(tf.concat([tf.shape(moved)[:-1], [1]], 0), tf.cast(tf.shape(moved)[-1], dtype))
    qs = tf.reshape(tf.cast(q, dtype), (-1,))
    position = (count - 1) * qs  # (..., len(q))
    low, high = tf.floor(position), tf.math.ceil(position)
    if method == "lower":
        position = low
    elif method == "higher":
        position = high
    elif method == "nearest":
        position = tf.round(position)
    last = tf.shape(values)[-1] - 1

    def at(p):
        index = tf.clip_by_value(tf.cast(p, tf.int32), 0, tf.maximum(last, 0))
        return tf.gather(values, index, batch_dims=values.shape.rank - 1)

    if method == "midpoint":
        result = (at(low) + at(high)) / 2
    elif method == "linear":
        fraction = position - low
        result = at(low) + (at(high) - at(low)) * fraction
    else:
        result = at(position)
    if ignore_nan:
        result = tf.where(count > 0, result, as_tensor(np.nan, dtype))
    # (..., len(q)) to (len(q), ...), as NumPy
    result = tnp.moveaxis(result, -1, 0)
    if keepdims:
        result = tf.reshape(result, (-1,) + kept_shape)
    if q.shape.rank == 0:
        result = result[0]
    return result


_RFFT = {1: tf.signal.rfft, 2: tf.signal.rfft2d, 3: tf.signal.rfft3d}
_IRFFT = {1: tf.signal.irfft, 2: tf.signal.irfft2d, 3: tf.signal.irfft3d}


def _fft_dims(x, s, dim) -> list[int]:
    """The axes of an n-dimensional FFT: `dim`, else the last len(s), else all."""
    if dim is None:
        dims = list(range(x.ndim))[-len(s):] if s is not None else list(range(x.ndim))
    else:
        dims = [d % x.ndim for d in (dim if isinstance(dim, (tuple, list)) else [dim])]
    if len(dims) > 3:
        raise ValueError("TensorflowBackend computes FFTs over at most 3 axes.")
    return dims


def _to_end(x, dims):
    rest = [a for a in range(x.ndim) if a not in dims]
    return tf.transpose(x, rest + list(dims))


def _from_end(x, dims):
    rest = [a for a in range(x.ndim) if a not in dims]
    order = rest + list(dims)
    return tf.transpose(x, [order.index(a) for a in range(x.ndim)])


def _scale(sizes, norm, dtype, inverse):
    """The factor turning TensorFlow's normalization (none forward, 1/n
    inverse) into `norm`."""
    n = float(np.prod(sizes))
    factor = {
        (None, False): 1.0, ("backward", False): 1.0, ("forward", False): 1 / n, ("ortho", False): n ** -0.5,
        (None, True): 1.0, ("backward", True): 1.0, ("forward", True): n, ("ortho", True): n ** 0.5,
    }[(norm, inverse)]
    return as_tensor(factor, dtype)
