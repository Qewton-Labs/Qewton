import numpy as np
from typing import Any
import torch
import math
from qewton.backends.math import MathBackend
from qewton.backends.unsupported import Unsupported
from qewton.backends.torch.device import get_torch_device
from qewton.config.devices import Device, cpu


from qewton.backends.torch.dtypes import DTYPES


class TorchMathBackend(MathBackend[torch.Tensor]):
    # Arithmetic Operations (Direct assignment works for positional-only)
    add = torch.add
    subtract = torch.subtract
    multiply = torch.multiply
    divide = torch.divide
    true_divide = torch.true_divide
    floor_divide = torch.floor_divide
    power = torch.pow
    mod = torch.remainder
    fmod = torch.fmod
    # Unary operations
    negative = torch.neg
    square = torch.square
    sqrt = torch.sqrt
    abs = torch.abs
    absolute = torch.abs
    fabs = torch.abs
    sign = torch.sign

    # Exponential and Logarithmic
    exp = torch.exp
    exp2 = torch.exp2
    expm1 = torch.expm1
    # Logarithmic
    log = torch.log
    log2 = torch.log2
    log10 = torch.log10
    log1p = torch.log1p

    # Trigonometric
    sin = torch.sin
    cos = torch.cos
    tan = torch.tan
    arcsin = torch.asin
    arccos = torch.acos
    arctan = torch.atan

    @staticmethod
    def arctan2(x1: Any, x2: Any) -> torch.Tensor:
        return torch.atan2(*_operands(x1, x2))

    sinh = torch.sinh
    cosh = torch.cosh
    tanh = torch.tanh
    arcsinh = torch.asinh
    arccosh = torch.acosh
    arctanh = torch.atanh

    @staticmethod
    def hypot(x1: Any, x2: Any) -> torch.Tensor:
        return torch.hypot(*_operands(x1, x2))

    deg2rad = torch.deg2rad
    rad2deg = torch.rad2deg

    # Rounding and Comparison
    ceil = torch.ceil
    floor = torch.floor
    round = torch.round
    trunc = torch.trunc

    @staticmethod
    def maximum(x1: Any, x2: Any) -> torch.Tensor:
        return torch.maximum(*_operands(x1, x2))

    @staticmethod
    def minimum(x1: Any, x2: Any) -> torch.Tensor:
        return torch.minimum(*_operands(x1, x2))

    @staticmethod
    def fmax(x1: Any, x2: Any) -> torch.Tensor:
        return torch.fmax(*_operands(x1, x2))

    @staticmethod
    def fmin(x1: Any, x2: Any) -> torch.Tensor:
        return torch.fmin(*_operands(x1, x2))

    clip = torch.clamp
    real = torch.real

    # Fourier transform
    rfftn = torch.fft.rfftn
    irfftn = torch.fft.irfftn
    fftshift = torch.fft.fftshift
    ifftshift = torch.fft.ifftshift

    @staticmethod
    def delete(x: torch.Tensor, obj: Any, axis: int | None = None) -> torch.Tensor:
        if isinstance(obj, int):
            obj = [obj]

        if axis is None:
            x = x.flatten()
            mask = torch.ones(x.numel(), dtype=torch.bool, device=x.device)
            mask[obj] = False
            return x[mask]

        mask = torch.ones(x.shape[axis], dtype=torch.bool, device=x.device)
        mask[obj] = False

        keep = torch.nonzero(mask, as_tuple=True)[0]
        return x.index_select(axis, keep)

    @staticmethod
    def count_nonzero(x: Any, axis: Any = None) -> torch.Tensor:
        return torch.count_nonzero(x, dim=axis)

    @staticmethod
    def nonzero(x: Any) -> torch.Tensor:
        return torch.nonzero(x, as_tuple=True)

    @staticmethod
    def where(condition: Any, x1: Any = None, x2: Any = None) -> torch.Tensor:
        if x1 is None and x2 is None:
            return torch.where(condition)
        if x1 is not None and x2 is None:
            x2 = 0
        return torch.where(condition, x1, x2)

    @staticmethod
    def ptp(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        if axis is None:
            return torch.max(x) - torch.min(x)
        return torch.amax(x, dim=axis, keepdim=keepdims) - torch.amin(
            x, dim=axis, keepdim=keepdims
        )

    equal = torch.eq
    not_equal = torch.ne
    greater = torch.gt
    greater_equal = torch.ge
    less = torch.lt
    less_equal = torch.le
    isnan = torch.isnan
    isinf = torch.isinf
    isfinite = torch.isfinite
    nan_to_num = torch.nan_to_num

    @staticmethod
    def nanmedian(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        if axis is None:
            return torch.nanquantile(x.reshape(-1), 0.5)
        return torch.nanquantile(x, 0.5, dim=axis, keepdim=keepdims)

    @staticmethod
    def unique(
        x: torch.Tensor,
        sorted: bool = True,
        return_index: bool = False,
        return_inverse: bool = False,
        return_counts: bool = False,
        axis: int | None = None,
    ) -> Any:
        out = torch.unique(
            x,
            sorted=sorted,
            return_inverse=return_index or return_inverse,
            return_counts=return_counts,
            dim=axis,
        )
        inverse: torch.Tensor = torch.zeros((1, 1))
        if return_index or return_inverse:
            uniques, inverse = out[:2]
            rest = out[2:]
        elif return_counts:
            uniques, rest = out[0], out[1:]
        else:
            uniques = out
            rest = ()

        result = [uniques]

        if return_index:
            n_unique = uniques.shape[0] if axis is not None else uniques.numel()

            # First occurrence index for each unique value.
            first_idx = torch.full(
                (n_unique,),
                inverse.numel(),
                dtype=torch.long,
                device=x.device,
            )

            positions = torch.arange(
                inverse.numel(),
                device=x.device,
                dtype=torch.long,
            )

            # Scatter-reduce amin gives the first occurrence.
            first_idx.scatter_reduce_(
                0,
                inverse.reshape(-1),
                positions,
                reduce="amin",
                include_self=True,
            )

            result.append(first_idx)

        if return_inverse:
            result.append(inverse)

        if return_counts:
            result.append(rest[-1])

        return result[0] if len(result) == 1 else tuple(result)

    @staticmethod
    def median(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        if axis is None:
            return torch.quantile(x.reshape(-1), 0.5)
        return torch.quantile(x, 0.5, dim=axis, keepdim=keepdims)

    @staticmethod
    def nansum(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        return torch.nansum(x, dim=axis, keepdim=keepdims)

    @staticmethod
    def nanmean(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        if axis is None:
            return torch.nanmean(x)
        return torch.nanmean(x, dim=axis, keepdim=keepdims)

    @staticmethod
    def nanmin(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        mask = torch.isnan(x)

        if axis is None:
            if torch.all(mask):
                raise ValueError("All-NaN slice encountered")

            return torch.min(torch.where(mask, float("inf"), x))

        if torch.any(torch.all(mask, dim=axis)):
            raise ValueError("All-NaN slice encountered")

        return torch.min(
            torch.where(mask, float("inf"), x), dim=axis, keepdim=keepdims
        ).values

    @staticmethod
    def nanmax(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        mask = torch.isnan(x)

        if axis is None:
            if torch.all(mask):
                raise ValueError("All-NaN slice encountered")

            return torch.max(torch.where(mask, -float("inf"), x))

        if torch.any(torch.all(mask, dim=axis)):
            raise ValueError("All-NaN slice encountered")

        return torch.max(
            torch.where(mask, -float("inf"), x), dim=axis, keepdim=keepdims
        ).values

    @staticmethod
    def nanargmax(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        mask = torch.isnan(x)

        if axis is None:
            if torch.all(mask):
                raise ValueError("All-NaN slice encountered")

            return torch.argmax(torch.nan_to_num(x, nan=-float("inf")))

        if torch.any(torch.all(mask, dim=axis)):
            raise ValueError("All-NaN slice encountered")

        return torch.argmax(
            torch.nan_to_num(x, nan=-float("inf")), dim=axis, keepdim=keepdims
        )

    @staticmethod
    def nanargmin(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        mask = torch.isnan(x)

        if axis is None:
            if torch.all(mask):
                raise ValueError("All-NaN slice encountered")

            return torch.argmin(torch.nan_to_num(x, nan=float("inf")))

        if torch.any(torch.all(mask, dim=axis)):
            raise ValueError("All-NaN slice encountered")

        return torch.argmin(
            torch.nan_to_num(x, nan=float("inf")), dim=axis, keepdim=keepdims
        )

    @staticmethod
    def isclose(
        x1: Any,
        x2: Any,
        rtol: float = 0.00001,
        atol: float = 1e-8,
        equal_nan: bool = False,
    ) -> torch.Tensor:
        return torch.isclose(x1, x2, rtol=rtol, atol=atol, equal_nan=equal_nan)

    @staticmethod
    def allclose(
        x1: Any,
        x2: Any,
        rtol: float = 0.00001,
        atol: float = 1e-8,
        equal_nan: bool = False,
    ) -> torch.Tensor:
        return torch.allclose(x1, x2, rtol=rtol, atol=atol, equal_nan=equal_nan)

    # Reductions (Translating keyword names axis -> dim, keepdims -> keepdim)
    @staticmethod
    def sum(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        return torch.sum(x, dim=axis, keepdim=keepdims)

    @staticmethod
    def mean(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        return torch.mean(x, dim=axis, keepdim=keepdims)

    @staticmethod
    def prod(
        x: Any, axis: Any = None, keepdims: bool = False, dtype: Any = None
    ) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        if axis is None:
            return torch.prod(x, dtype=dtype)
        return torch.prod(x, dim=axis, keepdim=keepdims, dtype=dtype)

    @staticmethod
    def std(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        return torch.std(x, dim=axis, keepdim=keepdims, correction=0)

    @staticmethod
    def var(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        return torch.var(x, dim=axis, keepdim=keepdims, correction=0)

    @staticmethod
    def all(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        return torch.all(x, dim=axis, keepdim=keepdims)

    @staticmethod
    def any(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        return torch.any(x, dim=axis, keepdim=keepdims)

    @staticmethod
    def amax(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        return torch.amax(x, dim=axis, keepdim=keepdims)

    @staticmethod
    def amin(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        return torch.amin(x, dim=axis, keepdim=keepdims)

    @staticmethod
    def max(
        x: Any, axis: Any = None, keepdims: bool = False, initial: Any = None
    ) -> torch.Tensor:
        # Using amax for reduction to match NumPy/Keras behavior
        res = torch.amax(x, dim=axis, keepdim=keepdims)
        return (
            torch.maximum(res, torch.tensor(initial, device=res.device))
            if initial is not None
            else res
        )

    @staticmethod
    def min(
        x: Any, axis: Any = None, keepdims: bool = False, initial: Any = None
    ) -> torch.Tensor:
        res = torch.amin(x, dim=axis, keepdim=keepdims)
        return (
            torch.minimum(res, torch.tensor(initial, device=res.device))
            if initial is not None
            else res
        )

    # Matrix Operations
    @staticmethod
    def identity(n: int, dtype: Any = None) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        return torch.eye(n, dtype=dtype)

    @staticmethod
    def diag(x: Any, k: int = 0) -> torch.Tensor:
        return torch.diag(x, diagonal=k)

    @staticmethod
    def diagonal(x: Any, offset: int = 0, axis1: int = 0, axis2: int = 1) -> torch.Tensor:
        return torch.diagonal(x, offset=offset, dim1=axis1, dim2=axis2)

    matmul = torch.matmul

    @staticmethod
    def dot(x1: Any, x2: Any) -> torch.Tensor:
        if x1.ndim == 0 or x2.ndim == 0:
            return x1 * x2
        return torch.tensordot(x1, x2, dims=([-1], [-2 if x2.ndim > 1 else -1]))

    @staticmethod
    def vdot(x: Any, y: Any) -> torch.Tensor:
        return torch.sum(torch.conj(x).reshape(-1) * y.reshape(-1))

    inner = torch.inner
    cross = torch.linalg.cross
    diff = torch.diff
    outer = torch.outer
    kron = torch.kron

    @staticmethod
    def tensordot(x1: Any, x2: Any, axes: Any = 2) -> torch.Tensor:
        return torch.tensordot(x1, x2, dims=axes)

    einsum = torch.einsum

    @staticmethod
    def bincount(
        x: Any, weights: Any = None, minlength: int = 0, sparse: bool = False
    ) -> torch.Tensor:
        if sparse:
            raise NotImplementedError("Sparse bincount is not supported by TorchBackend.")
        return torch.bincount(x, weights=weights, minlength=minlength)

    @staticmethod
    def cumsum(x: Any, axis: Any = None, dtype: Any = None) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        if axis is None:
            x, axis = x.reshape(-1), 0
        return torch.cumsum(x, dim=axis, dtype=dtype)

    @staticmethod
    def cumprod(x: Any, axis: Any = None, dtype: Any = None) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        if axis is None:
            x, axis = x.reshape(-1), 0
        return torch.cumprod(x, dim=axis, dtype=dtype)

    @staticmethod
    def take(x: Any, indices: Any, axis: Any = None) -> torch.Tensor:
        if axis is None:
            return torch.take(x, torch.as_tensor(indices))
        return torch.index_select(x, axis, torch.as_tensor(indices))

    @staticmethod
    def triu(x: Any, k: int = 0) -> torch.Tensor:
        return torch.triu(x, diagonal=k)

    @staticmethod
    def tril(x: Any, k: int = 0) -> torch.Tensor:
        return torch.tril(x, diagonal=k)

    @staticmethod
    def trace(x: Any, offset: int = 0, axis1: int = 0, axis2: int = 1) -> torch.Tensor:
        return torch.diagonal(x, offset=offset, dim1=axis1, dim2=axis2).sum(dim=-1)

    # Factory Methods
    @staticmethod
    def meshgrid(*x: Any, indexing: str = "xy") -> tuple[torch.Tensor, ...]:
        return torch.meshgrid(*x, indexing=indexing)

    @staticmethod
    def zeros(shape: Any, dtype: Any = None, device: Device | str = cpu) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        return torch.zeros(shape, dtype=dtype, device=get_torch_device(device))

    @staticmethod
    def ones(shape: Any, dtype: Any = None, device: Device | str = cpu) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        return torch.ones(shape, dtype=dtype, device=get_torch_device(device))

    @staticmethod
    def zeros_like(
        x: torch.Tensor, dtype: Any = None, device: Device | str | None = None
    ) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        return torch.zeros_like(x, dtype=dtype, device=_device_or_none(device))

    @staticmethod
    def ones_like(
        x: torch.Tensor, dtype: Any = None, device: Device | str | None = None
    ) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        return torch.ones_like(x, dtype=dtype, device=_device_or_none(device))

    @staticmethod
    def empty(shape: Any, dtype: Any = None, device: Device | str = cpu) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        return torch.empty(shape, dtype=dtype, device=get_torch_device(device))

    @staticmethod
    def empty_like(
        x: Any, dtype: Any = None, device: Device | str | None = None
    ) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        return torch.empty_like(x, dtype=dtype, device=_device_or_none(device))

    @staticmethod
    def full(
        shape: Any, fill_value: Any, dtype: Any = None, device: Device | str = cpu
    ) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        if isinstance(shape, int):
            shape = (shape,)
        return torch.full(shape, fill_value, dtype=dtype, device=get_torch_device(device))

    @staticmethod
    def full_like(
        x: Any, fill_value: Any, dtype: Any = None, device: Device | str | None = None
    ) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        return torch.full_like(x, fill_value, dtype=dtype, device=_device_or_none(device))

    @staticmethod
    def eye(
        N: int,
        M: int | None = None,
        k: int = 0,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        columns = N if M is None else M
        if k == 0:
            return torch.eye(N, columns, dtype=dtype, device=get_torch_device(device))
        ones = torch.ones(N, columns, dtype=dtype, device=get_torch_device(device))
        return ones.triu(k).tril(k)

    @staticmethod
    def arange(
        start: Any,
        stop: Any = None,
        step: Any = None,
        dtype: Any = None,
        device: Device | str = cpu,
    ) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        if stop is None:
            return torch.arange(start, dtype=dtype, device=get_torch_device(device))
        if step is None:
            return torch.arange(start, stop, dtype=dtype, device=get_torch_device(device))
        return torch.arange(
            start, stop, step, dtype=dtype, device=get_torch_device(device)
        )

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
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        dtype = DTYPES.native(dtype)
        device_torch = get_torch_device(device)
        if not endpoint and num > 0:
            step = (stop - start) / num
            res = torch.linspace(
                start, stop - step, num, dtype=dtype, device=device_torch
            )
        else:
            res = torch.linspace(start, stop, num, dtype=dtype, device=device_torch)
        if retstep:
            actual_step = (
                (stop - start) / (num - 1)
                if endpoint and num > 1
                else (stop - start) / num
            )
            return res, torch.tensor(actual_step, device=device_torch)
        return res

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
    ) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        device_torch = get_torch_device(device)
        if not endpoint and num > 0:
            step = (stop - start) / num
            return torch.logspace(
                start, stop - step, num, base=base, dtype=dtype, device=device_torch
            )
        return torch.logspace(
            start, stop, num, base=base, dtype=dtype, device=device_torch
        )

    # Array Manipulation
    @staticmethod
    def reshape(x: Any, shape: Any) -> torch.Tensor:
        if isinstance(shape, int):
            return torch.reshape(x, (shape,))
        return torch.reshape(x, shape)

    @staticmethod
    def flatten(x: Any, start_dim: int = 0, end_dim: int = -1) -> torch.Tensor:
        return torch.flatten(x, start_dim=start_dim, end_dim=end_dim)

    @staticmethod
    def unflatten(x: Any, axis: int, sizes: tuple[int, ...]) -> torch.Tensor:
        return torch.unflatten(x, dim=axis, sizes=sizes)

    copy = torch.clone
    squeeze = torch.squeeze
    unsqueeze = torch.unsqueeze
    ravel = torch.ravel
    moveaxis = torch.moveaxis
    swapaxes = torch.swapaxes
    narrow = torch.narrow

    @staticmethod
    def shape(x: torch.Tensor):
        return x.shape

    @staticmethod
    def append(x1: Any, x2: Any, axis: Any = None) -> torch.Tensor:
        if axis is None:
            axis = 0
        return torch.concat([x1, x2], dim=axis)

    @staticmethod
    def flip(x: Any, axis: Any = None) -> torch.Tensor:
        if isinstance(axis, int):
            axis = (axis,)
        if axis is None:
            axis = tuple(range(x.ndim))
        return torch.flip(x, dims=axis)

    @staticmethod
    def roll(x: Any, shift: Any, axis: Any = None) -> torch.Tensor:
        return torch.roll(x, shifts=shift, dims=axis)

    rot90 = torch.rot90

    @staticmethod
    def size(x: Any) -> int:
        return math.prod(x.shape)

    @staticmethod
    def ndim(x: Any) -> int:
        return len(x.shape)

    @staticmethod
    def tile(x: Any, repeats: Any) -> torch.Tensor:
        if isinstance(repeats, int):
            return torch.tile(x, (repeats,))
        return torch.tile(x, dims=repeats)

    repeat = torch.repeat_interleave
    broadcast_to = torch.broadcast_to

    @staticmethod
    def concatenate(tensors: Any, axis: int = 0) -> torch.Tensor:
        return torch.cat(tensors, dim=axis)

    @staticmethod
    def vmap(f: Any, in_axes: tuple, out_axes: int = 0) -> Any:
        return torch.func.vmap(
            f, in_dims=tuple(in_axes), out_dims=out_axes, randomness="different"
        )

    @staticmethod
    def stack(tensors: Any, axis: int = 0) -> torch.Tensor:
        return torch.stack(tensors, dim=axis)

    @staticmethod
    def split(
        x: Any, indices_or_sections: Any, axis: int = 0
    ) -> tuple[torch.Tensor, ...]:
        length = x.shape[axis]
        if isinstance(indices_or_sections, int):
            if length % indices_or_sections:
                raise ValueError("array split does not result in an equal division")
            return torch.split(x, length // indices_or_sections, dim=axis)
        bounds = [0] + [min(int(i), length) for i in indices_or_sections] + [length]
        return torch.split(
            x, [max(b - a, 0) for a, b in zip(bounds[:-1], bounds[1:])], dim=axis
        )

    vstack = torch.vstack
    hstack = torch.hstack
    dstack = torch.dstack
    reciprocal = torch.reciprocal

    @staticmethod
    def slice(x: Any, slice_config: Any) -> torch.Tensor:
        return x[slice_config]

    @staticmethod
    def set_at(x: torch.Tensor, index: Any, value: Any) -> torch.Tensor:
        x[index] = value
        return x

    @staticmethod
    def expand_dims(x: Any, axis: Any) -> torch.Tensor:
        return torch.unsqueeze(x, dim=axis)

    @staticmethod
    def transpose(x: Any, axes: Any = None) -> torch.Tensor:
        if axes is None:
            return x.T
        return torch.permute(x, dims=axes)

    @staticmethod
    def pad(
        x: Any, pad_width: Any, mode: str = "constant", constant_values: Any = None
    ) -> torch.Tensor:
        pad = []
        for before, after in reversed(_pad_widths(pad_width, x.ndim)):
            pad.extend([before, after])
        if constant_values is None:
            constant_values = 0

        torch_mode = {
            "constant": "constant",
            "reflect": "reflect",
            "edge": "replicate",
            "wrap": "circular",
        }[mode]

        return torch.nn.functional.pad(
            x, tuple(pad), mode=torch_mode, value=constant_values
        )

    # Other Utility
    @staticmethod
    def sort(x: Any, axis: int = -1) -> torch.Tensor:
        return torch.sort(x, dim=axis).values

    @staticmethod
    def argsort(x: Any, axis: int = -1) -> torch.Tensor:
        return torch.argsort(x, dim=axis)

    @staticmethod
    def argmax(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        return torch.argmax(x, dim=axis, keepdim=keepdims)

    @staticmethod
    def argmin(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        return torch.argmin(x, dim=axis, keepdim=keepdims)

    # Logic methods:
    logical_not = torch.logical_not
    logical_and = torch.logical_and
    logical_or = torch.logical_or
    logical_xor = torch.logical_xor

    # Elementwise
    angle = torch.angle
    conj = torch.conj_physical
    conjugate = torch.conj_physical
    i0 = torch.special.i0
    isneginf = torch.isneginf
    isposinf = torch.isposinf
    signbit = torch.signbit
    sinc = torch.sinc

    @staticmethod
    def logaddexp(x1: Any, x2: Any) -> torch.Tensor:
        return torch.logaddexp(*_operands(x1, x2))

    @staticmethod
    def logaddexp2(x1: Any, x2: Any) -> torch.Tensor:
        return torch.logaddexp2(*_operands(x1, x2))

    @staticmethod
    def nextafter(x1: Any, x2: Any) -> torch.Tensor:
        return torch.nextafter(*_operands(x1, x2))

    gcd = torch.gcd
    lcm = torch.lcm
    bitwise_and = torch.bitwise_and
    bitwise_or = torch.bitwise_or
    bitwise_xor = torch.bitwise_xor
    bitwise_not = torch.bitwise_not
    bitwise_invert = torch.bitwise_not
    left_shift = torch.bitwise_left_shift
    bitwise_left_shift = torch.bitwise_left_shift
    right_shift = torch.bitwise_right_shift
    bitwise_right_shift = torch.bitwise_right_shift

    @staticmethod
    def cbrt(x: Any) -> torch.Tensor:
        return torch.sign(x) * torch.abs(x) ** (1 / 3)

    @staticmethod
    def imag(x: Any) -> torch.Tensor:
        return x.imag if x.is_complex() else torch.zeros_like(x)

    @staticmethod
    def isreal(x: Any) -> torch.Tensor:
        return x.imag == 0 if x.is_complex() else torch.ones_like(x, dtype=torch.bool)

    @staticmethod
    def heaviside(x1: Any, x2: Any) -> torch.Tensor:
        return torch.heaviside(*_operands(x1, x2))

    @staticmethod
    def ldexp(x1: Any, x2: Any) -> torch.Tensor:
        return torch.ldexp(x1, x2).to(x1.dtype)

    @staticmethod
    def divide_no_nan(x1: Any, x2: Any) -> torch.Tensor:
        x1, x2 = _operands(x1, x2)
        nonzero = x2 != 0
        return torch.where(
            nonzero,
            x1 / torch.where(nonzero, x2, torch.ones_like(x2)),
            torch.zeros_like(x1),
        )

    # Reductions
    @staticmethod
    def average(x: Any, axis: Any = None, weights: Any = None) -> torch.Tensor:
        if weights is None:
            return torch.mean(x) if axis is None else torch.mean(x, dim=axis)
        if axis is None:
            return torch.sum(x * weights) / torch.sum(weights)
        shape = [1] * x.ndim
        shape[axis] = -1
        return torch.sum(x * weights.reshape(shape), dim=axis) / torch.sum(weights)

    @staticmethod
    def quantile(
        x: Any, q: Any, axis: Any = None, method: str = "linear", keepdims: bool = False
    ) -> torch.Tensor:
        if axis is None:
            x = x.reshape(-1)
        return torch.quantile(x, q, dim=axis, keepdim=keepdims, interpolation=method)

    @staticmethod
    def nanquantile(
        x: Any, q: Any, axis: Any = None, method: str = "linear", keepdims: bool = False
    ) -> torch.Tensor:
        if axis is None:
            x = x.reshape(-1)
        return torch.nanquantile(x, q, dim=axis, keepdim=keepdims, interpolation=method)

    @staticmethod
    def percentile(
        x: Any, q: Any, axis: Any = None, method: str = "linear", keepdims: bool = False
    ) -> torch.Tensor:
        return TorchMathBackend.quantile(x, q / 100, axis, method, keepdims)

    @staticmethod
    def nanpercentile(
        x: Any, q: Any, axis: Any = None, method: str = "linear", keepdims: bool = False
    ) -> torch.Tensor:
        return TorchMathBackend.nanquantile(x, q / 100, axis, method, keepdims)

    @staticmethod
    def nanprod(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        x = torch.where(torch.isnan(x), torch.ones_like(x), x)
        return (
            torch.prod(x) if axis is None else torch.prod(x, dim=axis, keepdim=keepdims)
        )

    @staticmethod
    def nanvar(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        mean = torch.nanmean(x, dim=axis, keepdim=True)
        return torch.nanmean((x - mean) ** 2, dim=axis, keepdim=keepdims)

    @staticmethod
    def nanstd(x: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
        return torch.sqrt(TorchMathBackend.nanvar(x, axis, keepdims))

    @staticmethod
    def nancumsum(x: Any, axis: Any = None, dtype: Any = None) -> torch.Tensor:
        return TorchMathBackend.cumsum(
            torch.nan_to_num(x, nan=0.0, posinf=float("inf"), neginf=-float("inf")),
            axis,
            dtype,
        )

    @staticmethod
    def nancumprod(x: Any, axis: Any = None, dtype: Any = None) -> torch.Tensor:
        return TorchMathBackend.cumprod(
            torch.where(torch.isnan(x), torch.ones_like(x), x), axis, dtype
        )

    @staticmethod
    def bincount(
        x: Any, weights: Any = None, minlength: int = 0, sparse: bool = False
    ) -> torch.Tensor:
        """`torch.bincount`; on CUDA with deterministic algorithms, which it
        lacks there, as an accumulating `index_put_` (deterministic)."""
        if not (x.is_cuda and torch.are_deterministic_algorithms_enabled()):
            return torch.bincount(x, weights=weights, minlength=minlength)
        length = max(minlength, int(x.max()) + 1 if x.numel() else 0)
        values = torch.ones_like(x) if weights is None else weights
        counts = torch.zeros(length, dtype=values.dtype, device=x.device)
        return counts.index_put_((x,), values, accumulate=True)

    @staticmethod
    def corrcoef(x: Any) -> torch.Tensor:
        return torch.corrcoef(x)

    # Arrangement
    fliplr = torch.fliplr
    flipud = torch.flipud

    @staticmethod
    def diagflat(x: Any, k: int = 0) -> torch.Tensor:
        return torch.diagflat(x, offset=k)

    @staticmethod
    def take_along_axis(x: Any, indices: Any, axis: Any = None) -> torch.Tensor:
        return torch.take_along_dim(
            x, torch.as_tensor(indices, device=x.device), dim=axis
        )

    @staticmethod
    def array_split(
        x: Any, indices_or_sections: Any, axis: int = 0
    ) -> tuple[torch.Tensor, ...]:
        if isinstance(indices_or_sections, int):
            length, sections = x.shape[axis], indices_or_sections
            sizes = [length // sections + 1] * (length % sections) + [
                length // sections
            ] * (sections - length % sections)
            return torch.split(x, sizes, dim=axis)
        return TorchMathBackend.split(x, indices_or_sections, axis)

    @staticmethod
    def hsplit(x: Any, indices_or_sections: Any) -> tuple[torch.Tensor, ...]:
        return TorchMathBackend.split(x, indices_or_sections, axis=1 if x.ndim > 1 else 0)

    @staticmethod
    def vsplit(x: Any, indices_or_sections: Any) -> tuple[torch.Tensor, ...]:
        return TorchMathBackend.split(x, indices_or_sections, axis=0)

    @staticmethod
    def dsplit(x: Any, indices_or_sections: Any) -> tuple[torch.Tensor, ...]:
        return TorchMathBackend.split(x, indices_or_sections, axis=2)

    @staticmethod
    def view(x: Any, dtype: Any = None) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        return x if dtype is None else x.view(dtype)

    # Search and sets
    @staticmethod
    def isin(
        x1: Any, x2: Any, assume_unique: bool = False, invert: bool = False
    ) -> torch.Tensor:
        return torch.isin(
            x1,
            torch.as_tensor(x2, device=x1.device),
            assume_unique=assume_unique,
            invert=invert,
        )

    @staticmethod
    def searchsorted(
        sorted_sequence: Any, values: Any, side: str = "left"
    ) -> torch.Tensor:
        sequence = torch.as_tensor(
            sorted_sequence, dtype=values.dtype, device=values.device
        )
        return torch.searchsorted(sequence, values, side=side)

    @staticmethod
    def digitize(x: Any, bins: Any) -> torch.Tensor:
        return torch.bucketize(
            x, torch.as_tensor(bins, dtype=x.dtype, device=x.device), right=True
        )

    @staticmethod
    def unravel_index(indices: Any, shape: Any) -> tuple[torch.Tensor, ...]:
        return torch.unravel_index(torch.as_tensor(indices), shape)

    @staticmethod
    def select(condlist: Any, choicelist: Any, default: Any = 0) -> torch.Tensor:
        result = torch.full_like(choicelist[0], default)
        for condition, choice in reversed(list(zip(condlist, choicelist))):
            result = torch.where(condition, choice, result)
        return result

    # Creation and linear algebra
    @staticmethod
    def geomspace(
        start: Any,
        stop: Any,
        num: int = 50,
        endpoint: bool = True,
        dtype: Any = None,
        axis: int = 0,
    ) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        stop_exponent = (
            math.log10(stop)
            if endpoint
            else math.log10(start)
            + (math.log10(stop) - math.log10(start)) * (num - 1) / num
        )
        return torch.logspace(math.log10(start), stop_exponent, num, dtype=dtype)

    @staticmethod
    def tri(N: int, M: int | None = None, k: int = 0, dtype: Any = None) -> torch.Tensor:
        dtype = DTYPES.native(dtype)
        return torch.tril(torch.ones(N, N if M is None else M, dtype=dtype), diagonal=k)

    @staticmethod
    def vander(x: Any, N: int | None = None, increasing: bool = False) -> torch.Tensor:
        return torch.vander(x, N=N, increasing=increasing)

    @staticmethod
    def trapezoid(y: Any, x: Any = None, dx: float = 1.0, axis: int = -1) -> torch.Tensor:
        if x is None:
            return torch.trapezoid(y, dx=dx, dim=axis)
        return torch.trapezoid(y, x, dim=axis)

    @staticmethod
    def slogdet(x: Any) -> tuple[torch.Tensor, torch.Tensor]:
        sign, logabsdet = torch.linalg.slogdet(x)
        return sign, logabsdet

    @staticmethod
    def argpartition(x: Any, kth: int, axis: int = -1) -> torch.Tensor:
        return torch.argsort(x, dim=axis, stable=True)

    # Not provided: torch's windows differ in defaults and dtype, it has no
    # cross-correlation of sequences, its histogram runs on the CPU only, and
    # vectorize wraps Python functions.
    bartlett = Unsupported()
    blackman = Unsupported()
    hamming = Unsupported()
    hanning = Unsupported()
    kaiser = Unsupported()
    correlate = Unsupported()
    histogram = Unsupported()
    vectorize = Unsupported()


def _operands(x1: Any, x2: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Both operands as tensors; a Python number takes the other's dtype and device."""
    if not isinstance(x1, torch.Tensor):
        x1 = torch.as_tensor(x1, dtype=x2.dtype, device=x2.device)
    if not isinstance(x2, torch.Tensor):
        x2 = torch.as_tensor(x2, dtype=x1.dtype, device=x1.device)
    return x1, x2


def _device_or_none(device: Any) -> Any:
    return None if device is None else get_torch_device(device)


def _pad_widths(pad_width: Any, ndim: int) -> list[tuple[int, ...]]:
    """NumPy's `pad_width` (a number, a pair, or a pair per axis) as a pair
    per axis, in plain Python: `torch.compile` traces NumPy calls as tensor
    operations, whose results would be values known only in the run."""
    if isinstance(pad_width, np.ndarray) or isinstance(pad_width, np.generic):
        pad_width = pad_width.tolist()
    if not isinstance(pad_width, (list, tuple)):
        return [(int(pad_width), int(pad_width))] * ndim
    if not isinstance(pad_width[0], (list, tuple, np.ndarray)):
        pairs = [tuple(int(w) for w in pad_width)]
    else:
        pairs = [tuple(int(w) for w in pair) for pair in pad_width]
    pairs = [pair * 2 if len(pair) == 1 else pair for pair in pairs]
    return pairs * ndim if len(pairs) == 1 else pairs
