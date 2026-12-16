"""Test matrix of the ops of `math`, `linalg` and `nn`: op × case × float dtype × backend.

Every case gives explicit inputs; the expected result is the NumPy function
of the same name applied to the same inputs as NumPy arrays, or the
case's `reference` where name or semantics differ from NumPy. A case with
`check` compares properties instead (e.g. results only unique up to sign).
`nn` ops have no NumPy function: activations are compared with their
formula, convolutions, pooling, batch norm and interpolation with
`torch.nn.functional` on the CPU.
An op a backend does not implement must raise `ValueError` (it is in
`backend.unsupported_ops()`). Known differences are strict xfails in
KNOWN_DEFECTS; ops without a case are listed in NOT_COVERED with a reason.
"""

from __future__ import annotations

import inspect
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pytest
from backend_registry import BACKEND_PARAMS
from backend_cases import (
    ABOVE_ONE,
    FLOAT_DTYPES,
    POSITIVE,
    SPECIAL,
    UNIT,
    ZEROS,
    B,
    C,
    F,
    I,
    assert_matches,
    build_inputs,
    numpy_arguments,
    to_backend,
    to_numpy,
    uses_floats,
)

from qewton.backends.linalg import LinAlgBackend
from qewton.backends.math import MathBackend
from qewton.backends.nn import NNBackend
from qewton.config import dtypes as qd


@dataclass
class Case:
    """Arguments of one call (`Input`s become arrays) and how its result is
    checked: against `reference(*args, **kwargs)` (default: the NumPy
    function of the op's name), or by `check(result, *args, **kwargs)`."""

    args: tuple
    kwargs: dict = field(default_factory=dict)
    reference: Callable | None = None
    check: Callable | None = None
    rtol_scale: float = 1.0


def case(*args, reference=None, check=None, rtol_scale=1.0, **kwargs) -> Case:
    return Case(args, kwargs, reference, check, rtol_scale)


def unary(**values) -> list[Case]:
    return [case(F(7, **values)), case(F(2, 3, **values))]


def binary(**values) -> list[Case]:
    return [case(F(3, 4), F(3, 4, **values)), case(F(3, 4), F(4, **values)), case(F(5), 2.0 if not values else 1.5)]


def compare(**values) -> list[Case]:
    return [case(I(3, 4, low=0, high=3), I(3, 4, low=0, high=3)), case(F(5), F(5, **values)), case(I(6), 1)]


def reduction(op: str) -> list[Case]:
    return [
        case(F(3, 4, 5)),
        case(F(3, 4, 5), axis=1),
        case(F(3, 4), axis=-1, keepdims=True),
    ] + ([case(F(0))] if op in ("sum", "prod") else [])


def shapes_only(result, *args, **kwargs):
    """For ops whose values are not defined (e.g. `empty`)."""
    expected = getattr(np, kwargs.pop("_op"))(*args, **numpy_arguments(kwargs))
    assert result.shape == expected.shape and result.dtype == expected.dtype


def same_sorted_partition(result, x, kth, axis=-1):
    picked = np.take_along_axis(x, result, axis=axis)
    np.testing.assert_array_equal(np.sort(picked, axis=axis), np.sort(x, axis=axis))
    np.testing.assert_array_equal(np.take(picked, kth, axis=axis), np.take(np.sort(x, axis=axis), kth, axis=axis))


def svd_reconstructs(result, x):
    u, s, v = result
    k = s.shape[-1]
    np.testing.assert_allclose(s, np.linalg.svd(x, compute_uv=False), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose((u[:, :k] * s) @ v[:, :k].T, x, rtol=1e-4, atol=1e-5)


def pca_singular_values(result, x, q):
    """The q largest singular values, with the left (n, q) and right (d, q)
    singular vectors as columns: (u s) vᵀ is the best rank-q
    approximation of x."""
    u, s, v = result
    np.testing.assert_allclose(s, np.linalg.svd(x, compute_uv=False)[:q], rtol=1e-3, atol=1e-4)
    assert u.shape == (x.shape[0], q) and v.shape == (x.shape[1], q)
    left, values, right = np.linalg.svd(x, full_matrices=False)
    best = (left[:, :q] * values[:q]) @ right[:q]
    np.testing.assert_allclose((u * s) @ v.T, best, rtol=1e-3, atol=1e-4)


def _set_at(x, index, value):
    out = np.array(x)
    out[index] = value
    return out


def _narrow(x, dim, start, length):
    index = [slice(None)] * x.ndim
    index[dim] = slice(start, start + length)
    return x[tuple(index)]


def _flatten(x, start_dim=0, end_dim=-1):
    end = end_dim % x.ndim
    return x.reshape(x.shape[:start_dim] + (-1,) + x.shape[end + 1 :])


def _unflatten(x, axis, sizes):
    axis = axis % x.ndim
    return x.reshape(x.shape[:axis] + tuple(sizes) + x.shape[axis + 1 :])


def _with_axes(function):
    """NumPy FFT functions take `axes` where the protocol takes `dim`."""
    return lambda x, dim=None, **kwargs: function(x, axes=dim, **kwargs)


OPS: dict[str, list[Case]] = {
    # elementwise, one argument
    **{op: unary() for op in [
        "abs", "absolute", "fabs", "cbrt", "ceil", "cos", "cosh", "deg2rad", "rad2deg", "exp",
        "exp2", "expm1", "floor", "negative", "sign", "signbit", "sin", "sinc", "sinh", "square",
        "tanh", "trunc", "arctan", "arcsinh", "i0", "copy", "ravel", "isreal",
    ]},
    **{op: unary(**POSITIVE) for op in ["sqrt", "log", "log10", "log2", "log1p", "reciprocal"]},
    **{op: unary(**UNIT) for op in ["arcsin", "arccos", "arctanh", "tan"]},
    "arccosh": unary(**ABOVE_ONE),
    "round": [case(F(7)), case(F(7), decimals=2)],
    **{op: [case(F(7, **SPECIAL)), case(F(2, 3))] for op in ["isfinite", "isinf", "isnan", "isneginf", "isposinf"]},
    "nan_to_num": [case(F(7, **SPECIAL)), case(F(7, **SPECIAL), nan=1.0, posinf=2.0, neginf=-2.0)],
    **{op: [case(C(5)), case(F(5))] for op in ["real", "imag", "conj", "conjugate", "angle"]},
    # elementwise, two arguments
    **{op: binary() for op in [
        "add", "subtract", "multiply", "maximum", "minimum", "fmax", "fmin", "hypot",
        "arctan2", "logaddexp", "logaddexp2", "heaviside", "nextafter",
    ]},
    **{op: binary(**POSITIVE) for op in ["divide", "true_divide", "floor_divide", "mod", "fmod"]},
    "power": [case(F(3, 4, **POSITIVE), F(3, 4)), case(F(5, **POSITIVE), 2.0), case(I(5, low=0, high=4), 3)],
    "ldexp": [case(F(5), I(5, low=-3, high=4))],
    "divide_no_nan": [case(F(6), F(6, **ZEROS),
                           reference=lambda a, b: np.where(b != 0, a / np.where(b != 0, b, 1), 0).astype(a.dtype))],
    **{op: compare() for op in ["equal", "not_equal", "greater", "greater_equal", "less", "less_equal"]},
    "isclose": [case(F(5), F(5)), case(F(5, **SPECIAL), F(5, **SPECIAL), equal_nan=True)],
    "allclose": [case(F(5), F(5)), case(F(5), F(5), atol=10.0)],
    **{op: [case(B(5), B(5)), case(B(2, 3), B(3))] for op in ["logical_and", "logical_or", "logical_xor"]},
    "logical_not": [case(B(5))],
    **{op: [case(I(5, low=0, high=16), I(5, low=0, high=16))] for op in ["bitwise_and", "bitwise_or", "bitwise_xor"]},
    **{op: [case(I(5, low=0, high=16))] for op in ["bitwise_not", "bitwise_invert"]},
    **{op: [case(I(5, low=0, high=16), I(5, low=0, high=4))] for op in [
        "left_shift", "right_shift", "bitwise_left_shift", "bitwise_right_shift"]},
    **{op: [case(I(5, low=1, high=20), I(5, low=1, high=20))] for op in ["gcd", "lcm"]},
    "clip": [case(F(7), -0.5, 0.5, reference=lambda x, lo, hi: np.clip(x, lo, hi))],
    # reductions
    **{op: reduction(op) for op in ["sum", "mean", "prod", "std", "var", "amax", "amin", "ptp", "median"]},
    "max": reduction("max"),
    "min": reduction("min"),
    **{op: [case(F(3, 4)), case(F(3, 4), axis=1), case(F(3, 4), axis=0, keepdims=True)] for op in ["argmax", "argmin"]},
    **{op: [case(B(3, 4)), case(B(3, 4), axis=1), case(B(3, 4), axis=0, keepdims=True), case(B(0))]
       for op in ["all", "any"]},
    "count_nonzero": [case(I(3, 4, low=0, high=2)), case(I(3, 4, low=0, high=2), axis=1)],
    **{op: [case(F(3, 4)), case(F(3, 4), axis=1)] for op in ["cumsum", "cumprod"]},
    "average": [case(F(3, 4)), case(F(3, 4), axis=1, weights=F(4, **POSITIVE))],
    **{op: [case(F(3, 4, **SPECIAL)), case(F(3, 4, **SPECIAL), axis=1)] for op in [
        "nansum", "nanmean", "nanprod", "nanstd", "nanvar", "nanmax", "nanmin", "nanmedian",
        "nanargmax", "nanargmin"]},
    **{op: [case(F(3, 4, **SPECIAL), axis=1)] for op in ["nancumsum", "nancumprod"]},
    **{op: [case(F(3, 4), 0.3), case(F(3, 4), 0.7, axis=1)] for op in ["quantile", "nanquantile"]},
    **{op: [case(F(3, 4), 30.0), case(F(3, 4), 70.0, axis=1)] for op in ["percentile", "nanpercentile"]},
    "trace": [case(F(4, 4)), case(F(3, 4), offset=1)],
    "diagonal": [case(F(4, 4)), case(F(3, 4), offset=1), case(F(2, 3, 3), axis1=1, axis2=2)],
    # shapes and arrangement
    "reshape": [case(F(3, 4), (4, 3)), case(F(3, 4), (-1,))],
    "transpose": [case(F(3, 4)), case(F(2, 3, 4), axes=(2, 0, 1))],
    "swapaxes": [case(F(2, 3, 4), 0, 2)],
    "moveaxis": [case(F(2, 3, 4), 0, -1)],
    "squeeze": [case(F(3, 1, 4)), case(F(3, 1, 4), axis=1)],
    "expand_dims": [case(F(3, 4), 1)],
    "unsqueeze": [case(F(3, 4), axis=1, reference=lambda x, axis: np.expand_dims(x, axis))],
    "flatten": [case(F(2, 3, 4), reference=_flatten), case(F(2, 3, 4), start_dim=1, reference=_flatten),
                case(F(2, 3, 4, 5), start_dim=1, end_dim=2, reference=_flatten)],
    "unflatten": [case(F(2, 12), 1, (3, 4), reference=_unflatten)],
    "narrow": [case(F(5, 3), 0, 1, 2, reference=_narrow), case(F(5, 3), dim=1, start=1, length=2, reference=_narrow)],
    "slice": [case(F(5, 3), (slice(1, 3), slice(None)), reference=lambda x, s: x[s])],
    "set_at": [case(F(5, 3), (slice(1, 3), 0), F(2), reference=_set_at),
               case(F(4), B(4), 0.5, reference=_set_at)],
    "broadcast_to": [case(F(4), (3, 4))],
    "tile": [case(F(2, 3), (2, 1))],
    "repeat": [case(F(2, 3), 2), case(F(2, 3), 2, axis=1)],
    "roll": [case(F(5), 2), case(F(2, 3), 1, axis=1)],
    "flip": [case(F(2, 3)), case(F(2, 3), axis=1)],
    **{op: [case(F(2, 3))] for op in ["fliplr", "flipud"]},
    "rot90": [case(F(2, 3)), case(F(2, 3), k=2)],
    "concatenate": [case([F(2, 3), F(1, 3)]), case([F(2, 3), F(2, 1)], axis=1)],
    "stack": [case([F(2, 3), F(2, 3)]), case([F(2, 3), F(2, 3)], axis=1)],
    **{op: [case([F(2, 3), F(2, 3)])] for op in ["vstack", "hstack", "dstack"]},
    "append": [case(F(3), F(2)), case(F(2, 3), F(1, 3), axis=0)],
    "delete": [case(F(5), 1), case(F(3, 4), 1, axis=1)],
    **{op: [case(F(6, 2), 3), case(F(6, 2), [1, 4])] for op in ["split", "array_split"]},
    "hsplit": [case(F(2, 6), 3)],
    "vsplit": [case(F(6, 2), 3)],
    "dsplit": [case(F(2, 2, 6), 3)],
    "pad": [case(F(3), 2), case(F(2, 3), ((1, 0), (0, 2)), constant_values=1.0)],
    "diag": [case(F(4)), case(F(4, 4)), case(F(3), k=1)],
    "diagflat": [case(F(3))],
    **{op: [case(F(3, 4)), case(F(3, 4), k=1)] for op in ["tril", "triu"]},
    "take": [case(F(5), np.array([0, 3])), case(F(3, 4), np.array([1, 2]), axis=1)],
    "take_along_axis": [case(F(3, 4), np.array([[0], [2], [1]]), axis=1)],
    "where": [case(B(5), F(5), F(5)), case(B(2, 3))],
    "nonzero": [case(I(2, 3, low=0, high=2))],
    "select": [case([B(5), B(5)], [F(5), F(5)])],
    "searchsorted": [case(np.array([0.0, 1.0, 2.0, 3.0]), F(5, low=0.0, high=3.0))],
    "digitize": [case(F(5, low=0.0, high=3.0), np.array([0.0, 1.0, 2.0, 3.0]))],
    "isin": [case(I(5, low=0, high=6), np.array([1, 3]))],
    "unique": [case(I(8, low=0, high=4)), case(I(8, low=0, high=4), return_counts=True)],
    "sort": [case(F(5)), case(F(3, 4), axis=0)],
    "argsort": [case(F(5)), case(F(3, 4), axis=0)],
    "argpartition": [case(F(6), 2, check=same_sorted_partition)],
    "bincount": [case(I(8, low=0, high=4)), case(I(8, low=0, high=4), minlength=6)],
    "histogram": [case(F(20), bins=4), case(F(20), bins=4, range=(-1.0, 1.0))],
    "unravel_index": [case(np.array([1, 5]), (2, 3))],
    "meshgrid": [case(F(3), F(2)), case(F(3), F(2), indexing="ij")],
    "view": [case(F(4), dtype=qd.Float32, reference=lambda x, dtype: x.view(np.float32))],
    # products and other combinations
    "matmul": [case(F(3, 4), F(4, 2)), case(F(2, 3, 4), F(4, 5))],
    "dot": [case(F(4), F(4)), case(F(3, 4), F(4, 2))],
    "vdot": [case(F(4), F(4))],
    "inner": [case(F(4), F(4)), case(F(3, 4), F(2, 4))],
    "outer": [case(F(3), F(4))],
    "tensordot": [case(F(3, 4), F(4, 2), axes=1), case(F(2, 3, 4), F(3, 4, 5))],
    "einsum": [case("ij,jk->ik", F(3, 4), F(4, 2)), case("bi,bi->b", F(3, 4), F(3, 4))],
    "kron": [case(F(2, 2), F(2, 3))],
    "cross": [case(F(4, 3), F(4, 3))],
    "correlate": [case(F(6), F(3)), case(F(6), F(3), mode="full")],
    "corrcoef": [case(F(3, 6), reference=lambda x: np.corrcoef(x).astype(x.dtype))],
    "trapezoid": [case(F(6)), case(F(6), dx=0.5), case(F(6), F(6))],
    "diff": [case(F(6)), case(F(3, 4), n=2, axis=0)],
    "vander": [case(F(4), reference=lambda x: np.vander(x).astype(x.dtype)),
               case(F(4), N=3, increasing=True, reference=lambda x, **k: np.vander(x, **k).astype(x.dtype))],
    "slogdet": [case(F(3, 3), reference=np.linalg.slogdet)],
    # creation
    **{op: [case((2, 3), dtype=qd.Float32), case((4,), dtype=qd.Int64),
            case((2, 3), reference=lambda shape, op=op: getattr(np, op)(shape, np.float32))] for op in ["zeros", "ones"]},
    **{op: [case(F(2, 3)), case(I(2, 3), dtype=qd.Float64)] for op in ["zeros_like", "ones_like"]},
    "empty": [case((2, 3), dtype=qd.Float32, _op="empty", check=shapes_only)],
    "empty_like": [case(F(2, 3), _op="empty_like", check=shapes_only)],
    "full": [case((2, 3), 1.5, dtype=qd.Float32), case((2, 3), 1.5, reference=lambda s, v: np.full(s, v, np.float32))],
    "full_like": [case(F(2, 3), 1.5)],
    "eye": [case(3, dtype=qd.Float32), case(3, 4, k=1, dtype=qd.Float64), case(3, reference=lambda *a, **k: np.eye(*a, **k).astype(np.float32))],
    "identity": [case(3, dtype=qd.Float32), case(3, reference=lambda *a, **k: np.identity(*a, **k).astype(np.float32))],
    "tri": [case(3, dtype=qd.Float32), case(3, 4, k=1, dtype=qd.Float32), case(3, reference=lambda *a, **k: np.tri(*a, **k).astype(np.float32))],
    "arange": [case(5), case(1.0, 3.0, 0.5, dtype=qd.Float32), case(1.0, 3.0, 0.5, reference=lambda *a, **k: np.arange(*a, **k).astype(np.float32))],
    "linspace": [case(0.0, 1.0, 5, dtype=qd.Float32), case(0.0, 1.0, 4, endpoint=False, dtype=qd.Float64),
                 case(0.0, 1.0, 5, reference=lambda *a, **k: np.linspace(*a, **k).astype(np.float32))],
    "logspace": [case(0.0, 2.0, 5, dtype=qd.Float32), case(0.0, 2.0, 5, reference=lambda *a, **k: np.logspace(*a, **k).astype(np.float32))],
    "geomspace": [case(1.0, 100.0, 5, dtype=qd.Float32), case(1.0, 100.0, 5, reference=lambda *a, **k: np.geomspace(*a, **k).astype(np.float32))],
    **{op: [case(5)] for op in ["bartlett", "blackman", "hamming", "hanning"]},
    "kaiser": [case(5, 2.0)],
    # Fourier transforms
    "rfftn": [case(F(4, 6), reference=_with_axes(np.fft.rfftn)), case(F(4, 6), dim=(1,), reference=_with_axes(np.fft.rfftn))],
    "irfftn": [case(C(4, 4), s=(4, 6), dim=(0, 1), reference=_with_axes(np.fft.irfftn))],
    "fftshift": [case(F(5), reference=_with_axes(np.fft.fftshift)), case(F(4, 6), dim=(1,), reference=_with_axes(np.fft.fftshift))],
    "ifftshift": [case(F(5), reference=_with_axes(np.fft.ifftshift)), case(F(4, 6), dim=(1,), reference=_with_axes(np.fft.ifftshift))],
    # properties
    "shape": [case(F(2, 3), reference=np.shape)],
    "ndim": [case(F(2, 3), reference=np.ndim)],
    "size": [case(F(2, 3), reference=np.size)],
}

LINALG: dict[str, list[Case]] = {
    "det": [case(F(3, 3), reference=np.linalg.det)],
    "inv": [case(F(3, 3, **POSITIVE), reference=np.linalg.inv, rtol_scale=100.0)],
    "norm": [
        case(F(3, 4), reference=np.linalg.norm),
        case(F(3, 4), order=2, axis=1, reference=lambda x, order, axis: np.linalg.norm(x, ord=order, axis=axis)),
        case(F(3, 4), axis=0, keepdims=True, reference=lambda x, axis, keepdims: np.linalg.norm(x, axis=axis, keepdims=keepdims)),
    ],
    "svd": [case(F(4, 3), check=svd_reconstructs)],
    "pca": [case(F(6, 4), q=2, check=pca_singular_values)],
}

def _torch(name):
    """`torch.nn.functional.<name>` on NumPy arrays, as reference."""
    import torch

    def reference(*args, **kwargs):
        convert = lambda v: torch.from_numpy(v) if isinstance(v, np.ndarray) else v
        result = getattr(torch.nn.functional, name)(*map(convert, args), **{k: convert(v) for k, v in kwargs.items()})
        return result.numpy()

    return reference


def _batch_norm(x, running_mean, running_var, **kwargs):
    """torch's `batch_norm` on copies of the running statistics, with them
    after it: the output and the new statistics."""
    import torch

    mean, var = torch.from_numpy(running_mean.copy()), torch.from_numpy(running_var.copy())
    kwargs = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in kwargs.items()}
    out = torch.nn.functional.batch_norm(torch.from_numpy(x), mean, var, **kwargs)
    return out.numpy(), mean.numpy(), var.numpy()


def _gelu(x):
    from scipy.special import erf

    return (0.5 * x * (1 + erf(x / np.sqrt(2)))).astype(x.dtype)


def _softmax(x, dim=-1):
    e = np.exp(x - x.max(axis=dim, keepdims=True))
    return e / e.sum(axis=dim, keepdims=True)


NN: dict[str, list[Case]] = {
    "relu": [case(F(3, 4), reference=lambda x: np.maximum(x, 0))],
    "sigmoid": [case(F(3, 4), reference=lambda x: 1 / (1 + np.exp(-x)))],
    "tanh": [case(F(3, 4), reference=np.tanh)],
    "gelu": [case(F(3, 4), reference=_gelu)],
    "softplus": [case(F(3, 4), reference=lambda x: np.log1p(np.exp(x)))],
    "softmax": [case(F(3, 4), reference=_softmax), case(F(3, 4), dim=0, reference=_softmax)],
    "linear": [case(F(5, 3), F(3, 4), F(4), reference=lambda x, w, b: x @ w + b),
               case(F(2, 5, 3), F(3, 4), F(4), reference=lambda x, w, b: x @ w + b),
               case(F(2, 5, 3), F(2, 3, 4), F(4), reference=lambda x, w, b: x @ w + b),
               case(F(5, 3), F(3, 4), reference=lambda x, w: x @ w)],
    "conv1d": [case(F(2, 3, 8), F(4, 3, 3), reference=_torch("conv1d")),
               case(F(2, 3, 8), F(4, 3, 3), bias=F(4), stride=2, padding=1, reference=_torch("conv1d")),
               case(F(2, 3, 8), F(4, 3, 1), bias=F(4), reference=_torch("conv1d"))],
    "conv2d": [case(F(2, 3, 6, 6), F(4, 3, 3, 3), padding=1, reference=_torch("conv2d")),
               case(F(2, 3, 6, 6), F(4, 3, 1, 1), stride=2, reference=_torch("conv2d"))],
    "conv3d": [case(F(1, 2, 4, 4, 4), F(3, 2, 2, 2, 2), reference=_torch("conv3d"))],
    **{f"{kind}_pool{d}d": [case(F(*(2, 3) + (6,) * d), 2, reference=_torch(f"{kind}_pool{d}d"))]
       for kind in ["max", "avg"] for d in (1, 2, 3)},
    **{f"batch_norm{d}d": [case(F(*(4, 3) + (5,) * (d - 1 if d > 1 else 1)), F(3), F(3, **POSITIVE),
                                weight=F(3), bias=F(3), training=training, reference=_batch_norm)
                           for training in (False, True)]
       for d in (1, 2, 3)},
    "interpolate": [case(F(1, 2, 4, 4), size=(6, 6), reference=_torch("interpolate")),
                    case(F(1, 2, 4, 4), scale_factor=2.0, mode="bilinear", reference=_torch("interpolate"))],
}

NOT_COVERED = {
    "math.vectorize": "wraps a Python function; no tensor op",
    "math.vmap": "maps a function; its matrix is test_matrix_vmap.py",
}


#: (backend name, "part.op", case index) -> reason; strict xfail until fixed.
KNOWN_DEFECTS: dict[tuple[str, str, int], str] = {}


REGISTRIES = {"math": OPS, "linalg": LINALG, "nn": NN}
PROTOCOLS = {"math": MathBackend, "linalg": LinAlgBackend, "nn": NNBackend}


def _cells():
    for part, registry in (("math", OPS), ("linalg", LINALG), ("nn", NN)):
        for op, cases in registry.items():
            for index, c in enumerate(cases):
                dtypes = FLOAT_DTYPES if uses_floats((c.args, c.kwargs)) else [None]
                for dtype in dtypes:
                    suffix = f"-{dtype.__name__}" if dtype is not None else ""
                    yield pytest.param(part, op, index, dtype, id=f"{part}.{op}-{index}{suffix}")


def _protocol_ops(protocol) -> set[str]:
    return {name for name, member in vars(protocol).items() if getattr(member, "__isabstractmethod__", False)}


def test_every_op_has_a_case_or_a_reason():
    covered = {f"{part}.{op}" for part, registry in REGISTRIES.items() for op in registry} | set(NOT_COVERED)
    declared = {f"{part}.{op}" for part, protocol in PROTOCOLS.items() for op in _protocol_ops(protocol)}
    assert declared - covered == set(), "ops without a case"
    assert covered - declared == set(), "cases of ops that are not in the protocol"


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("part, op, index, float_dtype", list(_cells()))
def test_op(backend, part, op, index, float_dtype, request):
    if not hasattr(backend, part):
        pytest.skip(f"{backend.__name__} has no {part}")
    c = REGISTRIES[part][op][index]
    rng = np.random.default_rng(zlib.crc32(f"{part}.{op}.{index}".encode()))
    args = build_inputs(c.args, rng, float_dtype or qd.Float64)
    kwargs = build_inputs(c.kwargs, rng, float_dtype or qd.Float64)
    function = getattr(getattr(backend, part), op)

    if f"{part}.{op}" in backend.unsupported_ops():
        with pytest.raises(ValueError, match=op):
            function(*to_backend(backend, args), **to_backend(backend, kwargs))
        return
    reason = KNOWN_DEFECTS.get((backend.__name__, f"{part}.{op}", index))
    if reason is not None:
        request.applymarker(pytest.mark.xfail(strict=True, reason=reason))

    check_kwargs = {k: v for k, v in kwargs.items() if not k.startswith("_")}
    result = to_numpy(backend, function(*to_backend(backend, args), **to_backend(backend, check_kwargs)))
    if c.check is not None:
        extra = {"_op": kwargs["_op"]} if "_op" in kwargs else {}
        c.check(result, *args, **check_kwargs, **extra)
        return
    reference = c.reference or getattr(np, op)
    expected = reference(*args, **numpy_arguments(check_kwargs))
    assert_matches(result, expected, c.rtol_scale)


#: backend class name -> its row in the README's list of unsupported ops
README_ROWS = {"NumPyBackend": "NumPy", "TorchBackend": "torch", "TensorflowBackend": "TensorFlow",
               "JaxBackend": "JAX"}


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_the_readme_lists_the_unsupported_ops(backend):
    from pathlib import Path

    import qewton.backends

    text = (Path(qewton.backends.__file__).parent / "README.md").read_text()
    table = text.split("<!-- unsupported-ops -->")[1].split("<!-- /unsupported-ops -->")[0]
    row = next(line for line in table.splitlines() if line.startswith(f"| {README_ROWS[backend.__name__]} |"))
    listed = {op.strip(" `") for op in row.split("|")[2].split(",")} - {"–"}
    assert listed == set(backend.unsupported_ops())
