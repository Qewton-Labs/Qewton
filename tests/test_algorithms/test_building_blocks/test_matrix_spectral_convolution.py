"""Test matrix of the spectral convolution (`FunctionalSpectralConv`): case × backend.

The reference in NumPy is the convolution as neuraloperator computes it:
the spectrum shifted by `fftshift` in all but the last dimension, a window
of modes around the zero frequency cut from it (the lowest frequencies in
the last dimension), multiplied with the weight, padded with zeros and
shifted back, by `ifftshift` (neuraloperator shifts back by `fftshift`,
one frequency off for odd sizes; FNO docstring). Cases: 1 to 3 spatial
dimensions, even and odd sizes and numbers of modes, all modes, and a
weight with more modes than the input has frequencies (cropped).

Independent of the reference: with all modes and identity weights the
convolution returns its input.
"""

from __future__ import annotations

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS

from qewton.algorithms.building_blocks.spectral_convolution import FunctionalSpectralConv
from qewton.config import dtypes as qd

#: case -> (spatial shape, modes of the weight: the last one already halved)
CASES = {
    "1d": ((16,), (5,)),
    "2d-even": ((8, 10), (4, 3)),
    "2d-odd-modes": ((8, 10), (5, 3)),
    "2d-odd-size": ((9, 7), (4, 2)),
    "2d-odd-size-odd-modes": ((9, 7), (5, 4)),
    "2d-all-modes": ((6, 6), (6, 4)),
    "2d-cropped": ((6, 6), (8, 6)),
    "3d": ((6, 5, 8), (3, 4, 2)),
}


def _reference(x, weight, bias):
    """neuraloperator's spectral convolution with `fft_norm="forward"`."""
    n = x.ndim - 2
    axes = tuple(range(2, 2 + n))
    shape = list(x.shape[2:])
    spectrum_shape = shape[:-1] + [shape[-1] // 2 + 1]
    # crop the weight: both ends in all but the last dimension, the high end in the last
    crop = [slice(None), slice(None)]
    for i, (size, modes) in enumerate(zip(spectrum_shape, weight.shape[2:])):
        removed = max(modes - size, 0)
        crop.append(slice(removed // 2, modes - (removed - removed // 2)) if i < n - 1 else slice(0, modes - removed))
    weight = weight[tuple(crop)]
    spectrum = np.fft.fftshift(np.fft.rfftn(x, axes=axes, norm="forward"), axes=axes[:-1])
    window = [slice(None), slice(None)]
    for size, modes in zip(spectrum_shape[:-1], weight.shape[2:-1]):
        window.append(slice(size // 2 - modes // 2, size // 2 - modes // 2 + modes))
    window.append(slice(0, weight.shape[-1]))
    kept = np.einsum("bi...,io...->bo...", spectrum[tuple(window)], weight)
    out = np.zeros(spectrum.shape[:1] + weight.shape[1:2] + tuple(spectrum_shape), complex)
    out[tuple(window)] = kept
    out = np.fft.irfftn(np.fft.ifftshift(out, axes=axes[:-1]), s=shape, axes=axes, norm="forward")
    return out + bias


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("case", list(CASES))
def test_spectral_convolution(backend, case):
    shape, modes = CASES[case]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 3, *shape))
    weight = rng.normal(size=(3, 4, *modes)) + 1j * rng.normal(size=(3, 4, *modes))
    bias = rng.normal(size=(4,) + (1,) * len(shape))
    node = FunctionalSpectralConv(n_dim=len(shape), backend=backend)
    result = node(backend.build_tensor(x, dtype=qd.Float64), backend.build_tensor(weight, dtype=qd.Complex128),
                  backend.build_tensor(bias, dtype=qd.Float64))
    np.testing.assert_allclose(np.asarray(backend.to_numpy(result)), _reference(x, weight, bias), rtol=1e-10,
                               atol=1e-10)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("shape", [(16,), (8, 10), (9, 7), (5, 6, 7)])
def test_all_modes_with_identity_weights_return_the_input(backend, shape):
    kept = shape[:-1] + (shape[-1] // 2 + 1,)
    identity = np.zeros((3, 3, *kept), complex)
    for i in range(3):
        identity[i, i] = 1.0
    x = np.random.default_rng(0).normal(size=(2, 3, *shape))
    node = FunctionalSpectralConv(n_dim=len(shape), backend=backend)
    result = node(backend.build_tensor(x, dtype=qd.Float64), backend.build_tensor(identity, dtype=qd.Complex128))
    np.testing.assert_allclose(np.asarray(backend.to_numpy(result)), x, rtol=1e-10, atol=1e-10)
