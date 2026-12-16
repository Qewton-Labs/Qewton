"""`math.vmap` in every backend: a function of single members run over
many, against a loop over the members.

- CASES: functions × which arguments carry the members (and along which
  axis) × the axis of the members in the outputs.
- Derivatives inside and through `vmap`, random draws per member.
"""

from __future__ import annotations

import numpy as np
import pytest
from backend_registry import BACKEND_PARAMS, DL_BACKEND_PARAMS

from qewton.backends import set_seed
from qewton.config import dtypes as qd

MEMBERS = 4
RNG = np.random.default_rng(0)
W = RNG.normal(size=(MEMBERS, 3, 2))
X = RNG.normal(size=(5, 3))
XS = RNG.normal(size=(MEMBERS, 5, 3))


def _affine(m):
    return lambda w, x: m.matmul(x, w)


def _two_outputs(m):
    return lambda w, x: (m.matmul(x, w), m.sum(w))


def _as_dict(m):
    return lambda w, x: {"y": m.tanh(m.matmul(x, w)), "norm": m.sum(w * w)}


#: (case, function of math, arguments, in_axes, out_axes)
CASES = [
    ("weights per member", _affine, (W, X), (0, None), 0),
    ("inputs per member", _affine, (W[0], XS), (None, 0), 0),
    ("both per member", _affine, (W, XS), (0, 0), 0),
    ("members along axis 2", _affine, (np.moveaxis(W, 0, 2), X), (2, None), 0),
    ("outputs along axis 1", _affine, (W, X), (0, None), 1),
    ("a tuple of outputs", _two_outputs, (W, X), (0, None), 0),
    ("a dict of outputs", _as_dict, (W, X), (0, None), 0),
]


def _loop(f, args, in_axes, out_axes):
    """The reference: `f` on each member, stacked."""
    outs = [f(*(a if axis is None else np.take(a, m, axis=axis) for a, axis in zip(args, in_axes)))
            for m in range(MEMBERS)]

    def stack(items):
        if isinstance(items[0], dict):
            return {k: stack([i[k] for i in items]) for k in items[0]}
        if isinstance(items[0], tuple):
            return tuple(stack([i[n] for i in items]) for n in range(len(items[0])))
        return np.stack(items, axis=out_axes)

    return stack(outs)


def _compare(result, expected, backend):
    if isinstance(expected, dict):
        for k in expected:
            _compare(result[k], expected[k], backend)
    elif isinstance(expected, tuple):
        for r, e in zip(result, expected):
            _compare(r, e, backend)
    else:
        np.testing.assert_allclose(backend.to_numpy(result), expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("case, function, args, in_axes, out_axes", CASES, ids=[c[0] for c in CASES])
def test_vmap_equals_a_loop_over_members(backend, case, function, args, in_axes, out_axes):
    import qewton.backends.numpy as _  # noqa: F401  (the reference computes in NumPy)
    from qewton.backends import resolve_backend

    reference = resolve_backend(np.zeros(1))
    expected = _loop(function(reference.math), args, in_axes, out_axes)
    tensors = [backend.build_tensor(a, dtype=qd.Float64) for a in args]
    result = backend.math.vmap(function(backend.math), in_axes, out_axes)(*tensors)
    _compare(result, expected, backend)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_derivatives_inside_and_through_vmap(backend):
    """Per member the gradient of sum(tanh(x @ w)) with respect to x, and
    the gradient of a loss of these with respect to the stacked weights."""
    m = backend.math
    w = backend.build_tensor(W, dtype=qd.Float64)
    x = backend.build_tensor(X, dtype=qd.Float64)

    def du_dx(w, x):
        u, pullback = backend.grad.vjp(lambda x: m.sum(m.tanh(m.matmul(x, w))), x)
        return pullback(m.ones_like(u))

    def loss(w):
        return m.sum(m.vmap(du_dx, (0, None))(w, x) ** 2)

    value, pullback = backend.grad.vjp(loss, w)
    dw = backend.to_numpy(pullback(m.ones_like(value)))

    t = np.tanh(X @ W)  # (members, points, outputs)
    g = (1 - t**2) @ np.swapaxes(W, 1, 2)  # du/dx per member
    np.testing.assert_allclose(backend.to_numpy(value), np.sum(g**2), rtol=1e-10)
    eps = 1e-6
    numeric = np.zeros_like(W)
    for index in np.ndindex(W.shape):
        shifted = W.copy()
        shifted[index] += eps
        ts = np.tanh(X @ shifted)
        numeric[index] = (np.sum(((1 - ts**2) @ np.swapaxes(shifted, 1, 2)) ** 2) - np.sum(g**2)) / eps
    np.testing.assert_allclose(dw, numeric, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("portable", [False, True], ids=["native", "portable"])
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_random_draws_differ_between_members(backend, portable):
    set_seed(0, portable=portable)
    try:
        _draw_per_member(backend)
    finally:
        set_seed(0, portable=False)


def _draw_per_member(backend):
    w = backend.build_tensor(W, dtype=qd.Float64)
    draws = backend.vmap(lambda w: backend.random.normal((3,), dtype=qd.Float64) + 0 * w[0, 0], (0,))(w)
    draws = backend.to_numpy(draws)
    assert draws.shape == (MEMBERS, 3)
    assert len({tuple(row) for row in draws}) == MEMBERS
