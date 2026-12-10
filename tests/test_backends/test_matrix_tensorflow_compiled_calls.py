"""Test matrix of calls of a TF function compiled by XLA (`_XlaOrEager`): argument kind × call.

After the first call, the compiled function is called through the
concrete function traced for the arguments. Each argument kind is passed
in a sequence of calls whose values change (and, for tensors, shapes);
every result must equal the eager one.
"""

from __future__ import annotations

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from qewton.backends.tensorflow.optim import _XlaOrEager  # noqa: E402

#: argument kind -> the arguments a of the calls of f(x, a)
ARGUMENTS = {
    "tensor": lambda: [tf.constant([1.0, 2.0]), tf.constant([3.0, 4.0]), tf.constant([1.0, 2.0, 3.0])],
    "python_number": lambda: [2.0, 2.0, 3.0],
    "numpy_array": lambda: [np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.array([5.0])],
    "variable": lambda: (lambda v: [v, v, v])(tf.Variable([1.0, 2.0])),
    "nested": lambda: [(tf.constant([1.0]), 2.0), (tf.constant([3.0]), 2.0), (tf.constant([1.0, 1.0]), 4.0)],
}


def _f(x, a):
    return x * sum(tf.reduce_sum(tf.cast(v, tf.float32)) for v in tf.nest.flatten(a))


@pytest.mark.parametrize("kind", list(ARGUMENTS))
def test_compiled_calls_equal_eager_ones(kind):
    compiled = _XlaOrEager(_f)
    x = tf.ones(3)
    for i, a in enumerate(ARGUMENTS[kind]()):
        if kind == "variable":
            a.assign_add(tf.ones_like(a))  # a variable is read at every call
        np.testing.assert_allclose(compiled(x, a).numpy(), _f(x, a).numpy(), err_msg=f"call {i}")
