"""Nodes implemented with NumPy arrays."""

from __future__ import annotations

from typing import Any

import numpy as np

from qewton.algorithms.building_blocks.custom_derivative import CustomDerivative
from qewton.backends.base import Backend, TensorType


class NumPyNode(CustomDerivative):
    """A node implemented with NumPy arrays (NumPy, SciPy, FEM packages,
    simulators), in graphs of every backend.

    Its inputs and outputs in the graph are values of the graph's backend;
    `compute` gets and returns them as NumPy arrays (`numpy_call` of the
    backend), also inside compiled regions. The ports are built from the
    signature of `compute`.

    It is differentiable where it has a rule, in one of two forms:

    - `compute_vjp(inputs, outputs, cotangents)` on arrays: first
      derivatives (e.g. the adjoint of a solve in the same FEM package);
    - `vjp(inputs, outputs, cotangents)` on values of the backend (see
      :class:`CustomDerivative`): derivatives of any order, if the rule is
      built from operations of the backend and NumPyNodes with rules of
      their own (the adjoint of a solve is a solve).

    Placed on a GPU, it copies its inputs to the host and its outputs back in
    every run.

    Expensive intermediates (a factorization) are kept by the node or
    computed again; `compute` should give the same result for the same
    inputs.

    Notes:
        Subclasses implement :meth:`compute`, :meth:`results` if an output
        differs from the first input in shape or dtype, and
        :meth:`compute_vjp` or :meth:`vjp` to be differentiable.
    """

    def __init__(self, name: str | None = None, backend: type[Backend] | None = None, **kwargs) -> None:
        super().__init__(name=name, backend=backend, **kwargs)
        self._input_ports, self._output_ports = self._build_ports(self.compute, self)

    @classmethod
    def get_dtype(cls, type_hint, backend: type[Backend]):
        """NumPy arrays in `compute` are values of the backend in the graph."""
        return super().get_dtype(TensorType if type_hint is np.ndarray else type_hint, backend)

    def compute(self, *arrays: np.ndarray) -> np.ndarray | tuple[np.ndarray, ...]:
        """The outputs from the inputs, as NumPy arrays."""
        raise NotImplementedError(f"{type(self).__name__} must implement `compute`.")

    def results(self, *inputs: Any) -> tuple[tuple[tuple[int, ...], Any], ...]:
        """`(shape, dtype)` of every output, a Qewton dtype, for inputs with
        the shapes of `inputs` (values of the backend); by default the shape
        and dtype of the first input."""
        like = (tuple(int(n) for n in inputs[0].shape), self.backend.dtype_of(inputs[0]))
        return (like,) * len(self.output_ports)

    def compute_vjp(self, inputs: tuple, outputs: Any, cotangents: Any) -> tuple:
        """:meth:`CustomDerivative.vjp` on NumPy arrays."""
        raise NotImplementedError(
            f"{type(self).__name__} has no derivative; implement `compute_vjp` or `vjp`."
        )

    def forward(self, *inputs: Any) -> Any:
        outputs = self.backend.numpy_call(lambda *arrays: _as_tuple(self.compute(*arrays)), inputs,
                                          self.results(*inputs))
        return outputs[0] if len(outputs) == 1 else outputs

    def vjp(self, inputs: tuple, outputs: Any, cotangents: Any) -> tuple:
        single = not isinstance(outputs, tuple)
        outputs, cotangents = _as_tuple(outputs), _as_tuple(cotangents)
        n, m = len(inputs), len(outputs)

        def on_arrays(*arrays):
            given = (arrays[n], arrays[n + m]) if single else (arrays[n:n + m], arrays[n + m:])
            grads = self.compute_vjp(arrays[:n], *given)
            return tuple(np.zeros_like(x) if g is None else g for x, g in zip(arrays[:n], grads))

        specs = tuple((tuple(int(k) for k in x.shape), self.backend.dtype_of(x)) for x in inputs)
        return self.backend.numpy_call(on_arrays, (*inputs, *outputs, *cotangents), specs)


def _as_tuple(values: Any) -> tuple:
    return values if isinstance(values, tuple) else (values,)
