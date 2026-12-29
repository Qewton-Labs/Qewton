"""Nodes with a derivative rule of their own."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

from qewton.backends.base import DeepLearningBackend
from qewton.backends.moving import BackendData
from qewton.graphs.node_properties import DEFAULT_PROPERTIES, NodeProperty
from qewton.graphs.nodes import Node


class CustomDerivative(Node):
    """A node whose derivative is a rule of its own, `vjp`, instead of the
    derivative of the operations in `forward`.

    Useful where the rule is cheaper or more accurate than differentiating
    `forward` (an adjoint, an implicit derivative of an iteration, a stable
    formula), or where `forward` cannot be differentiated: a node of the NumPy
    backend, which computes with NumPy, SciPy or an FEM package, is trained
    through by its rule::

        class Solve(CustomDerivative):
            # the solution of A u = f, solved in NumPy

            def __init__(self, matrix):
                super().__init__(backend=NumPyBackend)
                self.matrix = matrix

            def forward(self, f: np.ndarray) -> np.ndarray:
                return np.linalg.solve(self.matrix, f.T).T

            def vjp(self, f, u, cotangent):
                return np.linalg.solve(self.matrix.T, cotangent.T).T

        graph.connect(model, solve, convert=True)

    `vjp` is the vector-Jacobian product. It gets the inputs of `forward` in
    their order, then its outputs, then the cotangents of the outputs, each as
    one argument, and returns the cotangent of the input, or a tuple of one per
    input; None stands for zeros (and for inputs that are no floating values).

    `vjp` is a method, or a node (``self.vjp = SolveTransposed(matrix)``) with
    the same arguments as input ports. Written in operations of a deep
    learning backend, a method is differentiated again, so derivatives of any
    order work. NumPy code is not: a second derivative through a node of the
    NumPy backend needs a node as `vjp` that has a `vjp` itself. Derivatives
    through the node run in reverse mode only (`REVERSE_ONLY`).

    Notes:
        Subclasses implement :meth:`forward` and `vjp`.
    """

    properties = DEFAULT_PROPERTIES | {NodeProperty.REVERSE_ONLY}

    vjp: BackendData[Callable[..., Any] | None] = None

    def __call__(self, *args, **kwargs) -> Any:
        if self._tracking_phase or not issubclass(self.backend, DeepLearningBackend):
            return super().__call__(*args, **kwargs)
        forward = functools.partial(self.forward, **kwargs) if kwargs else self.forward
        with self.backend.placed(args):
            return self.backend.grad.custom_vjp(forward, self._cotangents)(*args)

    def _cotangents(self, inputs: tuple, outputs: Any, cotangents: Any) -> tuple:
        """`vjp` as the backends call a rule (`grad.custom_vjp`)."""
        if self.vjp is None:
            raise NotImplementedError(f"{type(self).__name__} must implement `vjp`.")
        given = self.vjp(*inputs, *_as_tuple(outputs), *_as_tuple(cotangents))
        return _as_tuple(given)


def _as_tuple(values: Any) -> tuple:
    return tuple(values) if isinstance(values, (tuple, list)) else (values,)
