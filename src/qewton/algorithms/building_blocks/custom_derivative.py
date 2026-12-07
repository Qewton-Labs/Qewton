"""Nodes with a derivative rule of their own."""

from __future__ import annotations

import functools
from typing import Any

from qewton.backends.base import DeepLearningBackend
from qewton.graphs.node_properties import DEFAULT_PROPERTIES, NodeProperty
from qewton.graphs.nodes import Node


class CustomDerivative(Node):
    """A node whose derivative is a rule of its own, `vjp`, instead of the
    derivative of the operations in `forward`.

    Useful where the rule is cheaper or more accurate than differentiating
    `forward` (an adjoint, an implicit derivative of an iteration, a stable
    formula), or where `forward` cannot be differentiated (`NumPyNode`).
    `forward` stays as in every node; calling the node runs it through
    `grad.custom_vjp` of the backend (backends without derivatives run it
    as it is).

    A rule written in operations of the backend is differentiated again, so
    derivatives of any order work. Derivatives through the node run in
    reverse mode only (`REVERSE_ONLY`).

    Notes:
        Subclasses implement :meth:`forward` and :meth:`vjp`.
    """

    properties = DEFAULT_PROPERTIES | {NodeProperty.REVERSE_ONLY}

    def __call__(self, *args, **kwargs) -> Any:
        if self._tracking_phase or not issubclass(self.backend, DeepLearningBackend):
            return super().__call__(*args, **kwargs)
        forward = functools.partial(self.forward, **kwargs) if kwargs else self.forward
        with self.backend.placed(args):
            return self.backend.grad.custom_vjp(forward, self.vjp)(*args)

    def vjp(self, inputs: tuple, outputs: Any, cotangents: Any) -> tuple:
        """The vector-Jacobian product: the cotangents of the inputs.

        Args:
            inputs: The inputs of `forward`, in their order.
            outputs: The outputs as `forward` returned them (a value or a
                tuple).
            cotangents: The cotangents of the outputs, in the same form.

        Returns:
            One cotangent per input, of its shape; None for zeros (and for
            inputs that are no floating values).
        """
        raise NotImplementedError(f"{type(self).__name__} must implement `vjp`.")
