"""Differential operators: derivatives of a value u with respect to a value x.

In a graph, a differential operator gets the function x -> u of the steps
between its inputs (the graph's plan finds them) and differentiates it
with the primitives of its backend (`GradBackend.vjp`, `jvp`), in the mode
it is given (`DifferentiationMode`, by default the faster one of the
backend). Points (the leading axes) are independent of each other; the
components of x are its last axis.
"""


import math as pymath
from collections.abc import Callable
from typing import Annotated, Any, ClassVar

from qewton.backends import TensorType
from qewton.backends.base import Backend
from qewton.backends.profile import Component
from qewton.backends.grad import FIRST_ORDER_MODES, SECOND_ORDER_MODES, DifferentiatedFunction, DifferentiationMode
from qewton.config.axes import AxesDim, EllipsisAxes, FeatureAxes
from qewton.config.data_configurations import DataConfiguration as DC
from qewton.graphs.nodes import InputPort, Node


class DifferentialOperator(Node[TensorType]):
    """A node computing a derivative of its input `u` with respect to its
    input `x` (further inputs, e.g. normals, come in between).

    Args:
        differentiation: How to differentiate; one of `modes()` or `AUTO`
            (default), the faster mode of the backend for the sizes.
        name: The name of the node.
        backend: The backend; defaults to the backend in use.

    Raises:
        ValueError: If `differentiation` is no mode of this operator.
    """

    component = Component.DERIVATIVE
    #: 1 for first derivatives, 2 for second derivatives.
    order: ClassVar[int] = 1

    def __init__(
        self,
        differentiation: DifferentiationMode = DifferentiationMode.AUTO,
        name: str | None = None,
        backend: type[Backend[TensorType]] | None = None,
    ) -> None:
        if differentiation is not DifferentiationMode.AUTO and differentiation not in self.modes():
            raise ValueError(
                f"{type(self).__name__} differentiates in {[m.name for m in self.modes()]} "
                f"or AUTO, not {differentiation.name}."
            )
        self.differentiation = differentiation
        super().__init__(name=name, backend=backend)

    @classmethod
    def modes(cls) -> tuple[DifferentiationMode, ...]:
        """The modes this operator can differentiate in."""
        return FIRST_ORDER_MODES if cls.order == 1 else SECOND_ORDER_MODES

    def resolved_mode(self, x_size: int | None, u_size: int | None) -> DifferentiationMode:
        """The mode it differentiates in for x and u with these numbers of
        components (None where unknown): its own, or for `AUTO` the faster
        one of the backend."""
        if self.differentiation is not DifferentiationMode.AUTO:
            return self.differentiation
        return self.backend.grad.auto_mode(self.order, x_size, u_size)

    @property
    def u_port(self) -> InputPort:
        """The input port of the value that is differentiated."""
        return next(port for port in self.input_ports if port.name == "u")

    @property
    def x_port(self) -> InputPort:
        """The input port of the value it is differentiated with respect to."""
        return next(port for port in self.input_ports if port.name == "x")

    def differentiate(
        self,
        f: Callable | None,
        u: Any,
        x: Any,
        *others: Any,
        differentiation: DifferentiationMode,
    ) -> TensorType:
        """The derivative of f at x.

        Args:
            f: x -> u; None where only the values are at hand (a direct call
                of the node).
            u: f(x) if it is at hand, else None.
            x: The value to differentiate with respect to.
            *others: The values of the other inputs, in their order.
            differentiation: The mode, no longer `AUTO`.

        Raises:
            ValueError: If the mode needs f and it is not given.
        """
        if f is None and (u is None or self.backend.grad.replays(differentiation)):
            raise ValueError(
                f"{type(self).__name__} needs the function from x to u in "
                f"{differentiation.name} mode with {self.backend.__name__}; use it in a graph."
            )
        return self.operator(f, u, x, *others, differentiation=differentiation)

    def operator(self, f, u, x, *others, differentiation: DifferentiationMode) -> TensorType:
        """The derivative this operator computes (see :meth:`differentiate`)."""
        raise NotImplementedError

    def _direct(self, u: Any, x: Any, *others: Any) -> TensorType:
        """The derivative from the values only (a call outside a graph)."""
        return self.differentiate(None, u, x, *others, differentiation=self.resolved_mode(None, None))

    # Building blocks of the operators

    def _units(self, like: Any, feature_shape: tuple[int, ...]) -> list[TensorType]:
        """The unit vectors of the flattened features in order, each
        broadcast to the shape of `like`."""
        math = self.backend.math
        size = pymath.prod(feature_shape)
        eye = math.eye(size, dtype=self.backend.dtype_of(like), device=self.backend.device_of(like))
        shape = tuple(math.shape(like))
        return [math.broadcast_to(math.reshape(eye[index], feature_shape), shape) for index in range(size)]

    def _jacobian(self, f, u, x, mode: DifferentiationMode, u_feature_axes: int = 1, of: Callable | None = None) -> TensorType:
        """du/dx with the axes (*points, *features of u, components of x):
        one pullback per component of u (REVERSE) or one pushforward per
        component of x (FORWARD).

        `of`: where f is the gradient of a function (`_gradient_of`, second
        derivatives), that function; f then returns the gradient and the
        value of `of`, which goes to `of`."""
        math, grad = self.backend.math, self.backend.grad
        receiver = f if of is None else of
        if mode is DifferentiationMode.REVERSE:
            evaluates = u is None or grad.replays(mode)
            u, pullback, *inner = grad.vjp(f, x, u, has_aux=of is not None)
            _computed(receiver, inner[0] if inner else u if evaluates else None)
            features = tuple(math.shape(u))[-u_feature_axes:]
            rows = [pullback(unit) for unit in self._units(u, features)]
            jacobian = math.stack(rows, axis=-2)
            return math.reshape(jacobian, tuple(math.shape(jacobian))[:-2] + features + (math.shape(x)[-1],))
        columns = []
        for unit in self._units(x, (math.shape(x)[-1],)):
            u, column, *inner = grad.jvp(f, x, unit, has_aux=of is not None)
            _computed(receiver, inner[0] if inner else u)
            columns.append(column)
        return math.stack(columns, axis=-1)

    def _gradient_of(self, f) -> Callable:
        """x -> (d(sum of the scalar u)/dx, u): the gradient as a function,
        with the value of f computed on the way (for `has_aux`)."""

        def gradient(x):
            u, pullback = self.backend.grad.vjp(f, x)
            return pullback(self.backend.math.ones_like(u)), u

        return gradient

    def _second_derivatives(self, f, u, x, mode: DifferentiationMode) -> tuple[Callable, Any, Any]:
        """The gradient function (`_gradient_of`), the gradient at hand (or
        None) and the first-order mode of the outer derivative for a
        second-order mode."""
        gradient = self._gradient_of(f)
        if mode is DifferentiationMode.REVERSE_OVER_REVERSE:
            at_hand = None
            if u is not None:
                _, pullback = self.backend.grad.vjp(f, x, u)
                at_hand = pullback(self.backend.math.ones_like(u))
            return gradient, at_hand, DifferentiationMode.REVERSE
        return gradient, None, DifferentiationMode.FORWARD


def _computed(f: Callable | None, u: Any) -> None:
    """Hands u, computed while differentiating f, to f where it keeps it
    (None: not computed)."""
    if u is not None and isinstance(f, DifferentiatedFunction):
        f.computed(u)


class Gradient(DifferentialOperator[TensorType]):
    """The gradient of a scalar field u with respect to x."""

    ell_axes = EllipsisAxes()
    x_dim = AxesDim(None)

    def forward(
        self,
        u: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(1,)))],
        x: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(x_dim,)))],
    ) -> Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(x_dim,)))]:
        return self._direct(u, x)

    def operator(self, f, u, x, *others, differentiation):
        return self._jacobian(f, u, x, differentiation)[..., 0, :]


class Partial(Gradient[TensorType]):
    """The partial derivatives of a scalar field u with respect to the
    components of x (its gradient)."""


class NormalDerivative(DifferentialOperator[TensorType]):
    """The derivative of a scalar field u in the direction of unit normals."""

    ell_axes = EllipsisAxes()
    x_dim = AxesDim(None)
    u_dim = AxesDim(1)

    def forward(
        self,
        u: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(u_dim,)))],
        normals: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(x_dim,)))],
        x: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(x_dim,)))],
    ) -> Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(u_dim,)))]:
        return self._direct(u, x, normals)

    def operator(self, f, u, x, normals, differentiation):
        gradient = self._jacobian(f, u, x, differentiation)[..., 0, :]
        return self.backend.math.sum(gradient * normals, axis=-1, keepdims=True)


class Jacobian(DifferentialOperator[TensorType]):
    """The Jacobian of a vector field u with respect to x, rows by the
    components of u."""

    ell_axes = EllipsisAxes()
    x_dim = AxesDim(None)

    def forward(
        self,
        u: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(x_dim,)))],
        x: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(x_dim,)))],
    ) -> Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(x_dim, x_dim)))]:
        return self._direct(u, x)

    def operator(self, f, u, x, *others, differentiation):
        return self._jacobian(f, u, x, differentiation)


class Divergence(DifferentialOperator[TensorType]):
    """The divergence of a vector field u with respect to x."""

    ell_axes = EllipsisAxes()
    x_dim = AxesDim(None)

    def forward(
        self,
        u: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(x_dim,)))],
        x: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(x_dim,)))],
    ) -> Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(1,)))]:
        return self._direct(u, x)

    def operator(self, f, u, x, *others, differentiation):
        math = self.backend.math
        jacobian = self._jacobian(f, u, x, differentiation)
        return math.sum(math.diagonal(jacobian, axis1=-2, axis2=-1), axis=-1, keepdims=True)


class Rotation(DifferentialOperator[TensorType]):
    """The rotation (curl) of a 3D vector field u with respect to x."""

    ell_axes = EllipsisAxes()
    x_dim = AxesDim(None)

    def forward(
        self,
        u: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(3,)))],
        x: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(3,)))],
    ) -> Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(3,)))]:
        return self._direct(u, x)

    def operator(self, f, u, x, *others, differentiation):
        j = self._jacobian(f, u, x, differentiation)
        return self.backend.math.stack(
            [j[..., 2, 1] - j[..., 1, 2], j[..., 0, 2] - j[..., 2, 0], j[..., 1, 0] - j[..., 0, 1]], axis=-1
        )


class SymmetricGradient(DifferentialOperator[TensorType]):
    """The symmetric gradient 0.5 (∇u + ∇uᵀ) of a vector field u."""

    ell_axes = EllipsisAxes()
    u_dim = AxesDim(None)
    x_dim = AxesDim(None)

    def forward(
        self,
        u: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(u_dim,)))],
        x: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(x_dim,)))],
    ) -> Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(u_dim, x_dim)))]:
        return self._direct(u, x)

    def operator(self, f, u, x, *others, differentiation):
        jacobian = self._jacobian(f, u, x, differentiation)
        return 0.5 * (jacobian + self.backend.math.swapaxes(jacobian, -1, -2))


class MatrixDivergence(DifferentialOperator[TensorType]):
    """The divergence of each row of a matrix field u with respect to x."""

    ell_axes = EllipsisAxes()
    u_dim = AxesDim(None)
    x_dim = AxesDim(None)

    def forward(
        self,
        u: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(u_dim, x_dim)))],
        x: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(x_dim,)))],
    ) -> Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(u_dim,)))]:
        return self._direct(u, x)

    def operator(self, f, u, x, *others, differentiation):
        math = self.backend.math
        jacobian = self._jacobian(f, u, x, differentiation, u_feature_axes=2)
        return math.sum(math.diagonal(jacobian, axis1=-2, axis2=-1), axis=-1)


class Laplacian(DifferentialOperator[TensorType]):
    """The Laplacian (sum of the second derivatives) of a scalar field u."""

    order = 2
    ell_axes = EllipsisAxes()

    def forward(
        self,
        u: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(1,)))],
        x: Annotated[TensorType, DC(ell_axes, FeatureAxes())],
    ) -> Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(1,)))]:
        return self._direct(u, x)

    def operator(self, f, u, x, *others, differentiation):
        math, grad = self.backend.math, self.backend.grad
        gradient, at_hand, outer = self._second_derivatives(f, u, x, differentiation)
        units = self._units(x, (math.shape(x)[-1],))
        if outer is DifferentiationMode.REVERSE:
            _, pullback, inner = grad.vjp(gradient, x, at_hand, has_aux=True)
            _computed(f, inner)
            terms = [pullback(unit)[..., i : i + 1] for i, unit in enumerate(units)]
        else:
            terms = []
            for i, unit in enumerate(units):
                _, column, inner = grad.jvp(gradient, x, unit, has_aux=True)
                _computed(f, inner)
                terms.append(column[..., i : i + 1])
        return sum(terms[1:], terms[0])


class Hessian(DifferentialOperator[TensorType]):
    """The Hessian (all second derivatives) of a scalar field u."""

    order = 2
    ell_axes = EllipsisAxes()
    x_dim = AxesDim(None)

    def forward(
        self,
        u: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(1,)))],
        x: Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(x_dim,)))],
    ) -> Annotated[TensorType, DC(ell_axes, FeatureAxes(shape=(x_dim, x_dim)))]:
        return self._direct(u, x)

    def operator(self, f, u, x, *others, differentiation):
        gradient, at_hand, outer = self._second_derivatives(f, u, x, differentiation)
        return self._jacobian(gradient, at_hand, x, outer, of=f)
