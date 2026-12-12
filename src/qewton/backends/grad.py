from abc import abstractmethod
from collections.abc import Callable
from enum import Enum
from typing import Any

from qewton.backends.base import Backend, TensorType


class DifferentiationMode(Enum):
    """How a differential operator differentiates.

    First-order operators (gradient, Jacobian, divergence, ...) use
    `REVERSE` (one pass per output component) or `FORWARD` (one pass per
    input direction); second-order operators (Laplacian, Hessian) combine
    two of them. `AUTO` lets the backend choose the faster mode for the
    sizes of the values (`GradBackend.auto_mode`).
    """

    AUTO = "auto"
    REVERSE = "reverse"
    FORWARD = "forward"
    REVERSE_OVER_REVERSE = "reverse over reverse"
    FORWARD_OVER_REVERSE = "forward over reverse"


#: The modes of first- and of second-order operators, besides `AUTO`.
FIRST_ORDER_MODES = (DifferentiationMode.REVERSE, DifferentiationMode.FORWARD)
SECOND_ORDER_MODES = (DifferentiationMode.REVERSE_OVER_REVERSE, DifferentiationMode.FORWARD_OVER_REVERSE)


class DifferentiatedFunction:
    """A function x -> u that a differential operator differentiates, with
    the value of u computed on the way.

    A backend that evaluates the function again to differentiate it
    (`GradBackend.replays`) returns u besides the derivative, also from
    the inner pass of a second derivative (`has_aux`); the operator keeps
    it in `u`. A graph then uses it in place of the u it computed
    before, so a compiled step does not compute u twice (once for u, once
    inside the derivative) and differentiates through one of them only.

    Args:
        function: x -> u.
    """

    def __init__(self, function: Callable) -> None:
        self._function = function
        #: The value of u computed while differentiating; None before.
        self.u: Any = None

    def __call__(self, x: Any) -> Any:
        return self._function(x)

    def computed(self, u: Any) -> None:
        """Keeps `u`, the value of the function at the differentiated x
        (the first one where several passes computed it)."""
        if self.u is None:
            self.u = u


class GradBackend(Backend[TensorType], protocol=True):
    """The primitives of automatic differentiation a backend provides.

    A function `f` maps a value x to a value u; both have a batch of points
    in their leading axes and their components in the trailing ones, and
    points do not depend on each other. Differential operators
    (`qewton.algorithms.building_blocks.derivatives`) are built from these
    primitives once for every backend.

    `u`, where a primitive takes it, is the value f(x) when it is at hand
    with what the backend needs to differentiate it (e.g. torch's autograd
    graph), else None; a backend that cannot use it computes f(x) itself.
    """

    @staticmethod
    @abstractmethod
    def vjp(f: Callable, x: Any, u: Any = None, has_aux: bool = False) -> tuple:
        """u = f(x) and its pullback, which maps a cotangent of u (the shape
        of u) to the vector-Jacobian product (the shape of x).

        With `has_aux`, f returns u and a further value, which is not
        differentiated; it comes third, (u, pullback, aux), and is None where
        the backend does not evaluate f (u given and at hand)."""

    @staticmethod
    @abstractmethod
    def jvp(f: Callable, x: Any, tangent: Any, has_aux: bool = False) -> tuple:
        """u = f(x) and the Jacobian-vector product with `tangent` (the
        shape of x), which has the shape of u.

        With `has_aux`, f returns u and a further value, which is not
        differentiated; it comes third, (u, jvp, aux)."""

    @staticmethod
    @abstractmethod
    def custom_vjp(f: Callable, vjp: Callable) -> Callable:
        """`f` with `vjp` as its derivative rule.

        `f` takes values positionally and returns a value or a tuple of
        values. `vjp(inputs, outputs, cotangents)` gets the tuple of inputs,
        the outputs as `f` returned them and their cotangents in the same
        form, and returns one cotangent per input (None for zeros). A rule
        in operations of the backend is differentiated again (derivatives
        of any order). Reverse mode only: forward mode through `f` fails.
        """

    @staticmethod
    @abstractmethod
    def track(x: Any) -> TensorType:
        """x prepared for differentiation before values are computed from
        it (torch: `requires_grad`); unchanged where not needed."""

    @staticmethod
    @abstractmethod
    def constant(x: Any) -> TensorType:
        """x as a value derivatives do not follow (torch `detach`, JAX and
        TF `stop_gradient`), e.g. parameters in a validation run, whose
        derivatives no step needs."""

    @staticmethod
    @abstractmethod
    def replays(mode: DifferentiationMode) -> bool:
        """Whether differentiating in `mode` evaluates f again, rather than
        using the values at hand."""

    @staticmethod
    @abstractmethod
    def auto_mode(order: int, x_size: int | None, u_size: int | None) -> DifferentiationMode:
        """The faster mode in this backend for an operator of `order` (1 or
        2) on x with `x_size` and u with `u_size` components (None where
        unknown)."""
