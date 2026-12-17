"""Derivative orders: how often each function in an expression is differentiated.

Every occurrence of a function sits below a path of derivatives, outermost first: in
d(lap(u, x), t) the occurrence of u has d along t of order 1 and lap along x of order
2. Each derivative on the path is a `Differentiation`: its order, the coordinates it
is taken along and the scalar directions it acts in, x_1 and x_2 for lap(u, x) and
x_1 alone for d(u, x[0]).

The order of one occurrence along some coordinates is the sum of the orders of the
derivatives on its path taken along one of them: ∂²u/∂x∂y is of spatial order 2,
lap(u, x) of order 2 for any dimension of x, and grad(u, x * t) of spatial order 1
and time order 1. The order of a function is the highest over its occurrences, so
u_xx + u_y is of spatial order 2.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from qewton.config.variables import Variable


@dataclass(frozen=True)
class Differentiation:
    """One derivative: its `order` along each of the coordinates in `along`.

    Args:
        order: The derivative order.
        along: The coordinates it is taken along.
        directions: The scalar directions it acts in: every component of a
            coordinate it is taken along as a whole, or the one component it is
            taken along.

    Attributes:
        order (int): The derivative order.
        along (frozenset of Variable): The coordinates it is taken along.
        directions (frozenset of Variable): The scalar directions it acts in, e.g.
            x_1 and x_2 for ∇_x, x_1 for ∂_{x_1}.
    """

    order: int
    along: frozenset[Variable]
    directions: frozenset[Variable]

    def spatial(self, time: Variable | None) -> int:
        """Its order if it is taken along a coordinate other than `time`.

        Args:
            time: The time coordinate, or None.

        Returns:
            int: The order, or 0.
        """
        return self.order if self.along - {time} else 0

    def temporal(self, time: Variable | None) -> int:
        """Its order if it is taken along `time`.

        Args:
            time: The time coordinate, or None.

        Returns:
            int: The order, or 0 (always without time).
        """
        return self.order if time is not None and time in self.along else 0

    def along_coordinate(self, coordinate: Variable) -> int:
        """Its order if it is taken along `coordinate`.

        Args:
            coordinate: A coordinate.

        Returns:
            int: The order, or 0.
        """
        return self.order if coordinate in self.along else 0


Path = tuple[Differentiation, ...]


@dataclass(frozen=True)
class DerivativeOrders:
    """The derivative paths of the occurrences of one function in an expression.

    Args:
        paths: One path per distinct occurrence; a function that is not
            differentiated has the empty path.

    Attributes:
        paths (frozenset of Path): The paths.
        coordinates (frozenset of Variable): The coordinates some occurrence is
            differentiated along.
        by_coordinate (dict): The highest order along each coordinate
            differentiated along, e.g. {x: 2, t: 1} for the heat equation.
        order (int): The highest order of an occurrence along all coordinates
            together, e.g. 3 for ∂_t Δu.
    """

    paths: frozenset[Path]

    @classmethod
    def of(cls, paths: Iterable[Path]) -> DerivativeOrders:
        """The orders of occurrences with the given paths.

        Args:
            paths: The derivative path of each occurrence.

        Returns:
            DerivativeOrders: Their orders.
        """
        return cls(frozenset(paths))

    def _highest(self, order: Callable[[Differentiation], int]) -> int:
        # The highest sum of `order` over the derivatives of a path.
        return max((sum(order(step) for step in path) for path in self.paths), default=0)

    def spatial(self, time: Variable | None) -> int:
        """The highest order of an occurrence along coordinates other than `time`.

        Args:
            time: The time coordinate, or None for a problem without time.

        Returns:
            int: The order.
        """
        return self._highest(lambda step: step.spatial(time))

    def temporal(self, time: Variable | None) -> int:
        """The highest order of an occurrence along `time`.

        Args:
            time: The time coordinate, or None.

        Returns:
            int: The order; 0 without time.
        """
        return self._highest(lambda step: step.temporal(time))

    def along(self, coordinate: Variable) -> int:
        """The highest order of an occurrence along `coordinate`.

        Args:
            coordinate: A coordinate.

        Returns:
            int: The order.
        """
        return self._highest(lambda step: step.along_coordinate(coordinate))

    @property
    def coordinates(self) -> frozenset[Variable]:
        return frozenset(c for path in self.paths for step in path for c in step.along)

    @property
    def by_coordinate(self) -> dict[Variable, int]:
        return {c: self.along(c) for c in sorted(self.coordinates, key=str)}

    @property
    def order(self) -> int:
        return self._highest(lambda step: step.order)

    def merged(self, other: DerivativeOrders) -> DerivativeOrders:
        """The orders of the occurrences of both.

        Args:
            other: The orders of other occurrences of the same function.

        Returns:
            DerivativeOrders: The orders of all of them.
        """
        return DerivativeOrders(self.paths | other.paths)
