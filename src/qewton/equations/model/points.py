"""PointLayout: the points of the discrete geometry of a set, as samples on the set
are laid out at them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from qewton.config.variables import Variable
from qewton.equations.geometry import SetNode, Shape
from qewton.geometries.base import DiscreteGeometry, Structure

if TYPE_CHECKING:
    from qewton.equations.model.task import Task


@dataclass(frozen=True)
class PointLayout:
    """The points of a discrete geometry: their array `shape` (without the
    coordinate axis) and how they are connected."""

    shape: Shape
    structure: Structure

    @classmethod
    def of(cls, node: SetNode, task: Task | None = None) -> PointLayout | None:
        """The points of the discrete geometry of `node`, as `task` gives it (see
        `Task.geometry_of`), without a task the one it was made from; for a
        product, its factors' points one after the other, connected as the product
        of their geometries. None if it has no discrete geometry."""
        geometries = [_geometry_of(factor, task) for factor in node.factors]
        if any(geometry is None for geometry in geometries):
            return None
        shape = tuple(int(n) for g in geometries for n in g.shape)  # type: ignore[union-attr]
        structure = Structure.of_product(g.structure for g in geometries)  # type: ignore[union-attr]
        return cls(shape, structure)

    @classmethod
    def geometries(
        cls, node: SetNode, task: Task | None = None
    ) -> dict[Variable, DiscreteGeometry]:
        """The discrete geometry of each coordinate of `node` that has one: that of
        `node` itself, or for a product those of its factors."""
        found: dict[Variable, DiscreteGeometry] = {}
        for factor in node.factors:
            geometry = _geometry_of(factor, task)
            if geometry is not None and len(factor.ordered_coordinates) == 1:
                (coordinate,) = factor.ordered_coordinates
                found[coordinate] = geometry
        return found


def _geometry_of(node: SetNode, task: Task | None) -> DiscreteGeometry | None:
    """The discrete geometry of `node` in `task`, or without a task its own."""
    return node.discrete_geometry if task is None else task.geometry_of(node)
