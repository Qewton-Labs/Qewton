"""Sets on which constraints hold: domains, boundaries, parts, interfaces, products
and slices.

The set classes describe the structure symbolically: a boundary knows what it is the
boundary of, a product knows its factors, and each class answers the questions about
that structure itself. A domain may carry the geometry it was made from (see
`from_geometries.py`), and a part the id of the mesh marker it was made from. Both
stay out of equality: a set is its name and structure, so a set written by hand
equals the same set built from a mesh.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from typing import ClassVar

from qewton.config.variables import Variable
from qewton.geometries import DiscreteGeometry, Geometry, Marker, ProductGeometry


class SetNode(ABC):
    """A set in the space of its coordinates.

    Attributes:
        coordinates (tuple of Variable): The coordinates the set lives in, in the
            order of its factors.
        codim (int): How many dimensions the set lies below its coordinates: 0 for
            a full-dimensional set, 1 for a boundary.
        factors (tuple of SetNode): The factors of a product; any other set is its
            own single factor.
        sliced_coordinates (frozenset of Variable): The coordinates the set fixes
            to one value, such as t in Omega × {t = 0}.
        free_coordinates (frozenset of Variable): The coordinates a point of the
            set still varies in.
        whole (SetNode): The set a (nested) part is part of; any other set is its
            own whole.
        on_boundary (bool): Whether the set is a boundary, a part of one, or a
            product with such a factor.
        has_normal (bool): Whether the set has a normal: a boundary, an
            interface, or a part of either.
        discrete_geometry (DiscreteGeometry or None): The discrete geometry whose
            points values on the set sit at; None if it has none.

    Notes:
        Subclasses implement `coordinates`, `codim` and `__str__`, and override
        the other queries where their structure answers them differently.
        `named` says whether the text is a plain name, which needs no parentheses
        as the operand of ∂.
    """

    named: ClassVar[bool] = False

    @property
    @abstractmethod
    def coordinates(self) -> tuple[Variable, ...]: ...

    @property
    @abstractmethod
    def codim(self) -> int: ...

    @abstractmethod
    def __str__(self) -> str:
        """The set in mathematical notation, e.g. "∂Omega" or "Omega × I"."""

    def built_from(self) -> tuple[SetNode, ...]:
        """The sets this one is defined from: the set of a boundary or a part, the
        factors of a product, the sides of an interface; none for a domain or a
        slice.

        Returns:
            tuple of SetNode: The sets, in order.
        """
        return ()

    # A cached property, not a property, so that the field of `Product` takes its
    # place.
    @cached_property
    def factors(self) -> tuple[SetNode, ...]:
        return (self,)

    @property
    def sliced_coordinates(self) -> frozenset[Variable]:
        return frozenset().union(*(s.sliced_coordinates for s in self.built_from()))

    @property
    def free_coordinates(self) -> frozenset[Variable]:
        return frozenset(self.coordinates) - self.sliced_coordinates

    @property
    def whole(self) -> SetNode:
        return self

    @property
    def on_boundary(self) -> bool:
        return False

    @property
    def has_normal(self) -> bool:
        return False

    @property
    def discrete_geometry(self) -> DiscreteGeometry | None:
        return None

    def factor_along(self, coordinate: Variable) -> SetNode | None:
        """The factor that lives in `coordinate`, e.g. the time interval of
        Omega × I for t.

        Args:
            coordinate: A coordinate.

        Returns:
            SetNode or None: The factor; None if no factor lives in it.
        """
        return next((f for f in self.factors if coordinate in f.coordinates), None)

    def is_subset_of(self, other: SetNode) -> bool:
        """Whether this set lies provably inside `other`, from the declared
        structure alone; domain bounds are not modelled, so a slice of a coordinate
        lies inside that coordinate's domain.

        Args:
            other: The possibly larger set.

        Returns:
            bool: True if it is inside; False if that does not follow.
        """
        return self == other

    def lies_in(self, other: SetNode) -> bool:
        """Whether every point of this set lies in `other`, which may live in fewer
        coordinates: a subset of it, or a product with a factor that is one, as
        Gamma_D × I lies in Gamma_D.

        Args:
            other: The possibly larger set.

        Returns:
            bool: True if it lies inside; False if that does not follow.
        """
        return self.is_subset_of(other) or any(
            f.is_subset_of(other) for f in self.factors
        )

    def is_domain_of(self, coordinate: Variable) -> bool:
        """Whether this set is a domain of the coordinate `coordinate`.

        Args:
            coordinate: A coordinate.

        Returns:
            bool: True for a domain whose ambient coordinate it is.
        """
        del coordinate
        return False

    def marked_parts(self) -> tuple[Part, ...]:
        """The parts of this set named by the markers of a mesh: the subdomains of
        a domain, the boundary parts of a domain's boundary.

        Returns:
            tuple of Part: One part per marker, carrying its id; empty for sets
                without a marked mesh.
        """
        return ()

    def covered_by_markers(self, ids: set[int]) -> bool:
        """Whether the mesh markers `ids` cover this set entirely (see
        `marked_parts`).

        Args:
            ids: Marker ids.

        Returns:
            bool: False for sets without a marked mesh.
        """
        del ids
        return False

    def boundary_markers(self) -> tuple[Marker, ...]:
        """The mesh markers that name parts of the boundary of this set.

        Returns:
            tuple of Marker: Empty for sets without a marked mesh.
        """
        return ()

    def boundary_covered_by_markers(self, ids: set[int]) -> bool:
        """Whether the mesh markers `ids` cover the boundary of this set entirely.

        Args:
            ids: Marker ids.

        Returns:
            bool: False for sets without a marked mesh.
        """
        del ids
        return False

    def operand_text(self) -> str:
        """The text of the set as an operand, as of ∂: in parentheses unless it is
        a plain name.

        Returns:
            str: The text.
        """
        return str(self) if self.named else f"({self})"

    def __mul__(self, other: object) -> SetNode:
        """The product of this set and `other`, e.g. `Omega * I`."""
        if not isinstance(other, SetNode):
            return NotImplemented
        return Product(self, other)


def check_set(value: object) -> SetNode:
    """`value`, if it is a set.

    Raises:
        TypeError: If it is not.
    """
    if not isinstance(value, SetNode):
        raise TypeError(f"Expected a set, got {type(value).__name__}.")
    return value


def check_coordinate(variable: object) -> Variable:
    """`variable`, if it can be a coordinate: a Variable with a positive integer dim
    that is no product of others.

    Raises:
        ValueError: If it is no such Variable.
    """
    if not isinstance(variable, Variable):
        raise ValueError(f"A coordinate is a Variable, got {type(variable).__name__}.")
    if variable.is_composite:
        raise ValueError(
            f"{variable.name} is a product of coordinates; a single coordinate is "
            "needed here."
        )
    if not isinstance(variable.dim, int) or variable.dim < 1:
        raise ValueError(
            f"The coordinate {variable.name!r} needs a positive integer dim, got "
            f"dim={variable.dim!r}."
        )
    return variable


def check_coordinate_product(variable: object) -> Variable:
    """`variable`, if it is a coordinate or a product of coordinates such as x * t:
    each of its quantities is a coordinate.

    Raises:
        ValueError: If it is neither.
    """
    if not isinstance(variable, Variable):
        raise ValueError(f"A coordinate is a Variable, got {type(variable).__name__}.")
    for quantity in variable.quantities:
        check_coordinate(quantity)
    return variable


def coordinates_text(coordinates: Iterable[Variable]) -> str:
    """Coordinates as messages show them: their names, sorted and comma-separated,
    e.g. "t, x"."""
    return ", ".join(sorted(str(coordinate.name) for coordinate in coordinates))


def with_factors(sets: Iterable[SetNode]) -> tuple[SetNode, ...]:
    """The sets together with the factors of every product among them, in order of
    first appearance and without repeats."""
    return tuple(dict.fromkeys(found for node in sets for found in (node, *node.factors)))


@dataclass(frozen=True)
class Domain(SetNode):
    """An open set named `name`, e.g. Omega.

    Args:
        name: The name.
        ambient: The coordinate the domain lives in; taken from `geometry` if
            that is given.
        geometry: The geometry the domain was made from, continuous or discrete;
            the markers of a mesh name its parts. Left out of equality.

    Attributes:
        name (str): The name.
        ambient (Variable): The coordinate the domain lives in.
        geometry (Geometry or None): The geometry it was made from.
        has_markers (bool): Whether its mesh names subdomains or boundary parts.

    Raises:
        TypeError: For a geometry that is no single-coordinate geometry.
        ValueError: Without ambient and geometry, or if they disagree.
    """

    named: ClassVar[bool] = True

    name: str
    ambient: Variable | None = None
    geometry: Geometry | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if self.geometry is not None:
            self._take_ambient_of_geometry()
        if self.ambient is None:
            raise ValueError(f"Domain {self.name!r} needs an ambient coordinate.")
        check_coordinate(self.ambient)

    def _take_ambient_of_geometry(self) -> None:
        geometry = self.geometry
        if not isinstance(geometry, Geometry) or isinstance(geometry, ProductGeometry):
            raise TypeError(
                f"Domain {self.name!r} needs the geometry of one coordinate, got "
                f"{type(geometry).__name__}; a product geometry gives a product of "
                "domains, see domain()."
            )
        if self.ambient is not None and self.ambient != geometry.variable:
            raise ValueError(
                f"Domain {self.name!r}: ambient {self.ambient.name!r} differs from the "
                f"geometry's coordinate {geometry.variable.name!r}."
            )
        # Frozen dataclass: the derived field is set with object.__setattr__.
        object.__setattr__(self, "ambient", geometry.variable)

    @property
    def coordinates(self) -> tuple[Variable, ...]:
        return (self.ambient,)  # type: ignore[return-value]

    @property
    def codim(self) -> int:
        return 0

    def __str__(self) -> str:
        return self.name

    def is_domain_of(self, coordinate: Variable) -> bool:
        return self.ambient == coordinate

    @property
    def discrete_geometry(self) -> DiscreteGeometry | None:
        geometry = self.geometry
        return geometry if isinstance(geometry, DiscreteGeometry) else None

    @property
    def has_markers(self) -> bool:
        geometry = self.geometry
        if geometry is None:
            return False
        return bool(geometry.subdomain_markers() or geometry.boundary_markers())

    def marked_parts(self) -> tuple[Part, ...]:
        if self.geometry is None:
            return ()
        return Part.of_markers(self.geometry.subdomain_markers(), self)

    def covered_by_markers(self, ids: set[int]) -> bool:
        return self.geometry is not None and self.geometry.covers_cells(ids)

    def boundary_markers(self) -> tuple[Marker, ...]:
        if self.geometry is None:
            return ()
        return self.geometry.boundary_markers()

    def boundary_covered_by_markers(self, ids: set[int]) -> bool:
        return self.geometry is not None and self.geometry.covers_boundary(ids)


@dataclass(frozen=True)
class Boundary(SetNode):
    """The boundary of `of`, one dimension lower.

    Args:
        of: The set it bounds.

    Attributes:
        of (SetNode): The set it bounds.
    """

    of: SetNode

    def __post_init__(self):
        check_set(self.of)

    @property
    def coordinates(self) -> tuple[Variable, ...]:
        return self.of.coordinates

    @property
    def codim(self) -> int:
        return self.of.codim + 1

    def __str__(self) -> str:
        return f"∂{self.of.operand_text()}"

    def built_from(self) -> tuple[SetNode, ...]:
        return (self.of,)

    @property
    def on_boundary(self) -> bool:
        return True

    @property
    def has_normal(self) -> bool:
        return True

    def marked_parts(self) -> tuple[Part, ...]:
        return Part.of_markers(self.of.boundary_markers(), self)

    def covered_by_markers(self, ids: set[int]) -> bool:
        return self.of.boundary_covered_by_markers(ids)


@dataclass(frozen=True)
class Part(SetNode):
    """A named piece of `of`, e.g. Gamma_D of the boundary of Omega.

    Args:
        name: The name.
        of: The set it is a piece of.
        marker_id: The id of the mesh marker it was made from, if any; left out
            of equality.

    Attributes:
        name (str): The name.
        of (SetNode): The set it is a piece of.
        marker_id (int or None): The id of its mesh marker.
        resolved_marker_id (int or None): Its own marker id, else that of the
            marker of its name on the mesh of `of`, so that a part written by hand
            binds to the mesh too; None if there is none.
    """

    named: ClassVar[bool] = True

    name: str
    of: SetNode
    marker_id: int | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        check_set(self.of)

    @classmethod
    def of_markers(cls, markers: Iterable[Marker], of: SetNode) -> tuple[Part, ...]:
        """One part of `of` per mesh marker, named like it and carrying its id.

        Args:
            markers: The markers.
            of: The set they mark.

        Returns:
            tuple of Part: The parts, in the order of the markers.
        """
        return tuple(cls(marker.name, of, marker_id=marker.id) for marker in markers)

    @property
    def coordinates(self) -> tuple[Variable, ...]:
        return self.of.coordinates

    @property
    def codim(self) -> int:
        return self.of.codim

    def __str__(self) -> str:
        return self.name

    def built_from(self) -> tuple[SetNode, ...]:
        return (self.of,)

    @property
    def whole(self) -> SetNode:
        return self.of.whole

    @property
    def on_boundary(self) -> bool:
        return self.of.on_boundary

    @property
    def has_normal(self) -> bool:
        return self.of.has_normal

    def is_subset_of(self, other: SetNode) -> bool:
        return super().is_subset_of(other) or self.of.is_subset_of(other)

    @property
    def resolved_marker_id(self) -> int | None:
        if self.marker_id is not None:
            return self.marker_id
        marked = self.of.marked_parts()
        return next((p.marker_id for p in marked if p.name == self.name), None)


@dataclass(frozen=True)
class Interface(SetNode):
    """The common boundary of two subdomains `first` and `second` of one domain; its
    normal points from `first` into `second`.

    Args:
        first: The subdomain the normal points away from.
        second: The subdomain the normal points into.

    Attributes:
        first (Part): The subdomain the normal points away from.
        second (Part): The subdomain the normal points into.
        sides (tuple of Part): `first`, then `second`.

    Raises:
        TypeError: If a side is no part.
        ValueError: For equal sides, sides of different sets, or boundary parts.
    """

    first: Part
    second: Part

    def __post_init__(self):
        for side in self.sides:
            if not isinstance(side, Part):
                raise TypeError(f"An interface lies between two parts, got {side!r}.")
        if self.first == self.second:
            raise ValueError("An interface needs two different subdomains.")
        if self.first.of != self.second.of:
            raise ValueError("The two sides of an interface must be parts of one set.")
        if self.first.on_boundary:
            raise ValueError("An interface lies between subdomains, not boundary parts.")

    @property
    def sides(self) -> tuple[Part, Part]:
        return (self.first, self.second)

    @property
    def coordinates(self) -> tuple[Variable, ...]:
        return self.first.coordinates

    @property
    def codim(self) -> int:
        return self.first.codim + 1

    def __str__(self) -> str:
        return f"{self.first} | {self.second}"

    def built_from(self) -> tuple[SetNode, ...]:
        return self.sides

    @property
    def has_normal(self) -> bool:
        return True


@dataclass(frozen=True, init=False)
class Product(SetNode):
    """A product of sets on disjoint coordinates, e.g. Omega × I.

    Written `Product(Omega, I)`, `Product((Omega, I))` or `Omega * I`. Nested products
    are flattened, so `(A * B) * C == Product(A, B, C)`.

    Args:
        *given: The factors, or one sequence of them.

    Raises:
        ValueError: Without factors, or for factors that share a coordinate.
    """

    factors: tuple[SetNode, ...]  # type: ignore[assignment]

    def __init__(self, *given: SetNode | Iterable[SetNode]):
        if len(given) == 1 and isinstance(given[0], (tuple, list)):
            given = tuple(given[0])
        flat = tuple(factor for g in given for factor in check_set(g).factors)
        object.__setattr__(self, "factors", flat)
        self._check_factors()

    def _check_factors(self) -> None:
        if not self.factors:
            raise ValueError("A product needs at least one factor.")
        seen: set[Variable] = set()
        for factor in self.factors:
            shared = seen & set(factor.coordinates)
            if shared:
                names = coordinates_text(shared)
                raise ValueError(f"The factors of a product share coordinates {names}.")
            seen |= set(factor.coordinates)

    @property
    def coordinates(self) -> tuple[Variable, ...]:
        return tuple(c for factor in self.factors for c in factor.coordinates)

    @property
    def codim(self) -> int:
        return sum(factor.codim for factor in self.factors)

    def __str__(self) -> str:
        return " × ".join(str(factor) for factor in self.factors)

    def built_from(self) -> tuple[SetNode, ...]:
        return self.factors

    @property
    def on_boundary(self) -> bool:
        return any(factor.on_boundary for factor in self.factors)

    def is_subset_of(self, other: SetNode) -> bool:
        if super().is_subset_of(other):
            return True
        if len(self.factors) != len(other.factors):
            return False
        # Each factor lies inside the factor of `other` in the same coordinates.
        along = {factor.coordinates: factor for factor in other.factors}
        return all(
            mine.coordinates in along and mine.is_subset_of(along[mine.coordinates])
            for mine in self.factors
        )


@dataclass(frozen=True)
class Slice(SetNode):
    """The slice {axis = value} of a one-dimensional coordinate, e.g. {t = 0}.

    Args:
        axis: The coordinate it fixes.
        value: The value it fixes it to.

    Attributes:
        axis (Variable): The coordinate it fixes.
        value (float): The value it fixes it to.

    Raises:
        ValueError: For a coordinate of more than one dimension.
        TypeError: For a value that is no number.
    """

    axis: Variable
    value: float

    def __post_init__(self):
        check_coordinate(self.axis)
        if self.axis.dim != 1:
            raise ValueError(
                f"A slice fixes one value, so {self.axis.name!r} must have dim 1."
            )
        object.__setattr__(self, "value", self.axis.value_of(self.value))

    @property
    def coordinates(self) -> tuple[Variable, ...]:
        return (self.axis,)

    @property
    def codim(self) -> int:
        return 1

    def __str__(self) -> str:
        return f"{{{self.axis.name} = {self.value:g}}}"

    @property
    def sliced_coordinates(self) -> frozenset[Variable]:
        return frozenset({self.axis})

    def is_subset_of(self, other: SetNode) -> bool:
        return super().is_subset_of(other) or other.is_domain_of(self.axis)
