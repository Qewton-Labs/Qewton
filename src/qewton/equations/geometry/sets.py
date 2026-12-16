"""Sets on which constraints hold: domains, boundaries, parts, interfaces, products
and slices.

The set classes describe the structure symbolically: a boundary knows what it is the
boundary of, a product knows its factors. Each class answers the questions the other
layers ask about that structure itself, e.g. `region.containing_boundary` or
`node.depends_on(source)`.

A domain may carry the geometry it was made from (see `geometry_sets.py`); the parts
its mesh markers name each carry their marker id. The geometry and the marker ids
stay out of equality: a set is its name and structure, so a set written symbolically
equals the same set built from a mesh, and the analysis does not depend on how a set
is discretized.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

from qewton.config.variables import Variable
from qewton.equations.geometry.coordinates import check_coordinate
from qewton.equations.printable import Printable
from qewton.geometries import DiscreteGeometry, Geometry, Marker, ProductGeometry

if TYPE_CHECKING:
    from qewton.equations.geometry.declarations import Partition


# The questions every set answers about its structure.
# pylint: disable-next=too-many-public-methods
class SetNode(Printable, ABC):
    """A set inside the coordinates given by `coordinates`."""

    @property
    @abstractmethod
    def ordered_coordinates(self) -> tuple[Variable, ...]:
        """The coordinates the set lives in, in the order of its factors."""

    @property
    def coordinates(self) -> frozenset[Variable]:
        """The coordinates the set lives in."""
        return frozenset(self.ordered_coordinates)

    @property
    @abstractmethod
    def codim(self) -> int:
        """How many dimensions the set is below its coordinates: 0 for a
        full-dimensional set, 1 for a boundary, and so on."""

    @abstractmethod
    def describe(self) -> str:
        """What kind of set this is, in words, e.g. "boundary of Omega"."""

    def built_from(self) -> tuple[SetNode, ...]:
        """The sets this one is defined from: the set of a boundary or a part, the
        factors of a product, the two sides of an interface. A domain or a slice is
        built from nothing."""
        return ()

    @property
    def label(self) -> str:
        """An ASCII identifier for the set, e.g. "dOmega" for ∂Omega; used to name
        things after it, such as the batch axis of a varying set."""
        return str(self)

    # region Structure
    @cached_property
    def factors(self) -> tuple[SetNode, ...]:
        """The factors of a product (products are flat); any other set is its own
        factor."""
        return (self,)

    @property
    def whole(self) -> SetNode:
        """The set a (possibly nested) part is a part of: the domain of a subdomain,
        the boundary of a boundary part; any other set is its own whole."""
        return self

    @property
    def on_boundary(self) -> bool:
        """Whether the set is a boundary, or a part of one; a part of a domain is
        not."""
        return False

    @property
    def has_normal(self) -> bool:
        """Whether the set has a normal: a boundary, an interface, or a part of
        either."""
        return False

    @property
    def containing_boundary(self) -> Boundary | None:
        """The boundary the set, or one of its factors, lies on, e.g. ∂Omega for
        Gamma_D x I; None if there is none."""
        return None

    @property
    def containing_interface(self) -> Interface | None:
        """The interface the set is, or has as a factor, e.g. Gamma for Gamma x I;
        None if there is none."""
        return None

    def factor_along(self, coordinate: Variable | None) -> SetNode | None:
        """The factor that lives in `coordinate`, e.g. the time interval of Omega x I
        for t; None if there is none or `coordinate` is None."""
        if coordinate is None:
            return None
        return next((f for f in self.factors if coordinate in f.coordinates), None)

    def spatial_factors(self, time: Variable | None) -> tuple[SetNode, ...]:
        """The factors that are not the time interval of `time`: Omega of
        Omega x I, X and Y of X x Y; all factors if `time` is None."""
        return tuple(f for f in self.factors if f.coordinates != {time})

    def spatial_factor(self, time: Variable | None) -> SetNode | None:
        """The first factor that is not the time interval of `time` (see
        `spatial_factors`); None if there is none."""
        return next(iter(self.spatial_factors(time)), None)

    @property
    def sliced_coordinates(self) -> frozenset[Variable]:
        """The coordinates the set fixes to a single value, such as t in
        Omega x {t = 0}."""
        return frozenset().union(*(p.sliced_coordinates for p in self.built_from()))

    @property
    def free_coordinates(self) -> frozenset[Variable]:
        """The coordinates a point of the set still varies in: its coordinates
        minus the sliced ones."""
        return self.coordinates - self.sliced_coordinates

    # endregion

    # region Relations between sets
    def is_subset_of(self, other: SetNode) -> bool:
        """Whether this set is provably inside `other`, from the declared structure.

        This is a sufficient test, not a complete one. There is no set algebra, and
        Domain bounds are not modelled, so a slice of a coordinate counts as inside
        that coordinate's domain.
        """
        return self == other

    def is_domain_of(self, coordinate: Variable) -> bool:
        """Whether this set is the domain of the coordinate `coordinate`."""
        del coordinate
        return False

    def depends_on(self, source: SetNode, partitions: Sequence[Partition] = ()) -> bool:
        """Whether this set changes when `source` changes, e.g. when `source` varies.

        It does if it is `source`, if a set it is built from depends on `source` (the
        boundary of a moving domain), or if both are parts of one of the
        `partitions`: the parts fill the whole, so one cannot move alone. A whole
        with a moving part stays where it is.
        """
        if self == source:
            return True
        if any(p.depends_on(source, partitions) for p in self.built_from()):
            return True
        return any(self in p.parts and source in p.parts for p in partitions)

    # endregion

    # region Mesh markers
    @property
    def domain_with_geometry(self) -> Domain | None:
        """The domain made from a geometry that this set is or bounds: the set itself
        if it is a domain with a geometry, the domain of a boundary; None for other
        sets. Its geometry's mesh markers name the parts of this set."""
        return None

    @property
    def discrete_geometry(self) -> DiscreteGeometry | None:
        """The discrete geometry the set was made from, whose points its values
        sit at: that of a domain made from one; None for other sets."""
        return None

    def marked_parts(self) -> tuple[Part, ...]:
        """The parts of this set named by the markers of a mesh: the subdomains of
        a domain, the boundary parts of a domain's boundary; () for other sets."""
        return ()

    def covered_by_markers(self, ids: set[int]) -> bool:
        """Whether the mesh markers `ids` cover this set entirely (see
        `marked_parts`); False for sets without a marked mesh."""
        del ids
        return False

    # endregion

    def __mul__(self, other: object) -> SetNode:
        if not isinstance(other, SetNode):
            return NotImplemented
        return Product(self, other)


def check_set(obj: object) -> SetNode:
    """Return `obj` if it is a set, otherwise raise TypeError."""
    if not isinstance(obj, SetNode):
        raise TypeError(f"Expected a set, got {type(obj).__name__}.")
    return obj


def with_factors(sets: Iterable[SetNode]) -> tuple[SetNode, ...]:
    """The sets, together with the factors of every product among them, in order of
    first appearance and without repeats."""
    return tuple(dict.fromkeys(found for node in sets for found in (node, *node.factors)))


def parts_among(sets: Iterable[SetNode]) -> tuple[Part, ...]:
    """The parts among `sets`, in order."""
    return tuple(node for node in sets if isinstance(node, Part))


def _parts(markers: tuple[Marker, ...], whole: SetNode) -> tuple[Part, ...]:
    """One `Part` of `whole` per marker, carrying its id."""
    return tuple(Part(m.name, whole, marker_id=m.id) for m in markers)


@dataclass(frozen=True)
class Domain(SetNode):
    """An open set named `name`, e.g. Omega.

    Give either `ambient`, the coordinate, or a `geometry`, whose coordinate then
    becomes `ambient` (see `domain`, which also takes the geometry's name). The
    geometry may be continuous or a mesh, whose markers name its parts. It is left
    out of equality and hashing: the same named set is the same set however it is
    discretized, and a task may still bind another mesh to it.
    """

    name: str
    ambient: Variable | None = None
    geometry: Geometry | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if self.geometry is not None:
            if not isinstance(self.geometry, Geometry) or isinstance(
                self.geometry, ProductGeometry
            ):
                raise TypeError(
                    f"Domain {self.name!r} needs the geometry of one coordinate, got "
                    f"{type(self.geometry).__name__}; a product geometry gives a "
                    "product of domains, see domain()."
                )
            if self.ambient is not None and self.ambient != self.geometry.variable:
                raise ValueError(
                    f"Domain {self.name!r}: ambient {self.ambient.name!r} does not match "
                    f"the geometry's coordinate {self.geometry.variable.name!r}."
                )
            # Frozen dataclass: the derived field is set with object.__setattr__.
            object.__setattr__(self, "ambient", self.geometry.variable)
        if self.ambient is None:
            raise ValueError(
                f"Domain {self.name!r} needs an ambient coordinate or a geometry."
            )
        check_coordinate(self.ambient)

    @property
    def ordered_coordinates(self) -> tuple[Variable, ...]:
        return (self.ambient,)  # type: ignore[return-value]

    @property
    def codim(self) -> int:
        return 0

    def describe(self) -> str:
        names = ", ".join(sorted(str(c.name) for c in self.coordinates))
        return f"domain in {names}"

    @property
    def label(self) -> str:
        return self.name

    def is_domain_of(self, coordinate: Variable) -> bool:
        return self.ambient == coordinate

    @property
    def domain_with_geometry(self) -> Domain | None:
        return None if self.geometry is None else self

    @property
    def discrete_geometry(self) -> DiscreteGeometry | None:
        geometry = self.geometry
        return geometry if isinstance(geometry, DiscreteGeometry) else None

    @property
    def has_markers(self) -> bool:
        """Whether the mesh of the geometry names subdomains or boundary parts."""
        if self.geometry is None:
            return False
        return bool(self.geometry.subdomain_markers() or self.geometry.boundary_markers())

    def marked_parts(self) -> tuple[Part, ...]:
        if self.geometry is None:
            return ()
        return _parts(self.geometry.subdomain_markers(), self)

    def covered_by_markers(self, ids: set[int]) -> bool:
        return self.geometry is not None and self.geometry.covers_cells(ids)


@dataclass(frozen=True)
class Boundary(SetNode):
    """The boundary of `of`, one dimension lower."""

    of: SetNode

    def __post_init__(self):
        check_set(self.of)

    @property
    def ordered_coordinates(self) -> tuple[Variable, ...]:
        return self.of.ordered_coordinates

    @property
    def codim(self) -> int:
        return self.of.codim + 1

    def describe(self) -> str:
        return f"boundary of {self.of}"

    def built_from(self) -> tuple[SetNode, ...]:
        return (self.of,)

    @property
    def label(self) -> str:
        return f"d{self.of.label}"

    @property
    def on_boundary(self) -> bool:
        return True

    @property
    def has_normal(self) -> bool:
        return True

    @property
    def containing_boundary(self) -> Boundary | None:
        return self

    @property
    def domain_with_geometry(self) -> Domain | None:
        domain = self.of.domain_with_geometry
        return domain if domain is self.of else None

    def marked_parts(self) -> tuple[Part, ...]:
        domain = self.domain_with_geometry
        if domain is None or domain.geometry is None:
            return ()
        return _parts(domain.geometry.boundary_markers(), self)

    def covered_by_markers(self, ids: set[int]) -> bool:
        domain = self.domain_with_geometry
        if domain is None or domain.geometry is None:
            return False
        return domain.geometry.covers_boundary(ids)


@dataclass(frozen=True)
class Part(SetNode):
    """A named piece of `of`, e.g. Gamma_D inside the boundary of Omega.

    `marker_id` is the id of the mesh marker the part is made of, if it comes from
    one (see `boundary_parts`); like a domain's geometry, it is left out of equality.
    """

    name: str
    of: SetNode
    marker_id: int | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        check_set(self.of)

    @property
    def ordered_coordinates(self) -> tuple[Variable, ...]:
        return self.of.ordered_coordinates

    @property
    def codim(self) -> int:
        return self.of.codim

    def describe(self) -> str:
        return f"part of {self.of}"

    def built_from(self) -> tuple[SetNode, ...]:
        return (self.of,)

    @property
    def label(self) -> str:
        return self.name

    @property
    def whole(self) -> SetNode:
        return self.of.whole

    @property
    def on_boundary(self) -> bool:
        return self.of.on_boundary

    @property
    def has_normal(self) -> bool:
        return self.of.has_normal

    @property
    def containing_boundary(self) -> Boundary | None:
        return self.of.containing_boundary

    def is_subset_of(self, other: SetNode) -> bool:
        return super().is_subset_of(other) or self.of.is_subset_of(other)

    def resolved_marker_id(self) -> int | None:
        """The marker id of this part: its own, or that of the marker of its name on
        the mesh of the set it is part of, so a part written by hand binds to the mesh
        too; None if there is none."""
        if self.marker_id is not None:
            return self.marker_id
        marked = self.of.marked_parts()
        return next((p.marker_id for p in marked if p.name == self.name), None)


@dataclass(frozen=True)
class Interface(SetNode):
    """The common boundary of two subdomains `first` and `second` of one domain.

    It is one dimension below the domain, like a boundary. The normal of an interface
    points from `first` into `second`. A problem declares its interfaces with
    `Problem(interfaces=...)`, so that `classify` can tell when conditions are missing.
    """

    first: Part
    second: Part

    def __post_init__(self):
        for side in (self.first, self.second):
            if not isinstance(side, Part):
                raise TypeError(
                    f"An interface lies between two subdomains (parts), got {side!r}."
                )
        if self.first == self.second:
            raise ValueError("An interface needs two different subdomains.")
        if self.first.of != self.second.of:
            raise ValueError("The two subdomains of an interface must share one parent.")
        if self.first.on_boundary:
            raise ValueError(
                "Interfaces lie between subdomains, not between boundary parts."
            )

    @property
    def ordered_coordinates(self) -> tuple[Variable, ...]:
        return self.first.ordered_coordinates

    @property
    def codim(self) -> int:
        return self.first.codim + 1

    def describe(self) -> str:
        return f"interface of {self.first.name} and {self.second.name}"

    def built_from(self) -> tuple[SetNode, ...]:
        return (self.first, self.second)

    @property
    def label(self) -> str:
        return f"{self.first.label}_{self.second.label}"

    @property
    def sides(self) -> tuple[Part, Part]:
        """The two subdomains, `first` then `second`."""
        return (self.first, self.second)

    @property
    def has_normal(self) -> bool:
        return True

    @property
    def containing_interface(self) -> Interface | None:
        return self


@dataclass(frozen=True, init=False)
class Product(SetNode):
    """A product of sets on disjoint coordinates, e.g. Omega x I.

    Write `Product(Omega, I)`, `Product((Omega, I))` or `Omega * I`. Nested products
    are flattened, so `(A * B) * C == Product(A, B, C)`. A product of one factor is
    allowed but is a different set than the factor itself.
    """

    factors: tuple[SetNode, ...]  # type: ignore[assignment]

    def __init__(self, *given: SetNode | Iterable[SetNode]):
        if len(given) == 1 and isinstance(given[0], (tuple, list)):
            given = tuple(given[0])
        flat: list[SetNode] = []
        for factor in given:
            flat.extend(check_set(factor).factors)
        object.__setattr__(self, "factors", tuple(flat))
        self.__post_init__()

    def __post_init__(self):
        if not self.factors:
            raise ValueError("A product needs at least one factor.")
        seen: frozenset[Variable] = frozenset()
        for factor in self.factors:
            shared = seen & factor.coordinates
            if shared:
                names = list(v.name for v in shared)
                raise ValueError(f"Product factors share coordinates {names}.")
            seen |= factor.coordinates

    @property
    def ordered_coordinates(self) -> tuple[Variable, ...]:
        found = (c for factor in self.factors for c in factor.ordered_coordinates)
        return tuple(dict.fromkeys(found))

    @property
    def codim(self) -> int:
        return sum(factor.codim for factor in self.factors)

    def describe(self) -> str:
        return "product"

    def built_from(self) -> tuple[SetNode, ...]:
        return self.factors

    @property
    def label(self) -> str:
        return "_".join(factor.label for factor in self.factors)

    @property
    def containing_boundary(self) -> Boundary | None:
        found = (f.containing_boundary for f in self.factors)
        return next((b for b in found if b is not None), None)

    @property
    def containing_interface(self) -> Interface | None:
        found = (f.containing_interface for f in self.factors)
        return next((i for i in found if i is not None), None)

    def is_subset_of(self, other: SetNode) -> bool:
        if super().is_subset_of(other):
            return True
        return len(self.factors) == len(other.factors) and all(
            any(mine.is_subset_of(theirs) for theirs in other.factors)
            for mine in self.factors
        )


@dataclass(frozen=True)
class Slice(SetNode):
    """The slice {axis = value}, e.g. {t = 0}. It drops one dimension."""

    axis: Variable
    value: float

    def __post_init__(self):
        check_coordinate(self.axis)
        if self.axis.dim != 1:
            raise ValueError(
                "A slice fixes one value, so its coordinate must have dim 1."
            )

    @property
    def ordered_coordinates(self) -> tuple[Variable, ...]:
        return (self.axis,)

    @property
    def codim(self) -> int:
        return 1

    def describe(self) -> str:
        return f"slice of {self.axis.name}"

    @property
    def label(self) -> str:
        return f"{self.axis.name}{self.value:g}".replace("-", "m").replace(".", "p")

    @property
    def sliced_coordinates(self) -> frozenset[Variable]:
        return frozenset({self.axis})

    def is_subset_of(self, other: SetNode) -> bool:
        return super().is_subset_of(other) or other.is_domain_of(self.axis)
