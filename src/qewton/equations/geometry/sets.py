"""Sets on which constraints hold: domains, boundaries, parts, interfaces, products
and slices, and the questions asked about them.

The set classes describe the structure symbolically: a boundary knows what it is the
boundary of, a product knows its factors. The functions at the end answer what the
other layers need to know from that structure, e.g. `boundary_of(region)` or
`depends_on(node, source)`, so that no other module walks the set classes itself.

Sets are made from geometries, or written down without one. `domain(geometry)` gives
the set of a geometry, named like it; `boundary_parts(Omega)` and `subdomains(Omega)`
give the parts its markers name, each carrying its marker id, and a problem that uses
them knows the partition they form (`marker_partitions`). The geometry and the marker
ids stay out of equality: a set is its name and structure, so a set written
symbolically equals the same set built from a mesh, and the analysis does not
depend on how a set is discretized.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Sequence

from qewton.config.variables import Variable
from qewton.equations.geometry.coordinates import check_coordinate
from qewton.equations.scalars import is_real
from qewton.equations.geometry.markers import (
    cell_markers,
    covers_boundary,
    covers_cells,
    facet_markers,
)
from qewton.equations.printable import Printable
from qewton.geometries.base import Geometry
from qewton.geometries.product import ProductGeometry


class SetNode(Printable, ABC):
    """A set inside the coordinates given by `axes`."""

    @property
    @abstractmethod
    def axes(self) -> frozenset[Variable]:
        """The coordinates the set lives in."""

    @property
    @abstractmethod
    def codim(self) -> int:
        """How many dimensions the set is below its coordinates.
        0 is just the full-dimensional set.
        1 is a co-dimension-one set, e.g., a boundary.
        and so on...
        """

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

    def marked_parts(self) -> tuple[Part, ...]:
        """The parts of this set named by the markers of a mesh: the subdomains of
        a domain, the boundary parts of a domain's boundary; () for other sets."""
        return ()

    def covered_by_markers(self, ids: set[int]) -> bool:
        """Whether the mesh markers `ids` cover this set entirely (see
        `marked_parts`); False for sets without a marked mesh."""
        del ids
        return False

    def facet_parts(self, boundary: Boundary) -> tuple[Part, ...]:
        """The parts of `boundary`, the boundary of this set, named by the facet
        markers of its mesh; () without a marked mesh."""
        del boundary
        return ()

    def facets_covered_by(self, ids: set[int]) -> bool:
        """Whether the facet markers `ids` cover the boundary of this set; False
        without a marked mesh."""
        del ids
        return False

    def __mul__(self, other: object) -> SetNode:
        if not isinstance(other, SetNode):
            return NotImplemented
        return Product(self, other)


def check_set(obj: object) -> SetNode:
    """Return `obj` if it is a set, otherwise raise TypeError."""
    if not isinstance(obj, SetNode):
        raise TypeError(f"Expected a set, got {type(obj).__name__}.")
    return obj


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
    def axes(self) -> frozenset[Variable]:
        return frozenset({self.ambient})  # type: ignore

    @property
    def codim(self) -> int:
        return 0

    @property
    def label(self) -> str:
        return self.name

    def marked_parts(self) -> tuple[Part, ...]:
        if self.geometry is None:
            return ()
        return _parts(cell_markers(self.geometry), self)

    def covered_by_markers(self, ids: set[int]) -> bool:
        return self.geometry is not None and covers_cells(self.geometry, ids)

    def facet_parts(self, boundary: Boundary) -> tuple[Part, ...]:
        if self.geometry is None:
            return ()
        return _parts(facet_markers(self.geometry), boundary)

    def facets_covered_by(self, ids: set[int]) -> bool:
        return self.geometry is not None and covers_boundary(self.geometry, ids)


@dataclass(frozen=True)
class Boundary(SetNode):
    """The boundary of `of`, one dimension lower."""

    of: SetNode

    def __post_init__(self):
        check_set(self.of)

    @property
    def axes(self) -> frozenset[Variable]:
        return self.of.axes

    @property
    def codim(self) -> int:
        return self.of.codim + 1

    def built_from(self) -> tuple[SetNode, ...]:
        return (self.of,)

    @property
    def label(self) -> str:
        return f"d{self.of.label}"

    def marked_parts(self) -> tuple[Part, ...]:
        return self.of.facet_parts(self)

    def covered_by_markers(self, ids: set[int]) -> bool:
        return self.of.facets_covered_by(ids)


@dataclass(frozen=True)
class Part(SetNode):
    """A named piece of `of`, e.g. Gamma_D inside the boundary of Omega.

    `marker` is the id of the mesh marker the part is made of, if it comes from one
    (see `boundary_parts`); like a domain's geometry, it is left out of equality.
    """

    name: str
    of: SetNode
    marker: int | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        check_set(self.of)

    @property
    def axes(self) -> frozenset[Variable]:
        return self.of.axes

    @property
    def codim(self) -> int:
        return self.of.codim

    def built_from(self) -> tuple[SetNode, ...]:
        return (self.of,)

    @property
    def label(self) -> str:
        return self.name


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
        if lies_on_boundary(self.first):
            raise ValueError(
                "Interfaces lie between subdomains, not between boundary parts."
            )

    @property
    def axes(self) -> frozenset[Variable]:
        return self.first.axes

    @property
    def codim(self) -> int:
        return self.first.codim + 1

    def built_from(self) -> tuple[SetNode, ...]:
        return (self.first, self.second)

    @property
    def label(self) -> str:
        return f"{self.first.label}_{self.second.label}"


@dataclass(frozen=True, init=False)
class Product(SetNode):
    """A product of sets on disjoint coordinates, e.g. Omega x I.

    Write `Product(Omega, I)`, `Product((Omega, I))` or `Omega * I`. Nested products
    are flattened, so `(A * B) * C == Product(A, B, C)`. A product of one factor is
    allowed but is a different set than the factor itself.
    """

    factors: tuple[SetNode, ...]

    def __init__(self, *given: SetNode | Iterable[SetNode]):
        if len(given) == 1 and isinstance(given[0], (tuple, list)):
            given = tuple(given[0])
        flat: list[SetNode] = []
        for factor in given:
            check_set(factor)
            flat.extend(factor.factors if isinstance(factor, Product) else (factor,))
        object.__setattr__(self, "factors", tuple(flat))
        self.__post_init__()

    def __post_init__(self):
        if not self.factors:
            raise ValueError("A product needs at least one factor.")
        seen: frozenset[Variable] = frozenset()
        for factor in self.factors:
            check_set(factor)
            shared = seen & factor.axes
            if shared:
                names = list(v.name for v in shared)
                raise ValueError(f"Product factors share coordinates {names}.")
            seen |= factor.axes

    @property
    def axes(self) -> frozenset[Variable]:
        return frozenset().union(*(factor.axes for factor in self.factors))

    @property
    def codim(self) -> int:
        return sum(factor.codim for factor in self.factors)

    def built_from(self) -> tuple[SetNode, ...]:
        return self.factors

    @property
    def label(self) -> str:
        return "_".join(factor.label for factor in self.factors)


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
    def axes(self) -> frozenset[Variable]:
        return frozenset({self.axis})

    @property
    def codim(self) -> int:
        return 1

    @property
    def label(self) -> str:
        return f"{self.axis.name}{self.value:g}".replace("-", "m").replace(".", "p")


@dataclass(frozen=True)
class Partition(Printable):
    """Declares that `parts` (a sequence of `Part`s) cover `whole` without overlap;
    `validate` checks it against the problem."""

    whole: SetNode
    parts: tuple[Part, ...]

    def __post_init__(self):
        check_set(self.whole)
        object.__setattr__(self, "parts", tuple(self.parts))
        for part in self.parts:
            if not isinstance(part, Part):
                raise TypeError(f"A partition consists of parts, got {part!r}.")


@dataclass(frozen=True)
class Periodic(Printable):
    """Declares that `second` is `first` moved by `offset` along `axis`.

    Use it for periodic boundary conditions: the two sets are the same place, so the
    functions agree there. For a box [0, L] x [0, H] with Gamma_L at x_1 = 0 and
    Gamma_R at x_1 = L, Periodic(Gamma_L, Gamma_R, x, (L, 0)) says
    Gamma_R = Gamma_L + (L, 0).
    It declares geometry only; the condition on the functions is a separate
    constraint, written with `shift`. `offset` is a number for a one-dimensional axis
    and a tuple of numbers otherwise.
    """

    first: SetNode
    second: SetNode
    axis: Variable
    offset: float | tuple[float, ...]

    def __post_init__(self):
        check_set(self.first)
        check_set(self.second)
        check_coordinate(self.axis)
        if self.first == self.second:
            raise ValueError("A set cannot be periodic with itself.")
        if self.first.axes != self.second.axes or self.first.codim != self.second.codim:
            raise ValueError("Periodic sets must live in the same coordinates and codim.")
        if self.axis not in self.first.axes:
            raise ValueError(
                f"The axis {self.axis.name!r} is not a coordinate of the sets."
            )
        offset = (
            tuple(self.offset) if isinstance(self.offset, (list, tuple)) else self.offset
        )
        values = offset if isinstance(offset, tuple) else (offset,)
        if not all(is_real(v) for v in values):
            raise TypeError(f"The offset must be numbers, got {self.offset!r}.")
        expected = 1 if self.axis.dim == 1 else self.axis.dim
        if len(values) != expected or (isinstance(offset, tuple) != (self.axis.dim != 1)):
            raise ValueError(
                f"The offset along {self.axis.name!r} needs {expected} number(s), "
                f"got {self.offset!r}."
            )
        if not any(values):
            raise ValueError("The offset must not be zero.")
        object.__setattr__(self, "offset", offset)


def is_subset(a: SetNode, b: SetNode) -> bool:
    """Whether `a` is provably inside `b`, from the declared structure.

    This is a sufficient test, not a complete one. There is no set algebra, and
    Domain bounds are not modelled, so a slice of a coordinate counts as inside
    that coordinate's domain.
    """
    if a == b:
        return True
    if isinstance(a, Part):
        return is_subset(a.of, b)
    if isinstance(a, Slice) and isinstance(b, Domain):
        return a.axis == b.ambient
    if isinstance(a, Product) and isinstance(b, Product):
        return len(a.factors) == len(b.factors) and all(
            any(is_subset(fa, fb) for fb in b.factors) for fa in a.factors
        )
    return False


###
# Queries about the structure of sets.
###
def factors(region: SetNode | None) -> tuple[SetNode, ...]:
    """The factors of a product (products are flat); any other set is its own factor."""
    if isinstance(region, Product):
        return region.factors
    return () if region is None else (region,)


def with_factors(sets: Iterable[SetNode]) -> tuple[SetNode, ...]:
    """The sets, together with the factors of every product among them, in order of
    first appearance and without repeats."""
    return tuple(
        dict.fromkeys(found for node in sets for found in (node, *factors(node)))
    )


def unwrap_parts(region: SetNode | None) -> SetNode | None:
    """The set a (possibly nested) part is a part of: the domain of a subdomain, the
    boundary of a boundary part; any other set stays."""
    while isinstance(region, Part):
        region = region.of
    return region


def lies_on_boundary(region: SetNode) -> bool:
    """Whether `region` is a boundary, or a part of one; a part of a domain is not."""
    return isinstance(unwrap_parts(region), Boundary)


def has_normal(region: SetNode) -> bool:
    """Whether `region` has a normal: a boundary, an interface, or a part of either."""
    return isinstance(unwrap_parts(region), (Boundary, Interface))


def interface_of(region: SetNode | None) -> Interface | None:
    """The interface a constraint set contains, e.g. Gamma for Gamma x I."""
    return next((f for f in factors(region) if isinstance(f, Interface)), None)


def boundary_of(region: SetNode | None) -> Boundary | None:
    """The boundary a constraint set lies on, e.g. d(Omega) for Gamma x I."""
    for factor in factors(region):
        found = unwrap_parts(factor)
        if isinstance(found, Boundary):
            return found
    return None


def factor_along(region: SetNode | None, axis: Variable | None) -> SetNode | None:
    """The factor of a set that lives in the coordinate `axis` (e.g. the time
    interval of Omega x I for t); None if there is none or `axis` is None."""
    if axis is None:
        return None
    return next((f for f in factors(region) if axis in f.axes), None)


def spatial_domain(region: SetNode | None, time: Variable | None) -> SetNode | None:
    """The factor of a set that is not the time interval."""
    for factor in factors(region):
        if factor.axes != frozenset({time}):
            return factor
    return None


def sliced_axes(region: SetNode) -> frozenset[Variable]:
    """The coordinates a set fixes to a single value, such as t in Omega x {t = 0}."""
    if isinstance(region, Slice):
        return frozenset({region.axis})
    return frozenset().union(*(sliced_axes(p) for p in region.built_from()))


def set_free_axes(region: SetNode) -> frozenset[Variable]:
    """The coordinates a point of the set still varies in: its axes minus the sliced."""
    return region.axes - sliced_axes(region)


def depends_on(
    node: SetNode, source: SetNode, partitions: Sequence[Partition] = ()
) -> bool:
    """Whether `node` changes when `source` changes, e.g. when `source` varies.

    It does if it is `source`, if a set it is built from depends on `source` (the
    boundary of a moving domain), or if both are parts of one of the `partitions`:
    the parts fill the whole, so one cannot move alone. A whole with a moving part
    stays where it is.
    """
    if node == source:
        return True
    if any(depends_on(p, source, partitions) for p in node.built_from()):
        return True
    return any(node in p.parts and source in p.parts for p in partitions)


# region Sets of geometries
def domain(geometry: Geometry, name: str | None = None) -> SetNode:
    """The set of a geometry, named `name` or else like the geometry.

    A product geometry gives the product of the domains of its factors, each named
    like its factor; it takes no name of its own.
    """
    if isinstance(geometry, ProductGeometry):
        if name is not None:
            raise ValueError(
                "A product has no name of its own; name its factors instead, e.g. "
                "square.named('Omega') * interval.named('I')."
            )
        return Product(tuple(domain(factor) for factor in geometry.factors))
    if not isinstance(geometry, Geometry):
        raise TypeError(f"Expected a geometry, got {type(geometry).__name__}.")
    return Domain(name or geometry.name, geometry=geometry)


def _parts(found, whole: SetNode) -> tuple[Part, ...]:
    """One `Part` of `whole` per marker in `found`, carrying its id."""
    return tuple(Part(m.name, whole, marker=m.id) for m in found)


def _with_geometry(of: SetNode) -> Domain:
    if not isinstance(of, Domain) or of.geometry is None:
        raise ValueError(f"{of} has no geometry, so it has no markers.")
    return of


def boundary_parts(of: Domain) -> tuple[Part, ...]:
    """The parts of the boundary of `of` that the facet markers of its mesh name,
    each a `Part` of `Boundary(of)` carrying its marker id. Raises ValueError if `of`
    has no geometry or its geometry no facet markers."""
    found = Boundary(_with_geometry(of)).marked_parts()
    if not found:
        raise ValueError(f"The geometry of {of.name} has no boundary markers.")
    return found


def subdomains(of: Domain) -> tuple[Part, ...]:
    """The subdomains of `of` that the cell markers of its mesh name, each a `Part`
    of `of` carrying its marker id. Raises ValueError if `of` has no geometry or its
    geometry no cell markers."""
    found = _with_geometry(of).marked_parts()
    if not found:
        raise ValueError(f"The geometry of {of.name} has no subdomain markers.")
    return found


def marker_of(part: Part) -> int | None:
    """The marker id of a part: its own, or that of the marker of its name on the
    mesh of its domain (so a part written by hand binds to the mesh too)."""
    if part.marker is not None:
        return part.marker
    return next((p.marker for p in part.of.marked_parts() if p.name == part.name), None)


def marker_partitions(sets: Iterable[SetNode]) -> tuple[Partition, ...]:
    """The partitions the markers of the geometries among `sets` declare.

    For each part among `sets` that names a marker, the markers of the same kind
    partition its whole (the boundary, or the domain) if they cover it all.
    """
    found: dict[SetNode, Partition] = {}
    for node in with_factors(sets):
        if not isinstance(node, Part) or node.of in found or marker_of(node) is None:
            continue
        parts = node.of.marked_parts()
        if node.of.covered_by_markers({p.marker for p in parts}):  # type: ignore[misc]
            found[node.of] = Partition(node.of, parts)
    return tuple(found.values())


# endregion
