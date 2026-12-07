"""validate: structural checks that need the whole problem.

Construction already rejects what is wrong locally (types, shapes of known symbols,
derivatives along missing axes, constraint axes). `validate` checks what only shows
across constraints and declarations, and reports it as diagnostics instead of
raising, so several findings arrive together:

- partitions: parts belong to the whole, are distinct, and a constraint holds on
  each, on the part itself or on a set it lies in (the whole);
- periodic declarations: a constraint relates the two sets, with the declared offset;
- time: a derivative along a lone coordinate of a product that is not a
  `TimeVariable`, in a problem without time;
- delays: a shift back in time needs history on an interval, not on a slice;
- slices: a slice fixes a coordinate that the constraint's functions depend on;
- restrictions: the expression depends on the axes of the set it is restricted to;
- shapes: conflicts are errors, and symbols whose shape had to be guessed are warned.
"""

from __future__ import annotations

from collections.abc import Iterator


from qewton.equations.geometry.coordinates import axes_text
from qewton.equations.expr.apply import Apply
from qewton.equations.expr.base import Expr
from qewton.equations.expr.leaves import Const
from qewton.equations.expr.wrappers import Restrict, Shift
from qewton.equations.diagnostics import (
    Diagnostic,
    by_severity,
    error,
    warning,
)
from qewton.equations.model.shapes import infer_shapes
from qewton.equations.expr.ops import OPS, ShapeError
from qewton.equations.geometry.markers import markers
from qewton.equations.geometry.sets import (
    Boundary,
    Domain,
    Interface,
    Part,
    Product,
    SetNode,
    factor_along,
    factors,
    is_subset,
    marker_of,
    set_free_axes,
    sliced_axes,
    with_factors,
)
from qewton.equations.model.constraints import Constraint
from qewton.equations.model.problem import Problem

Found = Iterator[Diagnostic]


def validate(problem: Problem) -> tuple[Diagnostic, ...]:
    """All findings about `problem`, errors first."""
    found = [
        *_geometry_names(problem),
        *_markers(problem),
        *_partitions(problem),
        *_periodic(problem),
        *_interfaces(problem),
        *_time_declared(problem),
        *_delays(problem),
        *_slices(problem),
        *_restrictions(problem),
        *_shapes(problem),
    ]
    return by_severity(found)


def _geometry_names(problem: Problem) -> Found:
    """Two different geometries must not make domains of the same name: sets are
    told apart by name, so they would be one set."""
    by_name: dict[str, list] = {}
    for node in _all_domains(problem):
        if node.geometry is not None:
            seen = by_name.setdefault(node.name, [])
            if all(g is not node.geometry for g in seen):
                seen.append(node.geometry)
    for name, geometries in sorted(by_name.items()):
        if len(geometries) > 1:
            kinds = ", ".join(type(g).__name__ for g in geometries)
            yield error(
                f"{len(geometries)} different geometries ({kinds}) make a domain named "
                f"{name!r}, which would be one set; name them, e.g. "
                "geometry.named('Omega').",
                name,
            )


def _all_domains(problem: Problem) -> Iterator[Domain]:
    """Every domain object the problem refers to, equal ones included: sets compare
    by name, so collecting them in a set would hide a second geometry."""
    pending: list[SetNode] = []
    for constraint in problem.constraints:
        if constraint.on is not None:
            pending.append(constraint.on)
        pending.extend(s for node in constraint.nodes() for s in node.sets())
    while pending:
        node = pending.pop()
        if isinstance(node, Domain):
            yield node
        pending.extend(node.built_from())


def _markers(problem: Problem) -> Found:
    """A part of a meshed domain should name one of its markers, and the markers of
    the parts in use should cover what they partition."""
    partitioned = {p.whole for p in problem.partitions}
    warned: set[SetNode] = set()
    for node in sorted(with_factors(problem.sets()), key=str):
        if not isinstance(node, Part):
            continue
        meshed = _meshed_domain(node.of)
        if meshed is None or not markers(meshed.geometry):
            continue
        if marker_of(node) is None:
            yield warning(
                f"{node.name} is no marker of the mesh of {meshed.name}, so the mesh "
                "cannot tell where it is.",
                node,
            )
        elif node.of not in partitioned and node.of not in warned:
            warned.add(node.of)
            yield warning(
                f"The markers of {meshed.name} do not cover all of {node.of}, so its "
                "parts form no partition.",
                node.of,
            )


def _meshed_domain(whole: SetNode) -> Domain | None:
    domain_ = whole.of if isinstance(whole, Boundary) else whole
    if isinstance(domain_, Domain) and domain_.geometry is not None:
        return domain_
    return None


def _nodes(problem: Problem) -> Iterator[tuple[Constraint, Expr]]:
    for constraint in problem.constraints:
        for node in constraint.nodes():
            yield constraint, node


def _held_on(problem: Problem) -> set[SetNode]:
    """The sets constraints hold on, with the factors of products split up. A
    periodic condition, held on one side, constrains the other side too."""
    held_on = {f for constraint in problem.constraints for f in factors(constraint.on)}
    for declaration in problem.periodic:
        if {declaration.first, declaration.second} & held_on:
            held_on |= {declaration.first, declaration.second}
    return held_on


def _partitions(problem: Problem) -> Found:
    """A constraint on a set holds on every part inside it, so a part is covered by
    a constraint on itself or on its whole (u = g on all of the boundary covers
    each marked part of it, an equation on Omega each subdomain)."""
    held_on = _held_on(problem)
    for partition in problem.partitions:
        if not partition.parts:
            yield error("A partition needs at least one part.", partition)
        if len(set(partition.parts)) != len(partition.parts):
            yield error("A part is listed twice.", partition)
        for part in partition.parts:
            if part.of != partition.whole:
                yield error(
                    f"{part} is a part of {part.of}, not of {partition.whole}.", partition
                )
            elif not any(is_subset(part, held) for held in held_on):
                yield warning(f"No constraint holds on {part}.", partition)


def _interfaces(problem: Problem) -> Found:
    wholes = {p.whole: set(p.parts) for p in problem.partitions}
    for interface in problem.interfaces:
        parts = wholes.get(interface.first.of, set())
        if not {interface.first, interface.second} <= parts:
            yield warning(
                f"{interface.first} and {interface.second} are not both listed in a "
                f"partition of {interface.first.of}.",
                interface,
            )
    declared = set(problem.interfaces)
    for constraint in problem.constraints:
        for factor in factors(constraint.on):
            if isinstance(factor, Interface) and factor not in declared:
                yield warning(
                    f"{factor} is not declared in Problem(interfaces=...).", constraint
                )


def _periodic(problem: Problem) -> Found:
    for declaration in problem.periodic:
        axis = declaration.axis.whole
        sides = {declaration.first, declaration.second}
        shifts = [
            node
            for constraint, node in _nodes(problem)
            if sides & set(factors(constraint.on))
            and isinstance(node, Shift)
            and node.axis.whole == axis
        ]
        if not shifts:
            yield warning(
                "No constraint on either set relates the two through a shift "
                f"along {axis.name}.",
                declaration,
            )
        for shift in shifts:
            if isinstance(shift.offset, Const) and not _matches(
                shift.offset.value, declaration.offset
            ):
                yield error(
                    f"{shift} shifts by {shift.offset.value}, but the sets are "
                    f"declared periodic with offset {declaration.offset}.",
                    declaration,
                )


def _matches(value: object, offset: object) -> bool:
    return value == offset or value == _negated(offset)


def _negated(offset: object) -> object:
    if isinstance(offset, tuple):
        return tuple(-v for v in offset)
    return -offset  # type: ignore[operator]


def _time_declared(problem: Problem) -> Found:
    """Without `time`, a derivative along t counts as a spatial one in `classify`."""
    if problem.time is not None:
        return
    reported: set[str] = set()
    for constraint, node in _nodes(problem):
        if not (isinstance(node, Apply) and node.op is OPS.d):
            continue
        (axis,) = node.coordinates()
        if (
            isinstance(constraint.on, Product)
            and axis.dim == 1
            and axis.name not in reported
        ):
            reported.add(axis.name)
            yield warning(
                f"{node} differentiates along {axis.name}, but the problem has no time "
                f"variable. If {axis.name} is time, make it a TimeVariable; "
                "otherwise it is classified as a spatial axis.",
                constraint,
            )


def _delays(problem: Problem) -> Found:
    if problem.time is None:
        return
    time = problem.time.whole
    shifts = [
        (constraint, node)
        for constraint, node in _nodes(problem)
        if isinstance(node, Shift) and node.axis.whole == time
    ]
    for constraint, shift in shifts:
        if _is_advance(shift):
            yield warning(
                f"{shift} looks ahead in time: it is an advance, not a delay.", constraint
            )
    delays = [s for s in shifts if not _is_advance(s[1])]
    if not delays:
        return
    held_on = {c.on for c in problem.constraints if c.on is not None}
    slices = {s for s in held_on if time in sliced_axes(s)}
    # The history is given on a time set other than the ones the delay equations
    # hold on (I for an equation on I or Omega x I, H for its history on H or
    # Omega x H).
    equations = {factor_along(c.on, time) for c, _ in delays}
    history = {
        factor
        for s in held_on
        if (factor := factor_along(s, time)) is not None
        and time in set_free_axes(factor)
        and factor not in equations
    }
    if not history:
        yield warning(
            "A delay equation needs history on an interval before the start, as "
            "its own constraint.",
            delays[0][0],
        )
    for s in slices:
        yield warning(
            f"A condition on the slice {s} is not enough for a delay: the history "
            "has to be given on an interval.",
            s,
        )


def _is_advance(shift: Shift) -> bool:
    offset = shift.offset
    return (
        isinstance(offset, Const)
        and isinstance(offset.value, (int, float))
        and offset.value > 0
    )


def _slices(problem: Problem) -> Found:
    for constraint in problem.constraints:
        if constraint.on is None:
            continue
        coordinates = {
            axis.whole for symbol in constraint.symbols() for axis in symbol.coordinates()
        }
        if not coordinates:
            continue
        for axis in sorted(
            sliced_axes(constraint.on) - coordinates, key=lambda a: str(a.name)
        ):
            yield warning(
                f"The slice of {axis.name} in {constraint.on} fixes a coordinate that "
                "no function of the constraint depends on.",
                constraint,
            )


def _restrictions(problem: Problem) -> Found:
    for constraint, node in _nodes(problem):
        if not isinstance(node, Restrict):
            continue
        target = node.on
        missing = target.axes - node.expr.free_axes
        if missing:
            names = axes_text(missing)
            yield warning(
                f"{node.expr} does not depend on {names}, so restricting it to "
                f"{target} has no effect.",
                constraint,
            )


def _shapes(problem: Problem) -> Found:
    try:
        result = infer_shapes(problem)
    except ShapeError as failure:
        yield error(str(failure))
        return
    for symbol in result.defaulted:
        yield warning(
            f"The output shape of {symbol.name} is not determined; assuming scalar. "
            "Declare it with dim to silence this.",
            symbol,
        )
