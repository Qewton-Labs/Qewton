"""`CoverageAnalysis`: whether every unknown has the constraints it needs, checked by
the registered `Requirement` classes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import ClassVar

from qewton.config.registry import Registered
from qewton.problems.equations.analysis.dependencies import DependencyAnalysis
from qewton.problems.equations.analysis.kinds import ConstraintKind, KindAnalysis
from qewton.problems.equations.analysis.normal_forms import NormalizationAnalysis
from qewton.problems.equations.analysis.orders import OrdersAnalysis
from qewton.problems.equations.analysis.report import Analysis, Report
from qewton.problems.equations.expressions import FunctionSymbol
from qewton.problems.equations.geometry import Boundary, SetNode


@dataclass(frozen=True)
class Gap:
    """Constraints an unknown lacks.

    Args:
        unknown: The unknown.
        kind: The kind of the constraints.
        where: The set it lacks them on; None if they may hold anywhere.
        found: How many it has.
        needed: How many it needs.

    Attributes:
        unknown (FunctionSymbol): The unknown.
        kind (ConstraintKind): The kind of the constraints.
        where (SetNode or None): The set it lacks them on.
        found (int): How many it has.
        needed (int): How many it needs.
    """

    unknown: FunctionSymbol
    kind: ConstraintKind
    where: SetNode | None = None
    found: int = 0
    needed: int = 1

    def __str__(self) -> str:
        """The constraints lacked, e.g. "no boundary constraint on Gamma_N" or "1 of 2
        initial constraints"."""
        place = "" if self.where is None else f" on {self.where}"
        if self.found == 0 and self.needed == 1:
            return f"no {self.kind} constraint{place}"
        return f"{self.found} of {self.needed} {self.kind} constraints{place}"


class Requirement(Registered, ABC):
    """A rule for the constraints an unknown needs, checked by `CoverageAnalysis`.

    The domains of an unknown are the wholes of the spatial factors of the sets its
    bulk equations hold on, e.g. Omega for an equation on Omega_1 × I. A constraint
    covers a set if, along the coordinates of the set, it holds on the set, on a set
    containing it, or on a part of it.

    Args:
        report: The report, which it asks for other analyses.

    Attributes:
        report (Report): The report.

    Notes:
        Subclasses implement `gaps`. Defining a subclass registers it, so every
        coverage checks it; a subclass of a registered requirement replaces it.
    """

    registry: ClassVar[dict[str, type[Requirement]]] = {}

    def __init__(self, report: Report):
        self.report = report

    @abstractmethod
    def gaps(self) -> Iterator[Gap]:
        """The constraints the unknowns of the task lack by this rule.

        Yields:
            Gap: One per set or count an unknown lacks.
        """

    def constraints(
        self, unknown: FunctionSymbol, kind: ConstraintKind
    ) -> tuple[SetNode | None, ...]:
        """The sets of the constraints of a kind that contain an unknown.

        Args:
            unknown: An unknown of the task.
            kind: The kind of the constraints.

        Returns:
            tuple: Their sets, None for a global one, in order.
        """
        functions = self.report[DependencyAnalysis].functions
        forms = self.report[NormalizationAnalysis].forms
        indices = self.report[KindAnalysis].of_kind(kind)
        return tuple(forms[i].holds_on for i in indices if unknown in functions[i])

    def domains(self, unknown: FunctionSymbol) -> tuple[SetNode, ...]:
        """The spatial domains of an unknown.

        Args:
            unknown: An unknown of the task.

        Returns:
            tuple of SetNode: The domains, none if it is in no bulk equation.
        """
        time = self.report.task.problem.time
        sets = (s for s in self.constraints(unknown, ConstraintKind.BULK) if s)
        found = (f.whole for s in sets for f in s.factors if time not in f.coordinates)
        return tuple(dict.fromkeys(found))

    def parts(self, whole: SetNode) -> tuple[SetNode, ...]:
        """The parts of a set by the declared partitions of the problem.

        Args:
            whole: A set.

        Returns:
            tuple of SetNode: Its parts; the set itself if no partition divides it.
        """
        partitions = self.report.task.problem.partitions
        found = (
            p
            for partition in partitions
            if partition.whole == whole
            for p in partition.parts
        )
        return tuple(found) or (whole,)

    @staticmethod
    def covers(sets: Iterable[SetNode | None], where: SetNode) -> bool:
        """Whether one of the sets covers a set.

        Args:
            sets: The sets of some constraints.
            where: The set to cover.

        Returns:
            bool: True if one holds on it, on a set containing it, or on a part of
                it, along its coordinates.
        """
        factors = (s.factor_along(where.coordinates[0]) for s in sets if s is not None)
        return any(
            f is not None and (f.is_subset_of(where) or where.is_subset_of(f))
            for f in factors
        )


class BulkRequirement(Requirement):
    """An unknown with a bulk equation on part of a domain that a partition divides
    needs one on every part, e.g. on Omega_2 if it has one on Omega_1 of
    Omega = Omega_1 ⊔ Omega_2."""

    def gaps(self) -> Iterator[Gap]:
        for unknown in self.report.task.unknowns:
            found = self.constraints(unknown, ConstraintKind.BULK)
            for domain in self.domains(unknown):
                for part in self.parts(domain):
                    if not self.covers(found, part):
                        yield Gap(unknown, ConstraintKind.BULK, part)


class BoundaryRequirement(Requirement):
    """An unknown differentiated at least twice in space in its bulk equations needs
    a boundary constraint on every part of the boundary of each of its domains.

    Without a partition of the boundary, any boundary constraint along its
    coordinates covers it, such as one on a part or at a fixed coordinate value.
    The sides of a periodic declaration cover each other.
    """

    def gaps(self) -> Iterator[Gap]:
        time = self.report.task.problem.time
        orders = self.report[OrdersAnalysis]
        for unknown in self.report.task.unknowns:
            if orders.of(unknown).spatial(time) < 2:
                continue
            found = self.constraints(unknown, ConstraintKind.BOUNDARY)
            for domain in self.domains(unknown):
                yield from self._gaps_on(unknown, Boundary(domain), found)

    def _gaps_on(
        self, unknown: FunctionSymbol, boundary: SetNode, found: tuple
    ) -> Iterator[Gap]:
        # The parts of a boundary no constraint covers.
        parts = self.parts(boundary)
        if parts == (boundary,):
            coordinate = boundary.coordinates[0]
            along = (s.factor_along(coordinate) for s in found if s is not None)
            if all(factor is None for factor in along):
                yield Gap(unknown, ConstraintKind.BOUNDARY, boundary)
            return
        covered = {part for part in parts if self.covers(found, part)}
        for declaration in self.report.task.problem.periodic:
            sides = {declaration.first, declaration.second}
            if covered & sides:
                covered |= sides
        for part in parts:
            if part not in covered:
                yield Gap(unknown, ConstraintKind.BOUNDARY, part)


class InitialRequirement(Requirement):
    """An unknown differentiated k times in time in its bulk equations needs k
    initial constraints, e.g. two for the wave equation."""

    def gaps(self) -> Iterator[Gap]:
        time = self.report.task.problem.time
        orders = self.report[OrdersAnalysis]
        for unknown in self.report.task.unknowns:
            needed = orders.of(unknown).temporal(time)
            found = len(self.constraints(unknown, ConstraintKind.INITIAL))
            if found < needed:
                yield Gap(unknown, ConstraintKind.INITIAL, None, found, needed)


class InterfaceRequirement(Requirement):
    """An unknown with a bulk equation on a side of an interface the problem
    declares needs an interface constraint on it."""

    def gaps(self) -> Iterator[Gap]:
        for interface in self.report.task.problem.interfaces:
            for unknown in self.report.task.unknowns:
                bulk = self.constraints(unknown, ConstraintKind.BULK)
                if not any(self.covers(bulk, side) for side in interface.sides):
                    continue
                found = self.constraints(unknown, ConstraintKind.INTERFACE)
                if not self.covers(found, interface):
                    yield Gap(unknown, ConstraintKind.INTERFACE, interface)


class CoverageAnalysis(Analysis):
    """Whether every unknown has the constraints it needs by each registered
    `Requirement`, and the gaps where it has not.

    Attributes:
        gaps (tuple of Gap): The constraints the unknowns lack, in the order of the
            unknowns.
        complete (bool): Whether no unknown lacks a constraint.
    """

    title = "coverage"

    def __init__(self, report: Report):
        super().__init__(report)
        found = (g for rule in Requirement.registry.values() for g in rule(report).gaps())
        self.gaps = tuple(
            sorted(found, key=lambda g: self.task.unknowns.index(g.unknown))
        )

    @property
    def complete(self) -> bool:
        return not self.gaps

    def of(self, unknown: FunctionSymbol) -> tuple[Gap, ...]:
        """The constraints an unknown lacks.

        Args:
            unknown: An unknown of the task.

        Returns:
            tuple of Gap: Its gaps.
        """
        return tuple(gap for gap in self.gaps if gap.unknown is unknown)

    def __str__(self) -> str:
        if self.complete:
            return "complete"
        return "\n".join(f"{gap.unknown}: {gap}" for gap in self.gaps)
