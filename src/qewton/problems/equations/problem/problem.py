"""`Problem`: the mathematics of a task, its constraints and what they are posed on.

A problem assigns no roles: which functions are unknown and which are given, and
their data, is the task's part.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from qewton.config.variables import TimeVariable, Variable
from qewton.problems.equations.expressions import FunctionSymbol
from qewton.problems.equations.geometry import (
    Interface,
    Partition,
    Periodic,
    SetNode,
    coordinates_text,
)
from qewton.problems.equations.problem.constraints import Constraint

if TYPE_CHECKING:
    from qewton.problems.equations.problem.task import Task


@dataclass(frozen=True)
class Problem:
    """Constraints and the declarations about the sets they hold on.

    Partitions that the markers of a mesh declare are added for every part made
    from (or named like) a marker that a constraint holds on, unless a partition of
    its whole is declared.

    Args:
        constraints: The equations, inequalities and conditions.
        partitions: Declared partitions of sets into parts.
        periodic: Periodic declarations: pairs of sets that are the same place.
        interfaces: Interfaces between subdomains that need conditions.
        functions: Functions in no constraint, such as the data of a learning task.

    Attributes:
        constraints (tuple of Constraint): The constraints.
        partitions (tuple of Partition): The declared partitions, then those of the
            mesh markers.
        periodic (tuple of Periodic): The periodic declarations.
        interfaces (tuple of Interface): The interfaces.
        functions (tuple of FunctionSymbol): The declared functions.
        time (TimeVariable or None): The time coordinate among the coordinates of
            the problem; None for a stationary problem.

    Raises:
        TypeError: For an entry of the wrong kind.
        ValueError: Without constraints and functions, for two time coordinates, or
            a time coordinate also used as a plain Variable.
        AxisError: For a constraint without set whose sides vary with coordinates.
    """

    constraints: tuple[Constraint, ...]
    partitions: tuple[Partition, ...] = ()
    periodic: tuple[Periodic, ...] = ()
    interfaces: tuple[Interface, ...] = ()
    functions: tuple[FunctionSymbol, ...] = ()

    def __post_init__(self):
        self._store("constraints", Constraint)
        self._store("partitions", Partition)
        self._store("periodic", Periodic)
        self._store("interfaces", Interface)
        self._store("functions", FunctionSymbol)
        if not self.constraints and not self.functions:
            raise ValueError("A problem needs a constraint or a function.")
        for constraint in self.constraints:
            constraint.check_coordinates()
        _ = self.time
        self._add_marker_partitions()

    def _store(self, field_name: str, kind: type) -> None:
        # The entries of a field as a tuple, each of `kind`.
        entries = tuple(getattr(self, field_name))
        for entry in entries:
            if not isinstance(entry, kind):
                hint = (
                    " Build one with Eq(lhs, rhs, on=...)." if kind is Constraint else ""
                )
                raise TypeError(
                    f"Expected a {kind.__name__} in {field_name}, got "
                    f"{type(entry).__name__}.{hint}"
                )
        object.__setattr__(self, field_name, entries)

    def _add_marker_partitions(self) -> None:
        # Partitions of the mesh markers, after the declared ones of the same whole.
        declared = {partition.whole for partition in self.partitions}
        held_on = (c.holds_on for c in self.constraints if c.holds_on is not None)
        derived = Partition.of_markers(held_on)
        added = tuple(p for p in derived if p.whole not in declared)
        object.__setattr__(self, "partitions", self.partitions + added)

    def symbols(self) -> tuple[FunctionSymbol, ...]:
        """Every function: those in a constraint, then the declared ones.

        Returns:
            tuple of FunctionSymbol: The functions, in order of first appearance.
        """
        found = (s for c in self.constraints for s in c.symbols())
        return tuple(dict.fromkeys((*found, *self.functions)))

    def sets(self) -> tuple[SetNode, ...]:
        """Every set the problem names: where constraints hold, then the sets of the
        partitions, periodic declarations and interfaces.

        Returns:
            tuple of SetNode: The sets, in order of first appearance.
        """
        found = [c.holds_on for c in self.constraints if c.holds_on is not None]
        for partition in self.partitions:
            found += [partition.whole, *partition.parts]
        for declaration in self.periodic:
            found += [declaration.first, declaration.second]
        found += self.interfaces
        return tuple(dict.fromkeys(found))

    def coordinates(self) -> frozenset[Variable]:
        """Every coordinate the problem uses: those of its sets and the inputs of its
        functions.

        Returns:
            frozenset of Variable: The coordinates.
        """
        return frozenset(self._used_coordinates())

    def _used_coordinates(self) -> Iterable[Variable]:
        # Each coordinate where a set or a function uses it, as the object it uses.
        for node in self.sets():
            yield from node.coordinates
        for function in self.symbols():
            yield from function.free_coordinates

    @cached_property
    def time(self) -> TimeVariable | None:
        used = list(self._used_coordinates())
        times = {c for c in used if isinstance(c, TimeVariable)}
        if len(times) > 1:
            raise ValueError(
                f"A problem has one time coordinate, got {coordinates_text(times)}; use "
                "a plain Variable for any other time-like coordinate."
            )
        if not times:
            return None
        (time,) = times
        if any(c == time and not isinstance(c, TimeVariable) for c in used):
            raise ValueError(
                f"{time.name!r} is used both as a TimeVariable and as a plain Variable; "
                "use the same TimeVariable everywhere."
            )
        return time

    def task(
        self,
        unknowns: Iterable[FunctionSymbol],
        given: Mapping[FunctionSymbol, object] | None = None,
        observed: Mapping[FunctionSymbol, object] | None = None,
        reference: Mapping[FunctionSymbol, object] | None = None,
    ) -> Task:
        """The task of finding `unknowns` from what is given for the other functions.

        Args:
            unknowns: The functions to find.
            given: Every other function with its data (see `Task`).
            observed: Observations of unknowns, such as measurements.
            reference: Reference values of unknowns, which only evaluate a
                solution.

        Returns:
            Task: The task.

        Raises:
            TypeError: For functions or data of the wrong kind.
            ValueError: For roles or data that do not fit the problem (see `Task`).
        """
        # Task depends on Problem, so it is imported where it is used.
        # pylint: disable-next=import-outside-toplevel
        from qewton.problems.equations.problem.task import Task

        return Task(
            self,
            tuple(unknowns),
            dict(given or {}),
            dict(observed or {}),
            dict(reference or {}),
        )

    def partition_of(self, whole: SetNode) -> Partition | None:
        """The partition of `whole`.

        Args:
            whole: A set.

        Returns:
            Partition or None: Its partition; None if it has none.
        """
        return next((p for p in self.partitions if p.whole == whole), None)

    def __str__(self) -> str:
        """The problem as a list: its constraints, the functions in none of them, and
        its declarations."""
        lines = [f"{number}. {c}" for number, c in enumerate(self.constraints, start=1)]
        named = set(s for c in self.constraints for s in c.symbols())
        free = [f.name for f in self.functions if f not in named]
        if free:
            lines.append(f"functions without constraints: {', '.join(free)}")
        sections = (
            ("partitions", self.partitions),
            ("periodic", self.periodic),
            ("interfaces", self.interfaces),
        )
        for title, entries in sections:
            if entries:
                lines.append(f"{title}: {'; '.join(str(entry) for entry in entries)}")
        if self.time is not None:
            lines.append(f"time: {self.time.name}")
        return "\n".join(lines)
