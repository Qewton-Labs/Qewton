"""`Task`: a problem with roles and data, the functions to find and what is given."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from qewton.config.axes import BatchAxes
from qewton.problems.equations.data import Data, Instances, Layout
from qewton.problems.equations.expressions import FunctionSymbol
from qewton.problems.equations.problem.problem import Problem

if TYPE_CHECKING:
    from qewton.problems.equations.analysis import Report


@dataclass(frozen=True, eq=False)
class Task:
    """A problem with roles and data: the functions to find, and what is given for
    the others.

    Every function of the problem is listed once, as unknown or as given. An unknown
    may have observations, which a solution has to fit, and a reference, which only
    evaluates a solution, such as an exact solution or values computed otherwise.
    Checking the data binds the sizes of arrays to the task's own copies of their
    batch axes (see `Instances`), so data on one BatchAxes must have as many
    instances. The task then runs the analyses that check it (`Report.check`), so
    the observations and the reference of an unknown vary along exactly its batch
    axes (see `BatchingAnalysis`).

    Args:
        problem: The problem.
        unknowns: The functions to find.
        given: Every other function with its data: Data, a plain value `Data.of`
            reads, or None for data given later.
        observed: Observations of unknowns, such as measurements.
        reference: Reference values of unknowns.

    Attributes:
        problem (Problem): The problem.
        unknowns (tuple of FunctionSymbol): The functions to find.
        given (dict): Each given function with its Data, or None.
        observed (dict): Each observed unknown with its Data.
        reference (dict): Each unknown with a reference with its Data.
        instances (Instances): The batch axes of the data and their numbers of
            instances.
        layouts (dict): Each array data with its bound `Layout`.
        missing (tuple of FunctionSymbol): The given functions whose data comes
            later.
        report (Report): The analyses of the task, each computed on first access.

    Raises:
        TypeError: For a problem, function or data of the wrong kind.
        ValueError: For a function of the problem that is not listed, one listed
            twice or not in the problem, observations or a reference of a function
            that is not unknown, data computed from an unknown or in a cycle, array
            data used twice, data that does not fit its function, or observations
            or a reference that do not vary along the batch axes of their unknown.
        DataConfigMismatchError: For data on one BatchAxes with different numbers
            of instances.
    """

    problem: Problem
    unknowns: tuple[FunctionSymbol, ...]
    given: Mapping[FunctionSymbol, Any] = field(default_factory=dict)
    observed: Mapping[FunctionSymbol, Any] = field(default_factory=dict)
    reference: Mapping[FunctionSymbol, Any] = field(default_factory=dict)
    instances: Instances = field(init=False)
    layouts: dict[Data, Layout] = field(init=False)
    report: Report = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.problem, Problem):
            raise TypeError(f"Expected a Problem, got {type(self.problem).__name__}.")
        object.__setattr__(self, "unknowns", _functions(self.unknowns, "unknowns"))
        given = {f: None if d is None else Data.of(d) for f, d in self.given.items()}
        object.__setattr__(self, "given", given)
        _functions(given, "given")
        for field_name in ("observed", "reference"):
            entries = {f: Data.of(d) for f, d in getattr(self, field_name).items()}
            _functions(entries, field_name)
            object.__setattr__(self, field_name, entries)
        self._check_roles()
        self._check_dependencies()
        self._bind()
        self._analyse()

    def _check_roles(self) -> None:
        # Every function of the problem is listed once; observations and references
        # are of unknowns.
        functions = self.problem.symbols()
        listed = (*self.unknowns, *self.given)
        twice = [f for f in dict.fromkeys(listed) if listed.count(f) > 1]
        _refuse(twice, "{} listed more than once; a function is unknown or given.")
        named = (*listed, *self.observed, *self.reference)
        foreign = [f for f in dict.fromkeys(named) if f not in functions]
        _refuse(
            foreign,
            "{} not in the problem; declare a function in no constraint with "
            "Problem(..., functions=[...]).",
        )
        missing = [f for f in functions if f not in listed]
        _refuse(missing, "{} neither unknown nor given; list every function.")
        for title, entries in (
            ("observations", self.observed),
            ("references", self.reference),
        ):
            given = [f for f in entries if f not in self.unknowns]
            _refuse(given, "{} given, but " + title + " are of unknowns.")

    def _check_dependencies(self) -> None:
        # Data computed from other functions uses given ones, not in a cycle.
        for function, data in self._data():
            for used in data.depends_on:
                if used not in self.given:
                    raise ValueError(
                        f"The data of {function} is computed from {used}, which is not "
                        "a given function of the task."
                    )
            self._batch_axes_along(data, (function,))

    def _bind(self) -> None:
        # Check the data against its function, binding the sizes of arrays.
        instances = Instances()
        layouts = {}
        for function, data in self._data():
            layout = data.check(function, instances)
            if layout is None:
                continue
            if data in layouts:
                raise ValueError(
                    f"The array data of {layouts[data].function} is given for {function} "
                    "too; give the data of every function its own ArrayData."
                )
            layouts[data] = layout
        object.__setattr__(self, "instances", instances)
        object.__setattr__(self, "layouts", layouts)

    def _analyse(self) -> None:
        # The report of the task, with the analyses that check it run.
        # pylint: disable-next=import-outside-toplevel
        from qewton.problems.equations.analysis import Report

        object.__setattr__(self, "report", Report(self))
        self.report.check()

    def _data(self) -> Iterator[tuple[FunctionSymbol, Data]]:
        # Every function with data: given, observed, then reference data.
        for entries in (self.given, self.observed, self.reference):
            for function, data in entries.items():
                if data is not None:
                    yield function, data

    @property
    def missing(self) -> tuple[FunctionSymbol, ...]:
        return tuple(f for f, data in self.given.items() if data is None)

    def batch_axes_of(self, data: Data) -> tuple[BatchAxes, ...]:
        """The batch axes `data` varies along: its own, then those of the given data
        it is computed from.

        Args:
            data: Data of the task.

        Returns:
            tuple of BatchAxes: The batch axes, in order of appearance.
        """
        return self._batch_axes_along(data, ())

    def _batch_axes_along(
        self, data: Data, path: tuple[FunctionSymbol, ...]
    ) -> tuple[BatchAxes, ...]:
        # The batch axes of `data`, reached from the functions in `path`.
        found = list(data.batch)
        for used in data.depends_on:
            if used in path:
                cycle = " → ".join(str(f) for f in (*path[path.index(used) :], used))
                raise ValueError(f"The data is computed in a cycle: {cycle}.")
            given = self.given[used]
            if given is not None:
                found += self._batch_axes_along(given, (*path, used))
        return tuple(dict.fromkeys(found))

    def __str__(self) -> str:
        """The task as a list: its unknowns, the data of each function by role and
        the batch axes."""
        lines = [f"unknowns: {', '.join(str(f) for f in self.unknowns)}"]
        sections = (
            ("given", self.given),
            ("observed", self.observed),
            ("reference", self.reference),
        )
        for title, entries in sections:
            if entries:
                lines.append(f"{title}:")
                lines += [f"  {f}: {self._data_text(d)}" for f, d in entries.items()]
        counts = [self.instances.count(b) for b in self.instances.batch_axes]
        if counts:
            texts = (f"{n} instances" if n is not None else "open" for n in counts)
            lines.append(f"batch axes: {', '.join(texts)}")
        return "\n".join(lines)

    def _data_text(self, data: Data | None) -> str:
        # The data with the axes of its arrays.
        if data is None:
            return "data to come"
        layout = self.layouts.get(data)
        return f"{data}, axes {layout}" if layout is not None else str(data)


def _functions(entries: Iterable, field_name: str) -> tuple[FunctionSymbol, ...]:
    # The entries as a tuple, each a function.
    found = tuple(entries)
    for entry in found:
        if not isinstance(entry, FunctionSymbol):
            raise TypeError(
                f"Expected a function in {field_name}, got {type(entry).__name__}."
            )
    return found


def _refuse(functions: list[FunctionSymbol], message: str) -> None:
    # Raise `message` about `functions`, if there are any.
    if functions:
        names = ", ".join(str(f) for f in functions)
        verb = "is" if len(functions) == 1 else "are"
        raise ValueError(message.format(f"{names} {verb}"))
