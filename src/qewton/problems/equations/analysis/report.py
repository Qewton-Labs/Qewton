"""`Analysis` and `Report`: the analyses of a task, each computed once.

An analysis is a class of the registered family `Analysis`. It computes its result
from the task and from other analyses, which it asks the report for, and writes its
own section of the report. Defining the class registers it, so every report runs it;
a subclass of a registered analysis replaces it. An analysis that sets `checks`
runs when the task is built and raises for a task whose data contradicts its
equations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import ClassVar, TypeVar

from qewton.config.registry import Registered
from qewton.problems.equations.expressions import FunctionSymbol
from qewton.problems.equations.problem import Task


class Analysis(Registered, ABC):
    """One analysis of a task, computed by a `Report` on first access.

    Args:
        report: The report it is part of, which it asks for other analyses.

    Attributes:
        report (Report): The report.
        task (Task): The task analysed.
        title (str): The heading of its section in the report.
        checks (bool): Whether it runs when the task is built (`Report.check`),
            raising for a task whose data contradicts its equations.

    Notes:
        Subclasses set `title`, compute their result in `__init__` after calling
        it here, from `task` and other analyses (`report[OtherAnalysis]`), and
        implement `__str__`, the lines of their section.
    """

    registry: ClassVar[dict[str, type[Analysis]]] = {}
    title: ClassVar[str] = ""
    checks: ClassVar[bool] = False

    def __init__(self, report: Report):
        self.report = report

    @property
    def task(self) -> Task:
        return self.report.task

    @abstractmethod
    def __str__(self) -> str:
        """The lines of its section in the report."""


Kind = TypeVar("Kind", bound=Analysis)


class Report:
    """The analyses of a task, each computed on first access and then kept.

    Args:
        task: The task.

    Attributes:
        task (Task): The task.

    Raises:
        TypeError: For anything but a task.
    """

    def __init__(self, task: Task):
        if not isinstance(task, Task):
            raise TypeError(f"Expected a Task, got {type(task).__name__}.")
        self.task = task
        self._results: dict[type[Analysis], Analysis] = {}
        self._running: list[type[Analysis]] = []

    def __getitem__(self, kind: type[Kind]) -> Kind:
        """The analysis `kind`, or the registered subclass that replaces it, computed
        on first access.

        Raises:
            ValueError: For analyses that ask for each other.
        """
        kind = next((k for k in Analysis.registry.values() if issubclass(k, kind)), kind)
        if kind not in self._results:
            if kind in self._running:
                chain = (*self._running[self._running.index(kind) :], kind)
                names = " → ".join(k.__name__ for k in chain)
                raise ValueError(f"The analyses ask for each other: {names}.")
            self._running.append(kind)
            try:
                self._results[kind] = kind(self)
            finally:
                self._running.pop()
        return self._results[kind]  # type: ignore[return-value]

    def check(self) -> None:
        """Compute the analyses that check the task (`Analysis.checks`).

        Raises:
            ValueError: For a task whose data contradicts its equations.
        """
        for kind in Analysis.registry.values():
            if kind.checks:
                _ = self[kind]

    def __str__(self) -> str:
        """Every registered analysis as a section: its title, then its lines."""
        sections = []
        for kind in Analysis.registry.values():
            lines = str(self[kind]).splitlines()
            sections.append("\n".join([kind.title, *(f"  {line}" for line in lines)]))
        return "\n".join(sections)


def numbers_text(indices: Iterable[int]) -> str:
    """The numbers of constraints as the report lists them, from 1.

    Args:
        indices: The indices of the constraints, from 0.

    Returns:
        str: The numbers, e.g. "1, 4".
    """
    return ", ".join(str(i + 1) for i in indices)


def function_text(function: FunctionSymbol) -> str:
    """A function with its inputs in their declared order, e.g. "f(x, t)", or "nu"
    for a constant.

    Args:
        function: The function.

    Returns:
        str: Its text.
    """
    if function.inputs is None:
        return function.name
    names = dict.fromkeys(str(q.quantity.name) for q in function.inputs.quantities)
    return f"{function.name}({', '.join(names)})"
