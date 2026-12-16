"""TaskBuilder: builds a Task for a problem from roles and data, checking both."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from qewton.equations.expr import FunctionSymbol
from qewton.equations.geometry import SetNode
from qewton.equations.model.batches import BatchAxisAssigner
from qewton.equations.model.checks import DataChecker
from qewton.equations.model.data import FunctionData
from qewton.equations.model.roles import Role, TaskError
from qewton.equations.model.task import LearnedMapping, Task
from qewton.geometries.base import DiscreteGeometry

if TYPE_CHECKING:
    from qewton.equations.model.problem import Problem


class TaskBuilder:
    """Builds a Task for `problem`, checking every role and all data against it.

        builder = TaskBuilder(problem)
        builder.add(Role.UNKNOWN, {u: FunctionData(u_samples, on=Gamma)})
        builder.add(Role.FIXED, {f: 1.0, Omega: mesh})
        task = builder.build()

    `add` takes a list of functions or sets, or a dict from them to their data (a
    `FunctionData` or a plain value, see `FunctionData.value`; for a set, its
    discrete geometry).
    """

    def __init__(self, problem: Problem) -> None:
        self.problem = problem
        self.checker = DataChecker(problem)
        self.roles: dict[FunctionSymbol | SetNode, Role] = {}
        self.data: dict[FunctionSymbol, object] = {}
        self.geometries: dict[SetNode, DiscreteGeometry] = {}

    def add(self, role: Role, entries: object) -> None:
        """Give `role` to the functions or sets in `entries` (None for none).

        Raises TypeError for entries of the wrong type, and TaskError for a key that
        is not in the problem, a key with two roles, an unknown set, or a set given
        something other than a discrete geometry.
        """
        for key, value in entries_of(entries, role.value).items():
            self.checker.check_key(key, role.value)
            if isinstance(key, SetNode) and role is Role.UNKNOWN:
                raise TaskError("A set cannot be unknown; only functions are solved for.")
            if key in self.roles:
                raise TaskError(
                    f"{key} is listed as {self.roles[key].value} and as {role.value}."
                )
            self.roles[key] = role
            if value is None:
                continue
            if isinstance(key, SetNode):
                self.geometries[key] = self.checker.check_geometry(key, value, role)
            else:
                self.data[key] = value

    def build(self, mapping: LearnedMapping | None = None) -> Task:
        """The task. Every function not given a role is fixed; the inputs of `mapping`
        share one batch axis, `sample`. Raises TaskError for data that does not fit."""
        for symbol in self.checker.functions:
            self.roles.setdefault(symbol, Role.FIXED)
        assigner = BatchAxisAssigner(
            mapping.inputs if mapping is not None else (),
            (str(axis.name) for axis in self.problem.coordinates()),
        )
        varying = [k for k, r in self.roles.items() if r is Role.VARYING]
        data = {f: FunctionData.of(value) for f, value in self.data.items()}
        task = Task(
            self.problem,
            dict(self.roles),
            assigner.assign(varying, data),
            geometries=dict(self.geometries),
            mapping=mapping,
        )
        for function, value in self.data.items():
            task.set_data(function, value)
        return task


def entries_of(entries: object, what: str) -> dict:
    """`entries` as a dict: a dict as it is, a list of keys mapped to None, and None
    as no entries. Raises TypeError for anything else; `what` names the argument."""
    if entries is None:
        return {}
    if isinstance(entries, Mapping):
        return dict(entries)
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
        raise TypeError(f"`{what}` must be a list or a dict of values.")
    return {key: None for key in entries}


def build_task(
    problem: Problem,
    unknown: object = (),
    fixed: object = None,
    varying: object = None,
) -> Task:
    """The task of `problem` with the given roles and data; see `Problem.task`."""
    builder = TaskBuilder(problem)
    builder.add(Role.UNKNOWN, unknown)
    builder.add(Role.FIXED, fixed)
    builder.add(Role.VARYING, varying)
    return builder.build()
