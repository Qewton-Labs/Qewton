"""DataChecker: checks the keys and data of a task against its problem.

What a value must satisfy depends on its kind (see `model/values.py`); the checker
holds what the checks need of the problem: its functions, its sets and the output
shape of each function.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cached_property
from typing import TYPE_CHECKING

from qewton.config.variables import Variable
from qewton.equations.expr import FunctionSymbol, ShapeError
from qewton.equations.geometry import SetNode, Shape, coordinates_text
from qewton.equations.model.data import FunctionData
from qewton.equations.model.points import PointLayout
from qewton.equations.model.roles import Role, TaskError
from qewton.equations.model.shapes import infer_shapes
from qewton.geometries.base import DiscreteGeometry

if TYPE_CHECKING:
    from qewton.equations.model.problem import Problem
    from qewton.equations.model.task import Task


class DataChecker:
    """Checks keys and data against a problem, and puts data in the form a task
    keeps: arrays become `Samples` (one per instance for per-instance data, else a
    single one)."""

    def __init__(self, problem: Problem) -> None:
        self.problem = problem
        self.functions = problem.symbols()
        # A geometry of Omega also serves Omega x I, so the factors of products count.
        self.sets = frozenset(problem.sets_with_factors())

    @cached_property
    def shapes(self) -> Mapping[FunctionSymbol, Shape]:
        """The output shape of every function; empty if the problem's shapes
        conflict (the analysis reports that)."""
        try:
            return infer_shapes(self.problem).shapes
        except ShapeError:
            return {}

    def output_shape(self, function: FunctionSymbol) -> Shape | None:
        """The output shape of `function`, declared or inferred; None if it cannot
        be inferred."""
        if function.shape is not None:
            return function.shape
        return self.shapes.get(function)

    def check_key(self, key: object, what: str) -> None:
        """Raise TypeError for a key that is no function or set, and TaskError for
        one that is not in the problem; `what` names the argument."""
        if isinstance(key, FunctionSymbol):
            if key not in self.functions:
                raise TaskError(f"`{what}`: {key.name} is not in the problem.")
        elif isinstance(key, SetNode):
            if key not in self.sets:
                raise TaskError(f"`{what}`: the set {key} is not in the problem.")
        else:
            raise TypeError(
                f"`{what}` needs functions or sets as keys, got {type(key).__name__}."
            )

    @staticmethod
    def check_geometry(node: SetNode, value: object, role: Role) -> DiscreteGeometry:
        """`value`, the geometry given to the set `node` of role `role`. Raises
        TaskError for a varying set, which takes none, and for anything that is not
        a discrete geometry."""
        if role is Role.VARYING:
            raise TaskError(
                f"The set {node} varies, so it has no one geometry, and a geometry per "
                "instance is not supported; list it without a value, e.g. "
                "varying=[Omega]."
            )
        if not isinstance(value, DiscreteGeometry):
            raise TaskError(
                f"The set {node} is given a {type(value).__name__}, but a set takes a "
                "discrete geometry whose points its values sit at (a mesh, grid or "
                "point cloud), e.g. fixed={Omega: mesh}; a continuous geometry makes "
                "the set itself, domain(geometry)."
            )
        return value

    def check(self, function: FunctionSymbol, data: object, task: Task) -> FunctionData:
        """`data` of `function` checked against its role in `task` as its kind
        says (see `DataValue.checked`), with an array stored as `Samples`. Raises
        TaskError if it does not fit."""
        data = FunctionData.of(data)
        if data.on is not None:
            _check_lies_within(function, data.on)
        kind = data.kind
        if data.config is not None and not kind.configurable:
            raise TaskError(
                f"{function.name} has a DataConfiguration, which describes the axes of "
                "an array, but its value is no array."
            )
        return kind.checked(function, data, self, task)

    def placed(self, task: Task, on: SetNode | None) -> frozenset[Variable]:
        """The coordinates with a discrete geometry: those of the sets of the problem
        that have one in `task` (see `Task.geometry_of`), and of `on` if it has
        one."""
        found = [s for s in self.sets if task.geometry_of(s) is not None]
        if on is not None and PointLayout.of(on, task) is not None:
            found.append(on)
        return frozenset(axis.quantity for key in found for axis in key.coordinates)


def _check_lies_within(function: FunctionSymbol, where: SetNode) -> None:
    """Raise a TaskError if `where` uses coordinates that are not inputs of
    `function`, so values of it cannot lie there."""
    outside = {a.quantity for a in where.coordinates} - function.free_coordinates
    if outside:
        raise TaskError(
            f"The data of {function.name} lie on {where}, which uses "
            f"{coordinates_text(outside)}, not among the function's inputs."
        )
