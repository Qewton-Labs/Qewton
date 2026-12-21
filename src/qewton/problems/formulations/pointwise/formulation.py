"""`PointwiseFormulation`: a task as residuals at points, the strong form a PINN
trains on."""

from __future__ import annotations

from qewton.problems.equations import (
    BatchKind,
    Constraint,
    Expr,
    ExpressionData,
    FunctionSymbol,
    Task,
    TaskKindAnalysis,
)
from qewton.problems.formulations.pointwise.residual import Residual
from qewton.problems.formulations.signature import Signature


class PointwiseFormulation:
    """A task as residuals at points: one `Residual` per constraint, each on its
    set, with the given functions replaced by their expressions.

    It takes a task of one instance (`BatchKind.SINGLE`) without observations,
    whose given functions in the constraints are expressions (`ExpressionData`);
    each constraint is an equation on a set (see `Residual`).

    Args:
        task: The task.

    Attributes:
        task (Task): The task.
        residuals (tuple of Residual): One per constraint, in the order of the
            problem.

    Raises:
        ValueError: For a task it does not take, naming what to change.
    """

    def __init__(self, task: Task):
        self._task = task
        self._check()
        given = self._given()
        self._residuals = tuple(Residual(c, given) for c in task.problem.constraints)

    @property
    def task(self) -> Task:
        return self._task

    @property
    def residuals(self) -> tuple[Residual, ...]:
        return self._residuals

    def residual(self, constraint: Constraint) -> Residual:
        """The residual of a constraint of the task.

        Args:
            constraint: The constraint.

        Returns:
            Residual: Its residual.

        Raises:
            ValueError: If `constraint` is not a constraint of the task.
        """
        for residual in self._residuals:
            if residual.constraint == constraint:
                return residual
        raise ValueError(f"{constraint} is not a constraint of the task.")

    def signature(self, unknown: FunctionSymbol) -> Signature:
        """What a model of an unknown of the task takes and returns.

        Args:
            unknown: The unknown.

        Returns:
            Signature: Its signature.

        Raises:
            ValueError: If `unknown` is no unknown of the task, or a constant.
        """
        if unknown not in self._task.unknowns:
            raise ValueError(f"{unknown} is no unknown of the task.")
        return Signature(unknown)

    def _check(self) -> None:
        # The task has one instance, no observations and its data.
        kind = self._task.report[TaskKindAnalysis]
        if kind.batch_kind is not BatchKind.SINGLE:
            raise ValueError(
                "Residuals at points are formulated for tasks of one instance yet, but "
                f"the batch kind of this one is {kind.batch_kind} ({kind.batch_reason}); "
                "give the data of one instance."
            )
        if self._task.observed:
            names = ", ".join(str(f) for f in self._task.observed)
            raise ValueError(
                f"{names} has observations; data-misfit constraints come later, so "
                "fit them with a constraint of your own for now."
            )
        if self._task.missing:
            names = ", ".join(str(f) for f in self._task.missing)
            raise ValueError(f"The data of {names} is missing; give it to the task.")

    def _given(self) -> dict[FunctionSymbol, Expr]:
        # The expression of every given function the constraints use, directly or
        # through other given functions.
        used = {f for c in self._task.problem.constraints for f in c.symbols()}
        found: dict[FunctionSymbol, Expr] = {}
        pending = [f for f in used if f in self._task.given]
        while pending:
            function = pending.pop()
            if function in found:
                continue
            data = self._task.given[function]
            if not isinstance(data, ExpressionData):
                raise ValueError(
                    f"{function} is given as {type(data).__name__}, but a residual at "
                    "points needs its value at any point; give it as an expression, "
                    "e.g. given={f: sin(pi * Coord(x, 0))}."
                )
            found[function] = data.expr
            pending.extend(g for g in data.depends_on if g in self._task.given)
        return found
