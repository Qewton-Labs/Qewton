"""The underlying mathematical problem: constraints,
boundary partitions and the variables. `functions` lists functions that appear in no
constraint, such as the data of a learning task (see `learn`); a problem of functions
only has no equations at all. Partitions are declared, or known from the
markers of a mesh whose parts the constraints use (see `marker_partitions`).

A Problem is mathematics only. It assigns no roles (unknown, fixed, varying);
that is the Task's job.
"""

from __future__ import annotations

from dataclasses import dataclass

from qewton.config.variables import Variable
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.expr.ops import AxisError
from qewton.equations.geometry.coordinates import axes_text, check_coordinate
from qewton.equations.geometry.sets import (
    Interface,
    Partition,
    Periodic,
    SetNode,
    marker_partitions,
    set_free_axes,
)
from qewton.equations.model.constraints import Constraint
from qewton.equations.model.task import Task, build_task
from qewton.equations.printable import Printable


@dataclass(frozen=True)
class Problem(Printable):
    """A set of constraints and what they are posed on.

    Args:
        constraints: The equations, inequalities and conditions, each holding on a
            set (`Eq(lhs, rhs).on(Omega)`) or globally.
        partitions: Declared `Partition`s of sets into parts. Partitions implied by
            the markers of a mesh whose parts the constraints use are added.
        periodic: `Periodic` declarations: pairs of sets that are the same place.
        time: The time coordinate (dim 1), or None for a stationary problem.
        interfaces: `Interface`s between subdomains that need transmission
            conditions, so that missing ones are reported.
        functions: Functions used in no constraint, such as the data of a learning
            task. A problem needs a constraint or a function.

    Raises TypeError for entries of the wrong kind, ValueError for an empty problem
    or a time coordinate of another dimension, and AxisError for a constraint using
    coordinates its set does not have.
    """

    constraints: tuple[Constraint, ...]
    partitions: tuple[Partition, ...] = ()
    periodic: tuple[Periodic, ...] = ()
    time: Variable | None = None
    interfaces: tuple[Interface, ...] = ()
    functions: tuple[FunctionSymbol, ...] = ()

    def __post_init__(self):
        # Frozen dataclass: store the sequences as tuples, so the problem hashes.
        object.__setattr__(self, "constraints", tuple(self.constraints))
        object.__setattr__(self, "partitions", tuple(self.partitions))
        object.__setattr__(self, "periodic", tuple(self.periodic))
        object.__setattr__(self, "interfaces", tuple(self.interfaces))
        object.__setattr__(self, "functions", tuple(dict.fromkeys(self.functions)))
        if not self.constraints and not self.functions:
            raise ValueError("A problem needs at least one constraint or function.")
        _check_types(self)
        if self.time is not None:
            check_coordinate(self.time)
            if self.time.dim != 1:
                raise ValueError(
                    f"The time variable must be one-dimensional, got dim {self.time.dim}."
                )
        for constraint in self.constraints:
            _check_axes(constraint, self.time)
        # The markers of a mesh that name the parts in use partition what they cover;
        # a partition the user declares for the same set comes first.
        declared = {p.whole for p in self.partitions}
        derived = marker_partitions(s for c in self.constraints for s in c.sets())
        object.__setattr__(
            self,
            "partitions",
            self.partitions + tuple(p for p in derived if p.whole not in declared),
        )

    def task(self, unknown=(), fixed=None, varying=None, observed=None) -> Task:
        """The task of solving or learning this problem with the given roles.

            problem.task(unknown=[u], fixed={f: 1.0, Omega: mesh}, varying={nu: values})

        Args:
            unknown: The functions to solve for, as a list.
            fixed: Functions and sets with one known value, as a list or a dict from
                each to its value: a number, an array over the function's inputs, an
                expression, or for a set its mesh.
            varying: Functions and sets known per instance of a batch, as a list or a
                dict: an array with one entry per instance along its first axis, a
                `Range` for a scalar, or for a set one mesh per instance.
            observed: For unknowns that come with samples, a dict from each to an
                `Observed` saying where the samples lie.

        Every function not listed is fixed, with a warning if it has no value.
        Raises TypeError for arguments of the wrong type and TaskError for roles or
        values that do not fit the problem (see `TaskBuilder`).
        """
        return build_task(self, unknown, fixed, varying, observed)

    def symbols(self) -> frozenset[FunctionSymbol]:
        """Every function: those in a constraint, and the declared `functions`."""
        found = {s for c in self.constraints for s in c.symbols()}
        return frozenset(found | set(self.functions))

    def sets(self) -> frozenset[SetNode]:
        """Every set the problem refers to: where constraints hold, where expressions are
        restricted, integrated or normals taken, and the partitions, periodic pairs
        and interfaces.
        """
        found = {s for c in self.constraints for s in c.sets()}
        for partition in self.partitions:
            found.add(partition.whole)
            found.update(partition.parts)
        for declaration in self.periodic:
            found.update((declaration.first, declaration.second))
        found.update(self.interfaces)
        return frozenset(found)

    def coordinates(self) -> frozenset[Variable]:
        """Every coordinate the problem uses: those of its sets, the inputs of its
        functions, coordinate components, derivative and shift axes, and time."""
        found: set[Variable] = {axis for s in self.sets() for axis in s.axes}
        for constraint in self.constraints:
            for node in constraint.nodes():
                found.update(node.coordinates())
        for function in self.functions:
            found.update(function.coordinates())
        if self.time is not None:
            found.add(self.time.whole)
        return frozenset(found)


def _check_types(problem: Problem) -> None:
    """Every entry of the problem's sequences must be of its kind."""
    for constraint in problem.constraints:
        if not isinstance(constraint, Constraint):
            raise TypeError(
                f"Expected a Constraint, got {type(constraint).__name__}. "
                "Attach the set with .on(...), e.g. Eq(lhs, rhs).on(Omega)."
            )
    kinds = (
        (problem.functions, FunctionSymbol),
        (problem.partitions, Partition),
        (problem.interfaces, Interface),
        (problem.periodic, Periodic),
    )
    for entries, kind in kinds:
        for entry in entries:
            if not isinstance(entry, kind):
                raise TypeError(
                    f"Expected a {kind.__name__}, got {type(entry).__name__}."
                )


def _check_axes(constraint: Constraint, time: Variable | None) -> None:
    """Both sides may depend only on the coordinates the constraint holds on.

    The time coordinate is the exception: a constraint on a set without time that
    uses time-dependent functions is lifted to hold at every time, so it is allowed.
    A global constraint holds on no coordinate.
    """
    on = constraint.on
    allowed = frozenset() if on is None else set_free_axes(on)
    if time is not None:
        allowed |= {time.whole}
    used = constraint.lhs.free_axes | constraint.rhs.free_axes
    extra = used - allowed
    if extra:
        names = "{" + axes_text(extra) + "}"
        where = "globally" if on is None else f"on {on}"
        hint = (
            " Integrate or restrict it first."
            if on is None
            else " Restrict it, integrate it, or hold the constraint on a larger set."
        )
        raise AxisError(
            f"The constraint {constraint} holds {where} but depends on {names}.{hint}"
        )
