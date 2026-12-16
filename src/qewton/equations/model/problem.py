"""The underlying mathematical problem: constraints,
boundary partitions and the variables. `functions` lists functions that appear in no
constraint, such as the data of a learning task (see `learn`); a problem of functions
only has no equations at all. Partitions are declared, or known from the
markers of a mesh whose parts the constraints use (see `marker_partitions`).

A Problem is mathematics only. It assigns no roles (unknown, fixed, varying);
that is the Task's job.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from qewton.config.variables import Variable
from qewton.equations.expr import FunctionSymbol, AxisError
from qewton.equations.geometry import (
    TimeVariable,
    coordinates_text,
    Interface,
    Partition,
    Periodic,
    SetNode,
    marker_partitions,
    with_factors,
)
from qewton.equations.model.constraints import Constraint
from qewton.equations.model.builder import build_task
from qewton.equations.model.task import Task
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
        interfaces: `Interface`s between subdomains that need transmission
            conditions, so that missing ones are reported.
        functions: Functions used in no constraint, such as the data of a learning
            task. A problem needs a constraint or a function.

    `time` is the `TimeVariable` among the coordinates the problem uses, or None for
    a stationary problem.

    Raises TypeError for entries of the wrong kind, ValueError for an empty problem,
    for two different time coordinates, or for a time coordinate that is also used
    as a plain Variable of the same name, and AxisError for a constraint using
    coordinates its set does not have.
    """

    constraints: tuple[Constraint, ...]
    partitions: tuple[Partition, ...] = ()
    periodic: tuple[Periodic, ...] = ()
    interfaces: tuple[Interface, ...] = ()
    functions: tuple[FunctionSymbol, ...] = ()
    time: TimeVariable | None = field(init=False, default=None, compare=False)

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
        object.__setattr__(self, "time", _time_of(self._used_coordinates()))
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

    def task(self, unknown=(), fixed=None, varying=None) -> Task:
        """The task of solving or learning this problem with the given roles and data.

            problem.task(
                unknown={u: FunctionData(u_samples, on=Gamma, noisy=True)},
                fixed={f: 1.0, Omega: mesh},
                varying={nu: Range(0.1, 1.0)},
            )

        Each argument is a list of functions (and sets), or a dict from them to their
        data: a `FunctionData`, or a plain value it wraps (see `FunctionData.value`);
        for a set, its mesh. Data can also be given later with `task.set_data`.

        Args:
            unknown: The functions to solve for; data given for one are observations.
            fixed: Functions and sets with one known value.
            varying: Functions and sets known per instance of a batch: arrays with
                one entry per instance along their first axis, or a `Range`.

        Every function not listed is fixed, with a warning if it has no data.
        Raises TypeError for arguments of the wrong type and TaskError for roles or
        data that do not fit the problem (see `DataChecker`).
        """
        return build_task(self, unknown, fixed, varying)

    def partition_of(self, whole: SetNode) -> Partition | None:
        """The partition of `whole` into parts, None if it has none."""
        return next((p for p in self.partitions if p.whole == whole), None)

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

    def sets_with_factors(self) -> tuple[SetNode, ...]:
        """Every set the problem refers to (see `sets`), with the factors of every
        product among them (see `with_factors`)."""
        return with_factors(self.sets())

    def coordinates(self) -> frozenset[Variable]:
        """Every coordinate the problem uses: those of its sets, the inputs of its
        functions, coordinate components, and derivative and shift axes."""
        return frozenset(self._used_coordinates())

    def spatial_coordinates(self) -> frozenset[Variable]:
        """The coordinates the problem uses (see `coordinates`) other than its time."""
        return self.coordinates() - {self.time}

    def _used_coordinates(self) -> list[Variable]:
        """The coordinates of `coordinates`, each as often as it is used."""
        found: list[Variable] = [axis for s in self.sets() for axis in s.coordinates]
        for constraint in self.constraints:
            for node in constraint.nodes():
                found.extend(node.coordinates())
        for function in self.functions:
            found.extend(function.coordinates())
        return found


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


def _time_of(coordinates: list[Variable]) -> TimeVariable | None:
    """The one `TimeVariable` among `coordinates`, or None if there is none."""
    times = {c for c in coordinates if isinstance(c, TimeVariable)}
    if len(times) > 1:
        raise ValueError(
            "A problem has one time coordinate, got "
            f"{coordinates_text(times)}. Use a plain Variable for any other "
            "time-like coordinate, such as the variable of a memory integral."
        )
    if not times:
        return None
    (time,) = times
    if any(c == time and not isinstance(c, TimeVariable) for c in coordinates):
        raise ValueError(
            f"{time.name} is used both as a TimeVariable and as a plain Variable. "
            "Use the same TimeVariable everywhere."
        )
    return time


def _check_axes(constraint: Constraint, time: Variable | None) -> None:
    """Both sides may depend only on the coordinates the constraint holds on.

    The time coordinate is the exception: a constraint on a set without time that
    uses time-dependent functions is lifted to hold at every time, so it is allowed.
    A global constraint holds on no coordinate.
    """
    on = constraint.on
    allowed = frozenset() if on is None else on.free_coordinates
    if time is not None:
        allowed |= {time.quantity}
    used = constraint.lhs.free_coordinates | constraint.rhs.free_coordinates
    extra = used - allowed
    if extra:
        names = "{" + coordinates_text(extra) + "}"
        where = "globally" if on is None else f"on {on}"
        hint = (
            " Integrate or restrict it first."
            if on is None
            else " Restrict it, integrate it, or hold the constraint on a larger set."
        )
        raise AxisError(
            f"The constraint {constraint} holds {where} but depends on {names}.{hint}"
        )
