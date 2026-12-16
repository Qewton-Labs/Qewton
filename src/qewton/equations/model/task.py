"""The task: what to do with a problem.

A Problem is mathematics only. A Task says which functions are unknown, which are
given (once, or once per instance of a batch), and holds the data known of them. One
problem can carry many tasks: a forward solve, a parameter sweep, an inverse
problem, or learning a mapping from data (`learn`).

    task = problem.task(unknown=[u], fixed={f: 1.0, Omega: mesh}, varying=[nu])
    task.set_data(nu, nu_values)          # data can be given later

Data of a function is a `FunctionData`; its role says what it means (see
`model/data.py`). `DataChecker` (see `checks.py`) checks data against the problem
when it is given, by `TaskBuilder` (see `builder.py`) or by `Task.set_data`, and
raises a TaskError if it does not fit.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import prod
from typing import TYPE_CHECKING

from qewton.config.variables import Variable
from qewton.equations.diagnostics import Diagnostic, warning
from qewton.equations.expr import FunctionSymbol
from qewton.equations.geometry import Domain, SetNode, with_factors
from qewton.equations.model.axes import BatchRule
from qewton.equations.model.batches import BatchMatcher, BatchMismatch
from qewton.equations.model.checks import DataChecker
from qewton.equations.model.data import FunctionData
from qewton.equations.model.roles import Role, TaskError, TaskKind
from qewton.geometries.base import DiscreteGeometry

if TYPE_CHECKING:
    from qewton.equations.model.problem import Problem


@dataclass(frozen=True)
class LearnedMapping:
    """The mapping a learning task learns: from its `inputs` to its `outputs`.

    The outputs depend on the inputs through it, whether or not equations say how;
    all of them share the batch axis `sample`. Raises TaskError if there is no output
    or a function is both an input and an output.
    """

    inputs: tuple[FunctionSymbol, ...]
    outputs: tuple[FunctionSymbol, ...]

    def __post_init__(self):
        if not self.outputs:
            raise TaskError("A mapping needs at least one output.")
        both = set(self.inputs) & set(self.outputs)
        if both:
            names = ", ".join(sorted(map(str, both)))
            raise TaskError(f"{names} cannot be both an input and an output.")

    @property
    def functions(self) -> tuple[FunctionSymbol, ...]:
        """The inputs, then the outputs."""
        return self.inputs + self.outputs

    def __str__(self) -> str:
        def names(functions):
            return ", ".join(f.name for f in functions)

        return f"{names(self.outputs)} from {names(self.inputs) or 'nothing'}"


@dataclass(frozen=True, eq=False)
class Task:
    """A problem with roles and data. Built by `problem.task(...)` or `learn(...)`.

    `roles` covers every function of the problem and every set that was given a role.
    `data` holds the `FunctionData` of the functions that have some, and
    `geometries` the discrete geometry (a mesh, grid or point cloud) of each set
    that was given one: arrays over a set's coordinates need it (see
    `geometry_of`). Both can be added to or replaced later with `set_data`, which
    checks the data first. `batch_axes` maps each varying function or set to its
    parameter axis: one axis `p_<name>` each, or for a task made by `learn` one
    `sample` axis shared by all inputs; varying functions whose DataConfigurations
    start with the same `BatchAxes` object share one (see `model/batches.py`).

    Sets are fixed unless said otherwise. A set that changes from instance to
    instance (a moving boundary) is listed as varying, without a geometry. Sets
    derived from a varying set (its boundary, its parts, products with it) vary
    too, and so do the other parts of a partition when one part varies;
    `varies(set)` tells.

    An unknown with data is observed; it is still an unknown. `mapping`, for a task
    made by `learn`, says which outputs are learned from which inputs. Unknowns
    observed once per instance of the varying inputs (`observed_per_instance`) make
    a task learn a mapping as well, from the varying inputs to them.
    """

    problem: Problem
    roles: Mapping[FunctionSymbol | SetNode, Role]
    batch_axes: Mapping[FunctionSymbol | SetNode, Variable]
    data: dict[FunctionSymbol, FunctionData] = field(default_factory=dict)
    geometries: dict[SetNode, DiscreteGeometry] = field(default_factory=dict)
    mapping: LearnedMapping | None = None

    # region Roles
    def with_role(self, role: Role) -> tuple[FunctionSymbol, ...]:
        """The functions that have this role, in order of name."""
        symbols = [
            s
            for s, r in self.roles.items()
            if r is role and isinstance(s, FunctionSymbol)
        ]
        return tuple(sorted(symbols, key=lambda s: s.name))

    @property
    def unknowns(self) -> tuple[FunctionSymbol, ...]:
        return self.with_role(Role.UNKNOWN)

    @property
    def varying_sets(self) -> tuple[SetNode, ...]:
        """The sets listed as varying, in order of their text."""
        found = [
            k
            for k, r in self.roles.items()
            if r is Role.VARYING and isinstance(k, SetNode)
        ]
        return tuple(sorted(found, key=str))

    @property
    def function_batch_axes(self) -> dict[FunctionSymbol, Variable]:
        """The batch axis of each varying function (see `batch_axes`)."""
        return {
            k: axis
            for k, axis in self.batch_axes.items()
            if isinstance(k, FunctionSymbol)
        }

    @property
    def set_batch_axes(self) -> dict[SetNode, Variable]:
        """The batch axis of each varying set (see `batch_axes`)."""
        return {k: axis for k, axis in self.batch_axes.items() if isinstance(k, SetNode)}

    def varies(self, node: SetNode) -> bool:
        """Whether the set changes per instance.

        It does if it is varying, if a set it is built from varies (a boundary of a
        varying domain, a factor of a product), or if it is a part of a partition
        whose other parts vary: the parts fill the whole, so one cannot move alone.
        A fixed whole with varying parts stays fixed.
        """
        return any(
            node.depends_on(source, self.problem.partitions)
            for source in self.varying_sets
        )

    # endregion

    # region Sets
    @property
    def sets(self) -> tuple[SetNode, ...]:
        """The sets of the problem and those its data lie on, with the factors of
        every product among them (see `with_factors`)."""
        found = [*self.problem.sets(), *(d.on for d in self.data.values() if d.on)]
        return with_factors(found)

    @property
    def spatial_domains(self) -> tuple[Domain, ...]:
        """The domains among `sets` that are not in the time coordinate of the
        problem, in order of their text."""
        time = self.problem.time
        domains = (s for s in self.sets if isinstance(s, Domain) and s.ambient != time)
        return tuple(sorted(domains, key=str))

    def geometry_of(self, node: SetNode) -> DiscreteGeometry | None:
        """The discrete geometry of the set `node`, whose points values on it sit
        at: the one the task gives it, else the one it was made from
        (`SetNode.discrete_geometry`); None if it has none."""
        given = self.geometries.get(node)
        return given if given is not None else node.discrete_geometry

    # endregion

    # region Data
    @property
    def observed(self) -> dict[FunctionSymbol, FunctionData]:
        """The data of the unknowns that have some: their observations."""
        return {u: d for u, d in self.data.items() if self.roles[u] is Role.UNKNOWN}

    @property
    def observed_per_instance(self) -> tuple[FunctionSymbol, ...]:
        """The unknowns whose samples are stored along a batch axis, in order of
        name: one sample per instance of the varying inputs, so the samples pair
        inputs with outputs."""
        matcher = BatchMatcher(self)
        found = [
            u
            for u, data in self.observed.items()
            if data.samples is not None and matcher.stored(u) > 0
        ]
        return tuple(sorted(found, key=lambda u: u.name))

    def per_instance(self, function: FunctionSymbol) -> bool:
        """Whether array data of `function` without a DataConfiguration has one entry
        per instance along its first axis: for a varying function, and for an
        unknown when anything varies."""
        return self.batch_rule(function).stored(None) > 0

    def batch_rule(self, function: FunctionSymbol) -> BatchRule:
        """How many batch axes array data of `function` has: one, its own, for a
        varying function; any number, one per batch axis it depends on, for an
        unknown when anything varies; else none."""
        role = self.roles.get(function)
        if role is Role.VARYING:
            return BatchRule.ONE
        if role is Role.UNKNOWN and self.batch_axes:
            return BatchRule.ANY
        return BatchRule.NONE

    @property
    def sample_count(self) -> int | None:
        """The number of samples of a learned mapping: the product of the numbers of
        instances along the batch axes of its inputs; None without a mapping or
        without data along them."""
        if self.mapping is None:
            return None
        axes = dict.fromkeys(
            self.batch_axes[f] for f in self.mapping.inputs if f in self.batch_axes
        )
        lengths = BatchMatcher(self).lengths()
        if not axes or any(axis not in lengths for axis in axes):
            return None
        return prod(lengths[axis] for axis in axes)

    def set_data(self, key: FunctionSymbol | SetNode, data: object) -> None:
        """Give data to a function, or a discrete geometry to a set, replacing what
        it had.

        For a function, `data` is a `FunctionData` or a plain value (see
        `FunctionData.value`), checked against the function and its role. For a set
        it is its discrete geometry. Raises TaskError if the key is not in the
        problem or the data does not fit.
        """
        checker = DataChecker(self.problem)
        checker.check_key(key, "set_data")
        if isinstance(key, SetNode):
            role = self.roles.get(key, Role.FIXED)
            self.geometries[key] = checker.check_geometry(key, data, role)
            return
        if key not in self.roles:
            raise TaskError(f"{key.name} has no role in this task.")
        checked = checker.check(key, data, self)
        self._check_batches(key, checked)
        self.data[key] = checked

    def snapshot(self) -> Task:
        """A copy whose data does not change when this task's does."""
        return replace(self, data=dict(self.data), geometries=dict(self.geometries))

    def _check_batches(self, function: FunctionSymbol, data: FunctionData) -> None:
        """Raise a TaskError if the batch axes of `data` conflict with those of the
        other data (see `BatchMatcher.check`)."""
        if data.samples is None:
            return
        try:
            BatchMatcher(self, {**self.data, function: data}).check_all(function)
        except BatchMismatch as problem:
            raise TaskError(str(problem)) from problem

    # endregion

    # region Kind
    @property
    def kind(self) -> TaskKind:
        """What the task asks for: a learned mapping (made by `learn`, or unknowns
        observed per instance of the varying inputs), an inverse problem (unknowns
        observed, not per instance), a parameter sweep (varying inputs) or a
        forward solve."""
        return self._kind()[0]

    @property
    def kind_reason(self) -> str:
        """Why the task is of its `kind`, as a phrase."""
        return self._kind()[1]

    def _kind(self) -> tuple[TaskKind, str]:
        """The kind of the task, and why."""
        if self.mapping is not None:
            return TaskKind.LEARNED_MAPPING, f"learns {self.mapping}"
        paired = self.observed_per_instance
        if paired:
            names = ", ".join(f.name for f in paired)
            return TaskKind.LEARNED_MAPPING, f"samples of {names}, one per instance"
        if self.observed:
            names = ", ".join(sorted(f.name for f in self.observed))
            return TaskKind.INVERSE, f"samples of {names}"
        if self.batch_axes:
            return TaskKind.PARAMETER_SWEEP, f"{len(self.batch_axes)} batch axes"
        return TaskKind.FORWARD, "no samples and nothing varies"

    # endregion

    @property
    def diagnostics(self) -> tuple[Diagnostic, ...]:
        """A warning for each fixed function without data: it stays symbolic."""
        return tuple(
            warning(
                f"{symbol.name} is neither unknown nor given a value; "
                "it stays a symbolic fixed function.",
                symbol,
            )
            for symbol in self.with_role(Role.FIXED)
            if symbol not in self.data
        )

    def __str__(self) -> str:
        lines = []
        for role in Role:
            names = ", ".join(s.name for s in self.with_role(role))
            if names:
                lines.append(f"{role.value}: {names}")
        if self.varying_sets:
            lines.append(f"varying sets: {', '.join(map(str, self.varying_sets))}")
        for owner, axis in self.batch_axes.items():
            lines.append(f"batch axis of {owner}: {axis.name}")
        for symbol, data in sorted(self.data.items(), key=lambda e: e[0].name):
            what = "observed" if self.roles[symbol] is Role.UNKNOWN else "data of"
            lines.append(f"{what} {symbol.name}: {data}")
        if self.mapping is not None:
            lines.append(f"learns {self.mapping}")
        return "\n".join(lines)
