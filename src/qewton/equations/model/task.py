"""The task: what to do with a problem.

A Problem is mathematics only. A Task says which functions are unknown, which are
given (once, or once per instance of a batch), and holds the data known of them. One
problem can carry many tasks: a forward solve, a parameter sweep, an inverse
problem, or learning a mapping from data (`learn`).

    task = problem.task(unknown=[u], fixed={f: 1.0, Omega: mesh}, varying=[nu])
    task.set_data(nu, nu_values)          # data can be given later

Data of a function is a `FunctionData`; its role says what it means (see
`model/data.py`). `DataChecker` checks data against the problem when it is given, by
`TaskBuilder` or by `Task.set_data`, and raises a TaskError if it does not fit.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cached_property
from math import prod
from typing import TYPE_CHECKING

from qewton.config.variables import Variable
from qewton.equations.diagnostics import Diagnostic, warning
from qewton.equations.expr.base import Expr
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.expr.ops import Shape, ShapeError
from qewton.equations.geometry.coordinates import axes_text
from qewton.equations.geometry.sets import Domain, SetNode, depends_on, with_factors
from qewton.equations.model.axes import BatchRule, UnreadableShape
from qewton.equations.model.batches import BatchMatcher, BatchMismatch
from qewton.equations.model.data import FunctionData
from qewton.equations.model.layout import PointLayout, ShapeReader
from qewton.equations.model.ranges import Range
from qewton.equations.model.samples import Samples
from qewton.equations.model.shapes import infer_shapes
from qewton.equations.scalars import is_real
from qewton.geometries.base import DiscreteGeometry

if TYPE_CHECKING:
    from qewton.equations.model.problem import Problem


class TaskError(ValueError):
    """The roles or data of a task do not fit its problem."""


class Role(Enum):
    """The role of a function or set in a task.

    UNKNOWN: solved for; its data, if any, are observations. FIXED: one known value.
    VARYING: known per instance of a batch, which adds a parameter (batch) axis.
    """

    UNKNOWN = "unknown"
    FIXED = "fixed"
    VARYING = "varying"


class TaskKind(Enum):
    """What a task asks for, see `Task.kind`."""

    LEARNED_MAPPING = "learned mapping"
    INVERSE = "inverse problem"
    PARAMETER_SWEEP = "parameter sweep"
    FORWARD = "forward solve"


def label(key: FunctionSymbol | SetNode) -> str:
    """The name of a function, or the text of a set, as messages show it."""
    return key.name if isinstance(key, FunctionSymbol) else str(key)


def labels(keys: Iterable[FunctionSymbol | SetNode]) -> str:
    """The labels of `keys`, sorted and comma-separated."""
    return ", ".join(sorted(label(key) for key in keys))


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
            raise TaskError(f"{labels(both)} cannot be both an input and an output.")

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
    `data` holds the `FunctionData` of the functions that have some, and `meshes` the
    mesh of each set that was given one: arrays over a set's coordinates need it.
    Both can be added to or replaced later with `set_data`, which checks the data
    first. `batch_axes` maps each varying function or set to its parameter axis: one
    axis `p_<name>` each, or for a task made by `learn` one `sample` axis shared by
    all inputs; varying functions whose DataConfigurations start with the same
    `BatchAxes` object share one (see `model/batches.py`).

    Sets are fixed unless said otherwise. If a set changes from instance to instance
    (a moving boundary), list it as varying, with a mesh per instance. Sets derived
    from a varying set (its boundary, its parts, products with it) vary too, and so
    do the other parts of a partition when one part varies; `varies(set)` tells.

    An unknown with data is observed; it is still an unknown. `mapping`, for a task
    made by `learn`, says which outputs are learned from which inputs.
    """

    problem: Problem
    roles: Mapping[FunctionSymbol | SetNode, Role]
    batch_axes: Mapping[FunctionSymbol | SetNode, Variable]
    data: dict[FunctionSymbol, FunctionData] = field(default_factory=dict)
    meshes: dict[SetNode, object] = field(default_factory=dict)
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

    def varies(self, node: SetNode) -> bool:
        """Whether the set changes per instance.

        It does if it is varying, if a set it is built from varies (a boundary of a
        varying domain, a factor of a product), or if it is a part of a partition
        whose other parts vary: the parts fill the whole, so one cannot move alone.
        A fixed whole with varying parts stays fixed.
        """
        return any(
            depends_on(node, source, self.problem.partitions)
            for source in self.varying_sets
        )

    # endregion

    # region Data
    @property
    def observed(self) -> dict[FunctionSymbol, FunctionData]:
        """The data of the unknowns that have some: their observations."""
        return {u: d for u, d in self.data.items() if self.roles[u] is Role.UNKNOWN}

    def per_instance(self, function: FunctionSymbol) -> bool:
        """Whether array data of `function` without a DataConfiguration has one entry
        per instance along its first axis: for a varying function, and for an
        unknown when anything varies."""
        return self.batch_rule(function) is not BatchRule.NONE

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
        """Give data to a function, or a mesh to a set, replacing what it had.

        For a function, `data` is a `FunctionData` or a plain value (see
        `FunctionData.value`), checked against the function and its role. For a set
        it is its mesh. Raises TaskError if the key is not in the problem or the data
        does not fit.
        """
        checker = DataChecker(self.problem)
        checker.check_key(key, "set_data")
        if isinstance(key, SetNode):
            self.meshes[key] = data
            return
        if key not in self.roles:
            raise TaskError(f"{key.name} has no role in this task.")
        checked = checker.check(key, data, self)
        self._check_batches(key, checked)
        self.data[key] = checked

    def snapshot(self) -> Task:
        """A copy whose data does not change when this task's does."""
        return replace(self, data=dict(self.data), meshes=dict(self.meshes))

    def _check_batches(self, function: FunctionSymbol, data: FunctionData) -> None:
        """Raise a TaskError if the batch axes of `data` conflict with those of the
        other data: a varying function starting with the BatchAxes of another on a
        different batch axis, two BatchAxes standing for one batch axis, or another
        number of instances along a batch axis."""
        if data.samples is None:
            return
        if self.batch_rule(function) is BatchRule.ONE:
            for other, found in self.data.items():
                if (
                    other != function
                    and self.batch_rule(other) is BatchRule.ONE
                    and self.batch_axes[other] != self.batch_axes[function]
                    and any(t is u for t in data.batch_tokens for u in found.batch_tokens)
                ):
                    raise TaskError(
                        f"The data of {function.name} and {other.name} start with the "
                        "same BatchAxes, so they vary along one batch axis, but the "
                        f"task gives them two ({self.batch_axes[function].name}, "
                        f"{self.batch_axes[other].name}); give both when the task is "
                        "built."
                    )
        try:
            BatchMatcher(self, {**self.data, function: data}).check_all(function)
        except BatchMismatch as problem:
            raise TaskError(str(problem)) from problem

    # endregion

    @property
    def kind(self) -> TaskKind:
        """What the task asks for: a learned mapping (made by `learn`), an inverse
        problem (observed unknowns), a parameter sweep (varying inputs) or a
        forward solve."""
        if self.mapping is not None:
            return TaskKind.LEARNED_MAPPING
        if self.observed:
            return TaskKind.INVERSE
        if self.batch_axes:
            return TaskKind.PARAMETER_SWEEP
        return TaskKind.FORWARD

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
            lines.append(f"batch axis of {label(owner)}: {axis.name}")
        for symbol, data in sorted(self.data.items(), key=lambda e: e[0].name):
            what = "observed" if self.roles[symbol] is Role.UNKNOWN else "data of"
            lines.append(f"{what} {symbol.name}: {data}")
        if self.mapping is not None:
            lines.append(f"learns {self.mapping}")
        return "\n".join(lines)


class DataChecker:
    """Checks keys and data against a problem, and puts data in the form a task
    keeps: arrays become `Samples` (one per instance for per-instance data, else a
    single one)."""

    def __init__(self, problem: Problem) -> None:
        self.problem = problem
        self.functions = problem.symbols()
        # A mesh of Omega also serves Omega x I, so the factors of products count.
        self.sets = frozenset(with_factors(problem.sets()))

    @cached_property
    def shapes(self) -> Mapping[FunctionSymbol, Shape]:
        """The output shape of every function; empty if the problem's shapes
        conflict (the analysis reports that)."""
        try:
            return infer_shapes(self.problem).shapes
        except ShapeError:
            return {}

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

    def check(self, function: FunctionSymbol, data: object, task: Task) -> FunctionData:
        """`data` of `function` checked against its role in `task`, with an array
        stored as `Samples`. Raises TaskError if it does not fit.

        A range gives each instance one number, so it fits a varying scalar. An
        expression may only use the function's own inputs. An array is read sample by
        sample (see `ShapeReader`), with the axes its DataConfiguration gives, if it
        has one; for a fixed or varying function outside a learned mapping, an array
        over its inputs also needs a mesh for each of them (time excepted), given by
        the set it lives on (fixed={Omega: mesh}) or by a discrete geometry of the
        configuration. Array lengths are not checked against the mesh sizes of a set.
        """
        data = FunctionData.of(data)
        if data.on is not None:
            _check_lies_within(function, data.on)
        value = data.value
        role = task.roles[function]
        if data.config is not None and (
            value is None or isinstance(value, (Range, Expr))
        ):
            raise TaskError(
                f"{function.name} has a DataConfiguration, which describes the axes of "
                "an array, but its value is no array."
            )
        if isinstance(value, Range):
            self._check_range(function, role)
        elif isinstance(value, Expr):
            extra = value.free_axes - function.free_axes
            if extra:
                raise TaskError(
                    f"The value of {function.name} depends on {axes_text(extra)}, "
                    "which is not among its inputs."
                )
        elif value is not None:
            batched = (
                bool(data.batch_tokens)
                if data.config is not None
                else task.per_instance(function)
            )
            samples = self._samples(function, value, batched)
            data = replace(data, value=samples)
            self._check_samples(function, data, role, task)
        return data

    @staticmethod
    def _check_range(function: FunctionSymbol, role: Role) -> None:
        if role is not Role.VARYING:
            raise TaskError(
                f"{function.name} is given a range of values, so it must be varying, "
                f"not {role.value}."
            )
        if function.shape not in (None, ()):
            raise TaskError(
                f"A range gives one number per instance, but {function.name} has shape "
                f"{function.shape}."
            )

    @staticmethod
    def _samples(function: FunctionSymbol, value: object, batched: bool) -> Samples:
        """The value as `Samples`: its first axis the instances if `batched`, else
        one sample."""
        try:
            if batched:
                if is_real(value) or getattr(value, "ndim", None) == 0:
                    raise TaskError(
                        f"{function.name} varies: give one value per instance along "
                        "the first axis."
                    )
                return Samples.of(value)
            if isinstance(value, Samples):
                if len(value) != 1:
                    raise TaskError(
                        f"{function.name} takes one value, got {len(value)} samples."
                    )
                return value
            return Samples.of([value])
        except ValueError as problem:
            if isinstance(problem, TaskError):
                raise
            raise TaskError(
                f"The value of {function.name} needs one value per instance along "
                f"its first axis: {problem}"
            ) from problem
        except TypeError as problem:
            raise TaskError(
                f"The value of {function.name} cannot be read: {problem}"
            ) from problem

    def _check_samples(
        self, function: FunctionSymbol, data: FunctionData, role: Role, task: Task
    ) -> None:
        """Raise TaskError if the samples of `data` do not read, or an array over
        coordinates without a mesh needs one (see `check`)."""
        samples = data.samples
        output = (
            function.shape if function.shape is not None else self.shapes.get(function)
        )
        if output is None or samples is None:
            return  # an undeclared shape that cannot be inferred: the analysis reports
        try:
            reader = ShapeReader.of(
                function,
                output,
                data.on,
                task.meshes,
                data.config,
                task.batch_rule(function),
            )
            readings = reader.readings(samples)
        except UnreadableShape as problem:
            raise TaskError(str(problem)) from problem
        if role is Role.UNKNOWN or all(not r.size for r in readings.values()):
            return  # observations need no mesh; one value per sample needs none
        if task.mapping is not None and function in task.mapping.functions:
            return  # learning data may sit at unknown points; the analysis says so
        needed = {axis.whole for axis in function.free_axes}
        if self.problem.time is not None:
            needed.discard(self.problem.time.whole)
        axes = reader.placed(readings)
        if axes is not None:
            needed -= axes.placed
        missing = needed - self._meshed(task, data.on)
        if missing:
            raise TaskError(
                f"The value of {function.name} is an array over {axes_text(missing)}; "
                "give a mesh for it by passing the set it lives on, e.g. "
                "fixed={Omega: mesh}, or a discrete geometry in its DataConfiguration."
            )

    def _meshed(self, task: Task, on: SetNode | None) -> frozenset[Variable]:
        """The coordinates with a mesh: those of the sets given one, of the domains
        made from a discrete geometry, and of `on` if it has a discrete geometry."""
        meshed: list[SetNode] = list(task.meshes)
        meshed += [
            s
            for s in self.sets
            if isinstance(s, Domain) and isinstance(s.geometry, DiscreteGeometry)
        ]
        if on is not None and PointLayout.of(on, task.meshes) is not None:
            meshed.append(on)
        return frozenset(axis.whole for key in meshed for axis in key.axes)


class TaskBuilder:
    """Builds a Task for `problem`, checking every role and all data against it.

        builder = TaskBuilder(problem)
        builder.add(Role.UNKNOWN, {u: FunctionData(u_samples, on=Gamma)})
        builder.add(Role.FIXED, {f: 1.0, Omega: mesh})
        task = builder.build()

    `add` takes a list of functions or sets, or a dict from them to their data (a
    `FunctionData` or a plain value, see `FunctionData.value`; for a set, its mesh).
    """

    def __init__(self, problem: Problem) -> None:
        self.problem = problem
        self.checker = DataChecker(problem)
        self.roles: dict[FunctionSymbol | SetNode, Role] = {}
        self.data: dict[FunctionSymbol, object] = {}
        self.meshes: dict[SetNode, object] = {}

    def add(self, role: Role, entries: object) -> None:
        """Give `role` to the functions or sets in `entries` (None for none).

        Raises TypeError for entries of the wrong type, and TaskError for a key that
        is not in the problem, a key with two roles, or an unknown set.
        """
        for key, value in entries_of(entries, role.value).items():
            self.checker.check_key(key, role.value)
            if isinstance(key, SetNode) and role is Role.UNKNOWN:
                raise TaskError("A set cannot be unknown; only functions are solved for.")
            if key in self.roles:
                raise TaskError(
                    f"{label(key)} is listed as {self.roles[key].value} and as "
                    f"{role.value}."
                )
            self.roles[key] = role
            if value is None:
                continue
            if isinstance(key, SetNode):
                self.meshes[key] = value
            else:
                self.data[key] = value

    def build(self, mapping: LearnedMapping | None = None) -> Task:
        """The task. Every function not given a role is fixed; the inputs of `mapping`
        share one batch axis, `sample`. Raises TaskError for data that does not fit."""
        for symbol in self.checker.functions:
            self.roles.setdefault(symbol, Role.FIXED)
        task = Task(
            self.problem,
            dict(self.roles),
            self._batch_axes(mapping),
            meshes=dict(self.meshes),
            mapping=mapping,
        )
        for function, value in self.data.items():
            task.set_data(function, value)
        return task

    def _batch_axes(self, mapping: LearnedMapping | None) -> dict:
        """The parameter axis of each varying function or set, in order of label.

        Varying functions whose DataConfigurations start with the same BatchAxes
        object share one axis. Of the others, the inputs of `mapping` share the axis
        `sample`, and every other one has its own, p_<label>; a shared axis that is
        not `sample` is named after all of its functions, p_<label>_<label>. Axis
        names avoid the problem's coordinates and each other.
        """
        shared = set(mapping.inputs) if mapping is not None else set()
        groups: dict[object, list] = {}
        varying = (k for k, r in self.roles.items() if r is Role.VARYING)
        for key in sorted(varying, key=_axis_label):
            data = self.data.get(key) if isinstance(key, FunctionSymbol) else None
            tokens = FunctionData.of(data).batch_tokens if data is not None else ()
            if tokens:
                group: object = id(tokens[0])
            elif key in shared:
                group = "sample"
            else:
                group = key
            groups.setdefault(group, []).append(key)
        taken = {str(axis.name) for axis in self.problem.coordinates()}
        axes: dict = {}
        for group, keys in groups.items():
            if group == "sample" or (shared and set(keys) == shared):
                base = "sample"
            else:
                base = "p_" + "_".join(_axis_label(key) for key in keys)
            axis = _fresh_axis(base, taken)
            taken.add(str(axis.name))
            axes.update(dict.fromkeys(keys, axis))
        return dict(sorted(axes.items(), key=lambda item: _axis_label(item[0])))


def _check_lies_within(function: FunctionSymbol, where: SetNode) -> None:
    """Raise a TaskError if `where` uses coordinates that are not inputs of
    `function`, so values of it cannot lie there."""
    outside = {a.whole for a in where.axes} - function.free_axes
    if outside:
        raise TaskError(
            f"The data of {function.name} lie on {where}, which uses "
            f"{axes_text(outside)}, not among the function's inputs."
        )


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


def _axis_label(key: FunctionSymbol | SetNode) -> str:
    return key.name if isinstance(key, FunctionSymbol) else key.label


def _fresh_axis(base: str, taken: set[str]) -> Variable:
    """A one-dimensional axis named `base`, with underscores added until the name is
    not in `taken`."""
    name = base
    while name in taken:
        name += "_"
    return Variable(name, dim=1)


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
