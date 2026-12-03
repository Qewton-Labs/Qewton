"""The task: what to do with a problem.

A Problem is mathematics only. A Task says which functions are unknown, which are
given (once, or once per instance of a batch), and supplies their values. One
problem can carry many tasks: a forward solve, a parameter sweep, an inverse
problem, or learning a mapping from data (`learn`).

`TaskBuilder` checks the roles and values against the problem and builds the Task;
`problem.task(...)` and `learn(...)` both use it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

from qewton.config.variables import Variable
from qewton.equations.diagnostics import Diagnostic, warning
from qewton.equations.expr.base import Expr
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.geometry.coordinates import axes_text
from qewton.equations.geometry.sets import Domain, SetNode, depends_on, with_factors
from qewton.equations.model.observation import Observed
from qewton.equations.model.ranges import Range
from qewton.equations.model.samples import Samples
from qewton.geometries.base import DiscreteGeometry

if TYPE_CHECKING:
    from qewton.equations.model.problem import Problem


class TaskError(ValueError):
    """The roles or values of a task do not fit its problem."""


class Role(Enum):
    """The role of a function or set in a task.

    UNKNOWN: solved for. FIXED: one known value. VARYING: known per instance of a
    batch, which adds a parameter (batch) axis.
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


def check_lies_within(function: FunctionSymbol, where: object) -> None:
    """Raise TypeError if `where` is not a set, and TaskError if it uses coordinates
    that are not inputs of `function`, so samples of it cannot lie there."""
    if not isinstance(where, SetNode):
        raise TypeError(f"Samples lie on a set, got {type(where).__name__}.")
    outside = {a.whole for a in where.axes} - function.free_axes
    if outside:
        raise TaskError(
            f"The samples of {function.name} lie on {where}, which uses "
            f"{axes_text(outside)}, not among the function's inputs."
        )


@dataclass(frozen=True)
class LearnedMapping:
    """The mapping a learning task learns: from its `inputs` to its `outputs`.

    `samples` holds the data of the functions that were given some, as `Samples`;
    the i-th sample of each is the i-th entry of the shared sample axis. `on` names
    the set the samples of a function lie on, where it was given; its geometry (a
    grid, the nodes of a mesh, a point cloud) says where the values of a sample sit.

    Raises TaskError if there is no output, if a function is both an input and an
    output, if the functions have different numbers of samples, or if `on` names a
    function outside the mapping or a set outside the function's inputs.
    """

    inputs: tuple[FunctionSymbol, ...]
    outputs: tuple[FunctionSymbol, ...]
    samples: Mapping[FunctionSymbol, Samples] = field(
        default_factory=dict, compare=False, repr=False
    )
    on: Mapping[FunctionSymbol, SetNode] = field(default_factory=dict, hash=False)

    def __post_init__(self):
        if not self.outputs:
            raise TaskError("A mapping needs at least one output.")
        both = set(self.inputs) & set(self.outputs)
        if both:
            raise TaskError(f"{labels(both)} cannot be both an input and an output.")
        counts = {len(s) for s in self.samples.values()}
        if len(counts) > 1:
            each = ", ".join(f"{f.name}: {len(s)}" for f, s in self.samples.items())
            raise TaskError(
                "Sample i is the i-th entry of every function's samples, so all need "
                f"the same number of them; got {each}."
            )
        functions = set(self.inputs) | set(self.outputs)
        for function, where in self.on.items():
            if function not in functions:
                raise TaskError("`on` names a set for the inputs and outputs only.")
            check_lies_within(function, where)

    @property
    def count(self) -> int | None:
        """The number of samples, None if no data is given."""
        return len(next(iter(self.samples.values()))) if self.samples else None

    def __str__(self) -> str:
        def names(functions):
            return ", ".join(f.name for f in functions)

        text = f"{names(self.outputs)} from {names(self.inputs) or 'nothing'}"
        if self.samples:
            text += f" ({self.count} samples of {names(self.samples)})"
        return text


@dataclass(frozen=True, eq=False)
class Task:
    """A problem with roles. Built by `problem.task(...)` or `learn(...)`.

    `roles` covers every function of the problem and every set that was given a value.
    `values` holds what the user supplied: expressions, numbers, arrays or meshes, and
    for a varying function a `Range` its values lie in.
    `batch_axes` maps each varying function or set to its parameter axis: one axis
    `p_<name>` each, or for a task made by `learn` one `sample` axis shared by all
    inputs.

    Sets are fixed unless said otherwise. A set is only listed when it needs a value,
    namely a mesh for arrays that live on it. If the set itself changes from instance
    to instance (a moving boundary), list it as varying, with a mesh per instance. Sets
    derived from a varying set (its boundary, its parts, products with it) vary too,
    and so do the other parts of a partition when one part varies; `varies(set)` tells.

    `observed` says which unknowns come with samples. It is not a role: an observed
    function is still an unknown. `mapping`, for a task made by `learn`, says which
    outputs are learned from which inputs: the outputs depend on the inputs through
    it, whether or not equations say how.
    """

    problem: Problem
    roles: Mapping[FunctionSymbol | SetNode, Role]
    values: Mapping[FunctionSymbol | SetNode, object]
    batch_axes: Mapping[FunctionSymbol | SetNode, Variable]
    diagnostics: tuple[Diagnostic, ...] = field(default=())
    observed: Mapping[FunctionSymbol, Observed] = field(default_factory=dict)
    mapping: LearnedMapping | None = None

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
        for key, value in sorted(self.values.items(), key=lambda e: label(e[0])):
            if isinstance(value, Range):
                lines.append(f"range of {label(key)}: {value}")
        for symbol, data in sorted(self.observed.items(), key=lambda e: e[0].name):
            lines.append(f"observed {symbol.name}: {data}")
        if self.mapping is not None:
            lines.append(f"learns {self.mapping}")
        return "\n".join(lines)


class TaskBuilder:
    """Builds a Task for `problem`, checking every role and value against it.

        builder = TaskBuilder(problem)
        builder.add(Role.UNKNOWN, [u])
        builder.add(Role.FIXED, {f: 1.0, Omega: mesh})
        task = builder.build(observed={u: Observed(on=Gamma)})

    `add` takes a list of functions or sets, or a dict from them to values. A value
    is a number, an array (sampled over the function's inputs, with one entry per
    instance along the first axis for a varying function), an expression in the
    function's inputs, a `Range` for a varying scalar, or, for a set, its mesh.
    """

    def __init__(self, problem: Problem) -> None:
        self.problem = problem
        self.functions = problem.symbols()
        # A mesh of Omega also serves Omega x I, so the factors of products count.
        self.sets = frozenset(with_factors(problem.sets()))
        self.roles: dict[FunctionSymbol | SetNode, Role] = {}
        self.values: dict[FunctionSymbol | SetNode, object] = {}

    def add(self, role: Role, entries: object) -> None:
        """Give `role` to the functions or sets in `entries` (None for none).

        Raises TypeError for entries of the wrong type, and TaskError for a key that
        is not in the problem, a key with two roles, an unknown set, or an unknown
        with a value.
        """
        for key, value in entries_of(entries, role.value).items():
            self._check_key(key, role.value)
            if isinstance(key, SetNode) and role is Role.UNKNOWN:
                raise TaskError("A set cannot be unknown; only functions are solved for.")
            if key in self.roles:
                raise TaskError(
                    f"{label(key)} is listed as {self.roles[key].value} and as "
                    f"{role.value}."
                )
            if role is Role.UNKNOWN and value is not None:
                raise TaskError(f"The unknown {label(key)} cannot be given a value.")
            self.roles[key] = role
            if value is not None:
                self.values[key] = value

    def build(
        self,
        observed: Mapping[FunctionSymbol, Observed] | None = None,
        mapping: LearnedMapping | None = None,
    ) -> Task:
        """The task. Every function not given a role is FIXED, with a warning if it
        has no value. The inputs of `mapping` share one batch axis, `sample`.

        Raises TaskError for a value that does not fit its function, and for
        observations of a function that is not an unknown.
        """
        for key, value in self.values.items():
            if isinstance(key, FunctionSymbol):
                self._check_value(key, value)
        diagnostics = self._defaults()
        return Task(
            self.problem,
            dict(self.roles),
            dict(self.values),
            self._batch_axes(mapping),
            tuple(diagnostics),
            self._observed(observed),
            mapping,
        )

    # region Keys and values
    def _check_key(self, key: object, what: str) -> None:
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

    def _meshed(self) -> frozenset[Variable]:
        """The coordinates with a mesh: those of the sets given a value (a value for
        a set is its mesh) and of the domains made from a discrete geometry."""
        meshed = [key for key in self.values if isinstance(key, SetNode)]
        meshed += [
            s
            for s in self.sets
            if isinstance(s, Domain) and isinstance(s.geometry, DiscreteGeometry)
        ]
        return frozenset(axis.whole for key in meshed for axis in key.axes)

    def _check_value(self, symbol: FunctionSymbol, value: object) -> None:
        """Raise a TaskError if `value` does not fit the function `symbol`.

        A range gives each instance one number, so it fits a varying scalar function.
        An expression must only use the function's own input coordinates. A number or
        an array must have the declared output shape, after the leading instance axis
        of a varying function. If it is sampled over the function's inputs, each of
        those coordinates also needs a mesh, given by passing the set it lives on:
        fixed={Omega: mesh}. Array lengths are not checked against the mesh sizes.
        """
        varying = self.roles[symbol] is Role.VARYING
        if isinstance(value, Range):
            self._check_range(symbol, varying)
        elif isinstance(value, Expr):
            extra = value.free_axes - symbol.free_axes
            if extra:
                raise TaskError(
                    f"The value of {symbol.name} depends on {axes_text(extra)}, "
                    "which is not among its inputs."
                )
        else:
            self._check_array(symbol, _numbers(symbol, value), varying)

    @staticmethod
    def _check_range(symbol: FunctionSymbol, varying: bool) -> None:
        if not varying:
            raise TaskError(
                f"{symbol.name} is given a range of values, so it must be varying, "
                "not fixed."
            )
        if symbol.shape not in (None, ()):
            raise TaskError(
                f"A range gives one number per instance, but {symbol.name} has shape "
                f"{symbol.shape}."
            )

    def _check_array(
        self, symbol: FunctionSymbol, array: np.ndarray, varying: bool
    ) -> None:
        name, expected = symbol.name, symbol.shape
        if varying and array.ndim == 0:
            raise TaskError(
                f"{name} varies: give one value per instance along the first axis."
            )
        # Drop the batch axis of a varying function: what is left is one instance.
        got = array.shape[1:] if varying else array.shape
        if not symbol.free_axes:
            # A function without inputs is a constant, so only its shape can be wrong.
            if expected is not None and got != expected:
                raise TaskError(
                    f"The value of {name} has shape {got}, but {name} is declared "
                    f"with shape {expected}."
                )
            return
        if got == (expected or ()):
            return  # one value of the function's shape: a constant, no mesh needed
        # Otherwise the array is sampled over the inputs, and each needs a mesh. Time
        # is not meshed.
        needed = {axis.whole for axis in symbol.free_axes}
        if self.problem.time is not None:
            needed.discard(self.problem.time.whole)
        missing = needed - self._meshed()
        if missing:
            raise TaskError(
                f"The value of {name} is an array over {axes_text(missing)}; give a "
                "mesh for it by passing the set it lives on, e.g. fixed={Omega: mesh}."
            )

    # endregion

    def _defaults(self) -> list[Diagnostic]:
        """Make every function without a role FIXED; warn about those without a value."""
        unlisted = sorted(
            (s for s in self.functions if s not in self.roles), key=lambda s: s.name
        )
        for symbol in unlisted:
            self.roles[symbol] = Role.FIXED
        return [
            warning(
                f"{symbol.name} is neither unknown nor given a value; "
                "it stays a symbolic fixed function.",
                symbol,
            )
            for symbol in unlisted
            if symbol not in self.values
        ]

    def _batch_axes(self, mapping: LearnedMapping | None) -> dict:
        """One parameter axis p_<label> per varying function or set, in order of
        label; the inputs of `mapping` share the axis `sample`. Axis names avoid the
        problem's coordinates and each other."""
        taken = {str(axis.name) for axis in self.problem.coordinates()}
        shared = set(mapping.inputs) if mapping is not None else set()
        sample = _fresh_axis("sample", taken) if shared else None
        if sample is not None:
            taken.add(str(sample.name))
        axes: dict = {}
        varying = (k for k, r in self.roles.items() if r is Role.VARYING)
        for key in sorted(varying, key=_axis_label):
            if key in shared:
                axes[key] = sample
            else:
                axes[key] = _fresh_axis(f"p_{_axis_label(key)}", taken)
                taken.add(str(axes[key].name))
        return axes

    def _observed(self, observed: object) -> dict[FunctionSymbol, Observed]:
        """`observed`, checked: a dict from unknowns to `Observed` on sets within
        their inputs. Raises TypeError for wrong types, TaskError otherwise."""
        if observed is None:
            return {}
        if not isinstance(observed, Mapping):
            raise TypeError(
                "`observed` must be a dict from unknown functions to Observed."
            )
        for symbol, data in observed.items():
            self._check_key(symbol, "observed")
            if not isinstance(symbol, FunctionSymbol):
                raise TypeError("`observed` needs functions as keys.")
            if self.roles.get(symbol) is not Role.UNKNOWN:
                raise TaskError(
                    f"`observed`: {symbol.name} is not an unknown; "
                    "only unknowns have samples to learn from."
                )
            if not isinstance(data, Observed):
                raise TypeError(
                    f"`observed` needs Observed values, got {type(data).__name__}."
                )
            if data.on is not None:
                check_lies_within(symbol, data.on)
        return dict(observed)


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


def _numbers(symbol: FunctionSymbol, value: object) -> np.ndarray:
    """A value as a numeric array; a TaskError if it is not numbers."""
    try:
        array = np.asarray(value)
    except ValueError as error:
        raise TaskError(f"The value of {symbol.name} is not an array: {error}") from error
    if not (np.issubdtype(array.dtype, np.number) or array.dtype == bool):
        raise TaskError(
            f"The value of {symbol.name} must be numbers, an expression or a Range, "
            f"got {type(value).__name__}."
        )
    return array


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
    observed: Mapping[FunctionSymbol, Observed] | None = None,
) -> Task:
    """The task of `problem` with the given roles; see `TaskBuilder` and
    `Problem.task`."""
    builder = TaskBuilder(problem)
    builder.add(Role.UNKNOWN, unknown)
    builder.add(Role.FIXED, fixed)
    builder.add(Role.VARYING, varying)
    return builder.build(observed)
