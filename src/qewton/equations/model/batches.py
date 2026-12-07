"""batches: the batch axes the data of each function varies along, and its instances.

A varying function has one batch axis (`Task.batch_axes`). Varying functions whose
DataConfigurations start with the same `BatchAxes` object share it: their instances
pair up, the i-th of each belonging together. Different objects give separate axes,
and data that depends on several varies along all of them, one entry per combination:

    Ba, Bf, points = BatchAxes(None), BatchAxes(None), GeometryAxes(mesh)
    problem.task(
        varying={
            a: FunctionData(a_samples, config=DataConfiguration(Ba, points)),
            f: FunctionData(f_samples, config=DataConfiguration(Bf, points)),
        },
        unknown={u: FunctionData(u_samples, config=DataConfiguration(Bf, Ba, points))},
    )

Without configurations, each varying function of `problem.task` has an axis of its
own and the inputs of `learn` share one, `sample`. Observations of an unknown vary
along one batch axis per varying function it depends on, which the equations or the
learned mapping tell (`AnalysisContext.inherited_batch_axes`); `BatchMatcher` finds
which of their BatchAxes is which. An instance is one index per batch axis
(`Instances`), and the same index along an axis picks the same instance in the data
of every function along it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

import numpy as np

from qewton.config.variables import Variable
from qewton.equations.expr import FunctionSymbol
from qewton.equations.geometry import Shape
from qewton.equations.geometry import SetNode
from qewton.equations.model.axes import BatchRule

if TYPE_CHECKING:
    from qewton.equations.model.data import FunctionData
    from qewton.equations.model.task import Task

# The name of the batch axis the inputs of a learned mapping share.
SAMPLE_AXIS = "sample"
# The start of the name of the batch axis of other varying functions and sets.
PARAMETER_AXIS_PREFIX = "p_"
# What is added to an axis name until it is not taken.
FRESH_SUFFIX = "_"


@dataclass(frozen=True)
class Instances:
    """Every combination of one index per batch axis in `axes`, of the lengths in
    `lengths`, numbered in row-major order (the last axis fastest). Without axes
    there is one instance."""

    axes: tuple[Variable, ...]
    lengths: tuple[int, ...]

    def __len__(self) -> int:
        return prod(self.lengths)

    def index(self, number: int) -> tuple[int, ...]:
        """The index along each axis of the instance numbered `number`."""
        if not self.lengths:
            return ()
        return tuple(int(i) for i in np.unravel_index(number, self.lengths))

    def draw(self, count: int, seed: int = 0) -> tuple[tuple[int, ...], ...]:
        """Up to `count` instances drawn without replacement, in increasing order;
        every one if there are no more than `count`. Along one axis this draws the
        indices `Samples.indices` draws."""
        total = len(self)
        if count >= total:
            numbers: Sequence[int] = range(total)
        else:
            rng = np.random.default_rng(seed)
            numbers = sorted(int(n) for n in rng.choice(total, count, replace=False))
        return tuple(self.index(n) for n in numbers)

    def project(
        self, index: tuple[int, ...], axes: Sequence[Variable]
    ) -> tuple[int, ...]:
        """The part of the instance `index` along `axes`, in their order."""
        position = dict(zip(self.axes, index))
        return tuple(position[axis] for axis in axes)


class BatchMismatch(ValueError):
    """Data whose batch axes do not fit those of its task."""


class BatchMatcher:
    """Matches the batch axes of the data of a task's functions with its batch axes.

    The data of a varying function varies along its own axis. A BatchAxes of other
    data is the axis of the varying function whose data starts with the same
    object. One axis left over, a BatchAxes no varying function's data has or the
    one batch axis of data without a configuration, is the one axis it can be: the
    one axis the function depends on that no other BatchAxes is, or, if it depends
    on none that are left, the one batch axis of the task no other BatchAxes is.

    `data` is the data of the task's functions, by default `task.data`.
    """

    def __init__(
        self, task: Task, data: Mapping[FunctionSymbol, FunctionData] | None = None
    ) -> None:
        self.task = task
        self.data = dict(task.data if data is None else data)
        self.owned = [
            (batch_axes, task.batch_axes[function])
            for function, found in self.data.items()
            if task.batch_rule(function) is BatchRule.ONE
            for batch_axes in found.batch_axes
        ]

    @property
    def axes(self) -> tuple[Variable, ...]:
        """The batch axes of the task, each once."""
        return tuple(dict.fromkeys(self.task.batch_axes.values()))

    def owners(self, axis: Variable) -> str:
        """The varying functions and sets along `axis`, as text."""
        return ", ".join(
            str(owner) for owner, found in self.task.batch_axes.items() if found == axis
        )

    def stored(self, function: FunctionSymbol) -> int:
        """The number of batch axes the data of `function` is stored with: one per
        BatchAxes its configuration starts with, without one a single axis for
        data per instance."""
        return self.task.batch_rule(function).stored(self.data[function].config)

    def shape(self, function: FunctionSymbol) -> Shape:
        """The lengths of the batch axes of the data of `function`, in stored order;
        () for data that is no array. Raises BatchMismatch for entries of different
        lengths."""
        samples = self.data[function].samples
        if samples is None:
            return ()
        try:
            return samples.batch_shape(self.stored(function))
        except ValueError as problem:
            raise BatchMismatch(f"The data of {function.name}: {problem}") from problem

    def expected(
        self, function: FunctionSymbol, inherited: Sequence[Variable] | None = None
    ) -> tuple[Variable, ...] | None:
        """The batch axes `function` depends on: `inherited`, else for an output of
        a learned mapping those of its inputs; None if not known."""
        if inherited is not None:
            return tuple(inherited)
        mapping = self.task.mapping
        if mapping is not None and function in mapping.outputs:
            return tuple(
                dict.fromkeys(
                    self.task.batch_axes[f]
                    for f in mapping.inputs
                    if f in self.task.batch_axes
                )
            )
        return None

    def axes_of(
        self,
        function: FunctionSymbol,
        inherited: Sequence[Variable] | None = None,
        strict: bool = False,
    ) -> tuple[Variable | None, ...]:
        """The batch axis of each batch axis of the data of `function`, in stored
        order, None where it cannot be told; `inherited` are the axes it depends on
        (see `expected`). Raises BatchMismatch if two are the same axis, and with
        `strict` also if one cannot be told."""
        if self.task.batch_rule(function) is BatchRule.ONE:
            return (self.task.batch_axes[function],)
        found = self._owners_of(function)
        expected = self.expected(function, inherited)
        left = [i for i, axis in enumerate(found) if axis is None]
        candidates = self._candidates(found, expected)
        if len(left) == 1 and len(candidates) == 1:
            found[left[0]] = candidates[0]
        _check_once(function, found)
        if strict and None in found:
            raise BatchMismatch(self._untold(function, found, expected, candidates))
        return tuple(found)

    def _owners_of(self, function: FunctionSymbol) -> list[Variable | None]:
        """The batch axis each stored batch axis of the data of `function` is, by
        its BatchAxes; None where no varying function's data starts with them, and
        for each batch axis of data without a configuration."""
        data = self.data[function]
        if data.config is None:
            return [None] * self.stored(function)
        return [self._owner(batch_axes) for batch_axes in data.batch_axes]

    def lengths(self) -> dict[Variable, int]:
        """The number of instances along each batch axis that some data varies
        along."""
        found: dict[Variable, int] = {}
        for function in self.data:
            for axis, length in self._along(function):
                found.setdefault(axis, length)
        return found

    def check(self, function: FunctionSymbol) -> None:
        """Raise BatchMismatch if the data of `function` has another number of
        instances along a batch axis than other data along it, two of its batch
        axes are the same, or it starts with the BatchAxes of a varying function on
        another batch axis (see `check_shared`)."""
        self.check_shared(function)
        for axis, length in self._along(function, quiet=False):
            others = {
                other.name: found
                for other in self.data
                if other != function
                for along, found in self._along(other)
                if along == axis
            }
            if others and set(others.values()) != {length}:
                each = ", ".join(f"{name}: {n}" for name, n in others.items())
                raise BatchMismatch(
                    f"The instances along {axis.name} pair up, so all data along it "
                    f"needs as many; {function.name} has {length}, others {each}."
                )

    def check_shared(self, function: FunctionSymbol) -> None:
        """Raise BatchMismatch if `function` is varying and its data starts with the
        same BatchAxes as that of another varying function on another batch axis of
        the task: they would vary along one batch axis, but the task gives them
        two."""
        task = self.task
        if task.batch_rule(function) is not BatchRule.ONE or function not in self.data:
            return
        mine = self.data[function].batch_axes
        axis = task.batch_axes[function]
        for batch_axes, other_axis in self.owned:
            if other_axis != axis and any(batch_axes is b for b in mine):
                others = ", ".join(
                    str(owner)
                    for owner, found in task.batch_axes.items()
                    if found == other_axis
                )
                raise BatchMismatch(
                    f"The data of {function.name} and {others} start with the same "
                    "BatchAxes, so they vary along one batch axis, but the task gives "
                    f"them two ({axis.name}, {other_axis.name}); give both when the "
                    "task is built."
                )

    def check_all(self, first: FunctionSymbol | None = None) -> None:
        """`check` the data of every function, that of `first` before the others:
        the BatchAxes of one function's data tell the axes of other data, so data
        that fit before can conflict once more is given."""
        leading = [first] if first is not None else []
        for function in dict.fromkeys([*leading, *self.data]):
            self.check(function)

    def resolve(
        self, function: FunctionSymbol, inherited: Sequence[Variable] | None = None
    ) -> tuple[Variable, ...]:
        """The batch axes of the data of `function` in stored order, checked against
        the axes it depends on, `inherited` (see `expected`). Raises BatchMismatch if
        one cannot be told, one it depends on is missing or has no values, or the
        numbers of instances differ from other data."""
        observed = self.task.batch_rule(function) is not BatchRule.ONE
        expected = self.expected(function, inherited) or ()
        if observed:
            self._check_values(function, expected)
        axes = self.axes_of(function, inherited, strict=True)
        if observed:
            self._check_values(function, axes)  # type: ignore[arg-type]
            missing = [axis for axis in expected if axis not in axes]
            if missing:
                names = ", ".join(str(a.name) for a in missing)
                owners = "; ".join(self.owners(a) for a in missing)
                what = "batch axis" if len(missing) == 1 else "batch axes"
                raise BatchMismatch(
                    f"{function.name} depends on {owners} ({what} {names}), but its "
                    f"observations do not vary along the {what}; give it a "
                    "DataConfiguration that starts with the BatchAxes of their data, "
                    "one per batch axis."
                )
        self.check(function)
        return axes  # type: ignore[return-value]

    def _owner(self, batch_axes: object) -> Variable | None:
        """The batch axis of the varying function whose data starts with
        `batch_axes`."""
        for found, axis in self.owned:
            if found is batch_axes:
                return axis
        return None

    def _candidates(
        self, found: list[Variable | None], expected: tuple[Variable, ...] | None
    ) -> list[Variable]:
        """The axes a batch axis not matched by its BatchAxes can be."""
        taken = {axis for axis in found if axis is not None}
        if expected is not None:
            left = [axis for axis in expected if axis not in taken]
            if left:
                return left
        return [axis for axis in self.axes if axis not in taken]

    def _untold(
        self,
        function: FunctionSymbol,
        found: list[Variable | None],
        expected: tuple[Variable, ...] | None,
        candidates: list[Variable],
    ) -> str:
        """Why the batch axes of the data of `function` cannot be told."""
        name = function.name
        names = ", ".join(str(a.name) for a in candidates) or "none"
        if self.data[function].config is None:
            if expected is not None and len(expected) > 1:
                return (
                    f"{name} depends on {len(expected)} batch axes "
                    f"({', '.join(str(a.name) for a in expected)}), so its observations "
                    "vary along each; give it a DataConfiguration that starts with the "
                    "BatchAxes of the data of the varying functions, one per batch axis."
                )
            return (
                f"The observations of {name} vary along one batch axis, but which of "
                f"the task's it is ({names}) cannot be told; give it a "
                "DataConfiguration that starts with the BatchAxes of the data of the "
                "varying function it depends on."
            )
        count = sum(axis is None for axis in found)
        return (
            f"{count} BatchAxes of the data of {name} are no varying function's, and "
            f"which of the batch axes left ({names}) they are cannot be told; use the "
            "BatchAxes objects of the data of the varying functions."
        )

    def _check_values(self, function: FunctionSymbol, axes: Sequence[Variable]) -> None:
        """Raise BatchMismatch if `function` varies along an axis whose varying
        functions have no values, such as one given by a Range."""
        for axis in dict.fromkeys(axes):
            owners = [
                owner
                for owner, found in self.task.batch_axes.items()
                if found == axis and isinstance(owner, FunctionSymbol)
            ]
            if owners and not any(
                owner in self.data and self.data[owner].samples is not None
                for owner in owners
            ):
                raise BatchMismatch(
                    f"The observations of {function.name} depend on {self.owners(axis)} "
                    f"(batch axis {axis.name}), whose values are not given; give the "
                    "value of each instance as data, so that each observation has its "
                    "own."
                )

    def _along(
        self, function: FunctionSymbol, quiet: bool = True
    ) -> list[tuple[Variable, int]]:
        """The told batch axes of the data of `function` with its number of instances
        along each; with `quiet`, none where the data does not fit."""
        if self.data[function].samples is None:
            return []
        try:
            axes = self.axes_of(function)
            shape = self.shape(function)
        except BatchMismatch:
            if quiet:
                return []
            raise
        return [(axis, n) for axis, n in zip(axes, shape) if axis is not None]


def _check_once(function: FunctionSymbol, found: Sequence[Variable | None]) -> None:
    """Raise BatchMismatch if two batch axes of the data of `function` are the same
    batch axis of the task."""
    matched = [axis for axis in found if axis is not None]
    if len(set(matched)) < len(matched):
        twice = sorted({str(a.name) for a in matched if matched.count(a) > 1})
        raise BatchMismatch(
            f"Two BatchAxes of the data of {function.name} stand for the batch "
            f"axis {', '.join(twice)}; each batch axis appears once."
        )


class BatchAxisAssigner:
    """Gives each varying function or set of a task its batch axis.

    Varying functions whose data starts with the same BatchAxes object share one
    axis. Of the others, the `shared` functions (the inputs of a learned mapping)
    share the axis `sample`, and every other one has its own, p_<label>; a shared
    axis that is not `sample` is named after all of its functions,
    p_<label>_<label>. Axis names avoid those in `taken` (the problem's
    coordinates) and each other.
    """

    # The group of the functions that share the axis `sample`.
    SHARED = object()

    def __init__(self, shared: Iterable[FunctionSymbol], taken: Iterable[str]) -> None:
        self.shared = frozenset(shared)
        self.taken = set(taken)

    def assign(
        self,
        varying: Iterable[FunctionSymbol | SetNode],
        data: Mapping[FunctionSymbol, FunctionData],
    ) -> dict[FunctionSymbol | SetNode, Variable]:
        """The batch axis of each of `varying`, in order of label; `data` holds the
        data given for them."""
        axes: dict[FunctionSymbol | SetNode, Variable] = {}
        for group, keys in self._groups(varying, data).items():
            axis = self._fresh(self._name(group, keys))
            axes.update(dict.fromkeys(keys, axis))
        return dict(sorted(axes.items(), key=lambda item: item[0].label))

    def _groups(
        self,
        varying: Iterable[FunctionSymbol | SetNode],
        data: Mapping[FunctionSymbol, FunctionData],
    ) -> dict[object, list[FunctionSymbol | SetNode]]:
        """The keys that share one batch axis, in order of label, by what they
        share: the BatchAxes their data starts with, `SHARED`, or the key itself."""
        groups: dict[object, list[FunctionSymbol | SetNode]] = {}
        for key in sorted(varying, key=lambda k: k.label):
            found = data.get(key)  # type: ignore[call-overload]
            batch_axes = found.batch_axes if found is not None else ()
            if batch_axes:
                group = batch_axes[0]
            elif key in self.shared:
                group = self.SHARED
            else:
                group = key
            groups.setdefault(group, []).append(key)
        return groups

    def _name(self, group: object, keys: list[FunctionSymbol | SetNode]) -> str:
        """The name of the batch axis the keys of `group` share."""
        if group is self.SHARED or (self.shared and set(keys) == self.shared):
            return SAMPLE_AXIS
        return PARAMETER_AXIS_PREFIX + "_".join(key.label for key in keys)

    def _fresh(self, base: str) -> Variable:
        """A one-dimensional axis named `base`, with `FRESH_SUFFIX` added until the
        name is not taken; the name is taken from then on."""
        name = base
        while name in self.taken:
            name += FRESH_SUFFIX
        self.taken.add(name)
        return Variable(name, dim=1)
