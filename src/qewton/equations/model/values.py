"""values: the kinds of value the data of a function can hold.

`FunctionData.value` is one of

    NoValue          None: the values come later
    RangeValue       a `Range` of a varying scalar
    ExpressionValue  an expression in the function's inputs
    SamplesValue     `Samples`, as a task stores arrays
    PlainValue       anything else: a number or an array, which a task reads as
                     `Samples`

Each kind says how its value reads in text, whether a DataConfiguration can
describe it, and how a task checks it against the function and its role
(`checked`). `DataValue.of` finds the kind of a value; a kind is added by
subclassing `DataValue`.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

from qewton.config.registry import Registered
from qewton.config.variables import Variable
from qewton.equations.expr import Expr, FunctionSymbol
from qewton.equations.geometry import coordinates_text
from qewton.equations.model.axes import UnreadableShape
from qewton.equations.model.ranges import Range
from qewton.equations.model.readers import SampleReader
from qewton.equations.model.roles import Role, TaskError
from qewton.equations.model.samples import Samples

if TYPE_CHECKING:
    from qewton.equations.model.checks import DataChecker
    from qewton.equations.model.data import FunctionData
    from qewton.equations.model.layout import SampleLayout
    from qewton.equations.model.task import Task


class DataValue(Registered):
    """A kind of value of `FunctionData`; see the module docstring."""

    registry: ClassVar[dict[str, type[DataValue]]] = {}
    #: Whether a DataConfiguration can say which axis of the value holds what.
    configurable: ClassVar[bool] = False

    @classmethod
    def of(cls, value: object) -> type[DataValue]:
        """The kind of `value`: the registered kind that holds it, else
        `PlainValue`."""
        found = (kind for kind in cls.registry.values() if kind.holds(value))
        return next(found, PlainValue)

    @classmethod
    @abstractmethod
    def holds(cls, value: object) -> bool:
        """Whether `value` is of this kind."""

    @classmethod
    @abstractmethod
    def describe(cls, value: object) -> str:
        """The value, as text."""

    @classmethod
    def checked(  # pylint: disable=unused-argument
        cls,
        function: FunctionSymbol,
        data: FunctionData,
        checker: DataChecker,
        task: Task,
    ) -> FunctionData:
        """`data` of `function`, holding a value of this kind, checked against its
        role in `task`, in the form the task keeps. Raises TaskError if it does not
        fit."""
        return data


class NoValue(DataValue):
    """No value: only where the values will lie is known."""

    @classmethod
    def holds(cls, value: object) -> bool:
        return value is None

    @classmethod
    def describe(cls, value: object) -> str:
        return "values to come"


class RangeValue(DataValue):
    """A `Range` each instance takes one number from; it fits a varying scalar."""

    @classmethod
    def holds(cls, value: object) -> bool:
        return isinstance(value, Range)

    @classmethod
    def describe(cls, value: object) -> str:
        return f"range {value}"

    @classmethod
    def checked(
        cls,
        function: FunctionSymbol,
        data: FunctionData,
        checker: DataChecker,
        task: Task,
    ) -> FunctionData:
        role = task.roles[function]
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
        return data


class ExpressionValue(DataValue):
    """An expression, which may only use the function's own inputs."""

    @classmethod
    def holds(cls, value: object) -> bool:
        return isinstance(value, Expr)

    @classmethod
    def describe(cls, value: object) -> str:
        return f"expression {value}"

    @classmethod
    def checked(
        cls,
        function: FunctionSymbol,
        data: FunctionData,
        checker: DataChecker,
        task: Task,
    ) -> FunctionData:
        extra = data.value.free_coordinates - function.free_coordinates  # type: ignore[attr-defined]
        if extra:
            raise TaskError(
                f"The value of {function.name} depends on {coordinates_text(extra)}, "
                "which is not among its inputs."
            )
        return data


class SamplesValue(DataValue):
    """Samples, read sample by sample (see `SampleReader`), with the axes the
    DataConfiguration of the data gives, if it has one. For a fixed or varying
    function outside a learned mapping, samples over its inputs also need a
    discrete geometry for each of them (time excepted): of the set it lives on
    (fixed={Omega: mesh}), of the set the data lies on, or in the configuration.
    Their lengths are not checked against the geometry of a set."""

    configurable = True

    @classmethod
    def holds(cls, value: object) -> bool:
        return isinstance(value, Samples)

    @classmethod
    def describe(cls, value: object) -> str:
        samples: Samples = value  # type: ignore[assignment]
        if len(samples) == 1 and samples.complete:
            (shape,) = samples.shapes
            return f"an array of shape {shape}" if shape else "a value"
        return str(samples)

    @classmethod
    def checked(
        cls,
        function: FunctionSymbol,
        data: FunctionData,
        checker: DataChecker,
        task: Task,
    ) -> FunctionData:
        samples: Samples = data.value  # type: ignore[assignment]
        if not task.batch_rule(function).stored(data.config) and len(samples) != 1:
            raise TaskError(
                f"{function.name} takes one value, got {len(samples)} samples."
            )
        layout = cls._layout(function, data, checker, task)
        if layout is not None:
            cls._check_placed(function, data, layout, checker, task)
        return data

    @staticmethod
    def _layout(
        function: FunctionSymbol, data: FunctionData, checker: DataChecker, task: Task
    ) -> SampleLayout | None:
        """The layout of the samples of `data`; None if the output shape of the
        function is not known (the analysis reports that). Raises TaskError if they
        do not read."""
        output = checker.output_shape(function)
        if output is None:
            return None
        try:
            reader = SampleReader.of(
                function,
                output,
                data.on,
                task,
                data.config,
                task.batch_rule(function),
            )
            return reader.layout(data.value)  # type: ignore[arg-type]
        except UnreadableShape as problem:
            raise TaskError(str(problem)) from problem

    @staticmethod
    def _check_placed(
        function: FunctionSymbol,
        data: FunctionData,
        layout: SampleLayout,
        checker: DataChecker,
        task: Task,
    ) -> None:
        """Raise TaskError if samples over coordinates of a fixed or varying function
        lack a discrete geometry along one of them."""
        if task.roles[function] is Role.UNKNOWN or not layout.field:
            return  # observations need no geometry; one value per sample needs none
        if task.mapping is not None and function in task.mapping.functions:
            return  # learning data may sit at unknown points; the analysis says so
        needed: set[Variable] = {axis.quantity for axis in function.free_coordinates}
        if checker.problem.time is not None:
            needed.discard(checker.problem.time.quantity)
        needed -= layout.reading.placed_coordinates
        missing = needed - checker.placed(task, data.on)
        if missing:
            raise TaskError(
                f"The value of {function.name} is an array over "
                f"{coordinates_text(missing)}; give a mesh for it by passing the set "
                "it lives on, e.g. fixed={Omega: mesh}, or a discrete geometry in its "
                "DataConfiguration."
            )


class PlainValue(DataValue, register=False):
    """A number or an array, not yet read: a task reads it as `Samples`, one per
    instance along its first axis for data per instance, else a single one."""

    configurable = True

    @classmethod
    def holds(cls, value: object) -> bool:
        return True

    @classmethod
    def describe(cls, value: object) -> str:
        return f"value {value}"

    @classmethod
    def checked(
        cls,
        function: FunctionSymbol,
        data: FunctionData,
        checker: DataChecker,
        task: Task,
    ) -> FunctionData:
        batched = task.batch_rule(function).stored(data.config) > 0
        try:
            samples = Samples.of(data.value if batched else [data.value])
        except ValueError as problem:
            raise TaskError(
                f"The value of {function.name} needs one value per instance along "
                f"its first axis: {problem}"
            ) from problem
        except TypeError as problem:
            raise TaskError(
                f"The value of {function.name} cannot be read: {problem}"
            ) from problem
        return SamplesValue.checked(function, replace(data, value=samples), checker, task)
