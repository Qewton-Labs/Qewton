"""The data of a function in a task, one class per kind:

    ArrayData       arrays of values, read for their shapes (see `samples.py`) and
                    laid out by batch axes, positions and components (see
                    `layout.py`)
    ExpressionData  an expression in the function's inputs and in other given
                    functions, e.g. sin(pi x_1), 0.1 or a * sin(pi x_1)
    DomainData      one value per instance of a constant function, drawn from a
                    geometry over its output

`Data.of` reads a plain value as data: an array as `ArrayData`, a number or an
expression as `ExpressionData`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

from qewton.config.axes import BatchAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.geometries import Geometry
from qewton.problems.equations.data.instances import Instances
from qewton.problems.equations.data.layout import Layout
from qewton.problems.equations.data.samples import Samples, StackedSamples
from qewton.problems.equations.expressions import FunctionSymbol, as_expr
from qewton.problems.equations.geometry import check_set, coordinates_text, geometry_name


class Data(ABC):
    """What a task is given for one function: its values, or how to compute them.

    Attributes:
        batch (tuple of BatchAxes): The batch axes the data has itself.
        depends_on (tuple of FunctionSymbol): The functions its values are computed
            from; it varies along their batch axes too.
        noisy (bool): Whether the values carry measurement noise.

    Notes:
        Subclasses implement `check` and `__str__`, and override `batch`,
        `depends_on` and `noisy` where they have them. A subclass that reads plain
        values overrides `accepts` and is listed in `plain_kinds`.
    """

    batch: tuple[BatchAxes, ...] = ()
    depends_on: tuple[FunctionSymbol, ...] = ()
    noisy: bool = False

    #: The kinds `of` tries for a plain value, in order.
    plain_kinds: ClassVar[tuple[type[Data], ...]] = ()

    @classmethod
    def of(cls, value: object) -> Data:
        """`value` as data: data itself, or a plain value read by the first of
        `plain_kinds` that accepts it.

        Args:
            value: Data, or a plain value such as an array, a number or an
                expression.

        Returns:
            Data: The data.

        Raises:
            TypeError: For a value no kind accepts.
        """
        if isinstance(value, Data):
            return value
        for kind in cls.plain_kinds:
            if kind.accepts(value):
                return kind(value)  # type: ignore[call-arg]
        raise TypeError(
            f"Cannot use a {type(value).__name__} as data; give ArrayData, "
            "ExpressionData or DomainData."
        )

    @classmethod
    def accepts(cls, value: object) -> bool:
        """Whether a plain value is data of this kind.

        Args:
            value: The value.

        Returns:
            bool: False here; True where a kind reads it.
        """
        del value
        return False

    @abstractmethod
    def check(self, function: FunctionSymbol, instances: Instances) -> Layout | None:
        """Check that this data fits `function`, binding the sizes of arrays to the
        batch axes of the task.

        Args:
            function: The function the data is for.
            instances: The batch axes of the task.

        Returns:
            Layout or None: The layout of array data; None for other kinds.

        Raises:
            ValueError: If the data does not fit the function.
        """

    @abstractmethod
    def __str__(self) -> str:
        """The data in words, e.g. "an array of shape (100, 4, 1) on Omega"."""


def batch_axes(batch: BatchAxes | tuple[BatchAxes, ...]) -> tuple[BatchAxes, ...]:
    """Batch axes as given: one BatchAxes or several.

    Args:
        batch: The batch axes.

    Returns:
        tuple of BatchAxes: The batch axes.

    Raises:
        TypeError: For anything but BatchAxes.
        ValueError: For BatchAxes without dims, or one given twice.
    """
    found = (batch,) if isinstance(batch, BatchAxes) else tuple(batch)
    for axes in found:
        if not isinstance(axes, BatchAxes):
            raise TypeError(f"Expected BatchAxes, got {type(axes).__name__}.")
        if axes.is_empty:
            raise ValueError("A BatchAxes needs a dim: BatchAxes(None) for an open size.")
    if len(set(found)) < len(found):
        raise ValueError("A BatchAxes is given twice.")
    return found


@dataclass(frozen=True, eq=False)
class ArrayData(Data):
    """Arrays of values of a function.

    Without `config`, the data is stored as [*batch, positions in the order of the
    function's inputs, components] (see `layout.py`).

    Args:
        values: The values: Samples, or anything `Samples.of` reads.
        batch: The batch axes, first in stored order: one BatchAxes or a tuple.
        on: The set the values lie on; the discrete geometries of its factors place
            them. None for anywhere in the inputs.
        config: The axes of the stored data in stored order, instead of `batch`.
        noisy: Whether the values carry measurement noise.

    Attributes:
        values (Samples): The values.
        batch (tuple of BatchAxes): The batch axes, from `config` if given.
        on (SetNode or None): The set the values lie on.
        config (DataConfiguration or None): The axes of the stored data.
        noisy (bool): Whether the values carry measurement noise.

    Raises:
        TypeError: For values, batch axes, a set or a configuration of the wrong
            kind.
        ValueError: For `batch` together with `config`, or samples held one per
            entry without a batch axis first.
    """

    values: Any
    batch: BatchAxes | tuple[BatchAxes, ...] = ()
    on: Any = None
    config: DataConfiguration | None = None
    noisy: bool = False

    def __post_init__(self):
        object.__setattr__(self, "values", Samples.of(self.values))
        object.__setattr__(self, "batch", batch_axes(self.batch))
        if self.on is not None:
            check_set(self.on)
        if self.config is not None:
            self._take_config_batch()
        if self.values.per_sample and not self._starts_with_batch():
            raise ValueError(
                f"The data holds {self.values}, one sample per entry, so its first "
                "axis is a batch axis: ArrayData(values, batch=B)."
            )

    def _take_config_batch(self) -> None:
        # The batch axes of the configuration, which replaces `batch`.
        if not isinstance(self.config, DataConfiguration):
            raise TypeError(
                f"Expected a DataConfiguration, got {type(self.config).__name__}."
            )
        if self.batch:
            raise ValueError("Give the batch axes in the configuration only.")
        found = tuple(a for a in self.config.axes if isinstance(a, BatchAxes))
        object.__setattr__(self, "batch", batch_axes(found))

    def _starts_with_batch(self) -> bool:
        if self.config is None:
            return bool(self.batch)
        return bool(self.config.axes) and isinstance(self.config.axes[0], BatchAxes)

    @classmethod
    def accepts(cls, value: object) -> bool:
        return isinstance(value, Samples) or StackedSamples.holds(value)

    def check(self, function: FunctionSymbol, instances: Instances) -> Layout:
        return Layout(
            function,
            self.values.shapes,
            instances,
            batch=() if self.config is not None else self.batch,
            on=self.on,
            config=self.config,
        )

    def __str__(self) -> str:
        where = f" on {self.on}" if self.on is not None else ""
        return f"{self.values}{where}{', noisy' if self.noisy else ''}"


@dataclass(frozen=True, eq=False)
class ExpressionData(Data):
    """Values given by an expression in the function's inputs and in other given
    functions, e.g. sin(pi x_1), 0.1 or a * sin(pi x_1); it varies along the batch
    axes of the functions it uses.

    Args:
        expr: The expression, or a number or nested lists of numbers.

    Attributes:
        expr (Expr): The expression.
        depends_on (tuple of FunctionSymbol): The functions in it.

    Raises:
        TypeError: For a value that is no expression.
    """

    expr: Any

    def __post_init__(self):
        object.__setattr__(self, "expr", as_expr(self.expr))

    @property
    def depends_on(self) -> tuple[FunctionSymbol, ...]:  # type: ignore[override]
        return self.expr.symbols()

    @classmethod
    def accepts(cls, value: object) -> bool:
        try:
            as_expr(value)
        except (TypeError, ValueError):
            return False
        return True

    def check(self, function: FunctionSymbol, instances: Instances) -> None:
        del instances
        if function in self.depends_on:
            raise ValueError(f"The data of {function} is computed from {function}.")
        if self.expr.number is None and self.expr.shape != function.shape:
            raise ValueError(
                f"The data {self.expr} of {function} has shape {self.expr.shape}, "
                f"{function} has shape {function.shape}."
            )
        foreign = self.expr.free_coordinates - function.free_coordinates
        if foreign:
            raise ValueError(
                f"The data {self.expr} of {function} varies in "
                f"{coordinates_text(foreign)}, which {function} does not depend on."
            )

    def __str__(self) -> str:
        return str(self.expr)


@dataclass(frozen=True, eq=False)
class DomainData(Data):
    """One value per instance of a constant function, drawn from a geometry over
    its output, e.g. a coefficient from Interval(mu, 0.1, 1.0); there are as many
    instances as needed.

    Args:
        domain: The geometry, over the Variable of the function.
        batch: The batch axes of the instances: one BatchAxes or a tuple.

    Attributes:
        domain (Geometry): The geometry.
        batch (tuple of BatchAxes): The batch axes.

    Raises:
        TypeError: For a domain that is no geometry, or batch axes of the wrong
            kind.
        ValueError: Without batch axes.
    """

    domain: Geometry
    batch: BatchAxes | tuple[BatchAxes, ...] = ()

    def __post_init__(self):
        if not isinstance(self.domain, Geometry):
            raise TypeError(f"Expected a geometry, got {type(self.domain).__name__}.")
        object.__setattr__(self, "batch", batch_axes(self.batch))
        if not self.batch:
            raise ValueError(
                "Values drawn from a domain differ per instance, so they need batch "
                "axes: DomainData(domain, batch=B)."
            )

    def check(self, function: FunctionSymbol, instances: Instances) -> None:
        if function.inputs is not None:
            raise ValueError(
                f"Values drawn from {geometry_name(self.domain)} are constant, but "
                f"{function} depends on {function.inputs.name}; give ArrayData or "
                "ExpressionData."
            )
        if self.domain.variable != function.variable:
            raise ValueError(
                f"{geometry_name(self.domain)} is a domain of "
                f"{self.domain.variable.name}, not of the output "
                f"{function.variable.name} of {function}; build it over the Variable "
                "of the function."
            )
        for axes in self.batch:
            instances.bound(axes)

    def __str__(self) -> str:
        return f"drawn from {geometry_name(self.domain)}"


Data.plain_kinds = (ArrayData, ExpressionData)
