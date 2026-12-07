"""FunctionData: what is known of the values of one function in a task.

The same record serves every role; the role says what it means:

    fixed      one value of the function
    varying    one value per instance of the batch (along the first axis)
    unknown    observed values to learn from: per instance if anything varies,
               otherwise one observation

    problem.task(
        unknown={u: FunctionData(u_samples, on=Gamma, noisy=True)},
        fixed={f: 1.0},                         # plain values are wrapped
        varying={nu: Range(0.1, 1.0)},
    )
    task.set_data(u, FunctionData(more_samples, on=Gamma))   # later

An array whose axes are not in the order of the function's inputs, components last,
says which axis holds what by a `DataConfiguration` (see `model/axes.py`):

    FunctionData(u_samples, config=DataConfiguration(
        BatchAxes(None), GeometryAxes(times), GeometryAxes(mesh), FeatureAxes(shape=(1,))
    ))
"""

from __future__ import annotations

from dataclasses import dataclass

from qewton.config.data_configurations.base import DataConfiguration
from qewton.equations.expr.base import Expr
from qewton.equations.geometry.sets import SetNode
from qewton.equations.model.axes import SampleAxes
from qewton.equations.model.ranges import Range
from qewton.equations.model.samples import Samples


@dataclass(frozen=True)
class FunctionData:
    """The values given for one function, where they lie and whether they are noisy.

    `value` is a number or an array (a tensor of any backend, a list of tensors, or
    a sequence that loads lazily, see `Samples.of`), an expression in the function's
    inputs, a `Range` of a varying scalar, or None if the values come later. A task
    stores arrays as `Samples`. `on` is the set the values lie on, None for
    everywhere the function lives; a set with a discrete geometry also says at which
    points they sit. `noisy` says whether they carry measurement noise. `config`
    says which axis of an array holds what, and its geometries where the values sit
    (see `model/axes.py`); None reads the axes in the order of the function's inputs.
    """

    value: object = None
    on: SetNode | None = None
    noisy: bool = False
    config: DataConfiguration | None = None

    def __post_init__(self):
        if self.on is not None and not isinstance(self.on, SetNode):
            raise TypeError(f"`on` must be a set, got {type(self.on).__name__}.")
        if not isinstance(self.noisy, bool):
            raise TypeError(f"`noisy` must be True or False, got {self.noisy!r}.")
        if self.config is not None and not isinstance(self.config, DataConfiguration):
            raise TypeError(
                f"`config` must be a DataConfiguration, got {type(self.config).__name__}."
            )

    @classmethod
    def of(cls, value: object) -> FunctionData:
        """`value` if it is FunctionData, else FunctionData holding it."""
        return value if isinstance(value, FunctionData) else cls(value)

    @property
    def given(self) -> bool:
        """Whether values are given, not only where they will lie."""
        return self.value is not None

    @property
    def batch_tokens(self) -> tuple[object, ...]:
        """The BatchAxes its configuration starts with, one per batch axis its data
        varies along; the same object in the data of several functions is the same
        batch axis (see `model/batches.py`). () without a configuration."""
        return SampleAxes.batch_axes_of(self.config)

    @property
    def samples(self) -> Samples | None:
        """The values as `Samples`, if they are an array."""
        return self.value if isinstance(self.value, Samples) else None

    def __str__(self) -> str:
        samples = self.samples
        if samples is not None and len(samples) == 1 and samples.complete:
            (shape,) = samples.shapes
            parts = [f"an array of shape {shape}" if shape else "a value"]
        elif samples is not None:
            parts = [str(samples)]
        elif isinstance(self.value, Range):
            parts = [f"range {self.value}"]
        elif isinstance(self.value, Expr):
            parts = [f"expression {self.value}"]
        elif self.value is None:
            parts = ["values to come"]
        else:
            parts = [f"value {self.value}"]
        if self.on is not None:
            parts.append(f"on {self.on}")
        if self.config is not None:
            parts.append(f"axes ({', '.join(SampleAxes.labels_of(self.config))})")
        if self.noisy:
            parts.append("noisy")
        return ", ".join(parts)
