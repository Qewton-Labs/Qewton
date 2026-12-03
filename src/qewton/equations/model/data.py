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
"""

from __future__ import annotations

from dataclasses import dataclass

from qewton.equations.expr.base import Expr
from qewton.equations.geometry.sets import SetNode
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
    points they sit. `noisy` says whether they carry measurement noise.
    """

    value: object = None
    on: SetNode | None = None
    noisy: bool = False

    def __post_init__(self):
        if self.on is not None and not isinstance(self.on, SetNode):
            raise TypeError(f"`on` must be a set, got {type(self.on).__name__}.")
        if not isinstance(self.noisy, bool):
            raise TypeError(f"`noisy` must be True or False, got {self.noisy!r}.")

    @classmethod
    def of(cls, value: object) -> FunctionData:
        """`value` if it is FunctionData, else FunctionData holding it."""
        return value if isinstance(value, FunctionData) else cls(value)

    @property
    def given(self) -> bool:
        """Whether values are given, not only where they will lie."""
        return self.value is not None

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
        if self.noisy:
            parts.append("noisy")
        return ", ".join(parts)
