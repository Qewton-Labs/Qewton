"""Data layer: what a task is given for its functions.

- `samples.py`: `Samples`, where the values of array data come from, read for their
  shapes, and one sample at a time on request;
- `layout.py`: `Layout`, which axis of array data holds what, bound to its sizes;
- `instances.py`: `Instances`, the batch axes of a task and their numbers of
  instances;
- `data.py`: the kinds of data, `ArrayData`, `ExpressionData` and `DomainData`.
"""

from qewton.problems.equations.data.data import (
    ArrayData,
    Data,
    DomainData,
    ExpressionData,
    batch_axes,
)
from qewton.problems.equations.data.instances import Instances
from qewton.problems.equations.data.layout import Layout
from qewton.problems.equations.data.samples import (
    FileSamples,
    LazySamples,
    ListSamples,
    Samples,
    SequenceSamples,
    StackedSamples,
)

__all__ = [
    "ArrayData",
    "Data",
    "DomainData",
    "ExpressionData",
    "FileSamples",
    "Instances",
    "LazySamples",
    "Layout",
    "ListSamples",
    "Samples",
    "SequenceSamples",
    "StackedSamples",
    "batch_axes",
]
