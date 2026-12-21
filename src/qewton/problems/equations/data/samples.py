"""`Samples`: where the values of array data come from, read for their shapes, and
one sample at a time on request (`sample`).

`Samples.of(values)` makes the kind that fits:

    StackedSamples   one array: anything with a `shape` (a numpy array, a torch or
                     jax tensor, a memory map, an h5py or zarr dataset), or numbers
                     in nested lists
    ListSamples      a list of arrays, one per sample; their shapes may differ, e.g.
                     with a mesh of its own per sample
    LazySamples      a sequence giving one array per index, read on access, e.g. a
                     torch Dataset of tensors
    FileSamples      one file per sample, loaded on access (`Samples.from_files`)

The entries of a list, sequence or folder of files are the samples: their index is
the first batch axis of the data.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from numbers import Number
from pathlib import Path
from typing import Any, ClassVar

from qewton.config.variables import nested_numbers
from qewton.geometries import Geometry
from qewton.problems.equations.expressions import Expr

# A sequence read on access is probed at this many samples, spread over all.
PROBE = 16

Shape = tuple[int, ...]


class Samples(ABC):
    """The values of the array data of a function, as given.

    Attributes:
        shapes (frozenset of tuple of int): The distinct shapes of the data. For a
            source of one array per sample: the number of samples, followed by the
            shape of a sample.
        complete (bool): Whether `shapes` covers every sample, not only those
            probed.
        in_memory (bool): Whether the values are held, not read on access.

    Notes:
        Subclasses implement `shapes`, `sample` and `__str__`. `per_sample` says
        whether the source holds one array per sample.
    """

    per_sample: ClassVar[bool] = False
    in_memory: ClassVar[bool] = True

    @property
    @abstractmethod
    def shapes(self) -> frozenset[Shape]: ...

    @property
    def complete(self) -> bool:
        return True

    @abstractmethod
    def sample(self, index: tuple) -> Any:
        """The values at `index`, read from the source.

        Args:
            index: A position or slice per stored axis, from the first; a position
                first for a source of one array per sample.

        Returns:
            The values, an array of the source's kind.
        """

    @abstractmethod
    def __str__(self) -> str:
        """The source in words, e.g. "an array of shape (100, 4, 1)"."""

    @classmethod
    def of(cls, values: object) -> Samples:
        """The samples in `values`; see the module docstring for what they may be.

        Args:
            values: The values of the data.

        Returns:
            Samples: The kind that holds them.

        Raises:
            TypeError: For values that are none of the kinds, such as a path, a dict
                or an expression.
            ValueError: For a single number or an empty list.
        """
        if isinstance(values, Samples):
            return values
        _refuse(values)
        if _shape_of(values) is not None:
            return StackedSamples(values)
        if isinstance(values, (list, tuple)):
            return ListSamples.of_items(values)
        if hasattr(values, "__len__") and hasattr(values, "__getitem__"):
            return LazySamples(values)
        raise TypeError(
            f"Cannot read samples from a {type(values).__name__}. Give an array, a "
            "list of arrays, a sequence giving one array per index, or "
            "Samples.from_files(paths, load)."
        )

    @classmethod
    def from_files(
        cls, paths: Sequence[str | Path], load: Callable[[Path], Any]
    ) -> FileSamples:
        """One sample per file, loaded on access.

        Args:
            paths: The files, one per sample.
            load: Loads one file as an array, e.g. `numpy.load`.

        Returns:
            FileSamples: The samples.

        Raises:
            ValueError: Without paths.
        """
        return FileSamples(tuple(Path(path) for path in paths), load)


@dataclass(frozen=True, eq=False)
class StackedSamples(Samples):
    """One array of all values.

    Args:
        source: Anything with a `shape`, or numbers in nested lists.

    Attributes:
        source: The values as given.

    Raises:
        TypeError: For nested lists of anything but numbers.
        ValueError: For ragged nested lists.
    """

    source: Any

    def __post_init__(self):
        _ = self.shapes

    @classmethod
    def holds(cls, value: object) -> bool:
        """Whether `value` is an array of at least one axis: anything with a shape
        but an expression or a geometry.

        Args:
            value: The value.

        Returns:
            bool: True for an array.
        """
        return bool(_shape_of(value))

    @cached_property
    def shapes(self) -> frozenset[Shape]:
        shape = _shape_of(self.source)
        if shape is None:
            shape = nested_numbers(self.source)[1]
        return frozenset({shape})

    def sample(self, index: tuple) -> Any:
        return _indexed(self.source, index)

    def __str__(self) -> str:
        (shape,) = self.shapes
        return f"an array of shape {shape}"


class SequenceSamples(Samples):
    """Samples held one array per entry of a sequence.

    Attributes:
        count (int): The number of samples.

    Notes:
        Subclasses implement `count`, `entry`, `sample_shapes` and `noun`, the word
        for one entry in text.
    """

    per_sample: ClassVar[bool] = True
    noun: ClassVar[str] = "arrays"

    @property
    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def entry(self, index: int) -> Any:
        """Sample `index`, read from the source.

        Args:
            index: The index of the sample.

        Returns:
            The array of the sample.
        """

    def sample(self, index: tuple) -> Any:
        first, *rest = index
        return _indexed(self.entry(first), tuple(rest))

    @abstractmethod
    def sample_shapes(self) -> frozenset[Shape]:
        """The distinct shapes of one sample.

        Returns:
            frozenset of tuple of int: The shapes.
        """

    @cached_property
    def shapes(self) -> frozenset[Shape]:
        return frozenset((self.count, *shape) for shape in self.sample_shapes())

    def __str__(self) -> str:
        shapes = self.sample_shapes()
        if len(shapes) > 1:
            return f"{self.count} {self.noun} of {len(shapes)} shapes"
        (shape,) = shapes
        return f"{self.count} {self.noun} of shape {shape}"


@dataclass(frozen=True, eq=False)
class ListSamples(SequenceSamples):
    """A list of arrays in memory, one per sample; their shapes may differ.

    Args:
        source: The arrays.

    Attributes:
        source (tuple): The arrays.

    Raises:
        ValueError: Without arrays.
        TypeError: For an entry without a `shape`.
    """

    source: tuple

    def __post_init__(self):
        object.__setattr__(self, "source", tuple(self.source))
        if not self.source:
            raise ValueError("No samples given.")
        for index, entry in enumerate(self.source):
            _sample_shape(entry, index)

    @classmethod
    def of_items(cls, items: Sequence) -> Samples:
        """The samples in a list: arrays, one per sample, or numbers forming one
        array (then `StackedSamples`).

        Args:
            items: The entries of the list.

        Returns:
            Samples: The samples.

        Raises:
            ValueError: For an empty list.
            TypeError: For entries that are neither.
        """
        if not items:
            raise ValueError("No samples given.")
        if all(_shape_of(item) is not None for item in items):
            return cls(tuple(items))
        try:
            nested_numbers(items)
        except (TypeError, ValueError) as error:
            raise TypeError(
                "A list of samples holds arrays, or numbers forming one array; got "
                "neither."
            ) from error
        return StackedSamples(items)

    @property
    def count(self) -> int:
        return len(self.source)

    def entry(self, index: int) -> Any:
        return self.source[index]

    def sample_shapes(self) -> frozenset[Shape]:
        return frozenset(_sample_shape(entry, i) for i, entry in enumerate(self.source))


@dataclass(frozen=True, eq=False)
class LazySamples(SequenceSamples):
    """A sequence that reads each sample on access; its shapes are read from up to
    `PROBE` samples spread over all.

    Args:
        source: Anything with `len()` and `[i]` giving an array.

    Attributes:
        source: The sequence.

    Raises:
        ValueError: For an empty sequence.
    """

    in_memory: ClassVar[bool] = False

    source: Any

    def __post_init__(self):
        if self.count == 0:
            raise ValueError("No samples given.")

    @property
    def count(self) -> int:
        return len(self.source)

    def entry(self, index: int) -> Any:
        return self.source[index]

    @cached_property
    def probed(self) -> tuple[int, ...]:
        """The indices of the samples read for the shapes."""
        count = min(self.count, PROBE)
        if count == 1:
            return (0,)
        return tuple(
            sorted({round(i * (self.count - 1) / (count - 1)) for i in range(count)})
        )

    @property
    def complete(self) -> bool:
        return len(self.probed) == self.count

    def sample_shapes(self) -> frozenset[Shape]:
        return frozenset(_sample_shape(self.entry(i), i) for i in self.probed)


@dataclass(frozen=True, eq=False)
class FileSamples(LazySamples):
    """One file per sample, loaded on access.

    Args:
        source: The paths of the files.
        load: Loads one file as an array.

    Attributes:
        source (tuple of Path): The paths.
        load (Callable): The loader.
    """

    noun: ClassVar[str] = "files"

    load: Callable[[Path], Any]

    def entry(self, index: int) -> Any:
        return self.load(self.source[index])


def _indexed(value: Any, index: tuple) -> Any:
    # The entries of an array, or of numbers in nested lists, at a position or slice
    # per axis.
    if _shape_of(value) is not None or not index:
        return value[index] if index else value
    first, *rest = index
    if isinstance(first, slice):
        return [_indexed(part, tuple(rest)) for part in value[first]]
    return _indexed(value[first], tuple(rest))


def _shape_of(value: object) -> Shape | None:
    # The shape of an array of any framework; None for anything without one.
    if isinstance(value, (Expr, Geometry)):
        return None
    shape = getattr(value, "shape", None)
    if not isinstance(shape, tuple):
        return None
    return tuple(int(size) for size in shape)


def _sample_shape(entry: object, index: int) -> Shape:
    # The shape of one sample of a sequence.
    shape = _shape_of(entry)
    if shape is None:
        raise TypeError(
            f"Sample {index} is a {type(entry).__name__}, not an array. A sequence of "
            "samples gives one array per index; a dataset giving pairs such as "
            "(input, output) is passed as one sequence per function."
        )
    return shape


def _refuse(values: object) -> None:
    # Values that look like samples but would be read wrongly.
    if isinstance(values, (Number, Expr)) or _shape_of(values) == ():
        raise ValueError(
            "Array data needs arrays; a single value or an expression is "
            "ExpressionData."
        )
    if isinstance(values, Geometry):
        raise TypeError(
            "A geometry gives values drawn from it per instance: DomainData(geometry, "
            "batch=B)."
        )
    if isinstance(values, (str, bytes, Path)):
        raise TypeError(
            "Samples are values, not a path; use Samples.from_files(paths, load)."
        )
    if isinstance(values, dict):
        raise TypeError("Samples cannot be a dict; give the data of every function.")
