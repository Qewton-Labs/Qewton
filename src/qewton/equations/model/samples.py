"""Samples: the data of a function, read one sample at a time through its backend.

The analysis never needs all of the data. It reads what the data looks like (how
many samples, the shape of each, how much memory) and, for diagnostics, a bounded
subsample. `Samples` is the one place that reads data, so the analysis never depends
on where the data comes from. Each source of data is a kind of Samples:

    StackedSamples   a tensor of a backend (see `resolve_backend`), with one sample
                     per entry of its first axis: a numpy array, a torch tensor, a
                     memory map, or a list of numbers forming one array
    ListSamples      a list of tensors, one per sample; their shapes may differ
                     (a different mesh per sample)
    LazySamples      a sequence that loads lazily, anything with len() and [i]
                     giving a tensor: np.load(..., mmap_mode="r") per sample, an
                     h5py or zarr dataset, a torch Dataset of tensors
    FileSamples      one file per sample, loaded by the backend
                     (`Samples.from_files(paths)`)

`Samples.of(data)` makes the kind that fits. Sample i is the i-th entry of every
function's samples. Data stacked in one array for several functions is passed as one
view per function, e.g. data[:, :, 0] and data[:, :, 1], which copies nothing. File
formats, folder layouts and tables are not read here: a loader turns them into one
of the above (`df.to_numpy()` for a pandas frame).
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from numbers import Number
from pathlib import Path
from typing import Any

import numpy as np

from qewton.backends import ComputingBackend, common_backend, resolve_backend
from qewton.config.dtypes import Float64
from qewton.equations.geometry import Shape

# A sequence that has to be read to know its shapes is probed at this many samples.
PROBE = 16


@dataclass(frozen=True, eq=False)
class Samples(ABC):
    """The samples of one function, with the backend that reads them.

    `source` is the data as given. `backend` is the computing backend of the data,
    found from its type unless given; it measures the data and loads files. Each
    sample is converted to numpy by the backend of its own type, since a lazy
    dataset may give numpy arrays whatever it declares. `in_memory` says whether the
    data is held in memory, as opposed to read from storage on access (a memory
    map, an h5py dataset, files).

    Build one with `Samples.of(data)`; `learn` does that for every dict value.
    """

    source: Any
    backend: type[ComputingBackend]

    @classmethod
    def of(cls, data: object, backend: type[ComputingBackend] | None = None) -> Samples:
        """The samples in `data`; see the module docstring for what it may be.

        Raises TypeError for data that is not one of these, and ValueError for a
        single value or data without samples.
        """
        if isinstance(data, Samples):
            return data
        _refuse(data)
        found = _backend_of(data)
        if found is not None:
            return StackedSamples.checked(data, backend or found)
        if isinstance(data, (list, tuple)):
            return ListSamples.from_items(list(data), backend)
        if hasattr(data, "__len__") and hasattr(data, "__getitem__"):
            if backend is None:
                if len(data) == 0:  # type: ignore[arg-type]
                    raise ValueError("No samples given.")
                backend = _sample_backend(data[0], 0)  # type: ignore[index]
            return LazySamples.checked(data, backend)
        raise TypeError(
            f"Cannot read samples from {type(data).__name__}. Pass a tensor with one "
            "sample per entry of its first axis, a list of tensors, a sequence "
            "giving one tensor per index, or Samples.from_files(paths)."
        )

    @classmethod
    def from_files(
        cls,
        paths: Sequence[str | Path],
        backend: type[ComputingBackend] | None = None,
        load: Callable[[Path], Any] | None = None,
    ) -> FileSamples:
        """One sample per file, read when needed with `load`, by default the
        `load_data` of `backend` (numpy unless given: .npy for numpy, .pt for
        torch)."""
        backend = backend or common_backend()
        return FileSamples.checked(
            tuple(Path(p) for p in paths), backend, load or backend.load_data
        )

    @classmethod
    def checked(cls, source: Any, backend: type[ComputingBackend], *args) -> Samples:
        """Samples of this kind holding `source`; `args` are the further fields of
        the kind. Raises ValueError without samples and TypeError for samples that
        are no numbers."""
        samples = cls(source, backend, *args)
        if len(samples) == 0:
            raise ValueError("No samples given.")
        sample = samples.numpy(0)
        if not (np.issubdtype(sample.dtype, np.number) or sample.dtype == bool):
            raise TypeError(f"Samples must be numbers, got dtype {sample.dtype}.")
        return samples

    @property
    @abstractmethod
    def in_memory(self) -> bool:
        """Whether the data is held in memory, not read from storage on access."""

    @property
    def nbytes_exact(self) -> bool:
        """Whether `nbytes` is the size itself, not an estimate or unknown."""
        return False

    @abstractmethod
    def known_shapes(self) -> tuple[Shape, ...] | None:
        """The shape of every sample, if known without reading samples."""

    @abstractmethod
    def measured_nbytes(self) -> int | None:
        """The size of the data in bytes as the backend measures it without reading
        it; None if it has to be estimated."""

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> Any:
        """Sample `index`, as a tensor of the backend."""
        return self.source[index]

    def numpy(self, index: int) -> np.ndarray:
        """Sample `index` as a numpy array, converted by the backend of the sample
        (a lazy dataset may give numpy arrays whatever the declared backend)."""
        sample = self[index]
        return np.asarray(_sample_backend(sample, index).to_numpy(sample))

    # What the data looks like, read without loading all of it.

    @cached_property
    def probed(self) -> tuple[int, ...]:
        """The samples read to find the shapes: none if the shapes are known
        without reading, else up to `PROBE` spread over all of them."""
        if self.known_shapes() is not None:
            return ()
        count = len(self)
        spread = np.linspace(0, count - 1, min(count, PROBE)).astype(int)
        return tuple(int(i) for i in np.unique(spread))

    @cached_property
    def probe(self) -> dict[int, np.ndarray]:
        """The probed samples, each read once."""
        return {i: self.numpy(i) for i in self.probed}

    @cached_property
    def shapes(self) -> frozenset[Shape]:
        """The distinct shapes of one sample: of all of them, or of the `probed`."""
        known = self.known_shapes()
        if known is not None:
            return frozenset(known)
        return frozenset(sample.shape for sample in self.probe.values())

    @property
    def complete(self) -> bool:
        """Whether `shapes` covers every sample, not only the probed ones."""
        return not self.probed or len(self.probed) == len(self)

    @cached_property
    def nbytes(self) -> int | None:
        """The size of the data in bytes; estimated from the probed samples when the
        data is not read whole, None if the backend cannot tell."""
        try:
            measured = self.measured_nbytes()
        except NotImplementedError:
            return None
        if measured is not None:
            return measured
        read = list(self.probe.values()) or [self.numpy(0)]
        return round(sum(s.nbytes for s in read) / len(read) * len(self))

    def batch_shape(self, stored: int) -> Shape:
        """The lengths of the first `stored` axes of the data, its batch axes: the
        number of entries, then the lengths each entry starts with. Raises
        ValueError if the entries start with different lengths."""
        if stored == 0:
            return ()
        leading = {shape[: stored - 1] for shape in self.shapes}
        if any(len(lengths) < stored - 1 for lengths in leading):
            raise ValueError(
                f"An entry of the samples has fewer than the {stored - 1} batch axes "
                "it should start with."
            )
        if len(leading) > 1:
            each = ", ".join(str(lengths) for lengths in sorted(leading))
            raise ValueError(
                f"The entries of the samples start with different batch lengths: {each}."
            )
        return (len(self), *(leading.pop() if leading else ()))

    def indices(self, count: int, seed: int = 0) -> tuple[int, ...]:
        """Up to `count` sample indices drawn without replacement, in increasing
        order; every index if there are no more than `count` samples. Samples of the
        same length give the same indices for the same seed."""
        if count >= len(self):
            return tuple(range(len(self)))
        rng = np.random.default_rng(seed)
        return tuple(int(i) for i in sorted(rng.choice(len(self), count, replace=False)))

    def subsample(self, count: int, seed: int = 0) -> tuple[tuple[int, ...], list]:
        """Up to `count` samples drawn without replacement (see `indices`), as numpy
        arrays, with their indices."""
        indices = self.indices(count, seed)
        return indices, [self.numpy(i) for i in indices]

    def tensor(
        self,
        index: int | tuple[int, ...],
        backend: type[ComputingBackend],
        dtype: Any = Float64,
    ) -> Any:
        """Sample `index` as a tensor of `backend` with `dtype`: cast where it is if
        it is a tensor of that backend already, else converted through numpy. A
        tuple indexes the entry first and then its leading axes, for data with
        several batch axes (see `batch_shape`)."""
        first, rest = (
            (index[0], tuple(index[1:])) if isinstance(index, tuple) else (index, ())
        )
        sample = self[first]
        found = _sample_backend(sample, first)
        if found is backend and not _is_number(sample):
            tensor = backend.cast_dtype(sample, dtype)
        else:
            tensor = backend.build_tensor(np.asarray(found.to_numpy(sample)), dtype)
        return tensor[rest] if rest else tensor

    def __str__(self) -> str:
        shapes = sorted(self.shapes)
        if len(shapes) > 1:
            shape = f"{len(shapes)} shapes"
        else:
            shape = f"shape {shapes[0]}" if shapes[0] else "one value"
        where = "in memory" if self.in_memory else "read on access"
        return f"{len(self)} samples of {shape}, {where}"


@dataclass(frozen=True, eq=False)
class StackedSamples(Samples):
    """One tensor holding every sample along its first axis; in memory unless its
    backend reads it from storage (a memory map)."""

    @classmethod
    def checked(cls, source: Any, backend: type[ComputingBackend], *args) -> Samples:
        if len(source.shape) == 0:
            raise ValueError(
                "Samples need one entry per sample along the first axis; got a "
                "single value."
            )
        return super().checked(source, backend, *args)

    @property
    def in_memory(self) -> bool:
        return self.backend.held_in_memory(self.source)

    @property
    def nbytes_exact(self) -> bool:
        return self.nbytes is not None

    def known_shapes(self) -> tuple[Shape, ...]:
        return (tuple(int(n) for n in self.source.shape[1:]),)

    def measured_nbytes(self) -> int:
        return int(self.backend.memory_consumption(self.source))


@dataclass(frozen=True, eq=False)
class ListSamples(Samples):
    """A list of tensors in memory, one per sample; their shapes may differ."""

    @classmethod
    def from_items(cls, items: list, backend: type[ComputingBackend] | None) -> Samples:
        """The samples in a list: tensors of one backend, or numbers that form one
        array (then `StackedSamples`)."""
        if not items:
            raise ValueError("No samples given.")
        backends = {_backend_of(item) for item in items}
        if None in backends:
            ragged = TypeError(
                "A list of samples must hold tensors, or numbers forming one "
                "array; nested lists of different lengths are neither."
            )
            try:
                array = np.asarray(items)
            except ValueError as error:
                raise ragged from error
            if array.dtype == object:
                raise ragged
            return StackedSamples.checked(array, backend or common_backend())
        if len(backends) > 1:
            names = ", ".join(sorted(b.__name__ for b in backends))  # type: ignore[union-attr]
            raise TypeError(f"The samples mix tensors of several backends: {names}.")
        return cls.checked(items, backend or backends.pop())

    @property
    def in_memory(self) -> bool:
        return True

    @property
    def nbytes_exact(self) -> bool:
        return self.nbytes is not None

    def known_shapes(self) -> tuple[Shape, ...]:
        return tuple(tuple(int(n) for n in item.shape) for item in self.source)

    def measured_nbytes(self) -> int:
        return sum(int(self.backend.memory_consumption(s)) for s in self.source)


@dataclass(frozen=True, eq=False)
class LazySamples(Samples):
    """A sequence that reads each sample from storage on access. A sequence that
    has a shape itself (an h5py or zarr dataset) tells the shape of its samples
    without reading them; others are probed."""

    @property
    def in_memory(self) -> bool:
        return False

    def known_shapes(self) -> tuple[Shape, ...] | None:
        shape = getattr(self.source, "shape", None)
        if shape is None:
            return None
        return (tuple(int(n) for n in shape[1:]),)

    def measured_nbytes(self) -> int | None:
        return None


@dataclass(frozen=True, eq=False)
class FileSamples(LazySamples):
    """One file per sample, in `source`, loaded on access with `load`."""

    load: Callable[[Path], Any]

    def __getitem__(self, index: int) -> Any:
        return self.load(self.source[index])


def _is_number(value: object) -> bool:
    """Whether `value` is a plain number, of Python or numpy."""
    return isinstance(value, (Number, np.generic))


def _backend_of(value: object) -> type[ComputingBackend] | None:
    """The backend of a tensor; None for anything else."""
    try:
        return resolve_backend(value)
    except ValueError:
        return None


def _sample_backend(sample: object, index: int) -> type[ComputingBackend]:
    """The backend of one sample read from a sequence, the default one for a plain
    number; a TypeError if it has none."""
    if _is_number(sample):
        return common_backend()
    found = _backend_of(sample)
    if found is None:
        raise TypeError(
            f"Sample {index} is a {type(sample).__name__}, not a tensor. A sequence "
            "of samples must give one tensor per index (a dataset giving pairs "
            "such as (input, output) is passed as one sequence per function)."
        )
    return found


def _refuse(data: object) -> None:
    """Data that looks like samples but would be read wrongly, or is one value."""
    if _is_number(data):
        raise ValueError(
            "Samples need one entry per sample along the first axis; got a single "
            "value."
        )
    if isinstance(data, (str, bytes, Path)):
        raise TypeError("Samples are data, not a path; use Samples.from_files for files.")
    if isinstance(data, dict):
        raise TypeError("Samples cannot be a dict; pass one array per function.")
    pandas = sys.modules.get("pandas")
    if pandas is not None and isinstance(data, (pandas.DataFrame, pandas.Series)):
        raise TypeError(
            "A pandas object indexes by column, not by sample; pass df.to_numpy() "
            "or one column's .to_numpy() per function."
        )
