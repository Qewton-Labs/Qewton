"""Samples: the data of a function, read one sample at a time through its backend.

The analysis never needs all of the data. It reads what the data looks like (how
many samples, the shape of each, how much memory) and, for diagnostics, a bounded
subsample. `Samples` is the one place that reads data, so the analysis never depends
on where the data comes from:

    numpy array, torch tensor, ...   a tensor of a backend (see `resolve_backend`),
                                     with one sample per entry of its first axis
    a list of tensors                one tensor per sample; their shapes may differ
                                     (a different mesh per sample)
    a sequence that loads lazily     anything with len() and [i] giving a tensor:
                                     np.load(..., mmap_mode="r"), an h5py or zarr
                                     dataset, a torch Dataset of tensors
    Samples.from_files(paths)        one file per sample, loaded by the backend

Sample i is the i-th entry of every function's samples. Data stacked in one array
for several functions is passed as one view per function, e.g. data[:, :, 0] and
data[:, :, 1], which copies nothing. File formats, folder layouts and tables are
not read here: a loader turns them into one of the above (`df.to_numpy()` for a
pandas frame).
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from numbers import Number
from pathlib import Path
from typing import Any

import numpy as np

from qewton.backends import ComputingBackend, NumPyBackend, resolve_backend
from qewton.config.dtypes import Float64
from qewton.equations.expr.ops import Shape

# A sequence that has to be read to know its shapes is probed at this many samples.
PROBE = 16


def _backend_of(value: object) -> type[ComputingBackend] | None:
    try:
        return resolve_backend(value)
    except ValueError:
        return None


@dataclass(frozen=True, eq=False)
class _Files(Sequence):
    """One file per sample, loaded on access."""

    paths: tuple[Path, ...]
    load: Callable[[Path], Any]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self.load(path) for path in self.paths[index]]
        return self.load(self.paths[index])


@dataclass(frozen=True, eq=False)
class Samples:
    """The samples of one function, with the backend that reads them.

    `source` is the data as given. `backend` is the computing backend of the data,
    found from its type unless given; it measures the data and loads files. Each
    sample is converted to numpy by the backend of its own type, since a lazy
    dataset may give numpy arrays whatever it declares. `in_memory` says whether
    the data is held in memory, as opposed to read from storage on access (a memory
    map, an h5py dataset, files). `stacked` says the source is one tensor holding all
    samples along its first axis.

    Build one with `Samples.of(data)`; `learn` does that for every dict value.
    """

    source: Any
    backend: type[ComputingBackend]
    in_memory: bool
    stacked: bool = False

    @classmethod
    def of(cls, data: object, backend: type[ComputingBackend] | None = None) -> Samples:
        """The samples in `data`; see the module docstring for what it may be.

        Raises TypeError for data that is not one of these, and ValueError for data
        without samples.
        """
        if isinstance(data, Samples):
            return data
        _refuse(data)
        found = _backend_of(data)
        if found is not None:
            if len(data.shape) == 0:
                raise ValueError(
                    "Samples need one entry per sample along the first axis; "
                    "got a single value."
                )
            stored = isinstance(data, np.memmap)
            return cls._checked(data, backend or found, not stored, stacked=True)
        if isinstance(data, (list, tuple)):
            return cls._from_list(list(data), backend)
        if hasattr(data, "__len__") and hasattr(data, "__getitem__"):
            if backend is None:
                if len(data) == 0:
                    raise ValueError("No samples given.")
                backend = _sample_backend(data[0], 0)
            return cls._checked(data, backend, False)
        raise TypeError(
            f"Cannot read samples from {type(data).__name__}. Pass a tensor with one "
            "sample per entry of its first axis, a list of tensors, a sequence "
            "giving one tensor per index, or Samples.from_files(paths)."
        )

    @classmethod
    def from_files(
        cls,
        paths: Sequence[str | Path],
        backend: type[ComputingBackend] = NumPyBackend,
        load: Callable[[Path], Any] | None = None,
    ) -> Samples:
        """One sample per file, read when needed with `load`, by default
        `backend.load_data` (.npy for numpy, .pt for torch)."""
        files = _Files(tuple(Path(p) for p in paths), load or backend.load_data)
        return cls._checked(files, backend, False)

    @classmethod
    def _from_list(cls, items: list, backend: type[ComputingBackend] | None) -> Samples:
        if not items:
            raise ValueError("No samples given.")
        backends = {_backend_of(item) for item in items}
        if None in backends:
            # Plain numbers or nested lists: one array, if they form one.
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
            return cls._checked(array, backend or NumPyBackend, True, stacked=True)
        if len(backends) > 1:
            names = ", ".join(sorted(b.__name__ for b in backends))
            raise TypeError(f"The samples mix tensors of several backends: {names}.")
        return cls._checked(items, backend or backends.pop(), True)

    @classmethod
    def _checked(
        cls, source: Any, backend: type[ComputingBackend], in_memory: bool, **kw
    ) -> Samples:
        samples = cls(source, backend, in_memory, **kw)
        if len(samples) == 0:
            raise ValueError("No samples given.")
        sample = samples.numpy(0)
        if not (np.issubdtype(sample.dtype, np.number) or sample.dtype == bool):
            raise TypeError(f"Samples must be numbers, got dtype {sample.dtype}.")
        return samples

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> Any:
        """Sample `index`, as a tensor of the backend."""
        return self.source[index]

    def numpy(self, index: int) -> np.ndarray:
        """Sample `index` as a numpy array, converted by the backend of the sample
        (a lazy dataset may give numpy arrays whatever the declared backend)."""
        sample = self.source[index]
        return np.asarray(_sample_backend(sample, index).to_numpy(sample))

    # What the data looks like, read without loading all of it.

    @cached_property
    def _known_shapes(self) -> tuple[Shape, ...] | None:
        """The shape of every sample, if known without reading samples."""
        if self.stacked or hasattr(self.source, "shape"):
            return (tuple(int(n) for n in self.source.shape[1:]),)
        if isinstance(self.source, list):
            return tuple(tuple(int(n) for n in item.shape) for item in self.source)
        return None

    @cached_property
    def probed(self) -> tuple[int, ...]:
        """The samples read to find the shapes: none if the shapes are known
        without reading, else up to `PROBE` spread over all of them."""
        if self._known_shapes is not None:
            return ()
        count = len(self)
        spread = np.linspace(0, count - 1, min(count, PROBE)).astype(int)
        return tuple(int(i) for i in np.unique(spread))

    @cached_property
    def _probe(self) -> dict[int, np.ndarray]:
        """The probed samples, each read once."""
        return {i: self.numpy(i) for i in self.probed}

    @cached_property
    def shapes(self) -> frozenset[Shape]:
        """The distinct shapes of one sample: of all of them, or of the `probed`."""
        known = self._known_shapes
        if known is not None:
            return frozenset(known)
        return frozenset(sample.shape for sample in self._probe.values())

    @property
    def complete(self) -> bool:
        """Whether `shapes` covers every sample, not only the probed ones."""
        return not self.probed or len(self.probed) == len(self)

    @cached_property
    def nbytes(self) -> int | None:
        """The size of the data in bytes; estimated from the probed samples when the
        data is not read whole, None if the backend cannot tell."""
        try:
            if self.stacked:
                return int(self.backend.memory_consumption(self.source))
            if isinstance(self.source, list):
                return sum(int(self.backend.memory_consumption(s)) for s in self.source)
        except NotImplementedError:
            return None
        read = list(self._probe.values()) or [self.numpy(0)]
        return round(sum(s.nbytes for s in read) / len(read) * len(self))

    @property
    def nbytes_exact(self) -> bool:
        """Whether `nbytes` is the size itself, not an estimate or unknown."""
        return self.nbytes is not None and (self.stacked or isinstance(self.source, list))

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
        sample = self.source[first]
        found = _sample_backend(sample, first)
        if found is backend and not isinstance(sample, (Number, np.generic)):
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


def _sample_backend(sample: object, index: int) -> type[ComputingBackend]:
    """The backend of one sample read from a sequence; a TypeError if it has none."""
    if isinstance(sample, (Number, np.generic)):
        return NumPyBackend
    found = _backend_of(sample)
    if found is None:
        raise TypeError(
            f"Sample {index} is a {type(sample).__name__}, not a tensor. A sequence "
            "of samples must give one tensor per index (a dataset giving pairs "
            "such as (input, output) is passed as one sequence per function)."
        )
    return found


def _refuse(data: object) -> None:
    """Data that looks like samples but would be read wrongly."""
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
