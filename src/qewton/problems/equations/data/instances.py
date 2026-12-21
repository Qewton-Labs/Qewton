"""`Instances`: the batch axes of a task and how many instances each has."""

from __future__ import annotations

import math

from qewton.config.axes import AxesDim, BatchAxes
from qewton.config.errors import DataConfigMismatchError


class Instances:
    """The batch axes of a task, each with the number of its instances as the data
    binds it.

    The data of a task is bound to a copy of each BatchAxes, made on first use, so
    the BatchAxes given stay unchanged and can be used in other tasks. Data on the
    same BatchAxes binds the same copy, so its numbers of instances must agree.

    Attributes:
        batch_axes (tuple of BatchAxes): The BatchAxes given, in order of first use.
    """

    def __init__(self):
        self._copies: dict[BatchAxes, BatchAxes] = {}
        # The data that gave each dim of a copy its size.
        self._origins: dict[AxesDim, str] = {}

    @property
    def batch_axes(self) -> tuple[BatchAxes, ...]:
        return tuple(self._copies)

    def bound(self, batch: BatchAxes) -> BatchAxes:
        """The copy of `batch` that the data of the task binds.

        Args:
            batch: A BatchAxes given with data.

        Returns:
            BatchAxes: Its copy, with the sizes known so far.
        """
        if batch not in self._copies:
            sizes = (AxesDim(dim.size) for dim in batch.shape)
            self._copies[batch] = BatchAxes(*sizes)
        return self._copies[batch]

    def bind(self, copy: BatchAxes, sizes: tuple[int | None, ...], origin: str) -> None:
        """Give the dims of a copy the numbers of instances of data on it.

        Args:
            copy: A copy made by `bound`.
            sizes: The size of each of its dims in the data; None where it stays
                unknown.
            origin: The data, as errors name it, e.g. "the data of f".

        Raises:
            DataConfigMismatchError: If a size contradicts the one known so far.
        """
        for dim, size in zip(copy.shape, sizes):
            if size is None:
                continue
            if dim.size is None:
                dim.update_size(int(size))
                self._origins[dim] = origin
            elif dim.size != size:
                earlier = self._origins.get(dim, "the BatchAxes given")
                raise DataConfigMismatchError(
                    f"Data on one BatchAxes has {dim.size} instances in {earlier}, but "
                    f"{size} in {origin}; give as many instances, or separate BatchAxes."
                )

    def count(self, batch: BatchAxes) -> int | None:
        """How many instances `batch` has.

        Args:
            batch: A BatchAxes given with data.

        Returns:
            int or None: The product of its sizes; None while one is open.

        Raises:
            KeyError: For a BatchAxes no data of the task uses.
        """
        sizes = [dim.size for dim in self._copies[batch].shape]
        return None if None in sizes else math.prod(sizes)
