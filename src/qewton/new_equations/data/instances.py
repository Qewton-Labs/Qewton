"""`Instances`: the batch axes of a task and how many instances each has."""

from __future__ import annotations

import math

from qewton.config.axes import BatchAxes
from qewton.config.matching import Matching


class Instances:
    """The batch axes of a task, each with the number of its instances as the data
    binds it.

    The data of a task is bound in the task's `matching`, so the BatchAxes given
    stay unchanged and can be used in other tasks. Data on the same BatchAxes binds
    the same axes there, so its numbers of instances must agree.

    Attributes:
        batch_axes (tuple of BatchAxes): The BatchAxes given, in order of first use.
        matching (Matching): The matching the data of the task is bound in.
    """

    def __init__(self):
        self.matching = Matching()
        self._used: list[BatchAxes] = []

    @property
    def batch_axes(self) -> tuple[BatchAxes, ...]:
        return tuple(self._used)

    def bound(self, batch: BatchAxes) -> BatchAxes:
        """`batch` as the data of the task binds it, recorded as used.

        Args:
            batch: A BatchAxes given with data.

        Returns:
            BatchAxes: `batch`; its sizes are bound in `matching`.
        """
        if not any(batch is used for used in self._used):
            self._used.append(batch)
        return batch

    def count(self, batch: BatchAxes) -> int | None:
        """How many instances `batch` has.

        Args:
            batch: A BatchAxes given with data.

        Returns:
            int or None: The product of its sizes; None while one is open.

        Raises:
            KeyError: For a BatchAxes no data of the task uses.
        """
        if not any(batch is used for used in self._used):
            raise KeyError(batch)
        sizes = [self.matching.size(dim) for dim in self.matching.expand(batch.shape)]
        return None if None in sizes else math.prod(sizes)
