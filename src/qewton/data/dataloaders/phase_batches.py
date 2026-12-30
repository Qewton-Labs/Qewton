"""The batches of a phase, numbered over all its epochs."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np


class Batch(NamedTuple):
    """The samples ``order[start:stop]`` of `epoch`, whose batches lie one
    after another in `order`."""

    epoch: int
    order: np.ndarray
    start: int
    stop: int


class PhaseBatches:
    """The batches of one phase, numbered 0, 1, 2, ... over all epochs.

    Args:
        samples: The indices of the samples of the phase.
        epoch_batches: Gives the batches of an epoch, by its number: the
            indices of the samples of each. Must give the same for the same
            epoch.

    Raises:
        ValueError: When an epoch is asked for, if one of its batches is
            empty or holds samples of another phase, or it has another
            number of batches than the first.
    """

    def __init__(self, samples: np.ndarray, epoch_batches: Callable[[int], list[np.ndarray]]) -> None:
        self._samples = samples
        self._epoch_batches = epoch_batches
        # the orders and batch bounds of the last two epochs asked for: the
        # next batch may be the first of the next epoch
        self._epochs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._per_epoch: int | None = None
        _, bounds = self._epoch(0)
        self._per_epoch = len(bounds) - 1
        #: The number of samples of the smallest batch of the first epoch;
        #: 0 without batches.
        self.smallest = int(np.diff(bounds).min()) if self._per_epoch else 0

    def __len__(self) -> int:
        """The number of batches of one epoch."""
        return self._per_epoch

    def batch(self, n: int) -> Batch:
        """The batch `n`, counted over all epochs."""
        epoch, position = divmod(n, len(self))
        order, bounds = self._epoch(epoch)
        return Batch(epoch, order, int(bounds[position]), int(bounds[position + 1]))

    def _epoch(self, epoch: int) -> tuple[np.ndarray, np.ndarray]:
        """The samples of `epoch`, batch after batch, and where its batches
        start and end."""
        if epoch not in self._epochs:
            batches = self._epoch_batches(epoch)
            sizes = [len(batch) for batch in batches]
            order = np.concatenate(batches) if batches else self._samples[:0]
            if self._per_epoch not in (None, len(batches)):
                raise ValueError(
                    f"Epoch {epoch} has {len(batches)} batches, the first one {self._per_epoch}; "
                    "all epochs of a phase need the same number."
                )
            if 0 in sizes:
                raise ValueError(f"Batch {sizes.index(0)} of epoch {epoch} has no samples.")
            if not np.isin(order, self._samples).all():
                raise ValueError(f"The batches of epoch {epoch} hold samples that are not of their phase.")
            if len(self._epochs) > 1:
                del self._epochs[next(iter(self._epochs))]
            self._epochs[epoch] = order, np.cumsum([0, *sizes])
        return self._epochs[epoch]
