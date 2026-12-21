"""The computations the measures share, done by one computing backend.

`Calculator` works on tensors of its backend (Gram matrices, distances, singular
values, FFTs) and converts only small results, such as a spectrum of one value per
sample, to numpy. A `Spectrum` holds the shares of a total over modes in order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from qewton.backends import ComputingBackend
from qewton.config import Float64, Int64


@dataclass(frozen=True)
class Calculator:
    """Computations on tensors of one backend.

    Args:
        backend: The backend.

    Attributes:
        backend (type of ComputingBackend): The backend.
        math: The math of the backend.
    """

    # Relative size below which a spread, distance or sum counts as round-off.
    ROUND_OFF: ClassVar[float] = 1e-12

    backend: type[ComputingBackend]

    @property
    def math(self) -> Any:
        return self.backend.math

    def number(self, value: Any) -> float:
        """A tensor of one value as a float."""
        return float(np.asarray(self.backend.to_numpy(value), dtype=float).reshape(-1)[0])

    def array(self, value: Any) -> np.ndarray:
        """A small tensor as a numpy array of floats."""
        return np.asarray(self.backend.to_numpy(value), dtype=float)

    def constant(self, values: np.ndarray, like: Any) -> Any:
        """Numpy values as a tensor on the device of `like`."""
        tensor = self.backend.build_tensor(np.asarray(values, dtype=float), Float64)
        return self.backend.move_to_same_device(tensor, like)

    def identity(self, size: int, like: Any) -> Any:
        """The identity matrix of `size` on the device of `like`."""
        eye = self.math.eye(size, dtype=self.backend.dtypes[Float64])
        return self.backend.move_to_same_device(eye, like)

    def take(self, x: Any, rows: np.ndarray) -> Any:
        """The entries of `x` along its first axis at `rows`."""
        return x[self.backend.build_tensor(np.asarray(rows), Int64)]

    def block(self, x: Any, rows: np.ndarray, columns: np.ndarray) -> Any:
        """The block of the matrix `x` at `rows` and `columns`."""
        return self.take(x, rows)[
            :, self.backend.build_tensor(np.asarray(columns), Int64)
        ]

    def rows(self, x: Any) -> Any:
        """`x` with one row per entry of its first axis."""
        return self.math.reshape(x, (x.shape[0], -1))

    def centered(self, x: Any, axis: int | tuple[int, ...] = 0) -> Any:
        """`x` minus its mean along `axis`."""
        return x - self.math.mean(x, axis=axis, keepdims=True)

    def gram(self, a: Any, b: Any) -> Any:
        """The inner products of the rows of `a` with those of `b`."""
        return self.math.einsum("ip,jp->ij", a, b)

    def squared_distances(self, gram: Any) -> Any:
        """The squared distances between the rows whose inner products are `gram`."""
        norms = self.math.diagonal(gram)
        return self.math.clip(norms[:, None] + norms[None, :] - 2 * gram, 0, None)

    def pairwise_squared(self, rows: Any) -> np.ndarray:
        """The squared distances between the rows of a matrix, as a numpy array,
        from the Gram matrix of the centered rows."""
        centered = self.centered(rows)
        return self.array(self.squared_distances(self.gram(centered, centered)))

    @classmethod
    def above_round_off(cls, values: np.ndarray) -> np.ndarray:
        """Which of nonnegative values exceed round-off of the largest."""
        return values > cls.ROUND_OFF * values.max(initial=0.0)


@dataclass(frozen=True, eq=False)
class Spectrum:
    """The shares of a total, such as a variance or an energy, held by each mode in
    order; empty if there is nothing to share.

    Args:
        shares: The share of each mode.

    Attributes:
        shares (numpy.ndarray): The shares.
    """

    shares: np.ndarray

    def modes(self, level: float) -> int:
        """The number of leading modes whose shares sum to `level`.

        Args:
            level: The share to reach, e.g. 0.99.

        Returns:
            int: The modes; 0 if empty.
        """
        if len(self.shares) == 0:
            return 0
        reached = np.searchsorted(np.cumsum(self.shares), level - Calculator.ROUND_OFF)
        return int(min(reached + 1, len(self.shares)))
