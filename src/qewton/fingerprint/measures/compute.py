"""The computations the measures share, done by one computing backend.

`Calculator` does the work on tensors of its backend (Gram matrices, singular
values, FFTs, kernel ridge regression) and converts only small results, such as a
spectrum of one value per sample, to numpy. `KernelRidge` scores a regression from
the inputs to the outputs on held-out folds, with a `LinearKernel` or a
`GaussianKernel`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from qewton.backends import ComputingBackend
from qewton.config.dtypes import Float64, Int64

Folds = tuple[tuple[np.ndarray, np.ndarray], ...]


@dataclass(frozen=True)
class Calculator:
    """Computations on tensors of `backend`."""

    # Relative size below which a spread, distance or sum counts as round-off.
    ROUND_OFF: ClassVar[float] = 1e-12

    backend: type[ComputingBackend]

    @property
    def math(self) -> Any:
        return self.backend.math

    def number(self, value: Any) -> float:
        """A tensor holding one value, as a float."""
        return float(np.asarray(self.backend.to_numpy(value), dtype=float).reshape(-1)[0])

    def array(self, value: Any) -> np.ndarray:
        """A small tensor as a numpy array of floats."""
        return np.asarray(self.backend.to_numpy(value), dtype=float)

    def constant(self, values: np.ndarray, like: Any) -> Any:
        """`values` as a tensor on the device of `like`."""
        tensor = self.backend.build_tensor(np.asarray(values, dtype=float), Float64)
        return self.backend.move_to_same_device(tensor, like)

    def identity(self, size: int, like: Any) -> Any:
        """The identity matrix of `size`, on the device of `like`."""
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

    @classmethod
    def above_round_off(cls, values: np.ndarray) -> np.ndarray:
        """Which of the nonnegative `values` exceed round-off of the largest."""
        return values > cls.ROUND_OFF * values.max(initial=0.0)

    def scaled_rows(self, tensors: Sequence[Any]) -> Any:
        """The samples of several functions side by side, one row per sample: each
        centered over the samples and divided by its standard deviation, so every
        function weighs alike."""
        parts = []
        for tensor in tensors:
            rows = self.centered(self.rows(tensor))
            spread = self.number(self.math.std(rows))
            parts.append(rows / spread if spread > 0 else rows)
        return self.math.concatenate(parts, axis=1)

    def pod_shares(self, x: Any) -> np.ndarray:
        """The variance of each principal component of the samples `x` (along its
        first axis), largest first, as shares of the total; empty if they do not
        vary. Computed from the singular values of the Gram matrix of the centered
        samples, which has one row per sample."""
        rows = self.centered(self.rows(x))
        _, values, _ = self.backend.linalg.svd(self.gram(rows, rows))
        shares = np.clip(self.array(values), 0.0, None)
        total = shares.sum()
        return shares / total if total > 0 else np.zeros(0)

    @classmethod
    def needed(cls, shares: np.ndarray, level: float) -> int:
        """The number of leading `shares` that sum to `level`; 0 if empty."""
        if len(shares) == 0:
            return 0
        reached = np.searchsorted(np.cumsum(shares), level - cls.ROUND_OFF)
        return int(min(reached + 1, len(shares)))


class Kernel(ABC):
    """A kernel between samples, computed from the Gram matrix of their inputs."""

    @abstractmethod
    def of(self, calc: Calculator, gram: Any) -> Any:
        """The kernel matrix of the samples whose inputs have the Gram matrix
        `gram`."""


class LinearKernel(Kernel):
    """The inner product of the inputs: ridge regression with it is linear."""

    def of(self, calc: Calculator, gram: Any) -> Any:
        return gram


class GaussianKernel(Kernel):
    """exp(-|x - y|² / s), with s the mean squared distance between the inputs of
    two samples."""

    def of(self, calc: Calculator, gram: Any) -> Any:
        math = calc.math
        distances = calc.squared_distances(gram)
        count = gram.shape[0]
        scale = calc.number(math.sum(distances)) / max(count * (count - 1), 1)
        return math.exp(-distances / (scale or 1.0))


@dataclass(frozen=True)
class KernelRidge:
    """Kernel ridge regression from the inputs to the `targets` (one row per
    sample), scored on the held-out samples of `folds`.

    `kernel` is the kernel matrix of all samples. The ridge is a share of the mean
    of the diagonal of the training kernel; `errors` keeps the best of `RIDGES`.
    """

    RIDGES: ClassVar[tuple[float, ...]] = (1e-8, 1e-6, 1e-4, 1e-2, 1.0)
    # The most folds, the fewest, and the fewest samples a fold holds out.
    FOLDS: ClassVar[int] = 5
    LEAST_FOLDS: ClassVar[int] = 2
    FOLD_SIZE: ClassVar[int] = 2
    # The fewest training samples a fit uses.
    LEAST_TRAINING: ClassVar[int] = 2

    calc: Calculator
    kernel: Any
    targets: Any
    folds: Folds

    @property
    def count(self) -> int:
        """The number of samples."""
        return int(self.kernel.shape[0])

    @property
    def described(self) -> str:
        """How the scores are computed: the folds and the samples."""
        return f"{len(self.folds)} folds of {self.count} samples"

    @classmethod
    def split(cls, count: int, seed: int) -> Folds:
        """Up to `FOLDS` (train, test) splits of `count` samples, each sample held
        out once. The training samples of a split are in random order, so a leading
        part of them is a random subset."""
        order = np.random.default_rng(seed).permutation(count)
        parts = max(cls.LEAST_FOLDS, min(cls.FOLDS, count // cls.FOLD_SIZE))
        fold = np.arange(count) % parts
        return tuple((order[fold != j], order[fold == j]) for j in range(parts))

    def errors(self, share: float = 1.0) -> tuple[float, float]:
        """The squared error on the held-out samples, summed over the folds, with
        the best ridge, and that of predicting the training mean; each fold trains
        on the first `share` of its training samples."""
        found = []
        for ridge in self.RIDGES:
            parts = [
                self._fold(
                    train[: max(self.LEAST_TRAINING, round(len(train) * share))],
                    test,
                    ridge,
                )
                for train, test in self.folds
            ]
            found.append(tuple(sum(part) for part in zip(*parts)))
        return min(found)

    def _fold(
        self, train: np.ndarray, test: np.ndarray, ridge: float
    ) -> tuple[float, float]:
        calc, math = self.calc, self.calc.math
        inner, outer = self._centered(
            calc.block(self.kernel, train, train), calc.block(self.kernel, test, train)
        )
        targets = calc.take(self.targets, train)
        mean = math.mean(targets, axis=0, keepdims=True)
        scale = calc.number(math.mean(math.diagonal(inner))) or 1.0
        system = inner + ridge * scale * calc.identity(len(train), inner)
        weights = math.matmul(self.calc.backend.linalg.inv(system), targets - mean)
        actual = calc.take(self.targets, test) - mean
        error = calc.number(math.sum(math.square(actual - math.matmul(outer, weights))))
        return error, calc.number(math.sum(math.square(actual)))

    def _centered(self, inner: Any, outer: Any) -> tuple[Any, Any]:
        """The kernel between the training samples (`inner`) and from the held-out
        to the training samples (`outer`), centered at the mean of the training
        samples in the kernel's feature space, so the fit has an intercept."""
        mean = self.calc.math.mean
        columns = mean(inner, axis=0, keepdims=True)
        total = mean(inner)
        inner = inner - mean(inner, axis=1, keepdims=True) - columns + total
        outer = outer - mean(outer, axis=1, keepdims=True) - columns + total
        return inner, outer

    def explained(self, share: float = 1.0) -> float:
        """The held-out share of the variance of the targets the fit explains,
        trained on the first `share` of the training samples of each fold (see
        `errors`)."""
        return self.score(*self.errors(share))

    @staticmethod
    def score(error: float, baseline: float) -> float:
        """The share of the variance explained, 1 - error / baseline; 0 if no
        better than the mean."""
        return max(0.0, 1.0 - error / baseline) if baseline > 0 else 0.0
