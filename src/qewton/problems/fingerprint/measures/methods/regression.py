"""Kernel ridge regression from the samples of the inputs to those of the outputs.

`KernelRidge.between` scores a regression from the inputs to the outputs on
held-out folds, with a `LinearKernel` or a `GaussianKernel`; the paired measures
(`Linearity`, `LearningCurve`) read their features from it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from qewton.problems.fingerprint.measures.compute import Calculator

Folds = tuple[tuple[np.ndarray, np.ndarray], ...]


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

    @classmethod
    def between(
        cls,
        calc: Calculator,
        inputs: Sequence[Any],
        outputs: Sequence[Any],
        kernel: Kernel,
        seed: int,
    ) -> KernelRidge:
        """The regression from the samples of `inputs` to those of `outputs` (one
        tensor per function, one sample per row along its first axis, the same
        samples in each), each function scaled to unit variance, scored on the folds
        `split` draws with `seed`."""
        rows = cls.scaled_rows(calc, inputs)
        matrix = kernel.of(calc, calc.gram(rows, rows))
        count = int(matrix.shape[0])
        return cls(calc, matrix, cls.scaled_rows(calc, outputs), cls.split(count, seed))

    @staticmethod
    def scaled_rows(calc: Calculator, tensors: Sequence[Any]) -> Any:
        """The samples of several functions side by side, one row per sample: each
        centered over the samples and divided by its standard deviation, so every
        function weighs alike."""
        parts = []
        for tensor in tensors:
            rows = calc.centered(calc.rows(tensor))
            spread = calc.number(calc.math.std(rows))
            parts.append(rows / spread if spread > 0 else rows)
        return calc.math.concatenate(parts, axis=1)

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
