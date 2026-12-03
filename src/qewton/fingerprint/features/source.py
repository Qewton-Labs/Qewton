"""FingerprintSource: everything a fingerprint is read from, and what it provides."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import cached_property

from qewton.equations.analysis.context import AnalysisContext
from qewton.equations.geometry.sets import SetNode, with_factors
from qewton.equations.model.task import Task


class Needs(Enum):
    """An input an extractor needs; an extractor whose needs are not met is skipped.

    Each value names the `FingerprintSource` property that tells whether the input
    is there, so a new need is a new member and a new property.

    EQUATIONS: equations that can be classified (see `AnalysisContext.classifiable`).
    SAMPLES: samples of a learned mapping whose layouts could be read.
    """

    EQUATIONS = "has_equations"
    SAMPLES = "has_samples"

    def met_by(self, source: FingerprintSource) -> bool:
        """Whether `source` provides this input."""
        return bool(getattr(source, self.value))


@dataclass(frozen=True, eq=False)
class FingerprintSource:
    """The analysis of a task, which the extractors read.

    `ctx` computes each analysis result once, so extractors that read the same
    result share it.
    """

    ctx: AnalysisContext

    @classmethod
    def of(cls, task: Task | AnalysisContext) -> FingerprintSource:
        """The source for a task, or for the analysis of one."""
        return cls(AnalysisContext.of(task))

    @property
    def task(self) -> Task:
        return self.ctx.task

    @property
    def has_equations(self) -> bool:
        """Whether the task has equations that can be classified."""
        return self.ctx.classifiable

    @property
    def has_samples(self) -> bool:
        """Whether the task has samples whose layouts could be read."""
        return bool(self.ctx.sample_layouts)

    @cached_property
    def sets(self) -> tuple[SetNode, ...]:
        """The sets of the problem and of the samples, with the factors of products."""
        found = list(self.task.problem.sets())
        if self.task.mapping is not None:
            found += self.task.mapping.on.values()
        return with_factors(found)

    def provides(self, needs: tuple[Needs, ...]) -> bool:
        """Whether every input in `needs` is available."""
        return all(need.met_by(self) for need in needs)
