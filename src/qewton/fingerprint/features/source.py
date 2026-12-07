"""FingerprintSource: everything a fingerprint is read from, and what it provides."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from typing import TYPE_CHECKING

from qewton.equations.analysis.context import AnalysisContext
from qewton.equations.geometry.sets import SetNode, with_factors
from qewton.equations.model.task import Task

if TYPE_CHECKING:
    from qewton.fingerprint.measures.analysis import DataAnalysis
    from qewton.fingerprint.measures.values import SampledValues


class Needs(Enum):
    """An input an extractor needs; an extractor whose needs are not met is skipped.

    EQUATIONS: equations that can be classified (see `AnalysisContext.classifiable`).
    SAMPLES: samples whose layouts could be read.
    VALUES: such samples, and a data analysis that draws from them.

    `FingerprintSource.has` says whether an input is there; a new need is a new
    member and an entry there.
    """

    EQUATIONS = "equations"
    SAMPLES = "samples"
    VALUES = "values"

    def met_by(self, source: FingerprintSource) -> bool:
        """Whether `source` provides this input."""
        return source.has(self)


@dataclass(frozen=True, eq=False)
class FingerprintSource:
    """The analysis of a task, which the extractors read.

    `ctx` computes each analysis result once, so extractors that read the same
    result share it. `analysis` says which samples a data analysis draws; the
    measures read them as `values`, drawn once.
    """

    ctx: AnalysisContext
    analysis: DataAnalysis | None = None

    @classmethod
    def of(
        cls, task: Task | AnalysisContext, analysis: DataAnalysis | None = None
    ) -> FingerprintSource:
        """The source for a task, or for the analysis of one, with the data
        analysis `analysis` if given."""
        return cls(AnalysisContext.of(task), analysis)

    @property
    def task(self) -> Task:
        return self.ctx.task

    def has(self, need: Needs) -> bool:
        """Whether the input `need` is available."""
        available = {
            Needs.EQUATIONS: lambda: self.ctx.classifiable,
            Needs.SAMPLES: lambda: bool(self.ctx.sample_layouts),
            Needs.VALUES: lambda: self.analysis is not None
            and bool(self.ctx.sample_layouts),
        }
        return available[need]()

    @cached_property
    def values(self) -> SampledValues:
        """The samples `analysis` draws, as tensors of its backend. Raises
        ValueError without a data analysis."""
        if self.analysis is None:
            raise ValueError("No data analysis was asked for; pass `analysis=`.")
        return self.analysis.draw(self.ctx)

    @cached_property
    def sets(self) -> tuple[SetNode, ...]:
        """The sets of the problem and of the samples, with the factors of products."""
        found = list(self.task.problem.sets())
        found += [d.on for d in self.task.data.values() if d.on is not None]
        return with_factors(found)

    def provides(self, needs: tuple[Needs, ...]) -> bool:
        """Whether every input in `needs` is available."""
        return all(need.met_by(self) for need in needs)
