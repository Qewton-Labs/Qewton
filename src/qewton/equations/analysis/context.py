"""AnalysisContext: every analysis result of one task, each computed once.

    ctx = AnalysisContext(task)
    ctx.ok                    # no errors in the checks
    ctx.classification        # computed on first access, then kept
    print(ctx.report())       # everything as one readable text

The passes in `prepare/`, `structure/` and `classification/` are plain functions of their
inputs, such as `build_rows(problem, unknowns, shapes)`. They never call each other.
This class is the one place that wires them together: each property passes the
results of earlier ones on, so what a pass depends on can be read off here. Nothing
is computed twice, and nothing is computed before it is asked for.

All passes after `normalized` work on the normalized problem, `ctx.problem`. The
problem as written stays in `ctx.task.problem`.

The functions at the end, such as `classify(task)`, are shortcuts for one result:
`classify(task)` is `AnalysisContext(task).classification`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from math import prod

from qewton.config.variables import Variable
from qewton.equations.diagnostics import Diagnostic, by_severity, errors
from qewton.equations.analysis.classification.classify import (
    Classification,
    build_classification,
)
from qewton.equations.analysis.classification.pairing import pair
from qewton.equations.analysis.classification.rows import Region, Row, build_rows
from qewton.equations.analysis.classification.spaces import (
    FunctionSpace,
    function_spaces,
)
from qewton.equations.analysis.classification.traces import (
    ConditionTraces,
    conditions_traces,
)
from qewton.equations.analysis.layouts import SampleLayouts, build_sample_layouts
from qewton.equations.model.shapes import Inference, infer_shapes
from qewton.equations.analysis.prepare.normalization import Normalized, normalize
from qewton.equations.analysis.prepare.signatures import Signatures, build_signatures
from qewton.equations.analysis.prepare.validation import validate
from qewton.equations.analysis.structure.batch_axes import build_inherited_batch_axes
from qewton.equations.analysis.structure.batching import Batching, build_batching
from qewton.equations.analysis.structure.coupling import (
    CouplingGraph,
    build_coupling_graph,
)
from qewton.equations.analysis.structure.structure import (
    BatchPlacement,
    Split,
    build_batch_placement,
    build_decoupled_axes,
    split_constraint,
)
from qewton.equations.analysis.suggestions.base import Suggestion, suggest
from qewton.equations.analysis.training import TrainingMode, build_training_modes
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.expr.ops import Linearity
from qewton.equations.model.constraints import Constraint, Relation
from qewton.equations.model.problem import Problem
from qewton.equations.model.task import Role, Task


class Section(str, Enum):
    """The sections of `AnalysisContext.report`, in the order they appear."""

    TASK = "Task"
    SIGNATURES = "Signatures"
    NORMALIZED = "Normalized"
    EQUATIONS = "Equations"
    DATA = "Data"
    BATCHING = "Batching"
    CLASSIFICATION = "Classification"
    SUGGESTIONS = "Suggestions"
    DIAGNOSTICS = "Diagnostics"


# One property per analysis result, so the count grows with the analysis.
@dataclass(frozen=True, eq=False)
class AnalysisContext:  # pylint: disable=too-many-public-methods
    """Everything the analysis finds out about one task, computed on demand.

    It analyses a snapshot of the task taken when it is created: data set on the task
    afterwards needs a new context."""

    task: Task

    def __post_init__(self):
        # The results describe the task as it is now, even if its data changes later.
        object.__setattr__(self, "task", self.task.snapshot())

    @classmethod
    def of(cls, task: Task | AnalysisContext) -> AnalysisContext:
        """The analysis of `task`, or `task` itself if it is already one; lets
        shortcuts take either and reuse the results computed so far."""
        if isinstance(task, AnalysisContext):
            return task
        if isinstance(task, Task):
            return cls(task)
        raise TypeError(
            f"Expected a Task or an AnalysisContext, got {type(task).__name__}."
        )

    # Prepare: check the problem and bring it into the form the passes expect.

    @cached_property
    def normalized(self) -> Normalized:
        """The problem rewritten for analysis, with the constraints it came from."""
        return normalize(self.task.problem)

    @property
    def problem(self) -> Problem:
        """The normalized problem."""
        return self.normalized.problem

    @property
    def origin(self) -> tuple[Constraint, ...]:
        """The constraint of `task.problem` each normalized constraint came from."""
        return self.normalized.origin

    @cached_property
    def inference(self) -> Inference:
        """The output shape of every function; undeclared shapes are inferred.

        Inferred on the problem as written: in the residual form u − v = 0 of the
        normalized problem, a shape that follows from u = v is no longer implied,
        since the scalar 0 fits any shape."""
        return infer_shapes(self.task.problem)

    @cached_property
    def signatures(self) -> Signatures:
        """Inputs, batch axes, shape and evaluation sets of every function."""
        return build_signatures(
            self.task, self.problem, self.inference, self.inherited_batch_axes
        )

    @cached_property
    def diagnostics(self) -> tuple[Diagnostic, ...]:
        """What the task and the checking passes found, errors first."""
        return by_severity(
            (
                *self.task.diagnostics,
                *validate(self.task.problem),
                *self.normalized.diagnostics,
                *self.signatures.diagnostics,
                *self.batching.diagnostics,
                *self.sample_layouts.diagnostics,
            )
        )

    @property
    def ok(self) -> bool:
        """Whether no pass found an error."""
        return not errors(self.diagnostics)

    @property
    def classifiable(self) -> bool:
        """Whether the equations can be classified: the checks found no error, and
        there are equations and unknowns."""
        return self.ok and bool(self.problem.constraints) and bool(self.task.unknowns)

    # Structure: what the equations look like and how the unknowns couple.

    @cached_property
    def coupling(self) -> CouplingGraph:
        """The scalar equation/unknown graph, its matching and its blocks."""
        return build_coupling_graph(
            self.problem, self.task.unknowns, self.inference.shapes
        )

    @cached_property
    def splits(self) -> tuple[Split, ...]:
        """The operator/source split of every normalized constraint."""
        unknowns = frozenset(self.task.unknowns)
        return tuple(split_constraint(c, unknowns) for c in self.problem.constraints)

    @property
    def nonlinear(self) -> bool:
        """Whether an unknown occurs nonlinearly in some constraint."""
        return any(s.linearity is Linearity.NONLINEAR for s in self.splits)

    @cached_property
    def decoupled_axes(self) -> tuple[Variable, ...]:
        """Coordinates along which the unknowns can be solved for pointwise."""
        return build_decoupled_axes(self.problem, self.task.unknowns)

    @cached_property
    def inherited_batch_axes(self) -> dict[FunctionSymbol, tuple[Variable, ...]]:
        """The batch axes each unknown inherits from varying data it couples to."""
        return build_inherited_batch_axes(
            self.problem,
            self.task.unknowns,
            self.task.batch_axes,
            self.owners,
            self.task.mapping,
        )

    @cached_property
    def batch_placement(self) -> tuple[BatchPlacement, ...]:
        """Where each varying function enters the operator and source parts."""
        unequal = [
            i for i, c in enumerate(self.problem.constraints) if c.rel is not Relation.EQ
        ]
        return build_batch_placement(
            self.splits, self.task.with_role(Role.VARYING), unequal
        )

    @cached_property
    def batching(self) -> Batching:
        """One entry per parameter axis: where and how it enters, whom it reaches."""
        return build_batching(self.task, self.inherited_batch_axes, self.batch_placement)

    @cached_property
    def sample_layouts(self) -> SampleLayouts:
        """How the samples of each function are laid out: values, a grid or points,
        and where; read from their shapes, not their values."""
        return build_sample_layouts(self.task, self.signatures)

    @cached_property
    def training_modes(self) -> dict[FunctionSymbol, TrainingMode]:
        """How each unknown can be learned, from the samples the task has of it."""
        return build_training_modes(self.task, self.signatures)

    # Classify and suggest.

    @cached_property
    def rows(self) -> tuple[Row, ...]:
        """One row per normalized constraint: region, unknown orders, components."""
        return build_rows(self.problem, self.task.unknowns, self.inference.shapes)

    @cached_property
    def _sizes(self) -> dict[FunctionSymbol, int]:
        """The number of scalar components of each unknown, in task order."""
        shapes = self.inference.shapes
        return {u: prod(shapes[u]) for u in self.task.unknowns}

    @cached_property
    def pairing(self) -> dict[int, FunctionSymbol]:
        """The unknown each bulk equation determines, by constraint index."""
        bulk = [r for r in self.rows if r.region is Region.BULK]
        return pair(bulk, self.task.unknowns, self._sizes, self.problem.time)

    @cached_property
    def condition_traces(self) -> dict[int, ConditionTraces]:
        """The traces and principal unknown of every constraint that is not a bulk
        equation, by index; see `conditions_traces`."""
        spaces = {
            f.subject: f.value for f in function_spaces(self.rows, self.problem.time)
        }
        rank = {u: spaces.get(u, FunctionSpace.H1).rank for u in self.task.unknowns}
        unknowns = frozenset(self.task.unknowns)
        return conditions_traces(self.rows, unknowns, self.problem.time, rank)

    @cached_property
    def owners(self) -> dict[int, FunctionSymbol]:
        """The unknown each constraint is about, by index: the partner of a bulk
        equation (see `pairing`), the principal unknown of any other constraint (see
        `condition_traces`)."""
        found = dict(self.pairing)
        for index, traces in self.condition_traces.items():
            if traces.unknown is not None:
                found[index] = traces.unknown
        return found

    @cached_property
    def classification(self) -> Classification:
        """Equation and block types, condition kinds and counts, function spaces."""
        return build_classification(
            self.problem,
            self.rows,
            self.coupling,
            self._sizes,
            self.pairing,
            self.condition_traces,
        )

    @cached_property
    def suggestions(self) -> tuple[Suggestion, ...]:
        """The suggestions of every registered rule; see `analysis/suggestions`."""
        return suggest(self)

    def report(self) -> str:
        """A readable summary: the task, signatures, normalized problem, data,
        batching, classification, suggestions and diagnostics.

        Classification and suggestions are left out if the checks found an error or
        the task has no unknowns, since both assume a valid problem to solve. A task
        without equations (a learning task from data alone) has neither a normalized
        problem nor a classification to show.
        """
        equations = bool(self.problem.constraints)
        task = str(self.task).splitlines() or ["(no roles given)"]
        lines = _section(Section.TASK, task)
        lines += _section(Section.SIGNATURES, str(self.signatures).splitlines())
        if equations:
            lines += _section(Section.NORMALIZED, str(self.problem).splitlines())
        else:
            lines += _section(Section.EQUATIONS, ["none: the analysis looks at the data"])
        if self.sample_layouts:
            lines += _section(Section.DATA, str(self.sample_layouts).splitlines())
        if self.batching:
            lines += _section(Section.BATCHING, str(self.batching).splitlines())
        if self.ok and self.task.unknowns:
            if self.classifiable:
                classified = str(self.classification).splitlines()
                lines += _section(Section.CLASSIFICATION, classified)
            suggestions = [str(s) for s in self.suggestions]
            lines += _section(Section.SUGGESTIONS, suggestions or ["none"])
        diagnostics = [str(d) for d in self.diagnostics]
        lines += _section(Section.DIAGNOSTICS, diagnostics or ["none"])
        return "\n".join(lines)


def _section(title: Section, lines: list[str]) -> list[str]:
    return [title.value] + [f"  {line}" for line in lines]


# Shortcuts for a single result.


def signatures(task: Task | AnalysisContext) -> Signatures:
    """The signature of every function of the task's problem."""
    return AnalysisContext.of(task).signatures


def coupling_graph(task: Task | AnalysisContext) -> CouplingGraph:
    """The scalar coupling graph of the task's normalized problem."""
    return AnalysisContext.of(task).coupling


def split(task: Task | AnalysisContext) -> tuple[Split, ...]:
    """The operator/source split of every constraint of the normalized problem."""
    return AnalysisContext.of(task).splits


def decoupled_axes(task: Task | AnalysisContext) -> tuple[Variable, ...]:
    """Axes along which the unknowns have no differential or nonlocal coupling."""
    return AnalysisContext.of(task).decoupled_axes


def inherited_batch_axes(
    task: Task | AnalysisContext,
) -> dict[FunctionSymbol, tuple[Variable, ...]]:
    """Batch axes inherited by unknowns coupled to varying functions or sets."""
    return AnalysisContext.of(task).inherited_batch_axes


def batch_placement(task: Task | AnalysisContext) -> tuple[BatchPlacement, ...]:
    """Where each varying function enters each normalized constraint."""
    return AnalysisContext.of(task).batch_placement


def batching(task: Task | AnalysisContext) -> Batching:
    """One entry per parameter axis of `task`, ordered by axis name."""
    return AnalysisContext.of(task).batching


def sample_layouts(task: Task | AnalysisContext) -> SampleLayouts:
    """How the samples of each function of a learning task are laid out."""
    return AnalysisContext.of(task).sample_layouts


def training_modes(task: Task | AnalysisContext) -> dict[FunctionSymbol, TrainingMode]:
    """The training mode of every unknown."""
    return AnalysisContext.of(task).training_modes


def classify(task: Task | AnalysisContext) -> Classification:
    """Classify the equations, conditions and unknowns of a task."""
    return AnalysisContext.of(task).classification
