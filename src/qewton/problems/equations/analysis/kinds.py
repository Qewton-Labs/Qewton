"""`KindAnalysis`: which constraints are equations and which are conditions."""

from __future__ import annotations

from enum import Enum

from qewton.config.variables import Variable
from qewton.problems.equations.analysis.normal_forms import NormalizationAnalysis
from qewton.problems.equations.analysis.report import (
    Analysis,
    Report,
    numbers_text,
)
from qewton.problems.equations.geometry import SetNode
from qewton.problems.equations.problem import Eq, Relation


class ConstraintKind(str, Enum):
    """What a constraint is, by the set it holds on.

    - BULK: on a set of full dimension, e.g. Omega × I.
    - BOUNDARY: on a boundary or a part of one, e.g. Gamma_D × I, or at a fixed
      value of a spatial coordinate.
    - INITIAL: at a fixed time, e.g. Omega × {t = 0}.
    - INTERFACE: on a set of lower dimension inside, e.g. an interface between
      subdomains.
    - GLOBAL: without a set, e.g. ∫ p = 0.
    """

    BULK = "bulk"
    BOUNDARY = "boundary"
    INITIAL = "initial"
    INTERFACE = "interface"
    GLOBAL = "global"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def of(cls, holds_on: SetNode | None, time: Variable | None) -> ConstraintKind:
        """The kind of a constraint that holds on `holds_on`.

        Args:
            holds_on: Its set; None for a constraint that holds globally.
            time: The time coordinate of the problem, or None.

        Returns:
            ConstraintKind: The kind.
        """
        if holds_on is None:
            return cls.GLOBAL
        if time is not None and time in holds_on.sliced_coordinates:
            return cls.INITIAL
        if holds_on.on_boundary or holds_on.sliced_coordinates:
            return cls.BOUNDARY
        if holds_on.codim > 0:
            return cls.INTERFACE
        return cls.BULK


class KindAnalysis(Analysis):
    """The kind of every constraint (see `ConstraintKind`) and its relation in
    normal form.

    Attributes:
        kinds (tuple of ConstraintKind): One per constraint, in order.
        relations (tuple of Relation): One per constraint, in order: `Eq`, `Le`
            (an inequality, also one written with ≥) or `Complementary`.
    """

    title = "constraint kinds"

    def __init__(self, report: Report):
        super().__init__(report)
        forms = report[NormalizationAnalysis].forms
        time = self.task.problem.time
        self.kinds = tuple(ConstraintKind.of(f.holds_on, time) for f in forms)
        self.relations: tuple[Relation, ...] = tuple(f.relation for f in forms)

    def of_kind(self, kind: ConstraintKind) -> tuple[int, ...]:
        """The indices of the constraints of a kind.

        Args:
            kind: The kind.

        Returns:
            tuple of int: The indices, from 0.
        """
        return tuple(i for i, found in enumerate(self.kinds) if found is kind)

    def __str__(self) -> str:
        lines = [
            f"{kind}: {numbers_text(self.of_kind(kind))}"
            for kind in ConstraintKind
            if self.of_kind(kind)
        ]
        for relation in dict.fromkeys(self.relations):
            if relation is not Eq:
                found = [i for i, r in enumerate(self.relations) if r is relation]
                lines.append(f"{relation.symbol}: {numbers_text(found)}")
        return "\n".join(lines)
