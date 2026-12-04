"""Approach: a way to solve or learn a task, and when it fits.

    class PinnWithFcn(Approach):
        title = "PINN with a fully connected network"
        family = Family.PHYSICS_INFORMED
        component = FCN
        requires = (Is(TaskFeature.EQUATIONS, True), Has(EquationFeature.CONSTRAINTS))
        prefers = (Is(EquationFeature.INEQUALITIES, False),)

Defining the class registers it in `Approach.registry` (see `Registered`): a subclass
of a registered approach replaces it. `assess(fingerprint)` checks every requirement
and preference and gives a `Fit`: UNSUITABLE if a requirement fails, GOOD if every
preference holds as well, POSSIBLE otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

from qewton.equations.registry import Registered
from qewton.fingerprint.approaches.conditions import Check, Condition
from qewton.fingerprint.features.fingerprint import Fingerprint


class Family(Enum):
    """The kind of method an approach is."""

    CLASSICAL = "classical numerics"
    PHYSICS_INFORMED = "physics-informed learning"
    OPERATOR_LEARNING = "operator learning"
    PHYSICS_INFORMED_OPERATOR = "physics-informed operator learning"
    REGRESSION = "regression"


class Fit(Enum):
    """How well an approach fits a task, best first."""

    GOOD = "good fit"
    POSSIBLE = "possible"
    UNSUITABLE = "unsuitable"

    @property
    def rank(self) -> int:
        """0 for the best fit; lower ranks first."""
        return list(Fit).index(self)


@dataclass(frozen=True)
class Assessment:
    """How well `approach` fits a fingerprint: its `fit`, and the check of every
    requirement and preference. Printed, it lists the missing requirements of an
    unsuitable approach, and the preferences (+ held, - not) of any other."""

    approach: type[Approach]
    fit: Fit
    requirements: tuple[Check, ...]
    preferences: tuple[Check, ...]

    @property
    def preferred(self) -> int:
        """How many preferences hold."""
        return sum(1 for check in self.preferences if check)

    @property
    def sort_key(self) -> tuple[int, int]:
        """Better assessments sort first: by fit, then by preferences held."""
        return (self.fit.rank, -self.preferred)

    def __str__(self) -> str:
        approach = self.approach
        component = f" ({approach.component.__name__})" if approach.component else ""
        family = approach.family.value if approach.family else ""
        lines = [f"{approach.title}{component} [{family}]: {self.fit.value}"]
        if self.fit is Fit.UNSUITABLE:
            lines += [f"  missing: {c.reason}" for c in self.requirements if not c]
        else:
            lines += [f"  {'+' if c else '-'} {c.reason}" for c in self.preferences]
        return "\n".join(lines)


class Approach(Registered):
    """A way to solve or learn a task; see the module docstring.

    `title` names it, `family` says what kind of method it is, and `component` is the
    qewton class that implements it (a model or a backend), or None. `requires` are
    the conditions without which it does not apply; `prefers` those under which it
    works well.
    """

    registry: ClassVar[dict[str, type[Approach]]] = {}

    title: ClassVar[str] = ""
    family: ClassVar[Family | None] = None
    component: ClassVar[type | None] = None
    requires: ClassVar[tuple[Condition, ...]] = ()
    prefers: ClassVar[tuple[Condition, ...]] = ()

    @classmethod
    def _validate(cls, others: dict[str, type]) -> None:
        if not cls.title:
            raise TypeError(f"The approach {cls.__name__} needs a `title`.")
        if not isinstance(cls.family, Family):
            raise TypeError(f"The approach {cls.__name__} needs a `family`.")
        conditions = cls.requires + cls.prefers
        if not all(isinstance(c, Condition) for c in conditions):
            raise TypeError(f"{cls.__name__}.requires and .prefers must hold Conditions.")

    @classmethod
    def assess(cls, fingerprint: Fingerprint) -> Assessment:
        """How well this approach fits `fingerprint`."""
        requirements = tuple(c.check(fingerprint) for c in cls.requires)
        preferences = tuple(c.check(fingerprint) for c in cls.prefers)
        if not all(requirements):
            fit = Fit.UNSUITABLE
        elif all(preferences):
            fit = Fit.GOOD
        else:
            fit = Fit.POSSIBLE
        return Assessment(cls, fit, requirements, preferences)
