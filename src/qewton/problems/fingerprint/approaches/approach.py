"""`Approach`: a way to solve or learn a task, and when it fits.

    class PcaNetApproach(Approach):
        title = "PCA Network"
        family = Family.OPERATOR_LEARNING
        component = PCANet
        requires = (Is(DataFeature.POINTS_FIXED, True),)
        prefers = (Lower(PodFeature.OUTPUTS_RANK_SHARE, good=0.05, bad=0.5, weight=3),)

Defining the class registers it in `Approach.registry`; a subclass of a registered
approach replaces it. An approach is UNSUITABLE if a requirement fails, else
SUITABLE; a suitable approach is scored by its preferences: each adds its weight
times its evidence, and one whose feature is not known adds nothing. Approaches
rank by fit, then by score.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

from qewton.config import Registered
from qewton.problems.fingerprint.approaches.conditions import Check, Condition
from qewton.problems.fingerprint.features import Fingerprint


class Family(str, Enum):
    """The kind of method an approach is."""

    CLASSICAL = "classical numerics"
    PHYSICS_INFORMED = "physics-informed learning"
    OPERATOR_LEARNING = "operator learning"
    PHYSICS_INFORMED_OPERATOR = "physics-informed operator learning"
    REGRESSION = "regression"

    def __str__(self) -> str:
        return self.value


class Fit(str, Enum):
    """Whether an approach applies to a task, the better fit first.

    Attributes:
        rank (int): 0 for the best fit; lower ranks first.
    """

    SUITABLE = "suitable"
    UNSUITABLE = "unsuitable"

    def __str__(self) -> str:
        return self.value

    @property
    def rank(self) -> int:
        return list(Fit).index(self)


@dataclass(frozen=True)
class Contribution:
    """What one preference adds to the score of an approach.

    Args:
        check: The check of the preference.
        weight: The weight of the preference.

    Attributes:
        check (Check): The check.
        weight (float): The weight.
        points (float): The weight times the evidence of the check.
    """

    check: Check
    weight: float

    @property
    def points(self) -> float:
        return self.weight * self.check.evidence

    def __str__(self) -> str:
        points = f"{self.points:+.1f}" if self.check.known else "?"
        return f"{points:>5}  {self.check.reason}"


@dataclass(frozen=True)
class Assessment:
    """How well an approach fits a fingerprint. Printed, it lists the failed
    requirements of an unsuitable approach, and the points of each preference of a
    suitable one ("?" for a feature that is not known).

    Args:
        approach: The approach.
        fit: Whether it applies.
        requirements: The check of every requirement.
        preferences: What every preference adds.

    Attributes:
        approach (type of Approach): The approach.
        fit (Fit): Whether it applies.
        requirements (tuple of Check): The checks of the requirements.
        preferences (tuple of Contribution): What the preferences add.
        score (float): The sum of the points of the preferences.
        known (int): How many preferences read features the fingerprint has.
        sort_key (tuple): Sorts the better assessments first: by fit, then by score.
    """

    approach: type[Approach]
    fit: Fit
    requirements: tuple[Check, ...]
    preferences: tuple[Contribution, ...]

    @property
    def score(self) -> float:
        return sum(p.points for p in self.preferences)

    @property
    def known(self) -> int:
        return sum(1 for p in self.preferences if p.check.known)

    @property
    def sort_key(self) -> tuple[int, float]:
        return (self.fit.rank, -self.score)

    def __str__(self) -> str:
        approach = self.approach
        component = f" ({approach.component.__name__})" if approach.component else ""
        head = f"{approach.title}{component} [{approach.family}]: {self.fit}"
        if self.fit is Fit.UNSUITABLE:
            missing = [f"  missing: {c.reason}" for c in self.requirements if not c]
            return "\n".join([head, *missing])
        if self.preferences:
            head += (
                f", score {self.score:+.1f} ({self.known} of {len(self.preferences)} "
                "preferences known)"
            )
        return "\n".join([head] + [f"  {p}" for p in self.preferences])


class Approach(Registered):
    """A way to solve or learn a task, and when it fits; see the module docstring.

    Attributes:
        title (str): The name of the approach.
        family (Family): What kind of method it is.
        component (type or None): The qewton class that implements it, a model or a
            backend.
        requires (tuple of Condition): The conditions without which it does not
            apply, each holding or not.
        prefers (tuple of Condition): The conditions under which it works well,
            graded or not, each with its weight.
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
        for condition in cls.requires:
            if condition.graded or condition.weight != 1:
                raise TypeError(
                    f"A requirement of {cls.__name__} holds or not, so it is neither "
                    f"graded nor weighted: {condition!r}. Use AtLeast or AtMost to "
                    "require a bound, and move graded or weighted conditions to "
                    "`prefers`."
                )

    @classmethod
    def assess(cls, fingerprint: Fingerprint) -> Assessment:
        """Assess this approach.

        Args:
            fingerprint: The fingerprint of a task.

        Returns:
            How well the approach fits the fingerprint.
        """
        requirements = tuple(c.check(fingerprint) for c in cls.requires)
        preferences = tuple(
            Contribution(c.check(fingerprint), c.weight) for c in cls.prefers
        )
        fit = Fit.SUITABLE if all(requirements) else Fit.UNSUITABLE
        return Assessment(cls, fit, requirements, preferences)
