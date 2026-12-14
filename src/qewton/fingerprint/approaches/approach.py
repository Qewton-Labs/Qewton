"""Approach: a way to solve or learn a task, and when it fits.

    class PcaNetApproach(Approach):
        title = "PCA-Net"
        family = Family.OPERATOR_LEARNING
        component = PCANet
        requires = (Is(TaskFeature.KIND, TaskKind.LEARNED_MAPPING),)
        prefers = (
            Lower(PodFeature.OUTPUTS_RANK_SHARE, good=0.05, bad=0.5, weight=3),
            Higher(DataFeature.SAMPLES, good=500, bad=50),
        )

Defining the class registers it in `Approach.registry` (see `Registered`): a subclass
of a registered approach replaces it. `assess(fingerprint)` checks every requirement
and preference. An approach is UNSUITABLE if a requirement fails, else SUITABLE; a
suitable approach is scored by its preferences: each adds its weight times its
evidence, from -weight (fails clearly) to +weight (holds clearly), and one whose
feature is not known adds nothing. Approaches rank by fit, then by score.

A suitable approach also suggests `settings`: values for the parameters of its
component (layers, modes, collocation points, ...), each read from the features
with why. They are a first guess to start from and tune, not a tuned result.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

from qewton.config import Registered
from qewton.fingerprint.approaches.conditions import Check, Condition
from qewton.fingerprint.features import Fingerprint


class Family(Enum):
    """The kind of method an approach is."""

    CLASSICAL = "classical numerics"
    PHYSICS_INFORMED = "physics-informed learning"
    OPERATOR_LEARNING = "operator learning"
    PHYSICS_INFORMED_OPERATOR = "physics-informed operator learning"
    REGRESSION = "regression"


class Fit(Enum):
    """Whether an approach applies to a task: SUITABLE if every requirement holds;
    the better fits first."""

    SUITABLE = "suitable"
    UNSUITABLE = "unsuitable"

    @property
    def rank(self) -> int:
        """0 for the best fit; lower ranks first."""
        return list(Fit).index(self)


@dataclass(frozen=True)
class Contribution:
    """What one preference adds to the score of an approach: its `weight` times the
    evidence of its `check`."""

    check: Check
    weight: float

    @property
    def points(self) -> float:
        return self.weight * self.check.evidence

    def __str__(self) -> str:
        points = f"{self.points:+.1f}" if self.check.known else "?"
        return f"{points:>5}  {self.check.reason}"


@dataclass(frozen=True)
class Setting:
    """A value an approach suggests for the parameter `name` of its component, or
    of how it is trained (e.g. its collocation points), and why. `value` is None if
    a feature it is read from is not known."""

    name: str
    value: object
    reason: str

    @classmethod
    def unknown(cls, name: str, feature: str) -> Setting:
        """The setting `name` for a fingerprint without the `feature` it is read
        from."""
        return cls(name, None, f"{feature} is not known")

    def __str__(self) -> str:
        if self.value is None:
            shown = "?"
        elif isinstance(self.value, type):
            shown = self.value.__name__
        else:
            shown = str(self.value)
        return f"{self.name} = {shown}  ({self.reason})"


@dataclass(frozen=True)
class Assessment:
    """How well `approach` fits a fingerprint: its `fit`, the check of every
    requirement, and what every preference adds to its `score`. Printed, it lists
    the missing requirements of an unsuitable approach, and the points of each
    preference of a suitable one ("?" for a feature that is not known) followed by
    its `settings`."""

    approach: type[Approach]
    fit: Fit
    requirements: tuple[Check, ...]
    preferences: tuple[Contribution, ...]
    settings: tuple[Setting, ...] = ()

    @property
    def score(self) -> float:
        """The sum of the points of the preferences."""
        return sum(p.points for p in self.preferences)

    @property
    def known(self) -> int:
        """How many preferences read features the fingerprint has."""
        return sum(1 for p in self.preferences if p.check.known)

    @property
    def sort_key(self) -> tuple[int, float]:
        """Better assessments sort first: by fit, then by score."""
        return (self.fit.rank, -self.score)

    def __str__(self) -> str:
        approach = self.approach
        component = f" ({approach.component.__name__})" if approach.component else ""
        family = approach.family.value if approach.family else ""
        head = f"{approach.title}{component} [{family}]: {self.fit.value}"
        if self.fit is Fit.UNSUITABLE:
            lines = [head] + [
                f"  missing: {c.reason}" for c in self.requirements if not c
            ]
            return "\n".join(lines)
        if self.preferences:
            head += (
                f", score {self.score:+.1f} ({self.known} of {len(self.preferences)} "
                "preferences known)"
            )
        lines = [head] + [f"  {p}" for p in self.preferences]
        if self.settings:
            lines += ["  settings:"] + [f"    {s}" for s in self.settings]
        return "\n".join(lines)


class Approach(Registered):
    """A way to solve or learn a task; see the module docstring.

    `title` names it, `family` says what kind of method it is, and `component` is the
    qewton class that implements it (a model or a backend), or None. `requires` are
    the conditions without which it does not apply, each holding or not; `prefers`
    those under which it works well, graded (`Lower`, `Higher`) or not, each with
    its weight.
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
    def settings(  # pylint: disable=unused-argument
        cls, fingerprint: Fingerprint
    ) -> tuple[Setting, ...]:
        """The values this approach suggests for the parameters of its component on
        `fingerprint`, each with why; none by default."""
        return ()

    @classmethod
    def assess(cls, fingerprint: Fingerprint) -> Assessment:
        """How well this approach fits `fingerprint`, with its settings if it is
        suitable."""
        requirements = tuple(c.check(fingerprint) for c in cls.requires)
        preferences = tuple(
            Contribution(c.check(fingerprint), c.weight) for c in cls.prefers
        )
        if not all(requirements):
            return Assessment(cls, Fit.UNSUITABLE, requirements, preferences)
        return Assessment(
            cls, Fit.SUITABLE, requirements, preferences, cls.settings(fingerprint)
        )
