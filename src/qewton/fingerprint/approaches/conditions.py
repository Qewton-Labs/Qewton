"""Conditions on the features of a fingerprint, the building blocks of approaches.

    Is(TaskFeature.EQUATIONS, True)
    AtLeast(DataFeature.SAMPLES, 100)
    OneOf(TaskFeature.KIND, (TaskKind.FORWARD, TaskKind.INVERSE))
    Includes(EquationFeature.PDE_TYPES, PdeType.ELLIPTIC)
    Is(EquationFeature.LINEAR, True) & ~Is(EquationFeature.NONLOCAL, True)
    Lower(PodFeature.OUTPUTS_RANK_SHARE, good=0.05, bad=0.5, weight=3)

Each condition checks a fingerprint and says why it holds or not (`Check`), and how
strongly: its evidence runs from -1 (fails clearly) to +1 (holds clearly). A
condition that holds or not has evidence +1 or -1; a graded one (`Lower`, `Higher`)
anything in between. A feature the fingerprint does not have fails every condition
on it, with the reason, and gives no evidence (0). Values are compared the way
features store them, so enums can be used directly. Conditions combine with `&`
(`AllOf`), `|` (`AnyOf`) and `~` (`Not`); `When(condition, applies)` checks a
condition only where another holds, e.g. a preference that matters in 3D only.

As a preference of an approach, a condition adds its `weight` times its evidence to
the approach's score (see `Approach`); the weight of a combination is set on the
combination, e.g. `AllOf((a, b), weight=2)`. Requirements hold or not, so they are
neither graded nor weighted.

A condition on one feature is checked against what the feature declares (see
`FeatureName`) when it is made: `AtLeast`, `AtMost`, `Lower` and `Higher` need a
number, `Includes` and `Excludes` a set of categories, `Is` and `OneOf` a single
value, and a category must be one of the feature's choices. A mistake raises a
TypeError or ValueError at once.

A new kind of condition is a subclass of `Condition` that implements `check`, of
`Combination` that combines the checks of its parts, or of `FeatureCondition` that
implements `test` on the value of one feature (and sets `kinds` and `values` to have
it checked the same way); a graded one subclasses `Graded`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from enum import Enum
from numbers import Real
from typing import ClassVar

from qewton.fingerprint.features import Feature, FeatureKind, FeatureName, Fingerprint


class Outcome(Enum):
    """Whether a condition holds for a fingerprint: it holds, it fails, or it is not
    known because the fingerprint lacks a feature the condition reads. `evidence` is
    the evidence of a condition that holds or fails outright."""

    evidence: float

    HOLDS = "holds", 1.0
    FAILS = "fails", -1.0
    UNKNOWN = "unknown", 0.0

    def __new__(cls, value: str, evidence: float):
        member = object.__new__(cls)
        member._value_ = value
        member.evidence = evidence
        return member

    @classmethod
    def of(cls, holds: bool) -> Outcome:
        """HOLDS or FAILS."""
        return cls.HOLDS if holds else cls.FAILS


@dataclass(frozen=True)
class Check:
    """The `outcome` of a condition on a fingerprint, how strongly, and why.

    `evidence` runs from -1 (fails clearly) to +1 (holds clearly); it is 0 for an
    outcome that is not known. Made by `of` or `unknown`.
    """

    outcome: Outcome
    reason: str
    evidence: float

    @classmethod
    def of(cls, holds: bool, reason: str, evidence: float | None = None) -> Check:
        """The check of a condition that holds or not, with `evidence`; by default
        that of the outcome, +1 or -1."""
        outcome = Outcome.of(holds)
        return cls(outcome, reason, outcome.evidence if evidence is None else evidence)

    @classmethod
    def unknown(cls, reason: str) -> Check:
        """The check of a condition that reads a feature the fingerprint lacks."""
        return cls(Outcome.UNKNOWN, reason, Outcome.UNKNOWN.evidence)

    @property
    def holds(self) -> bool:
        return self.outcome is Outcome.HOLDS

    @property
    def known(self) -> bool:
        """Whether the fingerprint has every feature the condition reads."""
        return self.outcome is not Outcome.UNKNOWN

    def __bool__(self) -> bool:
        return self.holds


@dataclass(frozen=True)
class Condition(ABC):
    """Something a fingerprint satisfies or not; as a preference, `weight` scales
    what its evidence adds to an approach's score."""

    weight: float = field(default=1.0, kw_only=True)

    def __post_init__(self):
        if (
            isinstance(self.weight, bool)
            or not isinstance(self.weight, Real)
            or self.weight <= 0
        ):
            raise ValueError(
                f"The weight of a condition is a positive number, got {self.weight!r}."
            )

    @abstractmethod
    def check(self, fingerprint: Fingerprint) -> Check:
        """Whether this condition holds for `fingerprint`, with the reason."""

    @property
    def graded(self) -> bool:
        """Whether the evidence may lie between -1 and +1."""
        return False

    def __and__(self, other: Condition) -> Condition:
        return AllOf((self, other))

    def __or__(self, other: Condition) -> Condition:
        return AnyOf((self, other))

    def __invert__(self) -> Condition:
        return Not(self, weight=self.weight)


ALL_KINDS = frozenset(FeatureKind)
NUMBERS = frozenset({FeatureKind.INT, FeatureKind.FLOAT})
SINGLE = ALL_KINDS - {FeatureKind.CATEGORIES}
SETS = frozenset({FeatureKind.CATEGORIES})


@dataclass(frozen=True)
class FeatureCondition(Condition):
    """A condition on the value of one feature; subclasses implement `test` and
    `describe`.

    `kinds` are the kinds of feature the condition applies to; `values` gives the
    values it compares with, which must be among the feature's choices.
    """

    feature: FeatureName
    kinds: ClassVar[frozenset[FeatureKind]] = ALL_KINDS

    def __post_init__(self):
        super().__post_init__()
        name = self.feature
        if not isinstance(name, FeatureName):
            raise TypeError(
                f"{type(self).__name__} needs a member of a FeatureName enum, got "
                f"{name!r}."
            )
        if name.kind not in self.kinds:
            allowed = ", ".join(sorted(k.value for k in self.kinds))
            raise TypeError(
                f"{type(self).__name__} applies to {allowed} features; {name} is "
                f"{name.kind.value}."
            )
        name.check_values(self.values())

    def values(self) -> tuple[object, ...]:
        """The values the condition compares with, as features store them."""
        return ()

    def check(self, fingerprint: Fingerprint) -> Check:
        if self.feature not in fingerprint:
            return Check.unknown(f"{self.feature} is not known for this task")
        return self.check_value(fingerprint[self.feature])

    def check_value(self, value: object) -> Check:
        """The check of the stored `value` of the feature."""
        holds = self.test(value)
        reason = f"{self.feature} is {self.shown(value)}"
        return Check.of(holds, reason if holds else f"{reason}, needs {self.describe()}")

    def shown(self, value: object) -> str:
        """The stored `value` of the feature as text."""
        return self.feature.kind.shown(value)

    @abstractmethod
    def test(self, value: object) -> bool:
        """Whether the stored `value` of the feature fits."""

    @abstractmethod
    def describe(self) -> str:
        """What the condition asks of the value, e.g. "at least 100"."""


@dataclass(frozen=True)
class Is(FeatureCondition):
    """The feature equals `value` (an enum, a number, a bool or a category)."""

    value: object
    kinds: ClassVar[frozenset[FeatureKind]] = SINGLE

    def values(self) -> tuple[object, ...]:
        return (Feature.normalize(self.value),)

    def test(self, value: object) -> bool:
        return value == Feature.normalize(self.value)

    def describe(self) -> str:
        return f"{Feature.normalize(self.value)}"


@dataclass(frozen=True)
class Has(FeatureCondition):
    """The feature is true, nonzero or not empty."""

    def test(self, value: object) -> bool:
        return bool(value)

    def describe(self) -> str:
        return "to be true, nonzero or not empty"


@dataclass(frozen=True)
class AtLeast(FeatureCondition):
    """The numeric feature is at least `bound`."""

    bound: float
    kinds: ClassVar[frozenset[FeatureKind]] = NUMBERS

    def test(self, value: object) -> bool:
        return value >= self.bound  # type: ignore[operator]

    def describe(self) -> str:
        return f"at least {self.bound}"


@dataclass(frozen=True)
class AtMost(FeatureCondition):
    """The numeric feature is at most `bound`."""

    bound: float
    kinds: ClassVar[frozenset[FeatureKind]] = NUMBERS

    def test(self, value: object) -> bool:
        return value <= self.bound  # type: ignore[operator]

    def describe(self) -> str:
        return f"at most {self.bound}"


@dataclass(frozen=True)
class OneOf(FeatureCondition):
    """The feature is one of `options`."""

    options: tuple[object, ...]
    kinds: ClassVar[frozenset[FeatureKind]] = SINGLE

    def values(self) -> tuple[object, ...]:
        return tuple(Feature.normalize(o) for o in self.options)

    def test(self, value: object) -> bool:
        return value in {Feature.normalize(o) for o in self.options}

    def describe(self) -> str:
        return "one of " + ", ".join(str(Feature.normalize(o)) for o in self.options)


@dataclass(frozen=True)
class Includes(FeatureCondition):
    """The set of categories the feature holds includes `category`."""

    category: object
    kinds: ClassVar[frozenset[FeatureKind]] = SETS

    def values(self) -> tuple[object, ...]:
        return (Feature.normalize(self.category),)

    def test(self, value: object) -> bool:
        return Feature.normalize(self.category) in value  # type: ignore[operator]

    def describe(self) -> str:
        return f"including {Feature.normalize(self.category)}"


@dataclass(frozen=True)
class Excludes(FeatureCondition):
    """The set of categories the feature holds does not include `category`."""

    category: object
    kinds: ClassVar[frozenset[FeatureKind]] = SETS

    def values(self) -> tuple[object, ...]:
        return (Feature.normalize(self.category),)

    def test(self, value: object) -> bool:
        return Feature.normalize(self.category) not in value  # type: ignore[operator]

    def describe(self) -> str:
        return f"without {Feature.normalize(self.category)}"


@dataclass(frozen=True)
class Graded(FeatureCondition):
    """A graded preference on a numeric feature: evidence +1 at `good` or beyond, -1
    at `bad` or beyond, and in between linear in the value, or in its logarithm if
    `log`. By default `log` is used when `good` and `bad` are positive and a factor
    of 10 or more apart, as for sample counts. It holds if the evidence is positive,
    that is if the value is closer to `good` than to `bad`.

    `Lower` and `Higher` say which way is good; a subclass sets `lower`.
    """

    good: float
    bad: float
    log: bool | None = field(default=None, kw_only=True)
    kinds: ClassVar[frozenset[FeatureKind]] = NUMBERS
    lower: ClassVar[bool] = True

    def __post_init__(self):
        super().__post_init__()
        name = type(self).__name__
        if not all(
            isinstance(v, Real) and not isinstance(v, bool) for v in (self.good, self.bad)
        ):
            raise TypeError(f"{name} needs numbers for `good` and `bad`.")
        if (self.good < self.bad) is not self.lower or self.good == self.bad:
            relation = "below" if self.lower else "above"
            raise ValueError(
                f"{name} needs `good` {relation} `bad`, got good={self.good}, "
                f"bad={self.bad}."
            )
        if self.log and min(self.good, self.bad) <= 0:
            raise ValueError(f"{name} on a log scale needs positive `good` and `bad`.")

    @property
    def graded(self) -> bool:
        return True

    @property
    def logarithmic(self) -> bool:
        """Whether the evidence is linear in the logarithm of the value."""
        if self.log is not None:
            return self.log
        low, high = sorted((self.good, self.bad))
        return low > 0 and high >= 10 * low

    def grade(self, value: float) -> float:
        """The evidence of `value`, from -1 at `bad` to +1 at `good`."""
        scale = (
            (lambda v: math.log(max(v, 1e-300))) if self.logarithmic else (lambda v: v)
        )
        position = (scale(value) - scale(self.bad)) / (scale(self.good) - scale(self.bad))
        return 2.0 * min(1.0, max(0.0, position)) - 1.0

    def test(self, value: object) -> bool:
        return self.grade(value) > 0  # type: ignore[arg-type]

    def check_value(self, value: object) -> Check:
        evidence = self.grade(value)  # type: ignore[arg-type]
        reason = f"{self.feature} is {self.shown(value)} ({self.describe()})"
        return Check.of(evidence > 0, reason, evidence)

    def describe(self) -> str:
        better, worse = ("less", "more") if self.lower else ("more", "less")
        return f"good at {self.good} or {better}, bad at {self.bad} or {worse}"


@dataclass(frozen=True)
class Lower(Graded):
    """Lower values of the numeric feature are better: +1 at `good` or below, -1 at
    `bad` or above (see `Graded`)."""

    lower: ClassVar[bool] = True


@dataclass(frozen=True)
class Higher(Graded):
    """Higher values of the numeric feature are better: +1 at `good` or above, -1 at
    `bad` or below (see `Graded`)."""

    lower: ClassVar[bool] = False


@dataclass(frozen=True)
class Combination(Condition, ABC):
    """Several `conditions` combined into one, checked from the checks of its parts
    (`AllOf`, `AnyOf`); it is graded if a part is. A weight is set on the
    combination, not on its parts."""

    conditions: tuple[Condition, ...]

    def __post_init__(self):
        super().__post_init__()
        _check_unweighted(self, self.conditions)

    @property
    def graded(self) -> bool:
        return any(c.graded for c in self.conditions)


@dataclass(frozen=True)
class AllOf(Combination):
    """Every condition in `conditions` holds; the evidence is the weakest. A part
    that fails decides even if another part is not known."""

    def check(self, fingerprint: Fingerprint) -> Check:
        checks = [c.check(fingerprint) for c in self.conditions]
        known = [c for c in checks if c.known]
        failed = [c for c in checks if not c]
        weakest = min((c.evidence for c in known), default=0.0)
        if any(not c for c in known):
            return Check.of(False, _joined(failed, "; "), weakest)
        if failed:
            return Check.unknown(_joined(failed, "; "))
        return Check.of(True, _joined(checks, "; "), weakest)


@dataclass(frozen=True)
class AnyOf(Combination):
    """At least one condition in `conditions` holds; the evidence is the strongest.
    A part that holds decides even if another part is not known."""

    def check(self, fingerprint: Fingerprint) -> Check:
        checks = [c.check(fingerprint) for c in self.conditions]
        known = [c for c in checks if c.known]
        strongest = max((c.evidence for c in known), default=0.0)
        held = [c for c in checks if c]
        if held:
            return Check.of(True, held[0].reason, strongest)
        reason = _joined(checks, " or ")
        if len(known) < len(checks):
            return Check.unknown(reason)
        return Check.of(False, reason, strongest)


@dataclass(frozen=True)
class Not(Condition):
    """`condition` does not hold; the evidence is the opposite of its own. A feature
    that is not known fails `Not` too."""

    condition: Condition

    def check(self, fingerprint: Fingerprint) -> Check:
        inner = self.condition.check(fingerprint)
        if not inner.known:
            return inner
        return Check.of(not inner.holds, inner.reason, -inner.evidence)

    @property
    def graded(self) -> bool:
        return self.condition.graded


@dataclass(frozen=True)
class When(Condition):
    """`condition`, where `applies` holds. Where `applies` fails or is not known
    the condition does not apply: it gives no evidence, as for a feature the
    fingerprint does not have. A weight is set on `When`, not on its parts.

        When(SAME_MATRIX, AtLeast(GeometryFeature.DIM, 3), weight=2)
    """

    condition: Condition
    applies: Condition

    def __post_init__(self):
        super().__post_init__()
        _check_unweighted(self, (self.condition, self.applies))

    def check(self, fingerprint: Fingerprint) -> Check:
        scope = self.applies.check(fingerprint)
        if not scope.holds:
            return Check.unknown(f"does not apply: {scope.reason}")
        inner = self.condition.check(fingerprint)
        return replace(inner, reason=f"{scope.reason}: {inner.reason}")

    @property
    def graded(self) -> bool:
        return self.condition.graded


def _joined(checks: list[Check], separator: str) -> str:
    """The reasons of `checks`, each once, joined by `separator`."""
    return separator.join(dict.fromkeys(c.reason for c in checks))


def _check_unweighted(owner: Condition, parts: tuple[Condition, ...]) -> None:
    """Raise a ValueError if one of `parts` of the condition `owner` has a weight:
    the weight is set on `owner`."""
    weighted = [c for c in parts if c.weight != 1]
    if weighted:
        raise ValueError(
            f"Set the weight on the {type(owner).__name__}, not on its parts: "
            f"{weighted[0]!r}."
        )
