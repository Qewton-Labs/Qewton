"""Conditions on the features of a fingerprint, the building blocks of approaches.

    Is(TaskFeature.EQUATIONS, True)
    AtLeast(DataFeature.SAMPLES, 100)
    OneOf(TaskFeature.DIRECTION, (Direction.FORWARD, Direction.INVERSE))
    Includes(EquationFeature.PDE_TYPES, PdeType.ELLIPTIC)
    Is(EquationFeature.INEQUALITIES, False) & ~Is(EquationFeature.NONLOCAL, True)
    Lower(PodFeature.OUTPUTS_RANK_SHARE, good=0.05, bad=0.5, weight=3)

A condition checks a fingerprint and says whether it holds, why, and how strongly
(`Check`): its evidence runs from -1 (fails clearly) to +1 (holds clearly). A
condition that holds or not has evidence +1 or -1, a graded one (`Lower`,
`Higher`) anything in between. A condition on a feature the fingerprint lacks is
not known and gives no evidence. Values are compared as features store them, so
enum members can be used directly. Conditions combine with `&` (`AllOf`), `|`
(`AnyOf`) and `~` (`Not`); `When(condition, applies)` checks a condition only where
another holds.

A condition on one feature is checked against the declaration of the feature (see
`FeatureName`) when it is made: `AtLeast`, `AtMost`, `Lower` and `Higher` need a
number, `Includes` and `Excludes` a set of categories, `Is` and `OneOf` a single
value, and a category must be one of the choices of the feature.

A new kind of condition subclasses `Condition` and implements `check`, or
subclasses `FeatureCondition` and implements `test` and `describe` on the value of
one feature; a graded one subclasses `Graded`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from enum import Enum
from numbers import Real
from typing import ClassVar

from qewton.problems.fingerprint.features import (
    Feature,
    FeatureKind,
    FeatureName,
    Fingerprint,
)


class Outcome(Enum):
    """Whether a condition holds for a fingerprint, fails, or is not known because
    the fingerprint lacks a feature the condition reads.

    Attributes:
        evidence (float): The evidence of the outcome of a condition that is not
            graded: +1, -1 or 0.
    """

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
        """The outcome of a condition that is known.

        Args:
            holds: Whether the condition holds.

        Returns:
            HOLDS or FAILS.
        """
        return cls.HOLDS if holds else cls.FAILS


@dataclass(frozen=True)
class Check:
    """The outcome of a condition on a fingerprint, how strongly and why; made by
    `of` or `unknown`. True if the condition holds.

    Args:
        outcome: Whether the condition holds.
        reason: Why, e.g. "data.samples is 400".
        evidence: How strongly, from -1 (fails clearly) to +1 (holds clearly); 0 if
            not known.

    Attributes:
        outcome (Outcome): Whether the condition holds.
        reason (str): Why.
        evidence (float): How strongly.
        holds (bool): Whether the condition holds.
        known (bool): Whether the fingerprint has every feature the condition reads.
    """

    outcome: Outcome
    reason: str
    evidence: float

    @classmethod
    def of(cls, holds: bool, reason: str, evidence: float | None = None) -> Check:
        """The check of a condition that is known.

        Args:
            holds: Whether the condition holds.
            reason: Why.
            evidence: How strongly; by default that of the outcome, +1 or -1.

        Returns:
            The check.
        """
        outcome = Outcome.of(holds)
        return cls(outcome, reason, outcome.evidence if evidence is None else evidence)

    @classmethod
    def unknown(cls, reason: str) -> Check:
        """The check of a condition that reads a feature the fingerprint lacks.

        Args:
            reason: Which feature is missing.

        Returns:
            The check, with no evidence.
        """
        return cls(Outcome.UNKNOWN, reason, Outcome.UNKNOWN.evidence)

    @property
    def holds(self) -> bool:
        return self.outcome is Outcome.HOLDS

    @property
    def known(self) -> bool:
        return self.outcome is not Outcome.UNKNOWN

    def __bool__(self) -> bool:
        return self.holds


@dataclass(frozen=True)
class Condition(ABC):
    """Something a fingerprint satisfies or not.

    Args:
        weight: As a preference of an approach, the factor of its evidence in the
            score of the approach; positive.

    Attributes:
        weight (float): The factor of its evidence.
        graded (bool): Whether its evidence may lie between -1 and +1.

    Raises:
        ValueError: For a weight that is not a positive number.
    """

    weight: float = field(default=1.0, kw_only=True)

    def __post_init__(self):
        if isinstance(self.weight, bool) or not isinstance(self.weight, Real):
            raise ValueError(
                f"The weight of a condition is a number, got {self.weight!r}."
            )
        if self.weight <= 0:
            raise ValueError(f"The weight of a condition is positive, got {self.weight}.")

    @abstractmethod
    def check(self, fingerprint: Fingerprint) -> Check:
        """Check the condition.

        Args:
            fingerprint: The fingerprint.

        Returns:
            Whether the condition holds for the fingerprint, how strongly and why.
        """

    @property
    def graded(self) -> bool:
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
    `describe`, and set `kinds` and `values` to have the condition checked against
    the feature.

    Args:
        feature: The feature, a member of a `FeatureName` enum.
        weight: See `Condition`.

    Attributes:
        feature (FeatureName): The feature.

    Raises:
        TypeError: For a feature that is no `FeatureName` member, or not of one of
            `kinds`.
        FeatureError: For a value outside the choices of the feature.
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
        name.check_choices(self.values())

    def values(self) -> tuple[object, ...]:
        """The values the condition compares with.

        Returns:
            The values, as features store them.
        """
        return ()

    def check(self, fingerprint: Fingerprint) -> Check:
        if self.feature not in fingerprint:
            return Check.unknown(f"{self.feature} is not known for this task")
        return self.check_value(fingerprint[self.feature])

    def check_value(self, value: object) -> Check:
        """Check the stored value of the feature.

        Args:
            value: The value.

        Returns:
            Whether it fits, and why.
        """
        holds = self.test(value)
        reason = f"{self.feature} is {self.feature.kind.text(value)}"
        return Check.of(holds, reason if holds else f"{reason}, needs {self.describe()}")

    @abstractmethod
    def test(self, value: object) -> bool:
        """Whether the stored value of the feature fits.

        Args:
            value: The value.

        Returns:
            Whether it fits.
        """

    @abstractmethod
    def describe(self) -> str:
        """What the condition asks of the value, e.g. "at least 100".

        Returns:
            The text.
        """


@dataclass(frozen=True)
class Is(FeatureCondition):
    """The feature equals a value.

    Args:
        feature: See `FeatureCondition`.
        value: An enum member, a number, a bool or a category.
        weight: See `Condition`.

    Attributes:
        value: The value.
    """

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
    """The numeric feature is at least a bound.

    Args:
        feature: See `FeatureCondition`.
        bound: The bound.
        weight: See `Condition`.

    Attributes:
        bound (float): The bound.
    """

    bound: float
    kinds: ClassVar[frozenset[FeatureKind]] = NUMBERS

    def test(self, value: object) -> bool:
        return value >= self.bound  # type: ignore[operator]

    def describe(self) -> str:
        return f"at least {self.bound}"


@dataclass(frozen=True)
class AtMost(FeatureCondition):
    """The numeric feature is at most a bound.

    Args:
        feature: See `FeatureCondition`.
        bound: The bound.
        weight: See `Condition`.

    Attributes:
        bound (float): The bound.
    """

    bound: float
    kinds: ClassVar[frozenset[FeatureKind]] = NUMBERS

    def test(self, value: object) -> bool:
        return value <= self.bound  # type: ignore[operator]

    def describe(self) -> str:
        return f"at most {self.bound}"


@dataclass(frozen=True)
class OneOf(FeatureCondition):
    """The feature is one of some values.

    Args:
        feature: See `FeatureCondition`.
        options: The values.
        weight: See `Condition`.

    Attributes:
        options (tuple): The values.
    """

    options: tuple[object, ...]
    kinds: ClassVar[frozenset[FeatureKind]] = SINGLE

    def values(self) -> tuple[object, ...]:
        return tuple(Feature.normalize(o) for o in self.options)

    def test(self, value: object) -> bool:
        return value in self.values()

    def describe(self) -> str:
        return "one of " + ", ".join(str(v) for v in self.values())


@dataclass(frozen=True)
class Includes(FeatureCondition):
    """The categories the feature holds include a category.

    Args:
        feature: See `FeatureCondition`.
        category: The category.
        weight: See `Condition`.

    Attributes:
        category: The category.
    """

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
    """The categories the feature holds do not include a category.

    Args:
        feature: See `FeatureCondition`.
        category: The category.
        weight: See `Condition`.

    Attributes:
        category: The category.
    """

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
    at `bad` or beyond, and linear in between, in the value or in its logarithm. It
    holds if the value is closer to `good` than to `bad`. `Lower` and `Higher` say
    which way is good.

    Args:
        feature: See `FeatureCondition`.
        good: The value from which on the evidence is +1.
        bad: The value from which on the evidence is -1.
        log: Whether the evidence is linear in the logarithm of the value; by
            default if `good` and `bad` are positive and a factor of 10 or more
            apart, as for sample counts.
        weight: See `Condition`.

    Attributes:
        good (float): The value of evidence +1.
        bad (float): The value of evidence -1.
        log (bool or None): As given.
        logarithmic (bool): Whether the evidence is linear in the logarithm.

    Raises:
        TypeError: For a `good` or `bad` that is no number.
        ValueError: For `good` on the wrong side of `bad`, or a log scale with a
            bound that is not positive.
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
        if self.log is not None:
            return self.log
        low, high = sorted((self.good, self.bad))
        return low > 0 and high >= 10 * low

    def grade(self, value: float) -> float:
        """The evidence of a value.

        Args:
            value: The value of the feature.

        Returns:
            From -1 at `bad` to +1 at `good`.
        """
        scale = (
            (lambda v: math.log(max(v, 1e-300))) if self.logarithmic else (lambda v: v)
        )
        position = (scale(value) - scale(self.bad)) / (scale(self.good) - scale(self.bad))
        return 2.0 * min(1.0, max(0.0, position)) - 1.0

    def test(self, value: object) -> bool:
        return self.grade(value) > 0  # type: ignore[arg-type]

    def check_value(self, value: object) -> Check:
        evidence = self.grade(value)  # type: ignore[arg-type]
        reason = f"{self.feature} is {self.feature.kind.text(value)} ({self.describe()})"
        return Check.of(evidence > 0, reason, evidence)

    def describe(self) -> str:
        better, worse = ("less", "more") if self.lower else ("more", "less")
        return f"good at {self.good} or {better}, bad at {self.bad} or {worse}"


@dataclass(frozen=True)
class Lower(Graded):
    """Lower values of the numeric feature are better (see `Graded`)."""

    lower: ClassVar[bool] = True


@dataclass(frozen=True)
class Higher(Graded):
    """Higher values of the numeric feature are better (see `Graded`)."""

    lower: ClassVar[bool] = False


@dataclass(frozen=True)
class Combination(Condition, ABC):
    """Several conditions combined into one, checked from the checks of its parts;
    graded if a part is.

    Args:
        conditions: The parts, without weights.
        weight: See `Condition`.

    Attributes:
        conditions (tuple of Condition): The parts.

    Raises:
        ValueError: For a part with a weight; the weight is set on the combination.
    """

    conditions: tuple[Condition, ...]

    def __post_init__(self):
        super().__post_init__()
        _check_unweighted(self, self.conditions)

    @property
    def graded(self) -> bool:
        return any(c.graded for c in self.conditions)


@dataclass(frozen=True)
class AllOf(Combination):
    """Every part holds; the evidence is the weakest. A part that fails decides even
    if another is not known."""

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
    """At least one part holds; the evidence is the strongest. A part that holds
    decides even if another is not known."""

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
    """A condition does not hold; the evidence is the opposite of its own. A
    condition that is not known stays not known.

    Args:
        condition: The condition.
        weight: See `Condition`.

    Attributes:
        condition (Condition): The condition.
    """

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
    """A condition where another holds. Where that one fails or is not known, the
    condition does not apply and gives no evidence.

        When(AllOf(SAME_MATRIX), AtLeast(GeometryFeature.DIM, 3), weight=2)

    Args:
        condition: The condition, without a weight.
        applies: Where it applies, without a weight.
        weight: See `Condition`.

    Attributes:
        condition (Condition): The condition.
        applies (Condition): Where it applies.

    Raises:
        ValueError: For a part with a weight; the weight is set on `When`.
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
    # The reasons of the checks, each once.
    return separator.join(dict.fromkeys(c.reason for c in checks))


def _check_unweighted(owner: Condition, parts: tuple[Condition, ...]) -> None:
    weighted = [c for c in parts if c.weight != 1]
    if weighted:
        raise ValueError(
            f"Set the weight on the {type(owner).__name__}, not on its parts: "
            f"{weighted[0]!r}."
        )
