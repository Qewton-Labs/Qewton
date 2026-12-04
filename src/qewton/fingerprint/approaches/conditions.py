"""Conditions on the features of a fingerprint, the building blocks of approaches.

    Is(TaskFeature.EQUATIONS, True)
    AtLeast(DataFeature.SAMPLES, 100)
    OneOf(TaskFeature.KIND, (TaskKind.FORWARD, TaskKind.INVERSE))
    Includes(EquationFeature.PDE_TYPES, PdeType.ELLIPTIC)
    Is(EquationFeature.LINEAR, True) & ~Is(EquationFeature.NONLOCAL, True)

Each condition checks a fingerprint and says why it holds or not (`Check`). A feature
the fingerprint does not have fails every condition on it, with the reason. Values
are compared the way features store them, so enums can be used directly. Conditions
combine with `&` (`AllOf`), `|` (`AnyOf`) and `~` (`Not`).

A new kind of condition is a subclass of `Condition` that implements `check`, or of
`FeatureCondition` that implements `test` on the value of one feature.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from qewton.fingerprint.features.feature import Feature, FeatureKind
from qewton.fingerprint.features.fingerprint import Fingerprint
from qewton.fingerprint.features.names import FeatureName


@dataclass(frozen=True)
class Check:
    """Whether a condition holds for a fingerprint, and why."""

    holds: bool
    reason: str

    def __bool__(self) -> bool:
        return self.holds


class Condition(ABC):
    """Something a fingerprint satisfies or not."""

    @abstractmethod
    def check(self, fingerprint: Fingerprint) -> Check:
        """Whether this condition holds for `fingerprint`, with the reason."""

    def known(self, fingerprint: Fingerprint) -> bool:
        """Whether `fingerprint` has every feature this condition reads."""
        del fingerprint
        return True

    def __and__(self, other: Condition) -> Condition:
        return AllOf((self, other))

    def __or__(self, other: Condition) -> Condition:
        return AnyOf((self, other))

    def __invert__(self) -> Condition:
        return Not(self)


@dataclass(frozen=True)
class FeatureCondition(Condition):
    """A condition on the value of one feature; subclasses implement `test` and
    `describe`."""

    feature: FeatureName

    def known(self, fingerprint: Fingerprint) -> bool:
        return self.feature in fingerprint

    def check(self, fingerprint: Fingerprint) -> Check:
        if not self.known(fingerprint):
            return Check(False, f"{self.feature} is not known for this task")
        value = fingerprint[self.feature]
        holds = self.test(value)
        reason = f"{self.feature} is {_shown(value, fingerprint.feature(self.feature))}"
        return Check(holds, reason if holds else f"{reason}, needs {self.describe()}")

    @abstractmethod
    def test(self, value: object) -> bool:
        """Whether the stored `value` of the feature fits."""

    @abstractmethod
    def describe(self) -> str:
        """What the condition asks of the value, e.g. "at least 100"."""


def _stored(value: object) -> object:
    """A value in the form features store it (enums as their values)."""
    return Feature.normalize(value)


def _shown(value: object, feature: Feature) -> str:
    if feature.kind is FeatureKind.CATEGORIES:
        return "{" + ", ".join(value) + "}" if value else "{}"  # type: ignore[arg-type]
    return str(value)


@dataclass(frozen=True)
class Is(FeatureCondition):
    """The feature equals `value` (an enum, a number, a bool or a category)."""

    value: object

    def test(self, value: object) -> bool:
        return value == _stored(self.value)

    def describe(self) -> str:
        return f"{_stored(self.value)}"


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

    def test(self, value: object) -> bool:
        return value >= self.bound  # type: ignore[operator]

    def describe(self) -> str:
        return f"at least {self.bound}"


@dataclass(frozen=True)
class AtMost(FeatureCondition):
    """The numeric feature is at most `bound`."""

    bound: float

    def test(self, value: object) -> bool:
        return value <= self.bound  # type: ignore[operator]

    def describe(self) -> str:
        return f"at most {self.bound}"


@dataclass(frozen=True)
class OneOf(FeatureCondition):
    """The feature is one of `options`."""

    options: tuple[object, ...]

    def test(self, value: object) -> bool:
        return value in {_stored(o) for o in self.options}

    def describe(self) -> str:
        return "one of " + ", ".join(str(_stored(o)) for o in self.options)


@dataclass(frozen=True)
class Includes(FeatureCondition):
    """The set of categories the feature holds includes `category`."""

    category: object

    def test(self, value: object) -> bool:
        return _stored(self.category) in value  # type: ignore[operator]

    def describe(self) -> str:
        return f"including {_stored(self.category)}"


@dataclass(frozen=True)
class Excludes(FeatureCondition):
    """The set of categories the feature holds does not include `category`."""

    category: object

    def test(self, value: object) -> bool:
        return _stored(self.category) not in value  # type: ignore[operator]

    def describe(self) -> str:
        return f"without {_stored(self.category)}"


@dataclass(frozen=True)
class AllOf(Condition):
    """Every condition in `conditions` holds."""

    conditions: tuple[Condition, ...]

    def check(self, fingerprint: Fingerprint) -> Check:
        checks = [c.check(fingerprint) for c in self.conditions]
        failed = [c for c in checks if not c]
        if failed:
            return Check(False, "; ".join(c.reason for c in failed))
        return Check(True, "; ".join(c.reason for c in checks))

    def known(self, fingerprint: Fingerprint) -> bool:
        return all(c.known(fingerprint) for c in self.conditions)


@dataclass(frozen=True)
class AnyOf(Condition):
    """At least one condition in `conditions` holds."""

    conditions: tuple[Condition, ...]

    def check(self, fingerprint: Fingerprint) -> Check:
        checks = [c.check(fingerprint) for c in self.conditions]
        held = [c for c in checks if c]
        if held:
            return Check(True, held[0].reason)
        return Check(False, " or ".join(c.reason for c in checks))

    def known(self, fingerprint: Fingerprint) -> bool:
        return all(c.known(fingerprint) for c in self.conditions)


@dataclass(frozen=True)
class Not(Condition):
    """`condition` does not hold. A feature that is not known fails `Not` too."""

    condition: Condition

    def check(self, fingerprint: Fingerprint) -> Check:
        inner = self.condition.check(fingerprint)
        if not self.condition.known(fingerprint):
            return inner
        return Check(not inner.holds, inner.reason)

    def known(self, fingerprint: Fingerprint) -> bool:
        return self.condition.known(fingerprint)
