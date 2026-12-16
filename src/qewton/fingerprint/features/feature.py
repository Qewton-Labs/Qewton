"""Feature: one named, typed fact about a task."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar

import numpy as np

from qewton.config import JsonSerializable
from qewton.equations import FunctionSpace


class FeatureError(ValueError):
    """A feature or an extractor does not keep the rules of a fingerprint."""


class FeatureKind(Enum):
    """The type of a feature's value, and the Python type it is stored as.

    BOOL, INT, FLOAT and CATEGORY hold one value; CATEGORIES holds a set of
    categories, stored as a sorted tuple of strings. In order of `of`: a bool is
    also an int, so BOOL comes first.
    """

    stored: type

    BOOL = "bool", bool
    INT = "int", int
    FLOAT = "float", float
    CATEGORY = "category", str
    CATEGORIES = "categories", tuple

    def __new__(cls, value: str, stored: type):
        member = object.__new__(cls)
        member._value_ = value
        member.stored = stored
        return member

    @classmethod
    def of(cls, value: object) -> FeatureKind:
        """The kind of a value as a feature stores it (see `Feature.normalize`)."""
        for kind in cls:
            if isinstance(value, kind.stored):
                return kind
        raise FeatureError(f"A feature cannot hold a {type(value).__name__}.")

    @property
    def many(self) -> bool:
        """Whether a value of this kind holds a set of categories."""
        return self is FeatureKind.CATEGORIES

    def dump(self, value: object) -> object:
        """A stored value as plain JSON data: a set of categories as a list."""
        return list(value) if self.many else value  # type: ignore[call-overload]

    def load(self, data: object) -> object:
        """The stored value of the JSON data `dump` gave."""
        return self.stored(data)

    def shown(self, value: object) -> str:
        """A stored value as text: a set of categories as "{a, b}"."""
        if self.many:
            return "{" + ", ".join(value) + "}"  # type: ignore[call-overload]
        return str(value)

    def categories(self, value: object) -> tuple[str, ...]:
        """The categories a stored value holds: every one of a set, the one of a
        category, none for the other kinds."""
        if self.many:
            return value  # type: ignore[return-value]
        return (value,) if self is FeatureKind.CATEGORY else ()  # type: ignore[return-value]


@dataclass(frozen=True)
class Feature(JsonSerializable):
    """A named fact about a task: its value, its kind, why it holds and the class
    name of the extractor that found it.

    Names are dotted paths such as "data.points.fixed"; the first part is the group
    of the extractor. Values are normalized on creation (see `normalize`). A feature
    is saved as its JSON data (`to_dict`).
    """

    SEPARATOR: ClassVar[str] = "."

    name: str
    value: Any
    kind: FeatureKind
    why: str = ""
    extractor: str = ""

    def __post_init__(self):
        if not self.name or any(not part for part in self.name.split(self.SEPARATOR)):
            raise FeatureError(
                f"Invalid feature name {self.name!r}; a name is a dotted path of "
                'non-empty parts, the group first, e.g. "data.samples".'
            )
        object.__setattr__(self, "value", self.normalize(self.value))
        if FeatureKind.of(self.value) is not self.kind:
            raise FeatureError(
                f"Feature {self.name} is declared {self.kind.value}, "
                f"but its value {self.value!r} is {FeatureKind.of(self.value).value}."
            )

    @staticmethod
    def normalize(value: object) -> object:
        """The value in the form a feature stores it: an enum as its value if that is
        a string, else as its lower-case name; a function space as its printed name;
        a numpy number as a Python number; a set, list or tuple as a sorted tuple of
        strings. Raises FeatureError for an array."""
        if isinstance(value, Enum):
            return value.value if isinstance(value.value, str) else value.name.lower()
        if isinstance(value, FunctionSpace):
            return value.value
        if isinstance(value, np.ndarray):
            raise FeatureError("A feature cannot hold an array; reduce it to a number.")
        if isinstance(value, np.generic):
            return value.tolist()
        if isinstance(value, (set, frozenset, list, tuple)):
            return tuple(sorted(str(Feature.normalize(v)) for v in value))
        return value

    @classmethod
    def group_of(cls, path: str) -> str:
        """The first part of the dotted path `path`: the group of its feature."""
        return path.split(cls.SEPARATOR, 1)[0]

    @property
    def group(self) -> str:
        """The first part of the name: the group of the extractor."""
        return self.group_of(self.name)

    def to_dict(self) -> dict[str, Any]:
        """The feature as plain JSON data."""
        return {
            "name": self.name,
            "value": self.kind.dump(self.value),
            "kind": self.kind.value,
            "why": self.why,
            "extractor": self.extractor,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Feature:
        """The feature stored by `to_dict`. Raises FeatureError if `data` lacks the
        name, value or kind, or names an unknown kind."""
        try:
            name, value, stored_kind = data["name"], data["value"], data["kind"]
        except KeyError as missing:
            raise FeatureError(
                f"A stored feature needs the key {missing}; it has "
                f"{', '.join(map(repr, data))}."
            ) from None
        try:
            kind = FeatureKind(stored_kind)
        except ValueError:
            raise FeatureError(
                f"The stored feature {name} has the unknown kind {stored_kind!r}; the "
                f"kinds are {', '.join(repr(k.value) for k in FeatureKind)}."
            ) from None
        return cls(
            name,
            kind.load(value),
            kind,
            data.get("why", ""),
            data.get("extractor", ""),
        )

    def __str__(self) -> str:
        text = f"{self.name} = {self.kind.shown(self.value)}"
        return f"{text}  ({self.why})" if self.why else text
