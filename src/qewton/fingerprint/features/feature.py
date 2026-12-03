"""Feature: one named, typed fact about a task."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


class FeatureError(ValueError):
    """A feature or an extractor does not keep the rules of a fingerprint."""


class FeatureKind(Enum):
    """The type of a feature's value.

    BOOL, INT, FLOAT and CATEGORY hold one value; CATEGORIES holds a set of
    categories, stored as a sorted tuple of strings.
    """

    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    CATEGORY = "category"
    CATEGORIES = "categories"

    @classmethod
    def of(cls, value: object) -> FeatureKind:
        """The kind of a value as a feature stores it (see `Feature.normalize`)."""
        if isinstance(value, bool):
            return cls.BOOL
        if isinstance(value, int):
            return cls.INT
        if isinstance(value, float):
            return cls.FLOAT
        if isinstance(value, str):
            return cls.CATEGORY
        if isinstance(value, tuple):
            return cls.CATEGORIES
        raise FeatureError(f"A feature cannot hold a {type(value).__name__}.")


@dataclass(frozen=True)
class Feature:
    """A named fact about a task: its value, its kind, why it holds and the class
    name of the extractor that found it.

    Names are dotted paths such as "data.points.fixed"; the first part is the group
    of the extractor. Values are normalized on creation (see `normalize`).
    """

    name: str
    value: Any
    kind: FeatureKind
    why: str = ""
    extractor: str = ""

    def __post_init__(self):
        if not self.name or any(not part for part in self.name.split(".")):
            raise FeatureError(f"Invalid feature name {self.name!r}.")
        object.__setattr__(self, "value", self.normalize(self.value))
        if FeatureKind.of(self.value) is not self.kind:
            raise FeatureError(
                f"Feature {self.name} is declared {self.kind.value}, "
                f"but its value {self.value!r} is {FeatureKind.of(self.value).value}."
            )

    @classmethod
    def of(cls, name: str, value: object, why: str = "", extractor: str = "") -> Feature:
        """A feature whose kind is read from its value."""
        value = cls.normalize(value)
        return cls(name, value, FeatureKind.of(value), why, extractor)

    @staticmethod
    def normalize(value: object) -> object:
        """The value in the form a feature stores it: an enum as its value if that is
        a string, else as its lower-case name; a numpy number as a Python number; a
        set, list or tuple as a sorted tuple of strings. Raises FeatureError for an
        array."""
        if isinstance(value, Enum):
            return value.value if isinstance(value.value, str) else value.name.lower()
        if isinstance(value, np.ndarray):
            raise FeatureError("A feature cannot hold an array; reduce it to a number.")
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, (set, frozenset, list, tuple)):
            return tuple(sorted(str(Feature.normalize(v)) for v in value))
        return value

    @property
    def group(self) -> str:
        """The first part of the name: the group of the extractor."""
        return self.name.split(".", 1)[0]

    def to_dict(self) -> dict[str, Any]:
        """The feature as plain JSON data."""
        value = list(self.value) if self.kind is FeatureKind.CATEGORIES else self.value
        return {
            "value": value,
            "kind": self.kind.value,
            "why": self.why,
            "extractor": self.extractor,
        }

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> Feature:
        """The feature stored by `to_dict`."""
        kind = FeatureKind(data["kind"])
        value = data["value"]
        if kind is FeatureKind.CATEGORIES:
            value = tuple(value)
        elif kind is FeatureKind.FLOAT:
            value = float(value)
        return cls(name, value, kind, data.get("why", ""), data.get("extractor", ""))

    def __str__(self) -> str:
        if self.kind is FeatureKind.CATEGORIES:
            value = ", ".join(self.value) if self.value else "none"
        else:
            value = self.value
        text = f"{self.name} = {value}"
        return f"{text}  ({self.why})" if self.why else text
