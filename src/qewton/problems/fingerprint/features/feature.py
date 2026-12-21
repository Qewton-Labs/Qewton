"""`Feature`, one named fact about a task, and `FeatureKind`, the type of its value."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar

import numpy as np

from qewton.config import JsonSerializable


class FeatureError(ValueError):
    """A feature, a feature name or an extractor that breaks the rules of a
    fingerprint."""


class FeatureKind(Enum):
    """The type of the value of a feature.

    Attributes:
        stored (type): The Python type of a stored value: a set of categories is a
            sorted tuple of strings.
        categorical (bool): Whether the value is one category or a set of them, so
            that a feature name may list the categories it allows.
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

    @property
    def categorical(self) -> bool:
        return self.stored in (str, tuple)

    def accepts(self, value: object) -> bool:
        """Whether `value`, normalized (see `Feature.normalize`), is of this kind.

        A bool is no int, and an int is a float.

        Args:
            value: The normalized value.

        Returns:
            bool: Whether it is of this kind.
        """
        accepted = (float, int) if self.stored is float else (self.stored,)
        return type(value) in accepted

    def categories(self, value: object) -> tuple[str, ...]:
        """The categories a stored value of this kind holds.

        Args:
            value: The stored value.

        Returns:
            tuple of str: Every one of a set, the one of a category, none for the
            other kinds.
        """
        return {str: (value,), tuple: value}.get(self.stored, ())  # type: ignore[return-value]

    def text(self, value: object) -> str:
        """A stored value as text: a set of categories as "{a, b}".

        Args:
            value: The stored value.

        Returns:
            str: The text.
        """
        if self.stored is tuple:
            return "{" + ", ".join(value) + "}"  # type: ignore[call-overload]
        return str(value)


@dataclass(frozen=True)
class Feature(JsonSerializable):
    """A named fact about a task: its value, its kind and why it holds.

    The value is normalized when the feature is made (see `normalize`) and stored
    as the Python type of its kind.

    Args:
        name: A dotted path, the group first, e.g. "data.samples".
        value: The value.
        kind: The kind of the value.
        why: Why the value holds, e.g. "u: equation 1".

    Attributes:
        name (str): The dotted path.
        value: The stored value.
        kind (FeatureKind): Its kind.
        why (str): Why it holds.
        group (str): The first part of the name.

    Raises:
        FeatureError: For a name that is no dotted path, or a value not of `kind`.
    """

    SEPARATOR: ClassVar[str] = "."

    name: str
    value: Any
    kind: FeatureKind
    why: str = ""

    def __post_init__(self):
        check_name(self.name)
        value = self.normalize(self.value)
        if not self.kind.accepts(value):
            raise FeatureError(
                f"The feature {self.name} holds a {self.kind.value}, but its value "
                f"{value!r} is a {type(value).__name__}."
            )
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "value", self.kind.stored(value))

    @staticmethod
    def normalize(value: object) -> object:
        """`value` in the form a feature stores it.

        An enum member becomes its value if that is a string, else its lower-case
        name; a numpy number a Python number; a set, list or tuple of categories a
        sorted tuple of distinct strings.

        Args:
            value: The value.

        Returns:
            The normalized value.

        Raises:
            FeatureError: For an array.
        """
        if isinstance(value, Enum):
            return value.value if isinstance(value.value, str) else value.name.lower()
        if isinstance(value, np.ndarray):
            raise FeatureError("A feature cannot hold an array; reduce it to a number.")
        if isinstance(value, np.generic):
            return value.tolist()
        if isinstance(value, (set, frozenset, list, tuple)):
            return tuple(sorted({str(Feature.normalize(v)) for v in value}))
        return value

    @property
    def group(self) -> str:
        return group_of(self.name)

    def to_dict(self) -> dict[str, Any]:
        """The feature as plain JSON data.

        Returns:
            dict: The name, value, kind and reason.
        """
        value = list(self.value) if isinstance(self.value, tuple) else self.value
        return {
            "name": self.name,
            "value": value,
            "kind": self.kind.value,
            "why": self.why,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Feature:
        """The feature stored by `to_dict`.

        Args:
            data: The JSON data.

        Returns:
            Feature: The feature.

        Raises:
            FeatureError: If `data` lacks the name, value or kind, or names an
                unknown kind.
        """
        name, value, stored = required(data, "name", "value", "kind", of="feature")
        try:
            kind = FeatureKind(stored)
        except ValueError:
            kinds = ", ".join(repr(k.value) for k in FeatureKind)
            raise FeatureError(
                f"The stored feature {name} has the unknown kind {stored!r}; the kinds "
                f"are {kinds}."
            ) from None
        return cls(name, value, kind, data.get("why", ""))

    def __str__(self) -> str:
        text = f"{self.name} = {self.kind.text(self.value)}"
        return f"{text}  ({self.why})" if self.why else text


def check_name(name: str) -> None:
    """Check that `name` is a dotted path of non-empty parts.

    Args:
        name: The name of a feature.

    Raises:
        FeatureError: If it is not.
    """
    if not isinstance(name, str) or not all(name.split(Feature.SEPARATOR)):
        raise FeatureError(
            f"Invalid feature name {name!r}; a name is a dotted path of non-empty "
            'parts, the group first, e.g. "data.samples".'
        )


def group_of(name: str) -> str:
    """The group of a feature name.

    Args:
        name: The dotted path of a feature.

    Returns:
        str: Its first part, e.g. "data" for "data.samples".
    """
    return name.split(Feature.SEPARATOR, 1)[0]


def required(data: dict[str, Any], *keys: str, of: str) -> tuple[Any, ...]:
    """The values of `keys` in stored JSON data.

    Args:
        data: The JSON data.
        *keys: The keys it needs.
        of: What was stored, for the error, e.g. "feature".

    Returns:
        tuple: The value of each key.

    Raises:
        FeatureError: Naming the first key `data` lacks.
    """
    missing = [key for key in keys if key not in data]
    if missing:
        raise FeatureError(
            f"A stored {of} needs the key {missing[0]!r}; it has "
            f"{', '.join(map(repr, data)) or 'none'}."
        )
    return tuple(data[key] for key in keys)
