"""`FeatureName`: the names of the features, one enum per group, each member
documented.

A member is the dotted path of its feature, the `FeatureKind` of its value, a
description and, for categories, the values it allows:

    class TaskFeature(FeatureName):
        UNKNOWNS = "task.unknowns", FeatureKind.INT, "The number of unknowns."
        DIRECTION = "task.direction", FeatureKind.CATEGORY, "...", Direction

Code refers to a feature by its member (`TaskFeature.DIRECTION`); a stored
fingerprint keeps the path.
"""

from __future__ import annotations

import textwrap
from collections.abc import Iterable
from enum import Enum

from qewton.problems.fingerprint.features.feature import (
    Feature,
    FeatureError,
    FeatureKind,
    check_name,
    group_of,
)

Choices = type[Enum] | tuple[object, ...] | None
# The width of the text of `describe` and `catalog`.
WIDTH = 88


class FeatureName(str, Enum):
    """The base of the enums of feature names; the value is the dotted path.

    Args:
        path: The dotted path, the group first.
        kind: The kind of the value.
        description: What the feature holds.
        values: The values a categorical feature allows: an enum, a tuple of values,
            or None for any.

    Attributes:
        kind (FeatureKind): The kind of the value.
        description (str): What the feature holds.
        values (type or tuple or None): The allowed values as declared.
        choices (tuple of str): The allowed values as features store them; empty
            for any.
        group (str): The first part of the path, e.g. "task".

    Raises:
        FeatureError: For an invalid path, a kind that is no `FeatureKind`, an empty
            description, or values for a kind that is not categorical.

    Notes:
        A new group of features is a subclass whose paths share the group.
    """

    kind: FeatureKind
    description: str
    values: Choices

    def __new__(
        cls, path: str, kind: FeatureKind, description: str, values: Choices = None
    ):
        check_name(path)
        if not isinstance(kind, FeatureKind) or not description:
            raise FeatureError(
                f"The feature {path!r} needs a FeatureKind and a description, e.g. "
                'NAME = "group.name", FeatureKind.INT, "What it counts."'
            )
        if values is not None and not kind.categorical:
            raise FeatureError(
                f"The feature {path!r} holds a {kind.value}; only categories list "
                "the values they allow."
            )
        member = str.__new__(cls, path)
        member._value_ = path
        member.kind = kind
        member.description = description
        member.values = values
        return member

    @property
    def group(self) -> str:
        return group_of(self.value)

    @property
    def choices(self) -> tuple[str, ...]:
        if self.values is None:
            return ()
        return tuple(str(Feature.normalize(value)) for value in self.values)

    def feature(self, value: object, why: str = "") -> Feature:
        """The feature of this name.

        Args:
            value: Its value.
            why: Why it holds.

        Returns:
            Feature: The feature.

        Raises:
            FeatureError: For a value not of the declared kind, or a category that
                is not among the choices.
        """
        found = Feature(self.value, value, self.kind, why)
        self.check_choices(self.kind.categories(found.value))
        return found

    def check_choices(self, categories: Iterable[object]) -> None:
        """Check that categories are among the choices; any pass without choices.

        Args:
            categories: The categories, as features store them.

        Raises:
            FeatureError: Naming the categories outside the choices, and the choices.
        """
        unknown = (
            sorted({str(c) for c in categories} - set(self.choices))
            if self.choices
            else []
        )
        if unknown:
            raise FeatureError(
                f"{self} cannot be {', '.join(map(repr, unknown))}; its values are "
                f"{', '.join(map(repr, self.choices))}."
            )

    def describe(self) -> str:
        """The path, kind, description and choices of the feature.

        Returns:
            str: The text, wrapped.
        """
        text = f"{self.value} ({self.kind.value}): {self.description}"
        if self.choices:
            text += " Values: " + ", ".join(map(repr, self.choices)) + "."
        return textwrap.fill(text, width=WIDTH, subsequent_indent="    ")

    @classmethod
    def catalog(cls) -> str:
        """Every feature of this group, or of every group when called on
        `FeatureName` itself.

        Returns:
            str: Per group its name and summary, then each feature described.
        """
        groups = cls.__subclasses__() if cls is FeatureName else [cls]
        return "\n\n".join(group.section() for group in groups)

    @classmethod
    def section(cls) -> str:
        """This group in the catalog.

        Returns:
            str: Its name and the first paragraph of its docstring, then each
            feature described.
        """
        summary = " ".join(
            (cls.__doc__ or "").strip().split("\n\n", maxsplit=1)[0].split()
        )
        title = textwrap.fill(f"{cls.__name__}: {summary}", width=WIDTH)
        members = [textwrap.indent(member.describe(), "  ") for member in cls]
        return "\n".join([title, *members])

    def __str__(self) -> str:
        """The dotted path."""
        return self.value
