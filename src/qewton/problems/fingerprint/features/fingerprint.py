"""`Fingerprint`: the features of one task, by name."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar

from qewton.config import JsonSerializable
from qewton.problems.equations import Task
from qewton.problems.fingerprint.features.extractor import Extractor
from qewton.problems.fingerprint.features.feature import Feature, FeatureError, required

if TYPE_CHECKING:
    from qewton.problems.fingerprint.measures import Measurement

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Fingerprint(JsonSerializable):
    """The features of a task, in the order they were extracted.

    A fingerprint is saved as its JSON data (`to_dict`, `qewton.config.save`);
    `to_json` gives that data as text. Features are looked up by their name, a
    member such as `TaskFeature.DIRECTION` or its path.

    Args:
        features: The features.
        version: The version of the feature set they were made with.

    Attributes:
        features (tuple of Feature): The features.
        version (int): The version of the feature set.
        names (tuple of str): The names of the features, in order.

    Raises:
        FeatureError: For two features of one name.
    """

    VERSION: ClassVar[int] = 1

    features: tuple[Feature, ...] = ()
    version: int = VERSION
    _by_name: dict[str, Feature] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "features", tuple(self.features))
        names = [feature.name for feature in self.features]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise FeatureError(f"Features named more than once: {', '.join(repeated)}.")
        object.__setattr__(self, "_by_name", dict(zip(names, self.features)))

    @classmethod
    def of(cls, task: Task, measurement: Measurement | None = None) -> Fingerprint:
        """The fingerprint of `task`, from every registered extractor and, with a
        measurement, the features of its measures.

        Args:
            task: The task.
            measurement: Which measures run on the values of the array data; none
                if None.

        Returns:
            Fingerprint: Its features.

        Raises:
            TypeError: For anything but a task.
        """
        if not isinstance(task, Task):
            raise TypeError(f"Expected a Task, got {type(task).__name__}.")
        found = [f for kind in Extractor.registry.values() for f in kind().run(task)]
        if measurement is not None:
            found += measurement.features(task)
        return cls(tuple(found))

    @cached_property
    def names(self) -> tuple[str, ...]:
        return tuple(self._by_name)

    def __getitem__(self, name: str) -> Any:
        """The value of the feature `name`.

        Raises:
            KeyError: If the fingerprint has no such feature.
        """
        return self.feature(name).value

    def get(self, name: str, default: Any = None) -> Any:
        """The value of the feature `name`, or `default` without it.

        Args:
            name: The name of the feature.
            default: The value without it.

        Returns:
            The value.
        """
        return self[name] if name in self else default

    def feature(self, name: str) -> Feature:
        """The feature `name`, with its kind and reason.

        Args:
            name: The name of the feature.

        Returns:
            Feature: The feature.

        Raises:
            KeyError: If the fingerprint has no such feature.
        """
        try:
            return self._by_name[str(name)]
        except KeyError:
            raise KeyError(f"The fingerprint has no feature {str(name)!r}.") from None

    def group(self, group: str) -> Fingerprint:
        """The features of one group.

        Args:
            group: The group, e.g. "data".

        Returns:
            Fingerprint: Its features, in order.
        """
        return Fingerprint(tuple(f for f in self if f.group == group), self.version)

    def __contains__(self, name: object) -> bool:
        """Whether the fingerprint has the feature `name`."""
        return str(name) in self._by_name

    def __iter__(self) -> Iterator[Feature]:
        """The features, in order."""
        return iter(self.features)

    def __len__(self) -> int:
        """The number of features."""
        return len(self.features)

    def to_dict(self) -> dict[str, Any]:
        """The fingerprint as plain JSON data.

        Returns:
            dict: The version and the features.
        """
        return {"version": self.version, "features": [f.to_dict() for f in self]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Fingerprint:
        """The fingerprint stored by `to_dict`; logs a warning if it was made with
        another version of the feature set.

        Args:
            data: The JSON data.

        Returns:
            Fingerprint: The fingerprint.

        Raises:
            FeatureError: If `data` lacks the version or the features.
        """
        version, entries = required(data, "version", "features", of="fingerprint")
        if version != cls.VERSION:
            _LOG.warning(
                "The fingerprint was stored with feature set version %s, this is "
                "version %d: features may be missing or named differently.",
                version,
                cls.VERSION,
            )
        return cls(tuple(Feature.from_dict(entry) for entry in entries), int(version))

    def to_json(self, indent: int | None = None) -> str:
        """The JSON data of the fingerprint as text.

        Args:
            indent: Spaces per level; None for one line.

        Returns:
            str: The JSON text.
        """
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> Fingerprint:
        """The fingerprint stored by `to_json`.

        Args:
            text: The JSON text.

        Returns:
            Fingerprint: The fingerprint.
        """
        return cls.from_dict(json.loads(text))

    def __str__(self) -> str:
        """One line per feature, with its reason."""
        return "\n".join(str(f) for f in self) or "(no features)"
