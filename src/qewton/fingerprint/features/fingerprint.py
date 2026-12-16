"""Fingerprint: the features of one task, by name."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar

from qewton.config import JsonSerializable
from qewton.equations import AnalysisContext, Task
from qewton.fingerprint.features.extractor import FeatureExtractor
from qewton.fingerprint.features.feature import Feature, FeatureError
from qewton.fingerprint.features.source import FingerprintSource

if TYPE_CHECKING:
    from qewton.fingerprint.measures import DataAnalysis

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Fingerprint(JsonSerializable):
    """The features of a task, in the order they were extracted.

    `version` is the version of the feature set the fingerprint was made with;
    stored fingerprints of another version may lack features or name them
    differently, and loading one logs a warning. A fingerprint is saved as its JSON
    data (`to_dict`, `qewton.config.save`); `to_json` gives that data as text.

        fingerprint = Fingerprint.of(task)
        fingerprint = Fingerprint.of(task, analysis=DataAnalysis())  # with measures
        fingerprint["data.samples"]           # the value of a feature
        fingerprint.feature("data.samples")   # the feature, with its reason
        fingerprint.to_json()
    """

    VERSION: ClassVar[int] = 2

    features: tuple[Feature, ...] = ()
    version: int = field(default=VERSION)

    def __post_init__(self):
        object.__setattr__(self, "features", tuple(self.features))
        names = [f.name for f in self.features]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise FeatureError(f"Features named more than once: {', '.join(repeated)}.")

    @classmethod
    def of(
        cls,
        task: Task | AnalysisContext,
        extractors: Iterable[type[FeatureExtractor]] | None = None,
        analysis: DataAnalysis | None = None,
    ) -> Fingerprint:
        """The fingerprint of `task`, from every registered extractor or only from
        `extractors`; with `analysis`, followed by the features of its measures on
        the values of the samples, and how it ran. An extractor whose needs the task
        does not meet adds nothing; one of `extractors` that does so logs a warning."""
        source = FingerprintSource.of(task, analysis)
        if extractors is None:
            chosen = tuple(FeatureExtractor.registry.values())
        else:
            chosen = tuple(extractors)
            cls._warn_skipped(chosen, source)
        found = [f for extractor in chosen for f in extractor().run(source)]
        if analysis is not None:
            found += analysis.features(source)
        return cls(tuple(found))

    @staticmethod
    def _warn_skipped(
        extractors: tuple[type[FeatureExtractor], ...], source: FingerprintSource
    ) -> None:
        """Log a warning for each of `extractors` whose needs `source` does not meet."""
        for extractor in extractors:
            missing = extractor.missing(source)
            if missing:
                _LOG.warning(
                    "%s adds no features: the task does not provide %s.",
                    extractor.__name__,
                    ", ".join(need.value for need in missing),
                )

    # Reading features.

    @cached_property
    def _by_name(self) -> dict[str, Feature]:
        return {f.name: f for f in self.features}

    def __getitem__(self, name: str) -> Any:
        """The value of the feature `name`; a KeyError if it is missing."""
        return self.feature(name).value

    def get(self, name: str, default: Any = None) -> Any:
        """The value of the feature `name`, or `default` if it is missing."""
        found = self._by_name.get(name)
        return default if found is None else found.value

    def feature(self, name: str) -> Feature:
        """The feature `name`, with its kind, reason and source."""
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(f"The fingerprint has no feature {name!r}.") from None

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def __iter__(self) -> Iterator[Feature]:
        return iter(self.features)

    def __len__(self) -> int:
        return len(self.features)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.features)

    def group(self, prefix: str) -> Fingerprint:
        """The features whose name starts with `prefix` and a dot, e.g. "data"."""
        start = prefix.rstrip(".") + "."
        return Fingerprint(
            tuple(f for f in self.features if f.name.startswith(start)), self.version
        )

    # Storing.

    def to_dict(self) -> dict[str, Any]:
        """The fingerprint as plain JSON data."""
        return {
            "version": self.version,
            "features": [f.to_dict() for f in self.features],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Fingerprint:
        """The fingerprint stored by `to_dict`. Logs a warning if it was made with
        another version of the feature set; raises FeatureError if `data` lacks the
        version or the features."""
        try:
            version, entries = int(data["version"]), data["features"]
        except KeyError as missing:
            raise FeatureError(
                f"A stored fingerprint needs the key {missing}; it has "
                f"{', '.join(map(repr, data))}."
            ) from None
        if version != cls.VERSION:
            _LOG.warning(
                "The fingerprint was stored with feature set version %d, this is "
                "version %d: features may be missing or named differently.",
                version,
                cls.VERSION,
            )
        return cls(tuple(Feature.from_dict(entry) for entry in entries), version)

    def to_json(self, indent: int | None = None) -> str:
        """The JSON data of the fingerprint (`to_dict`) as text, indented by `indent`
        spaces per level, or on one line if None."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> Fingerprint:
        """The fingerprint stored by `to_json`."""
        return cls.from_dict(json.loads(text))

    def __str__(self) -> str:
        return "\n".join(str(f) for f in self.features) or "(no features)"
