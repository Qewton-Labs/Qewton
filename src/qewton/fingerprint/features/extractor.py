"""FeatureExtractor: the base class of everything that adds features to a fingerprint.

A subclass sets its `group`, the names it `produces` within the group and the inputs
it `needs`, and implements `extract`, which yields one feature per fact:

    class GridFeatures(FeatureExtractor):
        group = "grid"
        produces = ("cells",)
        needs = (Needs.SAMPLES,)

        def extract(self, source):
            yield self.feature("cells", 64, "a 8 × 8 grid")

Defining the class registers it in `FeatureExtractor.registry` under its class name
(see `qewton.equations.registry.Registered`): re-running the definition replaces it,
and a subclass of a registered extractor replaces that one, so a built-in extractor
is extended by subclassing it and adding names to `produces`. `register=False` keeps
a class out of the registry. Extractors run in the order they were registered.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import ClassVar

from qewton.equations.registry import Registered
from qewton.fingerprint.features.feature import Feature, FeatureError
from qewton.fingerprint.features.source import FingerprintSource, Needs


class FeatureExtractor(Registered):
    """Reads one group of features from a `FingerprintSource`."""

    registry: ClassVar[dict[str, type[FeatureExtractor]]] = {}

    group: ClassVar[str]
    produces: ClassVar[tuple[str, ...]] = ()
    needs: ClassVar[tuple[Needs, ...]] = ()

    @classmethod
    def _validate(cls, others: dict[str, type]) -> None:
        if not getattr(cls, "group", ""):
            raise FeatureError(f"{cls.__name__} needs a `group`.")
        if len(set(cls.produces)) != len(cls.produces):
            raise FeatureError(f"{cls.__name__} lists a feature name twice.")
        taken = {
            name: other.__name__
            for other in others.values()
            for name in other.names()  # type: ignore[attr-defined]
        }
        clashes = sorted(set(cls.names()) & taken.keys())
        if clashes:
            owners = ", ".join(f"{name} ({taken[name]})" for name in clashes)
            raise FeatureError(f"{cls.__name__} produces names already taken: {owners}.")

    @classmethod
    def names(cls) -> tuple[str, ...]:
        """The full names of the features this extractor may produce."""
        return tuple(f"{cls.group}.{name}" for name in cls.produces)

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        """Yield the features of `source`; called only if its `needs` are met."""
        raise NotImplementedError

    def feature(self, name: str, value: object, why: str = "") -> Feature:
        """A feature of this extractor's group named `name` (without the group),
        with its kind read from `value`."""
        return Feature.of(f"{self.group}.{name}", value, why, type(self).__name__)

    def run(self, source: FingerprintSource) -> tuple[Feature, ...]:
        """The features of `source`, or none if its needs are not met. Raises
        FeatureError for a feature this extractor does not declare in `produces`."""
        if not source.provides(self.needs):
            return ()
        found = tuple(self.extract(source))
        declared = set(self.names())
        for feature in found:
            if feature.name not in declared:
                raise FeatureError(
                    f"{type(self).__name__} does not declare the feature "
                    f"{feature.name!r}; add it to `produces`."
                )
        return found

    @staticmethod
    def listed(items: Iterable[object], text: Callable[[object], str] = str) -> str:
        """`items` as a sorted, comma-separated list, each shown by `text`."""
        return ", ".join(sorted(text(item) for item in items))
