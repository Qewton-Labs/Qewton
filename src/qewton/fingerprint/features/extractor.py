"""FeatureExtractor: the base class of everything that adds features to a fingerprint.

A subclass lists the feature names it `produces` (members of a `FeatureName` enum)
and the inputs it `needs`, and implements `extract`, which yields one feature per
fact:

    class GridFeature(FeatureName):
        CELLS = "grid.cells", FeatureKind.INT, "The number of cells of the grid."

    class GridFeatures(FeatureExtractor):
        produces = tuple(GridFeature)
        needs = (Needs.SAMPLES,)

        def extract(self, source):
            yield self.feature(GridFeature.CELLS, 64, "a 8 × 8 grid")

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
from qewton.fingerprint.features.feature import Feature, FeatureError, FeatureKind
from qewton.fingerprint.features.names import FeatureName
from qewton.fingerprint.features.source import FingerprintSource, Needs


class FeatureExtractor(Registered):
    """Reads features from a `FingerprintSource`."""

    registry: ClassVar[dict[str, type[FeatureExtractor]]] = {}

    produces: ClassVar[tuple[FeatureName, ...]] = ()
    needs: ClassVar[tuple[Needs, ...]] = ()

    @classmethod
    def _validate(cls, others: dict[str, type]) -> None:
        if not cls.produces:
            raise FeatureError(f"{cls.__name__} produces no features.")
        if not all(isinstance(name, FeatureName) for name in cls.produces):
            raise FeatureError(
                f"{cls.__name__}.produces must hold members of a FeatureName enum."
            )
        if len(set(cls.produces)) != len(cls.produces):
            raise FeatureError(f"{cls.__name__} lists a feature name twice.")
        taken = {
            name: other.__name__
            for other in others.values()
            for name in other.produces  # type: ignore[attr-defined]
        }
        clashes = sorted(str(name) for name in set(cls.produces) & taken.keys())
        if clashes:
            owners = ", ".join(f"{name} ({taken[name]})" for name in clashes)  # type: ignore[index]
            raise FeatureError(f"{cls.__name__} produces names already taken: {owners}.")

    @classmethod
    def names(cls) -> tuple[str, ...]:
        """The dotted names of the features this extractor may produce."""
        return tuple(name.value for name in cls.produces)

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        """Yield the features of `source`; called only if its `needs` are met."""
        raise NotImplementedError

    def feature(self, name: FeatureName, value: object, why: str = "") -> Feature:
        """The feature `name` with `value`. Raises FeatureError if the value is not of
        the kind `name` declares, or a category is not one of its choices."""
        found = Feature(name.value, value, name.kind, why, type(self).__name__)
        if name.choices:
            values = (
                found.value if name.kind is FeatureKind.CATEGORIES else (found.value,)
            )
            unknown = sorted(set(values) - set(name.choices))
            if unknown:
                raise FeatureError(
                    f"{name} cannot be {', '.join(map(repr, unknown))}; its values are "
                    f"{', '.join(map(repr, name.choices))}."
                )
        return found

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
