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
(see `qewton.config.Registered`): re-running the definition replaces it,
and a subclass of a registered extractor replaces that one, so a built-in extractor
is extended by subclassing it and adding names to `produces`. `register=False` keeps
a class out of the registry. Extractors run in the order they were registered. A
registered extractor becomes the `extractor` of the names it produces, whose
descriptions may name its constants.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import ClassVar, Protocol

from qewton.config import Registered
from qewton.fingerprint.features.feature import Feature, FeatureError
from qewton.fingerprint.features.names import FeatureName
from qewton.fingerprint.features.source import FingerprintSource, Needs


class Named(Protocol):
    """Anything with a name, such as a function or the layout of its samples."""

    @property
    def name(self) -> str:
        """The name it is listed by."""
        raise NotImplementedError


class FeatureExtractor(Registered):
    """Reads features from a `FingerprintSource`."""

    registry: ClassVar[dict[str, type[FeatureExtractor]]] = {}

    produces: ClassVar[tuple[FeatureName, ...]] = ()
    needs: ClassVar[tuple[Needs, ...]] = ()

    def __init_subclass__(cls, register: bool = True, **kwargs):
        super().__init_subclass__(register=register, **kwargs)
        if cls.registry.get(cls.__name__) is cls:
            for name in cls.produces:
                name.extractor = cls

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
        for name in cls.produces:
            name.described_by(cls)

    @classmethod
    def names(cls) -> tuple[str, ...]:
        """The dotted names of the features this extractor may produce."""
        return tuple(name.value for name in cls.produces)

    @classmethod
    def missing(cls, source: FingerprintSource) -> tuple[Needs, ...]:
        """The inputs this extractor needs that `source` does not provide."""
        return tuple(need for need in cls.needs if not need.met_by(source))

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        """Yield the features of `source`; called only if its `needs` are met."""
        raise NotImplementedError

    def feature(self, name: FeatureName, value: object, why: str = "") -> Feature:
        """The feature `name` with `value`. Raises FeatureError if the value is not of
        the kind `name` declares, or a category is not one of its choices."""
        return name.feature(value, why, type(self).__name__)

    def run(self, source: FingerprintSource) -> tuple[Feature, ...]:
        """The features of `source`, or none if its needs are not met. Raises
        FeatureError for a feature this extractor does not declare in `produces`."""
        if self.missing(source):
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
    def listed(items: Iterable[object]) -> str:
        """`items` as text, sorted and comma-separated."""
        return ", ".join(sorted(str(item) for item in items))

    @staticmethod
    def named(items: Iterable[Named]) -> str:
        """The names of `items`, in their order and comma-separated."""
        return ", ".join(item.name for item in items)

    @staticmethod
    def each(found: Mapping[Named, object]) -> str:
        """The name of each item of `found` with its value."""
        return "; ".join(f"{item.name}: {value}" for item, value in found.items())
