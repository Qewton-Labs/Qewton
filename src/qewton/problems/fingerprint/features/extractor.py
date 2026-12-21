"""`Extractor`: the registered family of classes that read features from a task.

An extractor reads one group of features from a task and its report:

    class UnknownFeatures(Extractor):
        produces = (TaskFeature.UNKNOWNS,)

        def extract(self, task):
            yield TaskFeature.UNKNOWNS.feature(len(task.unknowns), "u, p")

Defining the class registers it, so every fingerprint runs it, in the order of
registration. A subclass of a registered extractor replaces it: a group is extended
by subclassing its extractor, adding the new names to `produces` and yielding them
after the inherited ones.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import ClassVar

from qewton.config.registry import Registered
from qewton.problems.equations import Task
from qewton.problems.fingerprint.features.feature import Feature, FeatureError
from qewton.problems.fingerprint.features.names import FeatureName


class Extractor(Registered, ABC):
    """Reads one group of features from a task.

    Attributes:
        produces (tuple of FeatureName): The names of the features it may yield.
        families (list of dict): The registries of every family of extractors: this
            one and that of each subclass that defines its own `registry`, such as
            the measures.

    Raises:
        FeatureError: When a subclass is defined that produces nothing, anything
            but feature names, a name twice, or a name another extractor of any
            family produces.

    Notes:
        Subclasses set `produces` and implement `extract`, reading the task and its
        report (`task.report[...]`) only.
    """

    registry: ClassVar[dict[str, type[Extractor]]] = {}
    families: ClassVar[list[dict[str, type[Extractor]]]] = [registry]
    produces: ClassVar[tuple[FeatureName, ...]] = ()

    def __init_subclass__(cls, register: bool = True, **kwargs):
        if "registry" in vars(cls):
            Extractor.families.append(cls.registry)
        super().__init_subclass__(register=register, **kwargs)

    @classmethod
    def _validate(cls, others: dict[str, type]) -> None:
        if not cls.produces:
            raise FeatureError(f"{cls.__name__} produces no features; set `produces`.")
        if not all(isinstance(name, FeatureName) for name in cls.produces):
            raise FeatureError(
                f"{cls.__name__}.produces must hold members of FeatureName enums."
            )
        if len(set(cls.produces)) != len(cls.produces):
            raise FeatureError(f"{cls.__name__} lists a feature name twice.")
        staying = [others] + [f for f in Extractor.families if f is not cls.registry]
        owners = {
            name: other
            for family in staying
            for other in family.values()
            for name in other.produces
        }
        taken = [name for name in cls.produces if name in owners]
        if taken:
            listed = ", ".join(f"{name} ({owners[name].__name__})" for name in taken)
            raise FeatureError(
                f"{cls.__name__} produces names other extractors produce: {listed}. "
                "Subclass an extractor to extend its group."
            )

    @abstractmethod
    def extract(self, task: Task) -> Iterator[Feature]:
        """The features of `task`.

        Args:
            task: The task.

        Yields:
            Feature: One per fact; only names of `produces`.
        """

    def run(self, task: Task) -> tuple[Feature, ...]:
        """The features of `task`, checked against `produces`.

        Args:
            task: The task.

        Returns:
            tuple of Feature: The features.

        Raises:
            FeatureError: For a feature whose name is not in `produces`.
        """
        found = tuple(self.extract(task))
        declared = {str(name) for name in self.produces}
        for feature in found:
            if feature.name not in declared:
                raise FeatureError(
                    f"{type(self).__name__} yields {feature.name}, which it does not "
                    "produce; add its name to `produces`."
                )
        return found
