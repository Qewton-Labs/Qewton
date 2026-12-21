"""Tests of features, feature names, extractors and fingerprints."""

# pylint: disable=missing-function-docstring,missing-class-docstring
# pylint: disable=redefined-outer-name  # pytest fixtures
from enum import Enum
import logging

import numpy as np
import pytest

from qewton.config import load, save
from qewton.problems.equations import Direction
from qewton.problems.equations.tests.catalog import poisson
from qewton.problems.fingerprint import (
    Extractor,
    Feature,
    FeatureError,
    FeatureKind,
    FeatureName,
    Fingerprint,
)


class Color(Enum):
    RED = "red"
    BLUE = "blue"


class ExampleFeature(FeatureName):
    """Features of the tests."""

    COUNT = "example.count", FeatureKind.INT, "A count."
    SHARE = "example.share", FeatureKind.FLOAT, "A share."
    COLOR = "example.color", FeatureKind.CATEGORY, "A color.", Color
    COLORS = "example.colors", FeatureKind.CATEGORIES, "Some colors.", Color
    DIRECTION = "example.direction", FeatureKind.CATEGORY, "A direction.", Direction


@pytest.fixture
def registry():
    """The extractors registered in a test are removed after it."""
    kept = dict(Extractor.registry)
    yield Extractor.registry
    Extractor.registry.clear()
    Extractor.registry.update(kept)


class TestFeature:
    @pytest.mark.parametrize(
        "kind, value, stored",
        [
            (FeatureKind.BOOL, np.bool_(True), True),
            (FeatureKind.INT, np.int64(3), 3),
            (FeatureKind.FLOAT, 2, 2.0),
            (FeatureKind.CATEGORY, Color.RED, "red"),
            (FeatureKind.CATEGORIES, {Color.RED, "blue"}, ("blue", "red")),
            (FeatureKind.CATEGORIES, ["red", Color.RED, "blue"], ("blue", "red")),
        ],
    )
    def test_a_value_is_stored_as_the_type_of_its_kind(self, kind, value, stored):
        feature = Feature("example.value", value, kind)
        assert feature.value == stored and isinstance(feature.value, kind.stored)

    def test_an_enum_without_a_string_value_is_its_lower_case_name(self):
        numbered = Enum("Numbered", "FIRST SECOND")
        assert Feature("example.n", numbered.FIRST, FeatureKind.CATEGORY).value == "first"

    def test_a_bool_is_no_int(self):
        with pytest.raises(
            FeatureError, match="holds a int, but its value True is a bool"
        ):
            Feature("example.count", True, FeatureKind.INT)

    def test_an_array_is_refused(self):
        with pytest.raises(FeatureError, match="reduce it to a number"):
            Feature("example.values", np.zeros(3), FeatureKind.FLOAT)

    @pytest.mark.parametrize("name", ["", "example.", ".count", "example..count"])
    def test_a_name_is_a_dotted_path(self, name):
        with pytest.raises(FeatureError, match="dotted path of non-empty parts"):
            Feature(name, 1, FeatureKind.INT)

    def test_the_group_is_the_first_part(self):
        assert Feature("data.points.fixed", True, FeatureKind.BOOL).group == "data"

    def test_text(self):
        assert str(Feature("example.count", 3, FeatureKind.INT, "u, p")) == (
            "example.count = 3  (u, p)"
        )
        colors = Feature("example.colors", ["red", "blue"], FeatureKind.CATEGORIES)
        assert str(colors) == "example.colors = {blue, red}"

    def test_json_round_trip(self):
        feature = Feature("example.colors", {"red", "blue"}, FeatureKind.CATEGORIES, "x")
        assert feature.to_dict()["value"] == ["blue", "red"]
        assert Feature.from_dict(feature.to_dict()) == feature

    def test_a_stored_feature_needs_its_keys(self):
        with pytest.raises(FeatureError, match="needs the key 'kind'; it has 'name'"):
            Feature.from_dict({"name": "example.count", "value": 1})

    def test_a_stored_feature_needs_a_known_kind(self):
        with pytest.raises(FeatureError, match="unknown kind 'complex'"):
            Feature.from_dict({"name": "example.c", "value": 1, "kind": "complex"})


class TestFeatureName:
    def test_a_member_makes_its_feature(self):
        feature = ExampleFeature.COLOR.feature(Color.BLUE, "chosen")
        assert feature == Feature("example.color", "blue", FeatureKind.CATEGORY, "chosen")

    def test_the_path_is_its_text(self):
        assert str(ExampleFeature.COUNT) == f"{ExampleFeature.COUNT}" == "example.count"
        assert ExampleFeature.COUNT.group == "example"

    def test_the_choices_are_stored_values(self):
        assert ExampleFeature.DIRECTION.choices == tuple(d.value for d in Direction)

    @pytest.mark.parametrize(
        "name, value",
        [(ExampleFeature.COLOR, "green"), (ExampleFeature.COLORS, ["green"])],
    )
    def test_a_category_must_be_a_choice(self, name, value):
        with pytest.raises(FeatureError, match="cannot be 'green'; its values are 'red'"):
            name.feature(value)

    def test_the_value_must_be_of_its_kind(self):
        with pytest.raises(FeatureError, match="holds a int"):
            ExampleFeature.COUNT.feature(0.5)

    def test_a_member_needs_a_kind_and_a_description(self):
        with pytest.raises(FeatureError, match="needs a FeatureKind and a description"):

            class _Broken(FeatureName):  # pylint: disable=unused-variable
                COUNT = "broken.count", FeatureKind.INT, ""

    def test_only_categories_list_values(self):
        with pytest.raises(FeatureError, match="holds a int; only categories list"):

            class _Broken(FeatureName):  # pylint: disable=unused-variable
                COUNT = "broken.count", FeatureKind.INT, "A count.", (1, 2)

    def test_describe(self):
        assert ExampleFeature.COLOR.describe() == (
            "example.color (category): A color. Values: 'red', 'blue'."
        )

    def test_the_catalog_lists_every_feature_of_a_group(self):
        lines = ExampleFeature.catalog().splitlines()
        assert lines[0] == "ExampleFeature: Features of the tests."
        described = [line for line in lines if line.startswith("  example.")]
        assert len(described) == len(ExampleFeature)

    def test_the_catalog_of_all_groups(self):
        assert ExampleFeature.section() in FeatureName.catalog()


class TestExtractor:
    def test_it_is_registered_and_runs(self, registry):
        class CountFeatures(Extractor):
            produces = (ExampleFeature.COUNT,)

            def extract(self, task):
                yield ExampleFeature.COUNT.feature(len(task.unknowns))

        assert registry["CountFeatures"] is CountFeatures
        assert CountFeatures().run(poisson()) == (ExampleFeature.COUNT.feature(1),)

    def test_it_yields_only_what_it_produces(
        self, registry
    ):  # pylint: disable=unused-argument
        class Undeclared(Extractor):
            produces = (ExampleFeature.COUNT,)

            def extract(self, task):
                yield ExampleFeature.SHARE.feature(0.5)

        with pytest.raises(FeatureError, match="yields example.share, which it does not"):
            Undeclared().run(poisson())

    @pytest.mark.parametrize(
        "produces, message",
        [
            ((), "produces no features"),
            (("example.count",), "must hold members of FeatureName enums"),
            ((ExampleFeature.COUNT, ExampleFeature.COUNT), "lists a feature name twice"),
        ],
    )
    def test_what_it_produces_is_checked(
        self, registry, produces, message
    ):  # pylint: disable=unused-argument
        with pytest.raises(FeatureError, match=message):
            type("Broken", (Extractor,), {"produces": produces, "extract": None})

    def test_a_name_has_one_extractor(self, registry):  # pylint: disable=unused-argument
        class First(Extractor):  # pylint: disable=unused-variable
            produces = (ExampleFeature.COUNT,)

            def extract(self, task):
                yield from ()

        with pytest.raises(FeatureError, match=r"example.count \(First\)"):

            class Second(Extractor):  # pylint: disable=unused-variable
                produces = (ExampleFeature.COUNT, ExampleFeature.SHARE)

                def extract(self, task):
                    yield from ()

    def test_a_subclass_replaces_and_extends_its_extractor(self, registry):
        class Counts(Extractor):
            produces = (ExampleFeature.COUNT,)

            def extract(self, task):
                yield ExampleFeature.COUNT.feature(1)

        class MoreCounts(Counts):
            produces = Counts.produces + (ExampleFeature.SHARE,)

            def extract(self, task):
                yield from super().extract(task)
                yield ExampleFeature.SHARE.feature(0.5)

        assert "Counts" not in registry and registry["MoreCounts"] is MoreCounts
        assert [f.name for f in MoreCounts().run(poisson())] == [
            "example.count",
            "example.share",
        ]


class TestFingerprint:
    features = (
        ExampleFeature.COUNT.feature(3, "u, p, T"),
        ExampleFeature.SHARE.feature(0.25),
        ExampleFeature.COLORS.feature([Color.RED, Color.BLUE], "both"),
    )

    def test_of_runs_every_registered_extractor(self, registry):
        registry.clear()

        class Counts(Extractor):  # pylint: disable=unused-variable
            produces = (ExampleFeature.COUNT,)

            def extract(self, task):
                yield ExampleFeature.COUNT.feature(len(task.unknowns))

        class Colors(Extractor):  # pylint: disable=unused-variable
            produces = (ExampleFeature.COLOR,)

            def extract(self, task):
                yield ExampleFeature.COLOR.feature(Color.RED)

        fingerprint = Fingerprint.of(poisson())
        assert fingerprint.names == ("example.count", "example.color")

    def test_of_takes_a_task(self):
        with pytest.raises(TypeError, match="Expected a Task, got str"):
            Fingerprint.of("task")

    def test_reading(self):
        fingerprint = Fingerprint(self.features)
        assert fingerprint[ExampleFeature.COUNT] == fingerprint["example.count"] == 3
        assert fingerprint.feature(ExampleFeature.COUNT).why == "u, p, T"
        assert ExampleFeature.SHARE in fingerprint and "example.color" not in fingerprint
        assert fingerprint.get(ExampleFeature.COLOR, "none") == "none"
        assert len(fingerprint) == 3 and list(fingerprint) == list(self.features)
        with pytest.raises(KeyError, match="no feature 'example.color'"):
            _ = fingerprint[ExampleFeature.COLOR]

    def test_a_group(self):
        other = Feature("other.count", 1, FeatureKind.INT)
        fingerprint = Fingerprint((*self.features, other))
        assert fingerprint.group("example") == Fingerprint(self.features)

    def test_a_name_once(self):
        with pytest.raises(FeatureError, match="named more than once: example.count"):
            Fingerprint((self.features[0], self.features[0]))

    def test_json_round_trip(self):
        fingerprint = Fingerprint(self.features)
        assert Fingerprint.from_json(fingerprint.to_json(indent=2)) == fingerprint

    def test_save_and_load_round_trip(self, tmp_path):
        save(Fingerprint(self.features), tmp_path / "fingerprint")
        assert load(tmp_path / "fingerprint") == Fingerprint(self.features)

    def test_another_version_warns(self, caplog):
        data = {**Fingerprint(self.features).to_dict(), "version": 0}
        with caplog.at_level(logging.WARNING):
            assert Fingerprint.from_dict(data).version == 0
        assert "feature set version 0" in caplog.text

    def test_a_stored_fingerprint_needs_its_keys(self):
        with pytest.raises(FeatureError, match="fingerprint needs the key 'features'"):
            Fingerprint.from_dict({"version": 1})

    def test_text(self):
        assert str(Fingerprint(self.features)).splitlines() == [
            "example.count = 3  (u, p, T)",
            "example.share = 0.25",
            "example.colors = {blue, red}  (both)",
        ]
        assert str(Fingerprint()) == "(no features)"
