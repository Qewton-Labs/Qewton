"""Features, fingerprints and the built-in extractors."""

# pylint: disable=invalid-name  # names mirror the notation: Omega
import json
from enum import Enum

import numpy as np
import pytest

import qewton.equations as eq
from qewton.equations import Discretization, fixtures
from qewton.fingerprint import (
    DataFeature,
    Feature,
    FeatureError,
    FeatureExtractor,
    FeatureKind,
    FeatureName,
    Fingerprint,
    Needs,
    TaskFeature,
    TaskFeatures,
)
from qewton.geometries.discrete.mesh import Mesh
from qewton.geometries.discrete.mesh_geometry import MeshGeometry

x = eq.Variable("x", dim=2)


def by_name(problem, *names):
    return [s for s in problem.symbols() if s.variable.name in names]


# Each fixture with the names of its unknowns.
FIXTURES = {
    "poisson": ("u",),
    "heat": ("w",),
    "neumann_poisson": ("p",),
    "delay": ("u",),
    "periodic_poisson": ("u",),
    "stokes": ("u", "p"),
    "wave": ("w",),
    "advection": ("u",),
    "obstacle": ("u",),
    "transmission": ("u",),
}


def fingerprint_of(name, **roles):
    problem = getattr(fixtures, name)()
    unknown = by_name(problem, *FIXTURES[name])
    roles = {key: by_name(problem, *value) for key, value in roles.items()}
    return Fingerprint.of(problem.task(unknown=unknown, **roles))


def unit_square(m=3):
    s = np.linspace(0.0, 1.0, m)
    X, Y = np.meshgrid(s, s, indexing="ij")
    i = np.arange(m * m).reshape(m, m)
    a, b, c, d = (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:])
    cells = np.concatenate(
        [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
    )
    nodes = np.stack([X.ravel(), Y.ravel()], -1)
    return MeshGeometry(x, Mesh(nodes, cells), name="Omega")


class Color(Enum):
    RED = "red"


class TestFeature:
    @pytest.mark.parametrize(
        ("value", "kind", "stored"),
        [
            (True, FeatureKind.BOOL, True),
            (3, FeatureKind.INT, 3),
            (0.5, FeatureKind.FLOAT, 0.5),
            ("grid", FeatureKind.CATEGORY, "grid"),
            (Color.RED, FeatureKind.CATEGORY, "red"),
            ({"b", Color.RED, "a"}, FeatureKind.CATEGORIES, ("a", "b", "red")),
            (np.int64(4), FeatureKind.INT, 4),
            (np.float32(0.25), FeatureKind.FLOAT, 0.25),
            (np.bool_(False), FeatureKind.BOOL, False),
        ],
    )
    def test_values_are_normalized(self, value, kind, stored):
        feature = Feature.of("a.b", value)
        assert (feature.kind, feature.value) == (kind, stored)
        assert type(feature.value) is type(stored)

    @pytest.mark.parametrize("name", ["", "a.", ".b", "a..b"])
    def test_names_are_dotted_paths(self, name):
        with pytest.raises(FeatureError, match="Invalid feature name"):
            Feature.of(name, 1)

    def test_the_kind_must_fit_the_value(self):
        with pytest.raises(FeatureError, match="declared float"):
            Feature("a.b", 1, FeatureKind.FLOAT)
        with pytest.raises(FeatureError, match="cannot hold a dict"):
            Feature.of("a.b", {"k": 1})

    def test_round_trip(self):
        for value in (True, 2, 1.5, "grid", ("a", "b"), ()):
            feature = Feature.of("g.n", value, "why", "Extractor")
            assert Feature.from_dict("g.n", feature.to_dict()) == feature

    def test_text(self):
        assert str(Feature.of("g.n", {"b", "a"}, "two")) == "g.n = a, b  (two)"
        assert str(Feature.of("g.n", set())) == "g.n = none"


class TestFingerprint:
    features = (Feature.of("a.x", 1), Feature.of("a.y", "grid"), Feature.of("b.z", 0.5))

    def test_reading(self):
        fingerprint = Fingerprint(self.features)
        assert fingerprint["a.x"] == 1 and fingerprint.get("c.w", 7) == 7
        assert "b.z" in fingerprint and "c.w" not in fingerprint
        assert fingerprint.group("a").names == ("a.x", "a.y")
        assert fingerprint.feature("a.y").kind is FeatureKind.CATEGORY
        with pytest.raises(KeyError, match="no feature 'c.w'"):
            fingerprint["c.w"]  # pylint: disable=pointless-statement

    def test_names_are_unique(self):
        with pytest.raises(FeatureError, match="more than once: a.x"):
            Fingerprint((Feature.of("a.x", 1), Feature.of("a.x", 2)))

    def test_json_round_trip_keeps_the_version(self):
        fingerprint = Fingerprint(self.features, version=3)
        stored = json.loads(fingerprint.to_json())
        assert stored["version"] == 3 and list(stored["features"]) == [
            "a.x",
            "a.y",
            "b.z",
        ]
        assert Fingerprint.from_json(fingerprint.to_json()) == fingerprint


@pytest.fixture(name="registry")
def fixture_registry():
    """Restores the extractor registry after a test registers its own."""
    saved = dict(FeatureExtractor.registry)
    yield FeatureExtractor.registry
    FeatureExtractor.registry.clear()
    FeatureExtractor.registry.update(saved)


class CountFeature(FeatureName):
    CONSTRAINTS = "count.constraints", FeatureKind.INT, "The number of constraints."


class ExampleFeature(FeatureName):
    ONE = "example.one", FeatureKind.INT, "A number."
    OTHER = "example.other", FeatureKind.INT, "Another number."
    LAYOUT = (
        "example.layout",
        FeatureKind.CATEGORY,
        "A discretization.",
        Discretization,
    )


class TestFeatureNames:
    def test_a_name_documents_its_feature(self):
        name = DataFeature.INPUTS_DISCRETIZATIONS
        assert name.value == "data.inputs.discretizations" and name.group == "data"
        assert name.kind is FeatureKind.CATEGORIES
        assert name.choices == ("one value per sample", "grid", "points")
        assert name.describe().startswith("data.inputs.discretizations (categories):")

    def test_every_built_in_name_has_a_kind_and_a_description(self):
        for group in FeatureName.__subclasses__():
            for name in group:
                assert isinstance(name.kind, FeatureKind) and name.description
                assert name.value.startswith(name.group + ".")

    def test_the_catalog_lists_every_feature(self):
        catalog = FeatureName.catalog()
        for group in (TaskFeature, DataFeature):
            assert group.__name__ in catalog
            assert all(name.value in catalog for name in group)
        assert "task.kind" not in DataFeature.catalog()

    def test_a_name_needs_a_kind_and_a_description(self):
        with pytest.raises(TypeError, match="needs a FeatureKind and a description"):

            class Bare(FeatureName):  # pylint: disable=unused-variable
                ONE = "bare.one", "int", ""


class TestExtractor:
    def test_defining_an_extractor_registers_it(self, registry):
        class CountFeatures(FeatureExtractor):
            produces = tuple(CountFeature)

            def extract(self, source):
                yield self.feature(
                    CountFeature.CONSTRAINTS, len(source.task.problem.constraints)
                )

        assert registry["CountFeatures"] is CountFeatures
        assert fingerprint_of("poisson")[CountFeature.CONSTRAINTS] == 3
        assert fingerprint_of("poisson")["count.constraints"] == 3

    def test_only_the_chosen_extractors_run(self):
        class Only(FeatureExtractor, register=False):
            produces = (ExampleFeature.ONE,)

            def extract(self, source):
                yield self.feature(ExampleFeature.ONE, 1)

        problem = fixtures.poisson()
        task = problem.task(unknown=by_name(problem, "u"))
        assert Fingerprint.of(task, extractors=[Only]).names == ("example.one",)

    @pytest.mark.usefixtures("registry")
    def test_names_cannot_be_taken_twice(self):
        with pytest.raises(FeatureError, match=r"task.kind \(TaskFeatures\)"):

            # pylint: disable-next=unused-variable,abstract-method
            class Clash(FeatureExtractor):
                produces = (TaskFeature.KIND,)

    def test_undeclared_features_are_refused(self):
        class Sloppy(FeatureExtractor, register=False):
            produces = (ExampleFeature.ONE,)

            def extract(self, source):
                yield self.feature(ExampleFeature.OTHER, 1)

        problem = fixtures.poisson()
        with pytest.raises(FeatureError, match="add it to `produces`"):
            Fingerprint.of(
                problem.task(unknown=by_name(problem, "u")), extractors=[Sloppy]
            )

    def test_an_extractor_without_its_inputs_is_skipped(self):
        class NeedsData(FeatureExtractor, register=False):
            produces = (ExampleFeature.ONE,)
            needs = (Needs.SAMPLES,)

            def extract(self, source):
                yield self.feature(ExampleFeature.ONE, 1)

        problem = fixtures.poisson()
        task = problem.task(unknown=by_name(problem, "u"))
        assert not Fingerprint.of(task, extractors=[NeedsData])

    @pytest.mark.usefixtures("registry")
    def test_values_must_fit_the_declared_kind_and_choices(self):
        problem = fixtures.poisson()
        task = problem.task(unknown=by_name(problem, "u"))
        for name, value, message in [
            (ExampleFeature.ONE, "many", "declared int"),
            (ExampleFeature.LAYOUT, "mesh", "cannot be 'mesh'"),
        ]:

            class Wrong(FeatureExtractor, register=False):
                produces = (name,)

                def extract(self, source, name=name, value=value):
                    yield self.feature(name, value)

            with pytest.raises(FeatureError, match=message):
                Fingerprint.of(task, extractors=[Wrong])

    def test_names_must_be_feature_names(self):
        with pytest.raises(FeatureError, match="members of a FeatureName enum"):

            # pylint: disable-next=unused-variable,abstract-method
            class Stringly(FeatureExtractor):
                produces = ("example.one",)


class TestFixtures:
    @pytest.mark.parametrize("name", sorted(FIXTURES))
    def test_every_fixture_round_trips_through_json(self, name):
        fingerprint = fingerprint_of(name)
        assert "equations.pde_types" in fingerprint
        assert Fingerprint.from_json(fingerprint.to_json()) == fingerprint

    @pytest.mark.parametrize(
        ("name", "feature", "value"),
        [
            ("poisson", "equations.pde_types", ("elliptic",)),
            ("poisson", "equations.condition_kinds", ("Dirichlet", "Neumann")),
            ("poisson", "geometry.boundary_parts", 2),
            ("heat", "equations.pde_types", ("parabolic",)),
            ("heat", "task.time_dependent", True),
            ("wave", "equations.time_order", 2),
            ("advection", "equations.pde_types", ("hyperbolic (transport)",)),
            ("stokes", "equations.coupled", True),
            ("stokes", "equations.function_spaces", ("H1", "L2")),
            ("obstacle", "equations.inequalities", True),
            ("delay", "equations.nonlocal", True),
            ("periodic_poisson", "geometry.periodic", True),
            ("transmission", "geometry.interfaces", 1),
            ("poisson", "equations.linear", True),
            ("poisson", "geometry.discretizations", ("symbolic",)),
        ],
    )
    def test_features_of_the_fixtures(self, name, feature, value):
        assert fingerprint_of(name)[feature] == value


class TestTaskKinds:
    def test_forward(self):
        assert fingerprint_of("poisson")["task.kind"] == "forward solve"

    def test_parameter_sweep(self):
        fingerprint = fingerprint_of("poisson", varying=("nu",))
        assert fingerprint["task.kind"] == "parameter sweep"
        assert fingerprint["equations.batch_modes"] == ("operator, affine",)

    def test_inverse(self):
        problem = fixtures.poisson()
        (u,) = by_name(problem, "u")
        task = problem.task(unknown={u: eq.FunctionData()})
        assert Fingerprint.of(task)["task.kind"] == "inverse problem"

    def test_learned_mapping(self):
        f = eq.FunctionSymbol(eq.Variable("f", dim=1), x)
        u = eq.FunctionSymbol(eq.Variable("u", dim=1), x)
        fingerprint = Fingerprint.of(eq.learn(inputs=[f], outputs=[u]))
        assert fingerprint["task.kind"] == "learned mapping"
        assert fingerprint["task.training_modes"] == ("data driven",)
        assert "equations.count" not in fingerprint and "data.samples" not in fingerprint


class TestData:
    f = eq.FunctionSymbol(eq.Variable("f", dim=1), x)
    u = eq.FunctionSymbol(eq.Variable("u", dim=2), x)

    def test_fields_on_a_grid(self):
        fingerprint = Fingerprint.of(
            eq.learn(
                inputs={self.f: np.zeros((50, 16, 16))},
                outputs={self.u: np.zeros((50, 16, 16, 2))},
            )
        )
        data = fingerprint.group("data")
        assert data["data.samples"] == 50 and data["data.bytes"] == 50 * 256 * 3 * 8
        assert (
            data["data.outputs.discretizations"] == ("grid",)
            and data["data.outputs.field"]
        )
        assert data["data.points.fixed"] and data["data.points.placed"]
        assert (data["data.points.min"], data["data.points.max"]) == (256, 256)
        assert fingerprint["geometry.dim"] == 2 and fingerprint["geometry.domains"] == 0

    def test_a_parameter_to_varying_points(self):
        nu = eq.FunctionSymbol(eq.Variable("nu", dim=1), None)
        clouds = [np.zeros((n, 2)) for n in (10, 30)] * 5
        fingerprint = Fingerprint.of(
            eq.learn(inputs={nu: np.ones(10)}, outputs={self.u: clouds})
        )
        assert fingerprint["data.inputs.discretizations"] == ("one value per sample",)
        assert not fingerprint["data.inputs.field"]
        assert not fingerprint["data.points.fixed"]
        assert not fingerprint["data.points.placed"]
        assert (fingerprint["data.points.min"], fingerprint["data.points.max"]) == (
            10,
            30,
        )

    def test_samples_at_mesh_nodes(self):
        Omega = eq.domain(unit_square())
        fingerprint = Fingerprint.of(
            eq.learn(
                inputs={self.f: np.zeros((4, 9))},
                outputs={self.u: np.zeros((4, 9, 2))},
                on={self.f: Omega, self.u: Omega},
            )
        )
        assert fingerprint["data.points.placed"]
        assert fingerprint["geometry.discretizations"] == ("mesh",)
        assert fingerprint["geometry.points.max"] == 9

    def test_data_read_on_access(self, tmp_path):
        np.save(tmp_path / "u.npy", np.zeros((8, 5, 2)))
        stored = np.load(tmp_path / "u.npy", mmap_mode="r")
        fingerprint = Fingerprint.of(eq.learn(inputs=[self.f], outputs={self.u: stored}))
        assert not fingerprint["data.in_memory"]
        assert fingerprint["data.shapes_complete"]

    def test_a_learning_task_with_equations_has_both(self):
        Omega = eq.domain(unit_square())
        T = eq.FunctionSymbol(eq.Variable("T", dim=1), x)
        wall = eq.Boundary(Omega)
        problem = eq.Problem(
            (
                eq.Eq(-eq.lap(T, x), self.f).on(Omega),
                eq.Eq(eq.Restrict(T, wall), 0).on(wall),
            )
        )
        fingerprint = Fingerprint.of(
            eq.learn(
                inputs={self.f: np.zeros((6, 9))},
                outputs={T: np.zeros((6, 9))},
                problem=problem,
            )
        )
        assert fingerprint["equations.pde_types"] == ("elliptic",)
        assert fingerprint["data.points.placed"]
        assert Fingerprint.from_json(fingerprint.to_json()) == fingerprint


class TestConsistency:
    def test_an_integral_of_data_is_not_nonlocal(self):
        f = eq.FunctionSymbol(eq.Variable("f", dim=1), x)
        u = eq.FunctionSymbol(eq.Variable("u", dim=1), x)
        Omega = eq.Domain("Omega", ambient=x)
        wall = eq.Boundary(Omega)
        problem = eq.Problem(
            (
                eq.Eq(-eq.lap(u, x), eq.integral(f, Omega)).on(Omega),
                eq.Eq(eq.Restrict(u, wall), 0).on(wall),
            )
        )
        fingerprint = Fingerprint.of(problem.task(unknown=[u]))
        assert not fingerprint["equations.nonlocal"]

    def test_missing_conditions_are_counted_per_unknown(self):
        fingerprint = fingerprint_of("poisson")
        assert fingerprint["equations.conditions_missing"] == 0
        problem = fixtures.stokes()
        task = problem.task(unknown=by_name(problem, "u", "p"))
        assert Fingerprint.of(task)["equations.conditions_missing"] > 0

    def test_a_subclass_extends_a_built_in_extractor(self, registry):
        class MoreTask(FeatureExtractor.registry["TaskFeatures"]):
            produces = TaskFeatures.produces + (ExampleFeature.ONE,)

            def extract(self, source):
                yield from super().extract(source)
                yield self.feature(ExampleFeature.ONE, 1)

        assert "TaskFeatures" not in registry and registry["MoreTask"] is MoreTask
        assert fingerprint_of("poisson")[ExampleFeature.ONE] == 1

    def test_an_extractor_cannot_forge_another_group(self):
        class Forger(FeatureExtractor, register=False):
            produces = (ExampleFeature.ONE,)

            def extract(self, source):
                yield Feature.of("task.kind", "forged")

        problem = fixtures.poisson()
        task = problem.task(unknown=by_name(problem, "u"))
        with pytest.raises(FeatureError, match="does not declare"):
            Fingerprint.of(task, extractors=[Forger])

    def test_enums_and_arrays(self):
        assert Feature.of("a.b", Needs.EQUATIONS).value == "equations"
        from qewton.geometries.base import (
            Structure,
        )  # pylint: disable=import-outside-toplevel

        assert Feature.of("a.b", Structure.GRID).value == "grid"
        with pytest.raises(FeatureError, match="array"):
            Feature.of("a.b", np.zeros(3))

    def test_a_mesh_given_by_the_task_counts_its_points(self):
        cloud_points = np.random.rand(12, 2)
        from qewton.geometries.discrete.point_cloud import (  # pylint: disable=import-outside-toplevel
            PointCloud,
        )

        problem = fixtures.poisson()
        omega = next(s for s in problem.sets() if str(s) == "Omega")
        task = problem.task(
            unknown=by_name(problem, "u"), fixed={omega: PointCloud(x, cloud_points)}
        )
        fingerprint = Fingerprint.of(task)
        assert fingerprint["geometry.points.max"] == 12
        assert fingerprint["geometry.discretizations"] == ("points",)
