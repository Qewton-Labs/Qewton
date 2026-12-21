"""The task, equation and geometry features of every task of the catalog of
`qewton.problems.equations`."""

# pylint: disable=missing-function-docstring
import pytest

from qewton.problems.equations.tests.catalog import CASES, Case, cases
from qewton.problems.fingerprint import (
    DataFeatures,
    EquationFeature,
    EquationFeatures,
    Extractor,
    Fingerprint,
    GeometryFeature,
    GeometryFeatures,
    TaskFeature,
    TaskFeatures,
)

FINGERPRINTS = {case.name: Fingerprint.of(case.build()) for case in CASES}


def test_the_groups_run_in_order():
    built_in = (TaskFeatures, EquationFeatures, GeometryFeatures, DataFeatures)
    assert tuple(Extractor.registry.values())[:4] == built_in


@pytest.mark.parametrize("case", cases("fingerprint"))
def test_every_feature_is_there(case: Case):
    names = set(FINGERPRINTS[case.name].names)
    expected = {str(n) for n in (*TaskFeature, *EquationFeature, *GeometryFeature)}
    assert expected - names <= {str(GeometryFeature.POINTS_MAX)}


@pytest.mark.parametrize("case", cases("fingerprint"))
def test_the_fingerprint_survives_json(case: Case):
    fingerprint = FINGERPRINTS[case.name]
    assert Fingerprint.from_json(fingerprint.to_json()) == fingerprint


@pytest.mark.parametrize("case", cases("direction"))
def test_the_direction(case: Case):
    assert FINGERPRINTS[case.name][TaskFeature.DIRECTION] == case.direction.value


@pytest.mark.parametrize("case", cases("batch kind"))
def test_the_batch_kind(case: Case):
    assert FINGERPRINTS[case.name][TaskFeature.BATCH_KIND] == case.batch_kind.value


@pytest.mark.parametrize("case", cases("types"))
def test_the_types_of_the_bulk_equations(case: Case):
    fingerprint = FINGERPRINTS[case.name]
    assert fingerprint[EquationFeature.PDE_TYPES] == tuple(
        sorted({t.value for t in case.types})
    )
    assert fingerprint[EquationFeature.NONLINEARITY] == tuple(
        sorted({n.value for n in case.nonlinearity})
    )


@pytest.mark.parametrize("case", cases("coverage"))
def test_the_gaps(case: Case):
    assert FINGERPRINTS[case.name][EquationFeature.GAPS] == len(case.gaps)


@pytest.mark.parametrize(
    "name, feature, value",
    [
        ("poisson", GeometryFeature.DIM, 2),
        ("poisson", GeometryFeature.DOMAIN_KINDS, ("mesh",)),
        ("poisson", GeometryFeature.POINTS_MAX, 4),
        ("poisson", GeometryFeature.BOUNDARY_PARTS, 4),
        ("poisson", EquationFeature.CONSTRAINT_KINDS, ("boundary", "bulk")),
        ("poisson", EquationFeature.LINEARITY, "affine"),
        ("poisson", EquationFeature.SYMMETRY, ("symmetric",)),
        ("poisson", TaskFeature.TIME_DEPENDENT, False),
        ("stokes", EquationFeature.COUPLED, True),
        ("stokes", EquationFeature.BLOCKS, 1),
        ("obstacle", EquationFeature.INEQUALITIES, True),
        ("obstacle", EquationFeature.COMPLEMENTARITY, True),
        ("transmission", GeometryFeature.SUBDOMAINS, 2),
        ("transmission", GeometryFeature.INTERFACES, 1),
        ("periodic", GeometryFeature.PERIODIC, True),
        ("heat", TaskFeature.TIME_DEPENDENT, True),
        ("heat", EquationFeature.TIME_ORDER, 1),
        ("wave", EquationFeature.TIME_ORDER, 2),
        ("advection", EquationFeature.SPACE_ORDER, 1),
        ("advection", EquationFeature.SYMMETRY, ("nonsymmetric",)),
        ("burgers", EquationFeature.LINEARITY, "nonlinear"),
        ("burgers", GeometryFeature.DIM, 1),
        ("burgers", GeometryFeature.DOMAIN_KINDS, ("symbolic",)),
        ("delay", EquationFeature.NONLOCAL, True),
        ("delay", GeometryFeature.DOMAINS, 0),
        ("parameter study", TaskFeature.VARYING, 1),
        ("parameter study", EquationFeature.BATCH_MODES, ("operator, linear",)),
        ("operator learning", EquationFeature.BATCH_MODES, ("source",)),
        ("operator learning", TaskFeature.NOISY, True),
        ("coefficient identification", TaskFeature.OBSERVED, 1),
        ("coefficient identification", EquationFeature.OPEN, 1),
        ("coefficient identification", EquationFeature.COUPLED, False),
        ("initial-value identification", EquationFeature.BLOCKS, 2),
        ("initial-value identification", EquationFeature.COUPLED, False),
        ("data only", TaskFeature.EQUATIONS, False),
        ("data only", EquationFeature.CONSTRAINTS, 0),
        ("data only", EquationFeature.PDE_TYPES, ()),
        ("data only", GeometryFeature.DIM, 2),
        ("data only", GeometryFeature.DOMAINS, 0),
    ],
)
def test_a_feature_of_a_case(name, feature, value):
    assert FINGERPRINTS[name][feature] == value


def test_reasons_name_what_holds():
    fingerprint = FINGERPRINTS["poisson with an open side"]
    assert fingerprint.feature(EquationFeature.GAPS).why == (
        "u: no boundary constraint on right"
    )
    assert FINGERPRINTS["periodic"].feature(GeometryFeature.PERIODIC).why == (
        "left ~ right"
    )
    assert FINGERPRINTS["stokes"].feature(EquationFeature.PDE_TYPES).why == (
        "1: elliptic; 2: other type"
    )
    assert FINGERPRINTS["coefficient identification"].feature(
        TaskFeature.DIRECTION
    ).why == ("nu is determined only with observations")
