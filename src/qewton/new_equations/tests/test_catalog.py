"""The catalog of complete tasks, checked against what the analyses find."""

import pytest

from qewton.new_equations import (
    Analysis,
    CoverageAnalysis,
    PdeTypeAnalysis,
    TaskKindAnalysis,
)
from qewton.new_equations.tests.catalog import CASES, Case


def cases(aspect: str) -> list:
    """The catalog as test parameters; a case with a known defect in `aspect` is
    expected to fail, for its reason."""
    return [
        pytest.param(
            case,
            id=case.name,
            marks=(
                [pytest.mark.xfail(strict=True, reason=case.defects[aspect])]
                if aspect in case.defects
                else []
            ),
        )
        for case in CASES
    ]


@pytest.mark.parametrize("case", cases("report"))
def test_the_report_lists_every_analysis(case: Case):
    text = str(case.build().report)
    assert all(kind.title in text for kind in Analysis.registry.values())


@pytest.mark.parametrize("case", cases("direction"))
def test_the_direction(case: Case):
    assert case.build().report[TaskKindAnalysis].direction is case.direction


@pytest.mark.parametrize("case", cases("batch kind"))
def test_the_batch_kind(case: Case):
    assert case.build().report[TaskKindAnalysis].batch_kind is case.batch_kind


@pytest.mark.parametrize("case", cases("types"))
def test_the_types_of_the_bulk_equations(case: Case):
    analysis = case.build().report[PdeTypeAnalysis]
    assert tuple(analysis.types.values()) == case.types
    assert tuple(analysis.nonlinearity.values()) == case.nonlinearity


@pytest.mark.parametrize("case", cases("coverage"))
def test_the_coverage(case: Case):
    gaps = case.build().report[CoverageAnalysis].gaps
    assert tuple(f"{gap.unknown}: {gap}" for gap in gaps) == case.gaps


def test_the_cases_have_their_own_names():
    names = [case.name for case in CASES]
    assert len(set(names)) == len(names)
