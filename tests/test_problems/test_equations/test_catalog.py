"""The catalog of complete tasks, checked against what the analyses find."""

import pytest

from qewton.problems.equations import (
    Analysis,
    CoverageAnalysis,
    PdeTypeAnalysis,
    TaskKindAnalysis,
)
from qewton.problems.equations.tests.catalog import CASES, Case, cases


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
