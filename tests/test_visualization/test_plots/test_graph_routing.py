"""The courses of a graph plot's edges (`plots.graph.routing`)."""

import pytest

from qewton.visualization.plots.graph.routing import (
    VISIBLE_DISTANCE,
    course_crosses_box,
    course_through,
    grow,
    route,
    sample_course,
    segment_crosses_box,
)

CARD = (2.0, -0.5, 3.0, 0.5)


def test_an_edge_with_nothing_in_its_way_takes_the_direct_course():
    assert route((0.0, 0.0), (5.0, 0.0), [(2.0, 1.0, 3.0, 2.0)]) == []


def test_an_edge_goes_around_a_card_in_its_way():
    waypoints = route((0.0, 0.0), (5.0, 0.0), [CARD])
    assert waypoints
    course = course_through([(0.0, 0.0), *waypoints, (5.0, 0.0)])
    assert not course_crosses_box(course, grow(CARD, VISIBLE_DISTANCE))


def test_a_course_leaves_and_enters_its_ports_horizontally():
    course = course_through([(0.0, 0.0), (1.0, 2.0), (4.0, 2.0), (5.0, 0.0)])
    (start, control1, _, _), (_, _, control2, end) = course[0], course[-1]
    assert control1[1] == start[1] and control1[0] > start[0]
    assert control2[1] == end[1] and control2[0] < end[0]


def test_a_detour_does_not_swing_back_past_its_output():
    # A long last stretch must not pull the first corner's curve behind
    # the output it leaves.
    course = course_through([(0.0, 0.0), (0.5, 1.0), (20.0, 1.0), (20.5, 0.0)])
    assert min(x for x, _ in sample_course(course)) >= -1e-9


def test_a_detour_much_longer_than_the_edge_is_not_taken():
    wall = (2.0, -50.0, 3.0, 50.0)
    assert route((0.0, 0.0), (5.0, 0.0), [wall]) == []


@pytest.mark.parametrize(
    "a, b, crosses",
    [
        ((0.0, 0.0), (5.0, 0.0), True),
        ((0.0, 0.5), (5.0, 0.5), False),  # along the border
        ((0.0, 1.0), (5.0, 1.0), False),
        ((2.5, 0.0), (2.5, 0.2), True),  # inside
    ],
)
def test_a_segment_crosses_a_box_only_through_its_inside(a, b, crosses):
    assert segment_crosses_box(a, b, CARD) is crosses
