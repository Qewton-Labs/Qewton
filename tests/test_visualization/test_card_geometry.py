"""The outline of a graph card's 3D body (`renderers.plotly.card_geometry`)."""

import importlib.util

import pytest

from qewton.visualization.renderers.plotly import card_geometry as cg

pytestmark = pytest.mark.skipif(importlib.util.find_spec("shapely") is None, reason="needs shapely")


def test_the_body_is_the_area_the_card_sweeps_when_moved_by_its_depth():
    """Also inside the notches, whose walls a few bridges at tangent points
    left open or overshot."""
    from shapely.geometry import Point, Polygon

    depth = 0.1
    notches = [cg.Notch(cy=0.5, r=0.15)]
    front = cg.build_flat_polygon(0.0, 0.0, 2.0, 1.0, 0.12, notches, notches)
    body, _registry = cg.build_back_polygon(0.0, 0.0, 2.0, 1.0, 0.12, notches, notches, depth)
    swept = Polygon(body).buffer(1e-6)
    for x, y in front[::3]:
        for t in (0.0, 0.3, 0.7, 1.0):
            assert swept.contains(Point(x + t * depth, y - t * depth))
    # Nothing beyond: the body is no larger than the card and its shift.
    whole = Polygon(front).union(Polygon([(x + depth, y - depth) for x, y in front]))
    assert Polygon(body).area <= whole.convex_hull.area
    assert not swept.contains(Point(2.0 + 2 * depth, 0.5 - 0.15 - depth))
