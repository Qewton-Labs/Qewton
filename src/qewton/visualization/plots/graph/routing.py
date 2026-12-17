"""The courses of a graph plot's edges: the direct curve from an output to
an input where it passes no card, otherwise a smooth detour around the
cards, found as the shortest way through the corners of the cards grown by
a clearance.

The layout routes in screen coordinates, y growing downward; a course
mirrored vertically is the course through the mirrored points, so
renderers smooth the plot's (upward) points the same way. A box is ``(x0, y0, x1, y1)``; a course is a list of
cubic Bézier pieces ``(start, control1, control2, end)`` that leaves its
output and enters its input horizontally.
"""

import heapq
import math

#: Distance a course keeps from the cards it passes.
VISIBLE_DISTANCE = 0.08
#: Distances the corners of a card are grown by for the search; the
#: smoothed curve cuts corners a little, so the search keeps more distance
#: than the course must, more on each retry.
SEARCH_CLEARANCES = (0.22, 0.33, 0.47)
#: A detour longer than this times the direct distance is not taken.
MAX_DETOUR = 3.0
#: Samples per piece for crossing tests, labels and hover points.
SAMPLES = 24


def control_offset(distance: float) -> float:
    """Length of the horizontal handles of a direct course whose input lies
    `distance` to the right of its output (left if negative): half the
    distance forward, a short loop backward.

    Args:
        distance: Horizontal distance from output to input.

    Returns:
        float: The handle length.
    """
    return 0.5 * distance if distance >= 0 else 0.6 * math.sqrt(-distance)


def direct_course(start, end) -> list[tuple]:
    """The direct curve from an output at `start` to an input at `end`.

    Args:
        start: ``(x, y)`` of the output.
        end: ``(x, y)`` of the input.

    Returns:
        list of tuple: One cubic piece.
    """
    offset = control_offset(end[0] - start[0])
    return [(start, (start[0] + offset, start[1]), (end[0] - offset, end[1]), end)]


def course_through(points) -> list[tuple]:
    """The course through `points`: direct between two points, otherwise a
    smooth curve with Catmull-Rom tangents at the waypoints, leaving the
    first point and entering the last horizontally to the right.

    Args:
        points: ``(x, y)`` of the output, the waypoints and the input.

    Returns:
        list of tuple: The cubic pieces.
    """
    points = [tuple(p) for p in points]
    if len(points) == 2:
        return direct_course(*points)
    last = len(points) - 1
    tangents = []
    for i, point in enumerate(points):
        if i in (0, last):
            neighbour = points[1 if i == 0 else last - 1]
            tangents.append(
                (max(abs(neighbour[0] - point[0]), _distance(point, neighbour)), 0.0)
            )
        else:
            tangents.append(
                ((points[i + 1][0] - points[i - 1][0]) / 2, (points[i + 1][1] - points[i - 1][1]) / 2)
            )
    pieces = []
    for i in range(last):
        a, b = points[i], points[i + 1]
        # A handle at most half the piece long, so a long neighbour does not
        # swing the curve back past its ends.
        reach = _distance(a, b) / 2
        ha, hb = _limited(tangents[i], reach), _limited(tangents[i + 1], reach)
        pieces.append((a, (a[0] + ha[0], a[1] + ha[1]), (b[0] - hb[0], b[1] - hb[1]), b))
    return pieces


def _limited(tangent, reach: float) -> tuple[float, float]:
    # A third of the tangent (the Bézier handle), at most `reach` long.
    hx, hy = tangent[0] / 3, tangent[1] / 3
    length = math.hypot(hx, hy)
    if length <= reach or length == 0:
        return hx, hy
    return hx * reach / length, hy * reach / length


def sample_course(course, samples: int = SAMPLES) -> list[tuple[float, float]]:
    """Points along a course, `samples` per piece, from start to end.

    Args:
        course: The cubic pieces.
        samples: Points per piece.

    Returns:
        list of tuple: The points.
    """
    points = [course[0][0]]
    for piece in course:
        for i in range(1, samples + 1):
            points.append(_point_on_piece(piece, i / samples))
    return points


def point_at(course, fraction: float) -> tuple[float, float]:
    """The point at `fraction` (0 start, 1 end) of a course's length.

    Args:
        course: The cubic pieces.
        fraction: Where along the course.

    Returns:
        tuple of float: ``(x, y)``.
    """
    points = sample_course(course)
    lengths = [0.0]
    for a, b in zip(points, points[1:]):
        lengths.append(lengths[-1] + _distance(a, b))
    target = min(1.0, max(0.0, fraction)) * lengths[-1]
    for i in range(1, len(points)):
        if lengths[i] >= target:
            step = lengths[i] - lengths[i - 1]
            s = 0.0 if step == 0 else (target - lengths[i - 1]) / step
            (ax, ay), (bx, by) = points[i - 1], points[i]
            return ax + (bx - ax) * s, ay + (by - ay) * s
    return points[-1]


def route(start, end, obstacles) -> list[tuple[float, float]]:
    """The waypoints of an edge's course: none if the direct course passes
    no obstacle, else the corners of the shortest detour around them.

    Args:
        start: ``(x, y)`` of the output.
        end: ``(x, y)`` of the input.
        obstacles: Boxes the course must not pass through, e.g. every card
            of the edge's level other than its own two.

    Returns:
        list of tuple: The waypoints between `start` and `end`; empty for
            the direct course, also if no detour is short enough.
    """
    start, end = tuple(start), tuple(end)
    visible = [grow(box, VISIBLE_DISTANCE) for box in obstacles]

    def clear(course) -> bool:
        return not any(course_crosses_box(course, box) for box in visible)

    if clear(direct_course(start, end)):
        return []
    limit = MAX_DETOUR * _distance(start, end)
    for clearance in SEARCH_CLEARANCES:
        path = _shortest_path(start, end, [grow(box, clearance) for box in obstacles])
        if path is None or _length([start, *path, end]) > limit:
            return []
        if clear(course_through([start, *path, end])):
            return path
    return []


def course_crosses_box(course, box) -> bool:
    """Whether a course passes through the inside of `box`.

    Args:
        course: The cubic pieces.
        box: ``(x0, y0, x1, y1)``.

    Returns:
        bool: Whether any part of the course is inside.
    """
    points = sample_course(course)
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    if max(xs) <= box[0] or min(xs) >= box[2] or max(ys) <= box[1] or min(ys) >= box[3]:
        return False
    return any(segment_crosses_box(a, b, box) for a, b in zip(points, points[1:]))


def segment_crosses_box(a, b, box) -> bool:
    """Whether the segment from `a` to `b` passes through the inside of
    `box` (Liang-Barsky clipping); touching its border does not count.

    Args:
        a, b: ``(x, y)`` of the ends.
        box: ``(x0, y0, x1, y1)``.

    Returns:
        bool: Whether a part of positive length lies inside.
    """
    if box[2] <= box[0] or box[3] <= box[1]:
        return False
    dx, dy = b[0] - a[0], b[1] - a[1]
    low, high = 0.0, 1.0
    for p, q in ((-dx, a[0] - box[0]), (dx, box[2] - a[0]), (-dy, a[1] - box[1]), (dy, box[3] - a[1])):
        if p == 0:
            if q <= 0:
                return False
            continue
        t = q / p
        if p < 0:
            if t > high:
                return False
            low = max(low, t)
        else:
            if t < low:
                return False
            high = min(high, t)
    return high - low > 1e-9


def grow(box, margin: float) -> tuple[float, float, float, float]:
    """`box` grown by `margin` on every side.

    Args:
        box: ``(x0, y0, x1, y1)``.
        margin: Distance; negative shrinks.

    Returns:
        tuple of float: The grown box.
    """
    return box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin


def boxes_overlap(a, b) -> bool:
    """Whether the insides of two boxes share area.

    Args:
        a, b: ``(x0, y0, x1, y1)``.

    Returns:
        bool: Whether they overlap.
    """
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _shortest_path(start, end, grown):
    # A* from start to end through the corners of the grown boxes that lie
    # inside no other box; None if there is no way.
    corners = [
        corner
        for box in grown
        for corner in ((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3]))
        if not any(_strictly_inside(corner, other) for other in grown)
    ]
    points = [start, *corners, end]
    goal = len(points) - 1

    def sees(a, b) -> bool:
        return not any(segment_crosses_box(a, b, box) for box in grown)

    cost = {0: 0.0}
    previous = {}
    queue = [(_distance(start, end), 0)]
    done = set()
    while queue:
        _, current = heapq.heappop(queue)
        if current in done:
            continue
        if current == goal:
            path = []
            at = previous.get(goal)
            while at is not None and at != 0:
                path.append(points[at])
                at = previous.get(at)
            return path[::-1]
        done.add(current)
        for following in range(1, len(points)):
            if following in done or following == current:
                continue
            if not sees(points[current], points[following]):
                continue
            through = cost[current] + _distance(points[current], points[following])
            if through < cost.get(following, math.inf):
                cost[following] = through
                previous[following] = current
                heapq.heappush(queue, (through + _distance(points[following], end), following))
    return None


def _strictly_inside(point, box) -> bool:
    return box[0] < point[0] < box[2] and box[1] < point[1] < box[3]


def _point_on_piece(piece, t: float) -> tuple[float, float]:
    (ax, ay), (bx, by), (cx, cy), (dx, dy) = piece
    u = 1 - t
    a, b, c, d = u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t
    return a * ax + b * bx + c * cx + d * dx, a * ay + b * by + c * cy + d * dy


def _distance(a, b) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _length(points) -> float:
    return sum(_distance(a, b) for a, b in zip(points, points[1:]))
