from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from common.data import clean
from segment_intersection.oracle import (
    CROSS,
    ENDPOINT,
    NONE,
    OVERLAP,
    TOUCH,
    as_segments,
    classify,
    classify_pairs,
    count_intersections,
    intersecting_pairs,
    on_segment,
    orient,
    segments_from_trips,
    segments_intersect,
)


# ---------------------------------------------------------------- predicates
def test_orient_signs():
    assert orient((0, 0), (4, 0), (2, 3)) == 1  # left of the line
    assert orient((0, 0), (4, 0), (2, -3)) == -1  # right
    assert orient((0, 0), (4, 0), (9, 0)) == 0  # collinear, even outside the segment
    assert orient((1, 1), (1, 1), (5, 7)) == 0  # p == q: everything is collinear


def test_on_segment_needs_the_point_inside_the_box():
    assert on_segment((0, 0), (4, 4), (2, 2))
    assert on_segment((0, 0), (4, 4), (4, 4))  # closed: endpoints count
    assert not on_segment((0, 0), (4, 4), (5, 5))
    assert on_segment((3, 0), (3, 6), (3, 2))  # vertical


# ---------------------------------------------------------------- every degenerate case, drawn by hand
CASES = [
    # general position
    ("crossing X", (0, 0, 4, 4), (0, 4, 4, 0), CROSS),
    ("disjoint, not parallel", (0, 0, 1, 1), (3, 0, 4, -2), NONE),
    ("would cross if extended", (0, 0, 1, 1), (3, 0, 0, 5), NONE),
    ("parallel, disjoint", (0, 0, 4, 0), (0, 1, 4, 1), NONE),
    ("vertical crosses horizontal", (2, -1, 2, 3), (0, 1, 4, 1), CROSS),
    # endpoints
    ("shared endpoint at an angle", (0, 0, 4, 0), (4, 0, 6, 3), ENDPOINT),
    ("same pickup point", (5, 5, 9, 1), (5, 5, 0, 8), ENDPOINT),
    ("T-junction", (0, 0, 4, 0), (2, 0, 2, 5), TOUCH),
    ("T-junction on a vertical", (3, 0, 3, 6), (0, 2, 3, 2), TOUCH),
    ("endpoint just off the other segment", (0, 0, 4, 0), (2, 1, 2, 5), NONE),
    # collinear
    ("collinear, disjoint", (0, 0, 2, 0), (3, 0, 5, 0), NONE),
    ("collinear, end to end", (0, 0, 2, 2), (2, 2, 5, 5), ENDPOINT),
    ("collinear, partial overlap", (0, 0, 4, 0), (2, 0, 6, 0), OVERLAP),
    ("collinear, one inside the other", (0, 0, 6, 6), (2, 2, 3, 3), OVERLAP),
    ("identical segments", (1, 2, 7, 3), (1, 2, 7, 3), OVERLAP),
    ("identical, opposite direction", (1, 2, 7, 3), (7, 3, 1, 2), OVERLAP),
    ("vertical, collinear overlap", (3, 0, 3, 5), (3, 4, 3, 9), OVERLAP),
    ("vertical, collinear disjoint", (3, 0, 3, 2), (3, 4, 3, 9), NONE),
    ("vertical, end to end", (3, 0, 3, 4), (3, 4, 3, 9), ENDPOINT),
    # zero-length trips (points)
    ("point inside a segment", (2, 2, 2, 2), (0, 0, 4, 4), TOUCH),
    ("point at an endpoint", (4, 4, 4, 4), (0, 0, 4, 4), ENDPOINT),
    ("point on the line, beyond the segment", (5, 5, 5, 5), (0, 0, 4, 4), NONE),
    ("point off the line", (1, 3, 1, 3), (0, 0, 4, 4), NONE),
    ("two equal points", (7, 7, 7, 7), (7, 7, 7, 7), ENDPOINT),
    ("two different points", (7, 7, 7, 7), (7, 8, 7, 8), NONE),
]


@pytest.mark.parametrize(("s", "t", "kind"), [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_classify_hand_drawn_cases(s, t, kind):
    assert classify(s, t) == kind
    assert segments_intersect(s, t) == (kind != NONE)


@pytest.mark.parametrize(("s", "t", "kind"), [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_classify_ignores_order_and_direction(s, t, kind):
    """Swapping the two segments, or walking either one backwards, never changes the answer."""
    rev = lambda seg: (seg[2], seg[3], seg[0], seg[1])  # noqa: E731
    for u, v in [(t, s), (rev(s), t), (s, rev(t)), (rev(t), rev(s))]:
        assert classify(u, v) == kind


def test_exact_at_real_coordinate_scale():
    """UTM millimetres near NYC (x ~ 5.8e8, y ~ 4.5e9): a point half a millimetre off a 30 km line is off it."""
    x0, y0 = 583_000_123, 4_507_000_456
    a, b = (x0, y0), (x0 + 30_000_000, y0 + 10_000_001)  # 30 km east, 10 km north (an odd slope)
    mid = (x0 + 15_000_000, y0 + 5_000_000)  # 0.5 mm below the line: not on it
    long_seg = (*a, *b)
    assert orient(a, b, mid) == -1
    assert classify((*mid, mid[0], mid[1] + 5_000), long_seg) == CROSS  # passes from below to above
    assert classify((*mid, mid[0] - 3_000, mid[1] - 5_000), long_seg) == NONE  # stays below
    exact = (x0 + 30_000_000 * 2, y0 + 10_000_001 * 2)  # on the line, beyond b
    assert classify((*b, *exact), long_seg) == ENDPOINT


# ---------------------------------------------------------------- an independent check: exact parameters
def _kind_by_parameters(s, t):
    """Solve a + u (b - a) = c + v (d - c) with exact fractions: a different method from orientation tests."""

    def cross(p, q):
        return p[0] * q[1] - p[1] * q[0]

    def sub(p, q):
        return (p[0] - q[0], p[1] - q[1])

    a, b, c, d = (s[0], s[1]), (s[2], s[3]), (t[0], t[1]), (t[2], t[3])
    if a == b and c == d:
        return ENDPOINT if a == c else NONE
    if a == b:  # make the first one the proper segment
        a, b, c, d = c, d, a, b
    r, w = sub(b, a), sub(d, c)
    denom = cross(r, w)
    if denom != 0:  # lines meet in one point
        u = Fraction(cross(sub(c, a), w), denom)
        v = Fraction(cross(sub(c, a), r), denom)
        if not (0 <= u <= 1 and 0 <= v <= 1):
            return NONE
        if 0 < u < 1 and 0 < v < 1:
            return CROSS
        return ENDPOINT if u in (0, 1) and v in (0, 1) else TOUCH
    if cross(sub(c, a), r) != 0:
        return NONE  # parallel lines, or a point off the line
    # collinear: positions of c and d along a -> b, with a at 0 and b at 1
    rr = r[0] * r[0] + r[1] * r[1]
    tc = Fraction(sub(c, a)[0] * r[0] + sub(c, a)[1] * r[1], rr)
    td = Fraction(sub(d, a)[0] * r[0] + sub(d, a)[1] * r[1], rr)
    lo, hi = max(Fraction(0), min(tc, td)), min(Fraction(1), max(tc, td))
    if lo > hi:
        return NONE
    if lo < hi:
        return OVERLAP
    return ENDPOINT if lo in (0, 1) and lo in (tc, td) else TOUCH


@pytest.mark.parametrize("seed", range(5))
def test_matches_exact_parameters_on_a_tiny_grid(seed):
    """Random segments with endpoints on a 5 x 5 grid: full of shared endpoints, collinear and zero-length cases."""
    rng = np.random.default_rng(seed)
    segs = rng.integers(0, 5, size=(60, 4))
    pairs = classify_pairs(segs)
    for i, j in combinations(range(len(segs)), 2):
        expected = _kind_by_parameters(tuple(segs[i].tolist()), tuple(segs[j].tolist()))
        assert pairs.get((i, j), NONE) == expected, (segs[i], segs[j])


def test_tiny_grid_cases_cover_every_kind():
    """The random test above would mean little if it never met a degenerate case."""
    segs = np.random.default_rng(0).integers(0, 5, size=(60, 4))
    assert set(classify_pairs(segs).values()) == {CROSS, ENDPOINT, TOUCH, OVERLAP}


# ---------------------------------------------------------------- all pairs
def test_intersecting_pairs_small_picture():
    segs = [
        (0, 0, 4, 4),  # 0: crosses 1, touches 2 at its end, overlaps 4
        (0, 4, 4, 0),  # 1
        (4, 4, 6, 2),  # 2: shares (4, 4) with 0
        (10, 10, 12, 12),  # 3: far away
        (0, 0, 1, 1),  # 4: a piece of 0, starting where 0 starts
    ]
    assert classify_pairs(segs) == {(0, 1): CROSS, (0, 2): ENDPOINT, (0, 4): OVERLAP}
    assert intersecting_pairs(segs) == [(0, 1), (0, 2), (0, 4)]
    assert count_intersections(segs) == 3


def test_duplicate_trips_are_two_rows():
    """Trips are row ids: two identical segments are a pair, not one segment."""
    assert intersecting_pairs([(1, 1, 3, 3)] * 3) == [(0, 1), (0, 2), (1, 2)]


def test_bounding_boxes_that_only_touch_still_count():
    assert intersecting_pairs([(0, 0, 2, 0), (2, 0, 2, 5)]) == [(0, 1)]


@pytest.mark.parametrize("segs", [[], np.empty((0, 4), dtype=np.int64), [(0, 0, 1, 1)]])
def test_fewer_than_two_segments(segs):
    assert intersecting_pairs(segs) == []


def test_floats_and_bad_shapes_are_refused():
    with pytest.raises(ValueError, match="to_int_mm"):
        as_segments([(0.0, 0.0, 1.5, 1.5)])
    with pytest.raises(ValueError, match="shape"):
        as_segments([(0, 0, 1)])


# ---------------------------------------------------------------- from trips
def test_segments_from_cleaned_trips(raw_rows):
    trips, _ = clean(raw_rows(40))
    segs = segments_from_trips(trips)
    assert segs.shape == (40, 4) and segs.dtype == np.int64
    assert segs[0, 0] == round(trips["pickup_x"][0] * 1000)  # millimetres
    assert segs[3, 3] == round(trips["dropoff_y"][3] * 1000)
    pairs = classify_pairs(segs)
    assert pairs  # the test trips run from near Midtown towards the Upper East Side and cross often
    for i, j in pairs:
        assert classify(tuple(segs[i].tolist()), tuple(segs[j].tolist())) != NONE
