from fractions import Fraction

from segment_intersection.degenerate import meeting_point, pair_stats, segment_stats, stats
from segment_intersection.oracle import CROSS, ENDPOINT, TOUCH

# A picture with every case, counted by hand:
#   0-3 all pass through (2, 2): two diagonals, a vertical line and a zero-length trip at the crossing;
#   4 and 5 are the same trip in opposite directions; 6 starts where 4 and 5 end.
SEGS = [
    (0, 0, 4, 4),  # 0
    (0, 4, 4, 0),  # 1: crosses 0 at (2, 2)
    (2, -1, 2, 5),  # 2: vertical, crosses 0 and 1 at (2, 2)
    (2, 2, 2, 2),  # 3: zero-length, inside 0, 1 and 2
    (10, 10, 12, 10),  # 4
    (12, 10, 10, 10),  # 5: identical to 4
    (12, 10, 14, 13),  # 6: shares (12, 10) with 4 and 5
]


def test_segment_stats_by_hand():
    assert segment_stats(SEGS) == {
        "zero_length": 1,
        "vertical": 1,  # 2; the zero-length 3 is not counted as vertical
        "shared_endpoint_locations": 2,  # (10, 10) and (12, 10)
        "identical_pairs": 1,  # (4, 5)
        # event x: 0 (x2), 4 (x2), 2 (vertical 2 twice + point 3), 10 (x2), 12 (x3), 14 (x1)
        "endpoint_events_at_shared_x": 2 + 2 + 3 + 2 + 3,
    }


def test_pair_stats_by_hand():
    assert pair_stats(SEGS) == {
        "k": 9,
        "cross_pairs": 3,  # (0, 1), (0, 2), (1, 2)
        "endpoint_pairs": 2,  # (4, 6), (5, 6)
        "touch_pairs": 3,  # 3 with each of 0, 1, 2
        "overlap_pairs": 1,  # (4, 5)
        "points_with_3plus_segments": 2,  # (2, 2) and (12, 10)
        "max_segments_through_a_point": 4,  # 0, 1, 2, 3 at (2, 2)
        "crossing_points": 1,  # (2, 2)
        "fractional_crossing_points": 0,
        "all_events_at_shared_x": 12,  # (2, 2) is already the event of the point 3: no extra event
    }


def test_pair_counts_without_points_skip_the_point_rows():
    out = pair_stats(SEGS, points=False)
    assert out == {"k": 9, "cross_pairs": 3, "endpoint_pairs": 2, "touch_pairs": 3, "overlap_pairs": 1}
    assert set(stats(SEGS, points=False)) == set(segment_stats(SEGS)) | set(out)


def test_crossing_off_the_grid_is_an_extra_event():
    segs = [(0, 0, 3, 1), (0, 1, 3, 0)]  # cross at (1.5, 0.5)
    out = pair_stats(segs)
    assert out["crossing_points"] == out["fractional_crossing_points"] == 1
    assert out["all_events_at_shared_x"] == 4  # x = 0 twice and x = 3 twice; x = 1.5 is alone


def test_meeting_points_are_exact():
    assert meeting_point((0, 0, 3, 1), (0, 1, 3, 0), CROSS) == (3, 1, 2)  # (3/2, 1/2)
    assert meeting_point((0, 0, 4, 0), (4, 0, 6, 3), ENDPOINT) == (4, 0, 1)
    assert meeting_point((0, 0, 4, 0), (2, 0, 2, 5), TOUCH) == (2, 0, 1)
    # a crossing far from the origin at real millimetre scale, checked with fractions
    s, t = (
        (583_000_000, 4_507_000_000, 583_030_001, 4_507_010_000),
        (583_000_000, 4_507_010_000, 583_030_000, 4_507_000_007),
    )
    xn, yn, d = meeting_point(s, t, CROSS)
    x, y = Fraction(xn, d), Fraction(yn, d)
    for a, b in [(s[:2], s[2:]), (t[:2], t[2:])]:  # the point is on both lines
        assert (b[0] - a[0]) * (y - a[1]) == (b[1] - a[1]) * (x - a[0])
