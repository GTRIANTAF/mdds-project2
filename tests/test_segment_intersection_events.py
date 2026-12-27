from fractions import Fraction as F

import numpy as np
import pytest

from segment_intersection.events import EventQueue, as_point, endpoints


def _drain(q):
    out = []
    while len(q):
        out.append(q.pop())
    return out


# ---------------------------------------------------------------- start and end of a segment
@pytest.mark.parametrize(
    ("seg", "start", "end"),
    [
        ((0, 0, 4, 2), (0, 0), (4, 2)),
        ((4, 2, 0, 0), (0, 0), (4, 2)),  # given right to left: start is still the left end
        ((3, 5, 3, 1), (3, 1), (3, 5)),  # vertical: start is the lower end
        ((2, 2, 2, 2), (2, 2), (2, 2)),  # zero-length: start == end
    ],
)
def test_endpoints_in_xy_order(seg, start, end):
    assert endpoints(seg) == (start, end)


def test_points_are_exact_fractions():
    p = as_point(3, 4)
    assert p == (F(3), F(4)) and all(type(c) is F for c in p)
    assert as_point(F(6, 2), 4) == p  # the same point, whatever its form
    with pytest.raises(TypeError):
        as_point(1.5, 2)


# ---------------------------------------------------------------- order
def test_pops_in_xy_order_bottom_to_top_at_equal_x():
    q = EventQueue()
    for p in [(5, 1), (2, 9), (2, -3), (F(7, 2), 0), (2, 4), (0, 100)]:
        q.push(p)
    assert [p for p, _ in _drain(q)] == [
        as_point(*p) for p in [(0, 100), (2, -3), (2, 4), (2, 9), (F(7, 2), 0), (5, 1)]
    ]


def test_from_segments_queues_every_start_and_end_once():
    segs = [
        (0, 0, 4, 4),  # 0
        (4, 4, 0, 8),  # 1: starts at (0, 8), ends at (4, 4) where 0 ends
        (0, 0, 6, 0),  # 2: starts where 0 starts
        (3, 1, 3, 1),  # 3: zero-length
        (5, 7, 5, 2),  # 4: vertical, starts at (5, 2)
    ]
    events = _drain(EventQueue.from_segments(segs))
    assert events == [
        (as_point(0, 0), [0, 2]),  # one event, both segments in U
        (as_point(0, 8), [1]),
        (as_point(3, 1), [3]),  # zero-length: one event
        (as_point(4, 4), []),  # only ends here: U is empty
        (as_point(5, 2), [4]),
        (as_point(5, 7), []),
        (as_point(6, 0), []),
    ]


# ---------------------------------------------------------------- one event per point
def test_a_point_is_queued_once():
    q = EventQueue()
    q.push((1, 1))
    q.push((1, 1))
    q.push((F(2, 2), 1), starts=7)  # same point as a Fraction, now with a segment
    assert len(q) == 1
    assert q.pop() == (as_point(1, 1), [7])


def test_a_crossing_on_an_endpoint_is_the_endpoint_event():
    q = EventQueue.from_segments([(0, 0, 4, 4)])
    q.push((F(8, 2), F(12, 3)))  # (4, 4) found as a crossing, as fractions
    assert len(q) == 2
    assert [p for p, _ in _drain(q)] == [as_point(0, 0), as_point(4, 4)]


def test_fractional_crossings_sort_among_integer_points():
    q = EventQueue.from_segments([(0, 0, 3, 1), (0, 1, 3, 0)])
    q.push((F(3, 2), F(1, 2)))  # where they cross
    assert [p for p, _ in _drain(q)] == [
        as_point(0, 0),
        as_point(0, 1),
        (F(3, 2), F(1, 2)),
        as_point(3, 0),
        as_point(3, 1),
    ]


# ---------------------------------------------------------------- memory and the sweep's direction
def test_popped_points_leave_the_set():
    q = EventQueue.from_segments([(0, 0, 2, 2), (1, 5, 3, 5)])
    assert (0, 0) in q
    q.pop()
    assert (0, 0) not in q and len(q) == 3
    assert len(q._starts) == len(q._heap) == 3  # nothing kept for points already processed


@pytest.mark.parametrize("point", [(1, 1), (1, 0), (0, 5)])
def test_cannot_push_at_or_before_the_current_event(point):
    q = EventQueue.from_segments([(0, 0, 3, 3)])
    q.push((1, 1))
    q.pop()
    q.pop()  # the sweep is now at (1, 1)
    with pytest.raises(ValueError, match="not after"):
        q.push(point)
    q.push((1, 2))  # same x, higher: still ahead of the sweep
    assert q.peek() == as_point(1, 2)


def test_empty_queue():
    q = EventQueue.from_segments([])
    assert len(q) == 0
    with pytest.raises(IndexError):
        q.pop()
    with pytest.raises(IndexError):
        q.peek()


# ---------------------------------------------------------------- random segments
@pytest.mark.parametrize("seed", range(3))
def test_random_segments_on_a_small_grid(seed):
    """Many shared endpoints: each point comes out once, in order, with exactly the segments that start there."""
    segs = np.random.default_rng(seed).integers(0, 6, size=(80, 4))
    events = _drain(EventQueue.from_segments(segs))
    points = [p for p, _ in events]
    assert points == sorted(set(points))  # strictly increasing: in order, no point twice
    expected_points = {as_point(*s[:2]) for s in segs.tolist()} | {as_point(*s[2:]) for s in segs.tolist()}
    assert set(points) == expected_points
    starts = {p: u for p, u in events}
    for row_id, seg in enumerate(segs.tolist()):
        assert row_id in starts[endpoints(seg)[0]]
    assert sorted(i for u in starts.values() for i in u) == list(range(len(segs)))  # each segment starts once
