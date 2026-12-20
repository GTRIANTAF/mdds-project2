import numpy as np
import pytest

from common.data import clean
from intervals.oracle import (
    max_concurrency,
    max_concurrency_naive,
    overlap_count,
    overlap_report,
    stab_count,
    stab_report,
)

# Hand-written trips; row id = position.  Times are small ints so each answer is easy to check.
#   0: [0, 10]   1: [5, 15]   2: [10, 20]   3: [30, 40]   4: [5, 15] (duplicate of 1)   5: [12, 12] (one instant)
LO = np.array([0, 5, 10, 30, 5, 12])
HI = np.array([10, 15, 20, 40, 15, 12])


def _random_intervals(n, seed=0, span=1_000, max_len=120):
    """Integer intervals with many ties, like trips sharing a pickup or dropoff second."""
    rng = np.random.default_rng(seed)
    lo = rng.integers(0, span, n)
    return lo, lo + rng.integers(0, max_len, n)


@pytest.mark.parametrize(
    ("qlo", "qhi", "expected"),
    [
        (10, 10, [0, 1, 2, 4]),  # touching at both ends counts: the window and intervals are closed
        (16, 29, [2]),
        (21, 29, []),  # the gap between trip 2 and trip 3
        (40, 50, [3]),  # touches the end of trip 3
        (-5, -1, []),
        (-100, 100, [0, 1, 2, 3, 4, 5]),
        (12, 12, [1, 2, 4, 5]),
    ],
)
def test_overlap_hand_checked(qlo, qhi, expected):
    assert overlap_report(LO, HI, qlo, qhi).tolist() == expected
    assert overlap_count(LO, HI, qlo, qhi) == len(expected)


@pytest.mark.parametrize(
    ("t", "expected"),
    [(0, [0]), (5, [0, 1, 4]), (10, [0, 1, 2, 4]), (12, [1, 2, 4, 5]), (25, []), (40, [3]), (41, [])],
)
def test_stab_hand_checked(t, expected):
    assert stab_report(LO, HI, t).tolist() == expected
    assert stab_count(LO, HI, t) == len(expected)


@pytest.mark.parametrize(
    ("wlo", "whi", "expected"),
    [
        (0, 40, 4),  # at t = 10 and t = 12: four trips at once
        (0, 9, 3),  # trips 0, 1, 4 from t = 5
        (16, 29, 1),  # only trip 2, at t = 16
        (21, 29, 0),
        (35, 35, 1),  # a zero-width window is a stabbing query
        (13, 14, 3),  # starts inside trips: the maximum is at wlo, not at a pickup
    ],
)
def test_max_concurrency_hand_checked(wlo, whi, expected):
    assert max_concurrency(LO, HI, wlo, whi) == expected
    assert max_concurrency_naive(LO, HI, wlo, whi) == expected


@pytest.mark.parametrize("seed", range(5))
def test_max_concurrency_matches_naive(seed):
    lo, hi = _random_intervals(400, seed)
    rng = np.random.default_rng(100 + seed)
    for _ in range(30):
        a, b = sorted(rng.integers(-50, 1_200, 2))
        assert max_concurrency(lo, hi, a, b) == max_concurrency_naive(lo, hi, a, b)


def test_overlap_equals_union_of_stabs():
    """An interval overlaps [qlo, qhi] exactly when it is active at some integer t in the window."""
    lo, hi = _random_intervals(300, seed=7)
    for qlo, qhi in [(0, 0), (100, 160), (500, 900), (990, 1_200)]:
        stabbed = set()
        for t in range(qlo, qhi + 1):
            stabbed.update(stab_report(lo, hi, t).tolist())
        assert overlap_report(lo, hi, qlo, qhi).tolist() == sorted(stabbed)


def test_on_cleaned_rows(raw_rows):
    """The fixture's trip i starts at 08:00 + i min and lasts 600 + i s, so the answers are known."""
    trips, _ = clean(raw_rows(50))
    lo, hi = trips["pickup_ts"].to_numpy(), trips["dropoff_ts"].to_numpy()
    t = lo[20]  # 1200 s after trip 0's pickup: trip 10 (ends at +1210) is still running, trip 9 (+1149) is not
    assert stab_report(lo, hi, t).tolist() == list(range(10, 21))
    assert overlap_count(lo, hi, lo[0], hi[-1]) == 50
    assert max_concurrency(lo, hi, lo[0], hi[-1]) == max_concurrency_naive(lo, hi, lo[0], hi[-1]) == 11


def test_empty_and_invalid_input():
    empty = np.array([], dtype=np.int64)
    assert overlap_count(empty, empty, 0, 10) == 0
    assert stab_report(empty, empty, 5).tolist() == []
    assert max_concurrency(empty, empty, 0, 10) == 0
    with pytest.raises(ValueError):
        stab_count([5], [4], 4)  # lo > hi
    with pytest.raises(ValueError):
        overlap_count([1, 2], [3], 0, 1)  # lengths differ
    with pytest.raises(ValueError):
        max_concurrency(LO, HI, 10, 5)  # empty window
