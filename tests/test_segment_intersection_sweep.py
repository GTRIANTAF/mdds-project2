import gc

import numpy as np
import pytest
from test_segment_intersection_oracle import CASES

from common.data import clean
from segment_intersection import oracle
from segment_intersection.sweep import count_intersections, intersecting_pairs


def _check(segs):
    """The sweep returns exactly the oracle's pairs, and counts them right."""
    expected = oracle.intersecting_pairs(segs)
    assert intersecting_pairs(segs) == expected
    assert count_intersections(segs) == len(expected)
    return expected


# ---------------------------------------------------------------- every hand-drawn pair of the oracle tests
@pytest.mark.parametrize(("s", "t", "kind"), [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_hand_drawn_pairs(s, t, kind):
    assert intersecting_pairs([s, t]) == ([] if kind == oracle.NONE else [(0, 1)])
    assert intersecting_pairs([t, s]) == ([] if kind == oracle.NONE else [(0, 1)])


# ---------------------------------------------------------------- one picture per degenerate case
PICTURES = {
    "X crossing": [(0, 0, 4, 4), (0, 4, 4, 0)],
    "three segments through one point": [(0, 0, 4, 4), (0, 2, 4, 2), (0, 4, 4, 0)],
    "five lines through one point": [(-2, -2, 2, 2), (-2, 2, 2, -2), (-2, 0, 2, 0), (0, -2, 0, 2), (-2, -1, 2, 1)],
    "star of shared endpoints": [(0, 0, 3, 1), (0, 0, 3, -1), (0, 0, -2, 5), (0, 0, 0, -4), (4, 4, 0, 0)],
    "vertical crossed twice": [(2, 0, 2, 6), (0, 1, 4, 3), (0, 5, 4, 4), (0, 7, 4, 7)],
    "vertical, collinear verticals": [(2, 0, 2, 4), (2, 3, 2, 8), (2, 8, 2, 9), (2, 10, 2, 12), (0, 6, 4, 6)],
    "collinear overlap crossed": [(0, 0, 4, 0), (2, 0, 6, 0), (0, 3, 6, -3)],
    "identical trips": [(1, 1, 5, 3), (5, 3, 1, 1), (1, 1, 5, 3), (0, 3, 6, 0)],
    "chain of collinear pieces": [(0, 0, 2, 2), (2, 2, 4, 4), (1, 1, 3, 3), (4, 4, 6, 6), (5, 5, 5, 5)],
    "T-junctions": [(0, 0, 6, 0), (3, 0, 3, 4), (1, -2, 1, 0), (5, 0, 7, 3)],
    "zero-length points": [(0, 0, 4, 4), (2, 2, 2, 2), (2, 2, 2, 2), (4, 4, 4, 4), (9, 9, 9, 9), (0, 4, 4, 0)],
    "segment ends where two others cross": [(0, 0, 4, 4), (0, 4, 4, 0), (2, 2, 5, 0)],
    "crossing at an endpoint later in the sweep": [(0, 0, 10, 10), (0, 10, 6, 4), (6, 4, 8, 0)],
    "grid of horizontals and verticals": [(0, y, 6, y) for y in range(0, 7, 2)]
    + [(x, 0, x, 6) for x in range(1, 7, 2)],
    "nested crossings": [(0, 0, 10, 1), (0, 1, 10, 0), (1, -1, 9, 2), (1, 2, 9, -1), (2, 5, 3, -5)],
}


@pytest.mark.parametrize("segs", PICTURES.values(), ids=PICTURES.keys())
def test_pictures(segs):
    _check(segs)


def test_pictures_counted_by_hand():
    assert intersecting_pairs(PICTURES["three segments through one point"]) == [(0, 1), (0, 2), (1, 2)]
    assert len(intersecting_pairs(PICTURES["five lines through one point"])) == 10
    assert intersecting_pairs(PICTURES["collinear overlap crossed"]) == [(0, 1), (0, 2), (1, 2)]
    assert len(intersecting_pairs(PICTURES["grid of horizontals and verticals"])) == 4 * 3


def test_fewer_than_two_segments():
    assert intersecting_pairs([]) == [] and count_intersections([]) == 0
    assert intersecting_pairs([(0, 0, 3, 3)]) == []


# ---------------------------------------------------------------- random segments: the main check
@pytest.mark.parametrize("seed", range(30))
def test_random_on_a_tiny_grid(seed):
    """Endpoints on a 6 x 6 grid: full of shared endpoints, collinear overlaps, verticals, points and 3+ meetings."""
    segs = np.random.default_rng(seed).integers(0, 6, size=(50, 4))
    _check(segs)


@pytest.mark.parametrize("seed", range(5))
def test_random_on_a_larger_grid(seed):
    segs = np.random.default_rng(100 + seed).integers(0, 1000, size=(200, 4))
    assert len(_check(segs)) > 0


def test_random_short_vertical_and_horizontal_segments():
    rng = np.random.default_rng(7)
    x, y = rng.integers(0, 20, 150), rng.integers(0, 20, 150)
    length = rng.integers(0, 6, 150)
    vertical = rng.random(150) < 0.5
    segs = np.column_stack([x, y, np.where(vertical, x, x + length), np.where(vertical, y + length, y)])
    _check(segs)


def test_real_scale_coordinates():
    """Millimetre coordinates near NYC, with segments crossing almost at the same point."""
    rng = np.random.default_rng(3)
    base = np.array([583_000_000, 4_507_000_000, 583_000_000, 4_507_000_000])
    segs = base + rng.integers(0, 20_000_000, size=(150, 4))
    _check(segs)


def test_cleaned_trips(raw_rows):
    trips, _ = clean(raw_rows(60))
    assert len(_check(oracle.segments_from_trips(trips))) > 0


def test_sweep_leaves_no_reference_cycles():
    # the benchmark times with the garbage collector off: one cycle per event filled the memory at 20k trips
    segs = np.random.default_rng(0).integers(0, 1_000, size=(60, 4))
    count_intersections(segs[:2])
    gc.collect()
    gc.freeze()  # ignore what other tests left behind
    gc.disable()
    try:
        k = count_intersections(segs)
        left = gc.collect()
    finally:
        gc.enable()
        gc.unfreeze()
    assert k > 200
    assert left < 50
