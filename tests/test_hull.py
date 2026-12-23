import numpy as np
import pytest

from common.data import clean
from hull.monotone_chain import COLUMNS, convex_hull, cross
from hull.oracle import contains_all, hull_vertices_naive


def _coords(points, ids):
    return [tuple(p) for p in np.asarray(points)[ids].tolist()]


def _check(points):
    """Same vertices as the brute force, no vertex twice, strictly convex, smallest row id of each corner."""
    points = np.asarray(points)
    ids = convex_hull(points)
    hull = _coords(points, ids)
    assert len(set(hull)) == len(hull)
    assert set(hull) == hull_vertices_naive(points)
    for i, p in zip(ids, hull, strict=True):
        assert i == np.flatnonzero((points == p).all(axis=1))[0]
    if len(hull) >= 3:
        for i in range(len(hull)):
            assert cross(hull[i - 2], hull[i - 1], hull[i]) > 0  # counter-clockwise, no collinear triple
        assert contains_all(hull, points)


def test_square_with_inner_edge_and_duplicate_points():
    pts = [[2, 2], [0, 0], [4, 0], [4, 4], [0, 4], [2, 0], [4, 2], [0, 0]]
    assert convex_hull(pts) == [1, 2, 3, 4]  # ccw from the lowest left corner; row 7 repeats row 1
    _check(pts)


@pytest.mark.parametrize(
    ("points", "expected"),
    [
        (np.empty((0, 2), dtype=int), []),
        ([[3, 1]], [0]),
        ([[3, 1]] * 4, [0]),
        ([[5, 1], [2, 1]], [1, 0]),
        ([[3, 1], [1, 1], [9, 1], [4, 1]], [1, 2]),  # every trip has one passenger
        ([[7, 3], [7, 1], [7, 2]], [1, 0]),  # vertical line
        ([[2, 2], [1, 1], [3, 3]], [1, 2]),  # diagonal line
    ],
)
def test_degenerate_inputs(points, expected):
    assert convex_hull(points) == expected


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize(("n", "x_max", "y_max"), [(6, 3, 3), (30, 8, 8), (40, 1_000, 6), (40, 1_000, 1_000)])
def test_matches_brute_force(n, x_max, y_max, seed):
    rng = np.random.default_rng(seed)
    _check(np.column_stack([rng.integers(0, x_max, n), rng.integers(1, y_max, n)]))


def test_all_points_on_a_convex_curve_are_vertices():
    x = np.random.default_rng(0).permutation(np.arange(-20, 21))
    ids = convex_hull(np.column_stack([x, x * x]))
    assert sorted(ids) == list(range(41))


def test_large_coordinates_are_exact():
    big = 3_000_000_000  # products overflow int64
    pts = [[0, 0], [big, big - 1], [2 * big, 2 * big], [big, big + 1]]
    assert convex_hull(pts) == [0, 1, 2, 3]


def test_vertices_do_not_depend_on_row_order():
    rng = np.random.default_rng(4)
    pts = np.column_stack([rng.integers(1, 5_000, 500), rng.integers(1, 7, 500)])
    shuffled = pts[rng.permutation(500)]
    assert _coords(pts, convex_hull(pts)) == _coords(shuffled, convex_hull(shuffled))


def test_on_cleaned_rows(raw_rows):
    """Fixture: trip i lasts 600 + i s and has 1 + i % 6 passengers."""
    trips, _ = clean(raw_rows(60))
    ids = convex_hull(trips[COLUMNS].to_numpy())
    assert ids == [0, 54, 59, 5]  # first and last trips with 1 and with 6 passengers


def test_bad_input():
    with pytest.raises(ValueError, match="shape"):
        convex_hull([[1, 2, 3]])
    with pytest.raises(ValueError, match="integers"):
        convex_hull([[1.5, 2.0]])
