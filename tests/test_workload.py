import numpy as np
import pytest

from common.synthetic import DISTRIBUTIONS, skyline_points
from common.workload import boxes_for_selectivity, random_ids, sample_values, windows
from rtree3d.oracle import range_count


@pytest.fixture
def points():
    rng = np.random.default_rng(0)
    # continuous values, so no two points tie on a box boundary
    return np.column_stack([rng.normal(-73.98, 0.03, 5000), rng.normal(40.75, 0.03, 5000), rng.uniform(0, 1.5e7, 5000)])


@pytest.mark.parametrize("selectivity", [0.0002, 0.001, 0.01, 0.1])
def test_each_box_holds_exactly_the_requested_share(points, selectivity):
    k = max(1, round(selectivity * len(points)))
    boxes = boxes_for_selectivity(points, selectivity, q=25)
    assert len(boxes) == 25
    assert [range_count(points, lo, hi) for lo, hi in boxes] == [k] * 25


def test_boxes_are_seeded_and_follow_scale(points):
    assert boxes_for_selectivity(points, 0.01, q=5) == boxes_for_selectivity(points, 0.01, q=5)
    assert boxes_for_selectivity(points, 0.01, q=5, seed=1) != boxes_for_selectivity(points, 0.01, q=5)
    lo, hi = boxes_for_selectivity(points, 0.01, q=1, scale=(0.01, 0.01, 3600))[0]
    width = np.subtract(hi, lo)
    assert width[2] / width[0] == pytest.approx(3600 / 0.01)
    assert all(isinstance(v, float) for v in lo + hi)


def test_one_dimensional_and_invalid_input():
    ts = np.arange(1000, dtype=float)
    lo, hi = boxes_for_selectivity(ts, 0.05, q=1)[0]
    assert hi[0] - lo[0] == pytest.approx(50, abs=2)
    with pytest.raises(ValueError):
        boxes_for_selectivity(ts, 0)


def test_values_windows_and_ids():
    ts = np.arange(100) * 10
    vals = sample_values(ts, q=20)
    assert set(vals) <= set(ts.tolist()) and len(vals) == 20
    assert all(hi - lo == 60 for lo, hi in windows(ts, 60, q=5))
    ids = random_ids(1000, 100)
    assert len(set(ids.tolist())) == 100 and ids.max() < 1000
    with pytest.raises(ValueError):
        random_ids(5, 6)


def _skyline_size(pts):  # brute force, smaller is better on both axes
    dominated = (
        (pts[None, :, :] <= pts[:, None, :]).all(axis=2) & (pts[None, :, :] < pts[:, None, :]).any(axis=2)
    ).any(axis=1)
    return int((~dominated).sum())


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_synthetic_points_shape_and_range(distribution):
    pts = skyline_points(500, 3, distribution)
    assert pts.shape == (500, 3)
    assert pts.min() >= 0 and pts.max() <= 1
    np.testing.assert_array_equal(pts, skyline_points(500, 3, distribution))


def test_anticorrelated_has_the_largest_skyline():
    # independent and correlated skylines are both about log n; anti-correlated is far larger
    sizes = {d: _skyline_size(skyline_points(800, 2, d)) for d in DISTRIBUTIONS}
    assert sizes["anticorrelated"] > 2 * max(sizes["independent"], sizes["correlated"])
