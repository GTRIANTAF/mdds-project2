import numpy as np
import pytest

from rtree3d.oracle import range_count, range_report
from rtree3d.rtree import RTree3D, contains, intersects, mbr, point_box, union, volume


def _points(n, seed=0, ties=False):
    """lon/lat/time spread like Manhattan taxi pickups; ties=True snaps to a coarse grid."""
    rng = np.random.default_rng(seed)
    pts = np.column_stack([rng.normal(-73.98, 0.03, n), rng.normal(40.75, 0.03, n), rng.uniform(1.45e9, 1.4657e9, n)])
    if ties:  # many exact duplicates and shared coordinates, like the real data
        pts = np.column_stack([np.round(pts[:, 0], 2), np.round(pts[:, 1], 2), np.round(pts[:, 2], -6)])
    return pts


def _build(points, M=8):
    tree = RTree3D(max_entries=M)
    for i, p in enumerate(points):
        tree.insert(p, i)
    return tree


def _random_boxes(points, q, seed=1):
    rng = np.random.default_rng(seed)
    lo_all, hi_all = points.min(axis=0), points.max(axis=0)
    for _ in range(q):
        a, b = rng.uniform(lo_all, hi_all), rng.uniform(lo_all, hi_all)
        yield np.minimum(a, b), np.maximum(a, b)


def test_box_helpers():
    a = (0, 0, 0, 1, 1, 1)
    b = (2, 0, 0, 3, 2, 1)
    assert union(a, b) == (0, 0, 0, 3, 2, 1)
    assert volume(union(a, b)) == 6
    assert mbr([a, b, point_box((5, 5, 5))]) == (0, 0, 0, 5, 5, 5)
    assert not intersects(a, b)
    assert intersects(a, (1, 1, 1, 2, 2, 2))  # touching counts: boxes are closed
    assert contains((0, 0, 0, 3, 3, 3), b) and not contains(a, b)


def test_empty_tree():
    tree = RTree3D()
    assert len(tree) == 0
    assert tree.range_count((-180, -90, 0), (180, 90, 2e9)) == 0
    tree.validate()


@pytest.mark.parametrize("M", [4, 8, 32])
@pytest.mark.parametrize("ties", [False, True])
def test_queries_match_oracle(M, ties):
    pts = _points(3000, seed=M, ties=ties)
    tree = _build(pts, M)
    tree.validate()
    assert len(tree) == 3000
    for lo, hi in _random_boxes(pts, 60):
        assert tree.range_count(lo, hi) == range_count(pts, lo, hi)
        assert sorted(tree.range_report(lo, hi)) == range_report(pts, lo, hi).tolist()


def test_whole_space_and_exact_point():
    pts = _points(500, ties=True)
    tree = _build(pts, M=4)
    assert tree.range_count(pts.min(axis=0), pts.max(axis=0)) == 500
    p = pts[17]  # a degenerate box finds every trip at exactly that point
    assert sorted(tree.range_report(p, p)) == range_report(pts, p, p).tolist()


def test_invariants_hold_after_every_insert():
    pts = _points(400, seed=3, ties=True)
    tree = RTree3D(max_entries=4)
    for i, p in enumerate(pts):
        tree.insert(p, i)
        tree.validate()
    assert tree.height >= 4  # 400 points with M=4 need several levels


def test_split_respects_min_fill():
    tree = RTree3D(max_entries=6)  # m = 2
    for i, p in enumerate(_points(7, seed=5)):  # the 7th insert splits the root leaf
        tree.insert(p, i)
    assert tree.height == 2
    assert sorted(len(c.boxes) for c in tree.root.children) >= [2, 2]
    tree.validate()


def test_bad_capacity_rejected():
    with pytest.raises(ValueError):
        RTree3D(max_entries=3)
    with pytest.raises(ValueError):
        RTree3D(max_entries=8, min_entries=5)
