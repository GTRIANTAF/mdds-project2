import math

import numpy as np
import pytest

from rtree3d.oracle import range_report
from rtree3d.rtree import RTree3D, _str_groups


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


def _boxes(points, q, seed=1):
    rng = np.random.default_rng(seed)
    lo_all, hi_all = points.min(axis=0), points.max(axis=0)
    for _ in range(q):
        a, b = rng.uniform(lo_all, hi_all), rng.uniform(lo_all, hi_all)
        yield np.minimum(a, b), np.maximum(a, b)


def _assert_matches(tree, trips: dict, q=20, seed=1):
    """The tree answers like the linear scan over ``trips`` = {row_id: point}."""
    ids = np.array(sorted(trips), dtype=np.int64)
    pts = np.array([trips[i] for i in ids]).reshape(-1, 3)
    everything = (np.full(3, -np.inf), np.full(3, np.inf))
    for lo, hi in [everything, *(_boxes(pts, q, seed) if len(pts) else [])]:
        expected = ids[range_report(pts, lo, hi)].tolist()
        assert sorted(tree.range_report(lo, hi)) == expected
        assert tree.range_count(lo, hi) == len(expected)


def _all_entries(tree):
    return sorted(tree.range_report((-np.inf,) * 3, (np.inf,) * 3))


# ---------------------------------------------------------------- delete
@pytest.mark.parametrize("ties", [False, True])
def test_delete_half_keeps_invariants_and_answers(ties):
    pts = _points(600, seed=2, ties=ties)
    tree = _build(pts, M=4)  # small nodes: many underflows, orphans at every level
    trips = dict(enumerate(pts.tolist()))
    for i in np.random.default_rng(0).permutation(600)[:300].tolist():
        tree.delete(trips.pop(i), i)
        tree.validate()
    assert len(tree) == 300
    _assert_matches(tree, trips, q=40)


def test_delete_everything_leaves_an_empty_leaf_root():
    pts = _points(500, seed=4, ties=True)
    tree = _build(pts, M=5)
    for i in np.random.default_rng(1).permutation(500).tolist():
        tree.delete(pts[i], i)
        tree.validate()
    assert len(tree) == 0 and tree.height == 1 and tree.root.leaf and tree.root.boxes == []
    tree.insert(pts[0], 0)  # still usable
    assert tree.range_report(pts[0], pts[0]) == [0]


def test_tree_gets_lower_when_it_shrinks():
    pts = _points(400, seed=5)
    tree = _build(pts, M=4)
    tall = tree.height
    for i in range(390):
        tree.delete(pts[i], i)
    tree.validate()
    assert tree.height < tall


def test_delete_picks_the_exact_duplicate():
    p = (-73.98, 40.75, 1.46e9)
    tree = RTree3D(max_entries=4)
    for i in range(20):
        tree.insert(p, i)
    tree.delete(p, 7)
    tree.validate()
    assert sorted(tree.range_report(p, p)) == [i for i in range(20) if i != 7]


@pytest.mark.parametrize(
    "missing",
    [
        ("same point, unknown row id", None, 999),
        ("known row id, wrong point", (-70.0, 40.0, 1.46e9), 3),
    ],
)
def test_delete_missing_changes_nothing(missing):
    _, point, row_id = missing
    pts = _points(200, seed=6)
    tree = _build(pts, M=4)
    before = (_all_entries(tree), tree.height, len(tree))
    with pytest.raises(KeyError):
        tree.delete(pts[3] if point is None else point, row_id)
    assert (_all_entries(tree), tree.height, len(tree)) == before
    tree.validate()


def test_delete_from_empty_tree():
    with pytest.raises(KeyError):
        RTree3D().delete((0, 0, 0), 0)


# ---------------------------------------------------------------- update
def test_update_moves_a_trip():
    pts = _points(300, seed=7)
    tree = _build(pts, M=6)
    new = (-73.5, 41.0, 1.47e9)  # outside every other trip
    tree.update(pts[10], 10, new)
    tree.validate()
    assert len(tree) == 300
    assert tree.range_report(new, new) == [10]
    assert 10 not in tree.range_report(pts[10], pts[10])


def test_update_of_missing_trip_changes_nothing():
    pts = _points(100, seed=8)
    tree = _build(pts, M=4)
    before = _all_entries(tree)
    with pytest.raises(KeyError):
        tree.update(pts[5], 6, (0, 0, 0))  # trip 6 is not at trip 5's point
    assert _all_entries(tree) == before and len(tree) == 100


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("start", ["insert", "str"])
def test_random_mix_of_operations(seed, start):
    """Insert, delete and update in random order; invariants and answers checked all along."""
    rng = np.random.default_rng(seed)
    pool = _points(1_500, seed=seed, ties=seed == 1)
    trips = {i: pool[i].tolist() for i in range(300)}
    pts = np.array([trips[i] for i in range(300)])
    tree = _build(pts, M=5) if start == "insert" else RTree3D.bulk_load(pts, max_entries=5)
    next_id = 300
    for step in range(900):
        op = rng.integers(3)
        if op == 0 or len(trips) < 2:
            p = pool[next_id % len(pool)].tolist()
            tree.insert(p, next_id)
            trips[next_id] = p
            next_id += 1
        else:
            i = int(rng.choice(list(trips)))
            if op == 1:
                tree.delete(trips.pop(i), i)
            else:
                p = pool[rng.integers(len(pool))].tolist()
                tree.update(trips[i], i, p)
                trips[i] = p
        if step % 25 == 0:
            tree.validate()
            _assert_matches(tree, trips, q=5, seed=step)
    tree.validate()
    _assert_matches(tree, trips, q=30)


# ---------------------------------------------------------------- STR bulk load
@pytest.mark.parametrize("M", [4, 8, 32])
@pytest.mark.parametrize("n", [0, 1, 3, 4, 5, 9, 31, 32, 33, 100, 1_000, 3_001])
def test_bulk_load_is_valid_and_packed(M, n):
    pts = _points(n, seed=n)
    tree = RTree3D.bulk_load(pts, max_entries=M)
    tree.validate()
    assert len(tree) == n
    if n > 1:
        leaves = []
        stack = [tree.root]
        while stack:
            node = stack.pop()
            if node.leaf:
                leaves.append(node)
            else:
                stack.extend(node.children)
        assert len(leaves) == math.ceil(n / M)  # every leaf full except at most two at the end
        assert tree.height == max(1, math.ceil(math.log(n) / math.log(M) - 1e-9))


@pytest.mark.parametrize("M", [4, 8, 32])
@pytest.mark.parametrize("ties", [False, True])
def test_bulk_load_matches_oracle(M, ties):
    pts = _points(3_000, seed=M, ties=ties)
    tree = RTree3D.bulk_load(pts, max_entries=M)
    _assert_matches(tree, dict(enumerate(pts.tolist())), q=60)


def test_bulk_load_custom_row_ids_and_then_changes():
    pts = _points(500, seed=9)
    ids = list(range(1000, 1500))
    tree = RTree3D.bulk_load(pts, row_ids=ids, max_entries=8)
    trips = dict(zip(ids, pts.tolist(), strict=True))
    _assert_matches(tree, trips)
    for k in range(0, 500, 3):  # STR leaves are full: the first inserts split at once
        tree.insert(pts[k], 5000 + k)
        trips[5000 + k] = pts[k].tolist()
    for k in range(1, 500, 4):
        tree.delete(trips.pop(1000 + k), 1000 + k)
    tree.validate()
    _assert_matches(tree, trips, q=40)


def test_str_groups_tail_is_never_too_small():
    rng = np.random.default_rng(0)
    for k in range(1, 300):
        # (packing size, m, M): full packing, and partly filled nodes
        for cap, m, M in [(4, 2, 4), (8, 3, 8), (10, 4, 10), (32, 12, 32), (12, 12, 32), (22, 12, 32), (5, 3, 8)]:
            groups = _str_groups(rng.random((k, 3)), cap, m, M)
            assert sorted(i for g in groups for i in g) == list(range(k))
            assert all(len(g) <= M for g in groups)
            if len(groups) > 1:
                assert all(len(g) >= m for g in groups)


@pytest.mark.parametrize("fill", [0.4, 0.7, 0.9])
def test_bulk_load_with_room_to_grow(fill):
    pts = _points(2_000, seed=10, ties=True)
    tree = RTree3D.bulk_load(pts, max_entries=16, fill=fill)
    tree.validate()
    trips = dict(enumerate(pts.tolist()))
    _assert_matches(tree, trips, q=30)
    full = RTree3D.bulk_load(pts, max_entries=16)
    assert tree.height >= full.height
    extra = _points(300, seed=11)
    for k, p in enumerate(extra.tolist()):
        tree.insert(p, 10_000 + k)
        trips[10_000 + k] = p
    tree.validate()
    _assert_matches(tree, trips, q=30)
    with pytest.raises(ValueError, match="fill"):
        RTree3D.bulk_load(pts, fill=0)


def test_bulk_load_bad_input():
    with pytest.raises(ValueError, match="shape"):
        RTree3D.bulk_load(np.zeros((5, 2)))
    with pytest.raises(ValueError, match="one id per point"):
        RTree3D.bulk_load(np.zeros((5, 3)), row_ids=[1, 2])
