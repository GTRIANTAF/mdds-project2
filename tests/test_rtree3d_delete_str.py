import math

import numpy as np
import pytest

from rtree3d.oracle import range_report
from rtree3d.rtree import RTree3D, _str_groups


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
def test_delete_half_keeps_invariants_and_answers(ties, trip_points, insert_built):
    pts = trip_points(600, seed=2, ties=ties)
    tree = insert_built(pts, M=4)  # small nodes: many underflows, orphans at every level
    trips = dict(enumerate(pts.tolist()))
    for i in np.random.default_rng(0).permutation(600)[:300].tolist():
        tree.delete(trips.pop(i), i)
        tree.validate()
    assert len(tree) == 300
    _assert_matches(tree, trips, q=40)


def test_delete_everything_leaves_an_empty_leaf_root(trip_points, insert_built):
    pts = trip_points(500, seed=4, ties=True)
    tree = insert_built(pts, M=5)
    for i in np.random.default_rng(1).permutation(500).tolist():
        tree.delete(pts[i], i)
        tree.validate()
    assert len(tree) == 0 and tree.height == 1 and tree.root.leaf and tree.root.boxes == []
    tree.insert(pts[0], 0)  # still usable
    assert tree.range_report(pts[0], pts[0]) == [0]


def test_tree_gets_lower_when_it_shrinks(trip_points, insert_built):
    pts = trip_points(400, seed=5)
    tree = insert_built(pts, M=4)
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
def test_delete_missing_changes_nothing(missing, trip_points, insert_built):
    _, point, row_id = missing
    pts = trip_points(200, seed=6)
    tree = insert_built(pts, M=4)
    before = (_all_entries(tree), tree.height, len(tree))
    with pytest.raises(KeyError):
        tree.delete(pts[3] if point is None else point, row_id)
    assert (_all_entries(tree), tree.height, len(tree)) == before
    tree.validate()


def test_delete_from_empty_tree():
    with pytest.raises(KeyError):
        RTree3D().delete((0, 0, 0), 0)


# ---------------------------------------------------------------- update
def test_update_moves_a_trip(trip_points, insert_built):
    pts = trip_points(300, seed=7)
    tree = insert_built(pts, M=6)
    new = (-73.5, 41.0, 1.47e9)  # outside every other trip
    tree.update(pts[10], 10, new)
    tree.validate()
    assert len(tree) == 300
    assert tree.range_report(new, new) == [10]
    assert 10 not in tree.range_report(pts[10], pts[10])


def test_update_of_missing_trip_changes_nothing(trip_points, insert_built):
    pts = trip_points(100, seed=8)
    tree = insert_built(pts, M=4)
    before = _all_entries(tree)
    with pytest.raises(KeyError):
        tree.update(pts[5], 6, (0, 0, 0))  # trip 6 is not at trip 5's point
    assert _all_entries(tree) == before and len(tree) == 100


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("start", ["insert", "str"])
def test_random_mix_of_operations(seed, start, trip_points, insert_built):
    """Insert, delete and update in random order; invariants and answers checked all along."""
    rng = np.random.default_rng(seed)
    pool = trip_points(1_500, seed=seed, ties=seed == 1)
    trips = {i: pool[i].tolist() for i in range(300)}
    pts = np.array([trips[i] for i in range(300)])
    tree = insert_built(pts, M=5) if start == "insert" else RTree3D.bulk_load(pts, max_entries=5)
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
def test_bulk_load_is_valid_and_packed(M, n, trip_points):
    pts = trip_points(n, seed=n)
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
def test_bulk_load_matches_oracle(M, ties, trip_points):
    pts = trip_points(3_000, seed=M, ties=ties)
    tree = RTree3D.bulk_load(pts, max_entries=M)
    _assert_matches(tree, dict(enumerate(pts.tolist())), q=60)


def test_bulk_load_custom_row_ids_and_then_changes(trip_points):
    pts = trip_points(500, seed=9)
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
def test_bulk_load_with_room_to_grow(fill, trip_points):
    pts = trip_points(2_000, seed=10, ties=True)
    tree = RTree3D.bulk_load(pts, max_entries=16, fill=fill)
    tree.validate()
    trips = dict(enumerate(pts.tolist()))
    _assert_matches(tree, trips, q=30)
    full = RTree3D.bulk_load(pts, max_entries=16)
    assert tree.height >= full.height
    extra = trip_points(300, seed=11)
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


# ---------------------------------------------------------------- bad points and repeated row ids
@pytest.mark.parametrize(
    "bad", [(-73.5, 41.0), (-73.5, 41.0, 1.47e9, 0.0), (np.nan, 41.0, 1.47e9), (-73.5, np.inf, 1.47e9)]
)
def test_update_to_a_bad_point_changes_nothing(bad, trip_points, insert_built):
    pts = trip_points(200, seed=12)
    tree = insert_built(pts, M=4)
    before = (_all_entries(tree), tree.height, len(tree))
    with pytest.raises(ValueError, match="3 finite coordinates"):
        tree.update(pts[10], 10, bad)
    assert (_all_entries(tree), tree.height, len(tree)) == before
    assert tree.range_report(pts[10], pts[10]) == [10]  # the trip is still where it was
    tree.validate()


@pytest.mark.parametrize("bad", [(1.0, 2.0), (np.nan, 0.0, 0.0), (0.0, 0.0, -np.inf)])
def test_insert_rejects_a_bad_point(bad):
    tree = RTree3D(max_entries=4)
    tree.insert((0.0, 0.0, 0.0), 0)
    with pytest.raises(ValueError, match="3 finite coordinates"):
        tree.insert(bad, 1)
    assert len(tree) == 1 and tree.row_ids == {0}
    tree.validate()


@pytest.mark.parametrize("start", ["insert", "str"])
def test_a_row_id_can_be_in_the_tree_only_once(start, trip_points, insert_built):
    pts = trip_points(300, seed=13)
    tree = insert_built(pts, M=5) if start == "insert" else RTree3D.bulk_load(pts, max_entries=5)
    before = (_all_entries(tree), len(tree))
    with pytest.raises(ValueError, match="already in the tree"):
        tree.insert((-73.5, 41.0, 1.47e9), 42)  # a different point does not make it a new trip
    with pytest.raises(ValueError, match="already in the tree"):
        tree.insert(pts[42], np.int64(42))  # numpy ids are the same ids
    assert (_all_entries(tree), len(tree)) == before
    tree.delete(pts[42], 42)  # once it is gone, the id is free again
    tree.insert((-73.5, 41.0, 1.47e9), 42)
    tree.validate()
    assert tree.range_report((-73.5, 41.0, 1.47e9), (-73.5, 41.0, 1.47e9)) == [42]


def test_bulk_load_rejects_repeated_ids_and_bad_coordinates():
    pts = np.zeros((4, 3))
    with pytest.raises(ValueError, match="unique"):
        RTree3D.bulk_load(pts, row_ids=[1, 2, 2, 3])
    with pytest.raises(ValueError, match="one id per point"):
        RTree3D.bulk_load(pts, row_ids=[[1, 2], [3, 4]])
    for bad in (np.nan, np.inf):
        p = pts.copy()
        p[2, 1] = bad
        with pytest.raises(ValueError, match="finite"):
            RTree3D.bulk_load(p)


def test_bulk_load_stores_python_ints(trip_points):
    pts = trip_points(100, seed=14)
    tree = RTree3D.bulk_load(pts, row_ids=np.arange(500, 600, dtype=np.int32), max_entries=8)
    ids = tree.range_report((-np.inf,) * 3, (np.inf,) * 3)
    assert sorted(ids) == list(range(500, 600))
    assert all(type(i) is int for i in ids)
    tree.validate()


def test_validate_catches_row_ids_out_of_step(trip_points, insert_built):
    tree = insert_built(trip_points(50, seed=15), M=4)
    tree.row_ids.add(999)
    with pytest.raises(AssertionError, match="row_ids"):
        tree.validate()
