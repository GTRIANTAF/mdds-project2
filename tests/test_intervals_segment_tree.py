import numpy as np
import pytest

from common.data import clean
from intervals.oracle import max_concurrency, stab_count
from intervals.segment_tree import SegmentTree

# Same hand-written trips as test_intervals_oracle.py
LO = np.array([0, 5, 10, 30, 5, 12])
HI = np.array([10, 15, 20, 40, 15, 12])


def _state(tree):
    return list(tree.cover), list(tree.best), len(tree)


@pytest.mark.parametrize(
    ("t", "expected"), [(-1, 0), (0, 1), (5, 3), (10, 4), (11, 3), (12, 4), (25, 0), (40, 1), (41, 0), (99, 0)]
)
def test_stab_hand_checked(t, expected):
    assert SegmentTree.build(LO, HI).stab_count(t) == expected


@pytest.mark.parametrize(
    ("wlo", "whi", "expected"),
    [
        (0, 40, 4),
        (0, 9, 3),
        (16, 29, 1),
        (21, 29, 0),
        (35, 35, 1),
        (13, 14, 3),
        (-9, -1, 0),
        (-9, 0, 1),  # touches the first pickup
        (41, 99, 0),
        (40, 99, 1),  # touches the last dropoff
        (-99, 99, 4),
    ],
)
def test_max_concurrency_hand_checked(wlo, whi, expected):
    assert SegmentTree.build(LO, HI).max_concurrency(wlo, whi) == expected


def test_back_to_back_trips_share_one_second():
    tree = SegmentTree.build([0, 10, 21], [10, 20, 30])
    assert tree.stab_count(10) == 2  # both ends are closed
    assert tree.max_concurrency(11, 30) == 1  # 20 and 21 are different seconds


def test_canonical_nodes_cover_each_leaf_once():
    size = 16
    for a in range(size):
        for b in range(a + 1, size + 1):
            nodes = SegmentTree._canonical(size + a, size + b)
            leaves = []
            for v in nodes:
                lo = hi = v
                while lo < size:
                    lo, hi = 2 * lo, 2 * hi + 1
                leaves += range(lo - size, hi - size + 1)
            assert sorted(leaves) == list(range(a, b))
            assert len(nodes) <= 2 * 4  # two per level at most


@pytest.mark.parametrize("n", [1, 2, 3, 50, 2_000])
@pytest.mark.parametrize("seed", range(3))
def test_matches_oracle(n, seed, random_intervals):
    lo, hi = random_intervals(n, seed)
    hi[: n // 100] += 900  # a few very long trips
    tree = SegmentTree.build(lo, hi)
    tree.validate()
    assert len(tree) == n
    rng = np.random.default_rng(100 + seed)
    for a, b in np.sort(rng.integers(-50, 2_200, (60, 2)), axis=1).tolist():
        assert tree.stab_count(a) == stab_count(lo, hi, a)
        assert tree.max_concurrency(a, b) == max_concurrency(lo, hi, a, b)


def test_inserts_give_the_same_tree_as_build(random_intervals):
    lo, hi = random_intervals(500, seed=3)
    built = SegmentTree.build(lo, hi)
    grown = SegmentTree.build([], [], universe=(lo, hi))
    for a, b in zip(lo.tolist(), hi.tolist(), strict=True):
        grown.insert(a, b)
    assert _state(grown) == _state(built)


@pytest.mark.parametrize("seed", range(3))
def test_random_mix_of_operations(seed, random_intervals):
    rng = np.random.default_rng(seed)
    pool = list(zip(*(x.tolist() for x in random_intervals(600, seed)), strict=True))
    trips = pool[:200]
    tree = SegmentTree.build(*zip(*trips, strict=True), universe=tuple(zip(*pool, strict=True)))
    for step in range(600):
        new = pool[rng.integers(600)]
        op = rng.integers(3)
        i = int(rng.integers(len(trips)))
        if op == 0:
            tree.insert(*new)
            trips.append(new)
        elif op == 1 and len(trips) > 1:
            tree.delete(*trips.pop(i))
        else:
            tree.update(*trips[i], *new)
            trips[i] = new
        if step % 10 == 0:
            tree.validate()
            lo, hi = zip(*trips, strict=True)
            a, b = sorted(rng.integers(-20, 1_200, 2).tolist())
            assert len(tree) == len(trips)
            assert tree.stab_count(a) == stab_count(lo, hi, a)
            assert tree.max_concurrency(a, b) == max_concurrency(lo, hi, a, b)


def test_impossible_changes_leave_the_tree_alone():
    tree = SegmentTree.build(LO, HI)
    before = _state(tree)
    with pytest.raises(ValueError, match="universe"):
        tree.insert(3, 10)  # no trip starts or ends at 3
    with pytest.raises(ValueError, match="lo <= hi"):
        tree.insert(10, 5)
    with pytest.raises(KeyError):
        tree.delete(21, 29)  # both times have slots (20 + 1 and 30), but no trip covers the gap
    with pytest.raises(ValueError, match="universe"):
        tree.update(0, 10, 3, 10)
    assert _state(tree) == before


def test_empty_tree_and_bad_window():
    tree = SegmentTree.build([], [])
    tree.validate()
    assert tree.stab_count(5) == 0 and tree.max_concurrency(0, 10) == 0
    with pytest.raises(ValueError, match="wlo <= whi"):
        tree.max_concurrency(5, 4)


def test_on_cleaned_rows(raw_rows):
    trips, _ = clean(raw_rows(50))
    lo, hi = trips["pickup_ts"].to_numpy(), trips["dropoff_ts"].to_numpy()
    tree = SegmentTree.build(lo, hi)
    assert tree.stab_count(int(lo[20])) == 11  # trips 10..20, see test_intervals_oracle.py
    assert tree.max_concurrency(int(lo[0]), int(hi[-1])) == 11
