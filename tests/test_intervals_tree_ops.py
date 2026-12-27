import math

import numpy as np
import pytest

from intervals.interval_tree import IntervalTree
from intervals.oracle import overlap_report, stab_report

# Same hand-written trips as test_intervals_oracle.py; row id = position
LO = [0, 5, 10, 30, 5, 12]
HI = [10, 15, 20, 40, 15, 12]


def _insert_all(lo, hi):
    tree = IntervalTree()
    for i, (a, b) in enumerate(zip(lo, hi, strict=True)):
        tree.insert(a, b, i)
    return tree


def _assert_matches(tree, trips: dict, windows):
    """The tree answers like the linear scan over ``trips`` = {row_id: (lo, hi)}."""
    ids = np.array(sorted(trips), dtype=np.int64)
    lo = np.array([trips[i][0] for i in ids], dtype=np.int64)
    hi = np.array([trips[i][1] for i in ids], dtype=np.int64)
    for a, b in windows:
        expected = ids[overlap_report(lo, hi, a, b)].tolist()
        assert sorted(tree.overlap_report(a, b)) == expected
        assert tree.overlap_count(a, b) == len(expected)


# ---------------------------------------------------------------- overlap
@pytest.mark.parametrize(
    ("qlo", "qhi", "expected"),
    [
        (10, 10, [0, 1, 2, 4]),  # touching counts
        (16, 29, [2]),
        (21, 29, []),
        (40, 50, [3]),
        (-5, -1, []),
        (41, 99, []),
        (-100, 100, [0, 1, 2, 3, 4, 5]),
    ],
)
def test_overlap_hand_checked(qlo, qhi, expected):
    for tree in (IntervalTree.build(LO, HI), _insert_all(LO, HI)):
        assert sorted(tree.overlap_report(qlo, qhi)) == expected
        assert tree.overlap_count(qlo, qhi) == len(expected)


@pytest.mark.parametrize("seed", range(4))
def test_overlap_and_stab_match_oracle(seed, random_intervals):
    lo, hi = random_intervals(2_000, seed)
    hi[:20] += 900  # a few very long trips, like the real duration outliers
    tree = IntervalTree.build(lo, hi)
    rng = np.random.default_rng(100 + seed)
    for a, b in np.sort(rng.integers(-50, 2_200, (100, 2)), axis=1).tolist():
        assert sorted(tree.overlap_report(a, b)) == overlap_report(lo, hi, a, b).tolist()
        assert sorted(tree.overlap_report(a, a)) == stab_report(lo, hi, a).tolist()


def test_query_on_empty_tree_and_bad_window():
    assert IntervalTree().overlap_report(0, 10) == []
    assert IntervalTree().overlap_count(0, 10) == 0
    with pytest.raises(ValueError, match="qlo <= qhi"):
        IntervalTree.build(LO, HI).overlap_report(5, 4)


# ---------------------------------------------------------------- insert
@pytest.mark.parametrize("order", ["sorted", "reversed", "random"])
def test_insert_stays_balanced(order):
    n = 1_000
    lo = {"sorted": range(n), "reversed": range(n, 0, -1), "random": np.random.default_rng(0).permutation(n)}[order]
    tree = IntervalTree()
    for i, a in enumerate(lo):
        tree.insert(a, a + 5, i)
        if i % 50 == 0:
            tree.validate()
    tree.validate()
    assert len(tree) == n
    assert tree.height <= 1.4405 * math.log2(n + 2)


def test_insert_gives_same_trips_as_build(random_intervals):
    lo, hi = random_intervals(1_500, seed=2, span=60)  # many equal pickups
    tree = _insert_all(lo, hi)
    tree.validate()
    assert tree.items() == IntervalTree.build(lo, hi).items()


def test_bad_insert_changes_nothing():
    tree = IntervalTree.build(LO, HI)
    before = tree.items()
    for lo, hi in [(5, 15), (5, 99), (7, 15)]:  # same trip, other dropoff, other pickup
        with pytest.raises(ValueError, match="already"):
            tree.insert(lo, hi, 1)
    with pytest.raises(ValueError, match="lo <= hi"):
        tree.insert(5, 4, 50)
    assert tree.items() == before
    tree.validate()


# ---------------------------------------------------------------- delete, update
def test_delete_picks_the_exact_duplicate():
    tree = IntervalTree.build([10] * 5, [20] * 5)
    tree.delete(10, 20, 3)
    tree.validate()
    assert sorted(tree.overlap_report(10, 10)) == [0, 1, 2, 4]


def test_delete_everything(random_intervals):
    lo, hi = random_intervals(600, seed=6)
    tree = IntervalTree.build(lo, hi)
    for i in np.random.default_rng(1).permutation(600):
        tree.delete(lo[i], hi[i], i)
        tree.validate()
    assert len(tree) == 0 and tree.root is None


@pytest.mark.parametrize("missing", [(5, 15, 99), (6, 15, 1), (5, 16, 1), (99, 100, 0)])
def test_delete_missing_changes_nothing(missing):
    tree = IntervalTree.build(LO, HI)
    before = tree.items()
    with pytest.raises(KeyError):
        tree.delete(*missing)
    assert tree.items() == before and len(tree) == 6
    tree.validate()


def test_update_moves_a_trip():
    tree = IntervalTree.build(LO, HI)
    tree.update(30, 40, 3, 100, 120)
    tree.validate()
    assert len(tree) == 6
    assert tree.overlap_report(25, 50) == []
    assert tree.overlap_report(110, 110) == [3]


def test_impossible_update_changes_nothing():
    tree = IntervalTree.build(LO, HI)
    before = tree.items()
    with pytest.raises(KeyError):
        tree.update(1, 2, 3, 4, 5)
    with pytest.raises(ValueError, match="lo <= hi"):
        tree.update(30, 40, 3, 9, 8)
    assert tree.items() == before
    tree.validate()


def test_deleted_row_id_can_be_inserted_again():
    tree = IntervalTree.build(LO, HI)
    tree.delete(30, 40, 3)
    tree.insert(50, 60, 3)
    tree.validate()
    assert tree.overlap_report(35, 55) == [3]


@pytest.mark.parametrize("seed", range(3))
def test_random_mix_of_operations(seed, random_intervals):
    """Insert, delete and update in random order; invariants and answers are checked all along."""
    rng = np.random.default_rng(seed)
    lo, hi = random_intervals(300, seed, span=200)
    trips = {i: (int(a), int(b)) for i, (a, b) in enumerate(zip(lo, hi, strict=True))}
    tree = IntervalTree.build(lo, hi)
    next_id = 300
    for step in range(900):
        op = rng.integers(3)
        a = int(rng.integers(0, 200))
        b = a + int(rng.integers(0, 120))
        if op == 0:
            tree.insert(a, b, next_id)
            trips[next_id] = (a, b)
            next_id += 1
        else:
            i = int(rng.choice(list(trips)))
            if op == 1:
                tree.delete(*trips.pop(i), i)
            else:
                tree.update(*trips[i], i, a, b)
                trips[i] = (a, b)
        if step % 10 == 0:
            tree.validate()
            _assert_matches(tree, trips, [(a, b), (a, a)])
    assert tree.items() == sorted(((*t, i) for i, t in trips.items()), key=lambda x: (x[0], x[2]))
