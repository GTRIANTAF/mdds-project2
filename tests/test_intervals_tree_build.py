import math

import numpy as np
import pytest

from common.data import clean
from intervals.interval_tree import IntervalTree


def _random_intervals(n, seed=0, span=1_000, max_len=120):
    """Integer intervals with many ties, like trips sharing a pickup or dropoff second."""
    rng = np.random.default_rng(seed)
    lo = rng.integers(0, span, n)
    return lo, lo + rng.integers(0, max_len, n)


def test_empty_tree():
    for tree in (IntervalTree(), IntervalTree.build([], [])):
        assert len(tree) == 0 and tree.height == 0 and tree.root is None
        assert tree.items() == []
        tree.validate()


def test_single_interval():
    tree = IntervalTree.build([5], [9])
    assert len(tree) == 1 and tree.height == 1
    assert tree.items() == [(5, 9, 0)]
    assert tree.root.max_hi == 9
    tree.validate()


@pytest.mark.parametrize("n", [2, 3, 7, 8, 100, 1_000, 4_097])
def test_build_is_valid_and_minimal_height(n):
    lo, hi = _random_intervals(n, seed=n)
    tree = IntervalTree.build(lo, hi)
    tree.validate()
    assert len(tree) == n
    assert tree.height == math.ceil(math.log2(n + 1))  # as low as any binary tree with n nodes


def test_items_in_key_order_and_nothing_lost():
    lo, hi = _random_intervals(2_000, seed=3, span=50)  # ~40 trips per pickup value: many equal lo
    tree = IntervalTree.build(lo, hi)
    expected = sorted(zip(lo.tolist(), hi.tolist(), range(len(lo)), strict=True), key=lambda t: (t[0], t[2]))
    assert tree.items() == expected


def test_root_max_hi_is_the_latest_dropoff():
    lo, hi = _random_intervals(500, seed=4)
    assert IntervalTree.build(lo, hi).root.max_hi == hi.max()


def test_identical_trips_are_all_kept():
    tree = IntervalTree.build([10] * 6, [20] * 6)
    assert [rid for _, _, rid in tree.items()] == list(range(6))
    tree.validate()


def test_custom_row_ids():
    tree = IntervalTree.build([3, 1, 2], [4, 9, 2], row_ids=[30, 10, 20])
    assert tree.items() == [(1, 9, 10), (2, 2, 20), (3, 4, 30)]
    tree.validate()


def test_on_cleaned_rows(raw_rows):
    trips, _ = clean(raw_rows(200))
    lo, hi = trips["pickup_ts"].to_numpy(), trips["dropoff_ts"].to_numpy()
    tree = IntervalTree.build(lo, hi)
    tree.validate()
    assert [rid for _, _, rid in tree.items()] == list(range(200))  # fixture pickups are already in time order
    assert tree.root.max_hi == hi.max()


def test_validate_catches_broken_invariants():
    lo, hi = _random_intervals(50, seed=5)
    tree = IntervalTree.build(lo, hi)
    tree.root.left.max_hi -= 1_000
    with pytest.raises(AssertionError, match="max_hi"):
        tree.validate()

    tree = IntervalTree.build(lo, hi)
    tree.root.left, tree.root.right = tree.root.right, tree.root.left
    with pytest.raises(AssertionError, match="key order"):
        tree.validate()

    tree = IntervalTree.build(lo, hi)
    tree.size += 1
    with pytest.raises(AssertionError, match="nodes but size"):
        tree.validate()


def test_invalid_input():
    with pytest.raises(ValueError, match="lo <= hi"):
        IntervalTree.build([5], [4])
    with pytest.raises(ValueError, match="same length"):
        IntervalTree.build([1, 2], [3])
    with pytest.raises(ValueError, match="unique"):
        IntervalTree.build([1, 2], [3, 4], row_ids=[7, 7])
