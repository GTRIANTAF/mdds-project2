"""Edge cases for both Task 2 trees, and the two trees checked against each other."""

import numpy as np
import pytest

from intervals.interval_tree import IntervalTree
from intervals.oracle import max_concurrency, overlap_report, stab_count
from intervals.segment_tree import SegmentTree

N = 40
K = np.arange(N)
CASES = {
    "one instant each": (K * 3, K * 3),
    "all the same instant": (np.full(N, 7), np.full(N, 7)),
    "same pickup": (np.full(N, 10), 10 + K),
    "same dropoff": (K, np.full(N, N)),
    "nested": (K, 200 - K),
    "chain, each starts when the last ends": (K * 5, K * 5 + 5),
    "chain with a one-second gap": (K * 5, K * 5 + 4),
    "one trip over all the others": (np.append(K * 5, 0), np.append(K * 5 + 1, 500)),
    "long trip first in key order": (np.append(0, 100 + K), np.append(1_000, 101 + K)),  # max_hi is far from the root
    "negative times": (K - 100, K - 90),
}


@pytest.mark.parametrize("name", CASES)
def test_edge_case_matches_oracle(name):
    lo, hi = CASES[name]
    itree, stree = IntervalTree.build(lo, hi), SegmentTree.build(lo, hi)
    itree.validate()
    stree.validate()
    # one second before, at and after every endpoint: where an off-by-one error would show
    times = np.unique(np.concatenate([lo - 1, lo, lo + 1, hi - 1, hi, hi + 1])).tolist()
    for t in times:
        assert stree.stab_count(t) == len(itree.overlap_report(t, t)) == stab_count(lo, hi, t)
    for a, b in zip(times, times[5:], strict=False):
        assert sorted(itree.overlap_report(a, b)) == overlap_report(lo, hi, a, b).tolist()
        assert stree.max_concurrency(a, b) == max_concurrency(lo, hi, a, b)


def test_max_concurrency_is_the_best_stab_and_at_most_the_overlap(random_intervals):
    lo, hi = random_intervals(400, seed=11, span=300, max_len=60)
    itree, stree = IntervalTree.build(lo, hi), SegmentTree.build(lo, hi)
    for a in range(0, 340, 17):
        b = a + 25
        assert stree.max_concurrency(a, b) == max(stree.stab_count(t) for t in range(a, b + 1))
        assert stree.max_concurrency(a, b) <= itree.overlap_count(a, b)
