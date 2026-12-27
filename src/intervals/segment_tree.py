"""Segment tree on compressed timestamps: how many trips are active, written from scratch.

Workload (Task 2, temporal aggregation / stabbing), trips = closed intervals ``[pickup_ts, dropoff_ts]``:
* ``stab_count(t)``: number of trips active at second ``t`` (``lo <= t <= hi``);
* ``max_concurrency(wlo, whi)``: largest number of trips active at one moment of the closed window.
Which trips are active is a reporting question: the interval tree answers it (``overlap_report(t, t)``).

Layout
* Times are whole seconds, so ``[lo, hi]`` is the half-open ``[lo, hi + 1)``. The sorted distinct values of
  ``lo`` and ``hi + 1`` are ``coords`` (m <= 2n of them); slot i is ``[coords[i], coords[i+1])``. No trip
  starts or ends inside a slot, so the number of active trips is constant there.
* A complete binary tree over the slots, in arrays: root 1, children of v are 2v and 2v+1, slot i is the leaf
  ``size + i``, with ``size`` = m rounded up to a power of two.
* A trip covers a run of slots, split into O(log n) canonical nodes: the highest nodes whose slots it covers
  completely. ``cover[v]`` counts the trips that have v as a canonical node; ``best[v]`` is the largest number
  of trips active in one slot below v, counting only trips stored in v's subtree:
  ``best[v] = cover[v] + max(best[2v], best[2v+1])``.

Costs: build O(n log n); insert, delete, update, stab_count and max_concurrency O(log n). Space is O(n), because
nodes keep counts and not lists of trips (a segment tree that reports trips needs O(n log n)).

The slots are fixed at build time. A trip inserted later needs its times in ``coords``: pass the trips that may
come later as ``universe``. This is the price of compression; the interval tree has no such limit.
"""

from bisect import bisect_left, bisect_right

import numpy as np

from .oracle import as_intervals


def _compress(times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(sorted distinct values, position of each input value among them), from a single sort.

    Same result as ``np.unique`` + ``np.searchsorted``, which took 15 s instead of 1 s on all trips: they
    look the times up in random order, and nearly every lookup misses the CPU cache.
    """
    order = np.argsort(times)
    ordered = times[order]
    is_new = np.ones(len(times), dtype=bool)
    is_new[1:] = ordered[1:] != ordered[:-1]
    position = np.empty(len(times), dtype=np.int64)
    position[order] = np.cumsum(is_new) - 1
    return ordered[is_new], position


class SegmentTree:
    def __init__(self, coords: np.ndarray):
        """Empty tree over the sorted distinct slot boundaries ``coords``; normally called through ``build``."""
        self.coords: list[int] = coords.tolist()
        self.size = 1 << max(0, len(self.coords) - 1).bit_length()  # leaves
        self.cover: list[int] = [0] * (2 * self.size)
        self.best: list[int] = [0] * (2 * self.size)
        self.n_trips = 0

    def __len__(self) -> int:
        return self.n_trips

    # ------------------------------------------------------------ build
    @classmethod
    def build(cls, lo, hi, universe=None) -> "SegmentTree":
        """Tree of the closed intervals ``[lo[i], hi[i]]``.

        ``universe`` = ``(lo, hi)`` arrays of trips that may be inserted later: their times get slots too.
        The canonical nodes are found for all trips at once, one tree level at a time.
        """
        lo, hi = as_intervals(lo, hi)
        ends = [lo, hi + 1]
        if universe is not None:
            more_lo, more_hi = as_intervals(*universe)
            ends += [more_lo, more_hi + 1]
        coords, slot = _compress(np.concatenate(ends))
        tree = cls(coords)
        size = tree.size

        cover = np.zeros(2 * size, dtype=np.int64)
        n = len(lo)
        left, right = slot[:n] + size, slot[n : 2 * n] + size  # each trip covers the leaves left..right-1
        while len(left):  # the vectorised form of _canonical
            odd = (left & 1).astype(bool)
            np.add.at(cover, left[odd], 1)
            left = (left + 1) >> 1
            odd = (right & 1).astype(bool)
            np.add.at(cover, right[odd] - 1, 1)
            right = right >> 1
            open_ = left < right
            left, right = left[open_], right[open_]

        best = cover.copy()
        level = size >> 1
        while level:  # bottom-up: nodes level..2*level-1
            children = best[2 * level : 4 * level]
            best[level : 2 * level] += np.maximum(children[::2], children[1::2])
            level >>= 1
        tree.cover, tree.best = cover.tolist(), best.tolist()  # lists: faster than arrays one element at a time
        tree.n_trips = n
        return tree

    # ------------------------------------------------------------ insert / delete / update
    def _leaf(self, time: int) -> int:
        """Leaf of the slot that starts at ``time``; ValueError if ``time`` is not a slot boundary."""
        i = bisect_left(self.coords, time)
        if i == len(self.coords) or self.coords[i] != time:
            raise ValueError(f"time {time} has no slot boundary: pass the trip in `universe` when building")
        return self.size + i

    def _leaves(self, lo: int, hi: int) -> tuple[int, int]:
        """The leaves ``left..right-1`` covered by the trip ``[lo, hi]``."""
        if lo > hi:
            raise ValueError("every interval needs lo <= hi")
        return self._leaf(lo), self._leaf(hi + 1)

    @staticmethod
    def _canonical(left: int, right: int) -> list[int]:
        """Canonical nodes of the leaves ``left..right-1``, at most two per level.

        Going up, a left end that is a right child (odd) cannot use its parent, which would cover one leaf too
        many, so the node itself is taken. The same holds, mirrored, for the right end.
        """
        nodes = []
        while left < right:
            if left & 1:
                nodes.append(left)
                left += 1
            if right & 1:
                right -= 1
                nodes.append(right)
            left >>= 1
            right >>= 1
        return nodes

    def _add(self, left: int, right: int, nodes: list[int], delta: int) -> None:
        cover, best = self.cover, self.best
        for v in nodes:
            cover[v] += delta
            best[v] += delta
        # every ancestor of a canonical node is an ancestor of the first or of the last leaf
        for v in (left >> 1, (right - 1) >> 1):
            while v:
                a, b = best[2 * v], best[2 * v + 1]
                best[v] = cover[v] + (a if a > b else b)
                v >>= 1

    def insert(self, lo: int, hi: int) -> None:
        """Add one trip. ValueError if its times have no slots (see ``universe``)."""
        left, right = self._leaves(lo, hi)
        self._add(left, right, self._canonical(left, right), 1)
        self.n_trips += 1

    def delete(self, lo: int, hi: int) -> None:
        """Remove one trip that is in the tree.

        The tree keeps counts, not trips, so it cannot always tell that ``[lo, hi]`` was never inserted. It
        raises KeyError, and changes nothing, when the counts prove it.
        """
        left, right = self._leaves(lo, hi)
        nodes = self._canonical(left, right)
        if any(self.cover[v] == 0 for v in nodes):
            raise KeyError((lo, hi))
        self._add(left, right, nodes, -1)
        self.n_trips -= 1

    def update(self, lo: int, hi: int, new_lo: int, new_hi: int) -> None:
        """Change a trip's times: delete + insert. Nothing changes if either step is impossible."""
        self._leaves(new_lo, new_hi)  # raises before the delete
        self.delete(lo, hi)
        self.insert(new_lo, new_hi)

    # ------------------------------------------------------------ queries
    def stab_count(self, t: int) -> int:
        """Trips active at second ``t``: the sum of ``cover`` from the slot of ``t`` up to the root."""
        i = bisect_right(self.coords, t) - 1
        if i < 0:  # before the first pickup
            return 0
        v, total = self.size + i, 0
        while v:
            total += self.cover[v]
            v >>= 1
        return total

    def max_concurrency(self, wlo: int, whi: int) -> int:
        """Largest number of trips active at one moment ``t`` with ``wlo <= t <= whi``."""
        if wlo > whi:
            raise ValueError("the window needs wlo <= whi")
        last = bisect_right(self.coords, whi) - 1  # slot of whi
        if last < 0:
            return 0
        first = max(0, bisect_right(self.coords, wlo) - 1)  # before the first slot nothing is active
        return self._max(1, 0, self.size - 1, first, last)

    def _max(self, v: int, a: int, b: int, first: int, last: int) -> int:
        """Maximum over the slots first..last below v, which spans the slots a..b (the two ranges intersect)."""
        if first <= a and b <= last:
            return self.best[v]
        mid = (a + b) // 2
        if last <= mid:
            below = self._max(2 * v, a, mid, first, last)
        elif first > mid:
            below = self._max(2 * v + 1, mid + 1, b, first, last)
        else:
            below = max(self._max(2 * v, a, mid, first, last), self._max(2 * v + 1, mid + 1, b, first, last))
        return self.cover[v] + below

    # ------------------------------------------------------------ inspection
    def validate(self) -> None:
        """Check every invariant; raises AssertionError with the first one broken. O(n), for tests."""
        assert all(a < b for a, b in zip(self.coords, self.coords[1:], strict=False)), "coords not increasing"
        assert len(self.cover) == len(self.best) == 2 * self.size, "wrong array length"
        assert min(self.cover) >= 0, "negative cover"
        for v in range(1, self.size):
            expected = self.cover[v] + max(self.best[2 * v], self.best[2 * v + 1])
            assert self.best[v] == expected, f"wrong best at node {v}"
        assert self.best[self.size :] == self.cover[self.size :], "wrong best at a leaf"
        assert self.best[1] <= self.n_trips, "more active trips than trips"
