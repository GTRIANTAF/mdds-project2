"""Augmented interval tree (Cormen et al., ch. 14.3) on trips ``[pickup_ts, dropoff_ts]``, written from scratch.

Layout
* A balanced binary search tree (AVL) with one node per trip, ordered by the key ``(lo, row_id)``.
  The row id breaks ties: many trips share a pickup second, and delete must find one exact trip.
* Each node also keeps ``max_hi``, the largest ``hi`` in its subtree. An overlap query skips a
  subtree whose ``max_hi`` is below the window start. Finding one overlapping trip is O(log n);
  reporting all k of them is O(min(n, k log n)) in the worst case (CLRS exercise 14.3-4), not
  O(log n + k): trips with lo inside the window are contiguous in key order, but trips that
  started earlier and are still running are scattered among short ones, and each can cost its
  own root-to-node path. (O(log n + k) is the bound of the centered interval tree.) On the real
  data a query visits 1.1-4x (log2 n + k) nodes; long trips (``duration_outlier``) raise
  ``max_hi`` in many subtrees and account for most of the gap.
* AVL balance (subtree heights differ by at most 1) keeps the height below 1.44 log2(n + 2), so
  insert and delete stay O(log n) on any insertion order, e.g. trips arriving sorted by time.

Build sorts the trips by key and makes the middle trip the root, recursively: O(n log n) for the
sort, O(n) for the tree, and the tree is as low as a binary tree can be (height ceil(log2(n + 1))).
Space is O(n): one node per trip.
"""

import numpy as np


class Node:
    __slots__ = ("lo", "hi", "rid", "max_hi", "left", "right", "height")

    def __init__(self, lo: int, hi: int, rid: int):
        self.lo = lo
        self.hi = hi
        self.rid = rid
        self.max_hi = hi
        self.left: Node | None = None
        self.right: Node | None = None
        self.height = 1  # levels in this subtree; a leaf has height 1


def _height(node: Node | None) -> int:
    return node.height if node is not None else 0


def _update(node: Node) -> None:
    """Recompute ``height`` and ``max_hi`` of ``node`` from its children (which must be up to date)."""
    left, right = node.left, node.right
    hl = left.height if left is not None else 0
    hr = right.height if right is not None else 0
    node.height = 1 + (hl if hl > hr else hr)
    m = node.hi
    if left is not None and left.max_hi > m:
        m = left.max_hi
    if right is not None and right.max_hi > m:
        m = right.max_hi
    node.max_hi = m


class IntervalTree:
    def __init__(self):
        self.root: Node | None = None
        self.size = 0

    def __len__(self) -> int:
        return self.size

    @property
    def height(self) -> int:
        return _height(self.root)

    # ------------------------------------------------------------ build
    @classmethod
    def build(cls, lo, hi, row_ids=None) -> "IntervalTree":
        """Tree of the closed intervals ``[lo[i], hi[i]]``; trip ``i`` gets ``row_ids[i]`` (default ``i``)."""
        lo = np.asarray(lo, dtype=np.int64)
        hi = np.asarray(hi, dtype=np.int64)
        rid = np.arange(len(lo), dtype=np.int64) if row_ids is None else np.asarray(row_ids, dtype=np.int64)
        if lo.ndim != 1 or lo.shape != hi.shape or lo.shape != rid.shape:
            raise ValueError("lo, hi and row_ids must be 1-D arrays of the same length")
        if (lo > hi).any():
            raise ValueError("every interval needs lo <= hi")
        if len(np.unique(rid)) != len(rid):
            raise ValueError("row ids must be unique")

        order = np.lexsort((rid, lo))  # by lo, then row id
        # Python ints: reading numpy scalars node by node is several times slower
        los, his, rids = lo[order].tolist(), hi[order].tolist(), rid[order].tolist()

        def make(a: int, b: int) -> Node | None:  # balanced subtree of the sorted trips a..b-1
            if a >= b:
                return None
            mid = (a + b) // 2
            node = Node(los[mid], his[mid], rids[mid])
            node.left = make(a, mid)
            node.right = make(mid + 1, b)
            _update(node)
            return node

        tree = cls()
        tree.root = make(0, len(los))
        tree.size = len(los)
        return tree

    # ------------------------------------------------------------ inspection
    def items(self) -> list[tuple[int, int, int]]:
        """All trips as ``(lo, hi, row_id)`` in key order (in-order walk, no recursion)."""
        out, stack, node = [], [], self.root
        while stack or node is not None:
            while node is not None:
                stack.append(node)
                node = node.left
            node = stack.pop()
            out.append((node.lo, node.hi, node.rid))
            node = node.right
        return out

    def validate(self) -> None:
        """Check every invariant; raises AssertionError with the first one broken.

        Keys strictly increasing in order, ``lo <= hi``, heights exact, AVL balance, ``max_hi``
        exact, node count == ``len(self)``. O(n); for tests, not for timed runs.
        """

        def check(node: Node | None, key_lo, key_hi) -> tuple[int, int, int]:
            """(height, max_hi, count) of the subtree; its keys must lie strictly between key_lo and key_hi."""
            if node is None:
                return 0, -(2**63), 0
            key = (node.lo, node.rid)
            assert node.lo <= node.hi, f"interval {key} has lo > hi"
            assert key_lo is None or key_lo < key, f"key order broken at {key}"
            assert key_hi is None or key < key_hi, f"key order broken at {key}"
            hl, ml, cl = check(node.left, key_lo, key)
            hr, mr, cr = check(node.right, key, key_hi)
            assert node.height == 1 + max(hl, hr), f"wrong height at {key}"
            assert abs(hl - hr) <= 1, f"AVL balance broken at {key}: heights {hl} and {hr}"
            assert node.max_hi == max(node.hi, ml, mr), f"wrong max_hi at {key}"
            return node.height, node.max_hi, 1 + cl + cr

        _, _, count = check(self.root, None, None)
        assert count == self.size, f"{count} nodes but size {self.size}"
