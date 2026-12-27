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
Space is O(n): one node per trip, plus ``row_ids``, the set of row ids in the tree. The set is not part of
the structure: it only makes ``insert`` refuse a trip that is already there (~64 MB on all trips).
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


def _rotate_right(node: Node) -> Node:
    """Lift the left child above ``node``; returns the new subtree root. In-order sequence unchanged."""
    top = node.left
    node.left, top.right = top.right, node
    _update(node)  # node is now below top: update it first
    _update(top)
    return top


def _rotate_left(node: Node) -> Node:
    top = node.right
    node.right, top.left = top.left, node
    _update(node)
    _update(top)
    return top


def _rebalance(node: Node) -> Node:
    """Restore ``height``, ``max_hi`` and AVL balance at ``node`` after one insert or delete below it."""
    _update(node)
    balance = _height(node.left) - _height(node.right)
    if balance > 1:
        if _height(node.left.left) < _height(node.left.right):  # left-right case: double rotation
            node.left = _rotate_left(node.left)
        return _rotate_right(node)
    if balance < -1:
        if _height(node.right.right) < _height(node.right.left):  # right-left case
            node.right = _rotate_right(node.right)
        return _rotate_left(node)
    return node


def _pop_min(node: Node) -> tuple[Node, Node | None]:
    """Detach the smallest-key node: (that node, the rebalanced rest of the subtree)."""
    if node.left is None:
        return node, node.right
    smallest, node.left = _pop_min(node.left)
    return smallest, _rebalance(node)


class IntervalTree:
    def __init__(self):
        self.root: Node | None = None
        self.size = 0
        self.row_ids: set[int] = set()  # a row id is in the tree at most once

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

        order = np.lexsort((rid, lo))  # by lo, then row id
        # Python ints: reading numpy scalars node by node is several times slower
        los, his, rids = lo[order].tolist(), hi[order].tolist(), rid[order].tolist()
        row_ids = set(rids)
        if len(row_ids) != len(rids):
            raise ValueError("row ids must be unique")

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
        tree.row_ids = row_ids
        return tree

    # ------------------------------------------------------------ insert / delete / update
    def insert(self, lo: int, hi: int, row_id: int) -> None:
        """Add one trip in O(log n). ValueError if ``lo > hi`` or ``row_id`` is already in the tree."""
        lo, hi, row_id = int(lo), int(hi), int(row_id)
        if lo > hi:
            raise ValueError("every interval needs lo <= hi")
        if row_id in self.row_ids:
            raise ValueError(f"trip {row_id} is already in the tree")
        self.root = self._insert(self.root, lo, hi, row_id)
        self.row_ids.add(row_id)
        self.size += 1

    def _insert(self, node: Node | None, lo: int, hi: int, rid: int) -> Node:
        if node is None:
            return Node(lo, hi, rid)
        if lo < node.lo or (lo == node.lo and rid < node.rid):
            node.left = self._insert(node.left, lo, hi, rid)
        else:
            node.right = self._insert(node.right, lo, hi, rid)
        return _rebalance(node)

    def delete(self, lo: int, hi: int, row_id: int) -> None:
        """Remove one trip in O(log n). KeyError, and no change, if exactly this trip is not in the tree."""
        self.root = self._delete(self.root, int(lo), int(hi), int(row_id))
        self.row_ids.remove(int(row_id))
        self.size -= 1

    def _delete(self, node: Node | None, lo: int, hi: int, rid: int) -> Node | None:
        if node is None:
            raise KeyError((lo, hi, rid))
        if lo < node.lo or (lo == node.lo and rid < node.rid):
            node.left = self._delete(node.left, lo, hi, rid)
            return _rebalance(node)
        if lo != node.lo or rid != node.rid:
            node.right = self._delete(node.right, lo, hi, rid)
            return _rebalance(node)
        if hi != node.hi:
            raise KeyError((lo, hi, rid))
        if node.left is None:
            return node.right
        if node.right is None:
            return node.left
        # two children: the next trip in key order takes this node's place
        successor, rest = _pop_min(node.right)
        successor.left, successor.right = node.left, rest
        return _rebalance(successor)

    def update(self, lo: int, hi: int, row_id: int, new_lo: int, new_hi: int) -> None:
        """Change a trip's times: delete + insert, O(log n). Nothing changes if either step is impossible."""
        if new_lo > new_hi:
            raise ValueError("every interval needs lo <= hi")
        self.delete(lo, hi, row_id)
        self.insert(new_lo, new_hi, row_id)  # cannot fail: the id was just removed

    # ------------------------------------------------------------ overlap query
    def overlap_count(self, qlo: int, qhi: int) -> int:
        """Number of trips overlapping the closed window ``[qlo, qhi]``; same walk as the report."""
        return len(self.overlap_report(qlo, qhi))

    def overlap_report(self, qlo: int, qhi: int) -> list[int]:
        """Row ids (in no particular order) of the trips with ``lo <= qhi`` and ``qlo <= hi``.

        A stabbing query at ``t`` is ``overlap_report(t, t)``. Two rules prune the walk:
        a subtree with ``max_hi < qlo`` ended before the window; and when a node has ``lo > qhi``,
        so does its whole right subtree, which starts after the window.
        """
        if qlo > qhi:
            raise ValueError("the window needs qlo <= qhi")
        out = []
        stack = [self.root] if self.root is not None and self.root.max_hi >= qlo else []
        while stack:
            node = stack.pop()  # node.max_hi >= qlo
            left = node.left
            if left is not None and left.max_hi >= qlo:
                stack.append(left)
            if node.lo <= qhi:
                if node.hi >= qlo:
                    out.append(node.rid)
                right = node.right
                if right is not None and right.max_hi >= qlo:
                    stack.append(right)
        return out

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
        exact, node count == ``len(self)``, ``row_ids`` == the ids in the nodes. O(n); for tests, not for timed runs.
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
        assert len(self.row_ids) == count, "row_ids does not match the nodes"
        assert self.row_ids == {rid for _, _, rid in self.items()}, "row_ids does not match the nodes"
