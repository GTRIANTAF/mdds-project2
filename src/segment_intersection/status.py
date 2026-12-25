"""Status of the Bentley-Ottmann sweep (rule R2 of report section 8.2): an AVL tree written from scratch.

The status holds the segments the sweep line crosses, from bottom to top. The sweep is at an event point p, and two
segments are compared by their y on the vertical line x = p.x. When they have the same y there, they meet at a point
q = (p.x, y) of that line, and their order is the order on one side of q:

* q below p: the sweep has passed q, so the order is the one just to the right of q;
* q above p: the sweep has not reached q yet, so the order is the one just to the left of q;
* q = p: the order depends on the step of rule R3. While L(p) and C(p) are removed, the tree still holds the order
  from before p, so ``remove`` compares on the left of p. ``insert`` and the neighbour queries that follow compare on
  the right of p: that is how U(p) and C(p) come back in their new order.

On the right of a meeting point the segment with the smaller slope is lower; on the left, the one with the larger
slope. A vertical segment counts as having the y of the event (it is in the status only while the sweep moves along
it) and has an infinite slope: last on the right of p, first on the left. Collinear segments are ordered by row id on
both sides, so they never swap. The row id also makes every key distinct.

Every comparison is exact (``fractions.Fraction``, rule R6). The tree is an AVL tree (subtree heights differ by at
most 1), so insert, remove and the neighbour queries are O(log m) for m segments in the status, and ``containing(p)``
is O(log m + c) for the c segments through p. A zero-length segment never enters the status (rule R3.4).
"""

from fractions import Fraction

from .events import Point, as_point, endpoints
from .oracle import as_segments


class _Segment:
    __slots__ = ("sx", "sy", "ex", "ey", "vertical", "slope")

    def __init__(self, seg):
        (self.sx, self.sy), (self.ex, self.ey) = endpoints(seg)
        self.vertical = self.sx == self.ex
        self.slope = None if self.vertical else (self.ey - self.sy) / (self.ex - self.sx)

    def y_at(self, x: Fraction) -> Fraction:
        return self.sy + (x - self.sx) * self.slope


class _Node:
    __slots__ = ("seg", "left", "right", "height")

    def __init__(self, seg: int):
        self.seg = seg
        self.left: _Node | None = None
        self.right: _Node | None = None
        self.height = 1


def _h(node: _Node | None) -> int:
    return node.height if node else 0


def _fix(node: _Node) -> None:
    node.height = 1 + max(_h(node.left), _h(node.right))


def _rotate_right(node: _Node) -> _Node:
    top = node.left
    node.left, top.right = top.right, node
    _fix(node)
    _fix(top)
    return top


def _rotate_left(node: _Node) -> _Node:
    top = node.right
    node.right, top.left = top.left, node
    _fix(node)
    _fix(top)
    return top


def _balance(node: _Node) -> _Node:
    _fix(node)
    diff = _h(node.left) - _h(node.right)
    if diff > 1:
        if _h(node.left.left) < _h(node.left.right):
            node.left = _rotate_left(node.left)
        return _rotate_right(node)
    if diff < -1:
        if _h(node.right.right) < _h(node.right.left):
            node.right = _rotate_right(node.right)
        return _rotate_left(node)
    return node


def _pop_min(node: _Node) -> tuple[_Node, _Node | None]:
    """(the leftmost node, the subtree without it)."""
    if node.left is None:
        return node, node.right
    smallest, node.left = _pop_min(node.left)
    return smallest, _balance(node)


class Status:
    def __init__(self, segments):
        """The empty status over ``segments`` ``(x1, y1, x2, y2)`` (integers); segments are named by row id."""
        self._segs = [_Segment(s) for s in as_segments(segments)]
        self._root: _Node | None = None
        self._ids: set[int] = set()
        self._p: Point | None = None
        # Per-event caches: an event walks the tree about seven times and meets the same segments near the root each
        # time, so each y and key is computed once per event. They depend only on p, so sweep_to empties them.
        self._y_cache: dict[int, Fraction] = {}
        self._key_cache: dict[tuple[int, bool], tuple] = {}

    # ------------------------------------------------------------ the sweep position
    def sweep_to(self, point) -> None:
        """Move the sweep to the next event point; it never moves back."""
        point = as_point(*point)
        if self._p is not None and point < self._p:
            raise ValueError(f"the sweep cannot move back from {self._p} to {point}")
        self._p = point
        self._y_cache.clear()
        self._key_cache.clear()

    def _y(self, i: int) -> Fraction:
        y = self._y_cache.get(i)
        if y is None:
            s = self._segs[i]
            y = self._y_cache[i] = self._p[1] if s.vertical else s.y_at(self._p[0])
        return y

    def _key(self, i: int, right_of_p: bool) -> tuple:
        """Sort key of segment ``i`` at the current point p (see the module docstring)."""
        key = self._key_cache.get((i, right_of_p))
        if key is not None:
            return key
        s = self._segs[i]
        y = self._y(i)
        right = right_of_p if y == self._p[1] else y < self._p[1]
        if s.vertical:
            side = (1, 0) if right else (-1, 0)
        else:
            side = (0, s.slope) if right else (0, -s.slope)
        key = self._key_cache[i, right_of_p] = (y, side, i)
        return key

    # ------------------------------------------------------------ changes
    def insert(self, i: int) -> None:
        """Insert segment ``i`` in its place just to the right of p."""
        if self._p is None:
            raise ValueError("call sweep_to(p) before changing the status")
        s = self._segs[i]
        if (s.sx, s.sy) == (s.ex, s.ey):
            raise ValueError(f"segment {i} has zero length: it never enters the status")
        if not (s.sx <= self._p[0] <= s.ex):
            raise ValueError(f"segment {i} does not cross the sweep line x = {self._p[0]}")
        if i in self._ids:
            raise ValueError(f"segment {i} is already in the status")
        self._root = self._insert(self._root, i, self._key(i, True))
        self._ids.add(i)

    def _insert(self, node: _Node | None, i: int, key: tuple) -> _Node:
        if node is None:
            return _Node(i)
        if key < self._key(node.seg, True):
            node.left = self._insert(node.left, i, key)
        else:
            node.right = self._insert(node.right, i, key)
        return _balance(node)

    def remove(self, i: int) -> None:
        """Remove segment ``i``, found by its place just to the left of p (the order before the event)."""
        if i not in self._ids:
            raise KeyError(f"segment {i} is not in the status")
        self._root = self._remove(self._root, i, self._key(i, False))
        self._ids.discard(i)

    def _remove(self, node: _Node | None, i: int, key: tuple) -> _Node | None:
        if node is None:
            raise RuntimeError(f"segment {i} is in the status but not where its key says: the order is broken")
        if node.seg == i:
            if node.left is None or node.right is None:
                return node.left or node.right
            successor, node.right = _pop_min(node.right)
            successor.left, successor.right = node.left, node.right
            return _balance(successor)
        if key < self._key(node.seg, False):
            node.left = self._remove(node.left, i, key)
        else:
            node.right = self._remove(node.right, i, key)
        return _balance(node)

    # ------------------------------------------------------------ queries
    def containing(self) -> list[int]:
        """The segments of the status through p, from bottom to top in the order before p: L(p) and C(p)."""
        out = []
        py = self._p[1]

        def visit(node):
            if node is None:
                return
            y = self._y(node.seg)
            if y >= py:
                visit(node.left)
            if y == py:
                out.append(node.seg)
            if y <= py:
                visit(node.right)

        visit(self._root)
        return out

    def below_point(self) -> int | None:
        """The highest segment strictly below p, or None."""
        best, node, py = None, self._root, self._p[1]
        while node:
            if self._y(node.seg) < py:
                best, node = node.seg, node.right
            else:
                node = node.left
        return best

    def above_point(self) -> int | None:
        """The lowest segment strictly above p, or None."""
        best, node, py = None, self._root, self._p[1]
        while node:
            if self._y(node.seg) > py:
                best, node = node.seg, node.left
            else:
                node = node.right
        return best

    def below(self, i: int) -> int | None:
        """The segment just below segment ``i`` (order just to the right of p), or None."""
        key, best, node = self._key(i, True), None, self._root
        while node:
            if self._key(node.seg, True) < key:
                best, node = node.seg, node.right
            else:
                node = node.left
        return best

    def above(self, i: int) -> int | None:
        """The segment just above segment ``i`` (order just to the right of p), or None."""
        key, best, node = self._key(i, True), None, self._root
        while node:
            if self._key(node.seg, True) > key:
                best, node = node.seg, node.left
            else:
                node = node.right
        return best

    def order(self, ids) -> list[int]:
        """``ids`` sorted as they are just to the right of p (rule R2), e.g. U(p) and C(p) in their new order."""
        return sorted(ids, key=lambda i: self._key(i, True))

    # ------------------------------------------------------------ inspection
    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, i: int) -> bool:
        return i in self._ids

    def __iter__(self):
        """Row ids from bottom to top."""
        stack, node = [], self._root
        while stack or node:
            while node:
                stack.append(node)
                node = node.left
            node = stack.pop()
            yield node.seg
            node = node.right

    def validate(self) -> None:
        """Check the AVL balance and that the tree is sorted by the order just to the right of p."""

        def height(node):
            if node is None:
                return 0
            hl, hr = height(node.left), height(node.right)
            assert node.height == 1 + max(hl, hr), "stored height is wrong"
            assert abs(hl - hr) <= 1, "AVL balance broken"
            return node.height

        height(self._root)
        keys = [self._key(i, True) for i in self]
        assert keys == sorted(keys), "status is not sorted"
        assert len(keys) == len(self._ids) == len(set(self)), "status and its id set differ"
