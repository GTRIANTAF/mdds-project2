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

Every comparison is exact (rule R6) and uses integers only. The event point is p = (X / D1, Y / D2) and segment i
starts at (sx, sy) with direction (dx, dy), dx >= 0 because the start is the smaller endpoint. Its y on the line
x = p.x is the fraction

    y = (sy * dx * D1 + (X - sx * D1) * dy) / (dx * D1),

kept as the pair (numerator, denominator); a vertical segment has the pair (Y, D2). Every denominator is positive:
D1 and D2 are the denominators of a ``Fraction`` (always positive) and dx > 0 for a segment that is not vertical. So
a / b < c / d exactly when a * d < c * b, and slopes compare the same way (dy_i / dx_i < dy_j / dx_j when
dy_i * dx_j < dy_j * dx_i). Python integers never overflow or round, so this is as exact as ``Fraction`` and about
12 times faster per comparison: it skips the object creation and the gcd that ``Fraction`` does on every operation.

The tree is an AVL tree (subtree heights differ by at
most 1), so insert, remove and the neighbour queries are O(log m) for m segments in the status, and ``containing(p)``
is O(log m + c) for the c segments through p. A zero-length segment never enters the status (rule R3.4).
"""

from functools import cmp_to_key

from .events import Point, as_point
from .oracle import as_segments


class _Segment:
    __slots__ = ("sx", "sy", "ex", "ey", "dx", "dy", "vertical")

    def __init__(self, seg):
        x1, y1, x2, y2 = seg
        (self.sx, self.sy), (self.ex, self.ey) = sorted([(x1, y1), (x2, y2)])  # start: smaller in (x, y) order
        self.dx, self.dy = self.ex - self.sx, self.ey - self.sy
        self.vertical = self.dx == 0
        if self.dx < 0:
            raise AssertionError("start must not be right of end")  # the denominators below rely on dx >= 0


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
        self._X = self._D1 = self._Y = self._D2 = 0  # p = (X / D1, Y / D2), D1 and D2 > 0
        # Per-event cache: an event walks the tree about seven times and meets the same segments near the root each
        # time, so each y is computed once per event. It depends only on p, so sweep_to empties it.
        self._y_cache: dict[int, tuple[int, int]] = {}

    # ------------------------------------------------------------ the sweep position
    def sweep_to(self, point) -> None:
        """Move the sweep to the next event point; it never moves back."""
        point = as_point(*point)
        if self._p is not None and point < self._p:
            raise ValueError(f"the sweep cannot move back from {self._p} to {point}")
        self._p = point
        self._X, self._D1 = point[0].numerator, point[0].denominator
        self._Y, self._D2 = point[1].numerator, point[1].denominator
        self._y_cache.clear()

    def _y(self, i: int) -> tuple[int, int]:
        """y of segment ``i`` on the line x = p.x, as (numerator, denominator) with a positive denominator."""
        y = self._y_cache.get(i)
        if y is None:
            s = self._segs[i]
            if s.vertical:
                y = (self._Y, self._D2)
            else:
                d1 = self._D1
                y = (s.sy * s.dx * d1 + (self._X - s.sx * d1) * s.dy, s.dx * d1)
            self._y_cache[i] = y
        return y

    def _vs_p(self, i: int) -> int:
        """-1, 0 or +1 as segment ``i`` passes below, through or above p on the line x = p.x."""
        n, d = self._y(i)
        c = n * self._D2 - self._Y * d
        return (c > 0) - (c < 0)

    def _cmp(self, i: int, j: int, right_of_p: bool) -> int:
        """-1 if segment ``i`` comes before (below) segment ``j`` at p, +1 if after, 0 if i == j."""
        if i == j:
            return 0
        ni, di = self._y(i)
        nj, dj = self._y(j)
        a, b = ni * dj, nj * di
        if a != b:
            return -1 if a < b else 1
        # Same y: they meet at q = (p.x, y). Right of q if q is p and we insert, or q is below p; else left of q.
        side = self._vs_p(i)
        right = right_of_p if side == 0 else side < 0
        si, sj = self._segs[i], self._segs[j]
        if si.vertical or sj.vertical:  # a vertical segment has the largest slope
            c = 0 if si.vertical and sj.vertical else (1 if si.vertical else -1)
        else:
            a, b = si.dy * sj.dx, sj.dy * si.dx
            c = (a > b) - (a < b)
        if c:
            return c if right else -c  # right of q: smaller slope lower; left of q: larger slope lower
        return -1 if i < j else 1  # collinear: row id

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
        self._root = self._insert(self._root, i)
        self._ids.add(i)

    def _insert(self, node: _Node | None, i: int) -> _Node:
        if node is None:
            return _Node(i)
        if self._cmp(i, node.seg, True) < 0:
            node.left = self._insert(node.left, i)
        else:
            node.right = self._insert(node.right, i)
        return _balance(node)

    def remove(self, i: int) -> None:
        """Remove segment ``i``, found by its place just to the left of p (the order before the event)."""
        if i not in self._ids:
            raise KeyError(f"segment {i} is not in the status")
        self._root = self._remove(self._root, i)
        self._ids.discard(i)

    def _remove(self, node: _Node | None, i: int) -> _Node | None:
        if node is None:
            raise RuntimeError(f"segment {i} is in the status but not where its key says: the order is broken")
        if node.seg == i:
            if node.left is None or node.right is None:
                return node.left or node.right
            successor, node.right = _pop_min(node.right)
            successor.left, successor.right = node.left, node.right
            return _balance(successor)
        if self._cmp(i, node.seg, False) < 0:
            node.left = self._remove(node.left, i)
        else:
            node.right = self._remove(node.right, i)
        return _balance(node)

    # ------------------------------------------------------------ queries
    def containing(self) -> list[int]:
        """The segments of the status through p, from bottom to top in the order before p: L(p) and C(p)."""
        out = []
        self._collect(self._root, out)
        return out

    def _collect(self, node: _Node | None, out: list[int]) -> None:
        # a method, not a nested function: a recursive closure is a reference cycle, and one per event fills the
        # memory while the benchmark has the garbage collector off
        if node is None:
            return
        side = self._vs_p(node.seg)
        if side >= 0:
            self._collect(node.left, out)
        if side == 0:
            out.append(node.seg)
        if side <= 0:
            self._collect(node.right, out)

    def below_point(self) -> int | None:
        """The highest segment strictly below p, or None."""
        best, node = None, self._root
        while node:
            if self._vs_p(node.seg) < 0:
                best, node = node.seg, node.right
            else:
                node = node.left
        return best

    def above_point(self) -> int | None:
        """The lowest segment strictly above p, or None."""
        best, node = None, self._root
        while node:
            if self._vs_p(node.seg) > 0:
                best, node = node.seg, node.left
            else:
                node = node.right
        return best

    def below(self, i: int) -> int | None:
        """The segment just below segment ``i`` (order just to the right of p), or None."""
        best, node = None, self._root
        while node:
            if self._cmp(node.seg, i, True) < 0:
                best, node = node.seg, node.right
            else:
                node = node.left
        return best

    def above(self, i: int) -> int | None:
        """The segment just above segment ``i`` (order just to the right of p), or None."""
        best, node = None, self._root
        while node:
            if self._cmp(node.seg, i, True) > 0:
                best, node = node.seg, node.left
            else:
                node = node.right
        return best

    def order(self, ids) -> list[int]:
        """``ids`` sorted as they are just to the right of p (rule R2), e.g. U(p) and C(p) in their new order."""
        return sorted(ids, key=cmp_to_key(lambda i, j: self._cmp(i, j, True)))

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
        ids = list(self)
        assert all(self._cmp(a, b, True) < 0 for a, b in zip(ids, ids[1:], strict=False)), "status is not sorted"
        assert len(ids) == len(self._ids) == len(set(ids)), "status and its id set differ"
