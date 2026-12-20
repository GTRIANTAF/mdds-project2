"""3D R-tree (Guttman 1984) on (longitude, latitude, pickup_ts), written from scratch.

Layout
* A box (MBR) is a flat tuple ``(x_lo, y_lo, t_lo, x_hi, y_hi, t_hi)``; a point is a
  box with lo == hi, so leaves and internal nodes share the same box code.
* A node holds two parallel lists: ``boxes[i]`` is the MBR of ``children[i]``.
  In a leaf, ``children[i]`` is the trip's row id; otherwise it is a child Node.
* Capacity: at most ``M`` entries per node, at least ``m`` (except the root).

Insert = ChooseLeaf (least volume enlargement) + quadratic split + adjust the MBRs on
the way back up. Raw degrees and seconds are fine: rescaling an axis multiplies every
volume by the same constant, so no choice in ChooseLeaf or the split changes.
"""

from collections.abc import Iterable

Box = tuple[float, float, float, float, float, float]


# ---------------------------------------------------------------- box helpers
def point_box(p) -> Box:
    x, y, t = (float(v) for v in p)
    return (x, y, t, x, y, t)  # the tuple reuses the same 3 float objects


def union(a: Box, b: Box) -> Box:
    return (
        a[0] if a[0] < b[0] else b[0],
        a[1] if a[1] < b[1] else b[1],
        a[2] if a[2] < b[2] else b[2],
        a[3] if a[3] > b[3] else b[3],
        a[4] if a[4] > b[4] else b[4],
        a[5] if a[5] > b[5] else b[5],
    )


def mbr(boxes: Iterable[Box]) -> Box:
    it = iter(boxes)
    out = next(it)
    for b in it:
        out = union(out, b)
    return out


def volume(b: Box) -> float:
    return (b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2])


def intersects(a: Box, q: Box) -> bool:
    return a[0] <= q[3] and q[0] <= a[3] and a[1] <= q[4] and q[1] <= a[4] and a[2] <= q[5] and q[2] <= a[5]


def contains(q: Box, a: Box) -> bool:
    """True when box ``a`` lies inside box ``q`` (closed on both ends)."""
    return q[0] <= a[0] and a[3] <= q[3] and q[1] <= a[1] and a[4] <= q[4] and q[2] <= a[2] and a[5] <= q[5]


# ---------------------------------------------------------------- tree
class Node:
    __slots__ = ("leaf", "boxes", "children")

    def __init__(self, leaf: bool):
        self.leaf = leaf
        self.boxes: list[Box] = []
        self.children: list = []  # row ids in a leaf, Nodes otherwise


class RTree3D:
    def __init__(self, max_entries: int = 32, min_entries: int | None = None):
        if max_entries < 4:
            raise ValueError("max_entries must be at least 4")
        self.M = max_entries
        self.m = max(2, int(0.4 * max_entries)) if min_entries is None else min_entries
        if not 2 <= self.m <= self.M // 2:
            raise ValueError(f"min_entries must be in [2, {self.M // 2}], got {self.m}")
        self.root = Node(leaf=True)
        self.size = 0
        self.height = 1  # levels, leaves included

    def __len__(self) -> int:
        return self.size

    # ------------------------------------------------------------ insert
    def insert(self, point, row_id: int) -> None:
        """Add one trip: ``point`` = (lon, lat, pickup_ts), ``row_id`` identifies it."""
        sibling = self._insert(self.root, point_box(point), row_id)
        if sibling is not None:  # the root split: grow the tree by one level
            new_root = Node(leaf=False)
            new_root.boxes = [mbr(self.root.boxes), mbr(sibling.boxes)]
            new_root.children = [self.root, sibling]
            self.root = new_root
            self.height += 1
        self.size += 1

    def _insert(self, node: Node, box: Box, item) -> Node | None:
        """Insert below ``node``; returns the new sibling if ``node`` split, else None."""
        if node.leaf:
            node.boxes.append(box)
            node.children.append(item)
        else:
            i = self._choose_subtree(node, box)
            child = node.children[i]
            sibling = self._insert(child, box, item)
            if sibling is None:
                node.boxes[i] = union(node.boxes[i], box)  # AdjustTree: grow the parent's box
            else:
                node.boxes[i] = mbr(child.boxes)  # the child lost entries: recompute exactly
                node.boxes.append(mbr(sibling.boxes))
                node.children.append(sibling)
        return self._split(node) if len(node.boxes) > self.M else None

    @staticmethod
    def _choose_subtree(node: Node, box: Box) -> int:
        """Child needing the least volume enlargement; ties: smaller volume, then fewer entries."""
        best, best_key = 0, None
        for i, b in enumerate(node.boxes):
            vol = volume(b)
            key = (volume(union(b, box)) - vol, vol, len(node.children[i].boxes))
            if best_key is None or key < best_key:
                best, best_key = i, key
        return best

    def _split(self, node: Node) -> Node:
        """Guttman's quadratic split. ``node`` keeps group 1; returns a new node with group 2."""
        boxes, children = node.boxes, node.children
        s1, s2 = _pick_seeds(boxes)
        g1, g2 = [s1], [s2]
        box1, box2 = boxes[s1], boxes[s2]
        rest = [i for i in range(len(boxes)) if i != s1 and i != s2]

        while rest:
            # if one group needs every remaining entry to reach m, give it all of them
            if len(g1) + len(rest) <= self.m:
                g1 += rest
                box1 = mbr([box1] + [boxes[i] for i in rest])
                break
            if len(g2) + len(rest) <= self.m:
                g2 += rest
                box2 = mbr([box2] + [boxes[i] for i in rest])
                break
            # PickNext: the entry with the strongest preference for one group
            v1, v2 = volume(box1), volume(box2)
            best_j, best_diff, best_d = 0, -1.0, (0.0, 0.0)
            for j, i in enumerate(rest):
                d1 = volume(union(box1, boxes[i])) - v1
                d2 = volume(union(box2, boxes[i])) - v2
                if abs(d1 - d2) > best_diff:
                    best_j, best_diff, best_d = j, abs(d1 - d2), (d1, d2)
            i = rest.pop(best_j)
            d1, d2 = best_d
            if (d1, v1, len(g1)) <= (d2, v2, len(g2)):
                g1.append(i)
                box1 = union(box1, boxes[i])
            else:
                g2.append(i)
                box2 = union(box2, boxes[i])

        sibling = Node(node.leaf)
        sibling.boxes = [boxes[i] for i in g2]
        sibling.children = [children[i] for i in g2]
        node.boxes = [boxes[i] for i in g1]
        node.children = [children[i] for i in g1]
        return sibling

    # ------------------------------------------------------------ range queries
    def range_count(self, lo, hi) -> int:
        """Trips with lo <= (lon, lat, ts) <= hi on every axis."""
        q = (*map(float, lo), *map(float, hi))
        count, stack = 0, [self.root]
        while stack:
            node = stack.pop()
            if node.leaf:
                count += sum(1 for b in node.boxes if contains(q, b))
            else:
                stack.extend(c for b, c in zip(node.boxes, node.children, strict=True) if intersects(b, q))
        return count

    def range_report(self, lo, hi) -> list[int]:
        """Row ids of the trips inside the closed box [lo, hi], in no particular order."""
        q = (*map(float, lo), *map(float, hi))
        out, stack = [], [self.root]
        while stack:
            node = stack.pop()
            if node.leaf:
                out.extend(i for b, i in zip(node.boxes, node.children, strict=True) if contains(q, b))
            else:
                stack.extend(c for b, c in zip(node.boxes, node.children, strict=True) if intersects(b, q))
        return out

    # ------------------------------------------------------------ checks
    def validate(self) -> None:
        """Assert the R-tree invariants; tests call this after every batch of changes."""
        leaf_depths = set()
        count = self._validate(self.root, 1, leaf_depths, is_root=True)
        assert leaf_depths <= {self.height}, f"leaves at depths {leaf_depths}, height {self.height}"
        assert count == self.size, f"tree holds {count} entries, size says {self.size}"

    def _validate(self, node: Node, depth: int, leaf_depths: set, is_root: bool) -> int:
        n = len(node.boxes)
        assert n == len(node.children)
        assert n <= self.M, f"node with {n} > M entries"
        if not is_root:
            assert n >= self.m, f"node with {n} < m entries"
        elif not node.leaf:
            assert n >= 2, "internal root needs at least 2 children"
        if node.leaf:
            leaf_depths.add(depth)
            return n
        total = 0
        for b, child in zip(node.boxes, node.children, strict=True):
            assert b == mbr(child.boxes), "parent box is not the exact MBR of its child"
            total += self._validate(child, depth + 1, leaf_depths, is_root=False)
        return total


def _pick_seeds(boxes: list[Box]) -> tuple[int, int]:
    """The pair wasting the most volume if put together: max vol(J) - vol(a) - vol(b)."""
    best, best_d = (0, 1), None
    vols = [volume(b) for b in boxes]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            d = volume(union(boxes[i], boxes[j])) - vols[i] - vols[j]
            if best_d is None or d > best_d:
                best, best_d = (i, j), d
    return best
