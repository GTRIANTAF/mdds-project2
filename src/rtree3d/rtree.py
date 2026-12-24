"""3D R-tree (Guttman 1984) on (longitude, latitude, pickup_ts), written from scratch.

Layout
* A box (MBR) is a flat tuple ``(x_lo, y_lo, t_lo, x_hi, y_hi, t_hi)``; a point is a
  box with lo == hi, so leaves and internal nodes share the same box code.
* A node holds two parallel lists: ``boxes[i]`` is the MBR of ``children[i]``.
  In a leaf, ``children[i]`` is the trip's row id; otherwise it is a child Node.
* Capacity: at most ``M`` entries per node, at least ``m`` (except the root).
* ``row_ids`` is the set of row ids in the tree. It is not part of the structure: it only lets
  ``insert`` and ``bulk_load`` refuse a trip that is already there (~64 MB on all trips).

Insert = ChooseLeaf (least volume enlargement) + quadratic split + adjust the MBRs on
the way back up. Raw degrees and seconds are fine: rescaling an axis multiplies every
volume by the same constant, so no choice in ChooseLeaf or the split changes.

Delete = FindLeaf (follow every child whose box contains the point, match the row id)
+ CondenseTree: walking back up, a node left with fewer than m entries is cut out and
its entries are inserted again at their own level; the other boxes on the path shrink
to fit. A root left with one child is replaced by that child. Update = delete + insert.

Bulk load = STR (Sort-Tile-Recursive, Leutenegger et al. 1997): sort by longitude into
S slabs, each slab by latitude into S runs, each run by time, and cut into full nodes
of M; then the same on the node boxes' centres, one level up, until one node is left.
"""

import math
from collections.abc import Iterable

import numpy as np

Box = tuple[float, float, float, float, float, float]


# ---------------------------------------------------------------- box helpers
def point_box(p) -> Box:
    """Zero-size box at ``p`` = (lon, lat, pickup_ts). ValueError unless 3 finite coordinates."""
    c = tuple(float(v) for v in p)
    if len(c) != 3 or not (math.isfinite(c[0]) and math.isfinite(c[1]) and math.isfinite(c[2])):
        raise ValueError(f"a point needs 3 finite coordinates (lon, lat, pickup_ts), got {c}")
    return c + c  # the tuple reuses the same 3 float objects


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
        self.row_ids: set[int] = set()  # a row id is in the tree at most once

    def __len__(self) -> int:
        return self.size

    # ------------------------------------------------------------ insert
    def insert(self, point, row_id: int) -> None:
        """Add one trip: ``point`` = (lon, lat, pickup_ts), ``row_id`` identifies it.

        ValueError, and no change, if the point is not 3 finite coordinates or ``row_id`` is
        already in the tree.
        """
        box, row_id = point_box(point), int(row_id)
        if row_id in self.row_ids:
            raise ValueError(f"trip {row_id} is already in the tree")
        self._insert_entry(box, row_id, level=0)
        self.row_ids.add(row_id)
        self.size += 1

    def _insert_entry(self, box: Box, item, level: int) -> None:
        """Put one entry into a node ``level`` levels above the leaves (0 = a leaf entry)."""
        sibling = self._insert(self.root, box, item, self.height - 1 - level)
        if sibling is not None:  # the root split: grow the tree by one level
            new_root = Node(leaf=False)
            new_root.boxes = [mbr(self.root.boxes), mbr(sibling.boxes)]
            new_root.children = [self.root, sibling]
            self.root = new_root
            self.height += 1

    def _insert(self, node: Node, box: Box, item, steps: int) -> Node | None:
        """Insert ``steps`` levels below ``node``; returns the new sibling if ``node`` split, else None."""
        if steps == 0:
            node.boxes.append(box)
            node.children.append(item)
        else:
            i = self._choose_subtree(node, box)
            child = node.children[i]
            sibling = self._insert(child, box, item, steps - 1)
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

    # ------------------------------------------------------------ delete / update
    def delete(self, point, row_id: int) -> None:
        """Remove the trip ``row_id`` stored at ``point``. KeyError, and no change, if it is not there."""
        box, row_id = point_box(point), int(row_id)
        path: list[tuple[Node, int]] = []  # (internal node, index of the child taken), root first
        found = self._find_leaf(self.root, box, row_id, path) if row_id in self.row_ids else None
        if found is None:
            raise KeyError((tuple(box[:3]), row_id))
        leaf, j = found
        del leaf.boxes[j], leaf.children[j]
        self._condense(leaf, path)
        self.row_ids.remove(row_id)
        self.size -= 1

    def _find_leaf(self, node: Node, box: Box, row_id, path: list) -> tuple[Node, int] | None:
        """Depth-first search for the leaf entry (box, row_id); fills ``path`` on success."""
        if node.leaf:
            for j, rid in enumerate(node.children):
                if rid == row_id and node.boxes[j] == box:
                    return node, j
            return None
        for i, b in enumerate(node.boxes):
            if contains(b, box):  # boxes overlap, so the point may sit below several children
                path.append((node, i))
                found = self._find_leaf(node.children[i], box, row_id, path)
                if found is not None:
                    return found
                path.pop()
        return None

    def _condense(self, node: Node, path: list[tuple[Node, int]]) -> None:
        """Guttman's CondenseTree, from the leaf that lost an entry up to the root."""
        orphans: list[tuple[int, Node]] = []  # (level of the cut-out node, the node)
        level = 0
        for parent, i in reversed(path):
            if len(node.boxes) < self.m:  # underflow: cut the node out, keep its entries for later
                del parent.boxes[i], parent.children[i]
                orphans.append((level, node))
            else:  # the node lost an entry somewhere below: shrink its box to fit exactly
                parent.boxes[i] = mbr(node.boxes)
            node, level = parent, level + 1
        # Put the orphans' entries back at their own level: leaf entries into leaves, subtrees
        # one level up, so every leaf stays at the same depth. Done before shortening the root,
        # so a node at each orphan's level still exists.
        for level, orphan in orphans:
            for b, child in zip(orphan.boxes, orphan.children, strict=True):
                self._insert_entry(b, child, level)
        while not self.root.leaf and len(self.root.children) == 1:  # a root with one child is useless
            self.root = self.root.children[0]
            self.height -= 1

    def update(self, point, row_id: int, new_point) -> None:
        """Move a trip to ``new_point``: delete + insert.

        No change on error: KeyError if the trip is not there, ValueError if ``new_point`` is not
        3 finite coordinates (checked before the delete).
        """
        point_box(new_point)
        self.delete(point, row_id)
        self.insert(new_point, row_id)  # cannot fail: the point is valid and the id was just removed

    # ------------------------------------------------------------ STR bulk load
    @classmethod
    def bulk_load(
        cls, points, row_ids=None, max_entries: int = 32, min_entries: int | None = None, fill: float = 1.0
    ) -> "RTree3D":
        """Tree of ``points`` (shape (n, 3)) packed with STR; trip ``i`` gets ``row_ids[i]`` (default ``i``).

        With ``fill=1`` nodes are full (M entries) except at the end of each level, so the tree is
        as low as it can be: ceil(n / M) leaves and height ceil(log_M n). Cost: O(n log n) for the
        sorts. Full nodes make the first inserts afterwards split at every level; ``fill`` < 1
        (e.g. 0.7) packs ``fill * M`` entries per node and leaves room for them.
        ValueError if a coordinate is NaN or infinite or a row id is repeated.
        """
        if not 0 < fill <= 1:
            raise ValueError("fill must be in (0, 1]")
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"points must have shape (n, 3), got {pts.shape}")
        if not np.isfinite(pts).all():
            raise ValueError("every coordinate must be finite (no NaN or inf)")
        rid = np.arange(len(pts)) if row_ids is None else np.asarray(row_ids)
        if rid.ndim != 1 or len(rid) != len(pts):
            raise ValueError("row_ids must have one id per point")
        ids = rid.astype(np.int64).tolist()  # Python ints, like the ids insert stores
        id_set = set(ids)
        if len(id_set) != len(ids):
            raise ValueError("row ids must be unique")
        tree = cls(max_entries, min_entries)
        tree.row_ids = id_set
        if len(pts) == 0:
            return tree
        cap = max(tree.m, min(tree.M, int(fill * tree.M)))  # entries per packed node

        # leaf level: entries are the points themselves
        boxes = [(x, y, t, x, y, t) for x, y, t in pts.tolist()]
        items: list = ids
        centres = pts
        leaf, height = True, 1
        while True:
            groups = _str_groups(centres, cap, tree.m, tree.M)
            nodes = []
            for g in groups:
                node = Node(leaf)
                node.boxes = [boxes[k] for k in g]
                node.children = [items[k] for k in g]
                nodes.append(node)
            if len(nodes) == 1:
                break
            boxes = [mbr(n.boxes) for n in nodes]
            items = nodes
            b = np.array(boxes)
            centres = (b[:, :3] + b[:, 3:]) / 2
            leaf, height = False, height + 1
        tree.root, tree.height, tree.size = nodes[0], height, len(pts)
        return tree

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
        leaf_depths: set[int] = set()
        ids: list[int] = []
        count = self._validate(self.root, 1, leaf_depths, ids, is_root=True)
        assert leaf_depths <= {self.height}, f"leaves at depths {leaf_depths}, height {self.height}"
        assert count == self.size, f"tree holds {count} entries, size says {self.size}"
        assert len(self.row_ids) == count and set(ids) == self.row_ids, "row_ids does not match the leaves"

    def _validate(self, node: Node, depth: int, leaf_depths: set, ids: list, is_root: bool) -> int:
        n = len(node.boxes)
        assert n == len(node.children)
        assert n <= self.M, f"node with {n} > M entries"
        if not is_root:
            assert n >= self.m, f"node with {n} < m entries"
        elif not node.leaf:
            assert n >= 2, "internal root needs at least 2 children"
        if node.leaf:
            leaf_depths.add(depth)
            ids.extend(node.children)
            return n
        total = 0
        for b, child in zip(node.boxes, node.children, strict=True):
            assert b == mbr(child.boxes), "parent box is not the exact MBR of its child"
            total += self._validate(child, depth + 1, leaf_depths, ids, is_root=False)
        return total


def _icbrt_ceil(n: int) -> int:
    """Smallest s with s**3 >= n (exact; a float cube root can be off by one)."""
    s = max(1, round(n ** (1 / 3)))
    while s**3 < n:
        s += 1
    while s > 1 and (s - 1) ** 3 >= n:
        s -= 1
    return s


def _isqrt_ceil(n: int) -> int:
    s = math.isqrt(n)
    return s if s * s >= n else s + 1


def _str_groups(centres: np.ndarray, M: int, m: int, max_entries: int | None = None) -> list[list[int]]:
    """STR: the indices of ``centres`` (shape (k, 3)) cut into groups of ``M`` (the packing size), one per node.

    Slabs and runs hold a whole number of full groups, so only the very last group can be short.
    If it has fewer than m entries it joins the group before it when the two fit in one node
    (``max_entries``, default M); otherwise the two share their entries evenly, and as they hold
    more than max_entries >= 2m entries, both halves get at least m.
    """
    max_entries = M if max_entries is None else max_entries
    k = len(centres)
    pages = -(-k // M)  # nodes needed at this level
    slabs = _icbrt_ceil(pages)
    slab_size = -(-pages // slabs) * M  # entries per slab, a multiple of M
    order: list[int] = []
    by_x = np.argsort(centres[:, 0], kind="stable")
    for s in range(0, k, slab_size):
        slab = by_x[s : s + slab_size]
        slab = slab[np.argsort(centres[slab, 1], kind="stable")]
        slab_pages = -(-len(slab) // M)
        run_size = -(-slab_pages // _isqrt_ceil(slab_pages)) * M
        for r in range(0, len(slab), run_size):
            run = slab[r : r + run_size]
            order.extend(run[np.argsort(centres[run, 2], kind="stable")].tolist())
    groups = [order[i : i + M] for i in range(0, k, M)]
    if len(groups) > 1 and len(groups[-1]) < m:
        both = groups[-2] + groups[-1]
        if len(both) <= max_entries:
            groups[-2:] = [both]
        else:
            half = len(both) // 2
            groups[-2:] = [both[:half], both[half:]]
    return groups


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
