"""Divide & conquer skyline (Kung, Luccio and Preparata 1975; the D&C of Borzsonyi et al., ICDE 2001).

1. Sort the points lexicographically (first axis, then the others as tie-breaks).
2. Split the sorted list in half, compute the skyline of each half recursively.
3. Merge: no point of the right half can dominate one of the left half (a dominating
   point comes earlier in lexicographic order), so the left skyline is kept whole and
   only the right skyline is filtered against it.

The merge compares the two skylines pair by pair, which is fast when skylines are
small (the taxi skyline has tens of points). For two dimensions it is a single
scan: after the sort, a right point is dominated iff some left skyline point has a
second coordinate at most its own (equal points excepted), which needs only the
left skyline's best second coordinate and how often that value occurs.

Cost: O(n log n) for the sort; in 2-d the merges add O(n log n), in general
O(n log n + sum over merges of |S_left| * |S_right|).
"""

import numpy as np

from .oracle import to_min_space

BLOCK = 16  # below this many points a block is solved by nested loops


def _block_skyline(points: list[tuple], ids: list[int]) -> list[int]:
    """Nested-loop skyline of a small block, ids in lexicographic order of their points."""
    keep: list[int] = []
    for i in ids:
        q = points[i]
        # earlier points are lexicographically <= q, so only they can dominate it
        if not any(points[j] != q and all(a <= b for a, b in zip(points[j], q, strict=True)) for j in keep):
            keep.append(i)
    return keep


def _merge(points: list[tuple], left: list[int], right: list[int]) -> list[int]:
    """Left skyline plus the right skyline points no left skyline point dominates."""
    if len(points[0]) == 2:
        best = min(points[j][1] for j in left)
        # left points with y == best: if one of them equals q, it does not dominate q,
        # but another left point with the same y and a smaller x does
        best_xs = {points[j][0] for j in left if points[j][1] == best}
        kept = []
        for i in right:
            x, y = points[i]
            # every left point has x' <= x
            if y < best or (y == best and best_xs == {x}):
                kept.append(i)
        return left + kept
    lp = [points[j] for j in left]
    return left + [
        i
        for i in right
        if not any(r != points[i] and all(a <= b for a, b in zip(r, points[i], strict=True)) for r in lp)
    ]


def _dnc(points: list[tuple], ids: list[int]) -> list[int]:
    if len(ids) <= BLOCK:
        return _block_skyline(points, ids)
    mid = len(ids) // 2
    return _merge(points, _dnc(points, ids[:mid]), _dnc(points, ids[mid:]))


def skyline_dnc(X, senses: list[str]) -> np.ndarray:
    """Sorted row indices of the skyline of ``X`` (shape (n, d)), the same as ``skyline_oracle``."""
    Y = to_min_space(X, senses)
    if len(Y) == 0:
        return np.empty(0, dtype=np.int64)
    order = np.lexsort([Y[:, k] for k in range(Y.shape[1] - 1, -1, -1)]).tolist()
    sky = _dnc([tuple(p) for p in Y.tolist()], order)
    return np.array(sorted(sky), dtype=np.int64)
