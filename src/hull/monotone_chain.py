"""Convex hull by Andrew's monotone chain (1979), written from scratch.

CH(P1), P1 = {(trip_duration, passenger_count)}:
1. sort the points by (x, y);
2. scan them left to right and keep the lower chain: while the last two kept points and the new one do not make
   a left turn, drop the last kept point. The upper chain is the same scan from right to left;
3. the two chains joined are the hull, counter-clockwise.

Cost: O(n log n) for the sort. The scans are O(n), since each point is added once and dropped at most once per
chain. Memory is O(n).

Ties: passenger_count has 9 values, so P1 is full of duplicates and of collinear points.
* A turn of exactly 0 also drops the middle point, so only true corners stay, never points inside an edge.
* Of several trips at the same corner, the one with the smallest row id is returned. Equal points are merged
  after the sort, so the scans only see distinct points (26,166 of the 1,457,690 trips).
Both coordinates are integers and Python integers do not overflow, so every turn test is exact.
"""

import numpy as np

COLUMNS = ["trip_duration", "passenger_count"]  # P1


def cross(o, a, b) -> int:
    """> 0 when o -> a -> b turns left, < 0 when it turns right, 0 when the three are collinear."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _chain(points) -> list[tuple[int, int, int]]:
    """Left-turning chain through ``points``, which are ``(x, y, row_id)`` in sweep order."""
    chain = []
    for p in points:
        while len(chain) >= 2 and cross(chain[-2], chain[-1], p) <= 0:
            chain.pop()
        chain.append(p)
    return chain


def convex_hull(points) -> list[int]:
    """Row ids of the hull vertices of integer ``points`` (shape (n, 2)).

    Counter-clockwise from the leftmost (then lowest) point. Fewer than 3 ids when the points are all
    equal (1 id) or all on one line (its 2 ends).
    """
    pts = np.asarray(points)
    if pts.size == 0:
        return []
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points must have shape (n, 2), got {pts.shape}")
    if not np.issubdtype(pts.dtype, np.integer):
        raise ValueError("points must be integers, so that the turn tests are exact")
    x, y = pts[:, 0].astype(np.int64), pts[:, 1].astype(np.int64)

    order = np.lexsort((y, x))  # by x, then y; stable, so equal points stay in row order
    x, y = x[order], y[order]
    first = np.ones(len(order), dtype=bool)  # first trip of each group of equal points
    first[1:] = (x[1:] != x[:-1]) | (y[1:] != y[:-1])
    rows = list(zip(x[first].tolist(), y[first].tolist(), order[first].tolist(), strict=True))
    if len(rows) == 1:
        return [rows[0][2]]

    lower, upper = _chain(rows), _chain(reversed(rows))
    return [p[2] for p in lower[:-1] + upper[:-1]]  # each chain ends where the other starts
