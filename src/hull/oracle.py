"""Brute-force convex hull: the ground truth the monotone chain is tested against.

A pair of distinct points (p, q) is a hull edge, walked counter-clockwise, when every other point lies strictly
to its left or on the segment pq itself. The hull vertices are the end points of those edges. Points in the
middle of an edge are not vertices. O(n^3): only for small inputs.
"""

import numpy as np


def hull_vertices_naive(points) -> set[tuple[int, int]]:
    """Coordinates of the hull vertices of integer ``points`` (shape (n, 2))."""
    pts = [tuple(p) for p in np.unique(np.asarray(points, dtype=np.int64).reshape(-1, 2), axis=0).tolist()]
    if len(pts) <= 1:
        return set(pts)
    vertices = set()
    for p in pts:
        for q in pts:
            if p != q and all(_left_or_on_segment(p, q, r) for r in pts):
                vertices |= {p, q}
    return vertices


def _left_or_on_segment(p, q, r) -> bool:
    cross = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    if cross != 0:
        return cross > 0
    # collinear: between p and q (dot product of r-p and r-q is <= 0 exactly there)
    return (r[0] - p[0]) * (r[0] - q[0]) + (r[1] - p[1]) * (r[1] - q[1]) <= 0


def contains_all(hull, points) -> bool:
    """True when every point is inside or on the counter-clockwise polygon ``hull`` (>= 3 vertices). O(n h)."""
    hull, pts = np.asarray(hull, dtype=np.int64), np.asarray(points, dtype=np.int64)
    for p, q in zip(hull, np.roll(hull, -1, axis=0), strict=True):
        if ((q[0] - p[0]) * (pts[:, 1] - p[1]) - (q[1] - p[1]) * (pts[:, 0] - p[0]) < 0).any():
            return False
    return True
