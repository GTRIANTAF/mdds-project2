"""Brute-force oracle for 3D orthogonal range queries: a linear scan.

Every R-tree test compares against these. A box is closed on both ends:
a point p is inside when lo[i] <= p[i] <= hi[i] for every axis i.

Points are identified by row id, not coordinates (some trips share an exact point).
Raw degrees/seconds are fine for volume-based splits and STR; R* margins or kNN need an explicit scale.
"""

import numpy as np


def range_mask(points: np.ndarray, lo, hi) -> np.ndarray:
    """Boolean mask of the rows of ``points`` (shape (n, 3)) inside [lo, hi]."""
    lo = np.asarray(lo)
    hi = np.asarray(hi)
    return np.all((points >= lo) & (points <= hi), axis=1)


def range_count(points: np.ndarray, lo, hi) -> int:
    return int(range_mask(points, lo, hi).sum())


def range_report(points: np.ndarray, lo, hi) -> np.ndarray:
    """Sorted row indices of the points inside [lo, hi]."""
    return np.flatnonzero(range_mask(points, lo, hi))
