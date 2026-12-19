"""Seeded query workloads for the bench scripts (seed: ``config.QUERY_SEED``); boxes and windows are closed."""

import numpy as np

from . import config


def _rng(seed):
    return np.random.default_rng(config.QUERY_SEED if seed is None else seed)


def boxes_for_selectivity(points, selectivity: float, q: int = config.QUERIES_PER_BATCH, seed=None, scale=None):
    """``q`` boxes ``(lo, hi)``, each centred on a random point and holding ``round(selectivity * n)`` points
    (a few more when points tie at the box edge).

    ``scale`` sets the box shape per axis (default: each axis' range). Generate once from all trips and reuse for
    every n: the nested samples are uniform subsets, so a box holds about ``selectivity * n`` trips of any sample.
    """
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[:, None] if pts.ndim == 1 else pts
    if not 0 < selectivity <= 1:
        raise ValueError("selectivity must be in (0, 1]")
    k = max(1, round(selectivity * len(pts)))
    scale = np.ptp(pts, axis=0) if scale is None else np.asarray(scale, dtype=np.float64)
    scaled = pts / np.where(scale > 0, scale, 1.0)

    boxes = []
    for c in _rng(seed).choice(len(pts), size=q, replace=len(pts) < q):
        dist = np.max(np.abs(scaled - scaled[c]), axis=1)  # L-infinity distance in scaled units
        nearest = np.argpartition(dist, k - 1)[:k]
        lo, hi = pts[nearest].min(axis=0), pts[nearest].max(axis=0)  # exact coordinates: no rounding loss
        half = dist[nearest].max() * scale
        lo, hi = np.minimum(lo, pts[c] - half), np.maximum(hi, pts[c] + half)
        boxes.append((tuple(lo.tolist()), tuple(hi.tolist())))
    return boxes


def sample_values(values, q: int = config.QUERIES_PER_BATCH, seed=None) -> list:
    """``q`` values drawn from the data, e.g. stabbing times from ``pickup_ts``."""
    values = np.asarray(values)
    return values[_rng(seed).choice(len(values), size=q, replace=len(values) < q)].tolist()


def windows(starts, width: float, q: int = config.QUERIES_PER_BATCH, seed=None) -> list[tuple]:
    """``q`` windows ``(t, t + width)`` with ``t`` drawn from ``starts``."""
    return [(t, t + width) for t in sample_values(starts, q, seed)]


def random_ids(n: int, k: int, seed=None) -> np.ndarray:
    """``k`` distinct row ids out of ``range(n)``, e.g. the trips to delete."""
    if k > n:
        raise ValueError(f"cannot pick {k} distinct ids out of {n}")
    return _rng(seed).choice(n, size=k, replace=False)
