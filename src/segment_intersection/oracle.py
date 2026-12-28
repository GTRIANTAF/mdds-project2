"""Brute-force segment intersection for Task 4: the ground truth Bentley-Ottmann is tested against.

Each trip is the straight segment from its pickup to its dropoff point, in UTM 18N integer millimetres
(``pickup_x/y``, ``dropoff_x/y`` through ``common.geo.to_int_mm``). Segments are not road paths.

Rules (closed segments, like every interval and box in the project):

* Two segments intersect when they share at least one point. Touching counts: two trips that start at the same
  point intersect, and so does a trip that ends in the middle of another one.
* A zero-length trip (``zero_length``, pickup == dropoff) is a point. It intersects every segment through it.
* Every pair is classified as exactly one of
  - ``CROSS``: the segments cross at a single point inside both of them (the general case);
  - ``ENDPOINT``: they share an endpoint and nothing else;
  - ``TOUCH``: an endpoint of one lies inside the other (a T-junction), and they share nothing else;
  - ``OVERLAP``: collinear and sharing a piece of positive length (identical trips included);
  - ``NONE``: no common point.

Every test is exact: coordinates are Python ints, so cross products never round and never overflow. A rounding
error flips the sign of a cross product close to 0, and on this data such cases are common (shared endpoints,
collinear trips along the street grid, zero-length trips).

Trips are identified by row id (``load_trips(n)`` row ``i``), never by their coordinates: some trips share both
endpoints. A pair is ``(i, j)`` with ``i < j``.

Cost: all n (n - 1) / 2 pairs, O(n^2) time, O(n + k) memory for k intersecting pairs. A bounding-box test rejects
most pairs before the orientation tests, which changes only the constant. Only for samples of a few thousand
trips; it is also the baseline the sweep is timed against, and both are pure Python, so the comparison is fair.

Usage (needs data/trips_clean.parquet, see the README):
    python -m segment_intersection.oracle --n 2000
"""

import argparse
import time
from collections import Counter

import numpy as np

COLUMNS = ["pickup_x", "pickup_y", "dropoff_x", "dropoff_y"]

NONE = "none"
CROSS = "cross"
ENDPOINT = "endpoint"
TOUCH = "touch"
OVERLAP = "overlap"
KINDS = (CROSS, ENDPOINT, TOUCH, OVERLAP)  # the kinds that count as an intersection

Point = tuple[int, int]
Segment = tuple[int, int, int, int]  # (x1, y1, x2, y2)


# ---------------------------------------------------------------- input
def as_segments(segments) -> list[Segment]:
    """Segments ``(x1, y1, x2, y2)`` as tuples of Python ints, from an integer array-like of shape (n, 4).

    Floats are refused: snap metres to millimetres with ``common.geo.to_int_mm`` first (or use
    :func:`segments_from_trips`), so that every orientation test is exact.
    """
    arr = np.asarray(segments)
    if arr.size == 0:
        return []
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"segments must have shape (n, 4), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("segments must be integers (millimetres): use common.geo.to_int_mm")
    return [tuple(s) for s in arr.tolist()]


def segments_from_trips(trips) -> np.ndarray:
    """int64 array (n, 4) of ``(pickup_x, pickup_y, dropoff_x, dropoff_y)`` in millimetres; row i is trip i."""
    from common.geo import to_int_mm

    return np.column_stack([to_int_mm(trips[c].to_numpy()) for c in COLUMNS]).astype(np.int64)


# ---------------------------------------------------------------- predicates
def orient(p: Point, q: Point, r: Point) -> int:
    """+1 if ``r`` is left of the directed line p -> q, -1 if right, 0 if the three points are collinear.

    The sign of the cross product (q - p) x (r - p). When p == q every r counts as collinear.
    """
    cross = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return (cross > 0) - (cross < 0)


def on_segment(p: Point, q: Point, r: Point) -> bool:
    """For ``r`` collinear with p and q: True when ``r`` lies on the closed segment pq (inside its bounding box)."""
    return min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])


def classify(s: Segment, t: Segment) -> str:
    """How the closed segments ``s`` and ``t`` meet: ``NONE``, ``CROSS``, ``ENDPOINT``, ``TOUCH`` or ``OVERLAP``."""
    a, b = (s[0], s[1]), (s[2], s[3])
    c, d = (t[0], t[1]), (t[2], t[3])
    o1, o2 = orient(c, d, a), orient(c, d, b)  # sides of a and b relative to line cd
    o3, o4 = orient(a, b, c), orient(a, b, d)  # sides of c and d relative to line ab

    if o1 == o2 == o3 == o4 == 0:
        # All four points on one line (a zero-length segment counts as on any line through it). Points on a line
        # are ordered by (x, y), also for vertical lines, so the common part is [max of the starts, min of the ends].
        lo = max(min(a, b), min(c, d))
        hi = min(max(a, b), max(c, d))
        if lo > hi:
            return NONE
        if lo < hi:
            return OVERLAP
        return ENDPOINT if lo in (c, d) and lo in (a, b) else TOUCH

    if o1 * o2 < 0 and o3 * o4 < 0:
        return CROSS  # each segment has the other's endpoints strictly on both sides

    meets = (
        (o1 == 0 and on_segment(c, d, a))
        or (o2 == 0 and on_segment(c, d, b))
        or (o3 == 0 and on_segment(a, b, c))
        or (o4 == 0 and on_segment(a, b, d))
    )
    if not meets:
        return NONE
    # Not all collinear, so they meet in exactly one point, an endpoint of at least one segment.
    return ENDPOINT if a in (c, d) or b in (c, d) else TOUCH


def segments_intersect(s: Segment, t: Segment) -> bool:
    """True when the closed segments ``s`` and ``t`` share at least one point."""
    return classify(s, t) != NONE


# ---------------------------------------------------------------- all pairs
def _candidate_pairs(segs: list[Segment]):
    """Every pair ``(i, j)``, i < j, whose bounding boxes overlap (closed boxes, so touching boxes count)."""
    boxes = [(min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)) for x1, y1, x2, y2 in segs]
    for i, (ax0, ax1, ay0, ay1) in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            bx0, bx1, by0, by1 = boxes[j]
            if bx0 <= ax1 and ax0 <= bx1 and by0 <= ay1 and ay0 <= by1:
                yield i, j


def classify_pairs(segments) -> dict[tuple[int, int], str]:
    """``{(i, j): kind}`` for every intersecting pair, i < j, with kind one of ``KINDS``. O(n^2)."""
    segs = as_segments(segments)
    out = {}
    for i, j in _candidate_pairs(segs):
        kind = classify(segs[i], segs[j])
        if kind != NONE:
            out[i, j] = kind
    return out


def intersecting_pairs(segments) -> list[tuple[int, int]]:
    """Sorted list of the pairs ``(i, j)``, i < j, of segments that share at least one point. O(n^2)."""
    return sorted(classify_pairs(segments))


def count_intersections(segments) -> int:
    """k, the number of intersecting pairs, counted without storing them: O(n) memory. O(n^2) time."""
    segs = as_segments(segments)
    return sum(1 for i, j in _candidate_pairs(segs) if classify(segs[i], segs[j]) != NONE)


# ---------------------------------------------------------------- run on the real data
def main(argv=None) -> None:
    from common.data import load_trips

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=2_000, help="trips to load (seeded sample, default 2k)")
    args = parser.parse_args(argv)

    trips = load_trips(args.n, columns=COLUMNS + ["zero_length"])
    segs = segments_from_trips(trips)
    print(f"{len(segs):,} segments, {int(trips['zero_length'].sum()):,} of them zero-length")

    t0 = time.perf_counter()
    pairs = classify_pairs(segs)
    elapsed = time.perf_counter() - t0
    n = len(segs)
    print(f"k = {len(pairs):,} intersecting pairs out of {n * (n - 1) // 2:,}, in {elapsed:.2f} s")
    kinds = Counter(pairs.values())
    for kind in KINDS:
        print(f"  {kind:<8} {kinds[kind]:>10,}")


if __name__ == "__main__":
    main()
