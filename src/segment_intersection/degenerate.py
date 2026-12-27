"""How often each degenerate case of Task 4 occurs in the real trips: the numbers behind the degenerate-case list.

Bentley-Ottmann is usually described for segments in general position. The taxi trips are not, and this module
counts by how much, per sample size:

* input cases (the oracle already handles them): zero-length segments, vertical segments, shared endpoints,
  identical trips, collinear overlaps, T-junctions;
* sweep cases: events at the same x (the sweep must order them), points where three or more segments meet (one
  event must reorder a whole group), and crossing points whose coordinates are not whole millimetres (the sweep
  must compare them exactly, as fractions).

Per-segment counts are cheap and run at every size. Pair counts classify all n (n - 1) / 2 pairs with the oracle,
counting kinds without storing the pairs, so memory stays small even at 20k segments. Counts that need every
meeting point (event ties with crossings, multi-segment points, fractional points) keep one entry per point, so
they run only up to ``--point-limit`` segments (default 5k).

Usage (needs data/trips_clean.parquet, see the README):
    python -m segment_intersection.degenerate                  # 1k ... 20k, a few minutes
    python -m segment_intersection.degenerate --sizes 1000 2000
"""

import argparse
import time
from collections import Counter
from math import gcd

from .oracle import COLUMNS, CROSS, ENDPOINT, KINDS, NONE, OVERLAP, TOUCH, _candidate_pairs, as_segments, classify

Point = tuple[int, int, int]  # (x * d, y * d, d), reduced, d > 0: an exact rational point


# ---------------------------------------------------------------- per segment
def segment_stats(segments) -> dict[str, int]:
    """Counts that need no pairs: zero-length, vertical, shared endpoint locations, identical pairs, x ties."""
    segs = as_segments(segments)
    zero = sum(1 for x1, y1, x2, y2 in segs if (x1, y1) == (x2, y2))
    vertical = sum(1 for x1, y1, x2, y2 in segs if x1 == x2 and y1 != y2)

    owners = Counter()  # endpoint location -> number of segments that have it as an endpoint
    for x1, y1, x2, y2 in segs:
        for p in {(x1, y1), (x2, y2)}:
            owners[p] += 1
    shared = sum(1 for m in owners.values() if m >= 2)

    same = Counter(tuple(sorted(((x1, y1), (x2, y2)))) for x1, y1, x2, y2 in segs)
    identical = sum(m * (m - 1) // 2 for m in same.values())

    return {
        "zero_length": zero,
        "vertical": vertical,
        "shared_endpoint_locations": shared,
        "identical_pairs": identical,
        "endpoint_events_at_shared_x": _events_at_shared_x(_endpoint_event_xs(segs)),
    }


def _endpoint_event_xs(segs) -> Counter:
    """x of every start and end event: two per segment, one for a zero-length segment."""
    xs = Counter()
    for x1, y1, x2, y2 in segs:
        xs[(x1, 1)] += 1  # x as a fraction (numerator, denominator)
        if (x1, y1) != (x2, y2):
            xs[(x2, 1)] += 1
    return xs


def _events_at_shared_x(xs: Counter) -> int:
    """Number of events whose x is also the x of another event."""
    return sum(m for m in xs.values() if m >= 2)


# ---------------------------------------------------------------- per pair
def _reduce(xn: int, yn: int, d: int) -> Point:
    if d < 0:
        xn, yn, d = -xn, -yn, -d
    g = gcd(gcd(xn, yn), d)
    return xn // g, yn // g, d // g


def meeting_point(s, t, kind: str) -> Point:
    """The exact point where ``s`` and ``t`` meet, for kind ``CROSS``, ``ENDPOINT`` or ``TOUCH``."""
    a, b, c, d = (s[0], s[1]), (s[2], s[3]), (t[0], t[1]), (t[2], t[3])
    if kind == CROSS:
        rx, ry = b[0] - a[0], b[1] - a[1]
        wx, wy = d[0] - c[0], d[1] - c[1]
        den = rx * wy - ry * wx  # not 0: the segments are not parallel
        num = (c[0] - a[0]) * wy - (c[1] - a[1]) * wx  # point = a + (num / den) (b - a)
        return _reduce(a[0] * den + rx * num, a[1] * den + ry * num, den)
    if kind == ENDPOINT:
        p = a if a in (c, d) else b
        return p[0], p[1], 1
    if kind == TOUCH:  # an endpoint of one segment that lies on the other
        for p, seg in ((a, t), (b, t), (c, s), (d, s)):
            if classify((*p, *p), seg) != NONE:
                return p[0], p[1], 1
    raise ValueError(f"no single meeting point for kind {kind!r}")


def pair_stats(segments, points: bool = True) -> dict[str, int]:
    """k and the number of pairs of each kind; with ``points``, also the counts that need every meeting point."""
    segs = as_segments(segments)
    kinds = Counter()
    at = {}  # meeting point -> (i, j) for the first pair seen there, then the set of segments through it
    crossings = set()  # distinct points where two segments cross
    for i, j in _candidate_pairs(segs):
        kind = classify(segs[i], segs[j])
        if kind == NONE:
            continue
        kinds[kind] += 1
        if points and kind != OVERLAP:
            p = meeting_point(segs[i], segs[j], kind)
            if kind == CROSS:
                crossings.add(p)
            seen = at.get(p)
            if seen is None:
                at[p] = (i, j)
            else:
                at[p] = (set(seen) if isinstance(seen, tuple) else seen) | {i, j}

    out = {"k": sum(kinds.values())} | {f"{kind}_pairs": kinds[kind] for kind in KINDS}
    if points:
        multi = [s for s in at.values() if isinstance(s, set)]  # two pairs at one point: 3+ segments
        # The sweep has one event per point: a crossing at an endpoint is part of that endpoint's event.
        endpoints = {p for x1, y1, x2, y2 in segs for p in ((x1, y1), (x2, y2))}
        xs = _endpoint_event_xs(segs)
        for xn, yn, den in crossings:
            if den != 1 or (xn, yn) not in endpoints:
                g = gcd(xn, den)
                xs[(xn // g, den // g)] += 1
        out |= {
            "points_with_3plus_segments": len(multi),
            "max_segments_through_a_point": max((len(s) for s in multi), default=2 if at else 0),
            "crossing_points": len(crossings),
            "fractional_crossing_points": sum(1 for p in crossings if p[2] != 1),
            "all_events_at_shared_x": _events_at_shared_x(xs),
        }
    return out


# ---------------------------------------------------------------- run on the real data
ROWS = [  # (case number for the report, label, key)
    ("1", "zero-length segments", "zero_length"),
    ("2", "vertical segments", "vertical"),
    ("3", "endpoint locations shared by 2+ segments", "shared_endpoint_locations"),
    ("3", "pairs meeting only at a shared endpoint", "endpoint_pairs"),
    ("4", "identical pairs", "identical_pairs"),
    ("5", "collinear overlapping pairs (identical included)", "overlap_pairs"),
    ("6", "T-junction pairs", "touch_pairs"),
    ("7", "events at an x shared with another event (endpoints only)", "endpoint_events_at_shared_x"),
    ("7", "events at an x shared with another event (with crossings)", "all_events_at_shared_x"),
    ("8", "points where 3+ segments meet", "points_with_3plus_segments"),
    ("8", "most segments through one point", "max_segments_through_a_point"),
    ("9", "distinct crossing points", "crossing_points"),
    ("9", "... of them not on the millimetre grid", "fractional_crossing_points"),
    ("", "k (intersecting pairs)", "k"),
    ("", "proper crossings", "cross_pairs"),
]


def stats(segments, points: bool = True) -> dict[str, int]:
    return segment_stats(segments) | pair_stats(segments, points)


def main(argv=None) -> None:
    from common import config
    from common.data import load_trips

    from .oracle import segments_from_trips

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=list(config.SEGMENT_BENCH_SIZES))
    parser.add_argument("--point-limit", type=int, default=5_000, help="largest n for the per-point counts")
    args = parser.parse_args(argv)

    sizes = sorted(args.sizes)
    segs = segments_from_trips(load_trips(max(sizes), columns=COLUMNS))
    results = {}
    for n in sizes:
        t0 = time.perf_counter()
        results[n] = stats(segs[:n], points=n <= args.point_limit)  # nested samples: each a prefix of the next
        print(f"n = {n:,}: {time.perf_counter() - t0:.1f} s", flush=True)

    print("\n| # | Case | " + " | ".join(f"n = {n:,}" for n in sizes) + " |")
    print("|---|---|" + "---:|" * len(sizes))
    for case, label, key in ROWS:
        cells = [f"{results[n][key]:,}" if key in results[n] else "-" for n in sizes]
        print(f"| {case} | {label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
