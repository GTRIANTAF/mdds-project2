"""Bentley-Ottmann sweep for Task 4: every pair of trip segments that share a point, written from scratch.

The rules are those of report section 8.2, and each step below names its rule.

* R1: the events are points in (x, y) order (``events.EventQueue``); every point is one event.
* R2: the status holds the segments the sweep line crosses, bottom to top (``status.Status``).
* R3: at event p, U(p) (segments that start at p) comes from the event; L(p) (end at p) and C(p) (pass through p)
  are the segments of the status through p. The pairs meeting at p are reported, L(p) and C(p) are removed, and
  U(p) and C(p) are inserted in their order just right of p. Zero-length segments are reported, never inserted.
* R4: then only the new neighbours are tested. A pair crossing at a single point after p queues that point.
* R5: a pair is reported once, at its first common point. Two segments that are not collinear have one common point.
  Two collinear segments that overlap have many; both are among the segments at p whenever p is on their common
  piece, so they are reported only where one of them starts, which is the first point of that piece.
* R6: all coordinates and comparisons are exact, never float: ``Fraction`` for points, integer pairs (numerator,
  positive denominator) compared by cross-multiplication in the status; input is integer millimetres.

Pairs are ``(i, j)`` with row ids i < j, exactly the set ``oracle.intersecting_pairs`` returns.

Cost: O((n + I) log n + k) for n segments, I event points and k pairs. On the taxi trips nearly every pair that
intersects crosses at its own point, so I is close to k, and k grows like n^2: there the sweep does more work than
the O(n^2) brute force, not less. ``count_intersections`` counts without storing the pairs, so memory stays O(n + Q)
for Q queued events.

Usage (needs data/trips_clean.parquet, see the README):
    python -m segment_intersection.sweep --n 2000 --check     # --check: compare with the oracle
"""

import argparse
import time
from fractions import Fraction

from .events import EventQueue, Point, endpoints
from .oracle import as_segments, orient
from .status import Status


def _crossing_after(s, t, p: Point) -> Point | None:
    """The single point where segments ``s`` and ``t`` meet, if they meet in exactly one point after ``p``."""
    ax, ay, bx, by = s
    cx, cy, dx, dy = t
    rx, ry, wx, wy = bx - ax, by - ay, dx - cx, dy - cy
    den = rx * wy - ry * wx
    if den == 0:
        return None  # parallel or collinear: no single crossing point (overlaps are found by R3 and R5)
    u = Fraction((cx - ax) * wy - (cy - ay) * wx, den)  # position along s
    v = Fraction((cx - ax) * ry - (cy - ay) * rx, den)  # position along t
    if not (0 <= u <= 1 and 0 <= v <= 1):
        return None
    q = (ax + u * rx, ay + u * ry)
    return q if q > p else None


def _sweep(segments, report) -> None:
    """Run the sweep and call ``report(i, j)`` once for every intersecting pair, i < j."""
    segs = as_segments(segments)
    ends = [endpoints(s)[1] for s in segs]
    zero = {i for i, s in enumerate(segs) if (s[0], s[1]) == (s[2], s[3])}
    queue = EventQueue.from_segments(segs)
    status = Status(segs)

    def collinear(i, j):
        a, b, c, d = segs[i][:2], segs[i][2:], segs[j][:2], segs[j][2:]
        return orient(a, b, c) == 0 and orient(a, b, d) == 0

    def test(i, j, p):  # R4
        if i is not None and j is not None:
            q = _crossing_after(segs[i], segs[j], p)
            if q is not None:
                queue.push(q)  # nothing happens if q is already waiting

    while len(queue):
        p, starts = queue.pop()  # R1
        status.sweep_to(p)
        through = status.containing()  # R3.1: L(p) and C(p), in the order before p

        # R3.2 and R5: every pair at p, except collinear pairs that both started before p (reported at a start)
        here = starts + through
        n_starts = len(starts)
        for a in range(len(here)):
            for b in range(a + 1, len(here)):
                i, j = here[a], here[b]
                if a >= n_starts and collinear(i, j):
                    continue
                report(min(i, j), max(i, j))

        # R3.3: remove L(p) and C(p); insert U(p) and C(p) in their order just right of p (R3.4: no zero-length)
        for i in through:
            status.remove(i)
        inserted = status.order([i for i in starts if i not in zero] + [i for i in through if ends[i] != p])
        for i in inserted:
            status.insert(i)

        # R4: test only the new neighbours
        if inserted:
            test(status.below(inserted[0]), inserted[0], p)
            test(inserted[-1], status.above(inserted[-1]), p)
        else:
            test(status.below_point(), status.above_point(), p)


def intersecting_pairs(segments) -> list[tuple[int, int]]:
    """Sorted list of the pairs ``(i, j)``, i < j, of segments that share at least one point."""
    pairs = []
    _sweep(segments, lambda i, j: pairs.append((i, j)))
    return sorted(pairs)


def count_intersections(segments) -> int:
    """k, the number of intersecting pairs, without storing them."""
    k = 0

    def count(i, j):
        nonlocal k
        k += 1

    _sweep(segments, count)
    return k


# ---------------------------------------------------------------- run on the real data
def main(argv=None) -> None:
    from common.data import load_trips

    from . import oracle

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=2_000, help="trips to load (seeded sample, default 2k)")
    parser.add_argument("--check", action="store_true", help="compare the pairs with the brute-force oracle")
    args = parser.parse_args(argv)

    segs = oracle.segments_from_trips(load_trips(args.n, columns=oracle.COLUMNS))
    t0 = time.perf_counter()
    pairs = intersecting_pairs(segs)
    print(f"sweep:  k = {len(pairs):,} pairs for {len(segs):,} segments in {time.perf_counter() - t0:.2f} s")
    if args.check:
        t0 = time.perf_counter()
        expected = oracle.intersecting_pairs(segs)
        print(f"oracle: k = {len(expected):,} pairs in {time.perf_counter() - t0:.2f} s")
        print("same pairs" if pairs == expected else "DIFFERENT PAIRS")
        if pairs != expected:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
