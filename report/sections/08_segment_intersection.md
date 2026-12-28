## 8. Task 4: Line segment intersection (D)

- Bentley–Ottmann vs O(n²) brute force; exact integer-millimetre coordinates
  (`common.geo.to_int_mm`); degenerate cases (shared endpoints, vertical and zero-length
  segments, collinear overlaps) and how each is handled.
- Plots: time vs n and vs (n + k) log n (`THEORY["(n+k) log n"]`); memory; k vs n.
- **Timing:** median of 3 runs, except the sweep on real trips at 10k and 20k, which was timed once because one run
  takes from many minutes to over an hour. Those two points are therefore less certain than the others.
- **Caveat:** segments are straight lines, not road paths.

### 8.2 Method: the rules of the sweep

Each trip is the closed segment from its pickup to its dropoff point, in integer millimetres. Two segments
intersect when they share at least one point, so touching counts, as in the brute-force oracle
(`segment_intersection.oracle`). A segment's **start** is its smaller endpoint in (x, y) order and its **end** the
larger one; a zero-length segment starts and ends at the same point.

**R1. Events are points, in (x, y) order.** The sweep stops at points, smallest x first and, at equal x, smallest y
first. This is the same as sweeping a vertical line from left to right that is tilted by an infinitely small angle,
so it meets points with the same x from bottom to top. Every distinct point is **one** event, however many segments
start, end or cross there. The event queue is a binary heap keyed on (x, y), plus the set of points already queued,
so that a point enters the queue only once. Each event keeps U(p), the segments that start at p. A point leaves the
set as soon as its event is processed, so the set holds only the points still waiting and memory does not grow with
every crossing found. This is safe because R4 only queues points after the current one: a processed point never
comes back.

**R2. The status is the order just to the right of the event.** The status holds the segments the sweep line
currently crosses, from bottom to top, in a balanced search tree. Two segments are compared by their y on the sweep
line. Segments through the current event p have the same y there; they are ordered by where they go next, that is by
slope, smaller slope first. A vertical segment counts as having the y of the current event and comes after every
other segment through p, because it continues upwards. Collinear segments (same line, same slope) are ordered by
row id, so the order is always total and the same on every run.

**R3. All segments at an event are handled together.** At event p:

1. U(p) comes from the event. L(p), the segments that end at p, and C(p), the segments that contain p inside them,
   are the segments of the status that contain p. They are next to each other in the status, so one search finds
   them all.
2. Report the pairs among U(p) ∪ L(p) ∪ C(p) that meet at p for the first time (R5).
3. Remove L(p) and C(p) from the status, sort U(p) ∪ C(p) again with the rule of R2 (the order just to the right
   of p) and insert them in that order. This is how crossing segments swap places. It is not a plain reversal of
   C(p): segments that cross at p do come out reversed, but collinear segments keep their row-id order.
4. A zero-length segment at p is in U(p) and L(p) at once: it is reported with every segment through p and never
   enters the status.

**R4. Then test only the new neighbours.**

- If nothing was inserted at p (only L(p) was non-empty), the segments just below and just above p become neighbours:
  test that pair.
- Otherwise test the lowest inserted segment with the segment below it, and the highest inserted segment with the
  segment above it.

A tested pair that crosses at a single point q after p in (x, y) order adds q to the queue, unless q is already
queued. Two segments can become neighbours again later and find the same q; the set of queued points catches this.
Collinear neighbours add no event: their overlap is found at their first common point by R3 and R5.

**R5. Each pair is reported once, at its first common point.** Two segments that are not collinear share at most one
point, so they are reported exactly once, at the event of that point. Two collinear overlapping segments share a whole
piece. Their first common point in (x, y) order is the start of the one that starts later: both are among
U(p) ∪ L(p) ∪ C(p) there, and that is the only event where the pair is reported. A pair is (i, j) with row ids
i < j, as in the oracle, and the sweep must return exactly the oracle's set of pairs, not only the same count.

**R6. Exact fractions, as `Fraction` or as pairs of integers (numerator, denominator), never floats.** Input
coordinates are integers. Crossing points and event keys are `fractions.Fraction`; integer endpoints are Fractions
with denominator 1, so a crossing at an endpoint is the same key as that endpoint, and the same event. In the status,
where most of the time goes, the y of a segment on the sweep line is a pair of integers (numerator, denominator) with
a **positive** denominator, and two fractions are compared by cross-multiplication: a/b < c/d exactly when
a·d < c·b, which holds only because b, d > 0. Python integers never round or overflow, so this is as exact as
`Fraction`, without its cost of creating an object and reducing by the gcd on every operation. Floats are never used: every
crossing point in the samples of 1k–5k trips lies off the millimetre grid (table below), and rounding can put
events in the wrong order and segments in the wrong place in the status.

### Degenerate cases

Counts from `python -m segment_intersection.degenerate` on the seeded samples. "–" marks counts that need every
meeting point, which the script computes only up to 5k trips.

| # | Case | 5k trips | 20k trips | Rule | How it is handled |
|---|---|---:|---:|---|---|
| 1 | Zero-length segment (pickup = dropoff) | 17 | 69 | R3.4 | In U(p) and L(p) at once; reported with every segment through p; never in the status |
| 2 | Vertical segment | 0 | 0 | R1, R2 | Starts at its lower end; its points are events from bottom to top; in the status it takes the event's y and comes after the other segments through p |
| 3 | Shared endpoint locations | 3 | 41 | R1, R3 | One event per point; all segments starting or ending there are handled together |
| 4 | Identical pairs | 0 | 0 | R2, R5 | Both in U(p) at their common start; reported there once; ordered by row id |
| 5 | Collinear overlapping pairs | 0 | 0 | R2, R4, R5 | Reported only at the later start; ordered by row id; never add an event as neighbours |
| 6 | T-junction pairs (an endpoint inside another segment) | 0 | 0 | R3.1 | The endpoint is an event; the other segment is found in C(p) by searching the status |
| 7 | Events sharing an x with another event (endpoints only) | 20 | 328 | R1 | (x, y) order: bottom to top at equal x |
| 8 | Points where 3+ segments meet | 0 | – | R3 | One event; U(p) ∪ C(p) sorted again by R2; all pairs among the segments through p reported |
| 9 | Crossing points off the millimetre grid | all 1,235,146 | – | R6 | Fractions |
| 10 | The same crossing found twice | – | – | R1, R4 | Set of queued points: one event per point |

Cases 2, 4, 5 and 6 do not occur in the samples up to 20k trips. Case 8 was counted only up to 5k trips, where it does
not occur either; the 10k and 20k samples were not checked for it. All of them can occur, because
the raw coordinates come in steps of about 0.6 m in longitude and 0.4 m in latitude, so the rules above handle them.
The oracle is tested on hand-drawn inputs for cases 1–6
(`tests/test_segment_intersection_oracle.py`). The sweep (`tests/test_segment_intersection_sweep.py`) must return
exactly the oracle's set of pairs on a hand-drawn picture for each case (including 2, 4, 5, 6 and 8, which the samples
do not contain) and on random segments with endpoints on very small grids, where all these cases occur many times. On
the real samples of 1k, 2k and 5k trips it returns the same pairs as the oracle. Case 10 is a property of the
algorithm, not of the data.
