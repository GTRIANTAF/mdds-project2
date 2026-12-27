"""Event queue of the Bentley-Ottmann sweep (rule R1 of report section 8.2), written from scratch.

* Events are points, popped in (x, y) order: smallest x first, and at equal x smallest y first.
* Every distinct point is one event, however many segments start, end or cross there. Each event keeps U(p), the
  row ids of the segments that start at p, in the order they were added. The segments that end at p or pass through
  it are not stored here: the sweep finds them in its status.
* A point leaves the queue's set as soon as it is popped, so memory holds only the points still waiting. A point
  can never be pushed again once the sweep has passed it: ``push`` refuses any point at or before the last one
  popped, which is what rule R4 promises (it only queues crossings after the current event).
* Points are pairs of ``fractions.Fraction`` (rule R6). Integer endpoints become Fractions with denominator 1, so a
  crossing that falls exactly on an endpoint is the same key, and the same event.

Layout: a binary heap of the keys ``(x, y)`` plus a dict from each waiting key to its U(p). The dict is the set of
queued points; ``heapq`` from the standard library keeps the heap. Costs: push and pop O(log m) for m waiting
events, membership O(1).

A segment's start is its smaller endpoint in (x, y) order and its end the larger one, so a vertical segment starts at
its lower end. A zero-length segment starts and ends at the same point: one event, with the segment in U(p).
"""

import heapq
from fractions import Fraction

from .oracle import as_segments

Point = tuple[Fraction, Fraction]


def as_point(x, y) -> Point:
    """The event key of ``(x, y)``: exact Fractions. Floats are refused (rule R6)."""
    if isinstance(x, float) or isinstance(y, float):
        raise TypeError("event points must be exact (int or Fraction), not float")
    return Fraction(x), Fraction(y)


def endpoints(segment) -> tuple[Point, Point]:
    """``(start, end)`` of a segment ``(x1, y1, x2, y2)``: start is the smaller endpoint in (x, y) order."""
    x1, y1, x2, y2 = segment
    p, q = as_point(x1, y1), as_point(x2, y2)
    return (p, q) if p <= q else (q, p)


class EventQueue:
    def __init__(self):
        self._heap: list[Point] = []
        self._starts: dict[Point, list[int]] = {}  # waiting point -> U(p); its keys are the set of queued points
        self._last: Point | None = None  # the point popped last: the sweep line is there

    @classmethod
    def from_segments(cls, segments) -> "EventQueue":
        """The queue at the start of the sweep: every start (with its segment in U) and every end."""
        q = cls()
        for row_id, seg in enumerate(as_segments(segments)):
            start, end = endpoints(seg)
            q.push(start, row_id)
            q.push(end)  # for a zero-length segment this is the same point: nothing new
        return q

    def push(self, point: Point, starts: int | None = None) -> None:
        """Queue ``point`` if it is not waiting yet; with ``starts``, add that row id to its U(p).

        Refuses a point at or before the last one popped: the sweep has passed it.
        """
        point = as_point(*point)
        if self._last is not None and point <= self._last:
            raise ValueError(f"point {point} is not after the current event {self._last}")
        u = self._starts.get(point)
        if u is None:
            u = self._starts[point] = []
            heapq.heappush(self._heap, point)
        if starts is not None:
            u.append(starts)

    def pop(self) -> tuple[Point, list[int]]:
        """The next event ``(p, U(p))``, in (x, y) order; ``p`` leaves the set of queued points."""
        if not self._heap:
            raise IndexError("pop from an empty event queue")
        point = heapq.heappop(self._heap)
        self._last = point
        return point, self._starts.pop(point)

    def peek(self) -> Point:
        """The next point, without popping it."""
        if not self._heap:
            raise IndexError("peek into an empty event queue")
        return self._heap[0]

    def __len__(self) -> int:
        return len(self._heap)

    def __contains__(self, point) -> bool:
        """True while ``point`` waits in the queue (False once popped)."""
        return as_point(*point) in self._starts
