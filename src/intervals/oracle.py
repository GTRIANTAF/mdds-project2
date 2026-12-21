"""Brute-force oracles for Task 2: the ground truth the interval tree and segment tree are tested against.

Each trip is the closed time interval ``[lo, hi] = [pickup_ts, dropoff_ts]`` (int seconds,
see ``common.timeutil``). Closed on both ends, like every box and window in the project:

* overlap: trip ``[lo, hi]`` overlaps the query window ``[qlo, qhi]`` when ``lo <= qhi and qlo <= hi``
  (touching counts: a trip that ends exactly when the window starts overlaps it);
* stabbing: trip ``[lo, hi]`` is active at time ``t`` when ``lo <= t <= hi``;
* max concurrency in ``[wlo, whi]``: the largest number of trips active at one moment ``t`` in the window.

Trips are identified by row id (``load_trips(n)`` row ``i``), never by their times: many trips
share the same pickup and dropoff second.

Usage (needs data/trips_clean.parquet, see the README):
    python -m intervals.oracle --n 10000
"""

import argparse
import time

import numpy as np


def as_intervals(lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """int64 copies of ``lo`` and ``hi``; checks they have the same length and ``lo <= hi``."""
    lo = np.asarray(lo, dtype=np.int64)
    hi = np.asarray(hi, dtype=np.int64)
    if lo.ndim != 1 or lo.shape != hi.shape:
        raise ValueError(f"lo and hi must be 1-D arrays of the same length, got {lo.shape} and {hi.shape}")
    if (lo > hi).any():
        raise ValueError("every interval needs lo <= hi")
    return lo, hi


# ---------------------------------------------------------------- overlap (interval tree queries)
def overlap_mask(lo, hi, qlo, qhi) -> np.ndarray:
    """Boolean mask of the intervals that overlap the closed window ``[qlo, qhi]``."""
    lo, hi = as_intervals(lo, hi)
    return (lo <= qhi) & (qlo <= hi)


def overlap_count(lo, hi, qlo, qhi) -> int:
    return int(overlap_mask(lo, hi, qlo, qhi).sum())


def overlap_report(lo, hi, qlo, qhi) -> np.ndarray:
    """Sorted row ids of the intervals that overlap ``[qlo, qhi]``."""
    return np.flatnonzero(overlap_mask(lo, hi, qlo, qhi))


# ---------------------------------------------------------------- stabbing (segment tree queries)
def stab_mask(lo, hi, t) -> np.ndarray:
    """Boolean mask of the intervals active at time ``t`` (``lo <= t <= hi``)."""
    lo, hi = as_intervals(lo, hi)
    return (lo <= t) & (t <= hi)


def stab_count(lo, hi, t) -> int:
    """Number of trips active at time ``t``."""
    return int(stab_mask(lo, hi, t).sum())


def stab_report(lo, hi, t) -> np.ndarray:
    """Sorted row ids of the trips active at time ``t``."""
    return np.flatnonzero(stab_mask(lo, hi, t))


# ---------------------------------------------------------------- max concurrency in a window
def max_concurrency(lo, hi, wlo, whi) -> int:
    """Largest number of trips active at one moment ``t`` with ``wlo <= t <= whi``.

    The count of active trips only goes up at a pickup time ``lo``; between two pickups it can
    only stay the same or go down. So its maximum over the window is reached at ``wlo`` itself
    or at a pickup inside the window, and it is enough to count at those candidates.

    Active trips at ``t`` = (trips with ``lo <= t``) - (trips with ``hi < t``): every trip that
    ended before ``t`` also started before it. With ``lo`` and ``hi`` sorted once, both counts are
    binary searches. Cost: O((n + c) log n) time, O(n) extra memory, for c candidates.
    :func:`max_concurrency_naive` checks it in the tests.
    """
    if wlo > whi:
        raise ValueError("the window needs wlo <= whi")
    lo, hi = as_intervals(lo, hi)
    if len(lo) == 0:
        return 0
    candidates = np.unique(np.concatenate([[wlo], lo[(wlo <= lo) & (lo <= whi)]]))
    started = np.searchsorted(np.sort(lo), candidates, side="right")  # lo <= t
    ended = np.searchsorted(np.sort(hi), candidates, side="left")  # hi < t
    return int((started - ended).max())


def max_concurrency_naive(lo, hi, wlo, whi) -> int:
    """Stab at every whole second of the window: obviously right, only for short windows in tests."""
    return max(stab_count(lo, hi, t) for t in range(int(wlo), int(whi) + 1))


# ---------------------------------------------------------------- run on the real data
def main(argv=None) -> None:
    from common.data import load_trips
    from common.timeutil import time_window, ts_to_str

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=10_000, help="trips to load (seeded sample, default 10k)")
    args = parser.parse_args(argv)

    trips = load_trips(args.n, columns=["pickup_ts", "dropoff_ts"])
    lo, hi = trips["pickup_ts"].to_numpy(), trips["dropoff_ts"].to_numpy()
    print(f"{len(lo):,} trips from {ts_to_str(lo.min())} to {ts_to_str(hi.max())}")

    wlo, whi = time_window("2016-03-14", "12:00", "14:00")
    t = wlo + 3600  # 13:00
    t0 = time.perf_counter()
    rows = [
        ("overlap [12:00, 14:00]", overlap_count(lo, hi, wlo, whi)),
        ("active at 13:00", stab_count(lo, hi, t)),
        ("max concurrency in [12:00, 14:00]", max_concurrency(lo, hi, wlo, whi)),
    ]
    elapsed = time.perf_counter() - t0
    for name, value in rows:
        print(f"  2016-03-14 {name}: {value:,}")
    print(f"three queries in {elapsed * 1e3:.1f} ms")


if __name__ == "__main__":
    main()
