"""The spec's example query: how many pickups fall inside a Manhattan rectangle, 12:00-14:00 on one day?

Loads the trips, builds the R-tree with STR, answers with ``range_count`` and compares with the linear scan.
The rectangle and the time window are closed, so a pickup at exactly 14:00:00 counts. Only pickups are indexed:
the answer says nothing about taxis that drove through the rectangle.

Usage (needs data/trips_clean.parquet, see the README):
    python -m rtree3d.example
    python -m rtree3d.example --day 2016-06-01 --start 08:00 --end 09:30 --rect -74.02 40.70 -74.00 40.72
"""

import argparse
import time

import numpy as np

from common.timeutil import time_window

from . import oracle
from .rtree import RTree3D

COLUMNS = ["pickup_longitude", "pickup_latitude", "pickup_ts"]
DAY, START, END = "2016-03-14", "12:00", "14:00"
MIDTOWN = (-73.99, 40.75, -73.97, 40.77)  # lon_min, lat_min, lon_max, lat_max


def query_box(rect=MIDTOWN, day: str = DAY, start: str = START, end: str = END) -> tuple[tuple, tuple]:
    """``(lo, hi)`` of the closed 3D box ``rect`` x ``[start, end]`` on ``day``."""
    lon0, lat0, lon1, lat1 = rect
    t0, t1 = time_window(day, start, end)
    if lon0 > lon1 or lat0 > lat1 or t0 > t1:
        raise ValueError("the rectangle needs min <= max on both axes, and the window start <= end")
    return (lon0, lat0, t0), (lon1, lat1, t1)


def _median_ms(fn, runs: int = 20) -> float:
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)) * 1e3


def main(argv=None) -> None:
    from common.data import load_trips

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=None, help="trips to load (default: all)")
    parser.add_argument("--day", default=DAY)
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END)
    parser.add_argument(
        "--rect", type=float, nargs=4, default=MIDTOWN, metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX")
    )
    args = parser.parse_args(argv)
    lo, hi = query_box(args.rect, args.day, args.start, args.end)

    points = load_trips(args.n, columns=COLUMNS).to_numpy(np.float64)
    tree = RTree3D.bulk_load(points)
    found, expected = tree.range_count(lo, hi), oracle.range_count(points, lo, hi)
    print(f"{len(points):,} trips, tree height {tree.height}")
    print(f"pickups in lon [{lo[0]}, {hi[0]}] x lat [{lo[1]}, {hi[1]}], {args.day} {args.start}-{args.end}: {found:,}")
    print(f"R-tree {_median_ms(lambda: tree.range_count(lo, hi)):.2f} ms, ", end="")
    print(f"linear scan {_median_ms(lambda: oracle.range_count(points, lo, hi)):.2f} ms")
    if found != expected:
        raise SystemExit(f"WRONG: the linear scan finds {expected:,}")
    print("same count as the linear scan")


if __name__ == "__main__":
    main()
