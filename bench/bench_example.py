"""Example of the benchmark harness and plot helper; copy it for your task.

Times the linear-scan range count (the R-tree's oracle) on the cleaned
trips for growing n, and plots it against a fitted c*n curve.

    python -m common.prepare_data      # once, needs data/train.csv
    python bench/bench_example.py
"""

import numpy as np

from common import config
from common.bench import Benchmark
from common.data import load_trips
from common.plotting import THEORY, load_results, plot_scaling
from common.timeutil import time_window
from rtree3d.oracle import range_count

SIZES = (10_000, 50_000, 100_000, 250_000)


def main() -> None:
    trips = load_trips(max(SIZES))
    points = trips[["pickup_longitude", "pickup_latitude", "pickup_ts"]].to_numpy(np.float64)

    # Midtown box, 12:00-14:00 on one day
    t0, t1 = time_window("2016-03-14", "12:00", "14:00")
    lo, hi = (-73.99, 40.75, t0), (-73.97, 40.77, t1)

    out_csv = config.RESULTS_DIR / "example.csv"
    out_csv.unlink(missing_ok=True)  # start fresh instead of appending to an old run
    bench = Benchmark(out_csv)
    for n in SIZES:
        sample = points[:n]  # nested samples: each is a prefix of the next
        bench.run("linear_scan", "range_count", n, lambda: range_count(sample, lo, hi), parameter="midtown 12-14")

    plot_scaling(
        load_results(out_csv),
        theory={"range_count": ("n", THEORY["n"])},
        title="Linear-scan range count (example)",
        out="example.png",
    )
    print(f"Results: {out_csv}\nFigure:  {config.FIGURES_DIR / 'example.png'}")


if __name__ == "__main__":
    main()
