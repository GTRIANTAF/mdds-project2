"""Demo of the harness (linear-scan range count at three selectivities); copy it as bench/bench_<task>.py.

python bench/bench_example.py [--quick]
"""

import numpy as np

from common import config
from common.bench import Benchmark, bench_arg_parser, bench_sizes, results_csv
from common.data import load_trips
from common.plotting import THEORY, load_results, plot_scaling
from common.timeutil import time_window
from common.workload import boxes_for_selectivity
from rtree3d.oracle import range_count

COLUMNS = ["pickup_longitude", "pickup_latitude", "pickup_ts"]
SIZES = (10_000, 50_000, 100_000, 250_000)  # a real task script uses bench_sizes()
SELECTIVITIES = (0.0001, 0.001, 0.01)


def main(argv=None) -> None:
    args = bench_arg_parser(__doc__.splitlines()[0]).parse_args(argv)
    sizes = bench_sizes(quick=True) if args.quick else SIZES
    points = load_trips(max(sizes), columns=COLUMNS).to_numpy(np.float64)

    # boxes generated once (a real script: from all trips) and reused for every n
    boxes = {s: boxes_for_selectivity(points, s) for s in SELECTIVITIES}

    # The spec's example query: Midtown box, 12:00-14:00 on one day
    t0, t1 = time_window("2016-03-14", "12:00", "14:00")
    midtown = ((-73.99, 40.75, t0), (-73.97, 40.77, t1))

    out_csv = results_csv("example", args.quick)
    bench = Benchmark(out_csv, fresh=True, repeats=1 if args.quick else config.REPEATS)
    for n in sizes:
        sample = points[:n]  # nested samples: each is a prefix of the next

        def count(lo, hi, sample=sample):  # default argument: bind this n's sample
            return range_count(sample, lo, hi)

        for s, qs in boxes.items():
            bench.run_queries("linear_scan", "range_count", n, count, qs, parameter=f"sel={s:.2%}")
        bench.run_queries("linear_scan", "midtown_12_14", n, count, [midtown])

        # a "build" plus a retained-size row
        bench.run("linear_scan", "build_copy", n, lambda sample=sample: sample.copy(), retained_operation="size")

    df = load_results(out_csv)
    plot_scaling(
        df[df.operation == "range_count"],
        series="parameter",
        theory={p: ("n", THEORY["n"]) for p in df.loc[df.operation == "range_count", "parameter"].unique()},
        title="Linear-scan range count, time per query (example)",
        out="example.png",
    )
    print(f"Results: {out_csv}\nFigure:  {config.FIGURES_DIR / 'example.png'}")


if __name__ == "__main__":
    main()
