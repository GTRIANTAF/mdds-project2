"""Task 3a experiments: convex hull CH(P1) by monotone chain, time and memory against n log n and brute force.

python bench/bench_hull.py [--quick] [--plots-only]

Rows in the CSV: ``structure`` is ``monotone_chain`` or ``brute_force``, ``output_size`` the number of hull vertices.

* ``hull``, ``data=real``: P1 = (trip_duration, passenger_count) of the first n trips.
* ``hull``, ``data=synthetic``: n random integer points in a square. P1 has few distinct points (26,166 on all trips),
  which are merged after the sort, so on the trips the scan does little work. Here nearly every point is distinct.
* ``hull_small``: both algorithms on small synthetic inputs, because brute force is too slow for more.
* ``distinct_points``: ``output_size`` is the number of distinct points among the first n trips; ignore its time.

Every size is repeated (the harness default is one run from 500k points on), because one run takes seconds at most.
"""

import matplotlib.pyplot as plt
import numpy as np

from common import config
from common.bench import Benchmark, bench_arg_parser, bench_sizes, results_csv
from common.data import load_trips
from common.plotting import PALETTE, THEORY, apply_style, load_results, plot_scaling
from hull.monotone_chain import COLUMNS, convex_hull, cross
from hull.oracle import contains_all, hull_vertices_naive

SIDE = 10_000_000  # synthetic points: x and y uniform in 0..SIDE
SMALL_SIZES = (50, 100, 200, 400)
QUICK_SMALL_SIZES = (50, 100, 200)


def random_points(n: int, seed: int = config.SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, SIDE + 1, size=(n, 2))


def check(points) -> None:
    """Stop the run unless ``convex_hull`` is right: a strictly convex polygon of input points with all points inside.

    Only the convex hull has these three properties, so this needs no second algorithm and works for every n.
    """
    hull = points[convex_hull(points)]
    corners = hull.tolist()
    turns = [cross(corners[i - 2], corners[i - 1], corners[i]) for i in range(len(corners))]
    if len(corners) < 3 or min(turns) <= 0 or not contains_all(hull, points):
        raise AssertionError(f"wrong hull for n={len(points):,}: {corners}")


def run(bench: Benchmark, sizes, small_sizes, trips) -> None:
    synthetic = random_points(max(sizes))
    for n in sizes:
        for data, points in (("real", trips[:n]), ("synthetic", synthetic[:n])):
            check(points)
            bench.run(
                "monotone_chain", "hull", n, lambda p=points: convex_hull(p),
                parameter=f"data={data}", repeats=bench.repeats,
            )  # fmt: skip
        bench.run(
            "monotone_chain", "distinct_points", n, lambda p=trips[:n]: np.unique(p, axis=0),
            parameter="data=real", repeats=1, measure_memory=False,
        )  # fmt: skip
    for n in small_sizes:
        points = synthetic[:n]
        if {tuple(p) for p in points[convex_hull(points)].tolist()} != hull_vertices_naive(points):
            raise AssertionError(f"monotone chain and brute force disagree for n={n}")
        for structure, hull in (("monotone_chain", convex_hull), ("brute_force", hull_vertices_naive)):
            bench.run(
                structure, "hull_small", n, lambda p=points, h=hull: h(p),
                parameter="data=synthetic", measure_memory=False,
            )  # fmt: skip


# ---------------------------------------------------------------- figures
def plots(df) -> None:
    labels = {"real": "trips (P1)", "synthetic": "synthetic points"}
    colors = {"trips (P1)": PALETTE[0], "synthetic points": PALETTE[1]}
    hull = df[df.operation == "hull"]
    hull = hull.assign(data=hull.parameter.str.extract(r"data=(\w+)")[0].map(labels))
    n_log_n, linear = ("n log n", THEORY["n log n"]), ("n", THEORY["n"])
    common = {"series": "data", "colors": colors, "xlabel": "n (number of points)"}
    plot_scaling(
        hull, theory={s: n_log_n for s in colors}, title="Convex hull by monotone chain", out="hull_time.png", **common
    )
    plot_scaling(
        hull, y="peak_mem_mb", theory={s: linear for s in colors}, title="Convex hull memory",
        out="hull_memory.png", **common,
    )  # fmt: skip
    names = {"monotone_chain": "monotone chain", "brute_force": "brute force"}
    small = df[df.operation == "hull_small"].assign(algorithm=lambda d: d.structure.map(names))
    plot_scaling(
        small, series="algorithm", colors={"monotone chain": PALETTE[0], "brute force": PALETTE[7]},
        theory={"brute force": ("n³", lambda n: n**3)}, xlabel="n (number of points)",
        title="Monotone chain and brute force (synthetic points)", out="hull_brute_force.png",
    )  # fmt: skip


def hull_figure(trips, outlier) -> None:
    """P1 and its hull, on all trips and without the trips over 6 h."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, points, title in (
        (axes[0], trips, "all trips"), (axes[1], trips[~outlier], "without trips over 6 h"),
    ):  # fmt: skip
        distinct = np.unique(points, axis=0)
        corners = points[convex_hull(points)]
        closed = np.vstack([corners, corners[:1]]) / [3600, 1]
        ax.plot(distinct[:, 0] / 3600, distinct[:, 1], ".", color=PALETTE[5], markersize=3, label="trips")
        ax.plot(closed[:, 0], closed[:, 1], "-o", color=PALETTE[3], label=f"convex hull, {len(corners)} vertices")
        ax.set(title=f"CH(P1), {title}", xlabel="trip duration (hours)")
        ax.legend()
    axes[0].set_ylabel("passenger count")
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "hull_points.png")
    plt.close(fig)


def main(argv=None) -> None:
    parser = bench_arg_parser(__doc__.splitlines()[0])
    parser.add_argument("--plots-only", action="store_true", help="redraw the figures from the existing CSV")
    args = parser.parse_args(argv)
    out_csv = results_csv("hull", args.quick)
    sizes = bench_sizes(args.quick)
    trips = load_trips(None if None in sizes else max(sizes), columns=[*COLUMNS, "duration_outlier"])
    points, outlier = trips[COLUMNS].to_numpy(np.int64), trips["duration_outlier"].to_numpy(bool)
    if not args.plots_only:
        sizes = [len(points) if n is None else n for n in sizes]
        bench = Benchmark(out_csv, fresh=True, repeats=1 if args.quick else config.REPEATS)
        run(bench, sizes, QUICK_SMALL_SIZES if args.quick else SMALL_SIZES, points)
    if not args.quick:
        plots(load_results(out_csv))
        hull_figure(points, outlier)
    print(f"Results: {out_csv}")


if __name__ == "__main__":
    main()
