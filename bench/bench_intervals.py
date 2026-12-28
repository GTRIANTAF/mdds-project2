"""Task 2 experiments: interval tree and segment tree build, memory, queries and updates, against theory and a scan.

python bench/bench_intervals.py [--quick] [--plots-only]

Structures in the CSV: ``interval_tree``, ``segment_tree`` and ``linear_scan`` (the numpy oracles). Operations:

* ``build`` / ``size``: build time and peak memory / memory the tree keeps.
* ``overlap``: report the trips that overlap a closed window, per window width (interval tree and scan).
* ``overlap_no_outliers``: the same windows on a tree without the trips over 6 h (``duration_outlier``).
* ``overlap_visits`` / ``overlap_no_outliers_visits``: ``output_size`` is the mean number of tree nodes a query
  visits, which does not depend on the machine; ignore its time.
* ``stab_count``: number of trips active at one second. The interval tree reports them and counts.
* ``max_concurrency``: most trips active at one moment of a window (segment tree; the oracle sorts, then searches).
* ``insert`` / ``delete`` / ``update``: time per operation. The segment tree gets the inserted times as ``universe``.

All query times are drawn once from all trips and reused for every n. Builds and updates are repeated at every n
(the harness default is one run from 500k trips on), because they take seconds here.
"""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np

from common import config
from common.bench import Benchmark, bench_arg_parser, bench_sizes, results_csv
from common.data import load_trips
from common.plotting import MARKERS, PALETTE, THEORY, apply_style, load_results, plot_scaling
from common.workload import random_ids, sample_values, windows
from intervals import oracle
from intervals.interval_tree import IntervalTree
from intervals.segment_tree import SegmentTree

COLUMNS = ["pickup_ts", "dropoff_ts", "duration_outlier"]
WIDTHS = {"1 min": 60, "10 min": 600, "1 h": 3_600, "6 h": 21_600, "24 h": 86_400}
OUTLIER_WIDTH = "1 min"  # short windows: the skipped subtrees matter most when few trips are reported
CONCURRENCY_WIDTH = "6 h"
OPS = 1_000
SLOW_QUERIES = 10  # the max concurrency oracle sorts all trips in every query
CHECKS = 10
SCAN = PALETTE[7]
NAMES = {"interval_tree": "interval tree", "segment_tree": "segment tree", "linear_scan": "linear scan"}
COLORS = {"interval tree": PALETTE[0], "segment tree": PALETTE[1], "linear scan": SCAN}


def visits(tree: IntervalTree, a: int, b: int) -> int:
    """Nodes ``tree.overlap_report(a, b)`` visits: the same walk, counting nodes instead of reporting trips."""
    stack = [tree.root] if tree.root is not None and tree.root.max_hi >= a else []
    count = 0
    while stack:
        node = stack.pop()
        count += 1
        if node.left is not None and node.left.max_hi >= a:
            stack.append(node.left)
        if node.lo <= b and node.right is not None and node.right.max_hi >= a:
            stack.append(node.right)
    return count


def keep(holder: dict):
    """An ``output_size`` that keeps the built tree, so the queries do not need a second build."""

    def size(tree):
        holder["tree"] = tree
        return len(tree)

    return size


def check(interval, segment, lo, hi, ranges) -> None:
    """Stop the run if a tree disagrees with the oracles on any of the first windows."""
    for a, b in ranges[:CHECKS]:
        if sorted(interval.overlap_report(a, b)) != oracle.overlap_report(lo, hi, a, b).tolist():
            raise AssertionError(f"wrong overlap report for [{a}, {b}]")
        if not segment.stab_count(a) == len(interval.overlap_report(a, a)) == oracle.stab_count(lo, hi, a):
            raise AssertionError(f"wrong number of active trips at {a}")
        if segment.max_concurrency(a, b) != oracle.max_concurrency(lo, hi, a, b):
            raise AssertionError(f"wrong max concurrency in [{a}, {b}]")


def run(bench: Benchmark, sizes, trips) -> None:
    all_lo, all_hi = trips["pickup_ts"].to_numpy(np.int64), trips["dropoff_ts"].to_numpy(np.int64)
    outlier = trips["duration_outlier"].to_numpy(bool)
    ranges = {name: windows(all_lo, width) for name, width in WIDTHS.items()}
    times = sample_values(all_lo)
    for n in sizes:
        lo, hi, normal = all_lo[:n], all_hi[:n], ~outlier[:n]
        builds_and_queries(bench, lo, hi, ranges, times)
        tree = IntervalTree.build(lo[normal], hi[normal])
        for operation, fn, repeats in (
            ("overlap_no_outliers", tree.overlap_report, bench.repeats),
            ("overlap_no_outliers_visits", partial(visits, tree), 1),
        ):
            bench.run_queries(
                "interval_tree", operation, n, fn, ranges[OUTLIER_WIDTH],
                parameter=f"width={OUTLIER_WIDTH}", measure_memory=False, repeats=repeats,
            )  # fmt: skip
        del tree
        updates(bench, lo, hi)


def builds_and_queries(bench: Benchmark, lo, hi, ranges: dict, times: list) -> None:
    n, built, trees = len(lo), {}, []
    for name, cls in (("interval_tree", IntervalTree), ("segment_tree", SegmentTree)):
        bench.run(
            name,
            "build",
            n,
            lambda cls=cls: cls.build(lo, hi),
            output_size=keep(built),
            retained_operation="size",
            repeats=bench.repeats,
        )
        trees.append(built.pop("tree"))
    interval, segment = trees
    check(interval, segment, lo, hi, ranges[CONCURRENCY_WIDTH])

    def queries(structure, operation, fn, qs, parameter=""):
        repeats = 1 if structure == "linear_scan" else bench.repeats
        bench.run_queries(structure, operation, n, fn, qs, parameter=parameter, measure_memory=False, repeats=repeats)

    for width, qs in ranges.items():
        queries("interval_tree", "overlap", interval.overlap_report, qs, f"width={width}")
        queries("interval_tree", "overlap_visits", partial(visits, interval), qs, f"width={width}")
        queries("linear_scan", "overlap", lambda a, b: oracle.overlap_report(lo, hi, a, b), qs, f"width={width}")

    queries("interval_tree", "stab_count", lambda t: len(interval.overlap_report(t, t)), times)
    queries("segment_tree", "stab_count", segment.stab_count, times)
    queries("linear_scan", "stab_count", lambda t: oracle.stab_count(lo, hi, t), times)

    qs, par = ranges[CONCURRENCY_WIDTH], f"width={CONCURRENCY_WIDTH}"
    queries("segment_tree", "max_concurrency", segment.max_concurrency, qs, par)
    slow = qs[:SLOW_QUERIES]
    queries("linear_scan", "max_concurrency", lambda a, b: oracle.max_concurrency(lo, hi, a, b), slow, par)


def updates(bench: Benchmark, lo, hi) -> None:
    """Time ``OPS`` inserts, deletes or updates; every repeat starts from a fresh tree."""
    n, m = len(lo), min(OPS, len(lo) // 10)
    ids = random_ids(n, m)
    rest = np.setdiff1d(np.arange(n), ids)
    other = random_ids(n, m, seed=config.QUERY_SEED + 1)  # an updated trip gets the times of another trip
    old = list(zip(lo[ids].tolist(), hi[ids].tolist(), ids.tolist(), strict=True))
    new = list(zip(lo[other].tolist(), hi[other].tolist(), strict=True))

    def each(call, items):
        def fn(tree):
            method = getattr(tree, call)
            for args in items:
                method(*args)

        return fn

    times = [trip[:2] for trip in old]
    moves = [trip + times for trip, times in zip(old, new, strict=True)]
    segment_moves = [trip[:2] + times for trip, times in zip(old, new, strict=True)]
    todo = (
        ("interval_tree", "insert", old, lambda: IntervalTree.build(lo[rest], hi[rest], rest)),
        ("interval_tree", "delete", old, lambda: IntervalTree.build(lo, hi)),
        ("interval_tree", "update", moves, lambda: IntervalTree.build(lo, hi)),
        ("segment_tree", "insert", times, lambda: SegmentTree.build(lo[rest], hi[rest], universe=(lo, hi))),
        ("segment_tree", "delete", times, lambda: SegmentTree.build(lo, hi)),
        ("segment_tree", "update", segment_moves, lambda: SegmentTree.build(lo, hi)),
    )
    for structure, op, items, setup in todo:
        bench.run(structure, op, n, each(op, items), setup=setup, batch=m, measure_memory=False, repeats=bench.repeats)


# ---------------------------------------------------------------- figures
def figure(part, theory, title, name, *, series="structure", colors=COLORS, **kwargs):
    """``plot_scaling`` with one legend entry for all dashed curves when they share the same theory."""
    apply_style()
    ax = plot_scaling(part, theory=theory, title=title, series=series, colors=colors, ax=plt.subplots()[1], **kwargs)
    handles, texts = ax.get_legend_handles_labels()
    dashed = [i for i, h in enumerate(handles) if h.get_linestyle() == "--"]
    if len(dashed) > 1 and len({label for label, _ in theory.values()}) == 1:
        keep_order = [i for i in range(len(handles)) if i not in dashed] + dashed[:1]
        texts[dashed[0]] = "dashed: " + texts[dashed[0]].split(": ", 1)[1]
        handles, texts = [handles[i] for i in keep_order], [texts[i] for i in keep_order]
    ax.legend(handles, texts, fontsize=8)
    save(ax, name)


def save(ax, name) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(config.FIGURES_DIR / f"intervals_{name}.png")
    plt.close(ax.figure)


def plots(df) -> None:
    df = df.assign(structure=df.structure.map(NAMES), width=df.parameter.str.extract(r"width=([^;]+)")[0])
    log_n, linear, n_log_n = (("log n", THEORY["log n"]), ("n", THEORY["n"]), ("n log n", THEORY["n log n"]))
    log_n_k = ("(log n + k)", THEORY["log n + k"])
    per_query, per_op = "time per query (s)", "time per operation (s)"
    both = ("interval tree", "segment tree")

    def op(name):
        return df[df.operation == name]

    figure(op("build"), {s: n_log_n for s in both}, "Interval and segment tree build time", "build")
    figure(
        op("size"), {s: linear for s in both}, "Interval and segment tree memory", "memory",
        y="peak_mem_mb", ylabel="memory the tree keeps (MB)",
    )  # fmt: skip

    overlap = op("overlap")
    tree = overlap[overlap.structure == "interval tree"]
    wide = tree[tree.width.isin(["1 min", "1 h", "24 h"])].assign(window=lambda d: d.width + " window")
    figure(
        wide, {w: log_n_k for w in wide.window.unique()}, "Overlap query on the interval tree, per window width",
        "overlap_n", series="window", colors=None, ylabel=per_query,
    )  # fmt: skip
    n = tree.n.max()
    figure(
        overlap[overlap.n == n], {"interval tree": ("(log n + k)", lambda k: np.log2(n) + k)},
        f"Overlap query vs output size, n = {n:,}", "overlap_k",
        x="output_size", xlabel="trips reported per query, k", ylabel=per_query,
    )  # fmt: skip
    visits_figure(tree, op("overlap_visits"))

    figure(
        op("stab_count"), {"interval tree": log_n_k, "segment tree": log_n, "linear scan": linear},
        "Trips active at one moment", "stab", ylabel=per_query,
    )  # fmt: skip
    figure(
        op("max_concurrency"), {"segment tree": log_n, "linear scan": n_log_n},
        f"Most trips active at once in a {CONCURRENCY_WIDTH} window", "concurrency", ylabel=per_query,
    )  # fmt: skip

    labels = {"overlap": "all trips", "overlap_no_outliers": "without trips over 6 h"}
    pair = df[(df.structure == "interval tree") & (df.width == OUTLIER_WIDTH) & df.operation.isin(labels)]
    figure(
        pair.assign(trips=pair.operation.map(labels)), {}, f"Effect of the trips over 6 h, {OUTLIER_WIDTH} window",
        "outliers", series="trips", colors=None, ylabel=per_query,
    )  # fmt: skip

    for structure in both:
        part = df[(df.structure == structure) & df.operation.isin(["insert", "delete", "update"])]
        figure(
            part, {o: log_n for o in ("insert", "delete", "update")}, f"One insert, delete or update, {structure}",
            f"updates_{structure.split()[0]}", series="operation", colors=None, ylabel=per_op,
        )  # fmt: skip


def visits_figure(tree, visited) -> None:
    """Nodes visited per query against log n + k (no fitted constant) and the worst case (1 + k) log n."""
    rows = tree[["n", "width", "output_size"]].merge(
        visited[["n", "width", "output_size"]], on=["n", "width"], suffixes=("_k", "_visits")
    )
    log_n, k = np.log2(rows.n), rows.output_size_k
    apply_style()
    ax = plt.subplots()[1]
    for i, (width, part) in enumerate(rows.assign(x=log_n + k).groupby("width", sort=False)):
        ax.plot(part.x, part.output_size_visits, MARKERS[i], color=PALETTE[i], label=f"{width} window")
    worst = np.minimum(rows.n, (1 + k) * log_n)
    ax.plot(log_n + k, worst, "_", color=SCAN, markersize=8, label="worst case, min(n, (1 + k) log n)")
    line = np.sort(log_n + k)
    ax.plot(line, line, "-", color=SCAN, linewidth=1, label="log n + k (no fitted constant)")
    ax.set(xscale="log", yscale="log", xlabel="log n + k", ylabel="nodes visited per query",
           title="Work of an overlap query on the interval tree, all n")  # fmt: skip
    ax.legend(fontsize=8)
    save(ax, "overlap_visits")


def main(argv=None) -> None:
    parser = bench_arg_parser(__doc__.splitlines()[0])
    parser.add_argument("--plots-only", action="store_true", help="redraw the figures from the existing CSV")
    args = parser.parse_args(argv)
    out_csv = results_csv("intervals", args.quick)
    if not args.plots_only:
        sizes = bench_sizes(args.quick)
        trips = load_trips(None if None in sizes else max(sizes), columns=COLUMNS)
        sizes = [len(trips) if n is None else n for n in sizes]
        run(Benchmark(out_csv, fresh=True, repeats=1 if args.quick else config.REPEATS), sizes, trips)
    if not args.quick:
        plots(load_results(out_csv))
    print(f"Results: {out_csv}")


if __name__ == "__main__":
    main()
