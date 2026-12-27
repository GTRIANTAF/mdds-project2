"""Task 1 experiments: 3D R-tree build, memory, queries and updates, against theory and a linear scan.

python bench/bench_rtree3d.py [--quick] [--plots-only]

Operations in the CSV (structure ``rtree3d`` unless named):

* ``build_str`` / ``build_insert``: STR bulk load against one insert per trip; ``size_*``: memory the tree keeps.
* ``count_str`` / ``count_insert``: range counts on both trees, per selectivity; ``linear_scan`` is the oracle.
* ``report_str``: the same boxes, returning row ids. ``example_12_14``: the spec's example query.
* ``insert`` / ``delete`` / ``update``: time per operation on an STR tree with ``fill=0.9``.
* ``fill_*`` and ``M_*``: the effect of the fill factor and of the node capacity.
"""

import numpy as np

from common import config
from common.bench import Benchmark, bench_arg_parser, bench_sizes, results_csv
from common.data import load_trips
from common.plotting import PALETTE, THEORY, load_results, plot_scaling
from common.workload import boxes_for_selectivity, random_ids
from rtree3d import oracle
from rtree3d.example import COLUMNS, query_box
from rtree3d.rtree import RTree3D

SELECTIVITIES = (0.00001, 0.0001, 0.001, 0.01)
INSERT_MEMORY_MAX_N = 100_000  # tracemalloc slows an insert build down several times
UPDATE_FILL = 0.9
FILLS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CAPACITIES = (8, 16, 32, 64)
CAPACITY_N = 100_000
OPS = 1_000
STR, INS = PALETTE[0], PALETTE[1]


def leaves_touched(k, M: int = 32):
    """Leaves a query box with k trips meets when leaves are cubes of M trips: (side + 1)^3, side = (k / M)^(1/3).

    The usual R-tree cost model for evenly spread points; a query's time should grow like it.
    """
    return (np.cbrt(np.asarray(k, dtype=float) / M) + 1) ** 3


def build_by_insert(points, M: int = 32) -> RTree3D:
    tree = RTree3D(max_entries=M)
    for i, p in enumerate(points.tolist()):
        tree.insert(p, i)
    return tree


def keep(holder: dict):
    """An ``output_size`` that keeps the built tree, so the queries do not need a second build."""

    def size(tree):
        holder["tree"] = tree
        return len(tree)

    return size


def check(tree, points, boxes) -> None:
    """Stop the run if the tree disagrees with the linear scan on any of the first boxes."""
    for lo, hi in boxes[:10]:
        if tree.range_count(lo, hi) != oracle.range_count(points, lo, hi):
            raise AssertionError(f"wrong count for box {lo} {hi}")


def run(bench: Benchmark, sizes, all_points) -> None:
    boxes = {s: boxes_for_selectivity(all_points, s) for s in SELECTIVITIES}
    example = [query_box()] * 50  # one query is too fast to time on its own
    name = "rtree3d"

    for n in sizes:
        points = all_points[:n]
        built = {}
        bench.run(
            name, "build_str", n, lambda p=points: RTree3D.bulk_load(p),
            output_size=keep(built), retained_operation="size_str",
        )  # fmt: skip
        trees = {"str": built.pop("tree")}
        memory = n <= INSERT_MEMORY_MAX_N
        bench.run(
            name, "build_insert", n, lambda p=points: build_by_insert(p), output_size=keep(built),
            measure_memory=memory, retained_operation="size_insert" if memory else None,
        )  # fmt: skip
        trees["insert"] = built.pop("tree")

        for s, qs in boxes.items():
            label = f"sel={s:.3%}"
            for kind, tree in trees.items():
                check(tree, points, qs)
                bench.run_queries(
                    name, f"count_{kind}", n, tree.range_count, qs,
                    parameter=label, measure_memory=False, repeats=bench.repeats,
                )  # fmt: skip
            bench.run_queries(
                name, "report_str", n, trees["str"].range_report, qs,
                parameter=label, measure_memory=False, repeats=bench.repeats,
            )  # fmt: skip
            bench.run_queries(
                "linear_scan", "count_scan", n, lambda lo, hi, p=points: oracle.range_count(p, lo, hi), qs,
                parameter=label, measure_memory=False, repeats=1,
            )  # fmt: skip
        check(trees["str"], points, example[:1])
        bench.run_queries(
            name, "example_12_14", n, trees["str"].range_count, example, measure_memory=False, repeats=bench.repeats
        )
        bench.run_queries(
            "linear_scan", "example_12_14", n, lambda lo, hi, p=points: oracle.range_count(p, lo, hi), example,
            measure_memory=False, repeats=1,
        )  # fmt: skip
        trees.clear()
        updates(bench, name, points, UPDATE_FILL, ("insert", "delete", "update"), "")

    n = max(sizes)
    for fill in FILLS:
        tree = RTree3D.bulk_load(all_points, fill=fill)
        par = f"fill={fill}"
        bench.run_queries(
            name, "fill_count", n, tree.range_count, boxes[0.0001],
            parameter=par, measure_memory=False, repeats=bench.repeats,
        )  # fmt: skip
        del tree
        updates(bench, name, all_points, fill, ("update",), par, prefix="fill_")

    points = all_points[:CAPACITY_N]
    for M in CAPACITIES:
        par, built = f"M={M}", {}
        for kind, build in (
            ("str", lambda M=M: RTree3D.bulk_load(points, max_entries=M)),
            ("insert", lambda M=M: build_by_insert(points, M)),
        ):
            bench.run(name, f"M_build_{kind}", len(points), build, parameter=par, output_size=keep(built),
                      measure_memory=False)  # fmt: skip
            bench.run_queries(name, f"M_count_{kind}", len(points), built.pop("tree").range_count, boxes[0.001],
                              parameter=par, measure_memory=False)  # fmt: skip


def updates(bench, name, points, fill, operations, parameter, prefix="") -> None:
    """Time ``OPS`` inserts, deletes or updates; every repeat starts from a fresh STR tree."""
    n, m = len(points), min(OPS, len(points) // 10)
    ids = random_ids(n, m).tolist()
    old = [points[i].tolist() for i in ids]
    new = [points[i].tolist() for i in random_ids(n, m, seed=config.QUERY_SEED + 1)]  # move to another trip's pickup
    others = np.setdiff1d(np.arange(n), ids)

    def full():
        return RTree3D.bulk_load(points, fill=fill)

    def without_ids():
        return RTree3D.bulk_load(points[others], row_ids=others, fill=fill)

    def insert(tree):
        for p, i in zip(old, ids, strict=True):
            tree.insert(p, i)

    def delete(tree):
        for p, i in zip(old, ids, strict=True):
            tree.delete(p, i)

    def update(tree):
        for p, i, q in zip(old, ids, new, strict=True):
            tree.update(p, i, q)

    todo = {"insert": (insert, without_ids), "delete": (delete, full), "update": (update, full)}
    for op in operations:
        fn, setup = todo[op]
        bench.run(name, prefix + op, n, fn, setup=setup, batch=m, parameter=parameter, measure_memory=False)


# ---------------------------------------------------------------- figures
def plots(df, suffix: str = "") -> None:
    tree = df[df.structure == "rtree3d"]
    names = {
        "build_str": "STR", "build_insert": "inserts", "size_str": "STR", "size_insert": "inserts",
        "count_str": "STR tree", "count_insert": "insert-built tree", "count_scan": "linear scan",
    }  # fmt: skip
    colors = {"STR": STR, "inserts": INS, "STR tree": STR, "insert-built tree": INS, "linear scan": PALETTE[7]}

    def pick(frame, *ops):
        part = frame[frame.operation.isin(ops)].copy()
        part["operation"] = part["operation"].map(lambda o: names.get(o, o))
        return part

    nlogn, linear = ("n log n", THEORY["n log n"]), ("n", THEORY["n"])
    plot_scaling(
        pick(tree, "build_insert", "build_str"), theory={"inserts": nlogn, "STR": nlogn}, colors=colors,
        title="3D R-tree build time", out=f"rtree3d_build{suffix}.png",
    )  # fmt: skip
    plot_scaling(
        pick(tree, "size_insert", "size_str"), y="peak_mem_mb", theory={"inserts": linear, "STR": linear},
        colors=colors, ylabel="memory the tree keeps (MB)", title="3D R-tree memory", out=f"rtree3d_memory{suffix}.png",
    )  # fmt: skip

    counts = tree[tree.operation == "count_str"].copy()
    counts["selectivity"] = counts.parameter.str.extract(r"sel=([^;]+)")[0]
    labels = counts.selectivity.unique()
    ax = plot_scaling(
        counts, series="selectivity", colors=dict(zip(labels, PALETTE, strict=False)),
        theory={s: ("leaves touched", lambda n, k: leaves_touched(k)) for s in labels},
        title="Range count on the STR tree, per selectivity",
        ylabel="time per query (s)", ax=_axes(),
    )  # fmt: skip
    handles, texts = ax.get_legend_handles_labels()
    solid = [i for i, t in enumerate(texts) if ":" not in t]
    model = texts.index(f"{labels[0]}: c·leaves touched")
    ax.legend(
        [handles[i] for i in [*solid, model]], [*(texts[i] for i in solid), "dashed: c·leaves touched"], fontsize=8
    )
    ax.figure.savefig(config.FIGURES_DIR / f"rtree3d_query_n{suffix}.png")

    n = df.n[df.operation == "count_str"].max()
    at_n = pick(df[df.n == n], "count_str", "count_insert", "count_scan")
    plot_scaling(
        at_n, x="output_size", colors=colors, theory={"STR tree": ("leaves touched", lambda k: leaves_touched(k))},
        ylabel="time per query (s)", xlabel="trips found per query, k",
        title=f"Range count vs output size, n = {n:,}", out=f"rtree3d_query_k{suffix}.png",
    )  # fmt: skip
    log_n = ("log n", THEORY["log n"])
    plot_scaling(
        tree[tree.operation.isin(["insert", "delete", "update"])], theory={"insert": log_n, "delete": log_n},
        ylabel="time per operation (s)", title=f"One insert, delete or update (STR tree, fill = {UPDATE_FILL})",
        out=f"rtree3d_updates{suffix}.png",
    )  # fmt: skip

    for prefix, ops, xlabel in (
        ("fill", {"fill_update": "one update", "fill_count": "one range count"}, "fill factor"),
        ("M", {"M_count_str": "STR tree", "M_count_insert": "insert-built tree"}, "node capacity M"),
    ):
        part = tree[tree.operation.isin(ops)].copy()
        part["value"] = part.parameter.str.extract(rf"{prefix}=([\d.]+)")[0].astype(float)
        part["operation"] = part["operation"].map(ops)
        ylabel = "time (s)" if prefix == "fill" else "time per query (s)"
        what = "Fill factor" if prefix == "fill" else "Node capacity"
        ax = plot_scaling(part, x="value", loglog=False, colors=colors, xlabel=xlabel, ylabel=ylabel,
                          title=f"{what}, n = {part.n.iloc[0]:,}", ax=_axes())  # fmt: skip
        ax.set_ylim(bottom=0)
        ax.set_xticks(sorted(part["value"].unique()))
        ax.figure.savefig(config.FIGURES_DIR / f"rtree3d_{prefix.lower()}{suffix}.png")


def _axes():
    import matplotlib.pyplot as plt

    from common.plotting import apply_style

    apply_style()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return plt.subplots()[1]


def main(argv=None) -> None:
    parser = bench_arg_parser(__doc__.splitlines()[0])
    parser.add_argument("--plots-only", action="store_true", help="redraw the figures from the existing CSV")
    args = parser.parse_args(argv)
    out_csv = results_csv("rtree3d", args.quick)
    if not args.plots_only:
        sizes = bench_sizes(args.quick)
        points = load_trips(None if None in sizes else max(sizes), columns=COLUMNS).to_numpy(np.float64)
        sizes = [len(points) if n is None else n for n in sizes]
        bench = Benchmark(out_csv, fresh=True, repeats=1 if args.quick else config.REPEATS)
        run(bench, sizes, points)
    if not args.quick:
        plots(load_results(out_csv))
    print(f"Results: {out_csv}")


if __name__ == "__main__":
    main()
