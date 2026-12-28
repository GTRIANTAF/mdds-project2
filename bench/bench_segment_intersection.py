"""Task 4 experiments: Bentley-Ottmann sweep against O(n^2) brute force, on real trips and on few-crossing segments.

python bench/bench_segment_intersection.py [--quick] [--resume] [--plots-only] [--figures-dir DIR]

Both algorithms only count the intersecting pairs (``count_intersections``): they never hold the k pairs in memory,
which at 20k trips would be about 19.5 million tuples. ``output_size`` is k, and the run stops if the sweep and
brute force disagree on it.

Operations in the CSV, all with ``operation = count``:

* ``structure``: ``sweep`` or ``brute_force``;
* ``parameter``: ``data=real`` (trip segments in UTM millimetres, k about 10% of the n(n-1)/2 pairs) or
  ``data=synthetic`` (short random segments, k close to linear in n, see ``segment_intersection.synthetic``).

Memory: the extra run under tracemalloc makes the sweep about 5 times slower, so on the real trips its peak memory
is measured only up to ``SWEEP_MEMORY_MAX_N`` segments; everything else is measured at every size.

Time: median of 3 runs, except the sweep on real trips from ``SWEEP_SINGLE_RUN_FROM_N`` segments on, which is timed
once: at 20k trips one run takes over an hour.

Every row is written to the CSV as soon as it is measured. ``--resume`` keeps the rows of an interrupted run and
measures only what is missing; k is still compared for every pair of rows, measured now or read from the CSV.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common import config
from common.bench import Benchmark, bench_arg_parser, bench_sizes, results_csv
from common.data import load_trips
from common.plotting import PALETTE, THEORY, apply_style, load_results, plot_scaling
from segment_intersection import oracle, sweep
from segment_intersection.synthetic import short_segments

NAME = "segment_intersection"
SWEEP_MEMORY_MAX_N = 5_000  # tracemalloc slows the sweep down about 5 times; real trips only
SWEEP_SINGLE_RUN_FROM_N = 10_000  # from here on the sweep is timed once; real trips only
DATASETS = ("real", "synthetic")
ALGORITHMS = {"brute_force": oracle.count_intersections, "sweep": sweep.count_intersections}
COLORS = {"sweep": PALETTE[0], "brute force": PALETTE[1]}


def segments_for(dataset: str, n: int, real: np.ndarray) -> np.ndarray:
    return real[:n] if dataset == "real" else short_segments(n)  # real samples are nested prefixes


def done_rows(csv_path: Path) -> dict[tuple[str, int, str], int]:
    """(structure, n, parameter) -> k of the rows already in the CSV, for ``--resume``."""
    if not csv_path.exists():
        return {}
    df = load_results(csv_path)
    keys = zip(df.structure, df.n.astype(int), df.parameter, strict=True)
    return dict(zip(keys, df.output_size.astype(int), strict=True))


def run(bench: Benchmark, sizes, real: np.ndarray, done: dict[tuple[str, int, str], int]) -> None:
    """Measure every row that is not in ``done``; stop if the two algorithms disagree on k, also for rows in it."""
    for n in sizes:
        for dataset in DATASETS:
            segs = segments_for(dataset, n, real)
            parameter = f"data={dataset}"
            k = {}
            for structure, count in ALGORITHMS.items():
                if (structure, n, parameter) in done:
                    k[structure] = done[structure, n, parameter]
                    print(f"{structure:>14} count              n={n:>9,} [{parameter}]  already in the CSV")
                    continue
                slow = structure == "sweep" and dataset == "real"
                row = bench.run(
                    structure, "count", n, lambda s=segs, c=count: c(s), parameter=parameter,
                    repeats=1 if slow and n >= SWEEP_SINGLE_RUN_FROM_N else None,  # None: the default of bench
                    measure_memory=not (slow and n > SWEEP_MEMORY_MAX_N),
                )  # fmt: skip
                k[structure] = row.output_size
            if k["sweep"] != k["brute_force"]:
                raise AssertionError(
                    f"n={n} {parameter}: sweep k={k['sweep']:,} but brute force k={k['brute_force']:,}. "
                    "Both rows are in the CSV: after fixing the cause, start again without --resume."
                )


# ---------------------------------------------------------------- figures
def plots(df, figures_dir: Path, suffix: str = "") -> None:
    df = df[df.operation == "count"].copy()
    df["dataset"] = df.parameter.str.extract(r"data=(\w+)")[0]
    df["algorithm"] = df.structure.map({"sweep": "sweep", "brute_force": "brute force"})
    figures_dir.mkdir(parents=True, exist_ok=True)

    def out(name):
        return figures_dir / f"{NAME}_{name}{suffix}.png"

    sweep_theory = ("(n+k) log n", THEORY["(n+k) log n"])
    for dataset, what in (("real", "taxi trips"), ("synthetic", "synthetic short segments, few crossings")):
        part = df[df.dataset == dataset]
        if part.empty:
            continue
        plot_scaling(
            part, series="algorithm", colors=COLORS,
            theory={"brute force": ("n²", THEORY["n^2"]), "sweep": sweep_theory},
            xlabel="n (number of trips)" if dataset == "real" else "n (number of segments)",
            title=f"Segment intersection, counting all pairs ({what})", out=out(f"time_{dataset}"),
        )  # fmt: skip

    # the sweep against its own bound: time / ((n + k) log n) should stay flat
    sw = df[df.structure == "sweep"].copy()
    sw["bound"] = (sw.n + sw.output_size) * np.log2(sw.n)
    plot_scaling(
        sw, x="bound", series="dataset", theory={d: ("(n+k) log n", THEORY["n"]) for d in sw.dataset.unique()},
        colors=dict(zip(DATASETS, PALETTE[2:], strict=False)), xlabel="(n + k) log₂ n",
        title="Sweep time against its bound (synthetic: short segments)", out=out("sweep_bound"),
    )  # fmt: skip

    ks = df[df.structure == "brute_force"]
    plot_scaling(
        ks, y="output_size", series="dataset", colors=dict(zip(DATASETS, PALETTE[2:], strict=False)),
        theory={"real": ("n²", THEORY["n^2"]), "synthetic": ("n", THEORY["n"])}, xlabel="n (number of segments)",
        ylabel="intersecting pairs k", title="k against n (synthetic: short segments)", out=out("k"),
    )  # fmt: skip

    memory_plot(df[df.peak_mem_mb.notna()], out("memory"))


def memory_plot(mem, out: Path) -> None:
    """One panel per data set: brute force needs the same memory on both, so in one panel its lines would coincide."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), sharex=True, sharey=True)
    titles = {"real": f"taxi trips (sweep up to n = {SWEEP_MEMORY_MAX_N:,})", "synthetic": "synthetic short segments"}
    for ax, dataset in zip(axes, DATASETS, strict=True):
        part = mem[mem.dataset == dataset]
        if part.empty:
            continue
        plot_scaling(
            part, y="peak_mem_mb", series="algorithm", colors=COLORS, ax=ax,
            theory={a: ("n", THEORY["n"]) for a in COLORS}, title=titles[dataset],
            xlabel="n (number of trips)" if dataset == "real" else "n (number of segments)",
        )  # fmt: skip
        handles, labels = ax.get_legend_handles_labels()
        ax.get_legend().remove()
    fig.suptitle("Peak memory while counting")
    fig.tight_layout()
    # below the panels, so that it covers no data
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=4)
    fig.savefig(out)
    plt.close(fig)


def main(argv=None) -> None:
    parser = bench_arg_parser(__doc__.splitlines()[0])
    parser.add_argument("--resume", action="store_true", help="keep the rows already measured; measure the rest")
    parser.add_argument("--plots-only", action="store_true", help="redraw the figures from the existing CSV")
    parser.add_argument(
        "--figures-dir", type=Path, help="where to draw figures (default: report/figures; --quick: none)"
    )
    args = parser.parse_args(argv)
    out_csv = results_csv(NAME, args.quick)

    if not args.plots_only:
        sizes = bench_sizes(args.quick, segments=True)
        real = oracle.segments_from_trips(load_trips(max(sizes), columns=oracle.COLUMNS))
        done = done_rows(out_csv) if args.resume else {}
        bench = Benchmark(out_csv, fresh=not args.resume, repeats=1 if args.quick else config.REPEATS)
        run(bench, sizes, real, done)

    figures_dir = None if args.quick else config.FIGURES_DIR
    if args.figures_dir:
        figures_dir = args.figures_dir.resolve()  # plot_scaling puts relative paths inside report/figures
    if figures_dir is not None:
        plots(load_results(out_csv), figures_dir, "_quick" if args.quick else "")
    print(f"Results: {out_csv}" + (f"\nFigures: {figures_dir}" if figures_dir else ""))


if __name__ == "__main__":
    main()
