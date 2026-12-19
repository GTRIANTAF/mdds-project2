import csv
import gc
import json
import time
import weakref

import numpy as np
import pytest

from common import config
from common.bench import (
    COLUMNS,
    Benchmark,
    bench_sizes,
    default_output_size,
    measure_memory_mb,
    peak_memory_mb,
    repeats_for,
    results_csv,
    time_call,
)
from common.plotting import PALETTE, THEORY, fit_constant, load_results, plot_scaling, uses_output_size
from rtree3d.oracle import range_count, range_report


def test_setup_is_not_timed_and_feeds_fn():
    seconds, result = time_call(lambda x: x + 1, setup=lambda: (time.sleep(0.05), 41)[1], repeats=3)
    assert result == 42
    assert seconds < 0.04


def test_peak_memory_sees_numpy_allocation():
    mb = peak_memory_mb(lambda: np.ones(2_000_000))  # 16 MB of float64
    assert 15 < mb < 20


def test_output_size_rules():
    assert default_output_size([1, 2, 3]) == 3
    assert default_output_size(7) == 7
    assert default_output_size(np.zeros(5)) == 5
    assert default_output_size(None) is None
    assert default_output_size(True) is None
    assert default_output_size(1.5) is None
    assert default_output_size(np.int64(5)) == 5
    assert default_output_size(np.bool_(True)) is None


def test_benchmark_writes_agreed_columns(tmp_path):
    path = tmp_path / "r.csv"
    bench = Benchmark(path, repeats=2, verbose=False)
    bench.run("demo", "op", 10, lambda: list(range(10)), parameter="p=1")
    bench.run("demo", "op", 20, lambda: list(range(20)), measure_memory=False)
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == COLUMNS
    assert [r["output_size"] for r in rows] == ["10", "20"]
    assert rows[1]["peak_mem_mb"] == ""

    df = load_results(path)
    assert df["parameter"].tolist() == ["p=1", ""]


def test_fit_constant_recovers_scale():
    n = np.array([1e3, 1e4, 1e5])
    assert fit_constant(n, 3 * n * np.log2(n), THEORY["n log n"]) == pytest.approx(3)


def test_plot_scaling_writes_file(tmp_path):
    path = tmp_path / "r.csv"
    bench = Benchmark(path, repeats=1, measure_memory=False, verbose=False)
    for n in (100, 1000, 10000):
        bench.run("demo", "sum", n, lambda n=n: sum(range(n)))
    out = tmp_path / "fig.png"
    plot_scaling(load_results(path), theory={"sum": ("n", THEORY["n"])}, title="t", out=out)
    assert out.exists() and out.stat().st_size > 1000


def test_oracle():
    pts = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [1, 5, 1]], dtype=float)
    assert range_count(pts, (1, 1, 1), (2, 2, 2)) == 2  # closed box
    assert range_report(pts, (0, 0, 0), (1, 9, 1)).tolist() == [0, 1, 3]


class _Tree:  # stands in for a built structure; plain objects can be weak-referenced
    pass


def test_gc_is_off_while_timing_and_back_on_after():
    seen = []
    time_call(lambda: seen.append(gc.isenabled()), repeats=2)
    assert seen == [False, False]
    assert gc.isenabled()


def test_previous_result_is_released_before_next_repeat():
    refs = []

    def build():
        alive = [r() is not None for r in refs]  # earlier trees still in memory?
        tree = _Tree()
        refs.append(weakref.ref(tree))
        tree.alive_before = alive
        return tree

    _, last = time_call(build, repeats=3)
    assert last.alive_before == [False, False]


def test_retained_memory_is_the_structure_not_the_temporaries():
    def build():
        temp = np.ones(2_000_000)  # 16 MB, freed before returning
        keep = np.ones(1_000_000)  # 8 MB, returned
        del temp
        return keep

    peak, retained = measure_memory_mb(build)
    assert 22 < peak < 26  # 24e6 bytes = 22.9 MiB
    assert 7 < retained < 9  # 8e6 bytes = 7.6 MiB


def test_run_writes_retained_row_and_divides_by_batch(tmp_path):
    path = tmp_path / "r.csv"
    bench = Benchmark(path, repeats=1, verbose=False)
    bench.run("demo", "build", 10, lambda: np.ones(500_000), retained_operation="size")
    bench.run("demo", "delete", 10, lambda: time.sleep(0.02), batch=10, measure_memory=False)
    df = load_results(path)
    assert df["operation"].tolist() == ["build", "size", "delete"]
    assert df.loc[1, "peak_mem_mb"] == pytest.approx(500_000 * 8 / 2**20, rel=0.05)
    assert df.loc[2, "time_s"] < 0.01  # 20 ms for 10 operations
    assert df.loc[2, "parameter"] == "batch=10"


def test_run_queries_records_time_per_query_and_mean_output(tmp_path):
    path = tmp_path / "r.csv"
    bench = Benchmark(path, repeats=1, verbose=False, measure_memory=False)
    queries = [(0, 2), (0, 4), (0, 6)]
    row = bench.run_queries("demo", "q", 100, lambda lo, hi: list(range(lo, hi)), queries, parameter="p")
    assert row.output_size == 4
    assert row.parameter == "p;q=3"
    with pytest.raises(ValueError):
        bench.run_queries("demo", "q", 100, len, [])


def test_fresh_starts_a_new_csv_and_meta_is_written(tmp_path):
    path = tmp_path / "r.csv"
    Benchmark(path, verbose=False).run("demo", "op", 1, lambda: 1, measure_memory=False)
    Benchmark(path, verbose=False, fresh=True).run("demo", "op", 2, lambda: 2, measure_memory=False)
    assert load_results(path)["n"].tolist() == [2]
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert {"python", "numpy", "pandas", "platform", "git_commit"} <= meta.keys()


def test_repeat_policy_and_sizes():
    assert repeats_for(10_000) == config.REPEATS
    assert repeats_for(config.LARGE_N) == config.LARGE_N_REPEATS
    assert bench_sizes() == config.BENCH_SIZES
    assert bench_sizes(quick=True, segments=True) == config.QUICK_SEGMENT_BENCH_SIZES
    assert results_csv("rtree3d", quick=True).name == "rtree3d_quick.csv"


def test_output_sensitive_theory_uses_k(tmp_path):
    assert uses_output_size(THEORY["(n+k) log n"]) and not uses_output_size(THEORY["n"])
    n = np.array([1e3, 1e4, 1e5])
    k = np.array([10.0, 5e3, 1e6])
    y = 2 * (n + k) * np.log2(n)
    assert fit_constant(n, y, THEORY["(n+k) log n"], k) == pytest.approx(2)

    path = tmp_path / "r.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for ni, ki, yi in zip(n, k, y, strict=True):
            w.writerow(["demo", "sweep", int(ni), "", yi, "", ki])
    ax = plot_scaling(
        load_results(path), theory={"sweep": ("(n+k) log n", THEORY["(n+k) log n"])}, colors={"sweep": PALETTE[3]}
    )
    measured, fitted = ax.lines[:2]
    assert measured.get_color() == PALETTE[3]
    np.testing.assert_allclose(fitted.get_ydata(), y, rtol=1e-9)
