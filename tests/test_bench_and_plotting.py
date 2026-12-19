import csv
import time

import numpy as np
import pytest

from common.bench import COLUMNS, Benchmark, default_output_size, peak_memory_mb, time_call
from common.plotting import THEORY, fit_constant, load_results, plot_scaling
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
