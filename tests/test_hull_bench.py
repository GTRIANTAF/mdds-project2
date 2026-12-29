import importlib.util
from pathlib import Path

import numpy as np
import pytest

from common.bench import Benchmark
from common.plotting import load_results

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def bench_hull():
    spec = importlib.util.spec_from_file_location("bench_hull", ROOT / "bench" / "bench_hull.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _p1(n, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.integers(1, 5_000, n), rng.integers(1, 7, n)])


def test_check_accepts_the_hull(bench_hull):
    bench_hull.check(_p1(2_000))
    bench_hull.check(bench_hull.random_points(2_000))


@pytest.mark.parametrize(
    "damage",
    [
        lambda ids: ids[1:],  # a missing corner: some point is outside
        lambda ids: ids[::-1],  # clockwise
        lambda ids: [*ids[:1], *ids],  # a repeated corner
        lambda ids: ids[:2],  # not a polygon
    ],
)
def test_check_refuses_a_wrong_hull(bench_hull, monkeypatch, damage):
    points = bench_hull.random_points(500)
    wrong = damage(bench_hull.convex_hull(points))
    monkeypatch.setattr(bench_hull, "convex_hull", lambda p: wrong)
    with pytest.raises(AssertionError, match="wrong hull"):
        bench_hull.check(points)


def test_run_writes_every_row(bench_hull, tmp_path):
    csv = tmp_path / "hull.csv"
    bench_hull.run(Benchmark(csv, repeats=1, fresh=True, verbose=False), [100, 300], [20, 40], _p1(300))
    df = load_results(csv)
    assert df.operation.value_counts().to_dict() == {"hull": 4, "distinct_points": 2, "hull_small": 4}
    for _, part in df[df.operation == "hull_small"].groupby("n"):
        assert part.output_size.nunique() == 1  # the same number of vertices from both algorithms
