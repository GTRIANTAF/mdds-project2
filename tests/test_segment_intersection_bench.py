import importlib.util
from pathlib import Path

import numpy as np
import pytest

from common.bench import Benchmark
from common.plotting import load_results
from segment_intersection import oracle
from segment_intersection.synthetic import MAX_LENGTH, SIDE_PER_ROOT_N, short_segments

ROOT = Path(__file__).resolve().parents[1]


def _bench_module():
    spec = importlib.util.spec_from_file_location("bench_si", ROOT / "bench" / "bench_segment_intersection.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- synthetic short segments
def test_short_segments_shape_and_bounds():
    segs = short_segments(500, seed=1)
    assert segs.shape == (500, 4) and segs.dtype == np.int64
    side = round(SIDE_PER_ROOT_N * np.sqrt(500))
    assert ((segs[:, :2] >= 0) & (segs[:, :2] <= side)).all()
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    assert lengths.max() <= MAX_LENGTH + 1  # rounding to integers adds at most half a unit per axis
    assert (short_segments(500, seed=1) == segs).all()  # seeded


def test_short_segments_have_few_crossings():
    """k grows about linearly with n: about 0.7 crossings per segment."""
    for n in (1_000, 2_000):
        k = oracle.count_intersections(short_segments(n))
        assert 0.3 * n < k < 1.0 * n


def test_oracle_count_matches_its_pairs():
    segs = np.random.default_rng(0).integers(0, 6, size=(60, 4))
    assert oracle.count_intersections(segs) == len(oracle.intersecting_pairs(segs))


# ---------------------------------------------------------------- the bench script, on small inputs
def test_run_writes_rows_with_equal_k_and_resume_skips_them(tmp_path):
    bench_si = _bench_module()
    real = short_segments(120, seed=9)  # stands in for the trips: few crossings keep the test fast
    csv = tmp_path / "si.csv"
    bench_si.run(Benchmark(csv, repeats=1, fresh=True, verbose=False), [60, 120], real, set())
    df = load_results(csv)
    assert len(df) == 2 * 2 * 2  # 2 sizes x 2 data sets x 2 algorithms
    for _, part in df.groupby(["n", "parameter"]):
        assert part.output_size.nunique() == 1  # sweep and brute force found the same k
    assert df.peak_mem_mb.notna().all()  # small n: memory measured everywhere

    done = bench_si.done_rows(csv)
    assert ("sweep", 120, "data=real") in done
    bench_si.run(Benchmark(csv, repeats=1, fresh=False, verbose=False), [60, 120], real, done)
    assert len(load_results(csv)) == 8  # nothing measured twice


def test_run_stops_when_k_differs(tmp_path, monkeypatch):
    bench_si = _bench_module()
    monkeypatch.setitem(bench_si.ALGORITHMS, "sweep", lambda segs: -1)
    real = np.random.default_rng(5).integers(0, 50_000, size=(40, 4))
    with pytest.raises(AssertionError, match="sweep k"):
        bench_si.run(Benchmark(tmp_path / "x.csv", repeats=1, fresh=True, verbose=False), [40], real, set())


def test_plots_draw_every_figure(tmp_path):
    bench_si = _bench_module()
    real = short_segments(150, seed=9)
    csv = tmp_path / "si.csv"
    bench_si.run(Benchmark(csv, repeats=1, fresh=True, verbose=False), [50, 100, 150], real, set())
    bench_si.plots(load_results(csv), tmp_path / "fig")
    names = sorted(p.name for p in (tmp_path / "fig").iterdir())
    assert names == [
        f"segment_intersection_{x}.png" for x in ("k", "memory", "sweep_bound", "time_real", "time_synthetic")
    ]
