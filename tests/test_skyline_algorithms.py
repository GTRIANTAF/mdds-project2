"""BNL, SFS and D&C against the brute-force oracle."""

import numpy as np
import pytest

from common.synthetic import DISTRIBUTIONS, skyline_points
from skyline.bnl import skyline_bnl
from skyline.dnc import skyline_dnc
from skyline.oracle import skyline_oracle
from skyline.sfs import sfs_order, skyline_sfs

ALGORITHMS = {
    "bnl": skyline_bnl,
    "bnl_w1": lambda X, s: skyline_bnl(X, s, window_size=1),
    "bnl_w3": lambda X, s: skyline_bnl(X, s, window_size=3),
    "sfs": skyline_sfs,
    "sfs_w1": lambda X, s: skyline_sfs(X, s, window_size=1),
    "sfs_w3": lambda X, s: skyline_sfs(X, s, window_size=3),
    "dnc": skyline_dnc,
}


@pytest.fixture(params=list(ALGORITHMS), ids=list(ALGORITHMS))
def skyline(request):
    return ALGORITHMS[request.param]


def check(skyline, X, senses):
    expected = skyline_oracle(X, senses)
    got = skyline(X, senses)
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------- hand-made cases
def test_hand_example(skyline):
    # (trip_duration min, distance_km max)
    X = np.array([[10, 5], [20, 9], [15, 4], [30, 9], [5, 1]])
    assert skyline(X, ["min", "max"]).tolist() == [0, 1, 4]


def test_empty_and_single_point(skyline):
    assert skyline(np.empty((0, 2)), ["min", "max"]).tolist() == []
    assert skyline(np.array([[3.0, 4.0]]), ["min", "max"]).tolist() == [0]


def test_duplicates_are_all_kept(skyline):
    X = np.array([[1, 1], [2, 2], [1, 1], [1, 1], [0, 3]])
    assert skyline(X, ["min", "min"]).tolist() == [0, 2, 3, 4]


def test_all_points_equal(skyline):
    assert skyline(np.ones((50, 3)), ["min", "max", "min"]).tolist() == list(range(50))


def test_one_point_dominates_all(skyline):
    X = np.vstack([np.full((40, 2), 5.0), [[1.0, 1.0]]])
    assert skyline(X, ["min", "min"]).tolist() == [40]


def test_whole_input_is_skyline(skyline):
    x = np.arange(60, dtype=float)
    X = np.column_stack([x, -x])  # an anti-diagonal: nobody dominates anybody
    assert skyline(X, ["min", "min"]).tolist() == list(range(60))


def test_ties_on_first_axis(skyline):
    # same x, different y: only the best y survives (D&C sorts on x, so ties matter)
    X = np.array([[1, 5], [1, 3], [1, 3], [1, 4], [2, 1], [2, 2], [3, 0]])
    check(skyline, X, ["min", "min"])


@pytest.mark.parametrize("order", ["ascending", "descending"])
def test_presorted_input(skyline, order):
    rng = np.random.default_rng(3)
    X = rng.random((300, 2))
    X = X[np.argsort(X.sum(axis=1))]
    check(skyline, X if order == "ascending" else X[::-1], ["min", "min"])


# ---------------------------------------------------------------- random cases
@pytest.mark.parametrize("d", [1, 2, 3, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_oracle_with_many_ties(skyline, d, seed):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 8, (300, d)).astype(float)  # 8 values per axis: lots of ties and duplicates
    check(skyline, X, ["min", "max", "min", "max"][:d])


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
@pytest.mark.parametrize("d", [2, 3])
def test_matches_oracle_on_synthetic(skyline, distribution, d):
    X = skyline_points(500, d, distribution, seed=11)
    check(skyline, X, ["min"] * d)


def test_matches_oracle_taxi_like(skyline):
    # duration in seconds (min), straight-line km (max), integer seconds as in train.csv
    rng = np.random.default_rng(5)
    duration = rng.gamma(2.0, 400.0, 2000).round()
    km = np.round(duration / 3600 * rng.uniform(5, 40, 2000), 3)
    check(skyline, np.column_stack([duration, km]), ["min", "max"])


# ---------------------------------------------------------------- algorithm details
def test_bad_window_size():
    for f in (skyline_bnl, skyline_sfs):
        with pytest.raises(ValueError):
            f(np.ones((3, 2)), ["min", "min"], window_size=0)


def test_bad_input_rejected(skyline):
    with pytest.raises(ValueError):
        skyline(np.array([[1.0, np.nan]]), ["min", "max"])


@pytest.mark.parametrize("f", [skyline_bnl, skyline_sfs], ids=["bnl", "sfs"])
def test_small_window_needs_more_passes(f):
    X = skyline_points(400, 2, "anticorrelated", seed=1)  # a large skyline
    full, small = {}, {}
    f(X, ["min", "min"], stats=full)
    f(X, ["min", "min"], window_size=4, stats=small)
    assert full["passes"] == 1
    assert small["passes"] > 1


def test_sfs_order_puts_dominating_points_first():
    rng = np.random.default_rng(9)
    Y = rng.integers(0, 5, (200, 3)).astype(float)
    rank = np.empty(len(Y), dtype=int)
    rank[sfs_order(Y)] = np.arange(len(Y))
    for p in range(len(Y)):
        for q in range(len(Y)):
            if (Y[p] <= Y[q]).all() and (Y[p] < Y[q]).any():
                assert rank[p] < rank[q]


def test_sfs_does_fewer_comparisons_than_bnl():
    X = skyline_points(2000, 2, "independent", seed=4)
    bnl, sfs = {}, {}
    skyline_bnl(X, ["min", "min"], stats=bnl)
    skyline_sfs(X, ["min", "min"], stats=sfs)
    assert sfs["comparisons"] <= bnl["comparisons"]
