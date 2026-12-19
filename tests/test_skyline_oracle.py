import numpy as np
import pytest

from skyline.oracle import dominates, parse_dims, skyline_naive, skyline_oracle


def test_dominates():
    assert dominates([1, 1], [2, 2])
    assert dominates([1, 2], [2, 2])
    assert not dominates([1, 1], [1, 1])  # equal points do not dominate each other
    assert not dominates([1, 3], [2, 2])


def test_hand_example():
    # (trip_duration min, distance_km max)
    X = np.array(
        [
            [10, 5],  # 0 skyline
            [20, 9],  # 1 skyline
            [15, 4],  # 2 dominated by 0
            [30, 9],  # 3 dominated by 1
            [5, 1],  # 4 skyline
        ]
    )
    assert skyline_oracle(X, ["min", "max"]).tolist() == [0, 1, 4]
    assert skyline_naive(X, ["min", "max"]).tolist() == [0, 1, 4]


def test_duplicates_kept():
    X = np.array([[1, 1], [1, 1], [2, 2]])
    assert skyline_oracle(X, ["min", "min"]).tolist() == [0, 1]


def test_empty_and_single_point():
    assert skyline_oracle(np.empty((0, 2)), ["min", "max"]).tolist() == []
    assert skyline_oracle(np.array([[3.0, 4.0]]), ["min", "max"]).tolist() == [0]


@pytest.mark.parametrize("d", [2, 3, 4])
def test_vectorised_matches_naive(d):
    rng = np.random.default_rng(d)
    X = rng.integers(0, 20, (400, d)).astype(float)  # integers -> many ties
    senses = ["min", "max", "min", "max"][:d]
    np.testing.assert_array_equal(skyline_oracle(X, senses), skyline_naive(X, senses))


def test_no_skyline_point_is_dominated_and_all_others_are():
    rng = np.random.default_rng(7)
    X = rng.random((300, 3))
    sky = set(skyline_oracle(X, ["min"] * 3).tolist())
    for i in range(len(X)):
        dominated = any((X[j] <= X[i]).all() and (X[j] < X[i]).any() for j in range(len(X)))
        assert (i in sky) == (not dominated)


def test_bad_input_rejected():
    with pytest.raises(ValueError):
        skyline_oracle(np.array([[1.0, np.nan]]), ["min", "max"])
    with pytest.raises(ValueError):
        skyline_oracle(np.ones((3, 2)), ["min"])  # wrong number of senses
    with pytest.raises(ValueError):
        skyline_oracle(np.ones((3, 2)), ["min", "best"])


def test_parse_dims():
    assert parse_dims(["trip_duration:min", "distance_km:max", "passenger_count"]) == (
        ["trip_duration", "distance_km", "passenger_count"],
        ["min", "max", "min"],
    )
    with pytest.raises(ValueError):
        parse_dims(["trip_duration:best"])
