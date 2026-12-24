import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")  # no windows during tests


@pytest.fixture
def raw_rows():
    """Build ``n`` valid rows in the train.csv format, for unit tests only.

    The values follow a fixed pattern (trip i starts i minutes after
    2016-03-14 08:00 and lasts 600 + i seconds, near Midtown) so a test knows
    exactly what each row holds. Experiments always use the real train.csv.
    """

    def make(n: int) -> pd.DataFrame:
        i = np.arange(n)
        pickup = pd.Timestamp("2016-03-14 08:00:00") + pd.to_timedelta(i * 60, unit="s")
        duration = 600 + i
        dropoff = pickup + pd.to_timedelta(duration, unit="s")
        return pd.DataFrame(
            {
                "id": [f"id{k:07d}" for k in i],
                "vendor_id": 1 + i % 2,
                "pickup_datetime": pickup.strftime("%Y-%m-%d %H:%M:%S"),
                "dropoff_datetime": dropoff.strftime("%Y-%m-%d %H:%M:%S"),
                "passenger_count": 1 + i % 6,
                "pickup_longitude": -73.99 + (i % 100) * 1e-4,
                "pickup_latitude": 40.75 + (i % 37) * 1e-4,
                "dropoff_longitude": -73.95 - (i % 53) * 1e-4,
                "dropoff_latitude": 40.78 - (i % 41) * 1e-4,
                "store_and_fwd_flag": np.where(i % 50 == 0, "Y", "N"),
                "trip_duration": duration,
            }
        )

    return make


@pytest.fixture
def random_intervals():
    """Build ``n`` integer intervals ``(lo, hi)`` with many ties, like trips sharing a pickup or dropoff second."""

    def make(n: int, seed: int = 0, span: int = 1_000, max_len: int = 120) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        lo = rng.integers(0, span, n)
        return lo, lo + rng.integers(0, max_len, n)

    return make


@pytest.fixture
def trip_points():
    """Build ``n`` R-tree points (lon, lat, pickup_ts) spread like Manhattan pickups.

    ``ties=True`` snaps them to a coarse grid, so many trips share coordinates or the exact
    same point, like the real data.
    """

    def make(n: int, seed: int = 0, ties: bool = False) -> np.ndarray:
        rng = np.random.default_rng(seed)
        lon, lat = rng.normal(-73.98, 0.03, n), rng.normal(40.75, 0.03, n)
        pts = np.column_stack([lon, lat, rng.uniform(1.45e9, 1.4657e9, n)])
        if ties:
            pts = np.column_stack([np.round(pts[:, 0], 2), np.round(pts[:, 1], 2), np.round(pts[:, 2], -6)])
        return pts

    return make


@pytest.fixture
def insert_built():
    """Build an R-tree by inserting ``points`` one by one; trip ``i`` gets row id ``i``."""
    from rtree3d.rtree import RTree3D

    def make(points, M: int = 8):
        tree = RTree3D(max_entries=M)
        for i, p in enumerate(points):
            tree.insert(p, i)
        return tree

    return make
