import numpy as np
import pytest

from common.timeutil import to_ts
from rtree3d.example import MIDTOWN, query_box
from rtree3d.rtree import RTree3D


def test_example_query_edges_are_inclusive():
    """Pickups on the edges of the rectangle and at exactly 12:00 and 14:00 count; one step outside does not."""
    lon0, lat0, lon1, lat1 = MIDTOWN
    noon, two = to_ts("2016-03-14 12:00"), to_ts("2016-03-14 14:00")
    inside = [(-73.98, 40.76, noon + 60), (lon0, lat0, noon), (lon1, lat1, two)]
    outside = [
        (-73.98, 40.76, noon - 1),
        (-73.98, 40.76, two + 1),
        (-73.98, 40.76, noon + 86_400),  # same hour, next day
        (lon0 - 1e-6, 40.76, noon + 60),
        (-73.98, lat1 + 1e-6, noon + 60),
    ]
    lo, hi = query_box()
    points = np.array(inside + outside)
    trees = [RTree3D.bulk_load(points, max_entries=4), RTree3D(max_entries=4)]
    for i, p in enumerate(points):
        trees[1].insert(p, i)
    for tree in trees:
        assert sorted(tree.range_report(lo, hi)) == [0, 1, 2]
        assert tree.range_count(lo, hi) == 3


def test_example_query_rejects_a_reversed_box():
    with pytest.raises(ValueError, match="min <= max"):
        query_box((-73.97, 40.75, -73.99, 40.77))
    with pytest.raises(ValueError, match="start <= end"):
        query_box(start="14:00", end="12:00")
