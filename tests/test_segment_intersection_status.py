from fractions import Fraction as F

import numpy as np
import pytest

from segment_intersection.status import Status


def _event(st, p, remove=(), insert=()):
    """One event of rule R3 done by hand: move to p, remove L and C, insert U and C; check the tree."""
    st.sweep_to(p)
    for i in remove:
        st.remove(i)
    for i in insert:
        st.insert(i)
    st.validate()
    return list(st)


# ---------------------------------------------------------------- the order at one point
def test_order_by_y_on_the_sweep_line():
    segs = [(0, 5, 10, 5), (0, 0, 10, 2), (0, 9, 10, 1), (0, -4, 10, 8)]
    st = Status(segs)
    st.sweep_to((5, 100))  # x = 5: y = 5, 1, 5, 2
    for i in range(4):
        st.insert(i)
    st.validate()
    # 0 and 2 meet at (5, 5), below p: the order right of that point puts the smaller slope (2: -4/5) lower
    assert list(st) == [1, 3, 2, 0]


def test_segments_through_p_go_by_slope_vertical_last_collinear_by_row_id():
    segs = [
        (0, 2, 4, 2),  # 0: slope 0
        (0, 0, 4, 4),  # 1: slope 1
        (0, 4, 4, 0),  # 2: slope -1
        (2, 2, 2, 6),  # 3: vertical, starts at p
        (2, 2, 6, 2),  # 4: slope 0, collinear with 0
    ]
    st = Status(segs)
    st.sweep_to((2, 2))
    for i in [3, 4, 1, 0, 2]:
        st.insert(i)
    assert list(st) == [2, 0, 4, 1, 3]
    assert st.order([4, 3, 0, 2]) == [2, 0, 4, 3]
    assert st.containing() == [2, 0, 4, 1, 3]


# ---------------------------------------------------------------- whole events, as the sweep will do them
def test_two_segments_swap_at_their_crossing():
    st = Status([(0, 0, 4, 4), (0, 4, 4, 0)])
    assert _event(st, (0, 0), insert=[0]) == [0]
    assert _event(st, (0, 4), insert=[1]) == [0, 1]
    st.sweep_to((2, 2))
    assert st.containing() == [0, 1]  # C(p), in the order before p
    assert _event(st, (2, 2), remove=[0, 1], insert=[0, 1]) == [1, 0]  # swapped
    assert _event(st, (4, 0), remove=[1]) == [0]
    assert _event(st, (4, 4), remove=[0]) == []


def test_three_segments_through_one_point_reverse_as_a_group():
    segs = [(0, 0, 4, 4), (0, 2, 4, 2), (0, 4, 4, 0)]
    st = Status(segs)
    st.sweep_to((0, 0))
    _event(st, (0, 0), insert=[0])
    _event(st, (0, 2), insert=[1])
    _event(st, (0, 4), insert=[2])
    assert list(st) == [0, 1, 2]
    st.sweep_to((2, 2))
    c = st.containing()
    assert c == [0, 1, 2]
    assert _event(st, (2, 2), remove=c, insert=st.order(c)) == [2, 1, 0]


def test_vertical_segment_swaps_with_a_segment_crossing_it():
    segs = [(0, 1, 4, 3), (2, 0, 2, 4)]  # 0 crosses the vertical 1 at (2, 2)
    st = Status(segs)
    _event(st, (0, 1), insert=[0])
    assert _event(st, (2, 0), insert=[1]) == [1, 0]  # 0 is at y = 2 on x = 2, above the vertical's start
    assert st.above(1) == 0
    st.sweep_to((2, 2))
    assert st.containing() == [1, 0]
    assert _event(st, (2, 2), remove=[1, 0], insert=[0, 1]) == [0, 1]  # the vertical continues upwards: last
    st.sweep_to((2, 4))
    assert st.containing() == [1]
    assert _event(st, (2, 4), remove=[1]) == [0]


def test_collinear_overlap_keeps_row_id_order():
    segs = [(0, 0, 4, 0), (2, 0, 6, 0), (0, 3, 6, -3)]  # 0 and 1 overlap on [2, 4]; 2 crosses both at (3, 0)
    st = Status(segs)
    _event(st, (0, 0), insert=[0])
    _event(st, (0, 3), insert=[2])
    st.sweep_to((2, 0))
    assert st.containing() == [0]
    assert _event(st, (2, 0), remove=[0], insert=[0, 1]) == [0, 1, 2]
    st.sweep_to((3, 0))
    c = st.containing()
    assert c == [0, 1, 2]
    assert _event(st, (3, 0), remove=c, insert=st.order(c)) == [2, 0, 1]  # 2 goes below; 0 and 1 keep their order
    st.sweep_to((4, 0))
    assert st.containing() == [0, 1]
    assert _event(st, (4, 0), remove=[0, 1], insert=[1]) == [2, 1]


# ---------------------------------------------------------------- neighbours
def test_neighbours_of_a_point_and_of_a_segment():
    segs = [(0, 0, 10, 0), (0, 5, 10, 5), (0, 9, 10, 9), (0, 2, 10, 8)]
    st = Status(segs)
    st.sweep_to((5, 5))
    for i in range(4):
        st.insert(i)
    assert list(st) == [0, 1, 3, 2]  # 3 is at y = 5 on x = 5, like 1; right of p its larger slope puts it above 1
    assert st.containing() == [1, 3]
    assert st.below_point() == 0
    assert st.above_point() == 2
    assert (st.below(0), st.above(0)) == (None, 1)
    assert (st.below(1), st.above(1)) == (0, 3)
    assert (st.below(3), st.above(3)) == (1, 2)
    assert (st.below(2), st.above(2)) == (3, None)


def test_empty_status_has_no_neighbours():
    st = Status([(0, 0, 1, 1)])
    st.sweep_to((0, 0))
    assert st.below_point() is None and st.above_point() is None and st.containing() == []


# ---------------------------------------------------------------- refusals
def test_refusals():
    st = Status([(0, 0, 4, 4), (3, 3, 3, 3), (6, 0, 8, 1)])
    with pytest.raises(ValueError, match="sweep_to"):
        st.insert(0)
    st.sweep_to((1, 1))
    with pytest.raises(ValueError, match="zero length"):
        st.insert(1)
    with pytest.raises(ValueError, match="does not cross"):
        st.insert(2)
    st.insert(0)
    with pytest.raises(ValueError, match="already"):
        st.insert(0)
    with pytest.raises(KeyError):
        st.remove(2)
    with pytest.raises(ValueError, match="move back"):
        st.sweep_to((0, 5))
    with pytest.raises(TypeError):
        st.sweep_to((1.5, 1))


# ---------------------------------------------------------------- the tree itself
@pytest.mark.parametrize("seed", range(5))
def test_random_inserts_and_removes_keep_the_tree_sorted_and_balanced(seed):
    """Many segments across one sweep line, none through p: the order is simply y on the line."""
    rng = np.random.default_rng(seed)
    segs = np.column_stack([rng.integers(-1000, 0, 300), rng.integers(-1000, 1000, 300)])
    segs = np.column_stack([segs, rng.integers(1, 1000, 300), rng.integers(-1000, 1000, 300)])
    st = Status(segs)
    p = (0, F(1, 3))  # every y on x = 0 is a fraction with denominator dividing (x2 - x1); none is 1/3 here
    st.sweep_to(p)

    def y(i):
        x1, y1, x2, y2 = segs[i].tolist()
        return y1 + F(-x1) * (y2 - y1) / (x2 - x1)

    assert all(y(i) != p[1] for i in range(len(segs)))
    for i in rng.permutation(len(segs)).tolist():
        st.insert(i)
    st.validate()
    assert list(st) == sorted(range(len(segs)), key=lambda i: (y(i), i))
    gone = set(rng.choice(len(segs), size=200, replace=False).tolist())
    for i in gone:
        st.remove(i)
    st.validate()
    assert list(st) == sorted(set(range(len(segs))) - gone, key=lambda i: (y(i), i))
    assert len(st) == 100 and all(i not in st for i in gone)
    rest = list(st)
    for a, b in zip(rest, rest[1:], strict=False):
        assert st.above(a) == b and st.below(b) == a


def test_cached_keys_are_dropped_when_the_sweep_moves():
    """Keys depend on p: after sweep_to, nothing computed at the old point may be used."""
    st = Status([(0, 0, 4, 4), (0, 4, 4, 0), (0, 5, 4, 5)])  # 0 and 1 cross at (2, 2); 2 stays above both
    _event(st, (0, 0), insert=[0])
    _event(st, (0, 4), insert=[1])
    _event(st, (0, 5), insert=[2])
    assert st.above(0) == 1  # at x = 0: 0 below 1 below 2
    st.sweep_to((2, 2))
    assert st.containing() == [0, 1] and st.below_point() is None and st.above_point() == 2
    _event(st, (2, 2), remove=[0, 1], insert=[1, 0])
    assert st.above(1) == 0
    st.sweep_to((F(5, 2), F(5, 2)))  # a point on 0: the keys must be those of x = 5/2
    assert st.containing() == [0] and st.below_point() == 1 and st.above_point() == 2
