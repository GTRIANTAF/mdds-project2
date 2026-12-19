import calendar
from datetime import datetime

import numpy as np

from common.timeutil import parse_ts_column, time_window, to_ts, ts_to_str


def _expected(y, mo, d, h, mi, s):
    return calendar.timegm(datetime(y, mo, d, h, mi, s).timetuple())


def test_to_ts_uses_wall_clock_without_timezone():
    assert to_ts("2016-03-14 17:24:55") == _expected(2016, 3, 14, 17, 24, 55)
    assert to_ts("2016-03-14T17:24:55") == to_ts("2016-03-14 17:24:55")


def test_round_trip():
    assert ts_to_str(to_ts("2016-06-30 23:59:59")) == "2016-06-30 23:59:59"


def test_dst_day_is_still_86400_seconds():
    # 2016-03-13 is the US spring-forward day; we do no DST conversion
    assert to_ts("2016-03-14 00:00") - to_ts("2016-03-13 00:00") == 86_400


def test_time_window():
    lo, hi = time_window("2016-03-14", "12:00", "14:00")
    assert hi - lo == 2 * 3600
    assert lo == _expected(2016, 3, 14, 12, 0, 0)


def test_parse_column_marks_bad_strings():
    secs, valid = parse_ts_column(["2016-01-01 00:00:00", "not a date", "2016-01-01 00:00:10"])
    assert valid.tolist() == [True, False, True]
    assert secs.dtype == np.int64
    assert secs[2] - secs[0] == 10
