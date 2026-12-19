"""Timestamp convention shared by every task.

The CSV timestamps are New York local wall-clock times with no zone. We store
them as int64 **seconds since 1970-01-01 00:00 of that wall clock**, with no
time-zone or daylight-saving conversion. So "12:00 on 2016-03-14" in a query
is exactly the 12:00 printed in the CSV, and a day is always 86 400 seconds.
"""

import numpy as np
import pandas as pd

_EPOCH = pd.Timestamp("1970-01-01")
_ONE_SECOND = pd.Timedelta(seconds=1)
CSV_FORMAT = "%Y-%m-%d %H:%M:%S"


def to_ts(when: str) -> int:
    """'2016-03-14 12:00' (or '2016-03-14T12:00:00') -> int seconds."""
    return int((pd.Timestamp(when) - _EPOCH) // _ONE_SECOND)


def ts_to_str(ts) -> str:
    """int seconds -> 'YYYY-MM-DD HH:MM:SS' in the same wall-clock convention."""
    return (_EPOCH + pd.Timedelta(seconds=int(ts))).strftime(CSV_FORMAT)


def time_window(day: str, start: str, end: str) -> tuple[int, int]:
    """Closed window on one day: time_window('2016-03-14', '12:00', '14:00')."""
    return to_ts(f"{day} {start}"), to_ts(f"{day} {end}")


def parse_ts_column(values) -> tuple[np.ndarray, np.ndarray]:
    """Parse CSV timestamp strings to int64 seconds.

    Returns ``(seconds, valid)``. Where ``valid`` is False the string could
    not be parsed and ``seconds`` holds 0; callers must drop those rows.
    Works the same on pandas 2 (ns resolution) and pandas 3 (us resolution).
    """
    dt = pd.to_datetime(pd.Series(values), format=CSV_FORMAT, errors="coerce")
    valid = dt.notna().to_numpy()
    secs = np.zeros(len(dt), dtype=np.int64)
    secs[valid] = dt[valid].to_numpy().astype("datetime64[s]").astype(np.int64)
    return secs, valid
