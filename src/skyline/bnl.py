"""Block-Nested-Loops (BNL) skyline, Borzsonyi, Kossmann and Stocker, ICDE 2001.

Each point read from the input is compared with a window of candidate points:

* a window point dominates it: the point is dropped;
* it dominates window points: they are dropped, and it enters the window;
* neither: it enters the window, or, if the window is full, goes to an overflow
  list (the paper's temporary file), which is read again in the next pass.

A window point is final once it has been compared with every other surviving point.
Points that entered the window after the overflow list got ``s`` points still have to
meet those first ``s`` points in the next pass, so every window point carries that
``s`` as a timestamp: in the next pass it is output when reading reaches position
``s``. With ``window_size=None`` the window never fills and one pass is enough.

Cost: O(n * w) dominance tests per pass for a window of w points, so about
O(n * |skyline|) when the window holds the whole skyline; at worst O(n^2).
"""

import numpy as np

from .oracle import to_min_space


def skyline_bnl(X, senses: list[str], window_size: int | None = None, stats: dict | None = None) -> np.ndarray:
    """Sorted row indices of the skyline of ``X`` (shape (n, d)), the same as ``skyline_oracle``.

    ``window_size`` caps the window (None: unbounded). If ``stats`` is a dict, it gets
    ``passes`` and ``comparisons`` (dominance tests), for the report.
    """
    if window_size is not None and window_size < 1:
        raise ValueError("window_size must be at least 1")
    points = [tuple(p) for p in to_min_space(X, senses).tolist()]
    pending = list(range(len(points)))
    window: list[tuple[int, int, int]] = []  # (row id, timestamp, pass it entered in)
    result: list[int] = []
    passes = comparisons = 0

    while pending:
        passes += 1
        overflow: list[int] = []
        # every window point now comes from the previous pass; once reading reaches its
        # timestamp it has met every point, and is output
        stamps = sorted(t for _, t, _ in window)
        next_stamp = 0  # index into stamps
        for pos, i in enumerate(pending):
            if next_stamp < len(stamps) and stamps[next_stamp] <= pos:
                while next_stamp < len(stamps) and stamps[next_stamp] <= pos:
                    next_stamp += 1
                result.extend(j for j, t, p in window if t <= pos and p < passes)
                window = [w for w in window if not (w[1] <= pos and w[2] < passes)]

            q = points[i]
            dominated = False
            survivors = []
            for w in window:
                comparisons += 1
                r = points[w[0]]
                le = ge = True  # r <= q and r >= q on every axis
                for a, b in zip(r, q, strict=True):
                    if a > b:
                        le = False
                    elif a < b:
                        ge = False
                if le and r != q:  # r dominates q
                    dominated = True
                    break
                if not (ge and r != q):  # q does not dominate r: r stays
                    survivors.append(w)
            if dominated:
                continue  # q dominated: the window is unchanged (q cannot dominate any of it)
            window = survivors
            if window_size is None or len(window) < window_size:
                window.append((i, len(overflow), passes))
            else:
                overflow.append(i)

        # the whole input of this pass has been read: points from earlier passes are final,
        # and so are this pass's points if nothing went to overflow
        done = [w for w in window if w[2] < passes or not overflow]
        result.extend(j for j, _, _ in done)
        window = [w for w in window if not (w[2] < passes or not overflow)]
        pending = overflow

    result.extend(j for j, _, _ in window)
    if stats is not None:
        stats.update(passes=passes, comparisons=comparisons)
    return np.array(sorted(result), dtype=np.int64)
