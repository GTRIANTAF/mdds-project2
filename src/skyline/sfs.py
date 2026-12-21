"""Sort-Filter-Skyline (SFS), Chomicki, Godfrey, Gryz and Liang, ICDE 2003.

BNL with the input presorted by a monotone score: if p dominates q, p comes first.
Then no point can dominate a point read before it, so:

* a point that survives the window is a skyline point, and is output at once;
* window points are never removed, so there are no timestamps.

The score is the sum of the (min-space) coordinates, with the coordinates
themselves as a tie-break. If p dominates q then sum(p) <= sum(q) even with float
rounding, and on a tie p comes first lexicographically, so the order is monotone.

With a bounded window, a point that finds the window full goes to the overflow
list; the next pass starts with an empty window (its points are already output)
and reads the overflow in the same sorted order.

Cost: O(n log n) for the sort plus O(n * |skyline|) dominance tests.
"""

import numpy as np

from .oracle import to_min_space


def sfs_order(Y: np.ndarray) -> np.ndarray:
    """Row order by (sum of coordinates, coordinates): a topological order of dominance."""
    keys = [Y[:, k] for k in range(Y.shape[1] - 1, -1, -1)] + [Y.sum(axis=1)]
    return np.lexsort(keys) if len(Y) else np.empty(0, dtype=np.int64)


def skyline_sfs(X, senses: list[str], window_size: int | None = None, stats: dict | None = None) -> np.ndarray:
    """Sorted row indices of the skyline of ``X`` (shape (n, d)), the same as ``skyline_oracle``.

    ``window_size`` caps the window (None: unbounded). If ``stats`` is a dict, it gets
    ``passes`` and ``comparisons`` (dominance tests), for the report.
    """
    if window_size is not None and window_size < 1:
        raise ValueError("window_size must be at least 1")
    Y = to_min_space(X, senses)
    points = [tuple(p) for p in Y.tolist()]
    pending = sfs_order(Y).tolist()
    result: list[int] = []
    passes = comparisons = 0

    while pending:
        passes += 1
        window: list[tuple] = []
        overflow: list[int] = []
        for i in pending:
            q = points[i]
            dominated = False
            for r in window:
                comparisons += 1
                # r was read first, so q cannot dominate r: one test is enough
                if r != q and all(a <= b for a, b in zip(r, q, strict=True)):
                    dominated = True
                    break
            if dominated:
                continue
            if window_size is None or len(window) < window_size:
                window.append(q)
                result.append(i)
            else:
                overflow.append(i)
        pending = overflow

    if stats is not None:
        stats.update(passes=passes, comparisons=comparisons)
    return np.array(sorted(result), dtype=np.int64)
