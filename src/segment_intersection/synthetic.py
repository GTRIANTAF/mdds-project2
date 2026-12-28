"""Synthetic short segments for Task 4: only for the extra experiment with few crossings, labelled as synthetic.

On the taxi trips about 10% of all pairs intersect, so k grows like n^2 and the sweep's O((n + k) log n) is no better
than brute force. To show the other regime, these segments keep k close to linear in n:

* starts uniform in a square whose area grows with n (side ``SIDE_PER_ROOT_N * sqrt(n)``), so the density of
  segments stays the same at every n;
* a random direction and a length uniform in [0, ``MAX_LENGTH``].

Two random segments of lengths l1 and l2 in an area A cross with probability about 2 l1 l2 / (pi A), so
k ~ n^2 E[l]^2 / (pi A) = n (MAX_LENGTH / 2)^2 / (pi SIDE_PER_ROOT_N^2), about 0.7 n with the values below (a little
less in practice: segments near the border have fewer neighbours). Coordinates are integers, like the trips in
millimetres, so the same exact code runs on them.
"""

import numpy as np

from common import config

SIDE_PER_ROOT_N = 1_000
MAX_LENGTH = 3_000


def short_segments(n: int, seed: int = config.SEED) -> np.ndarray:
    """int64 array (n, 4) of short random segments ``(x1, y1, x2, y2)`` at a density that does not depend on n."""
    rng = np.random.default_rng(seed)
    side = int(round(SIDE_PER_ROOT_N * np.sqrt(n)))
    start = rng.integers(0, side + 1, size=(n, 2))
    angle = rng.uniform(0, 2 * np.pi, n)
    length = rng.uniform(0, MAX_LENGTH, n)
    end = start + np.rint(np.column_stack([np.cos(angle), np.sin(angle)]) * length[:, None]).astype(np.int64)
    return np.column_stack([start, end]).astype(np.int64)
