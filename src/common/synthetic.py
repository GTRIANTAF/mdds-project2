"""Synthetic skyline inputs (Borzsonyi et al., ICDE 2001): only for extra plots, labelled as synthetic.

The real skyline has ~20-50 points, too few to show how BNL/SFS/D&C depend on skyline size.
Points lie in [0, 1]^d, smaller is better on every axis.
"""

import numpy as np

from . import config

DISTRIBUTIONS = ("independent", "correlated", "anticorrelated")


def skyline_points(n: int, d: int = 2, distribution: str = "independent", seed: int = config.SEED) -> np.ndarray:
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"distribution must be one of {DISTRIBUTIONS}")
    rng = np.random.default_rng(seed)
    if distribution == "independent":
        return rng.random((n, d))
    out = np.empty((0, d))
    while len(out) < n:  # rejection sampling into the unit cube
        m = 2 * (n - len(out)) + 16
        if distribution == "correlated":  # near the diagonal
            pts = rng.random((m, 1)) + rng.normal(0.0, 0.05, (m, d))
        else:  # near the plane sum(x) = d/2: good on one axis means bad on another
            u = rng.random((m, d))
            pts = u - u.mean(axis=1, keepdims=True) + rng.normal(0.5, 0.05, (m, 1))
        out = np.vstack([out, pts[np.all((pts >= 0) & (pts <= 1), axis=1)]])
    return out[:n]
