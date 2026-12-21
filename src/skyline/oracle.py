"""Brute-force O(n^2) skyline oracle: the ground truth BNL, SFS and D&C are tested against.

A point p DOMINATES q if p is at least as good as q on every dimension and strictly
better on at least one. The skyline is the set of points no other point dominates.
Duplicates of a skyline point are all kept (neither dominates the other).

Points are identified by row id, not coordinates (some trips share an exact point).
Each dimension has a sense, "min" or "max"; "max" columns are negated internally so
that smaller is always better.

Usage (needs data/trips_clean.parquet, see the README):
    python -m skyline.oracle --n 10000
    python -m skyline.oracle --n 2000 --dim trip_duration:min --dim distance_km:max --check-naive
"""

import argparse
import time

import numpy as np

DEFAULT_DIMS = ["trip_duration:min", "distance_km:max"]


def to_min_space(X, senses: list[str]) -> np.ndarray:
    """Float copy of ``X`` (shape (n, d)) with the "max" columns negated, so smaller is better."""
    if any(s not in ("min", "max") for s in senses):
        raise ValueError(f"senses must be 'min' or 'max', got {senses}")
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != len(senses):
        raise ValueError(f"X must have shape (n, {len(senses)}), got {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or inf: clean the data first")
    signs = np.array([1.0 if s == "min" else -1.0 for s in senses])
    return X * signs


def dominates(p, q) -> bool:
    """True when p dominates q; both already in min-space."""
    return all(a <= b for a, b in zip(p, q, strict=True)) and any(a < b for a, b in zip(p, q, strict=True))


def skyline_naive(X, senses: list[str]) -> np.ndarray:
    """Pure-Python double loop. Obviously correct, very slow: use for n up to ~2k."""
    Y = to_min_space(X, senses).tolist()
    keep = [i for i, q in enumerate(Y) if not any(dominates(p, q) for j, p in enumerate(Y) if j != i)]
    return np.array(keep, dtype=np.int64)


def skyline_oracle(X, senses: list[str]) -> np.ndarray:
    """Sorted row indices of the skyline points.

    The same O(n^2) comparisons as :func:`skyline_naive`, vectorised per row with numpy
    (10k rows in about a second).
    """
    Y = to_min_space(X, senses)
    is_sky = np.ones(len(Y), dtype=bool)
    for i in range(len(Y)):
        at_least_as_good = (Y <= Y[i]).all(axis=1)
        strictly_better = (Y < Y[i]).any(axis=1)
        is_sky[i] = not (at_least_as_good & strictly_better).any()
    return np.flatnonzero(is_sky)


def parse_dims(specs: list[str]) -> tuple[list[str], list[str]]:
    """["trip_duration:min", "distance_km:max"] -> (columns, senses). A missing sense means min."""
    cols, senses = [], []
    for spec in specs:
        col, _, sense = spec.partition(":")
        sense = sense or "min"
        if sense not in ("min", "max"):
            raise ValueError(f"bad sense in {spec!r}, use column:min or column:max")
        cols.append(col)
        senses.append(sense)
    return cols, senses


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10_000, help="trips to load with load_trips (default 10000)")
    ap.add_argument(
        "--dim",
        action="append",
        default=None,
        help=f"column:min|max, repeatable (default: {' '.join(DEFAULT_DIMS)})",
    )
    ap.add_argument("--out", default=None, help="optional CSV with the skyline rows")
    ap.add_argument("--check-naive", action="store_true", help="also run the pure-Python version and compare")
    args = ap.parse_args(argv)

    from common.data import load_trips  # pandas only for the command line, not for the tests

    cols, senses = parse_dims(args.dim or DEFAULT_DIMS)
    df = load_trips(args.n, columns=cols)
    X = df[cols].to_numpy(dtype=np.float64)

    t = time.perf_counter()
    sky = skyline_oracle(X, senses)
    dt = time.perf_counter() - t
    print(f"[oracle] n={len(X):,} dims={list(zip(cols, senses, strict=True))} -> skyline size {len(sky)} in {dt:.2f}s")

    if args.check_naive:
        t = time.perf_counter()
        ref = skyline_naive(X, senses)
        dt = time.perf_counter() - t
        print(f"[naive ] skyline size {len(ref)} in {dt:.2f}s, match={np.array_equal(ref, sky)}")

    if args.out:
        df.iloc[sky].assign(row_id=sky).to_csv(args.out, index=False)
        print(f"[oracle] wrote {args.out}")


if __name__ == "__main__":
    main()
