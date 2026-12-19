# Multi-Dimensional Data Structures — Project 2

Geometric data structures on the NYC Taxi Trip Duration dataset (Kaggle, `train.csv`):

| Task | Package | Owner |
|---|---|---|
| 1. 3D R-tree on (longitude, latitude, pickup_time) | `src/rtree3d/` | A |
| 2. Interval tree + segment tree on [pickup, dropoff] | `src/intervals/` | B |
| 3. Convex hull CH(P1) | `src/hull_skyline/` | B |
| 3. Skyline (BNL, SFS, D&C) + `SKYLINE OF` SQL operator | `src/hull_skyline/` | C |
| 4. Line segment intersection (Bentley–Ottmann) | `src/segments/` | D |

Every data structure is written from scratch. numpy/pandas are used for loading and
array handling, matplotlib for plots.

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -e ".[dev]"
```

The `-e` install makes the packages in `src/` importable everywhere
(`from common.data import load_trips`), including scripts in `bench/`.

## Data

1. Download the dataset from Kaggle: accept the competition rules, then **Download All**
   on the Data tab. Full steps in [data/README.md](data/README.md).
2. Extract and clean it once:

   ```bash
   python -m common.prepare_data --zip path/to/nyc-taxi-trip-duration.zip
   ```

   This copies `train.csv` into `data/`, writes `data/trips_clean.parquet` and
   `data/cleaning_report.json`, and prints how many rows each cleaning rule removed. The
   rules are listed in `src/common/data.py`. **Check the table:** 1,458,644 raw rows and
   1,457,690 after cleaning, or you are not on the same data as the rest of the team.
3. In your code:

   ```python
   from common.data import load_trips
   trips = load_trips(100_000)   # seeded random sample; load_trips() gives all rows
   ```

All experiments and figures use the real `train.csv`.

## Tests

```bash
pytest
```

Unit tests run without `train.csv`: they use a few hand-written rows (`tests/conftest.py`)
so each test knows exactly what the right answer is.

## Benchmarks

```bash
python bench/bench_example.py
```

Results go to `bench/results/*.csv`, figures to `report/figures/`.
Copy `bench/bench_example.py` as the start of your own benchmark script.

`common.bench.Benchmark` measures one operation per `run(...)` call:

```python
from common.bench import Benchmark

bench = Benchmark("bench/results/rtree3d.csv")
bench.run("rtree3d", "build_str", n, lambda: RTree3D.bulk_load(points))
bench.run("rtree3d", "range_count", n, lambda: tree.count(lo, hi), parameter="1% box")
# an operation that changes its input gets a fresh one from setup (not timed):
bench.run("rtree3d", "delete", n, lambda t: t.delete(p), setup=lambda: RTree3D.bulk_load(points))
```

Each call writes one CSV row: the median time of 3 runs, the peak memory of one extra
run, and the output size (`len()` of what the function returns, or the number itself).

## Shared conventions

These are fixed in `src/common/config.py`; change them there, not in your own code.

- **Cleaned columns:** `id, vendor_id, passenger_count, pickup_/dropoff_longitude,
  pickup_/dropoff_latitude, pickup_ts, dropoff_ts, trip_duration, store_and_fwd,
  pickup_x, pickup_y, dropoff_x, dropoff_y, distance_km, duration_outlier, zero_length`.
- **Time:** `pickup_ts`/`dropoff_ts` are int64 seconds of the local NYC wall clock as
  printed in the CSV (no time-zone or DST conversion). Use `common.timeutil.to_ts` and
  `time_window("2016-03-14", "12:00", "14:00")` to build query bounds.
- **Coordinates:** task 1 uses raw longitude/latitude. Task 4 uses `pickup_x/y`,
  `dropoff_x/y` in UTM zone 18N metres. Task 3 uses `distance_km`, a haversine
  straight-line distance, **not** the driven distance.
- **Flags, not drops:** `duration_outlier` (trip over 6 h) and `zero_length`
  (pickup == dropoff) are kept; each task states in the report whether it filters them.
- **Benchmarks:** `common.bench.Benchmark` — median of 3 runs, peak memory from a separate
  tracemalloc run, seed 42, sizes 10k, 50k, 100k, 250k, 500k, 1M, all
  (segment intersection: 1k–20k). CSV columns:
  `structure, operation, n, parameter, time_s, peak_mem_mb, output_size`.
- **Plots:** `common.plotting.plot_scaling` (log-log, shared style, fitted theory curve).
- **Correctness:** every structure is tested against a brute-force oracle in `tests/`.

## Layout

```
data/            train.csv and generated files (not in git)
src/common/      config, loading + cleaning, geometry, time, benchmark harness, plots
src/rtree3d/     task 1
src/intervals/   task 2
src/hull_skyline/ task 3
src/segments/    task 4
bench/           benchmark scripts; results/ holds the CSVs
tests/           pytest tests
report/          report outline and figures/
```

## Git

One branch per person, merge to `main` every evening.
