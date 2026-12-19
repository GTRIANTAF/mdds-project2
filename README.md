# Multi-Dimensional Data Structures — Project 2

Geometric data structures on the NYC Taxi Trip Duration dataset (Kaggle, `train.csv`):

| Task | Package | Bench script | Owner |
|---|---|---|---|
| 1. 3D R-tree on (longitude, latitude, pickup_time) | `src/rtree3d/` | `bench/bench_rtree3d.py` | A |
| 2. Interval tree + segment tree on [pickup, dropoff] | `src/intervals/` | `bench/bench_intervals.py` | B |
| 3a. Convex hull CH(P1) | `src/hull/` | `bench/bench_hull.py` | B |
| 3b. Skyline (BNL, SFS, D&C) + `SKYLINE OF` SQL operator | `src/skyline/` | `bench/bench_skyline.py` | C |
| 4. Line segment intersection (Bentley–Ottmann) | `src/segment_intersection/` | `bench/bench_segment_intersection.py` | D |

Every data structure is written from scratch. numpy/pandas are used for loading and
array handling, matplotlib for plots, sqlite3 (standard library) for the SQL operator.

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements-lock.txt   # the exact versions the whole team uses
pip install -e . --no-deps
```

The `-e` install makes the packages in `src/` importable everywhere
(`from common.data import load_trips`), including scripts in `bench/`.
`requirements-lock.txt` pins every package, so results do not depend on who ran them;
`pyproject.toml` only gives the allowed ranges.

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
   (`--nrows 50000` is a quick try; it writes `trips_clean_sample.parquet` instead, so it
   never overwrites the full file.)
3. In your code:

   ```python
   from common.data import load_trips

   trips = load_trips(100_000)  # seeded random sample; load_trips() gives all rows
   ```

All main experiments and figures use the real `train.csv`. Synthetic data
(`common.synthetic`) is only for extra experiments the real data cannot show, such as
skylines of different sizes, and its figures say so in the caption.

## Tests

```bash
pytest
ruff check . && ruff format --check .
```

Unit tests run without `train.csv`: they use a few hand-written rows (`tests/conftest.py`)
so each test knows exactly what the right answer is. GitHub Actions runs both commands on
every push (Python 3.11 and 3.13 with the locked versions, and Python 3.11 with pandas 2).
Run `ruff format .` before you commit, so nobody's commit reformats someone else's code.

## Benchmarks

```bash
python bench/run_all.py --quick      # every task, small sizes: checks everything runs (minutes)
python bench/run_all.py              # every task, all sizes: the results in the report (hours)
python bench/run_all.py --only rtree3d
python bench/bench_example.py        # the demo; copy it to start bench/bench_<task>.py
```

Results go to `bench/results/<task>.csv` (plus `<task>.meta.json`: machine, versions, git
commit), figures to `report/figures/`. `--quick` results go to `<task>_quick.csv`, which git
ignores. **The final results come from one machine** (named in the report, section 3), so
that all timings are comparable; until then, commit only `--quick`-free runs you mean to keep.

Every bench script follows `bench/bench_example.py`: a `main(argv=None)`, a `--quick` flag
from `bench_arg_parser`, `Benchmark(results_csv("<task>", args.quick), fresh=True)`, and
sizes from `bench_sizes()`.

```python
from common.bench import Benchmark, bench_arg_parser, bench_sizes, results_csv
from common.workload import boxes_for_selectivity, random_ids

bench = Benchmark(results_csv("rtree3d"), fresh=True)
# build: time, peak memory, and a second row "size_str" with the memory the tree keeps
bench.run("rtree3d", "build_str", n, lambda: RTree3D.bulk_load(points), retained_operation="size_str")
# queries: a batch of 200 boxes, generated once from all trips and reused for every n
boxes = boxes_for_selectivity(all_points, 0.001)
bench.run_queries("rtree3d", "range_count", n, tree.count, boxes, parameter="sel=0.1%")
# an operation that changes its input gets a fresh one from setup (not timed),
# and does a batch of operations per call; time_s is per operation
ids = random_ids(n, 1000)
bench.run(
    "rtree3d",
    "delete",
    n,
    lambda t: [t.delete(points[i], i) for i in ids],
    setup=lambda: RTree3D.bulk_load(points),
    batch=len(ids),
)
```

How the harness measures (details in `src/common/bench.py`):

- **Time:** median of 3 runs (1 run from n = 500k on), `time.perf_counter`, with the
  cyclic garbage collector **off** during the timed call and the previous run's result
  freed first. With the collector on, building a million small objects took 65–100 %
  longer and the cost per item grew with n, which would distort the complexity fits.
- **Memory:** one extra run under `tracemalloc`. `peak_mem_mb` is the peak during the
  call: tree plus temporaries for a build, only scratch memory for a query. The memory
  the finished structure keeps is the separate `size_*` row (`retained_operation`).
- **Queries:** one query takes well under a millisecond, too little to time on its own, so
  `run_queries` times the whole batch; `time_s` is the time per query and `output_size`
  the mean output size k per query. `parameter` gets `;q=200` appended.

## Shared conventions

These are fixed in `src/common/config.py`; change them there, not in your own code.
Constants used by one task only go in that task's package.

- **Cleaned columns:** `id, vendor_id, passenger_count, pickup_/dropoff_longitude,
  pickup_/dropoff_latitude, pickup_ts, dropoff_ts, trip_duration, store_and_fwd,
  pickup_x, pickup_y, dropoff_x, dropoff_y, distance_km, duration_outlier,
  speed_outlier, zero_length`.
- **Time:** `pickup_ts`/`dropoff_ts` are int64 seconds of the local NYC wall clock as
  printed in the CSV (no time-zone or DST conversion). Use `common.timeutil.to_ts` and
  `time_window("2016-03-14", "12:00", "14:00")` to build query bounds.
- **Closed intervals everywhere:** a box or window `[lo, hi]` includes both ends, so
  `time_window(..., "12:00", "14:00")` includes a pickup at 14:00:00. The oracles and
  `common.workload` use the same rule.
- **Coordinates:** task 1 uses raw longitude/latitude. Task 4 uses `pickup_x/y`,
  `dropoff_x/y` in UTM zone 18N metres; `common.geo.to_int_mm` snaps them to integer
  millimetres for exact orientation tests. Task 3 uses `distance_km`, a haversine
  straight-line distance, **not** the driven distance.
- **Flags, not drops:** `duration_outlier` (trip over 6 h), `speed_outlier`
  (straight-line speed over 120 km/h, impossible) and `zero_length` (pickup == dropoff) are
  kept; each task states in the report whether it filters them.
- **Identity:** a trip is its row number in the sample (`load_trips(n)` row `i`), never
  its coordinates: some trips share an exact (lon, lat, time).
- **Benchmarks:** seed 42 for samples, 43 for query workloads; sizes 10k, 50k, 100k, 250k,
  500k, 1M, all (segment intersection: 1k–20k). CSV columns:
  `structure, operation, n, parameter, time_s, peak_mem_mb, output_size`.
- **Plots:** `common.plotting.plot_scaling` (log-log, shared style, fitted theory curve;
  output-sensitive curves such as `THEORY["(n+k) log n"]` use the measured k).
- **Correctness:** every structure is tested against a brute-force oracle in `tests/`.

## Layout

```
data/                     train.csv and generated files (not in git)
src/common/               config, loading + cleaning, geometry, time, benchmark harness,
                          query workloads, synthetic data, plots
src/rtree3d/              task 1
src/intervals/            task 2
src/hull/                 task 3a
src/skyline/              task 3b
src/segment_intersection/ task 4
bench/                    bench_<task>.py scripts, run_all.py; results/ holds the CSVs
tests/                    pytest tests, test_<task>_*.py per task
report/                   outline.md, sections/ (one file per author), figures/
tools/make_submission.py  builds the ZIP to hand in
```

## Working in parallel

- One branch per person; merge to `main` through a pull request once the GitHub Actions
  tests pass, at least every evening.
- Each person edits their own package, `bench/bench_<task>.py`, `tests/test_<task>_*.py`
  and `report/sections/<NN>_<task>.md`. Changes to shared files (`src/common/`, this
  README, `pyproject.toml`, `requirements-lock.txt`) go in a small separate PR that A
  reviews, so the others can pull them the same day.

## Submission

```bash
python tools/make_submission.py      # -> dist/mdds-project2.zip
```

The ZIP holds everything git tracks: code, data-preparation scripts, this README, the
results CSVs, the figures and the report. It never holds the data: Kaggle's rules only let
participants use `train.csv`, not pass it on, so the grader downloads it as described in
[data/README.md](data/README.md) and runs `python -m common.prepare_data`, then
`python bench/run_all.py`.
