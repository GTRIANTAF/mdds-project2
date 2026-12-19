# Data

Nothing in this folder except this file goes into git. Never commit or upload `train.csv`
or files made from it: the repo is public, and Kaggle's competition rules only let
participants use the data, not pass it on. Each person downloads it themselves.

## 1. Download

1. Sign in to Kaggle and accept the competition rules once:
   https://www.kaggle.com/competitions/nyc-taxi-trip-duration/rules ("I Understand and Accept").
   Without this the download is refused.
2. On the **Data** tab, click **Download All**. You get `nyc-taxi-trip-duration.zip`
   (about 90 MB).

That zip holds three more zips (`train.zip`, `test.zip`, `sample_submission.zip`).
We only use `train.csv`, inside `train.zip`: `test.csv` has no `dropoff_datetime` or
`trip_duration`. Use the official Kaggle download, not a copy from another site.

## 2. Extract and clean

From the repo root, with the virtual environment active:

```bash
python -m common.prepare_data --zip path/to/nyc-taxi-trip-duration.zip
```

This copies `train.csv` into `data/` (nothing else is unpacked) and cleans it. A plain
`train.zip` works too. If you already have `data/train.csv`, leave out `--zip`.

It creates:

- `train.csv`: about 200 MB
- `trips_clean.parquet`: the cleaned trips every task loads with `common.data.load_trips`
- `cleaning_report.json`: rows dropped or flagged per rule, for the report

## 3. Check you got the same data as everyone else

The command prints a table. It must show:

| | Rows |
|---|---:|
| Raw rows | 1,458,644 |
| Dropped: pickup outside NYC bounding box | 250 |
| Dropped: dropoff outside NYC bounding box | 644 |
| Dropped: passenger_count == 0 | 60 |
| **Rows after cleaning** | **1,457,690** |
| Flagged (kept): duration_outlier | 2,056 |
| Flagged (kept): speed_outlier | 116 |
| Flagged (kept): zero_length | 5,779 |

All other rules drop 0 rows. If the raw count is not 1,458,644 you get a warning: your
`train.csv` is incomplete or a different file, so download it again. If the raw count
is right but the other numbers differ, someone changed `src/common/config.py`; pull the
latest `main`. After a pull that changes the cleaning (for example a new column), run
`python -m common.prepare_data` again.

`--nrows N` cleans only the first N rows, for a quick try. It writes
`trips_clean_sample.parquet` and `cleaning_report_sample.json`, never the full files.

## Things to know about the data

- Pickups run from 2016-01-01 to 2016-06-30.
- Of the 2,056 trips over 6 hours, 1,836 last between 23 and 24 hours (meters left
  running, most likely); the longest is 40.8 days. They are kept and marked in the
  `duration_outlier` column. Each task says in the report whether it filters them.
- 116 trips have a straight-line speed over 120 km/h (`speed_outlier`), up to 9,275 km/h
  (18 km in 7 seconds): broken records. They matter for the skyline (MIN trip_duration,
  MAX distance_km): with them, 7 of its 19 points are such records; without them the
  skyline has 50 points, all at or below 120 km/h. Task 3 reports both.
- 5,779 trips have identical pickup and dropoff coordinates (`zero_length`).
- Coordinates in the CSV are float32 values written out in decimal, so they lie on a grid
  of about 0.6 m. Many trips share exact points: 77k pickups share a location with another
  pickup, 18 share an exact (lon, lat, pickup time), and in a 20k sample 220 segment
  endpoints are shared. Structures must identify trips by row id, and task 4 must handle
  shared endpoints (see `common.geo.to_int_mm`).
- Only 4 trips have 7, 8 or 9 passengers; they form the top of the convex hull of
  (trip_duration, passenger_count), which has only 26,166 distinct points among 1.46M trips.
- Kaggle's `trip_duration` equals dropoff minus pickup on the wall clock for every trip,
  including trips over the DST change on 2016-03-13, which is why timestamps are kept as
  wall-clock seconds.
- The CSV is parsed exactly, so pandas 2 and pandas 3 produce bit-identical files.
