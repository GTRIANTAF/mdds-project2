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
| Flagged (kept): zero_length | 5,779 |

All other rules drop 0 rows. If the raw count is not 1,458,644 you get a warning: your
`train.csv` is incomplete or a different file, so download it again. If the raw count
is right but the other numbers differ, someone changed `src/common/config.py`; pull the
latest `main`.

## Things to know about the data

- Pickups run from 2016-01-01 to 2016-06-30.
- Of the 2,056 trips over 6 hours, 1,836 last between 23 and 24 hours (meters left
  running, most likely); the longest is 40.8 days. They are kept and marked in the
  `duration_outlier` column. Each task says in the report whether it filters them.
- 5,779 trips have identical pickup and dropoff coordinates (`zero_length`).
