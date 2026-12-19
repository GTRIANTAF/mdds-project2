# Data

Nothing in this folder except this file goes into git.

## Download train.csv

The dataset is a Kaggle competition, so you must accept its rules once with your own
Kaggle account: open https://www.kaggle.com/competitions/nyc-taxi-trip-duration/rules
and click "I Understand and Accept".

Then either:

- **Browser:** on the competition's Data tab, download `train.zip`, unzip it, and put
  `train.csv` here (`data/train.csv`, about 200 MB, 1,458,644 rows).
- **Kaggle CLI** (needs an API token in `~/.kaggle/kaggle.json`):

  ```bash
  pip install kaggle
  kaggle competitions download -c nyc-taxi-trip-duration -f train.zip -p data
  ```

  Unzip `data/train.zip` so that `data/train.csv` exists.

Only `train.csv` is used: `test.csv` has no `dropoff_datetime` or `trip_duration`.

## Prepare

```bash
python -m common.prepare_data
```

Creates:

- `trips_clean.parquet`: the cleaned trips every task loads with `common.data.load_trips`
- `cleaning_report.json`: rows dropped or flagged per rule, for the report
