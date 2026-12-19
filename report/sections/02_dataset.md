## 2. Dataset and preprocessing (A)

- Source: Kaggle NYC Taxi Trip Duration, `train.csv` only, and why (test.csv has no
  dropoff time or duration).
- Cleaning rules and the table from `data/cleaning_report.json`
  (`python -m common.prepare_data` prints it in Markdown).
- Flags kept, not dropped: `duration_outlier`, `speed_outlier`, `zero_length`, and why
  (each task decides; the skyline is the one result they change a lot).
- Conventions: time as local wall-clock seconds (Kaggle's durations are wall-clock
  differences, also across the 2016-03-13 DST change), UTM 18N for planar work, haversine
  for distance, NYC bounding box (a rectangle, not the city boundary), closed intervals.
- Data properties that the structures must handle: float32 coordinate grid, shared
  points and endpoints, only 9 distinct passenger counts.
