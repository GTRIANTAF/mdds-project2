## 5. Task 2: Interval tree and segment tree (B)

- Trips are closed intervals `[pickup_ts, dropoff_ts]` in whole seconds.
- Interval tree workload: report or count the trips that overlap a closed window `[a, b]`.
- Segment tree workload (temporal aggregation / stabbing):
  - `stab_count(t)`: how many trips are active at second `t`;
  - `max_concurrency(a, b)`: the largest number of trips active at one moment of `[a, b]`.
- Query batches: 200 per size, seed 43. Stabbing times are pickup times
  (`common.workload.sample_values`), windows start at a pickup time (`windows`). Both are drawn
  once from all trips and reused for every n.
- Long trips (`duration_outlier`, over 6 h) are kept in the main results and removed only in a
  comparison run. There are 2,056 of them; about 90 % last 23-24 h, so they look like recording
  errors rather than rides. Keeping them is the harder case for the interval tree: they raise
  `max_hi` in many subtrees. First measurement (final numbers come from the bench): a 60 s window
  query takes 245 us with them and 165 us without; the largest number of active trips is 202 and 187.
- Overlap reporting is O(min(n, k log n)) in the worst case, not O(log n + k).
- The segment tree's slots are fixed at build time: later inserts need their times in `universe`.
- Plots (`bench/bench_intervals.py`): build time, retained memory, query time vs n; query time vs output
  size k; insert, delete and update time vs n; the effect of the trips over 6 h.
- `intervals_overlap_visits.png` counts the tree nodes a query visits, so it does not depend on the machine.
  The mean is 0.95 to 2.05 times log n + k (n = 10k, 100k and all trips, five window widths), far below the
  worst case.
  With n = all trips and a 60 s window: 272 nodes, or 176 without the trips over 6 h.
- Builds and updates here are the median of 3 runs at every n (section 3 says one run from 500k trips on).
