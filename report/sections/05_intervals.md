## 5. Task 2: Interval tree and segment tree (B)

- Trips are closed intervals `[pickup_ts, dropoff_ts]` in whole seconds.
- Interval tree workload: report or count the trips that overlap a closed window `[a, b]`.
- Segment tree workload (temporal aggregation / stabbing):
  - `stab_count(t)`: how many trips are active at second `t`;
  - `max_concurrency(a, b)`: the largest number of trips active at one moment of `[a, b]`.
- Query batches: 200 per size, seed 43. Stabbing times are pickup times
  (`common.workload.sample_values`), windows start at a pickup time (`windows`). Both are drawn
  once from all trips and reused for every n.
- Overlap reporting is O(min(n, k log n)) in the worst case, not O(log n + k).
- The segment tree's slots are fixed at build time: later inserts need their times in `universe`.
- Plots: build time, retained memory, query time vs n; query time vs output size k.
