## 4. Task 1: 3D R-tree (A)

- Insert with quadratic split, STR bulk-load, range query (count and report), delete
  with condense-tree, update (delete + insert by trip id).
- Axis units: raw degrees and seconds; why least-enlargement, quadratic split and STR
  do not depend on axis scaling.
- Plots: build time vs n (insert vs STR); retained memory vs n; query time vs n per
  selectivity; query time vs output size k; insert, delete and update time per operation
  vs n.
- The spec's example query: pickups in a Manhattan rectangle, 12:00–14:00 on one day.
- **Caveat:** the data has no GPS points between pickup and dropoff, so no claim that a
  taxi passed through a region.
