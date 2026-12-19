# Report outline

Brief report, as the deliverables ask: experimental plots, correctness validation and
complexity discussion for every structure. Each owner writes their section on Day 10;
C assembles the report on Day 11.

Every task section uses the same five subsections, in this order:

1. **Problem and data**: what is indexed or computed, which columns, which sample sizes.
2. **Method**: the structure or algorithm and its operations; design choices.
3. **Complexity**: theoretical time and space for each operation.
4. **Correctness**: which brute-force oracle, on what inputs, how many checks, result.
5. **Experiments**: plots with the fitted theory curve; does measured scaling match theory?
   Explain any gap (Python constant factors, cache effects, output size k).

---

## 1. Introduction (C)
- Goal of the project, the dataset, the four tasks.

## 2. Dataset and preprocessing (A)
- Source: Kaggle NYC Taxi Trip Duration, `train.csv` only, and why.
- Cleaning rules and the table from `data/cleaning_report.json`
  (`python -m common.prepare_data` prints it in Markdown).
- Flags kept, not dropped: `duration_outlier`, `zero_length`.
- Conventions: time as local wall-clock seconds, UTM 18N for planar work, haversine for
  distance, NYC bounding box (a rectangle, not the city boundary).

## 3. Experimental setup (A)
- Machine (CPU, RAM, OS), Python and library versions.
- Harness: median of 3 runs, peak memory via tracemalloc in a separate run, seed 42,
  nested samples of n = 10k … all rows (1k–20k for segment intersection).

## 4. Task 1: 3D R-tree (A)
- Insert with quadratic split, STR bulk-load, range query (count and report), delete
  with condense-tree, update.
- Plots: build time vs n (insert vs STR), memory vs n, query time vs n, query time vs
  selectivity.
- The spec's example query: pickups in a Manhattan rectangle, 12:00–14:00 on one day.
- **Caveat:** the data has no GPS points between pickup and dropoff, so no claim that a
  taxi passed through a region.

## 5. Task 2: Interval tree and segment tree (B)
- Workload for the segment tree written out explicitly.
- Plots: build time, memory, query time vs n; query time vs output size k.

## 6. Task 3a: Convex hull (B)
- CH(P1), P1 = (trip_duration, passenger_count); passenger_count is discrete.
- Plot: hull time vs n.

## 7. Task 3b: Skyline and the SKYLINE OF operator (C)
- P2 = (trip_duration, distance_km), MIN duration, MAX distance.
- BNL, SFS, divide and conquer; the operator's grammar and how it runs on SQLite.
- Plots: time and space vs n per algorithm; skyline size; operator overhead.
- **Caveat:** distance_km is the straight-line distance, not the driven distance.

## 8. Task 4: Line segment intersection (D)
- Bentley–Ottmann vs O(n²) brute force; degenerate cases handled or assumed away.
- Plots: time vs n and vs (n + k) log n; memory; k vs n.
- **Caveat:** segments are straight lines, not road paths.

## 9. Conclusions (C)

## Appendix: reproduction
- Point to the README; list the exact commands that produce every figure.
