## 7. Task 3b: Skyline and the SKYLINE OF operator (C)

- P2 = (trip_duration, distance_km), MIN duration, MAX distance.
- BNL, SFS, divide and conquer; the operator's grammar (`[DISTINCT]`, `MIN | MAX | DIFF`)
  and how it runs on SQLite.
- Skyline with and without `speed_outlier` trips (19 vs 50 points).
- Plots: time and space vs n per algorithm; skyline size; operator overhead. Because the
  real skyline is small, an extra plot on synthetic independent / correlated /
  anti-correlated data (`common.synthetic`) shows the dependence on skyline size,
  labelled as synthetic.
- **Caveat:** distance_km is the straight-line distance, not the driven distance.
