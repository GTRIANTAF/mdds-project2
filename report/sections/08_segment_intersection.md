## 8. Task 4: Line segment intersection (D)

- Bentley–Ottmann vs O(n²) brute force; exact integer-millimetre coordinates
  (`common.geo.to_int_mm`); degenerate cases (shared endpoints, vertical and zero-length
  segments, collinear overlaps) and how each is handled.
- Plots: time vs n and vs (n + k) log n (`THEORY["(n+k) log n"]`); memory; k vs n.
- **Caveat:** segments are straight lines, not road paths.
