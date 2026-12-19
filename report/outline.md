# Report outline

Brief report, as the deliverables ask: experimental plots, correctness validation and
complexity discussion for every structure. Each owner writes their sections on Day 10;
C assembles the report on Day 11.

Each section is its own file in `sections/`, so four people can write at the same time
without merge conflicts. Edit only your own files:

| File | Section | Owner |
|---|---|---|
| `sections/01_introduction.md` | 1. Introduction | C |
| `sections/02_dataset.md` | 2. Dataset and preprocessing | A |
| `sections/03_setup.md` | 3. Experimental setup | A |
| `sections/04_rtree3d.md` | 4. Task 1: 3D R-tree | A |
| `sections/05_intervals.md` | 5. Task 2: Interval tree and segment tree | B |
| `sections/06_hull.md` | 6. Task 3a: Convex hull | B |
| `sections/07_skyline.md` | 7. Task 3b: Skyline and SKYLINE OF | C |
| `sections/08_segment_intersection.md` | 8. Task 4: Line segment intersection | D |
| `sections/09_conclusions.md` | 9. Conclusions | C |
| `sections/10_appendix_reproduction.md` | Appendix: reproduction | A |

The files are concatenated in this order into the final report (`report/report.pdf`),
which `tools/make_submission.py` puts in the ZIP.

Every task section uses the same five subsections, in this order:

1. **Problem and data**: what is indexed or computed, which columns, which sample sizes,
   which flagged trips (if any) are filtered.
2. **Method**: the structure or algorithm and its operations; design choices.
3. **Complexity**: theoretical time and space for each operation.
4. **Correctness**: which brute-force oracle, on what inputs, how many checks, result.
5. **Experiments**: plots with the fitted theory curve; does measured scaling match theory?
   Explain any gap (Python constant factors, cache effects, output size k).
   Figures on synthetic data say so in the caption.
