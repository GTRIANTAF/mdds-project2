## 6. Task 3a: Convex hull (B)

- CH(P1), P1 = (trip_duration, passenger_count); passenger_count is discrete (9 values),
  so P1 has many duplicate and collinear points; how the algorithm handles them.
  - Points inside an edge are dropped, so only true corners are vertices. Equal points are merged after
    the sort: the 1,457,690 trips have 26,166 distinct points.
- CH(P1) on all trips, counter-clockwise, as (seconds, passengers): (1, 1), (3526282, 1), (560, 9),
  (104, 8), (15, 7), (2, 6), (1, 2).
- Effect of `duration_outlier` and of the 4 trips with 7–9 passengers: the hull is decided by a few odd trips.
  - The right corner is one trip of 40.8 days. Without `duration_outlier` trips it moves to 20,828 s and the
    corners (21411, 2) and (20449, 5) appear.
  - (560, 9), (104, 8) and (15, 7) are three of the 4 trips with 7–9 passengers. Without those 4 the top edge
    runs from (2, 6) to (86377, 6).
  - All trips are kept in the main result, like in Task 2.
- Correctness: O(n^3) brute-force hull on small inputs. On all trips: every point is inside the hull, and the
  vertices equal the brute-force hull of the shortest and longest trip for each passenger count.
- Plot: hull time vs n.
