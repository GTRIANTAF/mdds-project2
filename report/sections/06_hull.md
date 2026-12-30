## 6. Task 3a: Convex hull (B)

### 6.1 Problem and data

We compute the convex hull of P1 = {(trip_duration, passenger_count)}, with the duration in seconds, for 10k to all
1,457,690 trips. No trips are filtered in the main result.

`passenger_count` is discrete: it takes only the values 1 to 9. P1 therefore lies on 9 horizontal lines and is full of
equal and collinear points. All trips together have 26,166 distinct points.

### 6.2 Method

Andrew's monotone chain:

1. Sort the points by duration, then by passenger count.
2. Scan them from left to right and keep the lower chain: while the last two kept points and the new one do not make a left
   turn, drop the last kept point. The upper chain is the same scan from right to left.
3. Join the two chains. The result is the hull in counter-clockwise order.

Because P1 has so many ties, equal points are merged after the sort and the scans see only distinct points. A turn of
exactly zero also drops the middle point, so a point inside an edge is never reported as a vertex. All the coordinates
are integers and Python integers do not overflow, so every turn test is exact.

### 6.3 Complexity

The sort takes O(n log n). The scans take O(d) for d distinct points, because each point is added once and dropped at most
once per chain. In total this is O(n log n) time and O(n) memory. The brute-force hull used as a baseline takes O(n³).

### 6.4 Correctness

The brute-force algorithm takes every pair of points and keeps it as an edge of the hull if all the other points are on its
left or on the edge itself. It gave the same vertices as the monotone chain on 32 random inputs, many of them with ties,
and on the small inputs of the benchmark. We also tested the special cases: no points, one point, all points equal, all
points on one line, very large coordinates, and the same points in a different order.

Brute force is too slow for the large inputs, so there the benchmark checks three things at every size: the hull is strictly
convex, its vertices are input points, and it contains every point. Only the convex hull satisfies all three.

There are 51 tests for this section, and all pass.

### 6.5 Results and experiments

#### The hull of the trips

The hull of all trips has 7 vertices. As (seconds, passengers) they are (1, 1), (3526282, 1), (560, 9), (104, 8), (15, 7),
(2, 6), (1, 2).

![P1 and its convex hull](../figures/hull_points.png)

A few unusual trips decide its shape. The right corner is a single trip of 40.8 days, which is almost certainly a recording error.
Without the trips over 6 hours the hull has 9 vertices: the corner moves to (20828, 1), and (21411, 2) and (20449, 5) appear.

The corners (560, 9), (104, 8) and (15, 7) are three of the only 4 trips with more than 6 passengers. Without those 4
the hull has 5 vertices, and its upper edge runs from (2, 6) to (86377, 6).

So CH(P1) tells us about the most extreme records in the data. It says very little about a typical trip.

#### Time and memory

We measured the algorithm on the trips and on synthetic points, uniform in a square.
The synthetic points are needed because the trips have so few distinct points:

| n (trips) | 10,000 | 50,000 | 100,000 | 250,000 | 500,000 | 1,000,000 | 1,457,690 |
|---|---|---|---|---|---|---|---|
| distinct points | 4,272 | 9,651 | 12,641 | 16,800 | 20,240 | 23,930 | 26,166 |
| hull vertices | 7 | 8 | 7 | 5 | 7 | 8 | 7 |

![Hull time against n](../figures/hull_time.png)
![Hull memory against n](../figures/hull_memory.png)

*Both figures: trips and synthetic points. Every size is the median of 3 runs.*

On the trips the scan, which is a Python loop, sees only the distinct points, and their number grows much slower than n.
The sort runs in numpy and is fast. In our trial runs the total therefore grew slower than n log n at small n. Nearly all
the synthetic points are distinct, so there both steps grow with n. TODO(final run): time on all trips and on
as many synthetic points, and whether the synthetic curve follows n log n. TODO(final run): confirm the peak memory, about
56 MB on the trips and 302 MB on the synthetic points in a trial run.

#### Comparison with brute force

We ran both algorithms on 50 to 400 synthetic points.

![Monotone chain and brute force](../figures/hull_brute_force.png)

*Synthetic points.*

TODO(final run): time of both algorithms at n = 400, and whether brute force follows n³.
