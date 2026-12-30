## 5. Task 2: Interval tree and segment tree (B)

### 5.1 Problem and data

Each trip is the closed interval `[pickup_ts, dropoff_ts]`, in whole seconds. A trip that ends at the second a window
starts overlaps it. Trips are identified by their row number, because many share the same pickup second.

We use the two trees for different questions:

| Structure | Workload |
|---|---|
| Interval tree | Which trips overlap a closed window `[a, b]`? |
| Segment tree | How many trips are active at second `t` (stabbing count)? What is the largest number active at one moment of `[a, b]` (max concurrency)? |

The sample sizes run from 10k to all 1,457,690 trips. No trips are filtered in the main results. The 2,056 trips over
6 hours (`duration_outlier`) are kept, although about 90 % of them last 23 hours or more and look like recording errors:
the median trip lasts 11 minutes. They make the interval tree's work harder, so we also ran the queries without them to see
how much they cost.

As an example, 883 trips overlap 12:00-14:00 on 14 March 2016, 109 are active at 13:00, and at most 117 are active at the same
moment of that window. Over the whole data set the maximum is 202 trips (187 without the trips over 6 hours).

### 5.2 Method

#### Interval tree

This is the augmented search tree of Cormen et al., ch. 14.3. It has one node per trip, ordered by pickup time and then
row number. Every node also stores `max_hi`, the latest dropoff in its subtree. A query skips a subtree when its `max_hi`
is before the window, and it skips the right subtree of a node that starts after the window.

To build the tree we sort the trips and make the middle one the root, then do the same for each half. On all trips this
gives height 21, the minimum possible. Inserts and deletes keep the tree balanced with AVL rotations, and an update is a
delete followed by an insert. We need the balancing because taxi trips arrive sorted by time, and in a plain search tree
that order produces a long list.

The tree also keeps a set of the row numbers it contains, so that it can refuse a trip that is already there. The set
takes about 64 MB on all trips and is included in the memory we measured.

#### Segment tree

We take all the pickup times and all the dropoff times + 1, and sort the distinct values. They cut the time axis into
slots, and the number of active trips cannot change inside a slot. All trips give 2,613,809 slot boundaries. A complete
binary tree stands over the slots, and each trip is counted in the O(log n) highest nodes that it covers completely.

Every node `v` has two numbers. `cover[v]` is how many trips are stored at `v`. `best[v]` is the largest number of active
trips in one slot below `v`, counting the trips stored in its subtree. The stabbing count is the sum of `cover` on the path
from a leaf to the root, and max concurrency combines O(log n) values of `best`. Because the nodes store only counts, the
memory is O(n). A segment tree that lists the trips in each node needs O(n log n).

The slots are fixed when the tree is built, so if a trip will be inserted later, its times have to be given in advance
(`universe`). The interval tree does not have this problem.

### 5.3 Complexity

| Operation | Interval tree | Segment tree |
|---|---|---|
| Build | O(n log n) | O(n log n) |
| Memory | O(n) | O(n) |
| Insert, delete, update | O(log n) | O(log n) |
| Overlap query, k trips reported | O(log n + min(n, k log n)) | not supported |
| Active trips at `t` | as an overlap query on `[t, t]` | O(log n) |
| Max concurrency in a window | not supported | O(log n) |

The overlap bound is not O(log n + k), which holds for the centered interval tree. Trips that start inside the window are
next to each other in the tree. Trips that started earlier and are still running are scattered among shorter ones, and
each can cost its own path from the root. Section 5.5 measures how close the real data comes to this worst case.

### 5.4 Correctness

We compared both trees with a brute-force scan of all trips (`src/intervals/oracle.py`). The tests use small random inputs
with many ties, and edge cases such as identical trips, trips that touch, and windows outside the data. They also run
mixed sequences of 600-900 inserts, deletes and updates and compare with the scan along the way. A `validate()` function
checks the whole tree: the order, the balance, and the values of `max_hi`, `cover` and `best`. Some small cases have
answers we worked out by hand, and max concurrency has a second, simpler oracle.

On the full data, the trees and the scan give the same answers for the example in 5.1. The benchmark also compares both
trees with the scan on 10 windows at every n, and stops if they differ.

There are 129 tests for this section, and all pass.

### 5.5 Experiments

Each batch has 200 queries, drawn once from all trips (seed 43) and reused for every n. Every timing is the median of 3
runs at every n, except the linear scan's queries, which run once. Dashed curves are the theory with one fitted constant.

#### Build time and memory

![Build time of both trees](../figures/intervals_build.png)
![Memory of both trees](../figures/intervals_memory.png)

TODO(final run): build time of both trees on all trips, and whether it follows n log n. TODO(final run): confirm the
memory, about 353 MB for the interval tree and 228 MB for the segment tree in a trial run. Memory grows linearly for both.
The interval tree needs more because every trip is a Python object. The segment tree keeps four numbers per leaf in
plain lists, but the number of leaves is rounded up to a power of two (4,194,304 on all trips), so its memory grows in steps.

#### Nodes visited by an overlap query

We also counted the tree nodes that each query visits, because this number is the same on every computer.

![Nodes visited per overlap query](../figures/intervals_overlap_visits.png)

| n | 1 min: k | visited | ratio | 1 h: k | visited | ratio | 24 h: k | visited | ratio |
|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0.7 | 13 | 0.95 | 3.3 | 16 | 0.96 | 55 | 68 | 0.99 |
| 100,000 | 8.0 | 32 | 1.29 | 35 | 59 | 1.15 | 555 | 579 | 1.01 |
| 1,000,000 | 77 | 189 | 1.95 | 341 | 452 | 1.25 | 5,556 | 5,667 | 1.02 |
| 1,457,690 | 113 | 272 | 2.05 | 496 | 656 | 1.27 | 8,093 | 8,253 | 1.02 |

*Means over 200 queries; ratio = visited / (log2 n + k).*

Over all seven sizes and five window widths the ratio is between 0.95 and 2.05, so on this data a query does about
log n + k work, far from the worst case. The ratio is largest for short windows, and there it grows with n. Most of the
trips that a 1-minute query reports had already started before the window, and these are the scattered trips of 5.3. In a
24-hour window most trips start inside it, and the ratio is close to 1.

#### Time of an overlap query

![Overlap query time against n](../figures/intervals_overlap_n.png)
![Overlap query time against k](../figures/intervals_overlap_k.png)

For a fixed window k grows in proportion to n, so the time has to grow with n as well. TODO(final run): time per query for
the 1 min and 24 h windows on all trips, the time of the linear scan, and whether the curves follow log n + k.

#### Trips over 6 hours

![Effect of the trips over 6 hours](../figures/intervals_outliers.png)

They are 0.14 % of the trips, but they raise `max_hi` in many subtrees, which then cannot be skipped. On all trips, a
1-minute query visits 272 nodes with them and 176 without, while it reports 113 and 101 trips. TODO(final run): the same
comparison in time.

#### Active trips at one moment and max concurrency

![Active trips at one moment](../figures/intervals_stab.png)
![Max concurrency in a 6-hour window](../figures/intervals_concurrency.png)

The interval tree has to report the active trips in order to count them, so its time grows with k. The segment tree only
walks from a leaf to the root. TODO(final run): time per query of both trees and of the scan on all trips, and whether the
segment tree follows log n.

#### Insert, delete and update

![Updates on the interval tree](../figures/intervals_updates_interval.png)
![Updates on the segment tree](../figures/intervals_updates_segment.png)

TODO(final run): time per operation on 10k and on all trips. If it grows faster than log n, a likely reason is the
CPU cache: a small tree fits in it and a large one does not, so each level costs more.

#### Which tree to use

The two trees do not replace each other. If we need to know which trips are active, or if new trips can have any pickup
and dropoff time, we have to use the interval tree. For counting active trips we would use the segment tree, because its
cost does not depend on how many trips are active.
