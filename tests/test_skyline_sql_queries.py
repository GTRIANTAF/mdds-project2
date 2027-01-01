"""Day 6: SKYLINE OF queries against two brute-force answers.

* ``brute_force``: nested loops in plain Python over the rows of the query before SKYLINE OF, with the skyline
  definition written out (DIFF groups, DISTINCT, NULL rows left out). It does not use the parser's senses helpers or
  any skyline algorithm of the package.
* ``reference_sql``: the whole query, ORDER BY / LIMIT included, rewritten as plain SQL with NOT EXISTS, so SQLite
  alone computes the answer.

The table looks like the cleaned trips, with ties, repeated rows, NULLs and few vendors, so DIFF and DISTINCT matter.
"""

import sqlite3

import numpy as np
import pytest

from skyline.executor import ALGORITHMS, execute
from skyline.sql_parser import SkylineQuery, parse

N = 600


@pytest.fixture(scope="module")
def con():
    rng = np.random.default_rng(7)
    duration = rng.integers(60, 3_600, N)
    distance = np.round(duration / 3_600 * rng.uniform(5, 40, N), 2)  # correlated with duration, like real trips
    rows = []
    for i in range(N):
        rows.append(
            [
                i,  # row_id
                f"id{i:07d}",
                int(rng.integers(1, 3)),  # vendor_id
                int(rng.integers(1, 7)),  # passenger_count
                int(duration[i]),
                float(distance[i]),
                int(rng.random() < 0.1),  # store_and_fwd
                int(rng.integers(0, 24)),  # pickup_hour
            ]
        )
    for i in range(0, N, 37):  # repeated skyline values: copies of an earlier row's duration and distance
        rows[i][4:6] = rows[i // 2][4:6]
    for i in range(5, N, 41):  # missing distances
        rows[i][5] = None
    for i in range(11, N, 53):  # missing flags: a DIFF group of their own
        rows[i][6] = None
    con = sqlite3.connect(":memory:")
    con.execute(
        "CREATE TABLE trips (row_id INTEGER PRIMARY KEY, id TEXT, vendor_id INTEGER, passenger_count INTEGER,"
        " trip_duration INTEGER, distance_km REAL, store_and_fwd INTEGER, pickup_hour INTEGER)"
    )
    con.executemany("INSERT INTO trips VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute("CREATE TABLE vendors (vendor_id INTEGER PRIMARY KEY, name TEXT)")
    con.executemany("INSERT INTO vendors VALUES (?, ?)", [(1, "Creative Mobile"), (2, "VeriFone")])
    con.commit()
    return con


P2 = "SKYLINE OF trip_duration MIN, distance_km MAX"
QUERIES = {
    "p2": f"SELECT * FROM trips {P2}",
    "where": f"SELECT * FROM trips WHERE passenger_count >= 2 AND pickup_hour BETWEEN 7 AND 10 {P2}",
    "diff": f"SELECT * FROM trips {P2}, vendor_id DIFF",
    "two_diffs_with_null_group": f"SELECT * FROM trips {P2}, vendor_id DIFF, store_and_fwd DIFF",
    "distinct": "SELECT row_id, trip_duration, distance_km FROM trips SKYLINE OF DISTINCT trip_duration MIN,"
    " distance_km MAX",
    "distinct_diff_order_by": "SELECT row_id, vendor_id, trip_duration, distance_km FROM trips"
    " SKYLINE OF DISTINCT trip_duration MIN, distance_km MAX, vendor_id DIFF ORDER BY vendor_id, trip_duration, row_id",
    "order_by_limit": f"SELECT * FROM trips {P2} ORDER BY distance_km DESC, row_id LIMIT 5",
    "group_by_having": "SELECT pickup_hour, AVG(trip_duration) AS avg_s, MAX(distance_km) AS max_km, COUNT(*) AS n"
    " FROM trips GROUP BY pickup_hour HAVING COUNT(*) >= 20"
    " SKYLINE OF avg_s MIN, max_km MAX, n MAX ORDER BY pickup_hour",
    "computed_aliases": "SELECT row_id, trip_duration / 60.0 AS minutes, distance_km / (trip_duration / 3600.0) AS kmh"
    " FROM trips WHERE distance_km > 0 SKYLINE OF minutes MIN, kmh MAX ORDER BY minutes, row_id",
    "three_dimensions": f"SELECT * FROM trips {P2}, passenger_count MAX",
    "sense_left_out_is_min": "SELECT * FROM trips SKYLINE OF trip_duration, distance_km MAX",
    "join_with_diff": "SELECT t.row_id, t.trip_duration, t.distance_km, v.name FROM trips AS t"
    " JOIN vendors AS v ON v.vendor_id = t.vendor_id"
    " SKYLINE OF t.trip_duration MIN, t.distance_km MAX, v.name DIFF ORDER BY name, row_id",
    "cte_and_subquery": "WITH longer AS (SELECT * FROM trips WHERE distance_km > 2)"
    " SELECT * FROM longer WHERE passenger_count IN"
    " (SELECT passenger_count FROM trips GROUP BY passenger_count HAVING COUNT(*) > 90) " + P2,
    "union_all": "SELECT row_id, trip_duration, distance_km FROM trips WHERE vendor_id = 1"
    f" UNION ALL SELECT row_id, trip_duration, distance_km FROM trips WHERE passenger_count > 4 {P2}",
    "one_max_dimension": "SELECT * FROM trips SKYLINE OF distance_km MAX",
    "all_min": "SELECT * FROM trips SKYLINE OF trip_duration MIN, passenger_count MIN, pickup_hour MIN",
    "empty": f"SELECT * FROM trips WHERE trip_duration < 0 {P2}",
}


# ---------------------------------------------------------------- brute force 1: nested loops in Python
def brute_force(rows: list[tuple], columns: list[str], q: SkylineQuery) -> list[tuple]:
    """Skyline rows in row order: no DIFF-equal row is at least as good everywhere and better somewhere."""
    where = {c.lower(): k for k, c in enumerate(columns)}
    compared = [(where[d.name.lower()], d.sense) for d in q.skyline.dimensions if d.sense != "diff"]
    diff = [where[d.name.lower()] for d in q.skyline.dimensions if d.sense == "diff"]
    rows = [r for r in rows if all(r[c] is not None for c, _ in compared)]

    def at_least_as_good(p, r):
        return all(p[c] <= r[c] if s == "min" else p[c] >= r[c] for c, s in compared)

    def better_somewhere(p, r):
        return any(p[c] < r[c] if s == "min" else p[c] > r[c] for c, s in compared)

    out = []
    for i, r in enumerate(rows):
        dominated = False
        for j, p in enumerate(rows):
            same_group = all(p[c] == r[c] for c in diff)
            if i != j and same_group and at_least_as_good(p, r) and better_somewhere(p, r):
                dominated = True
                break
        if not dominated:
            out.append(r)
    if q.skyline.distinct:
        key_columns = [c for c, _ in compared] + diff
        unique, seen = [], set()
        for r in out:
            key = tuple(r[c] for c in key_columns)
            if key not in seen:
                seen.add(key)
                unique.append(r)
        out = unique
    return out


# ---------------------------------------------------------------- brute force 2: the definition in plain SQL
def reference_sql(q: SkylineQuery, first_by: str = "row_id") -> str:
    """The query as plain SQL. DISTINCT keeps the row with the smallest ``first_by`` among equal ones."""
    dims = q.skyline.dimensions
    compared = [d for d in dims if d.sense != "diff"]
    le = " AND ".join(f"o.{d.quoted} {'<=' if d.sense == 'min' else '>='} s.{d.quoted}" for d in compared)
    lt = " OR ".join(f"o.{d.quoted} {'<' if d.sense == 'min' else '>'} s.{d.quoted}" for d in compared)
    same = "".join(f" AND o.{d.quoted} IS s.{d.quoted}" for d in dims if d.sense == "diff")
    s_ok = " AND ".join(f"s.{d.quoted} IS NOT NULL" for d in compared)
    o_ok = " AND ".join(f"o.{d.quoted} IS NOT NULL" for d in compared)
    where = f"{s_ok} AND NOT EXISTS (SELECT 1 FROM base AS o WHERE {o_ok}{same} AND {le} AND ({lt}))"
    if q.skyline.distinct:
        equal = " AND ".join(f"o.{d.quoted} IS s.{d.quoted}" for d in dims)
        where += f" AND NOT EXISTS (SELECT 1 FROM base AS o WHERE {equal} AND o.{first_by} < s.{first_by})"
    return f"WITH base AS ({q.base_sql}) SELECT s.* FROM base AS s WHERE {where} {q.tail_sql}"


def _sorted(rows):
    return sorted(rows, key=repr)


# ---------------------------------------------------------------- the tests
def test_there_are_enough_queries():
    assert len(QUERIES) >= 10


@pytest.mark.parametrize("name", QUERIES)
@pytest.mark.parametrize("algorithm", sorted(ALGORITHMS))
def test_skyline_matches_the_python_brute_force(con, name, algorithm):
    q = parse(QUERIES[name])
    cur = con.execute(q.base_sql)
    rows, columns = cur.fetchall(), [d[0] for d in cur.description]
    without_tail = SkylineQuery(q.base_sql, q.skyline).to_sql()
    res = execute(con, without_tail, algorithm=algorithm)
    assert res.rows == brute_force(rows, columns, q)  # same rows, in the order SQLite returned them
    assert res.columns == columns


@pytest.mark.parametrize("name", QUERIES)
def test_whole_query_matches_the_plain_sql_definition(con, name):
    q = parse(QUERIES[name])
    expected = con.execute(reference_sql(q)).fetchall()
    got = execute(con, QUERIES[name]).rows
    if "ORDER BY" in q.tail_sql.upper():  # every ORDER BY here is a total order
        assert got == expected
    else:
        assert _sorted(got) == _sorted(expected)


def test_the_queries_are_not_trivial(con):
    """The data must exercise what the queries are about."""
    sizes = {name: len(execute(con, sql).rows) for name, sql in QUERIES.items()}
    assert sizes["empty"] == 0
    assert all(sizes[name] > 0 for name in QUERIES if name != "empty")
    assert sizes["diff"] > sizes["p2"]  # DIFF adds the skylines of the other vendor
    assert sizes["three_dimensions"] > sizes["p2"]
    assert sizes["order_by_limit"] == 5
    res = execute(con, QUERIES["p2"])
    assert res.skipped_nulls > 0  # rows with a NULL distance were left out
    assert execute(con, QUERIES["two_diffs_with_null_group"]).groups == 6  # 2 vendors x (0, 1, NULL)
    plain = len(execute(con, f"SELECT row_id, trip_duration, distance_km FROM trips {P2}").rows)
    assert sizes["distinct"] < plain  # the repeated rows are in the skyline, and DISTINCT drops them


def test_on_the_real_trips():
    """The P2 skyline of 10k cleaned trips through SQL equals the oracle's. Skipped without the data."""
    pytest.importorskip("pyarrow")
    from common.data import load_trips
    from skyline.oracle import skyline_oracle

    try:
        df = load_trips(10_000, columns=["trip_duration", "distance_km"])
    except FileNotFoundError:
        pytest.skip("data/trips_clean.parquet not prepared")
    con = sqlite3.connect(":memory:")
    df.to_sql("trips", con, index_label="row_id")
    res = execute(con, f"SELECT row_id FROM trips {P2}")
    expected = skyline_oracle(df[["trip_duration", "distance_km"]].to_numpy(), ["min", "max"])
    assert [r[0] for r in res.rows] == expected.tolist()
