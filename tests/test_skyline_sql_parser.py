import re
import sqlite3

import numpy as np
import pytest

from skyline.sql_parser import Dimension, SkylineSyntaxError, parse

BASE = "SELECT id, trip_duration, distance_km FROM trips"


def dims(q):
    return [(d.name, d.sense) for d in q.skyline.dimensions]


# ---------------------------------------------------------------- the clause
def test_basic_min_max():
    q = parse(f"{BASE} SKYLINE OF trip_duration MIN, distance_km MAX")
    assert q.base_sql == BASE
    assert q.tail_sql == ""
    assert not q.skyline.distinct
    assert dims(q) == [("trip_duration", "min"), ("distance_km", "max")]
    assert q.skyline.senses == ["min", "max"]
    assert q.skyline.diff == ()


def test_keywords_are_case_insensitive():
    q = parse(f"{BASE} skyline of distinct trip_duration min, distance_km Max")
    assert q.skyline.distinct
    assert dims(q) == [("trip_duration", "min"), ("distance_km", "max")]


def test_diff_dimensions():
    q = parse(f"{BASE} SKYLINE OF vendor_id DIFF, trip_duration MIN, passenger_count DIFF, distance_km MAX")
    assert [d.name for d in q.skyline.compared] == ["trip_duration", "distance_km"]
    assert [d.name for d in q.skyline.diff] == ["vendor_id", "passenger_count"]
    assert q.skyline.senses == ["min", "max"]


def test_distinct():
    q = parse(f"{BASE} SKYLINE OF DISTINCT trip_duration MIN, distance_km MAX")
    assert q.skyline.distinct
    assert len(q.skyline.dimensions) == 2


def test_single_dimension():
    assert dims(parse(f"{BASE} SKYLINE OF trip_duration MIN")) == [("trip_duration", "min")]


def test_quoted_and_qualified_names():
    q = parse(
        'SELECT * FROM trips t SKYLINE OF t.trip_duration MIN, "distance km" MAX, '
        '`a``b` MIN, [vendor id] DIFF, t."x""y" MAX'
    )
    assert q.skyline.dimensions == (
        Dimension("trip_duration", "t.trip_duration", "min"),
        Dimension("distance km", '"distance km"', "max"),
        Dimension("a`b", "`a``b`", "min"),
        Dimension("vendor id", "[vendor id]", "diff"),
        Dimension('x"y', 't."x""y"', "max"),
    )


# ---------------------------------------------------------------- where the clause sits
def test_where_group_by_having_stay_in_base():
    base = (
        "SELECT vendor_id, AVG(trip_duration) AS d, MAX(distance_km) AS km FROM trips "
        "WHERE passenger_count > 1 GROUP BY vendor_id HAVING COUNT(*) > 10"
    )
    q = parse(f"{base} SKYLINE OF d MIN, km MAX")
    assert q.base_sql == base
    assert dims(q) == [("d", "min"), ("km", "max")]


def test_order_by_and_limit_go_to_tail():
    q = parse(f"{BASE} SKYLINE OF trip_duration MIN, distance_km MAX ORDER BY distance_km DESC LIMIT 5;")
    assert q.base_sql == BASE
    assert q.tail_sql == "ORDER BY distance_km DESC LIMIT 5"
    assert parse(f"{BASE} SKYLINE OF trip_duration MIN LIMIT 3").tail_sql == "LIMIT 3"


def test_multiline_with_comments():
    sql = """
        SELECT id, trip_duration, distance_km  -- P2
        FROM trips /* cleaned */
        SKYLINE OF trip_duration MIN,  -- fastest
                   distance_km MAX     -- longest
        ORDER BY trip_duration
    """
    q = parse(sql)
    assert dims(q) == [("trip_duration", "min"), ("distance_km", "max")]
    assert q.tail_sql == "ORDER BY trip_duration"


def test_keywords_inside_strings_subqueries_and_names_are_ignored():
    base = (
        "SELECT id, 'SKYLINE OF x MIN' AS note, skyline, trip_duration, distance_km FROM trips "
        "WHERE id IN (SELECT id FROM trips ORDER BY id LIMIT 100) AND note <> 'ORDER BY'"
    )
    q = parse(f"{base} SKYLINE OF trip_duration MIN, distance_km MAX")
    assert q.base_sql == base
    assert q.tail_sql == ""


def test_with_clause():
    sql = "WITH p2 AS (SELECT trip_duration, distance_km FROM trips) SELECT * FROM p2 SKYLINE OF trip_duration MIN"
    assert parse(sql).base_sql == sql[: sql.index(" SKYLINE")]


def test_plain_sql_has_no_skyline():
    q = parse("SELECT skyline FROM t ORDER BY skyline;")
    assert q.skyline is None
    assert q.base_sql == "SELECT skyline FROM t ORDER BY skyline"
    assert q.tail_sql == ""


# ---------------------------------------------------------------- errors
@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("", "empty query"),
        ("  ;", "empty query"),
        (f"{BASE} SKYLINE OF", "at least one dimension"),
        (f"{BASE} SKYLINE OF DISTINCT", "at least one dimension"),
        (f"{BASE} SKYLINE OF trip_duration LOW", "expected MIN, MAX, DIFF or ',' after trip_duration, got 'LOW'"),
        (f"{BASE} SKYLINE OF trip_duration MIN,", "expected a column name"),
        (f"{BASE} SKYLINE OF trip_duration MIN distance_km MAX", "expected ','"),
        (f"{BASE} SKYLINE OF MIN", "expected a column name, got MIN"),
        (f"{BASE} SKYLINE OF trip_duration + 1 MIN", "expected MIN, MAX, DIFF or ','"),
        (f"{BASE} SKYLINE OF trip_duration MIN, TRIP_DURATION MAX", "appears twice"),
        (f"{BASE} SKYLINE OF vendor_id DIFF", "at least one MIN or MAX"),
        (f"{BASE} SKYLINE OF trip_duration MIN WHERE id > 3", "WHERE must come before SKYLINE OF"),
        (f"{BASE} SKYLINE OF trip_duration MIN GROUP BY id", "GROUP must come before SKYLINE OF"),
        (f"{BASE} ORDER BY id SKYLINE OF trip_duration MIN", "SKYLINE OF must come before ORDER"),
        (f"{BASE} LIMIT 3 SKYLINE OF trip_duration MIN", "SKYLINE OF must come before LIMIT"),
        (f"{BASE} SKYLINE OF trip_duration MIN UNION SELECT 1", "cannot be combined with UNION"),
        (f"{BASE} SKYLINE OF a MIN SKYLINE OF b MAX", "only one SKYLINE OF"),
        ("SELECT * FROM (SELECT * FROM t SKYLINE OF a MIN)", "inside a subquery"),
        ("SELECT 1 SKYLINE OF a MIN", "after SELECT ... FROM"),
        ("DELETE FROM t SKYLINE OF a MIN", "needs a SELECT query"),
        (f"{BASE} SKYLINE OF a MIN; DROP TABLE trips", "only one statement"),
        (f"{BASE} WHERE note = 'oops SKYLINE OF a MIN", "unterminated"),
        (f"{BASE} WHERE (id > 3 SKYLINE OF a MIN", "unbalanced '('"),
        (f"{BASE} WHERE id > 3) SKYLINE OF a MIN", "unbalanced ')'"),
        (f"{BASE} /* SKYLINE OF a MIN", "unterminated /* comment"),
    ],
)
def test_errors(sql, message):
    with pytest.raises(SkylineSyntaxError, match=re.escape(message)):
        parse(sql)


def test_error_points_at_the_problem():
    sql = f"{BASE} SKYLINE OF trip_duration MIN, distance_km BEST"
    with pytest.raises(SkylineSyntaxError) as err:
        parse(sql)
    assert err.value.pos == sql.index("BEST")
    line, caret = str(err.value).splitlines()[1:]
    assert caret.index("^") == line.index("BEST")


def test_is_a_value_error():
    with pytest.raises(ValueError):
        parse("SELECT 1 FROM t SKYLINE OF")


# ---------------------------------------------------------------- plain SQL, hints, compound queries
@pytest.mark.parametrize(
    "sql",
    ["CREATE TABLE trips (id, trip_duration)", "PRAGMA table_info(trips)", "INSERT INTO t VALUES (1, 'SKYLINE')"],
)
def test_plain_statements_of_any_kind_pass_through(sql):
    q = parse(sql + ";")
    assert q.skyline is None
    assert q.base_sql == sql


def test_asc_desc_gets_a_hint():
    with pytest.raises(SkylineSyntaxError, match="uses MIN / MAX, not ASC"):
        parse(f"{BASE} SKYLINE OF trip_duration ASC, distance_km DESC")


def test_caret_lines_up_after_tabs():
    sql = "SELECT *\n\tFROM t\tSKYLINE OF a BEST"
    with pytest.raises(SkylineSyntaxError) as err:
        parse(sql)
    line, caret = str(err.value).splitlines()[1:]
    assert caret.expandtabs(8).index("^") == line.expandtabs(8).index("BEST")


def test_skyline_after_a_compound_select_covers_the_whole_result():
    base = "SELECT a, b FROM t UNION ALL SELECT a, b FROM s"
    q = parse(f"{base} SKYLINE OF a MIN, b MAX ORDER BY a")
    assert q.base_sql == base
    assert q.tail_sql == "ORDER BY a"


# ---------------------------------------------------------------- writing the query back
def test_quoted_names_work_in_sqlite():
    q = parse('SELECT 1 AS "x""y", 2 AS [a b], 3 AS c FROM (SELECT 1) SKYLINE OF "x""y" MIN, [a b] MAX, c DIFF')
    outer = f"SELECT {', '.join(d.quoted for d in q.skyline.dimensions)} FROM ({q.base_sql})"
    assert sqlite3.connect(":memory:").execute(outer).fetchall() == [(1, 2, 3)]


def test_to_sql():
    q = parse(f'{BASE}\n  skyline of distinct t.trip_duration min,\n "distance km" Max -- x\n order by 1 limit 2;')
    assert q.to_sql() == f'{BASE} SKYLINE OF DISTINCT t.trip_duration MIN, "distance km" MAX order by 1 limit 2'
    assert parse(q.to_sql()) == q
    assert parse("SELECT 1").to_sql() == "SELECT 1"


NAMES = ["trip_duration", "distance_km", "vendor_id", "skyline_size", '"distance km"', "`a``b`", "[c d]", 't."x""y"']


def _random_query(rng):
    """A random valid query and what parse() should return for it."""

    def kw(word):  # random case and spacing, sometimes a comment
        word = "".join(c.upper() if rng.random() < 0.5 else c.lower() for c in word)
        gap = rng.choice([" ", "  ", "\n\t", " /* c */ ", " -- c\n"])
        return word + gap

    picked = rng.choice(len(NAMES), size=rng.integers(1, 5), replace=False)
    senses = [rng.choice(["min", "max", "diff"]) for _ in picked]
    senses[rng.integers(len(senses))] = rng.choice(["min", "max"])  # at least one compared dimension
    written = [s if s != "min" or rng.random() < 0.5 else "" for s in senses]  # MIN may be left out
    distinct = bool(rng.random() < 0.5)
    tail = rng.choice(["", "ORDER BY 1", "LIMIT 3", "ORDER BY 2 DESC LIMIT 5 OFFSET 1"])
    clause = kw("SKYLINE") + kw("OF") + (kw("DISTINCT") if distinct else "")
    clause += ("," + rng.choice(["", " ", "\n"])).join(
        f"{NAMES[i]} {kw(s) if s else rng.choice(['', ' ', ' /* c */ '])}" for i, s in zip(picked, written, strict=True)
    )
    before = rng.choice(["", " -- c\n", " /* c */ "])  # a comment right before SKYLINE OF
    end = rng.choice(["", ";", " ; "])
    sql = f"{BASE} WHERE id IN (SELECT id FROM t ORDER BY id LIMIT 9){before} {clause} {tail}{end}"
    return sql, [NAMES[i] for i in picked], senses, distinct, tail


def test_random_queries_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(500):
        sql, written, senses, distinct, tail = _random_query(rng)
        q = parse(sql)
        assert [d.sql for d in q.skyline.dimensions] == written, sql
        assert [d.sense for d in q.skyline.dimensions] == senses, sql
        assert q.skyline.distinct == distinct, sql
        assert q.tail_sql == tail, sql
        assert parse(q.to_sql()) == q, sql


# ---------------------------------------------------------------- review fixes (PR #9)
def test_comment_right_before_skyline_of():
    q = parse("SELECT * FROM t -- all trips\nSKYLINE OF a MIN, b MAX")
    assert q.base_sql == "SELECT * FROM t"
    assert dims(q) == [("a", "min"), ("b", "max")]
    assert parse(q.to_sql()) == q  # before the fix the comment swallowed the clause: skyline=None


def test_comment_before_skyline_of_still_runs_in_sqlite():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE t (a, b)")
    q = parse("SELECT * FROM t /* x */ -- all trips\nSKYLINE OF a MIN")
    con.execute(f"SELECT * FROM ({q.base_sql})").fetchall()  # how the executor will wrap it


@pytest.mark.parametrize(
    ("clause", "expected"),
    [
        ("a", [("a", "min")]),
        ("a, b MAX", [("a", "min"), ("b", "max")]),
        ("DISTINCT a, b", [("a", "min"), ("b", "min")]),
        ('t.a, "b c" DIFF, d', [("a", "min"), ("b c", "diff"), ("d", "min")]),
    ],
)
def test_missing_sense_is_min(clause, expected):
    q = parse(f"SELECT * FROM t SKYLINE OF {clause} ORDER BY 1")
    assert dims(q) == expected
    assert q.tail_sql == "ORDER BY 1"
    assert parse(q.to_sql()) == q


@pytest.mark.parametrize("param", [":limit", ":order", "@limit", "$order", "?", "?2", ":skyline"])
def test_bind_parameters_are_not_keywords(param):
    q = parse(f"SELECT * FROM t WHERE a < {param} SKYLINE OF a MIN, b MAX LIMIT {param}")
    assert q.base_sql == f"SELECT * FROM t WHERE a < {param}"
    assert q.tail_sql == f"LIMIT {param}"
    assert parse(q.to_sql()) == q


def test_bind_parameters_run_in_sqlite():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE t (a, b)")
    con.executemany("INSERT INTO t VALUES (?, ?)", [(1, 2), (3, 4), (5, 6)])
    q = parse("SELECT * FROM t WHERE a < :limit SKYLINE OF a MIN")
    assert con.execute(q.base_sql, {"limit": 4}).fetchall() == [(1, 2), (3, 4)]


def test_same_column_from_two_tables_suggests_an_alias():
    with pytest.raises(SkylineSyntaxError, match=re.escape("(t.a and s.a: give one an alias in the SELECT")):
        parse("SELECT * FROM t JOIN s ON t.id = s.id SKYLINE OF t.a MIN, s.a MAX")
    with pytest.raises(SkylineSyntaxError) as e:  # the same column twice: no alias hint
        parse("SELECT * FROM t SKYLINE OF a MIN, A MAX")
    assert "alias" not in str(e.value)
