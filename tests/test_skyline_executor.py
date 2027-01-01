import sqlite3

import pytest

from skyline.executor import SkylineExecutionError, execute, main, skyline_rows
from skyline.sql_parser import SkylineSyntaxError, parse

# (id, a, b, g): skyline of a MIN, b MAX is ids 1, 2, 4 (3 is dominated by 2, 5 by 4)
ROWS = [(1, 1, 1, "x"), (2, 2, 5, "x"), (3, 3, 4, "y"), (4, 4, 9, "y"), (5, 5, 9, "x")]


@pytest.fixture
def con():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, a, b, g)")
    con.executemany("INSERT INTO t VALUES (?, ?, ?, ?)", ROWS)
    con.commit()
    return con


def ids(res):
    return [row[0] for row in res.rows]


def test_basic(con):
    res = execute(con, "SELECT * FROM t SKYLINE OF a MIN, b MAX")
    assert res.columns == ["id", "a", "b", "g"]
    assert ids(res) == [1, 2, 4]
    assert (res.input_rows, res.skipped_nulls, res.groups) == (5, 0, 1)


def test_rows_keep_sqlite_order_without_order_by(con):
    res = execute(con, "SELECT * FROM (SELECT * FROM t ORDER BY id DESC) SKYLINE OF a MIN, b MAX")
    assert ids(res) == [4, 2, 1]
    assert ids(execute(con, "SELECT * FROM t SKYLINE OF a MIN, b MAX LIMIT 2")) == [1, 2]


def test_diff_is_one_skyline_per_group(con):
    # x: 1, 2, 5 (5 is no longer dominated by 4, which is in group y); y: 3 and 4 do not dominate each other
    res = execute(con, "SELECT * FROM t SKYLINE OF a MIN, b MAX, g DIFF")
    assert ids(res) == [1, 2, 3, 4, 5]
    assert res.groups == 2


def test_order_by_and_limit_run_on_the_skyline(con):
    res = execute(con, "SELECT * FROM t SKYLINE OF a MIN, b MAX ORDER BY b DESC LIMIT 2")
    assert ids(res) == [4, 2]
    assert ids(execute(con, "SELECT id, a, b FROM t SKYLINE OF a MIN, b MAX ORDER BY 3 DESC")) == [4, 2, 1]


def test_order_by_drops_table_qualifiers(con):
    for order in ("t.b DESC", '"t"."b" DESC', "x.b * -1"):
        res = execute(con, f"SELECT * FROM t AS x SKYLINE OF x.a MIN, x.b MAX ORDER BY {order}")
        assert ids(res) == [4, 2, 1], order


def test_aliases_and_aggregates(con):
    sql = "SELECT g, MIN(a) AS best_a, MAX(b) AS best_b, COUNT(*) AS n FROM t GROUP BY g SKYLINE OF best_a, best_b MAX"
    res = execute(con, sql)
    assert res.rows == [("x", 1, 9, 3)]  # x dominates y (min a 1 < 3, max b 9 = 9)


def test_distinct_keeps_the_first_of_equal_rows(con):
    con.executemany("INSERT INTO t VALUES (?, ?, ?, ?)", [(6, 1, 1, "z"), (7, 1, 1, "x")])
    assert ids(execute(con, "SELECT * FROM t SKYLINE OF a MIN, b MAX")) == [1, 2, 4, 6, 7]
    assert ids(execute(con, "SELECT * FROM t SKYLINE OF DISTINCT a MIN, b MAX")) == [1, 2, 4]
    # DIFF values count for DISTINCT: 6 is in group z
    assert ids(execute(con, "SELECT * FROM t SKYLINE OF DISTINCT a MIN, b MAX, g DIFF")) == [1, 2, 3, 4, 5, 6]


def test_null_in_a_compared_dimension_is_skipped_or_an_error(con):
    con.execute("INSERT INTO t VALUES (6, 0, NULL, 'x')")  # would dominate everything on a
    res = execute(con, "SELECT * FROM t SKYLINE OF a MIN, b MAX")
    assert ids(res) == [1, 2, 4]
    assert res.skipped_nulls == 1
    with pytest.raises(SkylineExecutionError, match=r"NULL in the SKYLINE OF dimension 'b' \(row 5\)"):
        execute(con, "SELECT * FROM t SKYLINE OF a MIN, b MAX", nulls="error")


def test_null_in_a_diff_dimension_is_a_group(con):
    con.execute("INSERT INTO t VALUES (6, 9, 0, NULL)")  # dominated by everything, but alone in its group
    res = execute(con, "SELECT * FROM t SKYLINE OF a MIN, b MAX, g DIFF")
    assert ids(res) == [1, 2, 3, 4, 5, 6]
    assert res.groups == 3


def test_text_values_are_an_error(con):
    with pytest.raises(SkylineExecutionError, match=r"the MAX dimension 'g' needs numbers, got 'x'"):
        execute(con, "SELECT * FROM t SKYLINE OF a MIN, g MAX")


def test_unknown_and_repeated_columns(con):
    with pytest.raises(SkylineExecutionError, match=r"'c' is not in the SELECT's result \(columns: id, a, b, g\)"):
        execute(con, "SELECT * FROM t SKYLINE OF c MIN")
    with pytest.raises(SkylineExecutionError, match="appears 2 times .* give it an alias"):
        execute(con, "SELECT * FROM t JOIN t AS u USING (id) SKYLINE OF a MIN")


def test_repeated_column_names_still_allow_order_by(con):
    sql = "SELECT t.id, t.a, u.id, u.b FROM t JOIN t AS u USING (id) SKYLINE OF a MIN, b MAX ORDER BY b DESC"
    assert ids(execute(con, sql)) == [4, 2, 1]


def test_sqlite_errors_say_where_they_come_from(con):
    with pytest.raises(SkylineExecutionError, match="before SKYLINE OF: no such column: nope") as e:
        execute(con, "SELECT nope FROM t SKYLINE OF a MIN")
    assert isinstance(e.value.__cause__, sqlite3.OperationalError)
    with pytest.raises(SkylineExecutionError, match=r"after SKYLINE OF \('ORDER BY a WHERE b > 1'\): near \"WHERE\""):
        execute(con, "SELECT * FROM t SKYLINE OF a MIN ORDER BY a WHERE b > 1")
    with pytest.raises(SkylineExecutionError, match="only the columns of the SELECT"):
        execute(con, "SELECT id, a FROM t SKYLINE OF a MIN ORDER BY b")


def test_syntax_errors_come_from_the_parser(con):
    with pytest.raises(SkylineSyntaxError):
        execute(con, "SELECT * FROM t SKYLINE OF a LOW")


def test_named_and_positional_parameters(con):
    sql = "SELECT * FROM t WHERE a < :top SKYLINE OF a MIN, b MAX ORDER BY b DESC LIMIT :limit"
    assert ids(execute(con, sql, {"top": 4, "limit": 1})) == [2]
    sql = "SELECT * FROM t WHERE a < ? SKYLINE OF a MIN, b MAX ORDER BY b DESC LIMIT ?"
    assert ids(execute(con, sql, (4, 1))) == [2]


def test_plain_sql_runs_unchanged(con):
    execute(con, "INSERT INTO t VALUES (6, 0, 0, 'z')")
    res = execute(con, "SELECT id FROM t WHERE a = ?", (0,))
    assert res.rows == [(6,)] and res.columns == ["id"] and res.input_rows is None


def test_the_temporary_table_leaves_no_trace(con):
    execute(con, "SELECT * FROM t SKYLINE OF a MIN ORDER BY a")
    assert con.execute("SELECT name FROM sqlite_temp_master").fetchall() == []
    assert not con.in_transaction

    con.execute("INSERT INTO t VALUES (6, 9, 0, 'z')")  # the caller's own open transaction
    execute(con, "SELECT * FROM t SKYLINE OF a MIN ORDER BY a")
    assert con.in_transaction  # not committed for them
    con.rollback()
    assert con.execute("SELECT COUNT(*) FROM t").fetchone() == (5,)


@pytest.mark.parametrize("algorithm", ["bnl", "sfs", "dnc", "oracle"])
def test_every_algorithm_gives_the_same_rows(con, algorithm):
    res = execute(con, "SELECT * FROM t SKYLINE OF a MIN, b MAX, g DIFF", algorithm=algorithm)
    assert ids(res) == [1, 2, 3, 4, 5]


def test_bad_options(con):
    with pytest.raises(ValueError, match="algorithm"):
        execute(con, "SELECT * FROM t SKYLINE OF a MIN", algorithm="fast")
    with pytest.raises(ValueError, match="nulls"):
        execute(con, "SELECT * FROM t SKYLINE OF a MIN", nulls="keep")


def test_skyline_rows_on_plain_python_rows():
    keep, skipped, groups = skyline_rows(
        ROWS, ["id", "a", "b", "g"], parse("SELECT * FROM t SKYLINE OF a, b MAX").skyline
    )
    assert (keep, skipped, groups) == ([0, 1, 3], 0, 1)


def test_command_line(tmp_path, capsys):
    db = tmp_path / "t.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t (id, a, b)")
    con.executemany("INSERT INTO t VALUES (?, ?, ?)", [r[:3] for r in ROWS])
    con.commit()
    con.close()
    main(["SELECT * FROM t SKYLINE OF a MIN, b MAX", "--db", str(db), "--show", "2"])
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "id | a | b"
    assert "3 skyline rows of 5 (showing 2); 1 DIFF group(s); 0 skipped for NULL" in out
    with pytest.raises(SystemExit, match="error: .*no such column"):
        main(["SELECT x FROM t SKYLINE OF a MIN", "--db", str(db)])
