"""Run a query with a SKYLINE OF clause on SQLite.

The plan, for ``SELECT ... FROM ... [WHERE] [GROUP BY [HAVING]] SKYLINE OF ... [ORDER BY] [LIMIT]``:

1. SQLite runs the query before SKYLINE OF (``base_sql``): SELECT, WHERE, GROUP BY, HAVING, joins, everything.
2. The skyline of its rows is computed in Python, with one of the algorithms of this package. The rows are split by
   the values of the DIFF dimensions and each group gets its own skyline. With DISTINCT, rows equal on every skyline
   dimension are kept once, the first in the order SQLite returned them.
3. ORDER BY / LIMIT (``tail_sql``) run in SQLite on the skyline rows, put in a temporary table. Without ORDER BY the
   rows keep the order SQLite returned them in.

Rules:

* A dimension names a column of the SELECT's result (``trip_duration``, or an alias: ``AVG(x) AS d ... SKYLINE OF d``).
  ``t.a`` is matched to the column ``a``; a name that matches no column, or two, is an error.
* NULL in a MIN / MAX dimension: the row cannot be compared, so it is left out (``nulls="skip"``, the default) and
  counted in ``SkylineResult.skipped_nulls``; ``nulls="error"`` raises instead. NULL in a DIFF dimension is a group
  of its own, as in GROUP BY.
* MIN / MAX values must be numbers; text or blobs raise an error naming the column and the value.
* ORDER BY can use the columns of the SELECT, by name or position; a table qualifier (``ORDER BY t.a``) is dropped,
  since after the skyline there is only one table.
* An error from SQLite says which part it came from (the query before SKYLINE OF, or ORDER BY / LIMIT) and keeps
  SQLite's own message.
* Parameters: a dict of named parameters goes to both parts; a sequence of positional ones is split between them in
  the order the ``?`` appear.

A statement without SKYLINE OF runs in SQLite unchanged.
"""

import argparse
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .bnl import skyline_bnl
from .dnc import skyline_dnc
from .oracle import skyline_oracle
from .sfs import skyline_sfs
from .sql_parser import SkylineClause, _tokenize, parse

ALGORITHMS = {"bnl": skyline_bnl, "sfs": skyline_sfs, "dnc": skyline_dnc, "oracle": skyline_oracle}
NULLS = ("skip", "error")


class SkylineExecutionError(Exception):
    """The query parsed, but could not run: an SQLite error, an unknown column, a non-numeric value, ..."""


@dataclass
class SkylineResult:
    columns: list[str]
    rows: list[tuple]
    input_rows: int | None = None  # rows the query before SKYLINE OF returned (None: no skyline)
    skipped_nulls: int = 0  # rows left out for a NULL in a MIN / MAX dimension
    groups: int = field(default=0)  # DIFF groups (1 without DIFF)


def execute(
    con: sqlite3.Connection,
    sql: str,
    params: Mapping | Sequence = (),
    *,
    algorithm: str = "bnl",
    nulls: str = "skip",
) -> SkylineResult:
    """Run ``sql`` on ``con``; raises SkylineSyntaxError (parser) or SkylineExecutionError."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {sorted(ALGORITHMS)}, got {algorithm!r}")
    if nulls not in NULLS:
        raise ValueError(f"nulls must be one of {NULLS}, got {nulls!r}")
    q = parse(sql)
    if q.skyline is None:
        cur = con.execute(q.base_sql, params)
        return SkylineResult(_column_names(cur), cur.fetchall())

    base_params, tail_params = _split_params(q.base_sql, params)
    try:
        cur = con.execute(q.base_sql, base_params)
        rows = cur.fetchall()
    except sqlite3.Error as e:
        raise SkylineExecutionError(f"SQLite rejected the query before SKYLINE OF: {e}") from e
    columns = _column_names(cur)

    keep, skipped, groups = skyline_rows(rows, columns, q.skyline, algorithm=algorithm, nulls=nulls)
    result = [rows[i] for i in keep]
    if q.tail_sql:
        result = _run_tail(con, columns, result, q.tail_sql, tail_params)
    return SkylineResult(columns, result, input_rows=len(rows), skipped_nulls=skipped, groups=groups)


def skyline_rows(
    rows: Sequence[tuple],
    columns: Sequence[str],
    clause: SkylineClause,
    *,
    algorithm: str = "bnl",
    nulls: str = "skip",
) -> tuple[list[int], int, int]:
    """Positions of the skyline rows, in row order; plus how many rows were skipped for NULL, and the DIFF groups."""
    compared = [_column_index(columns, d.name) for d in clause.compared]
    diff = [_column_index(columns, d.name) for d in clause.diff]
    skyline = ALGORITHMS[algorithm]

    # rows with a NULL in a compared dimension cannot be compared with anything
    usable = []
    for i, row in enumerate(rows):
        values = [row[c] for c in compared]
        if any(v is None for v in values):
            if nulls == "error":
                name = clause.compared[values.index(None)].name
                raise SkylineExecutionError(f"NULL in the SKYLINE OF dimension {name!r} (row {i})")
            continue
        for d, v in zip(clause.compared, values, strict=True):
            if not isinstance(v, int | float):
                raise SkylineExecutionError(
                    f"the {d.sense.upper()} dimension {d.name!r} needs numbers, got {v!r} (row {i})"
                )
        usable.append(i)

    groups: dict[tuple, list[int]] = {}
    for i in usable:
        groups.setdefault(tuple(rows[i][c] for c in diff), []).append(i)

    keep: list[int] = []
    senses = clause.senses
    for members in groups.values():
        X = np.array([[rows[i][c] for c in compared] for i in members], dtype=float)
        keep.extend(members[j] for j in skyline(X, senses))
    keep.sort()

    if clause.distinct:  # equal rows are all in the skyline or all out of it: keep the first of each
        dims = compared + diff
        seen = set()
        unique = []
        for i in keep:
            key = tuple(rows[i][c] for c in dims)
            if key not in seen:
                seen.add(key)
                unique.append(i)
        keep = unique
    return keep, len(rows) - len(usable), len(groups)


# ---------------------------------------------------------------- helpers
def _column_names(cur: sqlite3.Cursor) -> list[str]:
    return [d[0] for d in cur.description] if cur.description else []


def _column_index(columns: Sequence[str], name: str) -> int:
    found = [k for k, c in enumerate(columns) if c.lower() == name.lower()]
    if not found:
        raise SkylineExecutionError(
            f"SKYLINE OF column {name!r} is not in the SELECT's result (columns: {', '.join(columns)})"
        )
    if len(found) > 1:
        raise SkylineExecutionError(
            f"SKYLINE OF column {name!r} appears {len(found)} times in the SELECT's result: give it an alias"
        )
    return found[0]


def _split_params(base_sql: str, params: Mapping | Sequence) -> tuple:
    """Named parameters go to both parts; positional ones are split after the base's own."""
    if isinstance(params, Mapping):
        return params, params
    params = tuple(params)
    names = [t.text for t in _tokenize(base_sql) if t.kind == "param"]
    n_base = sum(1 for p in names if p == "?") + len({p for p in names if p != "?"})
    return params[:n_base], params[n_base:]


def _drop_qualifiers(tail_sql: str) -> str:
    """``ORDER BY t.a, "s"."b"`` -> ``ORDER BY a, "b"``: after the skyline the rows are in one table."""
    tokens = _tokenize(tail_sql)
    cut = []
    for k in range(len(tokens) - 2):
        a, dot, b = tokens[k : k + 3]
        if a.kind in ("word", "ident") and dot.kind == "punct" and dot.text == "." and b.kind in ("word", "ident"):
            if dot.start == a.end and b.start == dot.end:
                cut.append((a.start, b.start))
    for start, end in reversed(cut):
        tail_sql = tail_sql[:start] + tail_sql[end:]
    return tail_sql


def _run_tail(con: sqlite3.Connection, columns: list[str], rows: list[tuple], tail_sql: str, params) -> list[tuple]:
    """ORDER BY / LIMIT on the skyline rows, in a temporary table with the SELECT's column names."""
    names, seen = [], {}
    for c in columns:  # SELECT * over a join can repeat a name; a table cannot
        seen[c.lower()] = seen.get(c.lower(), 0) + 1
        names.append(c if seen[c.lower()] == 1 else f"{c}:{seen[c.lower()]}")
    table = f"_skyline_{uuid.uuid4().hex}"
    quoted = ", ".join('"' + n.replace('"', '""') + '"' for n in names)
    was_in_transaction = con.in_transaction
    con.execute(f'CREATE TEMP TABLE "{table}" ({quoted})')
    try:
        if rows:
            marks = ", ".join("?" * len(names))
            con.executemany(f'INSERT INTO temp."{table}" VALUES ({marks})', rows)
        tail = _drop_qualifiers(tail_sql)
        try:
            return con.execute(f'SELECT * FROM temp."{table}" {tail}', params).fetchall()
        except sqlite3.Error as e:
            raise SkylineExecutionError(
                f"SQLite rejected the part after SKYLINE OF ({tail_sql!r}): {e}."
                " ORDER BY / LIMIT there can use only the columns of the SELECT"
            ) from e
    finally:
        con.execute(f'DROP TABLE temp."{table}"')
        if con.in_transaction and not was_in_transaction:
            con.commit()  # only the temporary table was written


# ---------------------------------------------------------------- command line
def _load_trips_table(con: sqlite3.Connection, n: int | None) -> None:
    from common.data import load_trips

    load_trips(n).to_sql("trips", con, index_label="row_id")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run an SQL query with SKYLINE OF on SQLite.")
    parser.add_argument("sql", help='e.g. "SELECT * FROM trips SKYLINE OF trip_duration MIN, distance_km MAX"')
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--db", help="SQLite database file")
    source.add_argument("--trips", type=int, default=10_000, help="load this many cleaned trips as table trips")
    parser.add_argument("--algorithm", choices=sorted(ALGORITHMS), default="bnl")
    parser.add_argument("--nulls", choices=NULLS, default="skip")
    parser.add_argument("--show", type=int, default=20, help="rows to print")
    args = parser.parse_args(argv)

    con = sqlite3.connect(args.db) if args.db else sqlite3.connect(":memory:")
    if not args.db:
        _load_trips_table(con, args.trips)
    try:
        res = execute(con, args.sql, algorithm=args.algorithm, nulls=args.nulls)
    except (ValueError, SkylineExecutionError) as e:
        raise SystemExit(f"error: {e}") from None
    print(" | ".join(res.columns))
    for row in res.rows[: args.show]:
        print(" | ".join(str(v) for v in row))
    more = f" (showing {args.show})" if len(res.rows) > args.show else ""
    if res.input_rows is None:
        print(f"{len(res.rows):,} rows{more}")
    else:
        print(
            f"{len(res.rows):,} skyline rows of {res.input_rows:,}{more};"
            f" {res.groups:,} DIFF group(s); {res.skipped_nulls:,} skipped for NULL"
        )


if __name__ == "__main__":
    main()
