"""Parser for the SKYLINE OF clause (Borzsonyi, Kossmann and Stocker, ICDE 2001) on top of SQLite's SQL.

Grammar (keywords are case-insensitive)::

    SELECT ... FROM ... [WHERE ...] [GROUP BY ... [HAVING ...]]
    SKYLINE OF [DISTINCT] d1 [MIN|MAX|DIFF] [, d2 [MIN|MAX|DIFF] ...]
    [ORDER BY ...] [LIMIT ...] [;]

Semantics, as in the paper:

* ``MIN`` / ``MAX``: smaller / larger values are better on that dimension. A dimension written
  without a sense is MIN, as the brackets in the grammar say.
* ``DIFF``: two rows are compared only when they are equal on every DIFF dimension, so the
  skyline is computed separately for each combination of DIFF values (one skyline per group).
* ``DISTINCT``: rows equal on every skyline dimension (MIN, MAX and DIFF) are kept once,
  the first in row order; without it all of them stay (equal rows do not dominate each other).
* The skyline is applied to the rows of the SELECT, after WHERE / GROUP BY / HAVING and before
  ORDER BY / LIMIT, which then sort and cut the skyline. After a compound SELECT
  (``... UNION SELECT ...``) it applies to the whole result, as ORDER BY does.

A dimension is a column of the SELECT's result: a column name or alias, optionally qualified
(``t.col``) and possibly quoted (``"col"``, ```col```, ``[col]``). A column may appear once,
and at least one dimension must be MIN or MAX.

Not supported: SKYLINE OF inside a subquery, and more than one statement.

:func:`parse` splits a query into ``base_sql`` (plain SQL for SQLite), the skyline clause, and
``tail_sql`` (ORDER BY / LIMIT, applied after the skyline). A statement without SKYLINE OF, of
any kind, comes back whole as ``base_sql`` with ``skyline=None``. ``SkylineQuery.to_sql()``
writes the query back in a canonical form, which parses to the same result.
"""

from dataclasses import dataclass
from typing import Literal

Sense = Literal["min", "max", "diff"]
SENSES = ("min", "max", "diff")
_SENSE_OF: dict[str, Sense] = {"MIN": "min", "MAX": "max", "DIFF": "diff"}

# keywords that may follow the skyline clause; it runs to the first of them or to the end
_TAIL_KEYWORDS = ("ORDER", "LIMIT")
# keywords that belong before SKYLINE OF; finding one after it is an error with a clear message
_BEFORE_KEYWORDS = ("FROM", "WHERE", "GROUP", "HAVING", "WINDOW")
_COMPOUND_KEYWORDS = ("UNION", "INTERSECT", "EXCEPT")


class SkylineSyntaxError(ValueError):
    """A query that does not follow the SKYLINE OF grammar; the message points at the position."""

    def __init__(self, message: str, sql: str, pos: int):
        self.pos = pos
        line_start = sql.rfind("\n", 0, pos) + 1
        line_end = sql.find("\n", pos)
        line = sql[line_start : line_end if line_end >= 0 else len(sql)]
        # keep tabs in the padding, so the caret lines up however wide the terminal draws a tab
        pad = "".join(c if c == "\t" else " " for c in sql[line_start:pos])
        super().__init__(f"{message}\n  {line}\n  {pad}^")


@dataclass(frozen=True)
class Dimension:
    name: str  # column name as SQLite reports it: unquoted, without the table qualifier
    sql: str  # as written in the query, for putting back into SQL
    sense: Sense

    @property
    def quoted(self) -> str:
        """``name`` as a quoted SQLite identifier, safe to use on the SELECT's result (``SELECT "x" FROM (...)``)."""
        return '"' + self.name.replace('"', '""') + '"'


@dataclass(frozen=True)
class SkylineClause:
    dimensions: tuple[Dimension, ...]
    distinct: bool = False

    def to_sql(self) -> str:
        """``SKYLINE OF [DISTINCT] d1 MIN, ...``, with the dimensions as written in the query."""
        dims = ", ".join(f"{d.sql} {d.sense.upper()}" for d in self.dimensions)
        return f"SKYLINE OF {'DISTINCT ' if self.distinct else ''}{dims}"

    @property
    def compared(self) -> tuple[Dimension, ...]:
        """The MIN and MAX dimensions, in query order: the ones the dominance test uses."""
        return tuple(d for d in self.dimensions if d.sense != "diff")

    @property
    def diff(self) -> tuple[Dimension, ...]:
        """The DIFF dimensions, in query order: rows are compared only within equal values of these."""
        return tuple(d for d in self.dimensions if d.sense == "diff")

    @property
    def senses(self) -> list[str]:
        """Senses of :attr:`compared`, in the form ``skyline_bnl`` / ``skyline_sfs`` / ... take."""
        return [d.sense for d in self.compared]


@dataclass(frozen=True)
class SkylineQuery:
    base_sql: str  # the query without the skyline clause and without ORDER BY / LIMIT
    skyline: SkylineClause | None  # None: plain SQL, nothing to do but run it
    # "ORDER BY ... LIMIT ..." or "", as written: a table qualifier in it (ORDER BY x.a) refers to the
    # FROM of base_sql, so whoever runs it on the skyline rows must drop or map the qualifier
    tail_sql: str = ""

    def to_sql(self) -> str:
        """The query in one canonical form: ``parse(q.to_sql()) == q``."""
        parts = [self.base_sql, self.skyline.to_sql() if self.skyline else "", self.tail_sql]
        return " ".join(p for p in parts if p)


# ---------------------------------------------------------------- tokenizer
@dataclass(frozen=True)
class _Token:
    kind: str  # word, ident (quoted identifier), string, number, param (bind parameter), punct
    text: str
    start: int
    end: int
    depth: int  # parenthesis depth: 0 means the top level of the statement

    def is_word(self, *words: str) -> bool:
        return self.kind == "word" and self.text.upper() in words


_QUOTES = {'"': ('"', "ident"), "`": ("`", "ident"), "[": ("]", "ident"), "'": ("'", "string")}


def _tokenize(sql: str) -> list[_Token]:
    tokens: list[_Token] = []
    depth = 0
    i, n = 0, len(sql)
    while i < n:
        c = sql[i]
        if c.isspace():
            i += 1
        elif sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j < 0 else j + 1
        elif sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            if j < 0:
                raise SkylineSyntaxError("unterminated /* comment", sql, i)
            i = j + 2
        elif c in _QUOTES:
            close, kind = _QUOTES[c]
            j = i + 1
            while True:  # a doubled closing quote ('' or "") is an escaped quote, not the end
                j = sql.find(close, j)
                if j < 0:
                    raise SkylineSyntaxError(f"unterminated {c}...{close}", sql, i)
                if close != "]" and sql.startswith(close * 2, j):
                    j += 2
                    continue
                break
            tokens.append(_Token(kind, sql[i : j + 1], i, j + 1, depth))
            i = j + 1
        elif c in ":@$?":  # bind parameter (:name, @name, $name, ?, ?3): never a keyword, so :limit works
            j = i + 1
            while j < n and (sql[j].isalnum() or sql[j] in "_$"):
                j += 1
            tokens.append(_Token("param", sql[i:j], i, j, depth))
            i = j
        elif c.isalpha() or c == "_":
            j = i + 1
            while j < n and (sql[j].isalnum() or sql[j] in "_$"):
                j += 1
            tokens.append(_Token("word", sql[i:j], i, j, depth))
            i = j
        elif c.isdigit() or (c == "." and i + 1 < n and sql[i + 1].isdigit()):
            j = i + 1
            while j < n and (sql[j].isalnum() or sql[j] == "."):
                j += 1
            tokens.append(_Token("number", sql[i:j], i, j, depth))
            i = j
        else:
            if c == ")":
                depth -= 1
                if depth < 0:
                    raise SkylineSyntaxError("unbalanced ')'", sql, i)
            tokens.append(_Token("punct", c, i, i + 1, depth))
            if c == "(":
                depth += 1
            i += 1
    if depth:
        raise SkylineSyntaxError("unbalanced '('", sql, n)
    return tokens


def _unquote(token: _Token) -> str:
    if token.kind != "ident":
        return token.text
    close = token.text[-1]
    inner = token.text[1:-1]
    return inner if close == "]" else inner.replace(close * 2, close)


# ---------------------------------------------------------------- parser
def parse(sql: str) -> SkylineQuery:
    """Split ``sql`` into base SQL, skyline clause and ORDER BY / LIMIT; raises SkylineSyntaxError."""
    tokens = _tokenize(sql)
    if not tokens:
        raise SkylineSyntaxError("empty query", sql, 0)

    # one statement: a ';' may only end it
    for k, t in enumerate(tokens):
        if t.text == ";" and t.kind == "punct" and t.depth == 0:
            if k != len(tokens) - 1:
                raise SkylineSyntaxError("only one statement is allowed", sql, tokens[k + 1].start)
            tokens = tokens[:k]
            break
    if not tokens:
        raise SkylineSyntaxError("empty query", sql, 0)
    end = tokens[-1].end

    # SKYLINE is a keyword only when OF follows, so a column called "skyline" still works
    starts = [k for k, t in enumerate(tokens[:-1]) if t.is_word("SKYLINE") and tokens[k + 1].is_word("OF")]
    if not starts:  # plain SQL of any kind (SELECT, CREATE, INSERT, PRAGMA, ...): run it as it is
        return SkylineQuery(base_sql=sql[:end].strip(), skyline=None)
    for k in starts:
        if tokens[k].depth > 0:
            raise SkylineSyntaxError("SKYLINE OF inside a subquery is not supported", sql, tokens[k].start)
    if not tokens[0].is_word("SELECT", "WITH"):
        raise SkylineSyntaxError("SKYLINE OF needs a SELECT query", sql, tokens[0].start)
    if len(starts) > 1:
        raise SkylineSyntaxError("only one SKYLINE OF clause is allowed", sql, tokens[starts[1]].start)
    k = starts[0]
    if not any(t.is_word("FROM") and t.depth == 0 for t in tokens[:k]):
        raise SkylineSyntaxError("SKYLINE OF comes after SELECT ... FROM ...", sql, tokens[k].start)
    for t in tokens[:k]:
        if t.depth == 0 and t.is_word(*_TAIL_KEYWORDS):
            raise SkylineSyntaxError(f"SKYLINE OF must come before {t.text.upper()}", sql, t.start)

    # the clause runs to the first top-level ORDER / LIMIT, or to the end
    tail = next(
        (j for j in range(k + 2, len(tokens)) if tokens[j].depth == 0 and tokens[j].is_word(*_TAIL_KEYWORDS)),
        len(tokens),
    )
    clause = _parse_clause(sql, tokens[k + 2 : tail], tokens[k + 1].end)
    # end base_sql at its last token, so a trailing -- comment cannot swallow what is written after it
    base_sql = sql[: tokens[k - 1].end].strip()
    tail_sql = sql[tokens[tail].start : end].strip() if tail < len(tokens) else ""
    return SkylineQuery(base_sql=base_sql, skyline=clause, tail_sql=tail_sql)


def _parse_clause(sql: str, tokens: list[_Token], pos: int) -> SkylineClause:
    """``[DISTINCT] dim sense, ...``; ``pos`` is where the clause starts, for error messages."""
    distinct = bool(tokens) and tokens[0].is_word("DISTINCT")
    if distinct:
        pos = tokens[0].end
        tokens = tokens[1:]
    if not tokens:
        raise SkylineSyntaxError("SKYLINE OF needs at least one dimension", sql, pos)

    dims: list[Dimension] = []
    seen: dict[str, Dimension] = {}
    k = 0
    while True:
        # dimension: name or qualifier.name, each part a word or a quoted identifier
        if k >= len(tokens):
            raise SkylineSyntaxError("expected a column name", sql, pos)
        first = k
        k = _expect_name(sql, tokens, k)
        while k + 1 < len(tokens) and tokens[k].text == "." and tokens[k].kind == "punct":
            k = _expect_name(sql, tokens, k + 1)
        name_token = tokens[k - 1]
        name = _unquote(name_token)
        written = sql[tokens[first].start : name_token.end]

        has_sense = k < len(tokens) and tokens[k].is_word("MIN", "MAX", "DIFF")
        sense: Sense = _SENSE_OF[tokens[k].text.upper()] if has_sense else "min"  # no sense: MIN
        if name.lower() in seen:
            other = seen[name.lower()].sql
            hint = (
                f" ({other} and {written}: give one an alias in the SELECT, e.g. {written} AS {name}_2,"
                f" and use the alias here)"
                if other.lower() != written.lower()
                else ""
            )
            raise SkylineSyntaxError(f"column {name!r} appears twice in SKYLINE OF{hint}", sql, tokens[first].start)
        dim = Dimension(name=name, sql=written, sense=sense)
        seen[name.lower()] = dim
        dims.append(dim)
        k += has_sense

        if k == len(tokens):
            break
        t = tokens[k]
        if t.text == "," and t.kind == "punct":
            pos = t.end
            k += 1
            continue
        if t.is_word(*_BEFORE_KEYWORDS):
            raise SkylineSyntaxError(f"{t.text.upper()} must come before SKYLINE OF", sql, t.start)
        if t.is_word(*_COMPOUND_KEYWORDS):
            raise SkylineSyntaxError(f"SKYLINE OF cannot be combined with {t.text.upper()}", sql, t.start)
        if t.is_word("ASC", "DESC"):
            raise SkylineSyntaxError(f"SKYLINE OF uses MIN / MAX, not {t.text.upper()}", sql, t.start)
        expected = "',' or the end of SKYLINE OF" if has_sense else f"MIN, MAX, DIFF or ',' after {written}"
        raise SkylineSyntaxError(f"expected {expected}, got {t.text!r}", sql, t.start)

    clause = SkylineClause(dimensions=tuple(dims), distinct=distinct)
    if not clause.compared:
        raise SkylineSyntaxError("SKYLINE OF needs at least one MIN or MAX dimension", sql, tokens[0].start)
    return clause


def _expect_name(sql: str, tokens: list[_Token], k: int) -> int:
    if k >= len(tokens) or tokens[k].kind not in ("word", "ident"):
        where = tokens[k].start if k < len(tokens) else tokens[-1].end
        raise SkylineSyntaxError("expected a column name", sql, where)
    if tokens[k].is_word("MIN", "MAX", "DIFF", "DISTINCT"):
        raise SkylineSyntaxError(f"expected a column name, got {tokens[k].text.upper()}", sql, tokens[k].start)
    return k + 1
