"""Statement classification through DuckDB's own splitter (§5.2).

json_serialize_sql serializes only SELECT statements, so DML can never be
recognised "on the tree". DuckDB's extract_statements types every statement;
the types are coarser than the keywords (TRUNCATE is DELETE, USE and PRAGMA
are SET, BEGIN/COMMIT/ROLLBACK share TRANSACTION), so the rule is simply:
what a statement can change decides what it invalidates (`effect`, below):
a statement that can change a table's data drops every resident set; one that
can only change what a name means drops the decisions (and the sets of tables
an object of the same name could now shadow); one that changes neither drops
nothing.
"""
from __future__ import annotations
from . import _interrupt

import re
from dataclasses import dataclass
from typing import List, Optional

_EXPLAIN_RE = re.compile(r"^\s*EXPLAIN(\s+ANALYZE)?\s+", re.IGNORECASE)
_FIRST_WORD_RE = re.compile(r"^\s*([A-Za-z]+)")


@dataclass
class Stmt:
    type: str          # StatementType name: SELECT, INSERT, TRANSACTION, ...
    query: str         # the statement text as DuckDB split it


def split(con, text: str) -> Optional[List[Stmt]]:
    """Split `text` into typed statements; None when DuckDB cannot parse it
    (the statement then runs native and DuckDB reports the error itself)."""
    try:
        parts = con.extract_statements(text)
    except Exception:
        _interrupt.raise_if_interrupt()
        return None
    return [Stmt(type=p.type.name, query=p.query) for p in parts]


def is_select(s: Stmt) -> bool:
    return s.type == "SELECT"


def is_explain(s: Stmt) -> bool:
    return s.type == "EXPLAIN"


def is_transaction(s: Stmt) -> bool:
    return s.type == "TRANSACTION"


def transaction_opens(s: Stmt) -> bool:
    """BEGIN/START open; COMMIT/END/ROLLBACK/ABORT close; anything else is
    treated as open — the direction that never rewrites."""
    m = _FIRST_WORD_RE.match(s.query)
    word = (m.group(1) if m else "").upper()
    return word not in ("COMMIT", "END", "ROLLBACK", "ABORT")


def strip_explain(query: str):
    """('EXPLAIN [ANALYZE] ', inner) for an EXPLAIN statement."""
    m = _EXPLAIN_RE.match(query)
    if not m:
        return None, query
    return query[: m.end()], query[m.end():]


# ---- what a statement that is not a SELECT can change (§5.2) ----------------------------------
# A resident set holds a table's DATA; a decision holds what NAMES and settings
# meant when it was taken. So a statement is classified by what it can change:
#   'data'     a table's rows or definition: every resident set may be stale
#              (INSERT / UPDATE / DELETE / MERGE / COPY ... FROM / ALTER / DROP TABLE /
#              CREATE OR REPLACE TABLE / COMMIT / ROLLBACK / EXECUTE / CALL / an
#              EXPLAIN ANALYZE that runs one of them, and every kind not named below)
#   'names'    what a name binds to (a new table, view, macro, type or sequence, a
#              dropped view or macro, ATTACH, LOAD): decisions are taken again; a
#              set is dropped only where a relation built earlier could now bind
#              its table's name to something else (an object of the same name)
#   'nothing'  no data, no name, no setting a decision reads: PRAGMA version and
#              the other read-only pragmas, CHECKPOINT, VACUUM / ANALYZE, EXPORT,
#              CREATE INDEX, COMMENT ON, PREPARE / DEALLOCATE, SET VARIABLE
# DuckDB's statement type is the first cut, and it is coarse: CHECKPOINT and
# CALL dbgen() are both CALL, `PRAGMA version` is PRAGMA on 2.0 and SELECT on
# 1.5, IMPORT DATABASE is PRAGMA on 2.0, every CREATE is CREATE (measured with
# extract_statements on 1.5.6, 2.0.0 and 2.0.1). So the text decides within a
# type, and what the text does not settle is 'data'.
_IDENT = r'(?:"(?:[^"]|"")+"|[A-Za-z_][A-Za-z0-9_$]*)'
_QNAME = rf'({_IDENT}(?:\s*\.\s*{_IDENT}){{0,2}})'
_CREATE_RE = re.compile(
    r"^\s*CREATE\s+(OR\s+REPLACE\s+)?(?:(?:TEMP|TEMPORARY|PERSISTENT)\s+)?"
    r"(TABLE|VIEW|MACRO|FUNCTION|SEQUENCE|TYPE|SCHEMA|UNIQUE\s+INDEX|INDEX|SECRET)\b"
    rf"(?:\s+IF\s+NOT\s+EXISTS)?\s*{_QNAME}?", re.IGNORECASE)
_DROP_RE = re.compile(
    r"^\s*DROP\s+(TABLE|VIEW|MACRO\s+TABLE|MACRO|FUNCTION|SEQUENCE|TYPE|SCHEMA|INDEX|SECRET)\b"
    rf"(?:\s+IF\s+EXISTS)?\s*{_QNAME}?", re.IGNORECASE)
_DEALLOCATE_RE = re.compile(r"^\s*DEALLOCATE\b", re.IGNORECASE)
_COMMENT_RE = re.compile(r"^\s*COMMENT\s+ON\b", re.IGNORECASE)
_CHECKPOINT_RE = re.compile(r"^\s*(?:FORCE\s+)?CHECKPOINT\b|^\s*CALL\s+(?:force_)?checkpoint\s*\(", re.IGNORECASE)
_VARIABLE_RE = re.compile(r"^\s*(?:SET|RESET)\s+VARIABLE\b", re.IGNORECASE)
_PRAGMA_NAME_RE = re.compile(r"^\s*PRAGMA\s+([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE)
# pragmas that only read (DuckDB's own list of table-producing pragmas that
# take no action); any other pragma is 'data'
_READ_PRAGMAS = frozenset(("version", "platform", "database_size", "database_list", "table_info", "show",
                           "show_tables", "show_tables_expanded", "show_databases", "functions", "collations",
                           "storage_info", "metadata_info", "user_agent", "extension_versions", "pragma_version",
                           "duckdb_version"))


def _last_name(qname: Optional[str]) -> Optional[str]:
    if not qname:
        return None
    part = re.split(r"\s*\.\s*(?=(?:\"|[A-Za-z_]))", qname.strip())[-1]
    if part.startswith('"'):
        return part[1:-1].replace('""', '"')
    return part.lower()


def _copy_reads_only(text: str) -> bool:
    """COPY <table | (query)> TO ...: it reads. COPY ... FROM and COPY FROM
    DATABASE write."""
    m = re.match(r"^\s*COPY\s+", text, re.IGNORECASE)
    if not m:
        return False
    rest = text[m.end():]
    if re.match(r"FROM\s+DATABASE\b", rest, re.IGNORECASE):
        return False
    if rest.startswith("("):
        depth, i, q = 0, 0, None
        while i < len(rest):
            ch = rest[i]
            if q:
                if ch == q:
                    q = None
            elif ch in "'\"":
                q = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        tail = rest[i + 1:]
    else:
        nm = re.match(_QNAME + r"(?:\s*\([^)]*\))?", rest)
        if not nm:
            return False
        tail = rest[nm.end():]
    return bool(re.match(r"\s*TO\b", tail, re.IGNORECASE))


def effect(con, s: Stmt):
    """('data' | 'names' | 'nothing', names): what statement `s` (not a SELECT,
    not a SET of a known setting) can change, and for 'names' the object names
    it creates or drops (lower-cased unless quoted)."""
    text = s.query or ""
    t = s.type
    if t == "EXPLAIN":
        m = _EXPLAIN_RE.match(text)
        if not (m and m.group(1)):
            return "nothing", set()            # a plain EXPLAIN plans and runs nothing
        inner = text[m.end():]
        try:
            kinds = [p.type.name for p in con.extract_statements(inner)]
        except Exception:
            _interrupt.raise_if_interrupt()
            return "data", set()
        if kinds == ["SELECT"]:
            return "nothing", set()
        # EXPLAIN ANALYZE RUNS what it explains
        sub = [effect(con, Stmt(k, inner)) for k in kinds]
        return ("data", set()) if any(e == "data" for e, _ in sub) else ("names", set().union(*[n for _, n in sub]))
    if t == "SET" and _VARIABLE_RE.match(text):
        return "nothing", set()
    if t == "CALL" and _CHECKPOINT_RE.match(text):
        return "nothing", set()
    if t == "VACUUM" or t == "EXPORT" or t == "PREPARE":
        return "nothing", set()
    if t == "PRAGMA":
        m = _PRAGMA_NAME_RE.match(text)
        if m and m.group(1).lower() in _READ_PRAGMAS:
            return "nothing", set()
        return "data", set()
    if t == "ALTER" and _COMMENT_RE.match(text):
        return "nothing", set()
    if t == "COPY" and _copy_reads_only(text):
        return "nothing", set()
    if t == "DROP":
        if _DEALLOCATE_RE.match(text):
            return "nothing", set()
        m = _DROP_RE.match(text)
        if not m:
            return "data", set()
        kind = m.group(1).upper().split()[0]
        if kind in ("INDEX", "SECRET"):
            return "nothing", set()
        if kind in ("TABLE", "SCHEMA"):
            return "data", set()               # rows go (SCHEMA ... CASCADE drops tables)
        nm = _last_name(m.group(2))
        return "names", ({nm} if nm else {"*"})
    if t == "CREATE":
        m = _CREATE_RE.match(text)
        if not m:
            return "data", set()
        replace, kind = bool(m.group(1)), m.group(2).upper().split()[-1]
        if kind in ("INDEX", "SECRET"):
            return "nothing", set()
        if kind == "SCHEMA":
            return "names", set()
        if kind == "TABLE" and replace:
            return "data", set()               # CREATE OR REPLACE TABLE replaces a table's rows
        nm = _last_name(m.group(3))
        return "names", ({nm} if nm else {"*"})
    if t in ("ATTACH", "LOAD"):
        return "names", set()
    return "data", set()
