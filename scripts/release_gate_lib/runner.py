"""Executing a statement through gpudb and through native DuckDB, and
comparing the two.

Every execution is compared on its own: rows (in order where the ORDER BY
defines one, as a multiset otherwise, and up to ties where the ORDER BY is not
total), column names, column types, or the error class when native raises.
A valid statement that raises through gpudb is RAISED whatever it raised.

Values are compared as typed Python values with NaN, -0.0 and the decimal
scale kept — except a group's representative, compared by DuckDB's equality
(_relaxed_columns); on the `sql()` path the rows are also compared as DuckDB's own
text (`COLUMNS(*)::VARCHAR` over the relation the wrapper handed back), which
is the only way to tell an infinite TIMESTAMP from 9999-12-31 23:59:59.999999,
a TIMESTAMP_NS from its microsecond truncation, or one month from 30 days.
"""
from __future__ import annotations

import collections
import math
import json
import re
import datetime
import decimal
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import duckdb

PASS, AMBIG, BOTH_ERR, DIFF, RAISED, SKIP = "pass", "native-ambiguous", "both-error", "DIFFERENT", "RAISED", "skip"
SEVERITY = {PASS: 0, SKIP: 0, BOTH_ERR: 0.5, AMBIG: 1, DIFF: 3, RAISED: 4}
LOSSY_TYPES = ("TIMESTAMP", "DATE", "TIME", "INTERVAL")   # types a Python fetch can fold together
WAIT_REASONS = ("not_resident", "residency", "memory")


def canon(v):
    if v is None:
        return ("N",)
    if isinstance(v, bool):
        return ("B", v)
    if isinstance(v, int):
        return ("I", v)
    if isinstance(v, float):
        # exact, the sign of a zero and of a NaN included: where DuckDB does not
        # determine which of two equal values it returns (a group's
        # representative), compare() compares by DuckDB's equality instead
        if v != v:
            return ("F", "-nan" if math.copysign(1.0, v) < 0 else "nan")
        return ("F", repr(v))
    if isinstance(v, decimal.Decimal):
        return ("D", str(v))
    if isinstance(v, datetime.datetime):
        return ("T", v.isoformat())
    if isinstance(v, datetime.date):
        return ("d", v.isoformat())
    if isinstance(v, datetime.time):
        return ("t", v.isoformat())
    if isinstance(v, datetime.timedelta):
        return ("V", repr(v))
    if isinstance(v, str):
        return ("S", v)
    if isinstance(v, (bytes, bytearray)):
        return ("Y", bytes(v))
    if isinstance(v, uuid.UUID):
        return ("U", str(v))
    if isinstance(v, (list, tuple)):
        return ("L", tuple(canon(x) for x in v))
    if isinstance(v, dict):
        return ("M", tuple(sorted((str(k), canon(x)) for k, x in v.items())))
    return ("O", repr(v))


def show(rows, n=6) -> str:
    if rows is None:
        return "-"
    s = repr(rows[:n])
    return (s[:600] + "...") if len(s) > 600 else s + (f" (+{len(rows) - n} rows)" if len(rows) > n else "")


@dataclass
class Res:
    kind: str                         # rows | dberr | raise
    rows: Optional[List[tuple]] = None
    desc: Optional[List[Tuple[str, str]]] = None
    text: Optional[List[tuple]] = None
    err: str = ""
    cls: str = ""
    lr: Dict[str, Any] = field(default_factory=dict)
    where: str = ""                   # raise: 'call' | 'fetch'
    ms: float = 0.0

    def summary(self) -> str:
        if self.kind == "rows":
            return f"{len(self.rows)} rows {show(self.rows)}" + (f" | text {show(self.text, 4)}" if self.text else "")
        return f"{self.kind} {self.cls}: {self.err[:300]}"


def run_native(h, sql: str, want_text: bool) -> Res:
    t0 = time.perf_counter()
    try:
        r = h.execute(sql)
        desc = [(d[0], str(d[1])) for d in r.description]
        rows = r.fetchall()
        text = None
        if want_text and any(t.startswith(LOSSY_TYPES) for _, t in desc):
            text = h.sql(sql).project("COLUMNS(*)::VARCHAR").fetchall()
        return Res("rows", rows, desc, text, ms=(time.perf_counter() - t0) * 1000)
    except duckdb.Error as e:
        return Res("dberr", err=str(e).splitlines()[0] if str(e) else "", cls=type(e).__name__)


def run_gpu(h, sql: str, api: str, want_text: bool) -> Res:
    t0 = time.perf_counter()
    where = "call"
    try:
        if api == "execute":
            h.execute(sql)
            lr = h.last_rewrite()
            where = "fetch"
            desc = [(d[0], str(d[1])) for d in h.description]
            rows = h.fetchall()
            text = None
        else:
            rel = h.sql(sql)
            lr = h.last_rewrite()
            where = "fetch"
            desc = list(zip(rel.columns, (str(t) for t in rel.types)))
            rows = rel.fetchall()
            text = None
            if want_text and any(t.startswith(LOSSY_TYPES) for _, t in desc):
                text = rel.project("COLUMNS(*)::VARCHAR").fetchall()
        return Res("rows", rows, desc, text, lr=lr, ms=(time.perf_counter() - t0) * 1000)
    except duckdb.Error as e:
        return Res("dberr", err=str(e).splitlines()[0] if str(e) else "", cls=type(e).__name__,
                   lr=_lr(h), where=where)
    except Exception as e:      # noqa: BLE001 — anything else reaching the user is the finding
        tb = traceback.format_exc(limit=6)
        return Res("raise", err=f"{e} | {tb.splitlines()[-3].strip() if len(tb.splitlines()) > 3 else ''}",
                   cls=f"{type(e).__module__}.{type(e).__name__}", lr=_lr(h), where=where)


def _lr(h) -> Dict[str, Any]:
    try:
        return h.last_rewrite()
    except Exception:            # noqa: BLE001
        return {}


def _runs(rows, pos, fold):
    out = []
    for r in rows:
        k = tuple(_fold(r[p], fold) for p in pos)
        if out and out[-1][0] == k:
            out[-1][1][r] += 1
        else:
            out.append((k, collections.Counter([r])))
    return out


def _fold(c, fold):
    if fold and c and c[0] == "S":
        return ("S", c[1].lower())
    return c


def cmp_rows(nat: List[tuple], got: List[tuple], ordered: bool, total: bool, positions, nondet: bool,
             full: Optional[List[tuple]], fold: bool, alt=None, limited: bool = False,
             order_free: bool = False) -> Tuple[str, str]:
    if order_free and ordered and not total:
        # the ORDER BY name may bind the alias or the table's column (stmts, the
        # name hazard): right under either reading is right
        if positions is None and alt:
            o, why = cmp_rows(nat, got, ordered, total, None, nondet, full, fold, alt, limited)
            if o != DIFF:
                return o, why
        if not limited:
            if collections.Counter(nat) != collections.Counter(got):
                return DIFF, "rows (as multisets)"
            return (PASS, "") if nat == got else (AMBIG, "same rows, under an order the outputs do not determine")
        if full is None:
            return AMBIG, "rows cut by a LIMIT under an undetermined order (native without the LIMIT unreadable)"
        if len(nat) == len(got) and not (collections.Counter(got) - collections.Counter(full)):
            return (PASS, "") if nat == got else (AMBIG, "rows cut by a LIMIT under an order the outputs do not determine")
        return DIFF, "rows that are not in native's answer without the LIMIT"
    if positions is None and alt and ordered and not total:
        best = None
        for p in alt:
            o, why = cmp_rows(nat, got, ordered, total, p, nondet, full, fold, limited=limited)
            if o != DIFF:
                return o, why + f" (ORDER BY name read as output {p[0] + 1})"
            best = best or (o, why)
        return best
    if not ordered:
        return (PASS, "") if collections.Counter(nat) == collections.Counter(got) else (DIFF, "rows (as multisets)")
    if nat == got:
        return PASS, ""
    if len(nat) != len(got):
        return DIFF, f"row count {len(got)} vs native {len(nat)}"
    if total and not nondet and not fold:
        return DIFF, "rows (in order; the ORDER BY is total)"
    if positions is not None:
        nr, gr = _runs(nat, positions, fold), _runs(got, positions, fold)
        if [k for k, _ in nr] != [k for k, _ in gr]:
            return DIFF, "ORDER BY keys differ"
        fullruns = {}
        if full is not None:
            for k, c in _runs(full, positions, fold):
                fullruns.setdefault(k, collections.Counter()).update(c)
        last = len(nr) - 1
        for j, ((k, cn), (_, cg)) in enumerate(zip(nr, gr)):
            if cn == cg:
                continue
            if j in (0, last) and full is not None and not (cg - fullruns.get(k, collections.Counter())):
                continue            # a run cut by LIMIT / OFFSET: any rows of that tie are an answer
            if j in (0, last) and full is None and limited:
                # native without the LIMIT could not be read (on DuckDB 1.5 a finite
                # TIMESTAMPTZ needs pytz to fetch): a cut tie that cannot be checked
                return AMBIG, "rows of a tie cut by the LIMIT (native without the LIMIT unreadable)"
            return DIFF, "rows within the same ORDER BY key differ"
        return AMBIG, "order among ties (the ORDER BY is not total)"
    if collections.Counter(nat) == collections.Counter(got) and (nondet or not total):
        return AMBIG, "same rows, order differs where native's order is not determined"
    if nondet and full is not None and not (collections.Counter(got) - collections.Counter(full)):
        return AMBIG, "native returns different rows run to run at the LIMIT"
    return DIFF, "rows (in order)"


def compare(st, nat: Res, got: Res, nondet: bool, full: Optional[Res], fold: bool) -> Tuple[str, str]:
    if nat.kind == "dberr":
        if got.kind == "dberr":
            return (BOTH_ERR, "") if got.cls == nat.cls else (DIFF, f"error class {got.cls} vs native {nat.cls}")
        if got.kind == "raise":
            return RAISED, f"{got.cls} ({got.where}) where native raised {nat.cls}"
        return DIFF, f"returned rows where native raised {nat.cls}"
    if got.kind != "rows":
        return RAISED, f"{got.cls} ({got.where})"
    if [n for n, _ in nat.desc] != [n for n, _ in got.desc]:
        return DIFF, f"column names {[n for n, _ in got.desc]} vs native {[n for n, _ in nat.desc]}"
    if [t for _, t in nat.desc] != [t for _, t in got.desc]:
        return DIFF, f"column types {[t for _, t in got.desc]} vs native {[t for _, t in nat.desc]}"
    # a group's representative (min / max, a grouped column, DISTINCT) is
    # compared by DuckDB's equality, everything else exactly (_relaxed_columns)
    relax = _relaxed_columns(st.sql(0) if hasattr(st, "sql") else "", nat.desc, fold)

    def typed(rows):
        return [tuple(_equal_typed(canon(v), relax[j]) if j in relax else canon(v) for j, v in enumerate(r))
                for r in rows]
    ca, cb = typed(nat.rows), typed(got.rows)
    cf = typed(full.rows) if full is not None and full.kind == "rows" else None
    alt = getattr(st, "alt_positions", None)
    o, why = cmp_rows(ca, cb, st.ordered, st.total, st.positions, nondet, cf, fold, alt, bool(st.limit_free),
                      getattr(st, "order_free", False))
    # The text rows come from a second execution of each relation, so they are
    # compared only where that execution is determined: a total ORDER BY, or no
    # ORDER BY at all (as multisets). A tie at a LIMIT can pick other rows the
    # second time, on either side.
    if o == PASS and nat.text is not None and got.text is not None and (st.total or not st.ordered) \
            and not nondet:
        ver = duckdb.__version__
        ta = [tuple(_equal_text(x, relax.get(j), ver) for j, x in enumerate(r)) for r in nat.text]
        tb = [tuple(_equal_text(x, relax.get(j), ver) for j, x in enumerate(r)) for r in got.text]
        o2, why2 = cmp_rows(ta, tb, st.ordered, st.total, st.positions, nondet, None, fold, alt)
        if o2 == DIFF:
            return DIFF, "as DuckDB text: " + why2
    return o, why


# ---- values DuckDB holds equal but prints differently ------------------------------------
# A group's representative is whichever row of the group DuckDB met first, and
# of two values it holds equal it may print either: 0.0 / -0.0 and nan / -nan
# (FLOAT, DOUBLE), `1 month` / `30 days` (INTERVAL), and under a NOCASE
# collation `a` / `A`. Measured: native alone printed both spellings of one
# group run to run (-0.0 on 2.0.1 at 4 and 16 threads; the INTERVAL pair on
# 1.5.6 six times each over 12 runs, on 2.0.0 one spelling per process). Such a
# column is compared by DuckDB's own equality — and only such a column: a
# grouped column, a DISTINCT output, or a min / max / any_value / first / last /
# arg_min / arg_max / mode result. Everything else is compared exactly.
# Checked: TIMETZ values at different offsets are not equal (no relaxation); a
# DECIMAL column has one scale; a LIST / STRUCT with -0.0 prints it but the
# gate's data holds no such column.
_REP_AGGS = frozenset(("min", "max", "any_value", "arbitrary", "first", "last", "arg_min", "arg_max", "argmin",
                       "argmax", "min_by", "max_by", "mode"))
_PARSER = None
_AGGS = None
_REP_CACHE: Dict[str, Optional[frozenset]] = {}


def _parser():
    global _PARSER, _AGGS
    if _PARSER is None:
        _PARSER = duckdb.connect()
        _AGGS = frozenset(str(r[0]).lower() for r in _PARSER.execute(
            "SELECT function_name FROM duckdb_functions() GROUP BY function_name "
            "HAVING bool_or(function_type = 'aggregate')").fetchall())
    return _PARSER


def _walk_rep(x, grouping: bool) -> bool:
    """Does expression `x` carry a group's representative: a min / max / ...
    result, or (in a statement that groups) a column read outside an aggregate?"""
    if isinstance(x, list):
        return any(_walk_rep(v, grouping) for v in x)
    if not isinstance(x, dict):
        return False
    cls = x.get("class")
    if cls in ("SUBQUERY", "WINDOW"):
        return False
    if cls == "FUNCTION":
        name = str(x.get("function_name") or "").lower()
        if name in _REP_AGGS:
            return True
        if name in (_AGGS or ()):
            return False
    if cls == "COLUMN_REF":
        return grouping
    return any(_walk_rep(v, grouping) for k, v in x.items() if k not in ("filter", "order_bys"))


def _node_reps(node, ctes) -> Optional[List[bool]]:
    if not isinstance(node, dict):
        return None
    if node.get("type") == "SET_OPERATION_NODE":
        sides = _setop_sides(node)
        reps = [_node_reps(c, ctes) for c in sides]
        if not reps or any(r is None for r in reps) or len({len(r) for r in reps}) != 1:
            return None
        out = [any(col) for col in zip(*reps)]
        if not node.get("setop_all", True):           # UNION without ALL deduplicates: every column
            out = [True] * len(out)
        return out
    if node.get("type") != "SELECT_NODE":
        return None
    ctes = dict(ctes)
    cm = node.get("cte_map") or {}
    for ent in (cm.get("map") or []) if isinstance(cm, dict) else []:
        v = ent.get("value") or {}
        q = v.get("query_node") or (v.get("query") or {}).get("node")       # 2.0 / 1.5 shapes
        if q is not None:
            ctes[str(ent.get("key")).lower()] = q
    grouping = bool(node.get("group_expressions")) or bool(node.get("group_sets")) \
        or node.get("aggregate_handling") == "FORCE_AGGREGATES" \
        or any((m or {}).get("type") == "DISTINCT_MODIFIER" for m in node.get("modifiers") or [])
    ft = node.get("from_table") or {}
    if ft.get("type") == "SUBQUERY":
        inner_node = ((ft.get("subquery") or {}).get("node"))
    elif ft.get("type") == "BASE_TABLE" and str(ft.get("table_name") or "").lower() in ctes:
        inner_node = ctes[str(ft.get("table_name")).lower()]
    else:
        inner_node = None
    out = []
    sel = node.get("select_list") or []
    for e in sel:
        if e.get("class") in ("STAR", "COLUMNS") or e.get("type") == "STAR":
            if grouping:
                return [True] * 4096           # every column of a DISTINCT * (cut to the output's width)
            if len(sel) == 1 and inner_node is not None:
                return _node_reps(inner_node, ctes)     # `SELECT * FROM (…)`: the inner statement's
            return None                         # a * beside other columns: not followed
        out.append(_walk_rep(e, grouping))
    # a plain projection of a derived table or CTE inherits its representatives by name
    if not grouping and not any(out):
        if inner_node is not None:
            inner = _node_reps(inner_node, ctes)
            names = _output_names(inner_node)
            if inner is None or names is None:
                return None
            by = {n.lower(): r for n, r in zip(names, inner)}
            out = []
            for e in node.get("select_list") or []:
                if e.get("class") == "COLUMN_REF":
                    out.append(by.get(str((e.get("column_names") or [""])[-1]).lower(), True))
                else:
                    out.append(_walk_rep(e, True) and any(by.values()))
    return out


def _setop_sides(node) -> list:
    if isinstance(node.get("left"), dict):
        return [node.get("left"), node.get("right")]          # 1.5
    return [c for c in node.get("children") or [] if isinstance(c, dict)]   # 2.0


def _output_names(node) -> Optional[List[str]]:
    if not isinstance(node, dict):
        return None
    if node.get("type") == "SET_OPERATION_NODE":
        sides = _setop_sides(node)
        return _output_names(sides[0]) if sides else None
    names = []
    for e in node.get("select_list") or []:
        if e.get("alias"):
            names.append(e["alias"])
        elif e.get("class") == "COLUMN_REF":
            names.append((e.get("column_names") or [""])[-1])
        else:
            names.append("")
    return names


def representative_columns(sql: str, width: int) -> Optional[frozenset]:
    """The output columns of `sql` that carry a group's representative, from
    DuckDB's parse; None when the statement's shape is not one this reader
    follows (then compare() treats a column of a relaxed type as one where the
    statement groups at all — the rule the gate used before)."""
    if sql in _REP_CACHE:
        hit = _REP_CACHE[sql]
        return None if hit is None else frozenset(j for j in hit if j < width)
    out = None
    try:
        tree = json.loads(_parser().execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0])
        if not tree.get("error") and len(tree.get("statements") or []) == 1:
            reps = _node_reps(tree["statements"][0]["node"], {})
            if reps is not None:
                out = frozenset(j for j, r in enumerate(reps) if r)
    except Exception:            # noqa: BLE001 — not parsed here: the fallback below
        out = None
    if len(_REP_CACHE) > 20000:
        _REP_CACHE.clear()
    _REP_CACHE[sql] = out
    return None if out is None else frozenset(j for j in out if j < width)


_GROUPING_RE = re.compile(r"\b(?:GROUP\s+BY|DISTINCT|(?:min|max|any_value|arbitrary|first|last|arg_min|arg_max|"
                          r"argmin|argmax|min_by|max_by|mode)\s*\()", re.IGNORECASE)
_FLOAT_TYPES = ("DOUBLE", "FLOAT", "REAL")


def _relaxed_columns(sql: str, desc, fold: bool) -> Dict[int, str]:
    """{column: kind} for the columns compared by DuckDB's equality."""
    kinds = {}
    for j, (_n, t) in enumerate(desc or []):
        tu = str(t).upper()
        if tu in _FLOAT_TYPES:
            kinds[j] = "float"
        elif tu == "INTERVAL":
            kinds[j] = "interval"
        elif fold and tu == "VARCHAR":
            kinds[j] = "nocase"
    if not kinds:
        return {}
    reps = representative_columns(sql, len(desc))
    if reps is None:
        reps = set(range(len(desc))) if _GROUPING_RE.search(sql or "") else set()
    return {j: k for j, k in kinds.items() if j in reps}


_MONTH = 30
_DAY_US = 86400 * 1000000
_IV_PART = re.compile(r"(-?\d+)\s+(year|years|mon|mons|month|months|day|days)\b")
_IV_TIME = re.compile(r"(-)?(\d+):(\d{2}):(\d{2})(?:\.(\d{1,6}))?")


def interval_parts(text: str) -> Optional[Tuple[int, int, int]]:
    """(months, days, micros) of DuckDB's text for an INTERVAL; None when the
    text is not one."""
    months = days = micros = 0
    rest = text
    for num, unit in _IV_PART.findall(text):
        n = int(num)
        if unit.startswith("year"):
            months += 12 * n
        elif unit.startswith("mon"):
            months += n
        else:
            days += n
        rest = rest.replace(f"{num} {unit}", "", 1)
    m = _IV_TIME.search(rest)
    if m:
        us = (int(m.group(2)) * 3600 + int(m.group(3)) * 60 + int(m.group(4))) * 1000000 \
            + int((m.group(5) or "0").ljust(6, "0"))
        micros = -us if m.group(1) else us
        rest = rest.replace(m.group(0), "", 1)
    if rest.strip():
        return None
    return months, days, micros


def interval_key(parts: Tuple[int, int, int], version: str) -> tuple:
    """What DuckDB's `=` compares an INTERVAL by. 2.x: the whole length with a
    month of 30 days (`1 month -1 day` = `29 days`); 1.x: the normalised parts,
    micros carried into days and days into months with truncation toward zero
    (there `1 month -1 day` <> `29 days`) — measured, and checked against DuckDB's own `=` on random pairs
    by release_gate_selftest.py."""
    mo, d, us = parts
    if not version.startswith("1."):
        return ("t", (mo * _MONTH + d) * _DAY_US + us)

    def tdiv(a, b):
        q = abs(a) // abs(b)
        return q if (a >= 0) == (b > 0) else -q
    # micros carry into days first, then days into months (C++ division)
    days = d + tdiv(us, _DAY_US)
    rus = us - tdiv(us, _DAY_US) * _DAY_US
    return ("n", mo + tdiv(days, _MONTH), days - tdiv(days, _MONTH) * _MONTH, rus)


def _equal_typed(c, kind: str):
    if kind == "float" and c and c[0] == "F":
        return ("F", "nan" if c[1] in ("nan", "-nan") else ("0.0" if c[1] in ("0.0", "-0.0") else c[1]))
    if kind == "nocase" and c and c[0] == "S":
        return ("S", c[1].lower())
    return c          # INTERVAL: Python's timedelta already counts a month as 30 days


def _equal_text(x, kind: Optional[str], version: str):
    if x is None:
        return ("N",)
    if kind == "float":
        if x in ("-0.0", "-0"):
            return ("S", x[1:])
        if x == "-nan":
            return ("S", "nan")
    elif kind == "interval":
        p = interval_parts(x)
        if p is not None:
            return ("V",) + interval_key(p, version)
    elif kind == "nocase":
        return ("S", x.lower())
    return ("S", x)


def diff_detail(nat: Res, got: Res) -> str:
    """Where two row lists part: the first position they differ at, and the
    rows only one side has (as multisets)."""
    if nat.kind != "rows" or got.kind != "rows":
        return ""
    a = [tuple(canon(v) for v in r) for r in nat.rows]
    b = [tuple(canon(v) for v in r) for r in got.rows]
    first = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    ca, cb = collections.Counter(a), collections.Counter(b)
    raw_a = {tuple(canon(v) for v in r): r for r in nat.rows}
    raw_b = {tuple(canon(v) for v in r): r for r in got.rows}
    only_n = [raw_a[k] for k in (ca - cb)][:3]
    only_g = [raw_b[k] for k in (cb - ca)][:3]
    out = f"first differing row #{first}"
    if first < len(a) and first < len(b):
        out += f": native {nat.rows[first]!r} / gpudb {got.rows[first]!r}"
    out += f"; only native ({sum((ca - cb).values())}): {only_n!r}; only gpudb ({sum((cb - ca).values())}): {only_g!r}"
    return out[:900]


def worst(a: str, b: str) -> str:
    return a if SEVERITY[a] >= SEVERITY[b] else b
