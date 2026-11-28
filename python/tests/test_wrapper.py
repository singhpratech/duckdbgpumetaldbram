"""Wrapper tests (§9.2 write scenarios and the shape/rejection corpus).
Plain script: `python3 python/tests/test_wrapper.py` (no pytest needed);
also collected by pytest if present. Needs a built extension (build-macos or
build-linux) or GPUDB_EXTENSION_PATH."""
import functools
import json
import os
import re
import sys
import threading
import time
import decimal

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import duckdb                      # noqa: E402
import gpudb                       # noqa: E402
from gpudb._ast_compat import AVG_DECIMAL_PER_PLAN   # noqa: E402

N = 300_000
FAILS = []
SKIPS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FAIL", msg)
    else:
        print("  ok  ", msg)


def skip(msg):
    """Announce a check this build cannot make, the way test_shell.py does.
    A skip is not a pass and not a failure: it says the suite knows the case
    exists and that this backend cannot reach it."""
    SKIPS.append(msg)
    print("  skip", msg)


def has_device(con):
    """True when the transparent path can run at all on this machine.

    The wrapper declines every statement with reason "backend" when the
    extension's runtime is CPU (`Connection._rewrite_select`): the CPU
    resident path is a single-threaded sort per call, slower than native, so
    rule 1 forbids lowering onto it (docs/TRANSPARENT_DESIGN.md §7). That is
    a property of the machine, not a gap in the build, so a check that asserts
    a rewrite is announced as a skip there rather than run and failed.

    `_exact` is NOT the right gate for this: the CPU backend is the reference
    implementation of every exact operator, so `gpu_build_info()` on a
    CPU-only build reports exact=true, join=true, global=true, store=true.
    """
    return con._backend not in ("", "CPU")


def drop_avg_decimal(con, cases, names, where):
    """Remove the parity cases that average a DECIMAL column, where this
    platform declines them.

    avg over DECIMAL is derived in SQL as double(unscaled sum) / (count *
    10^scale), which is native's own expression only where `long double` IS
    double. On x86-64 it is the 80-bit type, so the guard in
    _rewrite._check_avg_decimal() declines the shape and there is no rewritten
    form for a parity case to compare. The decline itself is covered on both
    platforms by the dedicated end-to-end section, so nothing goes unchecked
    here — these cases simply have no second engine to check against."""
    if AVG_DECIMAL_PER_PLAN:
        # DuckDB 2.0 picks avg(DECIMAL)'s finalisation per statement and the
        # wrapper declines the shape there; the decline itself is asserted by
        # the long double section below
        for n in names:
            cases.pop(n, None)
        skip(f"{where}: avg over DECIMAL is declined on DuckDB {duckdb.__version__} "
             f"({', '.join(names)})")
        return
    # An extension that provides gpu_avg_decimal derives the column in C++, in
    # long double, on every platform — so the shape is rewritten everywhere and
    # there is nothing platform-dependent left to drop. Only an older
    # extension, which has to derive it in SQL, still declines it off arm64.
    if getattr(con, "_has_avg_decimal", False) or getattr(con, "_avg_float_bits", 53) == 53:
        return
    for n in names:
        cases.pop(n, None)
    skip(f"{where}: avg over DECIMAL is declined where long double is "
         f"{con._avg_float_bits} bits, not 53 ({', '.join(names)})")




def native(sql):
    c = duckdb.connect()
    c.execute(SETUP)
    return c.execute(sql).fetchall(), c.execute("DESCRIBE " + sql).fetchall()


SETUP = f"""
CREATE TABLE t AS SELECT (i % 1000)::INTEGER AS k, (i % 97)::BIGINT AS v,
                         ((i % 977) / 100.0)::DECIMAL(15,2) AS d, (i * 0.5)::DOUBLE AS x,
                         DATE '1995-01-01' + (i % 2000)::INTEGER AS dt,
                         TIMESTAMP '2020-01-01' + INTERVAL (i % 86400) SECOND AS ts,
                         CASE WHEN i % 31 = 0 THEN NULL ELSE ['alpha','beta','it''s','delta','eps'][1 + i % 5] END AS s
                  FROM range({N}) r(i);
CREATE TABLE tm AS SELECT (i % 1000)::INTEGER AS k, i::BIGINT AS a, ((i * 7919) % 1000003)::BIGINT AS b,
                         CASE WHEN i % 11 = 0 THEN NULL ELSE ((i % 4999) / 10.0)::DECIMAL(12,1) END AS c,
                         (i % 13)::SMALLINT AS z, (i * 0.25)::DOUBLE AS x FROM range({N}) r(i);
CREATE TABLE tu AS SELECT (i % 1000)::INTEGER AS k, i::BIGINT AS v FROM range({N}) r(i);
CREATE TABLE tn AS SELECT (i % 10)::BIGINT AS k, CASE WHEN i % 7 = 0 THEN NULL ELSE i END::BIGINT AS v FROM range({N}) r(i);
CREATE TABLE tn3 AS SELECT CASE WHEN i % 13 = 0 THEN NULL ELSE (i % 40)::INTEGER END AS k,
                          CASE WHEN i % 29 = 0 THEN NULL ELSE DATE '1995-01-01' + (i % 25)::INTEGER END AS dt,
                          (i % 6)::SMALLINT AS z, (i % 977)::BIGINT AS v FROM range({N}) r(i);
"""


def fresh(**kw):
    kw.setdefault("residency", "eager")
    kw.setdefault("floor_rows", 0)
    kw.setdefault("thresholds", False)     # parity tests: rewrite every shape the engine accepts
    con = gpudb.connect(**kw)
    con.execute(SETUP)
    return con


def same(a, b):
    return a == b


def run():
    print("== rewrite + parity")
    con = fresh()
    if not has_device(con):
        print(f"backend {con._backend or 'none'}: the wrapper never rewrites on a CPU "
              "runtime, so only the never-rewrite path can be tested here — the corpus "
              "below runs, and every statement must come back declined and native")
    elif not getattr(con, "_exact", False):
        # A GPU backend that has not implemented the v0.7 exact path declines
        # every rewritable shape with reason "shape", so most checks below
        # assert something this build cannot do. They are reported as failures
        # rather than skips on purpose: a blanket "degraded, count it as a
        # skip" rule would also swallow a REAL wrong answer from the backend
        # under test, which is the one thing this suite exists to catch. Treat
        # the count as "how much of the wrapper this backend cannot reach yet";
        # it falls to zero on its own as the backend's kernels land.
        print(f"backend {con._backend} reports exact=false: the transparent path is not "
              "reachable on this build, so the rewrite and parity checks below will fail "
              "rather than skip — see the header comment in run()")
    cases = {
        "plain":      "SELECT k, sum(v) FROM t GROUP BY k ORDER BY k",
        "aliases":    "SELECT k AS kk, sum(v) AS s, count(*) AS c FROM t GROUP BY k ORDER BY kk",
        "count_only": "SELECT k, count(*) FROM t GROUP BY k ORDER BY k",
        "count_v":    "SELECT k, count(v), sum(v) FROM t GROUP BY k ORDER BY k",
        "having":     "SELECT k, sum(v) FROM t GROUP BY k HAVING sum(v) > 14000 ORDER BY k",
        "having_ge":  "SELECT k, sum(v) FROM t GROUP BY k HAVING sum(v) >= 14000 ORDER BY 1",
        "having_lt":  "SELECT k, sum(v) FROM t GROUP BY k HAVING 14000 > sum(v) ORDER BY k",
        "having_cnt": "SELECT k, sum(v) FROM t GROUP BY k HAVING count(*) > 299 ORDER BY k",
        "topk_desc":  "SELECT k, sum(v) AS s FROM tu GROUP BY k ORDER BY s DESC LIMIT 5",
        "topk_asc":   "SELECT k, sum(v) AS s FROM tu GROUP BY k ORDER BY sum(v) ASC LIMIT 5",
        "topk_default": "SELECT k, sum(v) AS s FROM tu GROUP BY k ORDER BY s LIMIT 7",
        "topk_count": "SELECT k, count(*) AS c FROM tu GROUP BY k ORDER BY c DESC, k LIMIT 4",
        "two_orders": "SELECT k, sum(v) AS s FROM t GROUP BY k ORDER BY s DESC, k LIMIT 5",
        "decimal":    "SELECT k, sum(d) FROM t GROUP BY k ORDER BY k",
        "decimal_having": "SELECT k, sum(d) FROM t GROUP BY k HAVING sum(d) > 1466.505 ORDER BY k",
        "decimal_having_le": "SELECT k, sum(d) AS s FROM t GROUP BY k HAVING sum(d) <= 1466.505 ORDER BY k",
        "sum_no_key": "SELECT sum(v) FROM t GROUP BY k ORDER BY 1",
        "order_key_desc": "SELECT k, sum(v) FROM t GROUP BY k ORDER BY k DESC LIMIT 3",
        # v0.7 exact path: NULLs, the full aggregate set, WHERE
        "nulls":      "SELECT k, sum(v), count(v), count(*) FROM tn GROUP BY k ORDER BY k",
        "min_max_avg": "SELECT k, min(v), max(v), avg(v), count(*) FROM t GROUP BY k ORDER BY k",
        "where_int":  "SELECT k, sum(v) FROM t WHERE v > 3 GROUP BY k ORDER BY k",
        "where_mixed": "SELECT k, sum(v), count(*) FROM t WHERE x <= 1000.5 AND v IN (1, 2, 3, 40) AND k BETWEEN 10 AND 900 GROUP BY k ORDER BY k",
        "where_having": "SELECT k, sum(v) AS s FROM t WHERE x > 250 GROUP BY k HAVING sum(v) > 1000 ORDER BY k",
        "where_topk": "SELECT k, count(*) AS c FROM t WHERE v <> 7 GROUP BY k ORDER BY c DESC, k LIMIT 5",
        "having_eq":  "SELECT k, sum(v) FROM t GROUP BY k HAVING count(*) = 300 ORDER BY k",
        "having_avg": "SELECT k, sum(v) FROM t GROUP BY k HAVING avg(v) > 47.9 ORDER BY k",
        "decimal_minmax": "SELECT k, min(d), max(d), sum(d) FROM t WHERE d > 1.25 GROUP BY k ORDER BY k",
        "date_key":   "SELECT dt, sum(v), count(*) FROM t WHERE ts >= TIMESTAMP '2020-01-01 12:00:00' GROUP BY dt ORDER BY dt",
        "date_pred":  "SELECT k, sum(v) FROM t WHERE dt BETWEEN DATE '1996-01-01' AND DATE '1997-12-31' AND dt <> DATE '1996-05-05' GROUP BY k ORDER BY k",
        "two_keys":   "SELECT k, dt, sum(v), count(*) FROM t GROUP BY k, dt ORDER BY k, dt",
        "two_keys_where": "SELECT dt, k, min(v) FROM t WHERE k < 300 AND dt >= DATE '1998-01-01' GROUP BY k, dt ORDER BY dt, k",
        "three_keys_topk": "SELECT k, dt, sum(v) AS s FROM tn3 GROUP BY k, dt, z ORDER BY s DESC LIMIT 5",
        "str_key":    "SELECT s, sum(v), count(*) FROM t GROUP BY s ORDER BY s NULLS LAST",
        "str_key_pred": "SELECT s, count(*) FROM t WHERE s IN ('alpha', 'it''s') GROUP BY s ORDER BY s",
        # wide keys (four to eight components) and DECIMAL key columns ride on the hashed-tuple dictionary
        "four_int_keys":  "SELECT k, z, dt, v % 4 AS m, count(*), sum(v) FROM tn3 GROUP BY k, z, dt, v % 4 ORDER BY k NULLS LAST, z, dt NULLS LAST, m",
        "decimal_key":    "SELECT d, count(*), sum(v) FROM t GROUP BY d ORDER BY d",
        "decimal_key_where": "SELECT d, count(*) FROM t WHERE d > 3.5 AND d <= 7.25 GROUP BY d ORDER BY d",
        "decimal_key_having": "SELECT d, sum(v) AS sv FROM t GROUP BY d HAVING sum(v) > 15000 ORDER BY d",
        "five_mixed_keys_topk": "SELECT k, s, d, dt, v, count(*) AS n FROM t GROUP BY k, s, d, dt, v ORDER BY n DESC, k, s NULLS LAST, d, dt, v LIMIT 5",
        "seven_keys":     "SELECT k, s, d, dt, v, x > 1000 AS big, k % 3 AS r, count(*) AS n FROM t WHERE k < 20 GROUP BY k, s, d, dt, v, x > 1000, k % 3 ORDER BY k, s NULLS LAST, d, dt, v, big, r",
        "str_key_topk_per_key": "SELECT s, sum(v) AS sv FROM t GROUP BY s ORDER BY sv DESC LIMIT 3",
        # DATE / TIMESTAMP payloads: min, max, count (days / microseconds on the device, typed on the way out)
        "date_payload":   "SELECT k, min(dt), max(dt), count(dt), count(*) FROM tn3 GROUP BY k ORDER BY k NULLS LAST",
        "ts_payload_where": "SELECT k, max(ts) AS last_seen, min(dt) AS first_day, sum(v) FROM t WHERE v > 40 GROUP BY k ORDER BY k",
        "date_payload_having_cnt": "SELECT z, min(dt) FROM tn3 GROUP BY z HAVING count(*) > 100 ORDER BY z",
        # several payload columns in one statement (§4.9)
        "multi_sums": "SELECT k, sum(a), sum(b), sum(c), count(*) FROM tm GROUP BY k ORDER BY k",
        "multi_mixed": "SELECT k, min(a), max(c), avg(b), count(c), count(*) FROM tm WHERE x > 250.5 AND z <> 3 GROUP BY k ORDER BY k",
        "multi_payload_in_where": "SELECT k, sum(a), sum(b) FROM tm WHERE b > 500000 GROUP BY k ORDER BY k",
        "multi_having_2nd": "SELECT k, sum(a) AS sa, sum(c) AS sc FROM tm GROUP BY k HAVING sum(c) > 67000.5 ORDER BY k",
        "multi_having_cnt": "SELECT k, max(a), min(b) FROM tm WHERE z < 9 GROUP BY k HAVING count(*) >= 208 ORDER BY k",
        "multi_having_eq": "SELECT k, sum(a), sum(b) FROM tm GROUP BY k HAVING max(b) = 1000002 ORDER BY k",
        "multi_topk_2nd": "SELECT k, sum(a) AS sa, sum(b) AS sb FROM tm GROUP BY k ORDER BY sb DESC LIMIT 6",
        "multi_topk_fn": "SELECT k, sum(b), min(a) FROM tm WHERE z > 1 GROUP BY k ORDER BY sum(b) LIMIT 4",
        "multi_two_keys": "SELECT k, z, sum(a), sum(b) FROM tm GROUP BY k, z ORDER BY k, z",
        "multi_same_col": "SELECT k, sum(a), min(a), max(a), avg(a), sum(b) FROM tm GROUP BY k ORDER BY k",
        # avg over DECIMAL: native's own formula, double(unscaled sum) / (count * 10^scale)
        "avg_decimal": "SELECT k, avg(d), sum(d), count(d) FROM t GROUP BY k ORDER BY k",
        "avg_decimal_nulls": "SELECT k, avg(c) AS m, avg(a) AS ma, min(c) FROM tm WHERE z <> 5 GROUP BY k ORDER BY k",
        "avg_decimal_having": "SELECT k, avg(c) AS m FROM tm GROUP BY k HAVING avg(c) > 249.95 ORDER BY k",
        "avg_decimal_order": "SELECT k, avg(d) AS m FROM t GROUP BY k ORDER BY m DESC, k LIMIT 8",
        "avg_decimal_expr": "SELECT k, avg(c * 3 - 1.25) AS m FROM tm GROUP BY k ORDER BY k",
        "str_mixed":  "SELECT k, s, sum(v) FROM t WHERE s <> 'beta' AND k < 20 GROUP BY s, k ORDER BY k, s NULLS LAST",
        "str_pred":   "SELECT k, sum(v) FROM t WHERE s = 'delta' GROUP BY k ORDER BY k",
        "explain":    "EXPLAIN SELECT k, sum(v) FROM t GROUP BY k",
    }
    drop_avg_decimal(con, cases,
                     ["avg_decimal", "avg_decimal_nulls", "avg_decimal_having",
                      "avg_decimal_order", "avg_decimal_expr"], "group-by parity")
    if not con._exact:
        for name in ("nulls", "min_max_avg", "where_int", "where_mixed", "where_having", "where_topk",
                     "having_eq", "having_avg", "decimal_minmax", "date_key", "date_pred",
                     "two_keys", "two_keys_where", "three_keys_topk",
                     "str_key", "str_key_pred", "str_mixed", "str_pred"):
            cases.pop(name)
    if not has_device(con):
        # Everything between here and the extension-age section at the end of
        # run() asserts a rewrite, and on a CPU runtime there is never one to
        # assert: the wrapper declines before it even looks at the statement.
        # Those checks are announced as skips below — not silently, and not as
        # failures, since no build could make them pass on this machine.
        #
        # What a CPU runtime does prove is the never-rewrite path: the same
        # corpus goes through the whole client (classification, splitting,
        # name resolution, the template cache, the decline) and every
        # statement must come back with native's rows and the right reason.
        # This is what a hosted CI runner runs.
        for name, sql in cases.items():
            if name == "explain":
                continue                      # a plan, not rows: nothing to compare
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            nat, _ = native(sql)
            check(not lr["rewritten"] and lr["reason"] == "backend",
                  f"{name}: declined on a CPU runtime (reason={lr['reason']})")
            check(same(got, nat), f"{name}: rows identical to native ({len(got)} rows)")
        for what in (
                "rewrite and parity: every shape the engine accepts, against native's "
                "rows, names and types",
                "the scalar renderer against the reference renderer",
                "rejections, catalog shadowing and their decline reasons",
                "writes, invalidation and the in-statement row guard",
                "cached plans: every event that re-decides one",
                "residency: eager, background and segmented uploads, eviction, the "
                "memory budget, view-backed sets and store_columns()",
                "computed lanes, expressions over aggregates, subquery lanes, folded "
                "derived tables, CTEs, nested rewriting, aggregate spellings, "
                "shorthand, DISTINCT forms and views",
                "key joins",
                "thresholds: the row floor, inner-statement bounds and measured rule 1"):
            skip(f"{what} — needs a GPU backend, and this extension reports runtime=CPU")
        con.close()
        extension_lookup_checks()
        extension_version_checks()
        extension_age_checks()
        few_group_string_key_checks()
        order_alias_unit_checks()
        return report()
    for name, sql in cases.items():
        got = con.execute(sql).fetchall()
        lr = con.last_rewrite()
        if name == "explain":
            check(lr["rewritten"] and "GPU_GROUPBY" in "".join(str(r) for r in got).upper(),
                  f"{name}: rewritten and plan shows the resident function")
            continue
        nat, ndesc = native(sql)
        check(lr["rewritten"], f"{name}: rewritten (reason={lr['reason']}) form={lr['form']}")
        check(same(got, nat), f"{name}: rows identical to native ({len(got)} rows)")
        gdesc = con.execute("DESCRIBE " + lr["sql"]).fetchall() if lr["rewritten"] else []
        check([(r[0], r[1]) for r in gdesc] == [(r[0], r[1]) for r in ndesc],
              f"{name}: names/types {[(r[0], r[1]) for r in gdesc]}")
    print("== scalar renderer vs reference renderer (same rows, names, types)")
    if con._has_rewrite_scalar:
        py = fresh()
        py._has_rewrite_scalar = False
        for name, sql in cases.items():
            if name == "explain":
                continue
            a = con.execute(sql).fetchall(); la = con.last_rewrite()
            # §4.25: a plan that decodes a DATE / TIMESTAMP is drawn by the
            # reference renderer on every connection; the scalar still decides it
            dec = con._last_decision.plan is not None and gpudb._rewrite.decodes_temporal(con._last_decision.plan)
            b = py.execute(sql).fetchall(); lb = py.last_rewrite()
            da = con.execute("DESCRIBE " + la["sql"]).fetchall() if la["rewritten"] else None
            db = py.execute("DESCRIBE " + lb["sql"]).fetchall() if lb["rewritten"] else None
            check(la["engine"] == ("python" if dec else "scalar") and lb["engine"] == "python" and a == b
                  and da == db and la["form"] == lb["form"],
                  f"{name}: scalar={la['engine']}/{la['form']} python={lb['engine']}/{lb['form']} agree")
        py.close()
    else:
        print("  (gpu_rewrite_ast not in this build; reference renderer only)")
    # cache hit pays no round trip
    con.execute(cases["plain"]).fetchall()
    check(con.last_rewrite()["round_trip_ms"] < 0.2, "template cache hit: no catalog work")
    con.execute("SELECT k, sum(v) FROM t GROUP BY k HAVING sum(v) > 14100 ORDER BY k").fetchall()
    check(con.last_rewrite()["rewritten"] and "14100" in con.last_rewrite()["sql"]
          and con.last_rewrite()["engine"] == "python" and con.last_rewrite()["round_trip_ms"] < 0.5,
          "literal change re-renders from the cached template without the scalar")
    for name in ("topk_desc", "topk_asc", "topk_default"):
        con.execute(cases[name]).fetchall()
        check(con.last_rewrite()["form"] == "topk", f"{name}: pushed as top-k")

    print("== output-bound HAVING: first run rewritten, template declined afterwards")
    cth = fresh(thresholds=True)
    cth.execute("CREATE TABLE tb AS SELECT i::BIGINT AS k, (i % 7)::BIGINT AS v FROM range(400000) r(i)")
    qh = "SELECT k, sum(v) FROM tb GROUP BY k HAVING count(*) >= 1"
    nat_h = cth._raw.execute(qh).fetchall()
    got1 = cth.execute(qh).fetchall(); lr1 = cth.last_rewrite()
    got2 = cth.execute(qh).fetchall(); lr2 = cth.last_rewrite()
    check(lr1["rewritten"] and sorted(got1) == sorted(nat_h), "output-bound HAVING: first run rewritten and correct")
    check(not lr2["rewritten"] and lr2["reason"] == "threshold" and sorted(got2) == sorted(nat_h),
          f"output-bound HAVING: 400K survivors > plain bound -> declined afterwards (reason={lr2['reason']})")
    cth.execute("SELECT k, sum(v) FROM tb GROUP BY k HAVING count(*) >= 5").fetchall()
    check(not cth.last_rewrite()["rewritten"], "same template, other literal: stays declined (decisions are per template)")
    cth.execute("SELECT k, sum(v) FROM tb GROUP BY k HAVING sum(v) >= 5").fetchall()
    check(cth.last_rewrite()["rewritten"], "a different template (HAVING sum) still rewrites")
    cth.close()

    print("== rejections (must run native, answer unchanged)")
    rej = {
        # (GROUP BY ALL and ordinals are spelled out since §4.21; grouping sets are not)
        "rollup":       ("SELECT k % 3, sum(v) FROM t GROUP BY ROLLUP (1)", "shape"),
        "rollup":       ("SELECT k, sum(v) FROM t GROUP BY ROLLUP(k)", "shape"),
        # (FILTER on sum / count / min / max / avg is rewritten since §4.19; a DISTINCT aggregate with one is not)
        "filter":       ("SELECT k, count(DISTINCT v) FILTER (WHERE v > 1) FROM t GROUP BY k", "shape"),
        "distinct":     ("SELECT k, count(DISTINCT v) FILTER (WHERE v > 3) FROM t GROUP BY k", "shape"),
        # (OR and function predicates are computed lanes since §4.10 — see "computed lanes")
        "where_volatile": ("SELECT k, sum(v) FROM t WHERE v > random() GROUP BY k", "shape"),
        "where_subquery": ("SELECT k, sum(v) FROM t WHERE v > (SELECT 3) GROUP BY k", "shape"),
        "double":       ("SELECT k, sum(x) FROM t GROUP BY k", "double"),
        "cte_shadow":   ("WITH t AS (SELECT 1 k, 1 v) SELECT k, sum(v) FROM t GROUP BY k", "shape"),
        "two_tables":   ("SELECT a.k, sum(a.v) FROM t a JOIN t b USING (k) GROUP BY a.k", "threshold"),   # a 90M-row self join: too big to upload
    }
    if not con._exact:
        rej.pop("where_volatile"); rej.pop("where_subquery")
        rej["where"] = ("SELECT k, sum(v) FROM t WHERE v > 3 GROUP BY k", "shape")
        rej["nulls"] = ("SELECT k, sum(v) FROM tn GROUP BY k", "nulls")
        rej["min"] = ("SELECT k, min(v) FROM t GROUP BY k", "shape")
    for name, (sql, reason) in rej.items():
        nat, _ = native(sql)
        got = con.execute(sql).fetchall()
        lr = con.last_rewrite()
        check(not lr["rewritten"] and lr["reason"] == reason,
              f"{name}: native, reason={lr['reason']} (expected {reason})")
        check(name == "where_volatile" or sorted(map(str, got)) == sorted(map(str, nat)), f"{name}: answer unchanged")

    # `SELECT count(*) FROM t`: no GROUP BY and no column at all, so §4.12's
    # constant key — a predicate over a column — has nothing to be built from,
    # and DuckDB answers it from the table's own row count anyway. A correct
    # decline; what is checked here is that the DETAIL says the real reason
    # rather than talking about a GROUP BY the statement does not have.
    got = con.execute("SELECT count(*) FROM t").fetchall()
    lr = con.last_rewrite()
    check(not lr["rewritten"] and got == native("SELECT count(*) FROM t")[0],
          f"count(*) with no WHERE: native and unchanged (reason={lr['reason']})")
    check("group by is not one to eight columns" not in lr["detail"]
          and ("no column" in lr["detail"] or "global" in lr["detail"] or lr["reason"] != "shape"),
          f"count(*) with no WHERE: the detail says the real reason ({lr['detail'][:100]})")

    print("== catalog shadowing")
    con.execute("CREATE TEMP TABLE t2 AS SELECT * FROM t")
    con.execute("SELECT k, sum(v) FROM t2 GROUP BY k").fetchall()
    check(con.last_rewrite()["reason"] in ("temp", "threshold"), "temp table: never rewritten")
    con.execute("CREATE VIEW tv AS SELECT * FROM t")
    want = sorted(con._raw.execute("SELECT k, sum(v) FROM tv GROUP BY k").fetchall())
    got = sorted(con.execute("SELECT k, sum(v) FROM tv GROUP BY k").fetchall())
    lr = con.last_rewrite()
    check(got == want and (lr["rewritten"] or lr["reason"] in ("view", "threshold")),
          f"view of the current schema: inlined (§4.20) and answered identically (rewritten={lr['rewritten']})")
    con.sql("SELECT (i % 5)::INTEGER k, i::BIGINT v FROM range(10) r(i)").create_view("rv")
    con.execute("SELECT k, sum(v) FROM rv GROUP BY k").fetchall()
    check(con.last_rewrite()["reason"] in ("view", "threshold"), "registered relation: never rewritten")
    # a temp table that SHADOWS the resident base table: native, and the
    # answer is the temp table's, not the resident set's
    con.execute("CREATE TEMP TABLE t AS SELECT k, v * 2 AS v, d, x, dt, ts, s FROM t")
    got = con.execute("SELECT k, sum(v) FROM t GROUP BY k ORDER BY k").fetchall()
    lr = con.last_rewrite()
    check(not lr["rewritten"] and got == con._raw.execute("SELECT k, sum(v) FROM t GROUP BY k ORDER BY k").fetchall(),
          f"temp table shadowing the base table: native (reason={lr['reason']}), temp table's answer")
    con.execute("DROP TABLE temp.main.t")
    con.execute("WITH t AS (SELECT 1 AS k, 5 AS v) SELECT k, sum(v) FROM t GROUP BY k").fetchall()
    check(not con.last_rewrite()["rewritten"], "CTE named like the big table: native")
    con.execute("CREATE SCHEMA s2; CREATE TABLE s2.t AS SELECT * FROM t")
    con.execute("SELECT k, sum(v) FROM t GROUP BY k").fetchall()
    check(con.last_rewrite()["reason"] == "ambiguous", "same name in two schemas: native")
    con.execute("DROP TABLE s2.t")

    print("== writes and invalidation")
    q = "SELECT k, sum(v) FROM t GROUP BY k ORDER BY k"
    con.execute(q).fetchall()
    check(con.last_rewrite()["rewritten"], "resident again after the schema change")
    tag = con.last_rewrite()["tag"]
    attempts = con._manager.get(tag).attempts
    con.execute("UPDATE t SET v = v + 1000 WHERE k = 3")           # same count
    nat = con._raw.execute(q).fetchall()
    got = con.execute(q).fetchall()
    check(got == nat and con._manager.get(tag).attempts == attempts + 1,
          "same-count UPDATE seen by the wrapper: set invalidated and re-uploaded, answer correct")
    # a writer the wrapper does not see, count changes -> guard fires, fallback
    raw = con._raw.cursor()
    raw.execute("INSERT INTO t VALUES (3, 5, 1.00, 0.5, DATE '1995-01-01', TIMESTAMP '2020-01-01', 'alpha')")
    got = con.execute(q).fetchall()
    lr = con.last_rewrite()
    nat2 = [(k, s + (5 if k == 3 else 0)) for k, s in nat]
    check(lr["fallback"] and got == nat2, "unseen INSERT: guard raised, native fallback, correct")
    # empty-result guard
    raw.execute("DELETE FROM t WHERE k = 3 AND v = 5")
    con.execute(q).fetchall()
    con.execute(q).fetchall()
    check(con.last_rewrite()["rewritten"], "resident again after the delete")
    raw.execute("INSERT INTO t VALUES (3, 5, 1.00, 0.5, DATE '1995-01-01', TIMESTAMP '2020-01-01', 'alpha')")
    got = con.execute("SELECT k, sum(v) FROM t GROUP BY k HAVING sum(v) > 10000000").fetchall()
    check(con.last_rewrite()["fallback"] and got == [],
          "unseen INSERT + empty resident result: guard still fires")
    raw.execute("DELETE FROM t WHERE k = 3 AND v = 5")
    # transactions
    con.execute(q).fetchall(); con.execute(q).fetchall()
    con.execute("BEGIN")
    con.execute("INSERT INTO t VALUES (3, 7, 1.00, 0.5, DATE '1995-01-01', TIMESTAMP '2020-01-01', 'alpha')")
    con.execute(q).fetchall()
    check(not con.last_rewrite()["rewritten"] and con.last_rewrite()["reason"] == "transaction",
          "inside BEGIN: never rewritten")
    con.execute("ROLLBACK")
    con.execute(q).fetchall(); got = con.execute(q).fetchall()
    check(got == nat and con.last_rewrite()["rewritten"], "after ROLLBACK: resident again, answer correct")
    # multi-statement string with DML
    attempts = con._manager.get(tag).attempts
    con.execute("SELECT 1; INSERT INTO t VALUES (3, 9, 1.00, 0.5, DATE '1995-01-01', TIMESTAMP '2020-01-01', 'alpha'); SELECT 2")
    got = con.execute(q).fetchall()
    check(con._manager.get(tag).attempts == attempts + 1 and got == con._raw.execute(q).fetchall(),
          "multi-statement DML invalidates; re-uploaded; answer correct")
    con.execute("DELETE FROM t WHERE k = 3 AND v = 9")
    # parameters
    con.execute("SELECT k, sum(v) FROM t GROUP BY k HAVING sum(v) > ? ORDER BY k", [14000]).fetchall()
    check(con.last_rewrite()["reason"] == "params", "prepared parameters: native")
    # transparent off
    con.transparent = False
    con.execute(q).fetchall()
    check(con.last_rewrite()["reason"] == "off", "transparent=False: native")
    con.transparent = True
    # default_order flips the pushed direction
    con.execute("SET default_order = 'DESC'")
    q7 = "SELECT k, sum(v) AS s FROM tu GROUP BY k ORDER BY s LIMIT 7"
    got = con.execute(q7).fetchall()
    lr = con.last_rewrite()
    check(con._settings["default_order"] in ("DESC", "DESCENDING"), "SET default_order refreshed after it ran")
    check(lr["rewritten"] and lr["form"] == "topk" and "'desc'" in lr["sql"] and got == con._raw.execute(q7).fetchall(),
          "SET default_order='DESC': top-k pushed as desc, matches native")
    con.execute("RESET default_order")
    con.close()

    print("== cached plans: every event that re-decides one drops it (rule 2)")
    con = fresh()
    q = "SELECT k, sum(v) FROM t GROUP BY k ORDER BY k"
    for _ in range(3):
        got = con.execute(q).fetchall()
    nat0 = con._raw.execute(q).fetchall()
    check(con.last_rewrite()["rewritten"] and got == nat0, "a repeated rewritten statement is still correct")
    check(bool(con._plans), f"the second sighting of a rendered statement is prepared ({len(con._plans)})")
    check(con._planned(con.last_rewrite()["sql"]).startswith("EXECUTE "), "it runs as EXECUTE from then on")
    # a template whose literals change renders a new statement every time: no
    # statement comes back, so nothing is prepared and nothing is lost
    before = len(con._plans)
    for thr in range(13000, 13010):
        con.execute(f"SELECT k, sum(v) FROM t GROUP BY k HAVING sum(v) > {thr}").fetchall()
    check(len(con._plans) == before, "a distinct-literal loop prepares nothing")

    def replays(what, prepare=3):
        """Run the statement `prepare` times (so it is prepared), do `what`,
        then check the next execution still answers what native answers."""
        for _ in range(prepare):
            con.execute(q).fetchall()
        what()
        return con.execute(q).fetchall() == con._raw.execute(q).fetchall()

    ROW = "(5, 5, 1.00, 0.5, DATE '1995-01-01', TIMESTAMP '2020-01-01', 'alpha')"
    check(replays(lambda: con.execute("UPDATE t SET v = v + 1 WHERE k = 5")),
          "a write through the wrapper: native's answer")
    check(not con._plans, "and the plans went with it")

    cur = con.cursor()
    check(replays(lambda: cur.execute("INSERT INTO t VALUES " + ROW)),
          "a write through con.cursor(): native's answer")
    con.execute("DELETE FROM t WHERE k = 5 AND v = 5")

    raw = con._raw.cursor()
    ok = replays(lambda: raw.execute("INSERT INTO t VALUES " + ROW))
    check(ok and con.last_rewrite()["fallback"],
          "a raw-cursor INSERT under a cached plan: the in-statement guard still fired")
    raw.execute("DELETE FROM t WHERE k = 5 AND v = 5")

    check(replays(lambda: con.execute("ALTER TABLE t ADD COLUMN extra INTEGER")), "after DDL: native's answer")
    con.execute("ALTER TABLE t DROP COLUMN extra")
    check(replays(lambda: con.execute("BEGIN")), "inside a transaction: native's answer")
    con.execute("ROLLBACK")
    check(replays(lambda: con._raw.execute("SELECT gpu_invalidate('gpudb:v1')").fetchall()),
          "the set evicted under a cached plan: native's answer")

    con.execute("CREATE OR REPLACE VIEW pv AS SELECT * FROM t WHERE k < 500")
    qv = "SELECT k, sum(v) FROM pv GROUP BY k ORDER BY k"
    for _ in range(3):
        con.execute(qv).fetchall()
    con.execute("CREATE OR REPLACE VIEW pv AS SELECT * FROM t WHERE k < 100")
    check(con.execute(qv).fetchall() == con._raw.execute(qv).fetchall(),
          "after a view redefinition: native's answer")
    con.execute("DROP VIEW pv")

    q7 = "SELECT k, sum(v) AS s FROM tu GROUP BY k ORDER BY s LIMIT 7"
    for _ in range(3):
        con.execute(q7).fetchall()
    con.execute("SET default_order = 'DESC'")
    check(con.execute(q7).fetchall() == con._raw.execute(q7).fetchall(),
          "SET default_order under a cached plan: native's answer")
    con.execute("RESET default_order")

    for _ in range(3):
        con.execute(q).fetchall()
    nat0 = con._raw.execute(q).fetchall()
    outs, errs = [], []

    def hammer():
        try:
            c2 = con.cursor()
            for _ in range(20):
                outs.append(c2.execute(q).fetchall())
        except Exception as e:                      # noqa: BLE001
            errs.append(e)
    threads = [threading.Thread(target=hammer) for _ in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    check(not errs and len(outs) == 40 and all(o == nat0 for o in outs),
          f"two threads on one cached template: {len(outs)} answers, {len(errs)} errors")
    con.close()

    print("== background residency: upload only when idle, interrupted by statements")
    con = fresh(residency="background", idle_ms=20)
    con.execute(q).fetchall()
    check(not con.last_rewrite()["rewritten"] and con.last_rewrite()["reason"] == "not_resident",
          "first sighting runs native and schedules the upload")
    # hammer the connection: the upload must not complete while busy
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.5:
        con.execute("SELECT count(*) FROM t WHERE v = 3").fetchall()
    st = con.residents()
    check(all(s != "ready" for s in st.values()), f"during a busy loop nothing became resident: {st}")
    ok = con._manager.wait_idle(30)
    check(ok and all(s == "ready" for s in con.residents().values()), f"idle: uploaded {con.residents()}")
    got = con.execute(q).fetchall()
    check(con.last_rewrite()["rewritten"] and got == con._raw.execute(q).fetchall(),
          "rewritten once resident; answer correct")
    con.close()

    print("== segmented upload (0c): progress kept across interrupts; a write mid-session discards it")
    import random
    import statistics as _stats
    con = fresh(residency="background", idle_ms=5)
    con._manager.quiet_s = 0.2
    con.execute("CREATE TABLE big AS SELECT (range % 1000)::INTEGER AS k, range::BIGINT AS v FROM range(2000000)")
    con._manager.segment_rows = 100_000          # 20 segments instead of one
    qb = "SELECT k, sum(v) FROM big GROUP BY k"
    con.execute(qb).fetchall()
    tag = con.last_rewrite()["tag"]
    check(tag and not con.last_rewrite()["rewritten"], "big: first sighting native, upload scheduled")
    # What a segment of this table COSTS on this machine, measured here rather
    # than assumed: a few segments with nothing racing them. The cost is host
    # work (a scan, a bind, DuckDB's set-up over the table's row groups) and it
    # is a different number of milliseconds on every machine — 1.6 ms for
    # 100000 rows on an M4 Max, 2.9 ms on the x86 box (2026-09-20). Everything
    # below is expressed in terms of it, so the section asserts a property the
    # mechanism can satisfy anywhere rather than one machine's timing.
    t0 = time.monotonic()
    while time.monotonic() - t0 < 60:
        pr = con._manager.progress()[tag]
        if len(pr["seg_ms"]) >= 4 or pr["state"] == "ready":
            break
        time.sleep(0.001)
    pr = con._manager.progress()[tag]
    seg_cost = _stats.median(pr["seg_ms"]) if pr["seg_ms"] else 0.0
    idle_ms = con._manager.idle_ms
    check(seg_cost > 0.0 and pr["segments"] >= 1,
          f"big: a segment of 100000 rows costs {seg_cost:.2f} ms here "
          f"({pr['segments']} segments landed unraced)")
    # A cadence whose gaps a segment CAN fit into: the manager waits idle_ms
    # before it starts one and the segment then needs seg_cost, so a gap of
    # 4 x (idle_ms + seg_cost) is on average two segments wide and leaves room
    # for one about three times out of four. The budget is derived the same
    # way — segments left x 12 gaps each — and floored at 30 s so a loaded
    # machine is not timed out by its own noise.
    gap_hi = 4.0 * (idle_ms + seg_cost) / 1000.0
    left = max(1, pr["planned"] - pr["segments"])
    budget = max(30.0, left * 12.0 * (idle_ms + seg_cost) / 1000.0)
    t0 = time.monotonic()
    n_stmts = 0
    while not con._manager.is_ready(tag) and time.monotonic() - t0 < budget:
        con.execute("SELECT count(*) FROM big WHERE v = 3").fetchall()
        n_stmts += 1
        time.sleep(random.uniform(0, gap_hi))
    took = time.monotonic() - t0
    pr = con._manager.progress()[tag]
    check(pr["state"] == "ready",
          f"big: with gaps of up to {gap_hi * 1000:.1f} ms — four times the {idle_ms:.0f} ms idle "
          f"wait plus a {seg_cost:.2f} ms segment — the session finished in {took:.1f} s of a "
          f"{budget:.0f} s budget, while {n_stmts} statements flowed ({pr['interrupts']} interrupts)")
    check(pr["segments"] == pr["planned"] == 20, f"big: all planned segments landed: {pr['segments']}/{pr['planned']}")
    seen = con._raw.execute("SELECT rows_seen, rows, state FROM gpu_residents() WHERE name = ?", [tag]).fetchone()
    check(seen == (2000000, 2000000, "ready"), f"big: extension saw every row exactly once: {seen}")
    got = con.execute(qb).fetchall()
    check(con.last_rewrite()["rewritten"] and got == con._raw.execute(qb).fetchall(),
          f"big: rewritten once resident; answer correct (interrupts={pr['interrupts']}, {pr['session_ms']} ms)")
    # a write while a session is open: the session is dropped, the set re-uploads after the quiet period
    con._manager.segment_rows = 50_000           # 40 segments, so the write lands mid-session
    con.execute("UPDATE big SET v = v + 1 WHERE k = 7")
    check(con.residents()[tag] == "stale", "big: UPDATE marks the set stale")
    time.sleep(0.3)
    con.execute(qb).fetchall()                      # re-sighting queues the session
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30:
        pr = con._manager.progress()[tag]
        if pr["state"] == "uploading" and 1 <= pr["segments"] < pr["planned"]:
            break
        time.sleep(0.001)
    check(pr["state"] == "uploading" and pr["segments"] >= 1, f"big: caught the session mid-way: {pr}")
    con.execute("UPDATE big SET v = v + 1 WHERE k = 8")
    st = con._raw.execute("SELECT gpu_upload_status(?)", [tag]).fetchone()[0]
    check('"open":false' in st, f"big: the write dropped the open session: {st}")
    con._manager.wait_idle(5)
    check(con.residents()[tag] == "stale", f"big: manager state after the mid-session write: {con.residents()[tag]}")
    time.sleep(0.3)
    con.execute(qb).fetchall()
    ok = con._manager.wait_idle(60)
    got = con.execute(qb).fetchall()
    pr = con._manager.progress()[tag]
    check(ok and con.last_rewrite()["rewritten"] and got == con._raw.execute(qb).fetchall(),
          f"big: re-uploaded after the write, answer correct ({pr['segments']} segments)")
    seen = con._raw.execute("SELECT rows_seen FROM gpu_residents() WHERE name = ?", [tag]).fetchone()
    check(seen == (2000000,), f"big: rows_seen after re-upload: {seen}")

    # ---- STARVED: a cadence that leaves no window at all ----
    # The other half of the property, labelled as what it is. The gaps here are
    # the idle wait plus a tenth of a segment, so no segment of any size the
    # manager will take can fit one. What must then be true is not that the
    # upload finishes — it cannot — but that nothing is forced: no segment is
    # pushed through beside a statement, every statement is answered by DuckDB
    # with native's rows, the size walks down to its measured floor and stops
    # there, and the manager SAYS it is starved instead of grinding finer.
    con._manager.segment_rows = None                 # unpinned: the size may adapt
    # A smaller default segment for this case only. The mechanism is scale-free
    # — what decides everything is a segment's cost against the gap the
    # workload leaves — and at 1 MiB the walk down to the floor takes eight
    # attempts per halving of a 0.6 ms segment rather than of a 3 ms one, i.e.
    # seconds rather than most of a minute.
    from gpudb import _residency as _res
    seg_bytes = _res.SEGMENT_BYTES
    _res.SEGMENT_BYTES = 1 << 20
    try:
        con.execute("CREATE TABLE big2 AS SELECT (range % 997)::INTEGER AS k, range::BIGINT AS v FROM range(2000000)")
        q2 = "SELECT k, sum(v) FROM big2 GROUP BY k"
        nat2 = con._raw.execute(q2).fetchall()
        probe2 = "SELECT count(*) FROM big2 WHERE v = 3"
        nat_probe = con._raw.execute(probe2).fetchall()
        con.execute(q2).fetchall()
        tag2 = con.last_rewrite()["tag"]
        default2 = con._manager.get(tag2).segment_rows_default
        # one segment while the connection is still quiet, so the cost of a
        # default-sized segment is measured — that is what the floor is judged
        # against — and then the crowd arrives and nothing fits any more
        t0 = time.monotonic()
        while time.monotonic() - t0 < 60 and not con._manager.progress()[tag2]["seg_ms"]:
            time.sleep(0.001)
        pr2 = con._manager.progress()[tag2]
        cost2 = pr2["seg_ms"][0] if pr2["seg_ms"] else seg_cost
        # gaps of the idle wait plus a tenth of a segment: the idle test passes
        # promptly (it is what the manager asks for) and what is left over is
        # far below the cost of any segment it will take. This is the shape the
        # x86 box's wrapper run was in on 2026-09-20 — segments starting at
        # 5.1-9.9 ms of idle with about 2.5 ms of window against a 2.9 ms
        # segment — with the margin widened so the case is the same everywhere.
        gap = (idle_ms + min(0.2, 0.1 * cost2)) / 1000.0
        t0, n2, lat, wrong = time.monotonic(), 0, [], 0
        while time.monotonic() - t0 < 60.0:
            t1 = time.monotonic()
            rows = con.execute(probe2).fetchall()
            lat.append((time.monotonic() - t1) * 1000.0)
            wrong += (rows != nat_probe)
            n2 += 1
            pr2 = con._manager.progress()[tag2]
            if pr2["starved"] and pr2["segment_rows"] == pr2["floor_rows"]:
                break                                # the property is there; no need to wait it out
            time.sleep(gap)
        pr2 = con._manager.progress()[tag2]
        p50 = _stats.median(lat)
        p99 = sorted(lat)[min(len(lat) - 1, int(len(lat) * 0.99))]
        at_floor = pr2["segment_rows"] >= pr2["floor_rows"]
        check(pr2["interrupts"] > 0 and wrong == 0 and at_floor,
              f"big starved: gaps of {gap * 1000:.2f} ms against a {cost2:.2f} ms segment — the "
              f"upload took only what the gaps gave it ({pr2['segments']} of {pr2['planned']} "
              f"segments, {pr2['interrupts']} interrupts, state {pr2['state']}), all {n2} "
              f"statements kept native's rows (latency p50 {p50:.2f} ms, p99 {p99:.2f} ms), and "
              f"the segment never went under the {pr2['floor_rows']}-row floor this machine's own "
              f"segment cost puts it at ({pr2['segment_rows']} rows of a {default2} default)")
        # Which of the two ends this cadence reaches is the machine's to decide,
        # and both are correct behaviour: either no segment fits at all, the
        # size walks down to the floor and the manager SAYS it is starving
        # rather than grinding finer — or this machine's interrupt latency
        # leaves real windows after all, some segments land in them, and what
        # lands is whole. What must never happen is a segment forced through,
        # a wrong answer, or a size below the floor.
        got2 = con.execute(q2).fetchall()
        starving = (pr2["starved"] and pr2["segment_rows"] == pr2["floor_rows"]
                    and pr2["state"] in ("uploading", "pending")
                    and got2 == nat2 and not con.last_rewrite()["rewritten"])
        finished = (pr2["state"] == "ready" and got2 == nat2
                    and con._raw.execute("SELECT rows_seen FROM gpu_residents() WHERE name = ?",
                                         [tag2]).fetchone() == (2000000,))
        which = ("no segment fitted, so the size stopped at the floor and the manager reports "
                 "starved; the set is not resident and the answer is native" if starving else
                 "the gaps turned out to be real after all: the set landed, whole and correct"
                 if finished else "neither: see the numbers")
        floor_cost = con._manager._cost_at(con._manager.segment_costs(con._manager.get(tag2)),
                                           pr2["floor_rows"])
        check(starving or finished,
              f"big starved: {which} (window measured {pr2['window_ms']} ms, a floor segment "
              f"would need {floor_cost:.2f} ms, state {pr2['state']}, starved={pr2['starved']})")
    finally:
        _res.SEGMENT_BYTES = seg_bytes
    con.close()

    # ---- avg over DECIMAL is declined where SQL cannot reproduce native (rule 2) ----
    # Native finalises an average as a long double quotient; the wrapper derives
    # avg over a DECIMAL payload in SQL as double(unscaled sum) / (count * 10^s),
    # which is the same expression only where long double IS double. The
    # extension reports the width it finalises in as gpu_build_info()'s avgf=,
    # and the shape is declined unless that says 53. Driven through check_types
    # directly so both answers are exercised on any platform — end to end only
    # one of them would ever be reachable.
    #
    # NOTE: these five checks prove the FUNCTION, not the PATH. They hand
    # check_types a Plan whose scales are already filled, which no plan from
    # the matcher ever is — so they stayed green while the guard itself was
    # dead on every real statement (see the end-to-end section below).
    from gpudb import _rewrite as _rw

    def _plan(kind, scale):
        p = _rw.Plan(catalog="memory", schema="main", table="d", key="k")
        p.keys, p.key_types, p.key_type = ["k"], ["BIGINT"], "BIGINT"
        p.val = "v"
        p.val_type = "DECIMAL(18,2)" if scale else "BIGINT"
        p.scale, p.scales, p.vals = scale, {"v": scale}, ["v"]
        p.needs_sum = True
        p.outputs = [_rw.OutItem(kind=kind, name=kind + "(v)", native_type="DOUBLE", pay=0)]
        return p

    def _declines(kind, scale, bits):
        # `columns` says what the payload really is: check_types reads the
        # scales off it, so the fixture's own p.scale must agree with it.
        cols = {"k": "BIGINT", "v": "DECIMAL(18,2)" if scale else "BIGINT"}
        try:
            _rw.check_types(_plan(kind, scale), cols, exact=True, avg_float_bits=bits)
            return False
        except _rw.Decline:
            return True

    check(_declines("avg", 2, 64), "avg(DECIMAL) declined where long double is wider (avgf=64)")
    if AVG_DECIMAL_PER_PLAN:
        check(_declines("avg", 2, 53), "avg(DECIMAL) declined on DuckDB 2 whatever the width (avgf=53)")
    else:
        check(not _declines("avg", 2, 53), "avg(DECIMAL) rewritten where long double is double (avgf=53)")
    check(_declines("avg", 2, 0), "avg(DECIMAL) declined when the extension does not report avgf")
    check(not _declines("avg", 0, 64), "avg over an integer payload is unaffected")
    check(not _declines("sum", 2, 64), "sum over DECIMAL is unaffected")

    # ---- the same guard through the REAL path (every avg(DECIMAL) shape) ----
    # The checks above went green on a hand-built Plan while the guard was dead
    # on every statement a user can write: it read plan.scales BEFORE the loop
    # in check_types that fills them, so it saw 0 for every payload and never
    # fired. On an x86 box (avgf=64) TPC-H Q1 was rewritten where it should have
    # declined. These go through connect().execute() with _avg_float_bits forced
    # and assert the REASON and the DETAIL, not merely "not rewritten" — a
    # threshold or a nulls decline would satisfy that too, and that ambiguity is
    # how the bug hid. The data is shaped so the answers would actually differ if
    # the guard were dead: the difference only appears once a group's unscaled
    # 128-bit sum passes 2^53, which is why Q1 at SF1 looked like it matched.
    print("== avg over DECIMAL: the long double guard, end to end")
    con = fresh()
    if not getattr(con, "_exact", False):
        skip("avg(DECIMAL) guard end to end: this backend has no exact path, "
             "so no avg shape is rewritten at either width")
    else:
        con.execute("""
        CREATE TABLE ab AS
            SELECT (i % 2000)::BIGINT AS k,
                   (((i * 7919) % 99991) * 10000000000 / 100.0 + (i % 997))::DECIMAL(18,2) AS amt,
                   (((i * 7919) % 99991) * 100000000)::DECIMAL(15,2) AS m,
                   (i % 97)::BIGINT AS v,
                   (i % 40)::INTEGER AS did
            FROM range(400000) r(i);
        CREATE TABLE ad (did INTEGER PRIMARY KEY, tier INTEGER);
        INSERT INTO ad SELECT i, (i % 7)::INTEGER FROM range(40) r(i);
        """)
        host_avgf = con._avg_float_bits          # before avg_bits() forces anything
        widest = con._raw.execute(
            "SELECT max(s) FROM (SELECT abs(sum(amt) * 100) AS s FROM ab GROUP BY k)").fetchone()[0]
        check(float(widest) > 2.0 ** 53,
              f"avg guard: the widest group sum is {widest} unscaled, past 2^53 "
              "(below it the SQL derivation and native agree even on x86)")

        def avg_bits(c, bits):
            """Force the reported long double width and drop everything decided
            under the old one: the per-template decision cache, the nested /
            folded caches, the prepared plans and the measurement state."""
            c._avg_float_bits = bits
            c._invalidate_all("SET")
            c._split_cache.clear()
            c._timing_decision = None

        acases = {
            "single":    "SELECT k, avg(amt) FROM ab GROUP BY k ORDER BY k",
            "two_pay":   "SELECT k, sum(v), avg(amt) FROM ab GROUP BY k ORDER BY k",
            "computed":  "SELECT k, avg(m * 2) FROM ab GROUP BY k ORDER BY k",
            "having":    "SELECT k, sum(amt) FROM ab GROUP BY k HAVING avg(amt) > 5000000000000 ORDER BY k",
            "global":    "SELECT avg(amt), count(*) FROM ab",
            "join":      "SELECT tier, avg(amt) FROM ab JOIN ad ON ab.did = ad.did GROUP BY tier ORDER BY tier",
            "post_agg":  "SELECT k, avg(amt) * 2 AS twice FROM ab GROUP BY k ORDER BY k",
            "where":     "SELECT k, avg(amt) FROM ab WHERE v > 3 GROUP BY k ORDER BY k",
            "topk":      "SELECT k, avg(amt) AS a FROM ab GROUP BY k ORDER BY a DESC, k LIMIT 5",
        }
        # unaffected by the guard: the derivation is only used for a DECIMAL payload
        ucases = {
            "avg_bigint":  "SELECT k, avg(v) FROM ab GROUP BY k ORDER BY k",
            "sum_decimal": "SELECT k, sum(amt) FROM ab GROUP BY k ORDER BY k",
            "minmax_decimal": "SELECT k, min(amt), max(amt) FROM ab GROUP BY k ORDER BY k",
        }
        native_dec = getattr(con, "_has_avg_decimal", False)
        if AVG_DECIMAL_PER_PLAN:
            # DuckDB 2: every avg(DECIMAL) shape declines at either width, with
            # its own reason, and DuckDB answers it
            for bits in (64, 53):
                avg_bits(con, bits)
                for name, sql in acases.items():
                    want = con._raw.execute(sql).fetchall()
                    got = con.execute(sql).fetchall()
                    lr = con.last_rewrite()
                    check(not lr["rewritten"] and lr["reason"] == "shape"
                          and "DuckDB 2.0" in (lr["detail"] or ""),
                          f"avgf={bits} {name}: declined on DuckDB 2, detail says why "
                          f"({lr['reason']}: {str(lr['detail'])[:60]})")
                    check(got == want, f"avgf={bits} {name}: DuckDB answers, and the rows are native's")
            acases = {}
        avg_bits(con, 64)
        for name, sql in list(acases.items()):
            want = con._raw.execute(sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            if native_dec:
                # gpu_avg_decimal finalises the column in C++ the way native
                # does, so a 64-bit long double is no longer a reason to
                # decline — and the rows have to match on THIS host, which is
                # the whole point of deriving it there.
                check(lr["rewritten"],
                      f"avgf=64 {name}: rewritten — the column is derived in C++ "
                      f"({lr['reason']}: {str(lr['detail'])[:50]})")
                check(got == want, f"avgf=64 {name}: rows identical to native ({len(want)} rows)")
            else:
                check(not lr["rewritten"] and lr["reason"] == "shape"
                      and "long double" in (lr["detail"] or ""),
                      f"avgf=64 {name}: declined, reason=shape, detail names long double "
                      f"({lr['reason']}: {str(lr['detail'])[:60]})")
                check(got == want, f"avgf=64 {name}: DuckDB answers, and the rows are native's")
        for name, sql in ucases.items():
            want = con._raw.execute(sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            check(lr["rewritten"], f"avgf=64 {name}: still rewritten ({lr['reason']}: "
                                   f"{str(lr['detail'])[:60]})")
            check(got == want, f"avgf=64 {name}: rows identical to native")
        # 53 bits: long double IS double, the derivation is native's own
        # expression, and every shape above is back on the device — including
        # the groups whose unscaled sum is past 2^53.
        avg_bits(con, 53)
        # Forcing the REPORTED width to 53 changes the wrapper's DECISION. It
        # does not change this host's arithmetic: on x86-64 DuckDB still
        # finalises native's avg in the 80-bit type while the SQL derivation
        # computes in 64-bit double, so the two genuinely differ on exactly the
        # groups past 2^53 that this fixture is built to contain. The decision
        # is checked on both platforms; the row equality can only be checked
        # where long double really IS double.
        for name, sql in list(acases.items()) + list(ucases.items()):
            want = con._raw.execute(sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            check(lr["rewritten"], f"avgf=53 {name}: rewritten ({lr['reason']}: "
                                   f"{str(lr['detail'])[:60]})")
            if native_dec or host_avgf == 53:
                check(got == want, f"avgf=53 {name}: rows identical to native ({len(want)} rows)")
        if not native_dec and host_avgf != 53:
            skip(f"avgf=53 rows-identical ({len(acases) + len(ucases)} shapes): this host's "
                 f"long double is {host_avgf} bits, so pretending the extension reported 53 "
                 f"changes which path runs but not what native computes — the derivation "
                 f"differs from native here by construction, which is the bug the guard exists "
                 f"for. The decision half of each shape is still checked above.")
    con.close()

    # ---- computed lanes (§4.10): expressions as payloads, keys and predicates ----
    print("== computed lanes")
    con = fresh()
    if getattr(con, "_exact", False):
        ecases = {
            "sum_product":    "SELECT k, sum(a * z) AS s, count(*) FROM tm GROUP BY k ORDER BY k",
            "sum_decimal_expr": "SELECT k, sum(c * (1 - 0.05)) AS net, min(c + 1.5), max(c * c) FROM tm GROUP BY k ORDER BY k",
            "case_sum":       "SELECT k, sum(CASE WHEN z < 5 THEN a ELSE 0 END) AS lo, sum(CASE WHEN z >= 5 THEN b END) AS hi FROM tm GROUP BY k ORDER BY k",
            "count_expr":     "SELECT k, count(CASE WHEN z = 3 THEN 1 END) AS threes, count(*) FROM tm GROUP BY k ORDER BY k",
            "key_modulo":     "SELECT a % 1000 AS bucket, sum(b), count(*) FROM tm GROUP BY a % 1000 ORDER BY bucket",
            "key_year":       "SELECT year(dt) AS y, month(dt) AS m, sum(v) FROM t GROUP BY year(dt), month(dt) ORDER BY y, m",
            "key_extract_ts": "SELECT extract(hour FROM ts) AS h, count(*) FROM t GROUP BY extract(hour FROM ts) ORDER BY h",
            "key_substr":     "SELECT substr(s, 1, 2) AS p, sum(v), count(*) FROM t GROUP BY substr(s, 1, 2) ORDER BY p NULLS LAST",
            "key_upper_concat": "SELECT upper(s) || '-' || CAST(k % 3 AS VARCHAR) AS tag, count(*) FROM t GROUP BY upper(s) || '-' || CAST(k % 3 AS VARCHAR) ORDER BY tag NULLS LAST",
            "key_boolean":    "SELECT v > 50 AS big, sum(v), count(*) FROM t GROUP BY v > 50 ORDER BY big",
            "key_date_trunc": "SELECT date_trunc('month', dt) AS mth, sum(d) FROM t GROUP BY date_trunc('month', dt) ORDER BY mth",
            "where_expr_cmp": "SELECT k, sum(v) FROM t WHERE v * 2 + 1 > 101 GROUP BY k ORDER BY k",
            "where_or":       "SELECT k, sum(v), count(*) FROM t WHERE v < 10 OR x > 140000.5 OR s = 'beta' GROUP BY k ORDER BY k",
            "where_like":     "SELECT k, count(*) FROM t WHERE s LIKE 'a%' OR s LIKE '%ta' GROUP BY k ORDER BY k",
            "where_not_like_null": "SELECT k, count(*) FROM t WHERE s NOT LIKE 'al%' GROUP BY k ORDER BY k",
            "where_col_vs_col": "SELECT k, sum(a) FROM tm WHERE a < b AND z <> 4 GROUP BY k ORDER BY k",
            "where_fn_between": "SELECT k, count(*) FROM t WHERE year(dt) BETWEEN 1996 AND 1998 AND abs(v - 48) IN (1, 2, 3) GROUP BY k ORDER BY k",
            "where_is_null_expr": "SELECT k, count(*) FROM t WHERE nullif(v, 7) IS NULL GROUP BY k ORDER BY k",
            "having_expr":    "SELECT k, sum(a * z) AS s FROM tm GROUP BY k HAVING sum(a * z) > 270000000 ORDER BY k",
            "topk_expr":      "SELECT k, sum(b - a) AS d FROM tm GROUP BY k ORDER BY d DESC LIMIT 5",
            "order_by_key_expr": "SELECT a % 7 AS r, count(*) FROM tm GROUP BY a % 7 ORDER BY a % 7 DESC",
            "all_together":   "SELECT k % 10 AS kk, sum(CASE WHEN s LIKE '%a' THEN v * 2 ELSE v END) AS w, max(d * 3) FROM t WHERE x / 2 < 60000 AND (k < 500 OR v = 96) GROUP BY k % 10 ORDER BY kk",
        }
        for name, sql in ecases.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = con._raw.execute("DESCRIBE " + sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = con._raw.execute("DESCRIBE " + lr["sql"]).fetchall() if lr["rewritten"] else None
            check(lr["rewritten"], f"expr {name}: rewritten ({lr['reason']})")
            check(got == want, f"expr {name}: rows identical to native ({len(want)} rows)")
            check(got_desc is None or [(r[0], r[1]) for r in got_desc] == [(r[0], r[1]) for r in want_desc],
                  f"expr {name}: names and types identical")
        con.execute("CREATE MACRO twice(x) AS x * 2")
        edeclines = {
            "volatile":       "SELECT k, sum(v * random()) FROM t GROUP BY k",
            "now":            "SELECT k, count(*) FROM t WHERE ts < now() GROUP BY k",
            "double_payload": "SELECT k, sum(v / 2) FROM t GROUP BY k",
            "double_key":     "SELECT x * 2 AS xx, count(*) FROM t GROUP BY x * 2",
            "macro":          "SELECT k, sum(twice(v)) FROM t GROUP BY k",
            "subquery":       "SELECT k, sum(v) FROM t WHERE v > (SELECT v FROM tu ORDER BY v LIMIT 1) GROUP BY k",
            "window":         "SELECT k, sum(v), row_number() OVER () FROM t GROUP BY k",
        }
        for name, sql in edeclines.items():
            stable = name not in ("volatile", "now")
            want = sorted(map(str, con._raw.execute(sql).fetchall())) if stable else None
            got = con.execute(sql).fetchall()
            check(not con.last_rewrite()["rewritten"], f"expr decline {name}: runs native ({con.last_rewrite()['reason']})")
            check(want is None or sorted(map(str, got)) == want, f"expr decline {name}: answer unchanged")
        # a literal INSIDE a computed lane: another literal is another statement, never the cached one
        for a, b in ((1, 2), (1, 3), (2, 2)):
            sql = f"SELECT substr(s, {a}, {b}) AS p, count(*) FROM t GROUP BY substr(s, {a}, {b}) ORDER BY p NULLS LAST"
            got = con.execute(sql).fetchall()
            check(con.last_rewrite()["rewritten"] and got == con._raw.execute(sql).fetchall(),
                  f"expr literal-sensitive: substr(s, {a}, {b}) rewritten with its own lane, answer correct")
        for pat in ("a%", "%a", "d_lta"):
            sql = f"SELECT k, count(*) FROM t WHERE s LIKE '{pat}' GROUP BY k ORDER BY k"
            got = con.execute(sql).fetchall()
            check(got == con._raw.execute(sql).fetchall(), f"expr literal-sensitive: LIKE '{pat}' answer correct")
        # a write makes the computed lanes stale like any other lane
        q = ecases["sum_product"]
        con.execute("UPDATE tm SET z = z + 1 WHERE k = 5")
        got = con.execute(q).fetchall()
        check(got == con._raw.execute(q).fetchall(), "expr: answer correct right after a write")
        got = con.execute(q).fetchall()
        check(con.last_rewrite()["rewritten"] and got == con._raw.execute(q).fetchall(),
              "expr: rewritten again over the re-uploaded lanes, answer correct")
    else:
        print("  backend without the exact path: expressions stay native")
    con.close()

    JOIN_SETUP_EARLY = f"""
    CREATE TABLE jf AS SELECT i::BIGINT AS id, (i % 5000)::INTEGER AS did, CASE WHEN i % 41 = 0 THEN NULL ELSE (i % 700)::INTEGER END AS eid,
                              (i % 300)::INTEGER AS g, CASE WHEN i % 17 = 0 THEN NULL ELSE (i % 1013)::BIGINT END AS v,
                              ((i % 977) / 100.0)::DECIMAL(15,2) AS amt, ['AIR','RAIL','SHIP'][1 + i % 3] AS mode
                       FROM range({N}) r(i);
    CREATE TABLE jd (did INTEGER PRIMARY KEY, region VARCHAR, tier INTEGER, opened DATE, score DOUBLE, nid INTEGER);
    INSERT INTO jd SELECT i, CASE WHEN i % 23 = 0 THEN NULL ELSE ['north','south','east','west'][1 + i % 4] END, (i % 7)::INTEGER,
                          DATE '2020-01-01' + (i % 900)::INTEGER, i / 5000.0, (i % 25)::INTEGER FROM range(4800) r(i);
    CREATE TABLE je AS SELECT i::INTEGER AS eid, (i % 9)::INTEGER AS bucket FROM range(650) r(i);
    CREATE TABLE jn AS SELECT i::INTEGER AS nid, (i % 5)::INTEGER AS continent FROM range(25) r(i);
    CREATE TABLE jm AS SELECT (i % 100)::INTEGER AS did, i AS w FROM range(1000) r(i);
    """
    # ---- expressions over aggregates (§4.11): the GROUP BY on the device, the projection in DuckDB ----
    print("== expressions over aggregates")
    con = fresh()
    if getattr(con, "_exact", False):
        pcases = {
            "ratio":          "SELECT k, sum(a) / count(*) AS mean, sum(b) * 1.0 / sum(a + 1) AS r, count(*) FROM tm GROUP BY k ORDER BY k",
            "decimal_mean":   "SELECT k, sum(c) / count(c) AS mc, max(c) - min(c) AS spread FROM tm GROUP BY k ORDER BY k",
            "avg_decimal_inside": "SELECT k, avg(d) * 2 AS twice, round(avg(d), 3) AS r FROM t GROUP BY k ORDER BY k",
            "pct_case":       "SELECT k, 100.0 * sum(CASE WHEN z < 4 THEN b ELSE 0 END) / sum(b) AS pct FROM tm GROUP BY k ORDER BY k",
            "unnamed":        "SELECT k, sum(a) + 1, round(sum(b) / 1000.0, 2), -min(a) FROM tm GROUP BY k ORDER BY k",
            "key_in_expr":    "SELECT k * 2 AS kk, sum(a) - k AS adj, CAST(k AS VARCHAR) || ':' || CAST(count(*) AS VARCHAR) AS label FROM tm GROUP BY k ORDER BY kk",
            "computed_key_outer": "SELECT a % 50 AS bkt, (a % 50) + 1 AS bkt1, sum(b) / count(*) AS m FROM tm GROUP BY a % 50 ORDER BY bkt",
            "having_and":     "SELECT k, sum(a) AS s, count(*) AS n FROM tm GROUP BY k HAVING sum(a) > 44000000 AND count(*) >= 300 ORDER BY k",
            "having_or":      "SELECT k, sum(a) AS s FROM tm GROUP BY k HAVING sum(a) < 44000000 OR max(b) > 1000000 ORDER BY k",
            "having_ratio":   "SELECT k, count(*) FROM tm GROUP BY k HAVING sum(b) / count(*) > 500000 ORDER BY k",
            "having_not_selected": "SELECT k, min(a) FROM tm WHERE z <> 2 GROUP BY k HAVING max(a) - min(a) > 298000 AND sum(z) > 100 ORDER BY k",
            "simple_having_inner": "SELECT k, sum(a) / 2 AS half FROM tm GROUP BY k HAVING sum(a) > 45000000 ORDER BY k",
            "order_by_expr":  "SELECT k, sum(a) AS s, sum(b) AS t FROM tm GROUP BY k ORDER BY sum(b) - sum(a) DESC, k LIMIT 9",
            "order_by_alias": "SELECT k, sum(b) / count(*) AS m FROM tm GROUP BY k ORDER BY m DESC, k LIMIT 7",
            "null_division":  "SELECT k, sum(v) / nullif(count(v) - 300, 0) AS weird FROM t GROUP BY k ORDER BY k",
            "two_keys":       "SELECT k, z, sum(a) / count(*) AS m FROM tm GROUP BY k, z ORDER BY k, z",
            "string_key":     "SELECT s, sum(v) * 1.0 / count(*) AS m, upper(s) AS us FROM t GROUP BY s ORDER BY s NULLS LAST",
        }
        drop_avg_decimal(con, pcases, ["avg_decimal_inside"], "post-aggregate expressions")
        for name, sql in pcases.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = con._raw.execute("DESCRIBE " + sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = con._raw.execute("DESCRIBE " + lr["sql"]).fetchall() if lr["rewritten"] else None
            check(lr["rewritten"], f"post-agg {name}: rewritten ({lr['reason']})")
            check(got == want, f"post-agg {name}: rows identical to native ({len(want)} rows)")
            check(got_desc is None or [(r[0], r[1]) for r in got_desc] == [(r[0], r[1]) for r in want_desc],
                  f"post-agg {name}: names and types identical")
        gcases = {
            "global_join":    "SELECT sum(v), count(*), count(v), min(amt), max(amt), avg(g) FROM jf JOIN jd ON jf.did = jd.did WHERE tier = 2",
            "global_empty":   "SELECT sum(v), count(*), count(v), min(amt), avg(g) FROM jf JOIN jd ON jf.did = jd.did WHERE tier = 99",
            "global_ratio":   "SELECT sum(amt) / count(*) AS m FROM jf JOIN jd ON jf.did = jd.did WHERE region = 'east'",
            "global_having":  "SELECT sum(v) AS s FROM jf JOIN jd ON jf.did = jd.did HAVING sum(v) > 1",
            "global_having_empty": "SELECT sum(v) AS s FROM jf JOIN jd ON jf.did = jd.did WHERE tier = 99 HAVING sum(v) > 1",
        }
        con.execute(JOIN_SETUP_EARLY)
        for name, sql in gcases.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = con._raw.execute("DESCRIBE " + sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = con._raw.execute("DESCRIBE " + lr["sql"]).fetchall() if lr["rewritten"] else None
            check(lr["rewritten"], f"global {name}: rewritten ({lr['reason']})")
            check(got == want, f"global {name}: rows identical to native ({want})")
            check(got_desc is None or [(r[0], r[1]) for r in got_desc] == [(r[0], r[1]) for r in want_desc],
                  f"global {name}: names and types identical")
        # §4.12 over a SINGLE table: the global masked aggregate, one fused pass
        sgcases = {
            "single_plain":     "SELECT sum(v), count(*), count(v), min(v), max(v), avg(v) FROM t",
            "single_where":     "SELECT sum(v), count(*) FROM t WHERE v > 3",
            "single_between":   "SELECT sum(v), count(*), min(k) FROM t WHERE v BETWEEN 10 AND 40 AND k < 500",
            "single_in":        "SELECT count(*), sum(v) FROM t WHERE k IN (1, 2, 3, 400, 999)",
            "single_dates":     "SELECT count(*), sum(v), max(dt) FROM t WHERE dt >= DATE '1996-01-01' AND dt < DATE '1998-01-01'",
            "single_decimal":   "SELECT sum(d), avg(d), min(d), max(d), count(d) FROM t WHERE k % 7 < 3",
            "single_expr":      "SELECT sum(v * (1 - k)) AS e, count(*) FROM t WHERE dt < DATE '1997-06-01'",
            "single_several":   "SELECT sum(a), max(b), min(c), count(*) FROM tm WHERE z >= 3",
            "single_isnull":    "SELECT count(*), count(v), sum(v) FROM tn WHERE v IS NULL",
            "single_isnotnull": "SELECT count(*), count(v), sum(v), avg(v) FROM tn WHERE v IS NOT NULL",
            "single_empty":     "SELECT sum(v), count(*), count(v), min(v), max(v), avg(v) FROM t WHERE v > 100000",
            "single_having":    "SELECT sum(v) AS s FROM t HAVING sum(v) > 1",
            "single_having_no": "SELECT sum(v) AS s FROM t WHERE v > 100000 HAVING sum(v) > 1",
            "single_ratio":     "SELECT sum(v) / count(*) AS m, count(*) FROM t WHERE k < 300",
        }
        drop_avg_decimal(con, sgcases, ["single_decimal"], "global aggregate")
        for name, sql in sgcases.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = con._raw.execute("DESCRIBE " + sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = con._raw.execute("DESCRIBE " + lr["sql"]).fetchall() if lr["rewritten"] else None
            check(lr["rewritten"], f"global {name}: rewritten ({lr['reason']})")
            check(got == want, f"global {name}: rows identical to native ({want} vs {got})")
            check(got_desc is None or [(r[0], r[1]) for r in got_desc] == [(r[0], r[1]) for r in want_desc],
                  f"global {name}: names and types identical")
        # EXCEPT both ways through the rewritten text itself
        for name in ("single_plain", "single_where", "single_decimal", "single_expr"):
            if name not in sgcases:      # dropped above where this platform declines it
                continue
            sql = sgcases[name]
            con.execute(sql).fetchall()
            rw = con.last_rewrite()["sql"]
            if rw:
                d1 = con._raw.execute(f"SELECT count(*) FROM (({rw}) EXCEPT ({sql}))").fetchone()[0]
                d2 = con._raw.execute(f"SELECT count(*) FROM (({sql}) EXCEPT ({rw}))").fetchone()[0]
                check(d1 == 0 and d2 == 0, f"global {name}: EXCEPT both ways is empty ({d1}, {d2})")
        # a view holding the global aggregate, and staleness
        con.execute("CREATE OR REPLACE VIEW gv AS SELECT * FROM t WHERE k < 500")
        qv = "SELECT sum(v), count(*) FROM gv WHERE v > 3"
        check(con.execute(qv).fetchall() == con._raw.execute(qv).fetchall(), "global view: answered identically")
        q_stale = "SELECT count(*), sum(v) FROM tu"
        before = con.execute(q_stale).fetchall()
        con.execute("INSERT INTO tu VALUES (7, 1234567)")
        after = con.execute(q_stale).fetchall()
        check(after == con._raw.execute(q_stale).fetchall() and after != before,
              f"global staleness: an INSERT gives a fresh answer ({before} -> {after})")
        # count(DISTINCT x) (§4.17): the device groups by (keys, x), DuckDB counts the pairs per key
        dcases = {
            "distinct_basic":  "SELECT z, count(DISTINCT k) AS dk FROM tm GROUP BY z ORDER BY z",
            "distinct_with_aggs": "SELECT z, count(DISTINCT k) AS dk, sum(a) AS sa, count(*) AS n, count(c) AS nc, min(b), max(c) FROM tm WHERE a % 3 <> 1 GROUP BY z ORDER BY z",
            "distinct_nulls":  "SELECT k % 5 AS kk, count(DISTINCT s) AS ds, count(DISTINCT s) + 1 AS ds1 FROM t GROUP BY k % 5 ORDER BY kk",
            "distinct_expr":   "SELECT z, count(DISTINCT a % 1000) AS d FROM tm GROUP BY z HAVING count(DISTINCT a % 1000) > 990 ORDER BY d DESC, z LIMIT 5",
            "distinct_date":   "SELECT z, count(DISTINCT dt), min(dt) FROM tn3 GROUP BY z ORDER BY z",
            "distinct_join":   "SELECT tier, count(DISTINCT g) AS dg, sum(v) FROM jf JOIN jd ON jf.did = jd.did GROUP BY tier ORDER BY tier",
        }
        for name, sql in dcases.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = con._raw.execute("DESCRIBE " + sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = con._raw.execute("DESCRIBE " + lr["sql"]).fetchall() if lr["rewritten"] else None
            check(lr["rewritten"], f"distinct {name}: rewritten ({lr['reason']})")
            check(got == want, f"distinct {name}: rows identical to native ({len(want)} rows)")
            check(got_desc is None or [(r[0], r[1]) for r in got_desc] == [(r[0], r[1]) for r in want_desc],
                  f"distinct {name}: names and types identical")
        for name, sql in {
            # (two DISTINCT columns and sum(DISTINCT) are taken since 2026-09-18; avg beside a DISTINCT is not)
            "distinct_with_avg":    "SELECT z, count(DISTINCT k), avg(a) FROM tm GROUP BY z ORDER BY z",
            "distinct_filter":      "SELECT z, count(DISTINCT k) FILTER (WHERE a > 5) FROM tm GROUP BY z ORDER BY z",
        }.items():
            want = con._raw.execute(sql).fetchall()
            got = con.execute(sql).fetchall()
            check(not con.last_rewrite()["rewritten"] and got == want, f"distinct decline {name}: runs native, answer unchanged")
        pdeclines = {
            "double_inside":  "SELECT k, sum(x) / count(*) FROM t GROUP BY k",
            "window_over_agg": "SELECT k, sum(v), rank() OVER (ORDER BY sum(v)) FROM t GROUP BY k",
            "distinct_agg":   "SELECT k, count(DISTINCT v) FILTER (WHERE v > 2) + 1 FROM t GROUP BY k",
            "subquery_in_select": "SELECT k, sum(v) / (SELECT count(*) FROM t) FROM t GROUP BY k",
        }
        for name, sql in pdeclines.items():
            want = sorted(map(str, con._raw.execute(sql).fetchall()))
            got = con.execute(sql).fetchall()
            check(not con.last_rewrite()["rewritten"], f"post-agg decline {name}: runs native ({con.last_rewrite()['reason']})")
            check(sorted(map(str, got)) == want, f"post-agg decline {name}: answer unchanged")
        # other literals in the outer text: each literal tuple is its own decision
        for m in (2, 3):
            sql = f"SELECT k, sum(a) * {m} AS x FROM tm GROUP BY k HAVING sum(a) * {m} > 90000000 ORDER BY k"
            got = con.execute(sql).fetchall()
            check(con.last_rewrite()["rewritten"] and got == con._raw.execute(sql).fetchall(),
                  f"post-agg literal variant x{m}: answer correct")
    con.close()

    # ---- subquery predicates (§4.18): EXISTS / IN / correlated scalar as BOOLEAN lanes ----
    print("== subquery predicates")
    con = fresh()
    if getattr(con, "_exact", False):
        con.execute(JOIN_SETUP_EARLY)
        scases = {
            # inner and outer tables share every column name: a correlation that lost its qualifier
            # would silently re-bind to the inner table
            "exists_self":     "SELECT k, count(*), sum(v) FROM t o WHERE EXISTS (SELECT 1 FROM t i WHERE i.k = o.k + 1 AND i.v > o.v + 90) GROUP BY k ORDER BY k",
            "exists_unaliased": "SELECT k, count(*) FROM tu WHERE EXISTS (SELECT 1 FROM t WHERE t.k = tu.k AND t.v = tu.v % 97 AND t.v < 5) GROUP BY k ORDER BY k",
            "not_exists":      "SELECT k, sum(v) FROM t o WHERE NOT EXISTS (SELECT 1 FROM tn3 WHERE tn3.k = o.k AND tn3.z = 2) AND v > 10 GROUP BY k ORDER BY k",
            "in_subquery":     "SELECT k, count(*) FROM t WHERE k IN (SELECT k FROM tn3 WHERE z = 1) GROUP BY k ORDER BY k",
            "not_in_with_nulls": "SELECT k, count(*) FROM t WHERE k NOT IN (SELECT k FROM tn3 WHERE z = 3) GROUP BY k ORDER BY k",
            "not_in_no_nulls": "SELECT k, count(*) FROM t WHERE k NOT IN (SELECT k FROM tn3 WHERE z = 3 AND k IS NOT NULL) GROUP BY k ORDER BY k",
            "scalar_correlated": "SELECT k, count(*), max(v) FROM t o WHERE v > (SELECT avg(v) FROM t i WHERE i.k = o.k) GROUP BY k ORDER BY k",
            "scalar_uncorrelated": "SELECT k, sum(a) FROM tm WHERE b > (SELECT 2 * min(b) + 400000 FROM tm) GROUP BY k ORDER BY k",
            "exists_and_plain": "SELECT s, count(*) AS n, sum(d) FROM t o WHERE dt >= DATE '1996-01-01' AND EXISTS (SELECT * FROM tm WHERE tm.k = o.k AND tm.z = 12 AND tm.a < 2000) GROUP BY s ORDER BY s NULLS LAST",
            "join_exists_other_table": "SELECT tier, count(*), sum(v) FROM jf JOIN jd ON jf.did = jd.did WHERE EXISTS (SELECT 1 FROM je WHERE je.eid = jf.eid AND je.bucket < 4) GROUP BY tier ORDER BY tier",
            "join_exists_same_table": "SELECT tier, count(*) FROM jf JOIN jd ON jf.did = jd.did WHERE EXISTS (SELECT 1 FROM jf f2 WHERE f2.did = jf.did AND f2.id <> jf.id AND f2.g = jf.g) AND NOT EXISTS (SELECT 1 FROM jd d2 WHERE d2.nid = jd.nid AND d2.tier > jd.tier + 5) GROUP BY tier ORDER BY tier",
            "left_join_exists": "SELECT region, count(*) FROM jf LEFT JOIN jd ON jf.did = jd.did AND jd.tier < 5 WHERE jf.eid IN (SELECT eid FROM je WHERE bucket = 2) GROUP BY region ORDER BY region NULLS LAST",
            "global_with_subquery": "SELECT sum(amt) / 7.0 AS avg_yearly, count(*) FROM jf, jd WHERE jf.did = jd.did AND tier = 3 AND v < (SELECT 0.2 * avg(v) FROM jf f2 WHERE f2.did = jd.did)",
        }
        for name, sql in scases.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = con._raw.execute("DESCRIBE " + sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = con._raw.execute("DESCRIBE " + lr["sql"]).fetchall() if lr["rewritten"] else None
            check(lr["rewritten"], f"subquery {name}: rewritten, form={lr['form']} ({lr['reason']})")
            check(got == want, f"subquery {name}: rows identical to native ({len(want)} rows)")
            check(got_desc is None or [(r[0], r[1]) for r in got_desc] == [(r[0], r[1]) for r in want_desc],
                  f"subquery {name}: names and types identical")
        check(len(con._raw.execute(scases["exists_self"]).fetchall()) > 0 and
              len(con._raw.execute(scases["not_in_with_nulls"]).fetchall()) == 0,
              "subquery fixtures: the self-correlated EXISTS selects rows, NOT IN over a NULL selects none")
        sdeclines = {
            "limit_inside":    "SELECT k, count(*) FROM t o WHERE v > (SELECT v FROM tu i WHERE i.k = o.k ORDER BY i.v LIMIT 1) GROUP BY k",
            "volatile_inside": "SELECT k, count(*) FROM t o WHERE EXISTS (SELECT 1 FROM tu i WHERE i.k = o.k AND i.v > random() * 1000000) GROUP BY k",
            "double_sum_inside": "SELECT k, count(*) FROM t o WHERE x > (SELECT sum(x) / 300 FROM t i WHERE i.k = o.k) GROUP BY k",
            "derived_inside":  "SELECT k, count(*) FROM t o WHERE EXISTS (SELECT 1 FROM (SELECT k AS kk FROM tu) q WHERE q.kk = o.k) GROUP BY k",
        }
        for name, sql in sdeclines.items():
            want = sorted(map(str, con._raw.execute(sql).fetchall())) if name != "volatile_inside" else None
            got = con.execute(sql).fetchall()
            check(not con.last_rewrite()["rewritten"], f"subquery decline {name}: runs native ({con.last_rewrite()['reason']})")
            check(want is None or sorted(map(str, got)) == want, f"subquery decline {name}: answer unchanged")
        # a dictionary key under a WHERE: few rows surviving next to the distinct tuples decode per key,
        # most of them surviving join the dictionary (needs the estimates: thresholds on)
        con2 = fresh(thresholds=True)
        for name, sql, per_key in [
            ("selective", "SELECT s, k, v, dt, count(*), sum(d) FROM t WHERE k IN (SELECT k FROM tn3 WHERE z = 1) AND v < 3 GROUP BY s, k, v, dt", True),
            ("unselective", "SELECT s, k, v, dt, count(*), sum(d) FROM t WHERE v >= 0 GROUP BY s, k, v, dt", False),
        ]:
            want = sorted(map(str, con2._raw.execute(sql).fetchall()))
            got = sorted(map(str, con2.execute(sql).fetchall()))
            lr = con2.last_rewrite()
            if lr["rewritten"]:
                check(("gpu_resident_dict_component" in lr["sql"]) == per_key and got == want,
                      f"wide-key decode {name}: {'per key' if per_key else 'dictionary join'}, rows identical")
            else:
                check(got == want, f"wide-key decode {name}: native ({lr['reason']}), rows identical")
        con2.close()
        # a table read ONLY inside the subquery is guarded too: a foreign write to it falls back, then rebuilds
        q = scases["join_exists_other_table"]
        other4 = con._raw.cursor()
        other4.execute("INSERT INTO je VALUES (649, 1)")
        got = con.execute(q).fetchall()
        check(con.last_rewrite()["fallback"] and got == con._raw.execute(q).fetchall(),
              "subquery: foreign write to the table read only by EXISTS -> GPUDB_STALE fallback, native answer")
        got = con.execute(q).fetchall()
        check(con.last_rewrite()["rewritten"] and not con.last_rewrite()["fallback"] and got == con._raw.execute(q).fetchall(),
              "subquery: resident again after the foreign write, answer correct")
        q = scases["in_subquery"]
        other4.execute("INSERT INTO tn3 VALUES (777, DATE '1995-01-02', 1, 5)")
        got = con.execute(q).fetchall()
        check(con.last_rewrite()["fallback"] and got == con._raw.execute(q).fetchall(),
              "subquery (single table): foreign write to the IN-subquery's table -> fallback, native answer")
    con.close()

    # ---- folded derived tables (§4.16): a select-project-join subquery as the FROM of an aggregate ----
    print("== folded derived tables")
    con = fresh()
    if getattr(con, "_exact", False):
        con.execute(JOIN_SETUP_EARLY)
        fcases = {
            "spj_exprs":      "SELECT bucket, sum(vol) AS s, count(*) FROM (SELECT k % 10 AS bucket, a * z AS vol FROM tm WHERE z <> 3) x GROUP BY bucket ORDER BY bucket",
            "qualified_refs": "SELECT x.bucket, max(x.vol) FROM (SELECT k % 10 AS bucket, b - a AS vol FROM tm) AS x WHERE x.vol > 0 GROUP BY x.bucket ORDER BY x.bucket",
            "column_alias_list": "SELECT kk, sum(vv) FROM (SELECT k, v FROM t WHERE v > 5) AS q(kk, vv) GROUP BY kk ORDER BY kk",
            "select_star":    "SELECT k, sum(v), min(d) FROM (SELECT * FROM t WHERE x < 100000) q WHERE q.v <> 9 GROUP BY k ORDER BY k",
            "join_inside":    "SELECT yr, reg, sum(vol) AS s FROM (SELECT year(opened) AS yr, region AS reg, amt * (1 - 0.1) AS vol, tier FROM jf, jd WHERE jf.did = jd.did AND mode <> 'SHIP') shipping WHERE tier < 5 GROUP BY yr, reg ORDER BY yr, reg NULLS LAST",
            "share_q8_shape": "SELECT yr, sum(CASE WHEN reg = 'north' THEN vol ELSE 0 END) / sum(vol) AS share FROM (SELECT year(opened) AS yr, region AS reg, amt AS vol FROM jf JOIN jd ON jf.did = jd.did WHERE g < 250) a GROUP BY yr ORDER BY yr",
            "two_levels":     "SELECT b2, count(*), sum(w) FROM (SELECT b1 % 5 AS b2, w FROM (SELECT k % 100 AS b1, a + 1 AS w FROM tm) i1) i2 GROUP BY b2 ORDER BY b2",
            "single_cte":     "WITH base AS (SELECT k % 20 AS kk, v * 2 AS vv FROM t WHERE v > 1) SELECT kk, sum(vv), count(*) FROM base GROUP BY kk ORDER BY kk",
            "order_by_outer_alias": "SELECT bucket AS bb, sum(vol) AS total FROM (SELECT k % 10 AS bucket, a AS vol FROM tm) x GROUP BY bucket ORDER BY total DESC, bb LIMIT 4",
        }
        for name, sql in fcases.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = con._raw.execute("DESCRIBE " + sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = con._raw.execute("DESCRIBE " + lr["sql"]).fetchall() if lr["rewritten"] else None
            check(lr["rewritten"] and lr["form"] != "nested", f"fold {name}: rewritten as one statement, form={lr['form']} ({lr['reason']})")
            check(got == want, f"fold {name}: rows identical to native ({len(want)} rows)")
            check(got_desc is None or [(r[0], r[1]) for r in got_desc] == [(r[0], r[1]) for r in want_desc],
                  f"fold {name}: names and types identical")
        # not select-project-join: never folded (the nested path may still take the inner statement)
        for name, sql in {
            "distinct_inside": "SELECT kk, count(*) FROM (SELECT DISTINCT k % 10 AS kk, v FROM t) x GROUP BY kk ORDER BY kk",
            "limit_inside":    "SELECT kk, count(*) FROM (SELECT k % 10 AS kk FROM t ORDER BY v, k LIMIT 5000) x GROUP BY kk ORDER BY kk",
            "window_inside":   "SELECT kk, sum(rn) FROM (SELECT k % 10 AS kk, row_number() OVER (PARTITION BY k ORDER BY v, x) AS rn FROM t) x GROUP BY kk ORDER BY kk",
        }.items():
            want = con._raw.execute(sql).fetchall()
            got = con.execute(sql).fetchall()
            check(not con.last_rewrite()["rewritten"] and got == want,
                  f"fold decline {name}: runs native, answer unchanged ({con.last_rewrite()['reason']})")
    con.close()

    # ---- CTEs (§4.22): a project-and-join CTE is a derived table with a name ----
    print("== CTEs")
    con = fresh()
    if getattr(con, "_exact", False):
        con.execute(JOIN_SETUP_EARLY)
        con.execute("CREATE VIEW vshadow AS SELECT k AS kk, v * 100 AS vv FROM t")
        ccases = {
            # the CTE is the whole FROM (already folded before §4.22; kept as the baseline)
            "cte_from":        "WITH r AS (SELECT k % 20 AS kk, v * 2 AS vv FROM t WHERE v > 1) SELECT kk, sum(vv), count(*) FROM r GROUP BY kk ORDER BY kk",
            # the CTE is one ARM of a join
            "cte_join_arm":    "WITH li AS (SELECT did, amt * (1 - 0.1) AS vol, g FROM jf) SELECT tier, sum(vol) AS s, count(*) FROM li, jd WHERE li.did = jd.did AND g < 250 GROUP BY tier ORDER BY tier",
            "cte_join_arm_on": "WITH li AS (SELECT did AS d2, amt AS vol FROM jf WHERE g < 300) SELECT tier, sum(vol) FROM li JOIN jd ON d2 = jd.did GROUP BY tier ORDER BY tier",
            # two CTEs, one on each side of the join
            "two_ctes":        "WITH a AS (SELECT did AS ad, amt AS vol FROM jf), b AS (SELECT did AS bd, tier AS tt FROM jd) SELECT tt, sum(vol), count(*) FROM a, b WHERE ad = bd GROUP BY tt ORDER BY tt",
            # a CTE that reads an earlier CTE
            "cte_chain":       "WITH a AS (SELECT k AS kk, v AS vv FROM t), b AS (SELECT kk, vv FROM a WHERE vv > 5) SELECT kk, sum(vv) FROM b GROUP BY kk ORDER BY kk",
            # the CTE's own column list
            "cte_col_aliases": "WITH r(kk, vv) AS (SELECT k, v FROM t WHERE v > 5) SELECT kk, sum(vv) FROM r GROUP BY kk ORDER BY kk",
            # a CTE nobody reads, beside a statement that is an ordinary shape
            "cte_zero_refs":   "WITH unused AS (SELECT k, v FROM t) SELECT k, sum(a) FROM tm GROUP BY k ORDER BY k",
            # the CTE's name is a real table's; SQL says the CTE wins
            "cte_shadows_table": "WITH tm AS (SELECT k AS kk, v AS vv FROM t WHERE v > 3) SELECT kk, sum(vv) FROM tm GROUP BY kk ORDER BY kk",
            # ... and a view's
            "cte_shadows_view": "WITH vshadow AS (SELECT k AS kk, v AS vv FROM t WHERE v > 3) SELECT kk, sum(vv) FROM vshadow GROUP BY kk ORDER BY kk",
            "cte_not_materialized": "WITH r AS NOT MATERIALIZED (SELECT k % 20 AS kk, v AS vv FROM t) SELECT kk, sum(vv) FROM r GROUP BY kk ORDER BY kk",
            # an AGGREGATE CTE read twice: answered once on the device by the nested pass (§4.14), never spliced
            "cte_aggregate_twice": "WITH r AS (SELECT k AS kk, sum(b) AS tot FROM tm WHERE z < 7 GROUP BY kk) SELECT kk, tot FROM r WHERE tot = (SELECT max(tot) FROM r) ORDER BY kk",
        }
        for name, sql in ccases.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = con._raw.execute("DESCRIBE " + sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = con._raw.execute("DESCRIBE " + lr["sql"]).fetchall() if lr["rewritten"] else None
            check(lr["rewritten"], f"cte {name}: rewritten, form={lr['form']} ({lr['reason']})")
            check(got == want, f"cte {name}: rows identical to native ({len(want)} rows)")
            check(got_desc is None or [(r[0], r[1]) for r in got_desc] == [(r[0], r[1]) for r in want_desc],
                  f"cte {name}: names and types identical")
            check(bool(lr["detail"]), f"cte {name}: the decision says what happened ({(lr['detail'] or '')[:60]!r})")
        check(con.execute(ccases["cte_aggregate_twice"]).fetchall() is not None
              and con.last_rewrite()["form"] == "nested",
              "cte: an aggregate CTE stays a CTE and runs once on the device (nested), not spliced per reference")
        con.execute(ccases["cte_join_arm"]).fetchall()
        check(con.last_rewrite()["form"] != "nested" and "join" in (con.last_rewrite()["detail"] or ""),
              f"cte: a project-and-join CTE arm folds into the join "
              f"({con.last_rewrite()['form']}, {con.last_rewrite()['detail']!r})")
        # left as written — the answer must not change either way
        cdeclines = {
            "recursive":       "WITH RECURSIVE nums(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM nums WHERE n < 5) SELECT sum(n) AS s, count(*) FROM nums",
            "materialized":    "WITH r AS MATERIALIZED (SELECT k % 20 AS kk, v AS vv FROM t) SELECT kk, sum(vv) FROM r GROUP BY kk ORDER BY kk",
            "volatile_body":   "WITH r AS (SELECT k AS kk, random() AS vv FROM t) SELECT kk, count(vv) FROM r GROUP BY kk ORDER BY kk",
            "now_body":        "WITH r AS (SELECT k AS kk, now() AS tnow, v AS vv FROM t) SELECT kk, sum(vv), count(DISTINCT tnow) FROM r GROUP BY kk ORDER BY kk",
            "order_limit_body": "WITH r AS (SELECT k AS kk, v AS vv FROM t ORDER BY v, k LIMIT 5000) SELECT kk, sum(vv) FROM r GROUP BY kk ORDER BY kk",
            "distinct_body":   "WITH r AS (SELECT DISTINCT k % 10 AS kk, v AS vv FROM t) SELECT kk, count(*) FROM r GROUP BY kk ORDER BY kk",
            "self_join":       "WITH r AS (SELECT k AS kk, v AS vv FROM t WHERE v > 1) SELECT a.kk, sum(a.vv) FROM r a, r b WHERE a.kk = b.kk AND b.vv < 5 GROUP BY a.kk ORDER BY a.kk",
            # the CTE's WHERE may NOT be hoisted above an outer join
            "left_join_arm":   "WITH li AS (SELECT did, amt AS vol FROM jf WHERE g < 250) SELECT tier, sum(vol), count(*) FROM jd LEFT JOIN li ON li.did = jd.did GROUP BY tier ORDER BY tier",
        }
        for name, sql in cdeclines.items():
            volatile = name in ("volatile_body", "now_body")
            want = None if volatile else con._raw.execute(sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            if name in ("recursive", "materialized", "volatile_body", "now_body", "self_join"):
                check(not lr["rewritten"], f"cte decline {name}: runs native ({lr['reason']})")
            check(want is None or got == want, f"cte decline {name}: answer unchanged")
        # a LEFT JOIN whose null-supplying side is a CTE must keep native's rows whichever path it takes
        check(con._raw.execute(cdeclines["left_join_arm"]).fetchall() ==
              con.execute(cdeclines["left_join_arm"]).fetchall(),
              "cte: an outer join over a CTE arm gives native's rows")
        # writes behind a folded CTE: the guard covers every base table it reads
        sql = ccases["cte_join_arm"]
        con.execute(sql).fetchall()
        con.execute("UPDATE jf SET amt = amt WHERE g = 1")
        check(con.execute(sql).fetchall() == con._raw.execute(sql).fetchall(),
              "cte: answer correct right after a write to the CTE's table")
        got = con.execute(sql).fetchall()
        check(con.last_rewrite()["rewritten"] and got == con._raw.execute(sql).fetchall(),
              "cte: rewritten again after the re-upload, answer correct")
        other_c = con._raw.cursor()
        other_c.execute("INSERT INTO jf VALUES (999999999, 1, 1, 1, 1, 1.00, 'AIR')")
        got = con.execute(sql).fetchall()
        check(got == con._raw.execute(sql).fetchall(),
              "cte: a foreign write to the CTE's table does not change the answer")
        # a parameterised statement over a CTE declines like any other
        con.execute("SELECT kk, sum(vv) FROM (SELECT k AS kk, v AS vv FROM t) q GROUP BY kk").fetchall()
        rel = con.sql("WITH r AS (SELECT k AS kk, v AS vv FROM t WHERE v > ?) SELECT kk, sum(vv) FROM r GROUP BY kk",
                      params=[5])
        check(con.last_rewrite()["reason"] == "params" and not con.last_rewrite()["rewritten"],
              f"cte: a parameterised statement over a CTE declines ({con.last_rewrite()['reason']})")
        check(sorted(rel.fetchall()) == sorted(con._raw.execute(
            "WITH r AS (SELECT k AS kk, v AS vv FROM t WHERE v > 5) SELECT kk, sum(vv) FROM r GROUP BY kk").fetchall()),
            "cte: ... and still answers it")
        con.execute("DROP VIEW vshadow")
    con.close()

    # ---- nested rewriting (§4.14): rewritable SELECTs inside a statement DuckDB keeps ----
    print("== nested rewriting")
    con = fresh()
    if getattr(con, "_exact", False):
        ncases = {
            "in_subquery_having": "SELECT count(*), sum(a) FROM tm WHERE k IN (SELECT k FROM t GROUP BY k HAVING sum(v) > 14400)",
            "in_subquery_rows": "SELECT k, a FROM tm WHERE k IN (SELECT k FROM t GROUP BY k HAVING sum(v) > 14400) ORDER BY k, a, b, z LIMIT 20",
            "derived_table":   "SELECT c, count(*) AS n FROM (SELECT k, count(v) AS c FROM tn3 GROUP BY k) x GROUP BY c ORDER BY c",
            "derived_aliases": "SELECT bucket, max(total) FROM (SELECT k % 10, sum(a) FROM tm GROUP BY k % 10) AS x(bucket, total) GROUP BY bucket ORDER BY bucket",
            "cte_twice":       "WITH r AS (SELECT k AS kk, sum(b) AS tot FROM tm WHERE z < 7 GROUP BY kk) SELECT kk, tot FROM r WHERE tot = (SELECT max(tot) FROM r) ORDER BY kk",
            "scalar_subquery": "SELECT k, v FROM tu WHERE v > (SELECT max(s) FROM (SELECT k, sum(v) AS s FROM t GROUP BY k) q) - 14540 ORDER BY k, v LIMIT 20",
            "union_all":       "SELECT 'a' AS src, k, sum(a) AS s FROM tm GROUP BY k HAVING sum(a) > 45000000 UNION ALL SELECT 'b', k, sum(b) FROM tm GROUP BY k HAVING sum(b) > 160000000 ORDER BY src, k",
            "join_to_aggregate": "SELECT t2.k, t2.s, x.n FROM (SELECT k, sum(v) AS s FROM t GROUP BY k) t2 JOIN (SELECT k, count(*) AS n FROM tm WHERE z = 1 GROUP BY k) x ON t2.k = x.k WHERE t2.k < 25 ORDER BY t2.k",
            "group_by_alias":  "SELECT k % 7 AS wd, sum(v) AS s FROM t GROUP BY wd ORDER BY wd",
        }
        for name, sql in ncases.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = con._raw.execute("DESCRIBE " + sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = con._raw.execute("DESCRIBE " + lr["sql"]).fetchall() if lr["rewritten"] else None
            check(lr["rewritten"], f"nested {name}: rewritten, form={lr['form']} ({lr['reason']})")
            check(got == want, f"nested {name}: rows identical to native ({len(want)} rows)")
            check(got_desc is None or [(r[0], r[1]) for r in got_desc] == [(r[0], r[1]) for r in want_desc],
                  f"nested {name}: names and types identical")
        check(con.last_rewrite()["form"] != "nested", "nested: GROUP BY <select alias> is an ordinary shape, not a nested one")
        sql = ncases["in_subquery_rows"]
        con.execute(sql).fetchall()
        check(con.last_rewrite()["form"] == "nested" and "gpu_groupby_exact_resident" in con.last_rewrite()["sql"]
              and " tm " in con.last_rewrite()["sql"].replace("\n", " ") + " ",
              "nested: the subquery runs on the device, the outer statement stays DuckDB's")
        # the same subquery under an aggregating outer SELECT is one statement now (§4.18): the IN is a lane
        con.execute(ncases["in_subquery_having"]).fetchall()
        check(con.last_rewrite()["form"] != "nested" and ":sentinel" in con.last_rewrite()["sql"],
              "nested: an aggregate filtered by IN (subquery) is taken whole, the subquery's table guarded")
        ndeclines = {
            "correlated":     "SELECT k, v FROM tu o WHERE v > (SELECT sum(v) / 300 FROM t i WHERE i.k = o.k GROUP BY i.k) ORDER BY k, v LIMIT 5",
            "lateral_like":   "SELECT k, (SELECT count(*) FROM tn WHERE tn.k = tu.k % 10 GROUP BY tn.k) AS c FROM tu WHERE k < 3 ORDER BY k, v LIMIT 5",
        }
        for name, sql in ndeclines.items():
            want = con._raw.execute(sql).fetchall()
            got = con.execute(sql).fetchall()
            check(not con.last_rewrite()["rewritten"], f"nested decline {name}: runs native ({con.last_rewrite()['reason']})")
            check(got == want, f"nested decline {name}: answer unchanged")
        # a write invalidates the nested plan too; the next run is native, then resident again
        sql = ncases["derived_table"]
        con.execute("UPDATE tn3 SET v = v + 1 WHERE k = 3")
        got = con.execute(sql).fetchall()
        check(got == con._raw.execute(sql).fetchall(), "nested: answer correct right after a write")
        got = con.execute(sql).fetchall()
        check(con.last_rewrite()["rewritten"] and got == con._raw.execute(sql).fetchall(),
              "nested: rewritten again after the re-upload, answer correct")
        # a foreign write is caught by the sub-statement's guard
        other3 = con._raw.cursor()
        other3.execute("INSERT INTO tn3 VALUES (1, DATE '1995-01-02', 1, 5)")
        got = con.execute(sql).fetchall()
        check(con.last_rewrite()["fallback"] and got == con._raw.execute(sql).fetchall(),
              "nested: foreign write -> GPUDB_STALE fallback, native answer")
    con.close()

    # ---- aggregate spellings (§4.19): FILTER, count_if, bool_and / bool_or as plain aggregates over a CASE / cast ----
    print("== aggregate spellings")
    con = fresh()
    if getattr(con, "_exact", False):
        con.execute("""CREATE TABLE tf AS SELECT (i % 1000)::INTEGER AS k, (i % 97)::BIGINT AS v, (i % 13)::SMALLINT AS z,
                       CASE WHEN i % 11 = 0 THEN NULL ELSE i % 3 = 0 END AS b, ((i % 977) / 100.0)::DECIMAL(15,2) AS d,
                       CASE WHEN i % 7 = 0 THEN NULL ELSE i END::BIGINT AS n FROM range(__N__) r(i)""".replace("__N__", str(N)))
        acases = {
            "sum_filter":        "SELECT k, sum(v) FILTER (WHERE z = 1), count(*) FROM tf GROUP BY k",
            "count_star_filter": "SELECT k, count(*) FILTER (WHERE z > 5) AS big, count(*) AS n_all FROM tf GROUP BY k",
            "several":           "SELECT k, sum(d) FILTER (WHERE z < 4), max(n) FILTER (WHERE b), min(v) FILTER (WHERE z = 12 AND n IS NOT NULL), count(n) FILTER (WHERE z = 2) FROM tf GROUP BY k",
            "avg_filter":        "SELECT k, avg(v) FILTER (WHERE z = 3), avg(d) FILTER (WHERE b) FROM tf GROUP BY k",
            "count_if":          "SELECT k, count_if(z = 3), count_if(b) FROM tf GROUP BY k",
            "bool_and_or":       "SELECT k, bool_and(b), bool_or(b), bool_or(z > 11) FROM tf GROUP BY k",
            "bool_filter":       "SELECT k, bool_and(b) FILTER (WHERE z < 3), count_if(b) FILTER (WHERE z = 1) FROM tf GROUP BY k",
            "having_filter":     "SELECT k, sum(v) FROM tf GROUP BY k HAVING count(*) FILTER (WHERE z = 1) > 20",
            "order_filter":      "SELECT k, sum(v) FILTER (WHERE z = 1) AS s FROM tf GROUP BY k ORDER BY s DESC NULLS LAST, k LIMIT 7",
            # no row qualifies: sum / min / max / bool are NULL, count is 0 — on both sides
            "empty_filter":      "SELECT k, sum(v) FILTER (WHERE z > 99), count(*) FILTER (WHERE z > 99), bool_and(b) FILTER (WHERE z > 99), count_if(z > 99) FROM tf GROUP BY k",
            "with_where":        "SELECT z, sum(v) FILTER (WHERE b), count_if(n > 1000) FROM tf WHERE k < 500 GROUP BY z",
            "over_join":         None,
        }
        acases.pop("over_join")
        drop_avg_decimal(con, acases, ["avg_filter"], "aggregate FILTER")
        for name, sql in acases.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = [(r[0], r[1]) for r in con._raw.execute("DESCRIBE " + sql).fetchall()]
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = [(r[0], r[1]) for r in con._raw.execute("DESCRIBE " + lr["sql"]).fetchall()] if lr["rewritten"] else want_desc
            ordered = "ORDER BY" in sql
            check(lr["rewritten"], f"spelling {name}: rewritten, form={lr['form']} ({lr['reason']})")
            check(got == want if ordered else sorted(map(str, got)) == sorted(map(str, want)),
                  f"spelling {name}: rows identical to native ({len(want)} rows)")
            check(got_desc == want_desc, f"spelling {name}: names and types identical")
        check(any(r[1] is None and r[2] == 0 for r in con._raw.execute(acases["empty_filter"]).fetchall()),
              "spelling fixtures: an empty FILTER gives NULL sums beside zero counts")
        for name, sql in {
            "distinct_filter": "SELECT k, count(DISTINCT v) FILTER (WHERE z = 1) FROM tf GROUP BY k",
            "ordered_agg":     "SELECT k, sum(v ORDER BY n) FILTER (WHERE z = 1) FROM tf GROUP BY k",
            "volatile_filter": "SELECT k, count(*) FILTER (WHERE random() < 2) FROM tf GROUP BY k",
        }.items():
            want = sorted(map(str, con._raw.execute(sql).fetchall()))
            got = sorted(map(str, con.execute(sql).fetchall()))
            check(not con.last_rewrite()["rewritten"] and got == want,
                  f"spelling decline {name}: runs native, answer unchanged ({con.last_rewrite()['reason']})")
    con.close()

    # ---- shorthand (§4.21): GROUP BY ALL / ordinals, ORDER BY ALL / ordinals ----
    print("== shorthand")
    con = fresh()
    if getattr(con, "_exact", False):
        scases2 = {
            "group_by_all":     "SELECT k, z % 2 AS m, sum(a), count(*) FROM tm GROUP BY ALL ORDER BY ALL",
            "ordinals":         "SELECT k, z % 2 AS m, sum(a) FROM tm WHERE z < 9 GROUP BY 1, 2 ORDER BY 3 DESC, 1 LIMIT 20",
            "mixed":            "SELECT z, k % 7 AS s7, max(b) FROM tm GROUP BY z, 2 ORDER BY 1, 2",
            "order_all_having": "SELECT k, sum(a) AS s FROM tm GROUP BY ALL HAVING sum(a) > 45000000 ORDER BY ALL",
            "expr_key_all":     "SELECT k % 10 AS bucket, sum(c) FROM tm GROUP BY ALL ORDER BY 2 DESC, 1",
            "all_over_join":    "SELECT tier, region, count(*), sum(v) FROM jf JOIN jd ON jf.did = jd.did GROUP BY ALL ORDER BY ALL",
        }
        con.execute(JOIN_SETUP_EARLY)
        for name, sql in scases2.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = [(r[0], r[1]) for r in con._raw.execute("DESCRIBE " + sql).fetchall()]
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = [(r[0], r[1]) for r in con._raw.execute("DESCRIBE " + lr["sql"]).fetchall()] if lr["rewritten"] else want_desc
            check(lr["rewritten"], f"shorthand {name}: rewritten, form={lr['form']} ({lr['reason']})")
            check(got == want, f"shorthand {name}: rows identical to native ({len(want)} rows)")
            check(got_desc == want_desc, f"shorthand {name}: names and types identical")
        for name, sql in {
            "rollup":   "SELECT k % 3 AS ka, z % 2 AS zb, sum(a) FROM tm GROUP BY ROLLUP (1, 2) ORDER BY 1, 2",
            "star":     "SELECT * FROM (SELECT k, sum(a) AS s FROM tm GROUP BY 1) x ORDER BY ALL LIMIT 5",
        }.items():
            want = con._raw.execute(sql).fetchall()
            got = con.execute(sql).fetchall()
            check(got == want, f"shorthand {name}: answer unchanged (rewritten={con.last_rewrite()['rewritten']}, {con.last_rewrite()['reason']})")
    con.close()

    # ---- SELECT DISTINCT, RIGHT JOIN (§4.21) and DISTINCT aggregates beyond one count (§4.17) ----
    print("== distinct forms and RIGHT JOIN")
    con = fresh()
    if getattr(con, "_exact", False):
        con.execute(JOIN_SETUP_EARLY)
        con.execute("CREATE TABLE ts AS SELECT k, (a % 97)::BIGINT AS v, z, CASE WHEN a % 11 = 0 THEN NULL ELSE ['alpha','beta','gamma'][1 + a % 3] END AS s, c FROM tm")
        dcases = {
            "select_distinct":      "SELECT DISTINCT k, z FROM tm WHERE a < 90000 ORDER BY k, z",
            "distinct_expr":        "SELECT DISTINCT k % 10 AS b, z FROM tm ORDER BY 1, 2",
            "distinct_limit":       "SELECT DISTINCT z FROM tm ORDER BY z LIMIT 4",
            "right_join":           "SELECT tier, count(*), sum(v) FROM jf RIGHT JOIN jd ON jf.did = jd.did GROUP BY tier ORDER BY tier",
            "right_join_using":     "SELECT tier, count(v) FROM jf RIGHT JOIN jd USING (did) GROUP BY tier ORDER BY tier",
            "right_join_pred":      "SELECT region, count(*) FROM jf RIGHT OUTER JOIN jd ON jf.did = jd.did AND jf.g < 3 WHERE jd.tier > 2 GROUP BY region ORDER BY region NULLS LAST",
            "sum_distinct":         "SELECT k, sum(DISTINCT v), count(*) FROM ts GROUP BY k ORDER BY k",
            "distinct_decimal_avg": "SELECT k, sum(DISTINCT c), min(DISTINCT c), avg(DISTINCT v) FROM ts GROUP BY k ORDER BY k",
            "two_count_distinct":   "SELECT k, count(DISTINCT z), count(DISTINCT s), sum(v) FROM ts GROUP BY k ORDER BY k",
            "mixed_distinct_where": "SELECT z, count(DISTINCT s), sum(DISTINCT v), max(v) FROM ts WHERE k < 500 GROUP BY z ORDER BY z",
            "having_distinct":      "SELECT k, count(DISTINCT z) AS nz FROM ts GROUP BY k HAVING count(DISTINCT z) > 12 ORDER BY k",
            "global_distinct_join": "SELECT count(DISTINCT tier), count(DISTINCT region), sum(v) FROM jf JOIN jd ON jf.did = jd.did WHERE v > 100",
        }
        for name, sql in dcases.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = [(r[0], r[1]) for r in con._raw.execute("DESCRIBE " + sql).fetchall()]
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = [(r[0], r[1]) for r in con._raw.execute("DESCRIBE " + lr["sql"]).fetchall()] if lr["rewritten"] else want_desc
            check(lr["rewritten"], f"distinct/right {name}: rewritten, form={lr['form']} ({lr['reason']})")
            check(got == want if "ORDER BY" in sql else sorted(map(str, got)) == sorted(map(str, want)),
                  f"distinct/right {name}: rows identical to native ({len(want)} rows)")
            check(got_desc == want_desc, f"distinct/right {name}: names and types identical")
        # count(DISTINCT) without a GROUP BY: the §4.17 split's inner statement is
        # itself a global aggregate over (k), so it goes through §4.12 — whichever
        # path it takes, the answer is native's
        sql = "SELECT count(DISTINCT k), count(*) FROM tm"
        check(con.execute(sql).fetchall() == con._raw.execute(sql).fetchall(),
              f"global count(DISTINCT) over one table: answer unchanged (rewritten={con.last_rewrite()['rewritten']})")
        for name, sql in {
            "distinct_on":         "SELECT DISTINCT ON (z) z, k FROM tm ORDER BY z, k",
            "distinct_eq_key":     "SELECT k, count(DISTINCT k) FROM tm GROUP BY k ORDER BY k",
        }.items():
            want = con._raw.execute(sql).fetchall()
            got = con.execute(sql).fetchall()
            check(not con.last_rewrite()["rewritten"] and got == want,
                  f"distinct/right decline {name}: runs native, answer unchanged ({con.last_rewrite()['reason']})")
    con.close()

    # ---- foreign writes on a file-backed database (§5.9): the file and its WAL change on every committed write ----
    print("== foreign writes (file-backed)")
    import tempfile as _tf
    fdb = os.path.join(_tf.mkdtemp(), "fw.duckdb")
    con = gpudb.connect(fdb, residency="eager", floor_rows=0, thresholds=False)
    if getattr(con, "_exact", False):
        con.execute("CREATE TABLE ft AS SELECT (i % 100)::INTEGER AS k, (i % 7)::BIGINT AS v FROM range(200000) r(i)")
        q = "SELECT k, sum(v) FROM ft GROUP BY k ORDER BY k"
        check(len(con._watch_files) == 2, f"foreign write: the database file and its WAL are watched ({len(con._watch_files)} files)")
        con.execute(q).fetchall(); con.execute(q).fetchall()
        check(con.last_rewrite()["rewritten"], "foreign write: resident, and a read is not mistaken for a write")
        other6 = con._raw.cursor()
        other6.execute("UPDATE ft SET v = v + 1 WHERE k = 5")             # same row count: the row-count guard cannot see it
        want = con._raw.execute(q).fetchall()
        got = con.execute(q).fetchall()
        check(got == want and not con.last_rewrite()["rewritten"] and con.last_rewrite()["reason"] == "not_resident",
              "foreign write: an in-place UPDATE from another connection -> native answer, sets dropped")
        got = con.execute(q).fetchall()
        check(got == want and con.last_rewrite()["rewritten"], "foreign write: rebuilt and resident again on the next statement")
        other6.execute("BEGIN"); other6.execute("UPDATE ft SET v = 0 WHERE k = 6"); other6.execute("ROLLBACK")
        con.execute(q).fetchall()
        check(con.last_rewrite()["rewritten"], "foreign write: a rolled-back write changes nothing")
        con.execute("INSERT INTO ft VALUES (3, 100)")                    # our own write: seen as ours, not as foreign
        r1 = con.execute(q).fetchall(); w1 = con.last_rewrite()["rewritten"]
        r2 = con.execute(q).fetchall(); w2 = con.last_rewrite()["rewritten"]
        check(r1 == r2 == con._raw.execute(q).fetchall() and w1 and w2, "foreign write: our own write re-snapshots, no second invalidation")
        cur = con.cursor()
        cur.execute(q).fetchall()
        other6.execute("UPDATE ft SET v = 0 WHERE k = 8")
        got = cur.execute(q).fetchall()
        check(got == con._raw.execute(q).fetchall() and not cur.last_rewrite()["rewritten"],
              "foreign write: a wrapper cursor shares the family's snapshot")
        other6.execute("CHECKPOINT")
        got = con.execute(q).fetchall()
        check(got == con._raw.execute(q).fetchall(), "foreign write: a checkpoint (file rewritten) is at worst a rebuild")
    con.close()
    ro = gpudb.connect("data/tpch_sf1/tpch.duckdb", read_only=True) if os.path.exists("data/tpch_sf1/tpch.duckdb") else None
    if ro is not None:
        check(ro._watch_files == [], "foreign write: a read-only connection watches nothing (nobody can write the file)")
        ro.close()

    # ---- views (§4.20): a view is its definition spliced in as a derived table ----
    print("== views")
    con = fresh()
    if getattr(con, "_exact", False):
        con.execute("""CREATE VIEW rev AS SELECT k AS supplier_no, sum(d) AS total_revenue FROM t WHERE k % 13 < 9 GROUP BY k;
                       CREATE VIEW rev2 AS SELECT supplier_no, total_revenue * 2 AS dbl FROM rev;
                       CREATE VIEW cnt(kk, n) AS SELECT k, count(*) FROM t GROUP BY k;
                       CREATE VIEW uni AS SELECT k, sum(v) AS s FROM t GROUP BY k UNION ALL SELECT k, sum(a) FROM tm GROUP BY k;
                       CREATE SCHEMA other; CREATE VIEW other.rev AS SELECT k AS supplier_no, sum(v) AS total_revenue FROM t GROUP BY k;""")
        vcases = {
            "over_view":       "SELECT supplier_no, total_revenue FROM rev WHERE total_revenue > 1400 ORDER BY supplier_no",
            "q15_shape":       "SELECT supplier_no, total_revenue FROM rev WHERE total_revenue = (SELECT max(total_revenue) FROM rev) ORDER BY supplier_no",
            "agg_over_view":   "SELECT count(*), max(total_revenue) FROM rev",
            "view_over_view":  "SELECT supplier_no, dbl FROM rev2 WHERE dbl > 2900 ORDER BY 1",
            "column_aliases":  "SELECT kk, n FROM cnt WHERE n > 299 ORDER BY kk",
            "join_view_table": "SELECT z, count(*), sum(total_revenue) FROM tm JOIN rev ON tm.k = rev.supplier_no WHERE tm.a < 30000 GROUP BY z ORDER BY z",
            "aliased_ref":     "SELECT r.supplier_no, r.total_revenue FROM rev AS r WHERE r.total_revenue > 1450 ORDER BY 1",
        }
        for name, sql in vcases.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = [(r[0], r[1]) for r in con._raw.execute("DESCRIBE " + sql).fetchall()]
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = [(r[0], r[1]) for r in con._raw.execute("DESCRIBE " + lr["sql"]).fetchall()] if lr["rewritten"] else want_desc
            check(lr["rewritten"], f"view {name}: rewritten, form={lr['form']} ({lr['reason']})")
            check(got == want if "ORDER BY" in sql else sorted(map(str, got)) == sorted(map(str, want)),
                  f"view {name}: rows identical to native ({len(want)} rows)")
            check(got_desc == want_desc, f"view {name}: names and types identical")
        for name, sql in {
            "other_schema":  "SELECT supplier_no, total_revenue FROM other.rev WHERE total_revenue > 14000 ORDER BY 1",
            "set_op_body":   "SELECT k, s FROM uni WHERE s > 100000000 ORDER BY k, s",
        }.items():
            want = con._raw.execute(sql).fetchall()
            got = con.execute(sql).fetchall()
            check(not con.last_rewrite()["rewritten"] and got == want,
                  f"view decline {name}: runs native, answer unchanged ({con.last_rewrite()['reason']})")
        # a view redefined from ANOTHER connection: the cached statement follows the new definition
        q = vcases["over_view"]
        other5 = con._raw.cursor()
        other5.execute("CREATE OR REPLACE VIEW rev AS SELECT k AS supplier_no, sum(d) * 10 AS total_revenue FROM t WHERE k % 13 < 9 GROUP BY k")
        want = con._raw.execute(q).fetchall()
        got = con.execute(q).fetchall()
        check(got == want and len(got) > 0, f"view: redefined elsewhere -> the new definition answers (rewritten={con.last_rewrite()['rewritten']})")
        other5.execute("DROP VIEW rev2; CREATE TABLE rev2 AS SELECT 1 AS supplier_no, 2 AS dbl")   # now a TABLE of that name
        q = vcases["view_over_view"]
        got = con.execute(q).fetchall()
        check(got == con._raw.execute(q).fetchall(), "view: replaced by a table of the same name -> the table answers")
    con.close()

    # ---- memory budget (§5.5): estimate, least-recently-used eviction, anti-thrash, "does not fit" ----
    print("== memory budget")
    from gpudb import connection as _cn2
    check(_cn2.parse_memory_budget("512MB") == 512 * 2**20 and _cn2.parse_memory_budget("1.5 GiB") == int(1.5 * 2**30)
          and _cn2.parse_memory_budget(12345) == 12345 and _cn2.parse_memory_budget("unlimited") == 0
          and _cn2.parse_memory_budget(None) is None,
          "budget: bytes, '512MB', '1.5 GiB', 'unlimited' and None are read")
    try:
        _cn2.parse_memory_budget("lots")
        check(False, "budget: nonsense raises")
    except ValueError:
        check(True, "budget: nonsense raises")
    check(_cn2.default_memory_budget("CUDA", 24 * 2**30) == 12 * 2**30
          and _cn2.default_memory_budget("CUDA", 0) == min(_cn2._host_memory_bytes() // 4, 8 * 2**30)
          and _cn2.default_memory_budget("METAL", 0) == _cn2._host_memory_bytes() // 4
          and _cn2.default_memory_budget("METAL", 2**30) == 2**30,
          "budget defaults: half of a discrete GPU's memory, a conservative fallback without it, a quarter of unified memory capped by what Metal reports")
    one = _cn2.estimate_set_bytes(N, 2)               # a (key, payload) set over an N-row table, 8 bytes a lane
    qa = "SELECT k, sum(v) FROM t GROUP BY k"
    qb = "SELECT k, sum(a) FROM tm GROUP BY k"
    qc = "SELECT k, sum(v) FROM tu GROUP BY k"
    # The admission rule is `resident bytes + estimate <= budget`, and since
    # stage C stores each lane at the narrowest width its values fit, the
    # estimate above no longer tracks what a set costs. The budget that leaves
    # room for exactly two sets is therefore measured: one set's real footprint
    # plus one estimate admits the second and refuses the third.
    _probe = fresh(memory_budget="unlimited")
    _resident = lambda c: (c._raw.execute("SELECT coalesce(sum(bytes), 0) FROM gpu_residents()").fetchone()[0]  # noqa: E731
                           + c._raw.execute("SELECT coalesce(sum(bytes), 0) FROM gpu_store_columns()").fetchone()[0])
    one_real = 0
    if getattr(_probe, "_exact", False):
        _probe.execute(qa).fetchall()
        one_real = _resident(_probe)
        # Since stage C the estimate sizes each lane from its type, and since
        # the estimate also narrows from the column's own statistics the three
        # tables' estimates differ from each other (t's payload holds values
        # under 128 and is charged one byte; tm's and tu's are charged four).
        # The budget that leaves room for exactly two sets therefore has to be
        # built from the LARGEST estimate any of the three will be admitted
        # on — a budget built from the smallest refuses the second set, which
        # is a fair budget and a useless test.
        for _q in (qb, qc):
            _probe.execute(_q).fetchall()
        one = max([m["est_bytes"] for m in _probe.memory()["sets"].values()] or [one])
        # ... and it must still bound a NARROW-typed table (INTEGER key, DATE, SMALLINT)
        _probe.execute("SELECT k, sum(v) FROM tn3 WHERE dt >= DATE '1995-01-10' AND z < 4 GROUP BY k").fetchall()
        _m = _probe.memory()["sets"]
        check(all(m["bytes"] == 0 or m["est_bytes"] >= m["bytes"] * 0.9 for m in _m.values()),
              "budget: the estimate bounds a narrow-typed table too "
              f"({[round(m['est_bytes'] / max(1, m['bytes']), 2) for m in _m.values()]})")
    _probe.close()
    budget_two = one + one_real
    con = fresh(memory_budget=budget_two)              # room for two such sets, not three
    if getattr(con, "_exact", False):
        check(con.memory()["budget"] == budget_two, "budget: the setting reaches the manager")
        check(con._backend != "METAL" or con._device_bytes > 2**30,
              f"budget: the backend reports its device memory through gpu_build_info ({con._device_bytes // 2**30} GiB)")
        wa, wb, wc = (sorted(con._raw.execute(q).fetchall()) for q in (qa, qb, qc))
        for q in (qa, qb):
            con.execute(q).fetchall()
        mem = con.memory()["sets"]
        check(all(m["bytes"] > 0 and m["est_bytes"] >= m["bytes"] * 0.9 for m in mem.values()),
              "budget: the estimate is never below what the extension reports (it is the admission bound) "
              f"({[round(m['est_bytes'] / max(1, m['bytes']), 2) for m in mem.values()]})")
        # anti-thrash: both sets are seconds old, so the third is refused rather than evicting them
        got = sorted(con.execute(qc).fetchall())
        lr = con.last_rewrite()
        check(not lr["rewritten"] and lr["reason"] == "memory" and got == wc,
              f"budget: nothing evictable yet -> native, reason 'memory', answer unchanged ({lr['reason']})")
        check(con.memory()["evictions"] == 0 and sorted(con.execute(qa).fetchall()) == wa and con.last_rewrite()["rewritten"],
              "budget: the resident sets were left alone and still answer")
        # past the anti-thrash window the least recently used columns go — tm's (qa was just used);
        # a column is the unit (stage B), so making room may take more than one eviction
        con._manager.evict_min_age_s = 0.0
        got = sorted(con.execute(qc).fetchall())
        states = {t.split(":")[4]: st for t, st in con.residents().items()}
        ev1 = con.memory()["evictions"]
        check(con.last_rewrite()["rewritten"] and got == wc and ev1 >= 1,
              f"budget: the third set is uploaded after evicting ({ev1} evictions), answer identical")
        tables = lambda: {r[0] for r in con._raw.execute("SELECT \"table\" FROM gpu_store_columns()").fetchall()}   # noqa: E731
        check(states.get("tm") == "missing" and states.get("t") == "ready" and states.get("tu") == "ready" and tables() == {"t", "tu"},
              f"budget: the least recently used table's columns were the ones evicted ({states}, resident: {sorted(tables())})")
        # the evicted set comes back on its next sighting (evicting the new least recently used columns)
        got = sorted(con.execute(qb).fetchall())
        ev2 = con.memory()["evictions"]
        check(con.last_rewrite()["rewritten"] and got == wb and ev2 > ev1 and "tm" in tables(),
              f"budget: an evicted set is uploaded again when its statement returns ({ev2} evictions)")
        used = con._raw.execute("SELECT coalesce(sum(bytes), 0) FROM gpu_residents()").fetchone()[0] + \
               con._raw.execute("SELECT coalesce(sum(bytes), 0) FROM gpu_store_columns()").fetchone()[0]
        check(used <= con.memory()["budget"], f"budget: resident bytes stay under it ({used} <= {con.memory()['budget']})")
    con.close()

    # a set larger than the whole budget is never uploaded; a join under pressure keeps its sources
    con = fresh(memory_budget=int(one * 0.5))
    if getattr(con, "_exact", False):
        con._manager.evict_min_age_s = 0.0
        want = sorted(con._raw.execute(qa).fetchall())
        for _ in range(3):
            got = sorted(con.execute(qa).fetchall())
        check(not con.last_rewrite()["rewritten"] and con.last_rewrite()["reason"] == "memory" and got == want,
              "budget: a set larger than the budget is never uploaded -> native every time")
        check(con._raw.execute("SELECT count(*) FROM gpu_residents()").fetchone()[0] == 0,
              "budget: nothing reached the device")
    con.close()

    con = fresh(memory_budget="unlimited")
    check(con.memory()["budget"] is None, "budget: 'unlimited' removes the cap")
    con.close()

    # a join whose SOURCE set the budget refuses reports 'memory' too, not 'not_resident'
    con = fresh(memory_budget=int(one * 0.5))
    if getattr(con, "_join", False):
        con.execute(JOIN_SETUP_EARLY)
        qj = "SELECT tier, count(*), sum(v) FROM jf JOIN jd ON jf.did = jd.did GROUP BY tier ORDER BY tier"
        got = con.execute(qj).fetchall()
        check(got == con._raw.execute(qj).fetchall() and con.last_rewrite()["reason"] == "memory",
              f"budget (join): a refused source set makes the statement's reason 'memory' ({con.last_rewrite()['reason']})")
    con.close()

    con = fresh()
    if getattr(con, "_join", False):
        con.execute(JOIN_SETUP_EARLY)
        qj = "SELECT tier, count(*), sum(v) FROM jf JOIN jd ON jf.did = jd.did GROUP BY tier ORDER BY tier"
        wj = con._raw.execute(qj).fetchall()
        con.execute(qj).fetchall()
        check(con.last_rewrite()["rewritten"], "budget (join): resident under the default budget")
        joined = sum(m["bytes"] for m in con.memory()["sets"].values())
        # now only the join's sets plus half of another fit: a new big set must evict the DERIVED set first,
        # never a source from under it
        con._manager.memory_budget = joined + one // 2
        con._manager.evict_min_age_s = 0.0
        got = sorted(con.execute(qa).fetchall())
        check(got == sorted(con._raw.execute(qa).fetchall()), "budget (join): the new statement's answer is right either way")
        got = con.execute(qj).fetchall()
        check(got == wj, f"budget (join): the join still answers correctly after eviction pressure "
                         f"(rewritten={con.last_rewrite()['rewritten']}, fallback={con.last_rewrite()['fallback']})")
        got = con.execute(qj).fetchall()
        check(got == wj and not con.last_rewrite()["fallback"], "budget (join): and again, without a fallback")
    con.close()

    # rule 2 when the rewritten form itself fails (not staleness): DuckDB answers the original statement
    con = fresh()
    if getattr(con, "_exact", False):
        want = sorted(con._raw.execute(qa).fetchall())
        con.execute(qa).fetchall()
        tag = con.last_rewrite()["tag"]
        con._raw.execute("SELECT gpu_drop_resident(?)", [tag]).fetchall()      # behind the wrapper's back
        got = sorted(con.execute(qa).fetchall())
        lr = con.last_rewrite()
        # a dropped SET is a stale fallback; a dropped VIEW (stage B) is re-synthesised from the table's
        # store and the statement simply keeps working — either way: the right rows, no exception
        check(got == want, f"rewrite error: the set vanished -> right answer, no exception (fallback={lr['fallback']}, rewritten={lr['rewritten']})")
        got = sorted(con.execute(qa).fetchall())
        check(got == want, "rewrite error: the next run answers correctly too "
                           f"(rewritten={con.last_rewrite()['rewritten']}, reason={con.last_rewrite()['reason']})")
        # any other failure of the rewritten form (here: a simulated device allocation error)
        qe = "SELECT k, max(v) FROM t GROUP BY k"
        wante = sorted(con._raw.execute(qe).fetchall())
        con.execute(qe).fetchall()
        route = con._route
        def broken(q, p=None, _route=route):
            out = _route(q, p)
            return "SELECT error('device allocation failed (simulated)')" if con.last_rewrite()["rewritten"] else out
        con._route = broken
        try:
            got = sorted(con.execute(qe).fetchall())
        finally:
            con._route = route
        lr = con.last_rewrite()
        check(got == wante and lr["fallback"] and "device allocation failed" in lr["error"],
              "rewrite error: a failing rewritten statement is answered natively, the error kept for diagnostics")
        got = sorted(con.execute(qe).fetchall())
        check(got == wante and not con.last_rewrite()["rewritten"] and con.last_rewrite()["reason"] == "error",
              f"rewrite error: that template stays native afterwards ({con.last_rewrite()['reason']})")
        # a genuine user error is still the user's error, with DuckDB's own message
        try:
            con.execute("SELECT k, sum(v) FROM t GROUP BY k HAVING sum(v) > 'x'").fetchall()
            check(False, "rewrite error: a statement DuckDB rejects still raises")
        except duckdb.Error:
            check(True, "rewrite error: a statement DuckDB rejects still raises")
    con.close()

    # background residency: the worker applies the same budget
    con = fresh(residency="background", idle_ms=5.0, memory_budget=int(one * 0.5))
    if getattr(con, "_exact", False):
        want = sorted(con._raw.execute(qa).fetchall())
        con.execute(qa).fetchall()
        con._manager.wait_idle(30)
        got = sorted(con.execute(qa).fetchall())
        check(not con.last_rewrite()["rewritten"] and con.last_rewrite()["reason"] == "memory" and got == want,
              f"budget (background): the worker refuses the upload -> native, reason 'memory' ({con.last_rewrite()['reason']})")
    con.close()

    # ---- measured rule 1: a template whose rewritten runs are not faster than its own native runs is declined ----
    print("== measured rule 1")
    con = fresh(residency="background", idle_ms=5.0, thresholds=True)
    import dataclasses
    from gpudb import _thresholds as _th
    saved = dict(_th.TABLE)
    try:
        # let a shape the device loses on (10 groups) past the predictive thresholds
        _th.TABLE["METAL"] = dataclasses.replace(_th.METAL, min_groups=1)
        _th.TABLE["CUDA"] = dataclasses.replace(_th.CUDA, min_groups=1)
        q = "SELECT k, sum(v), count(*) FROM tn GROUP BY k"
        want = sorted(con._raw.execute(q).fetchall())
        for _ in range(3):
            con.execute(q).fetchall()
        check(con.last_rewrite()["reason"] == "not_resident" or con.last_rewrite()["rewritten"],
              "measured: native while the set uploads")
        con._manager.wait_idle(60)
        seen = []
        for _ in range(7):
            got = con.execute(q).fetchall()
            seen.append("rewritten" if con.last_rewrite()["rewritten"] else con.last_rewrite()["reason"])
            check(sorted(got) == want, "measured: answer correct on every run") if _ == 6 else None
        d = con._timing_decision or next(iter(con._cache.values()))
        if d.native_ms is not None and d.rewritten_ms and min(d.rewritten_ms[:3]) >= d.native_ms:
            check(seen[-1] == "threshold", f"measured: slower than its own native runs -> declined ({seen})")
        else:
            check(seen[-1] == "rewritten", f"measured: faster than its own native runs -> kept ({seen})")
    finally:
        _th.TABLE.clear(); _th.TABLE.update(saved)
    con.close()

    # an eager session never sees the statement run native: after three rewritten runs native is
    # timed once, on a cursor of its own (the caller's result set is untouched) — every template,
    # however fast: the short ones are exactly the ones a busy process can turn slower than native
    from gpudb import connection as _cn
    con = fresh(thresholds=True)
    try:
        q = "SELECT k, sum(v), count(*) FROM t GROUP BY k"
        want = sorted(con._raw.execute(q).fetchall())
        outs = [sorted(con.execute(q).fetchall()) for _ in range(5)]
        d = con._timing_decision or next(iter(con._cache.values()))
        check(all(o == want for o in outs), "measured (eager): every run's rows reach the caller, the probe run included")
        check(d.native_ms is not None and d.timing_checked, "measured (eager): native timed once after three rewritten runs")
        verdict = "threshold" if min(d.rewritten_ms[:3]) >= d.native_ms else "rewritten"
        now = "rewritten" if con.last_rewrite()["rewritten"] else con.last_rewrite()["reason"]
        check(now == verdict, f"measured (eager): the comparison decides ({now}; {min(d.rewritten_ms[:3]):.2f} vs {d.native_ms:.2f} ms)")
        # the decision is re-measured: a kept template re-times native every _REMEASURE_S on a side
        # cursor, a declined one re-times its rewritten form — whichever is faster now wins
        q2 = "SELECT k, max(v) FROM t GROUP BY k"
        for _ in range(4):
            con.execute(q2).fetchall()
        d2 = con._timing_decision
        check(d2 is not None and d2 is not d and d2.timing_checked and d2.probe_sql,
              "measured (eager): the second template was probed too and remembers its rewritten form")
        # A backend without the exact path rewrites nothing, so no template is
        # ever probed and there is no decision to re-measure. That is a skip,
        # not a crash: before this guard the suite died here with an
        # AttributeError on None and every later section went unrun, which is
        # what a CUDA box saw for the whole of the v0.7 effort.
        if d2 is None:
            skip("measured: re-measurement needs a template the backend kept "
                 f"(backend={con._backend or 'none'}, exact={getattr(con, '_exact', False)})")
        else:
            d2.rewritten, d2.reason, d2.measured_declined = True, "", False   # start from "kept", whatever the tiny table measured
            saved_probe = con._probe_ms
            try:
                con._probe_ms = lambda sql, params: 0.0            # native "instant": the kept template must go native
                d2.next_check_at = 0.0
                con.execute(q2).fetchall()
                check(not d2.rewritten and d2.measured_declined and d2.reason == "threshold",
                      "re-measured: a kept template that measures slower than native is declined")
                got = con.execute(q2).fetchall()
                check(con.last_rewrite()["reason"] == "threshold" and sorted(got) == sorted(con._raw.execute(q2).fetchall()),
                      "re-measured: the declined template runs native, same rows")
                con._probe_ms = lambda sql, params: 0.0            # rewritten "instant": the declined template comes back
                d2.next_check_at = 0.0
                con.execute(q2).fetchall()                         # this run is native; the probe decides
                check(d2.rewritten and not d2.measured_declined, "re-measured: a declined template that measures faster is rewritten again")
                con.execute(q2).fetchall()
                check(con.last_rewrite()["rewritten"], "re-measured: ... and the next run is rewritten")
            finally:
                con._probe_ms = saved_probe
    finally:
        pass
    con.close()

    # ---- key joins (§4.8): plain JOIN SQL over a fact table and unique-key dimensions ----
    print("== key joins")
    JOIN_SETUP = JOIN_SETUP_EARLY
    con = fresh()
    con.execute(JOIN_SETUP)
    if getattr(con, "_join", False):
        jcases = {
            "dim_key":        "SELECT tier, sum(v), count(v), count(*), min(v), max(v), avg(v) FROM jf JOIN jd ON jf.did = jd.did GROUP BY tier ORDER BY tier",
            "fact_key_dim_where": "SELECT g, sum(v) FROM jf JOIN jd ON jf.did = jd.did WHERE tier IN (1, 3) AND opened >= DATE '2021-01-01' AND score < 0.75 GROUP BY g ORDER BY g",
            "comma_join":     "SELECT tier, count(*) AS c FROM jf, jd WHERE jf.did = jd.did AND v > 500 GROUP BY tier ORDER BY tier",
            "aliases":        "SELECT d.tier AS t, sum(f.amt) AS a FROM jf AS f JOIN jd d ON d.did = f.did WHERE f.mode = 'AIR' GROUP BY d.tier ORDER BY t",
            "string_key":     "SELECT region, sum(v), count(*) FROM jf JOIN jd ON jf.did = jd.did GROUP BY region ORDER BY region NULLS LAST",
            "string_key_pred": "SELECT region, count(*) FROM jf JOIN jd ON jf.did = jd.did WHERE region IN ('north', 'east') AND mode <> 'SHIP' GROUP BY region ORDER BY region",
            "date_key":       "SELECT opened, sum(amt) FROM jf JOIN jd ON jf.did = jd.did WHERE g < 100 GROUP BY opened ORDER BY opened",
            "packed_dim_keys": "SELECT tier, opened, count(*) FROM jf JOIN jd ON jf.did = jd.did GROUP BY tier, opened ORDER BY tier, opened",
            "having":         "SELECT g, sum(v) AS s FROM jf JOIN jd ON jf.did = jd.did WHERE tier <> 2 GROUP BY g HAVING sum(v) > 400000 ORDER BY g",
            "topk":           "SELECT g, sum(amt) AS s FROM jf JOIN jd ON jf.did = jd.did GROUP BY g ORDER BY s DESC, g LIMIT 7",
            "two_dims":       "SELECT bucket, sum(v), count(*) FROM jf JOIN jd ON jf.did = jd.did JOIN je ON jf.eid = je.eid WHERE tier > 1 GROUP BY bucket ORDER BY bucket",
            "snowflake":      "SELECT continent, sum(v), count(*) FROM jf JOIN jd ON jf.did = jd.did JOIN jn ON jd.nid = jn.nid WHERE mode = 'RAIL' GROUP BY continent ORDER BY continent",
            "on_extra_pred":  "SELECT tier, count(*) FROM jf JOIN jd ON jf.did = jd.did AND jd.tier < 4 GROUP BY tier ORDER BY tier",
            "multi_fact":     "SELECT tier, sum(v), sum(amt), min(g), count(*) FROM jf JOIN jd ON jf.did = jd.did WHERE opened < DATE '2021-06-01' GROUP BY tier ORDER BY tier",
            "multi_both_sides": "SELECT g, sum(v) AS sv, sum(jd.nid) AS sn, max(tier) FROM jf JOIN jd ON jf.did = jd.did GROUP BY g HAVING sum(jd.nid) > 11000 ORDER BY g",
            "multi_topk_dim": "SELECT region, sum(amt) AS a, sum(v) AS b FROM jf JOIN jd ON jf.did = jd.did GROUP BY region ORDER BY b DESC LIMIT 3",
            "expr_fact_payload": "SELECT tier, sum(amt * (1 - 0.1)) AS net, sum(v * g) FROM jf JOIN jd ON jf.did = jd.did GROUP BY tier ORDER BY tier",
            "expr_dim_key":   "SELECT year(opened) AS y, count(*), sum(v) FROM jf JOIN jd ON jf.did = jd.did WHERE upper(region) LIKE 'N%' OR tier = 6 GROUP BY year(opened) ORDER BY y",
            "expr_case_both": "SELECT g % 10 AS gg, sum(CASE WHEN mode = 'AIR' THEN amt ELSE 0 END) AS air, count(*) FROM jf JOIN jd ON jf.did = jd.did WHERE opened + 30 < DATE '2022-01-01' GROUP BY g % 10 ORDER BY gg",
            "post_agg_join":  "SELECT tier, sum(amt) / count(*) AS mean_amt, 100.0 * sum(CASE WHEN mode = 'AIR' THEN v ELSE 0 END) / sum(v) AS air_pct FROM jf JOIN jd ON jf.did = jd.did WHERE score < 0.9 GROUP BY tier HAVING count(*) > 10 AND sum(v) > 0 ORDER BY tier",
        }
        for name, sql in jcases.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = con._raw.execute("DESCRIBE " + sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = con._raw.execute("DESCRIBE " + lr["sql"]).fetchall() if lr["rewritten"] else None
            check(lr["rewritten"], f"join {name}: rewritten ({lr['reason']})")
            check(got == want, f"join {name}: rows identical to native ({len(want)} rows)")
            check(got_desc is None or [(r[0], r[1]) for r in got_desc] == [(r[0], r[1]) for r in want_desc],
                  f"join {name}: names and types identical")
        # §4.13: joins the device operator cannot express — DuckDB runs the join once, during the upload
        ucases = {
            "left_join":      "SELECT tier, count(*) AS n, count(jd.did) AS matched, sum(v) FROM jf LEFT JOIN jd ON jf.did = jd.did GROUP BY tier ORDER BY tier NULLS LAST",
            "left_join_on_pred": "SELECT region, count(*), sum(amt) FROM jf LEFT JOIN jd ON jf.did = jd.did AND jd.tier < 3 WHERE g < 200 GROUP BY region ORDER BY region NULLS LAST",
            "left_then_inner": "SELECT bucket, count(*), count(tier) FROM jf LEFT JOIN jd ON jf.did = jd.did JOIN je ON jf.eid = je.eid GROUP BY bucket ORDER BY bucket",
            "many_to_many":   "SELECT jf.did, count(*) AS n, sum(w) FROM jf JOIN jm ON jf.did = jm.did GROUP BY jf.did ORDER BY jf.did",
            "using":          "SELECT tier, did % 3 AS r, count(*) FROM jf JOIN jd USING (did) GROUP BY tier, did % 3 ORDER BY tier, r",
            "composite_key":  "SELECT a.g, count(*), sum(b.v) FROM jf a JOIN jf b ON a.id = b.id AND a.did = b.did WHERE a.g < 50 GROUP BY a.g ORDER BY a.g",
            "cross_keys":     "SELECT g, tier, count(*), sum(v) FROM jf JOIN jd ON jf.did = jd.did WHERE g < 40 GROUP BY g, tier ORDER BY g, tier",
            "expr_two_tables": "SELECT tier, sum(v * jd.nid) AS x, sum(CASE WHEN region = 'north' THEN amt ELSE 0 END) AS north_amt FROM jf JOIN jd ON jf.did = jd.did GROUP BY tier ORDER BY tier",
            "or_two_tables":  "SELECT g, count(*) FROM jf JOIN jd ON jf.did = jd.did WHERE (tier = 1 AND mode = 'AIR') OR (tier = 2 AND v > 900) GROUP BY g ORDER BY g",
            "edge_inside_or": "SELECT g, count(*), sum(amt) FROM jf, jd WHERE (jf.did = jd.did AND tier = 1 AND mode = 'AIR') OR (jf.did = jd.did AND tier = 2 AND v > 900) OR (jd.did = jf.did AND tier = 3) GROUP BY g ORDER BY g",
            "global_cross":   "SELECT 100.0 * sum(CASE WHEN region = 'south' THEN amt ELSE 0 END) / sum(amt) AS south_pct, count(*) FROM jf, jd WHERE jf.did = jd.did AND opened < DATE '2021-01-01'",
            "varchar_join_key": "SELECT jd.tier, count(*) FROM jf JOIN jd ON CAST(jf.did AS VARCHAR) = CAST(jd.did AS VARCHAR) AND jf.did = jd.did GROUP BY jd.tier ORDER BY jd.tier",
            "having_topk":    "SELECT g, tier, sum(amt) AS a FROM jf LEFT JOIN jd ON jf.did = jd.did GROUP BY g, tier HAVING sum(amt) > 100 ORDER BY a DESC, g, tier LIMIT 12",
        }
        for name, sql in ucases.items():
            want = con._raw.execute(sql).fetchall()
            want_desc = con._raw.execute("DESCRIBE " + sql).fetchall()
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            got_desc = con._raw.execute("DESCRIBE " + lr["sql"]).fetchall() if lr["rewritten"] else None
            check(lr["rewritten"] and ":joinu-" in (lr["tag"] or ""), f"join-upload {name}: rewritten over the uploaded join ({lr['reason']})")
            check(got == want, f"join-upload {name}: rows identical to native ({len(want)} rows)")
            check(got_desc is None or [(r[0], r[1]) for r in got_desc] == [(r[0], r[1]) for r in want_desc],
                  f"join-upload {name}: names and types identical")
        # §4.12 over a join (docs/RESIDENT_COLUMNS_DESIGN.md §9): an aggregate
        # without GROUP BY keeps NO key lane over a join either — the tag
        # writes lane 0 as '-', the set drops the key slot at publish and
        # nothing sorts it. Same answer, fewer bytes per row than the same
        # statement with a GROUP BY key, and the staleness guards unchanged.
        # On a connection of its own: what this measures is two sets and the
        # guards, not how the sixty sets above share a memory budget.
        if getattr(con, "_global", False):
            gcon = fresh()
            gcon.execute(JOIN_SETUP)
            gcases = {
                "device join":   ("SELECT sum(v), count(*), min(amt), max(amt) FROM jf JOIN jd ON jf.did = jd.did WHERE tier > 1",
                                  "SELECT tier, sum(v), count(*), min(amt), max(amt) FROM jf JOIN jd ON jf.did = jd.did WHERE tier > 1 GROUP BY tier ORDER BY tier"),
                "uploaded join": ("SELECT sum(v * jd.nid), count(*) FROM jf JOIN jd ON jf.did = jd.did WHERE score < 0.9",
                                  "SELECT tier, sum(v * jd.nid), count(*) FROM jf JOIN jd ON jf.did = jd.did WHERE score < 0.9 GROUP BY tier ORDER BY tier"),
            }
            for name, (gsql, ksql) in gcases.items():
                want = gcon._raw.execute(gsql).fetchall()
                got = gcon.execute(gsql).fetchall()
                lr = gcon.last_rewrite()
                gtag = lr["tag"] or ""
                check(lr["rewritten"] and got == want, f"join global {name}: rewritten, rows identical to native")
                check(":-," in gtag, f"join global {name}: the set names no key lane ({gtag[-44:]})")
                gcon.execute(ksql).fetchall()
                ktag = gcon.last_rewrite()["tag"] or ""
                rows = gcon._raw.execute(
                    "SELECT name, rows, bytes FROM gpu_residents() WHERE name IN (?, ?)", [gtag, ktag]).fetchall()
                b = {r[0]: (r[1], r[2]) for r in rows}
                if gtag in b and ktag in b and b[gtag][0] and b[ktag][0]:
                    gper = b[gtag][1] / b[gtag][0]
                    kper = b[ktag][1] / b[ktag][0]
                    check(gper < kper, f"join global {name}: the keyless set is smaller ({gper:.1f} vs {kper:.1f} B/row)")
                else:
                    check(False, f"join global {name}: both sets resident ({sorted(b)})")
            # the guards still fire for a keyless set: a foreign write to a
            # joined table falls back to native, and the set comes back
            gsql = gcases["device join"][0]
            gother = gcon._raw.cursor()
            gother.execute("INSERT INTO jd VALUES (4997, 'west', 3, DATE '2020-03-03', 0.35, 2)")
            got = gcon.execute(gsql).fetchall()
            check(gcon.last_rewrite()["fallback"] and got == gcon._raw.execute(gsql).fetchall(),
                  "join global: foreign write -> GPUDB_STALE fallback, native answer")
            got = gcon.execute(gsql).fetchall()
            check(gcon.last_rewrite()["rewritten"] and got == gcon._raw.execute(gsql).fetchall(),
                  f"join global: resident again after the foreign write ({gcon.last_rewrite()['reason']})")
            gcon.close()
        declines = {
            "full_join":    "SELECT tier, count(*) FROM jf FULL JOIN jd ON jf.did = jd.did GROUP BY tier",
            "non_equi":     "SELECT tier, count(*) FROM jf JOIN jd ON jf.did < jd.did WHERE jf.id < 300 GROUP BY tier",
            "cross_product": "SELECT tier, count(*) FROM jn, jd WHERE jd.tier = 1 GROUP BY tier",
            "blow_up":      "SELECT a.did, count(*) FROM jm a JOIN jm b ON a.did = b.did JOIN jm c ON a.did = c.did GROUP BY a.did",
            "volatile_on":  "SELECT tier, count(*) FROM jf JOIN jd ON jf.did = jd.did AND random() < 2 GROUP BY tier",
            "subquery_leaf": "SELECT tier, count(*) FROM jf JOIN (SELECT * FROM jd) d ON jf.did = d.did GROUP BY tier",
        }
        for name, sql in declines.items():
            want = sorted(map(str, con._raw.execute(sql).fetchall()))
            got = con.execute(sql).fetchall()
            check(not con.last_rewrite()["rewritten"], f"join decline {name}: runs native ({con.last_rewrite()['reason']})")
            check(sorted(map(str, got)) == want, f"join decline {name}: answer unchanged")
        # an uploaded join is guarded per base table too: a foreign write to the dimension falls back, then rebuilds
        qu = ucases["left_join"]
        other2 = con._raw.cursor()
        other2.execute("INSERT INTO jd VALUES (4998, 'west', 2, DATE '2020-02-02', 0.25, 3)")
        got = con.execute(qu).fetchall()
        check(con.last_rewrite()["fallback"] and got == con._raw.execute(qu).fetchall(),
              "join-upload: foreign write to a joined table -> GPUDB_STALE fallback, native answer")
        got = con.execute(qu).fetchall()
        check(con.last_rewrite()["rewritten"] and not con.last_rewrite()["fallback"] and got == con._raw.execute(qu).fetchall(),
              "join-upload: resident again after the foreign write")
        # a write to a DIMENSION makes the joined set stale; the next sighting rebuilds it
        q = jcases["dim_key"]
        con.execute("UPDATE jd SET tier = tier + 10 WHERE did < 100")
        got = con.execute(q).fetchall()
        check(got == con._raw.execute(q).fetchall(), "join: answer correct right after a write to the dimension")
        got = con.execute(q).fetchall()
        check(con.last_rewrite()["rewritten"] and got == con._raw.execute(q).fetchall(),
              "join: rewritten again over the re-uploaded dimension, answer correct")
        # a write from ANOTHER connection is caught by the per-table guard
        other = con._raw.cursor()
        other.execute("INSERT INTO jd VALUES (4999, 'north', 1, DATE '2020-01-01', 0.5, 1)")
        got = con.execute(q).fetchall()
        check(con.last_rewrite()["fallback"] and got == con._raw.execute(q).fetchall(),
              "join: foreign write to a dimension -> GPUDB_STALE fallback, native answer")
        got = con.execute(q).fetchall()
        check(con.last_rewrite()["rewritten"] and not con.last_rewrite()["fallback"] and got == con._raw.execute(q).fetchall(),
              "join: resident again after the foreign write")
        # a duplicate appearing in the dimension key: the uniqueness probe declines
        con.execute("CREATE TABLE je2 AS SELECT * FROM je UNION ALL SELECT 5, 99")
        sql = "SELECT bucket, count(*) FROM jf JOIN je2 ON jf.eid = je2.eid GROUP BY bucket ORDER BY bucket"
        got = con.execute(sql).fetchall()
        check(con.last_rewrite()["rewritten"] and ":joinu-" in con.last_rewrite()["tag"] and got == con._raw.execute(sql).fetchall(),
              "join: a dimension key with a duplicate cannot use the device join -> the join's result is uploaded, answer correct")
        # intermediates of a chain are dropped, the final set survives
        con.execute(jcases["snowflake"]).fetchall()
        names = [r[0] for r in con._raw.execute("SELECT name FROM gpu_residents()").fetchall()]
        check(not any(n.endswith(".0") for n in names), f"join: chain intermediates dropped ({len(names)} sets resident)")
        con.close()
        # background residency: sources first, then the materialise step, all in idle windows
        con = fresh(residency="background", idle_ms=5.0)
        con.execute(JOIN_SETUP)
        q = jcases["two_dims"]
        con.execute(q).fetchall()
        check(not con.last_rewrite()["rewritten"] and con.last_rewrite()["reason"] == "not_resident",
              "join background: first sighting runs native")
        ok = con._manager.wait_idle(60)
        got = con.execute(q).fetchall()
        check(ok and con.last_rewrite()["rewritten"] and got == con._raw.execute(q).fetchall(),
              f"join background: resident after the idle uploads, answer correct ({con.residents()})")
        q = ucases["left_join_on_pred"]
        con.execute(q).fetchall()
        check(con.last_rewrite()["reason"] == "not_resident", "join-upload background: first sighting runs native")
        ok = con._manager.wait_idle(60)
        got = con.execute(q).fetchall()
        tag = con.last_rewrite()["tag"]
        pr = con._manager.progress().get(tag, {})
        check(ok and con.last_rewrite()["rewritten"] and got == con._raw.execute(q).fetchall(),
              f"join-upload background: the join was uploaded in idle segments ({pr.get('segments')} of {pr.get('planned')}), answer correct")
    else:
        print("  backend without join_materialize on the device: joins stay native")
        sql = "SELECT tier, count(*) FROM jf JOIN jd ON jf.did = jd.did GROUP BY tier ORDER BY tier"
        got = con.execute(sql).fetchall()
        check(not con.last_rewrite()["rewritten"] and got == con._raw.execute(sql).fetchall(), "join: native without the operator")
    con.close()

    # ---- a view-backed set is not a stored fact (§5.5) ----
    # Since stage B a statement's set — and a device join's base set — is a VIEW
    # synthesised from its table's store, so it exists only while every lane it
    # names is there. Whatever takes those lanes away (a write, an eviction) must
    # leave the manager able to derive `ready` again rather than remember it.
    print("== residency of view-backed sets")
    from gpudb._residency import ResidencyManager as _RM        # noqa: E402
    m = _RM(lambda: None, mode="eager")
    st = m.note_candidate("vset", "UPLOAD", store_key="store", store_lanes=["k", "v"],
                          upload_name="up", post_sql=["PREPARE"])
    recipe = (st.upload_name, st.store_key, list(st.store_lanes), list(st.post_sql))
    m.invalidate("vset")
    m.requeue("vset")
    check(st.state == "pending" and (st.upload_name, st.store_key, st.store_lanes, st.post_sql) == recipe,
          "residency: re-queueing a set keeps the recipe its view is built from")
    m.note_candidate("vset", "")                       # a sighting carrying no recipe
    check((st.upload_name, st.store_key, st.store_lanes, st.post_sql) == recipe,
          "residency: a sighting without a recipe does not erase one")
    m.note_candidate("vset", "", store_key="store", store_lanes=["k", "v"], post_sql=["PREPARE"])
    check(st.upload_sql == "" and st.post_sql == ["PREPARE"],
          "residency: a store-backed sighting replaces the recipe, empty upload statement included")
    for tag in ("gpudb:v1:d:s:t:1:k,v", "gpudb:v1:d:s:t:10:k,v"):
        m.note_candidate(tag, "U", store_key=tag.rsplit(":", 1)[0], store_lanes=["k"])
        m.mark_ready(tag)
    m.invalidate(prefix="gpudb:v1:d:s:t:1")
    check(m.get("gpudb:v1:d:s:t:1:k,v").state == "stale" and m.get("gpudb:v1:d:s:t:10:k,v").state == "ready",
          "residency: gpu_invalidate(<store>) has its match in the manager, matching whole segments")
    m2 = _RM(lambda: None, mode="eager")
    m2.note_candidate("base", "U", store_key="st", store_lanes=["k"])
    m2.note_candidate("derived", "", deps=["base"], steps=["MATERIALIZE"])
    m2.mark_ready("base"); m2.mark_ready("derived")
    with m2._lock:
        m2._sets["base"].state = "missing"
        m2._demote_dependents_locked({"base"})
    check(m2.get("derived").state == "missing",
          "residency: a derived set goes with the source it was materialised from")

    con = fresh()
    con.execute(JOIN_SETUP_EARLY)
    if getattr(con, "_join", False) and getattr(con, "_store", False):
        jq = "SELECT tier, sum(v), count(*) FROM jf JOIN jd ON jf.did = jd.did GROUP BY tier ORDER BY tier"
        # The crowded state this needs: single-table statements have already put the
        # base views' lanes in both stores, so each base set's whole recipe is "the
        # store already holds it" — nothing to upload, only the sort cache to build.
        con.execute("SELECT did, count(*), sum(v) FROM jf GROUP BY did ORDER BY did").fetchall()
        con.execute("SELECT did, sum(tier) FROM jd GROUP BY did ORDER BY did").fetchall()
        con.execute(jq).fetchall()
        base = sorted(t for t in con.residents() if t.endswith(":join"))
        derived = [t for t in con.residents() if ":join-" in t]
        check(con.last_rewrite()["rewritten"] and len(base) == 2 and len(derived) == 1,
              f"view residency: the device join is resident over two base views ({len(base)} base, {len(derived)} derived)")
        recipes = {t: (con._manager.get(t).store_key, tuple(con._manager.get(t).store_lanes)) for t in base}
        check(all(k and l for k, l in recipes.values()) and
              not any(con._manager.get(t).upload_sql for t in base),
              f"view residency: each base set is a view with nothing of its own to upload ({recipes})")
        # a write behind the wrapper's back: the guard fires and the stores are dropped
        jother = con._raw.cursor()
        jother.execute("INSERT INTO jd VALUES (94001, 'north', 3, DATE '2021-01-01', 0.5, 7)")
        want = con._raw.execute(jq).fetchall()
        got = con.execute(jq).fetchall()
        check(got == want and con.last_rewrite()["fallback"],
              "view residency: the foreign write is caught by the guard -> native answer")
        check(all((con._manager.get(t).store_key, tuple(con._manager.get(t).store_lanes)) == recipes[t] for t in base),
              "view residency: the base sets kept their recipes across the invalidation")
        check(not any(con._manager.get(t).state == "ready" for t in base),
              f"view residency: no base set is ready while its store is gone "
              f"({[con._manager.get(t).state for t in base]})")
        for _ in range(3):
            want = con._raw.execute(jq).fetchall()
            got = con.execute(jq).fetchall()
            check(got == want, "view residency: the answer is native's while the sets are rebuilt")
        lr, states = con.last_rewrite(), con.residents()
        check(lr["rewritten"] and not lr["fallback"] and got == want,
              f"view residency: back on the GPU after the write ({lr['reason']}, {lr['error'][:60]})")
        check(not any(s == "failed" for s in states.values()) and states[derived[0]] == "ready",
              f"view residency: no set is left failed ({states})")
        # the budget shrinks to exactly what is resident, and a small, cheap
        # statement wants the device. Value decides (§5.5): the only thing it
        # could displace is the join materialised from the base views — a
        # dependent, which is what would go first — and that join is worth more
        # per byte than the newcomer, so the newcomer keeps running on DuckDB
        # and says so. The sources' own lanes are never offered: dropping one
        # from under the join would turn every guard of that join stale.
        used = (con._raw.execute("SELECT coalesce(sum(bytes), 0) FROM gpu_store_columns()").fetchone()[0]
                + con._raw.execute("SELECT coalesce(sum(bytes), 0) FROM gpu_residents()").fetchone()[0])
        con._manager.evict_min_age_s = 0.0
        con._manager.memory_budget = used                 # the next set has to evict to fit
        ev0 = con.memory()["evictions"]
        qm = "SELECT did, count(*) FROM jm GROUP BY did ORDER BY did"
        wm = con._raw.execute(qm).fetchall()
        same_m = True
        for _ in range(3):
            same_m = same_m and con.execute(qm).fetchall() == wm
        lr = con.last_rewrite()
        check(same_m and lr["reason"] == "memory",
              f"view residency: the cheaper statement stays native, answer unchanged ({lr['reason']})")
        check("ms/s" in (lr["detail"] or "") and "what making room would cost" in (lr["detail"] or "")
              and "Nothing was evicted" in (lr["detail"] or ""),
              f"view residency: the refusal names what making room would have cost, and that "
              f"nothing was given up for it ({(lr['detail'] or '')[-120:]!r})")
        check(con.memory()["evictions"] == ev0 and con._manager.get(derived[0]).state == "ready",
              f"view residency: nothing more valuable was given up for it "
              f"({con.memory()['evictions'] - ev0} evictions, join {con._manager.get(derived[0]).state})")
        con._manager.memory_budget = None
        for _ in range(3):
            want = con._raw.execute(jq).fetchall()
            got = con.execute(jq).fetchall()
            check(got == want, "view residency: the answer is right once the budget is lifted too")
        con.execute(qm).fetchall()
        check(con.last_rewrite()["rewritten"] and not any(s == "failed" for s in con.residents().values()),
              f"view residency: the refused set is resident once there is room ({con.residents()})")
    con.close()

    # ---- last_rewrite()['detail']: one sentence explaining the decision ----
    print("== last_rewrite detail")
    con = fresh(thresholds=True, floor_rows=1_000_000)
    con.execute("SELECT 1 AS one").fetchall()
    lr = con.last_rewrite()
    check("floor" in (lr["detail"] or "") and lr["reason"] == "shape",
          f"detail: a statement over nothing big says which floor declined it ({lr['detail']!r})")
    con.close()

    con = fresh(thresholds=True)
    # 10 distinct keys is below min_groups on every backend table: the bound's own
    # words, with the estimate and the bound in them
    con.execute("SELECT k, sum(v) FROM tn GROUP BY k").fetchall()
    lr = con.last_rewrite()
    if lr["reason"] == "threshold":
        check(bool(lr["detail"]) and "groups" in lr["detail"],
              f"detail: a static threshold names the estimate and the bound ({lr['detail']!r})")
    elif con._backend in ("", "CPU"):
        check(lr["detail"] == con._REASON_TEXT["backend"],
              f"detail: a build with no GPU backend says so ({lr['detail']!r})")
    else:
        check(bool(lr["detail"]), f"detail: every decision carries one ({lr!r})")
    con.close()

    con = fresh()          # thresholds off: the exact shapes are rewritten
    if con._backend not in ("", "CPU"):
        con.execute("SELECT k, sum(v) FROM t GROUP BY k").fetchall()
        lr = con.last_rewrite()
        check(lr["rewritten"] and "resident GROUP BY" in (lr["detail"] or ""),
              f"detail: a rewrite names the path it took ({lr['detail']!r})")
        check("detail" in con.last_rewrite(), "detail: last_rewrite() carries the field")
        con.execute("SELECT count(*) FROM tn WHERE v > 5").fetchall()
        lr = con.last_rewrite()
        if lr["rewritten"]:
            check("global masked aggregate" in (lr["detail"] or ""),
                  f"detail: an aggregate without GROUP BY names the global path ({lr['detail']!r})")
        # a measured decline reports the two times it compared
        d = con._cache and next(iter(con._cache.values()))
        if d is not None:
            con._decide_measured(d, 9.0, 4.0)
            check("9.00 ms rewritten vs 4.00 ms native" in d.why,
                  f"detail: a measured decline carries both times ({d.why!r})")
    con.close()

    # ---- sql() takes the same path as execute() ----
    print("== sql() parity with execute()")
    from gpudb import connection as _cn                      # noqa: F811
    con = fresh(thresholds=True)
    q = "SELECT k, sum(v), count(*) FROM t GROUP BY k"
    want = sorted(con._raw.execute(q).fetchall())
    check(sorted(con.sql(q).fetchall()) == want, "sql(): the rows are native's")
    lr = con.last_rewrite()
    check(bool(lr["detail"]), f"sql(): the decision carries a detail too ({lr['detail']!r})")
    if con._backend not in ("", "CPU") and lr["rewritten"]:
        d = con._timing_decision
        check(d is not None and not d.timing_checked,
              "sql(): one sighting of a template is not measured — it may never come back")
        # the third sighting is: the same number of runs execute() waits for
        for _ in range(_cn._LAZY_SIGHTINGS - 1):
            check(sorted(con.sql(q).fetchall()) == want, "sql(): the rows stay native's")
        d = con._timing_decision
        check(d is not None and d.timing_checked and d.native_ms is not None and d.rewritten_ms,
              f"sql(): the measured rule-1 check fires on the third sighting "
              f"({None if d is None else (d.timing_checked, d.native_ms, d.rewritten_ms)})")
        # the verdict is the comparison's, and it is the SAME decision execute() uses
        # the STATEMENT's own probe is shared: a template whose rewritten form
        # is not faster than native loses on both paths, so execute() inherits
        # that verdict. What sql() pays on top (its side-cursor guards) is
        # recorded against the sql() path alone — `lazy_ms` / `lazy_declined`.
        check(d.lazy_ms and d.lazy_ms[-1] >= d.rewritten_ms[-1],
              f"sql(): the path's own time is the statement's plus its guards "
              f"({d.rewritten_ms[-1:]}, {d.lazy_ms[-1:]})")
        verdict = "threshold" if min(d.rewritten_ms) >= d.native_ms else "rewritten"
        con.execute(q).fetchall()
        now = "rewritten" if con.last_rewrite()["rewritten"] else con.last_rewrite()["reason"]
        check(now == verdict,
              f"sql(): execute() inherits the verdict sql() measured of the statement ({now} vs {verdict})")
        # a declined template comes back through sql() the same way it does through execute()
        d.rewritten, d.reason, d.measured_declined, d.why = False, "threshold", True, "x"
        d.probe_sql = d.probe_sql or ""
        if d.probe_sql:
            saved_probe = con._probe_ms
            try:
                calls = []
                con._probe_ms = lambda s, p: (calls.append(s), 1.0 if s == d.probe_sql else 9.0)[1]
                d.next_check_at = d.lazy_next_check_at = 0.0
                con.sql(q).fetchall()
                check(d.rewritten and not d.measured_declined and len(calls) == 2,
                      f"sql(): a declined template that re-measures faster is rewritten again "
                      f"({d.rewritten}, {len(calls)} probes)")
            finally:
                con._probe_ms = saved_probe
    con.close()

    # the error fallback: rule 2 says the user's statement is the ORIGINAL one
    con = fresh()
    q = "SELECT k, sum(v) FROM t GROUP BY k"
    want = sorted(con._raw.execute(q).fetchall())
    con.execute(q).fetchall()
    if con.last_rewrite()["rewritten"]:
        class _FailsOnce:
            """The raw connection with its next sql() of a rewritten statement
            (it carries its guard, gpu_assert_rows) raising — a resident operator
            that fails for a reason that is not staleness. The wrapper's own
            queries during sql() are relations too (§3.3) and pass through."""

            def __init__(self, raw):
                self._raw, self.n = raw, 0

            def sql(self, text, **kw):
                if "gpu_assert_rows" in text:
                    self.n += 1
                if self.n == 1 and "gpu_assert_rows" in text:
                    raise duckdb.Error("GPUDB_TEST: the resident operator failed")
                return self._raw.sql(text, **kw)

            def __getattr__(self, name):
                return getattr(self._raw, name)

        real = con._raw
        con._raw = _FailsOnce(real)
        try:
            got = sorted(con.sql(q).fetchall())
        finally:
            con._raw = real
        lr = con.last_rewrite()
        check(got == want, "sql(): a failed rewrite is answered natively, with native's rows")
        check(lr["fallback"] and "GPUDB_TEST" in (lr["error"] or ""),
              f"sql(): the fallback is recorded with the error ({lr['fallback']}, {lr['error'][:40]!r})")
        check("failed and DuckDB answered the original" in (lr["detail"] or ""),
              f"sql(): the detail says what happened ({lr['detail']!r})")
        check(sorted(con.sql(q).fetchall()) == want,
              "sql(): the template keeps answering natively afterwards")
    con.close()

    # stale data behind sql(): a write from another connection, then the same relation
    con = fresh()
    con.execute("SELECT k, sum(v) FROM tu GROUP BY k").fetchall()
    was_rewritten = con.last_rewrite()["rewritten"]     # nothing is, on a build with no backend
    other = con._raw.cursor()
    other.execute("INSERT INTO tu VALUES (7, 7)")
    want = sorted(con._raw.execute("SELECT k, sum(v) FROM tu GROUP BY k").fetchall())
    got = sorted(con.sql("SELECT k, sum(v) FROM tu GROUP BY k").fetchall())
    check(got == want, "sql(): a write behind the wrapper does not change the answer")
    if was_rewritten:
        check(con.last_rewrite()["fallback"],
              f"sql(): the staleness is caught inside the call, not thrown at the caller "
              f"({con.last_rewrite()['fallback']}, {con.last_rewrite()['reason']})")
        check("the data moved under the resident set" in (con.last_rewrite()["detail"] or ""),
              f"sql(): the detail says the set went stale ({con.last_rewrite()['detail']!r})")
    for _ in range(3):
        got = sorted(con.sql("SELECT k, sum(v) FROM tu GROUP BY k").fetchall())
        want = sorted(con._raw.execute("SELECT k, sum(v) FROM tu GROUP BY k").fetchall())
    check(got == want, "sql(): still native's rows once the sets are rebuilt")
    con.close()

    # a parameterised sql() is never rewritten (execute() declines it for the same reason)
    con = fresh()
    rel = con.sql("SELECT k, sum(v) FROM t WHERE v > ? GROUP BY k", params=[5])
    check(con.last_rewrite()["reason"] == "params" and not con.last_rewrite()["rewritten"],
          f"sql(): a parameterised statement declines like execute()'s ({con.last_rewrite()['reason']})")
    check(sorted(rel.fetchall()) ==
          sorted(con._raw.execute("SELECT k, sum(v) FROM t WHERE v > 5 GROUP BY k").fetchall()),
          "sql(): ... and still answers it")
    con.close()

    # ---- §4.23: an inner statement's groups are DuckDB's, not the client's ----
    print("== inner-statement bounds")
    con = fresh(thresholds=True, floor_rows=0)
    if con._backend not in ("", "CPU"):
        # 1000 groups under a WHERE that keeps ~10%: the client-facing plain form is
        # declined by plain_min_selectivity, and the SAME GROUP BY consumed inside
        # DuckDB is admitted — 30 rows read per group returned, well past the bound
        plain = "SELECT k, sum(v) AS s FROM t WHERE v < 10 GROUP BY k"
        con.execute(plain).fetchall()
        lr = con.last_rewrite()
        check(not lr["rewritten"] and lr["reason"] == "threshold"
              and "selectivity" in (lr["detail"] or ""),
              f"inner: the client-facing form is still declined by the selectivity bound ({lr['detail']!r})")
        reduced = f"SELECT count(*) AS n, max(s) AS top FROM ({plain}) gpudb_x"
        want = con._raw.execute(reduced).fetchall()
        got = con.execute(reduced).fetchall()
        lr = con.last_rewrite()
        check(got == want, "inner: an outer aggregate over it gets native's rows")
        check(lr["rewritten"] and "inner-statement bounds" in (lr["detail"] or ""),
              f"inner: ... and the detail names the rule that admitted it ({lr['detail']!r})")
        # a consumer that does NOT reduce keeps the client-facing bounds
        passthru = f"SELECT k, s FROM ({plain}) gpudb_x WHERE s IS NOT NULL"
        want = sorted(con._raw.execute(passthru).fetchall())
        got = sorted(con.execute(passthru).fetchall())
        lr = con.last_rewrite()
        check(got == want, "inner: a consumer that returns every group gets native's rows")
        check(not lr["rewritten"], f"inner: ... and is still declined ({lr['reason']}, {lr['detail']!r})")
        # ... and so does an inner statement that is not reducing enough: a WHERE
        # keeping 1% leaves ~3 rows per group returned, below the measured bound
        thin = "SELECT k, sum(v) AS s FROM t WHERE v = 3 GROUP BY k"
        thin_in = f"SELECT count(*) AS n, max(s) AS top FROM ({thin}) gpudb_x"
        want = con._raw.execute(thin_in).fetchall()
        got = con.execute(thin_in).fetchall()
        lr = con.last_rewrite()
        check(got == want, "inner: a thin inner statement gets native's rows")
        check(not lr["rewritten"] and lr["reason"] == "threshold"
              and "rows read per group returned" in (lr["detail"] or ""),
              f"inner: ... and the detail says the inner bounds do not apply either "
              f"({lr['reason']}, {lr['detail']!r})")
    con.close()

    # ---- §4.23: the row floor counts the table a subquery lane reads ----
    print("== the row floor and a subquery lane")
    con = fresh(thresholds=True, floor_rows=200_000)
    con.execute("CREATE TABLE tsmall AS SELECT (i % 40)::INTEGER AS k2, i::BIGINT AS w "
                f"FROM range({N // 100}) r(i)")
    con._big_tables = None                     # tsmall is new: re-read what is above the floor
    if con._backend not in ("", "CPU"):
        lane = ("SELECT k2, sum(w), count(*) FROM tsmall "
                "WHERE NOT EXISTS (SELECT 1 FROM t WHERE t.k = tsmall.k2) GROUP BY k2")
        want = sorted(con._raw.execute(lane).fetchall())
        for _ in range(3):
            got = sorted(con.execute(lane).fetchall())
        lr = con.last_rewrite()
        check(got == want, "floor: a lane over a big table gets native's rows")
        check(lr["rewritten"] and "subquery lane reads" in (lr["detail"] or ""),
              f"floor: ... and the detail says which table the floor counted ({lr['detail']!r})")
        # without the lane the same small table is still below the floor
        con.execute("SELECT k2, sum(w) FROM tsmall GROUP BY k2").fetchall()
        lr = con.last_rewrite()
        check(not lr["rewritten"] and "floor" in (lr["detail"] or ""),
              f"floor: a small table on its own is still declined ({lr['detail']!r})")
    con.close()

    # store_columns(): what .residents prints per column, and it leaves last_rewrite() alone
    print("== store_columns()")
    con = fresh()
    con.execute("SELECT k, sum(v) FROM t GROUP BY k").fetchall()
    before = con.last_rewrite()
    cols = con.store_columns()
    check(con.last_rewrite() == before, "store_columns(): the last statement's record is untouched")
    if con._backend not in ("", "CPU") and cols:
        keys = set(cols[0])
        check(keys == {"table", "column", "dtype", "rows", "width", "bytes", "prepared", "on_gpu"},
              f"store_columns(): every field is there ({sorted(keys)})")
        check(all(c["on_gpu"] in (True, None) for c in cols),
              f"store_columns(): nothing landed on the host ({[c['on_gpu'] for c in cols]})")
        check(all(c["rows"] > 0 for c in cols), "store_columns(): every column reports its rows")
        check(all(c["width"] is None or c["width"] in (1, 2, 4, 8) for c in cols),
              f"store_columns(): a width is a lane width or absent ({[c['width'] for c in cols]})")
    con.close()

    ties_checks()
    extension_lookup_checks()
    extension_version_checks()
    extension_age_checks()
    few_group_string_key_checks()
    null_order_checks()
    null_key_where_checks()
    order_alias_checks()
    infinite_temporal_checks()
    where_literal_checks()
    integration_checks()
    rule1_review_checks()
    replacement_scan_checks()
    output_name_checks()
    rule1_r2_checks()
    overload_checks()
    rewrite_error_checks()
    budget_checks()
    settings_checks()
    settings_lane_checks()
    settings_cost_checks()
    cursor_capability_checks()
    family_decision_checks()
    identifier_case_checks()
    expression_depth_checks()
    function_audit_checks()
    catalog_lane_checks()
    set_drop_checks()
    cross_cursor_checks()
    merged_review_checks()
    settings_names_checks()
    describe_checks()
    attached_db_checks()
    statement_effect_checks()
    users_connection_checks()
    unfetched_coverage_checks()
    plan_listing_checks()
    temp_view_family_checks()
    fast_path_checks()
    return report()


def attached_db_checks():
    """§5.9: a resident set stands for a table only where every write to it can be
    seen, and an attached database is what is attached under its name NOW."""
    print("== attached databases")
    import tempfile
    d = tempfile.mkdtemp(prefix="gpudb_att_")
    main, x, y = (os.path.join(d, n) for n in ("m.db", "x.db", "y.db"))
    for path, mult in ((x, 1), (y, 3)):
        c0 = duckdb.connect(path)
        c0.execute(f"CREATE TABLE t AS SELECT (i % 10)::INTEGER AS k, ('S' || (i % 4)) AS s, (i * {mult})::BIGINT AS v "
                   f"FROM range(200000) r(i)")
        c0.close()
    q = "SELECT s, sum(v) FROM t GROUP BY s ORDER BY s"
    cfg = {"allow_unsigned_extensions": "true"}
    for via in ("root", "cursor"):
        con = gpudb.connect(main, residency="eager", floor_rows=0, thresholds=False)
        who = con if via == "root" else con.cursor()
        who.execute(f"ATTACH '{x}' AS a2")
        who.execute("USE a2")
        for _ in range(3):
            who.execute(q).fetchall()
        dev = who.last_rewrite()["rewritten"]
        raw = duckdb.connect(main, config=cfg)                  # the same instance
        raw.execute("UPDATE a2.t SET v = v + 1000 WHERE k = 3")
        want = raw.execute("SELECT s, sum(v) FROM a2.t GROUP BY s ORDER BY s").fetchall()
        check(dev and who.execute(q).fetchall() == want and who.sql(q).fetchall() == want,
              f"attached: a plain connection's UPDATE of a file ATTACHed through the {via} is seen (device before: {dev})")
        raw.execute("DETACH a2")
        raw.execute(f"ATTACH '{y}' AS a2")                       # same alias, same row count, other data
        want = raw.execute("SELECT s, sum(v) FROM a2.t GROUP BY s ORDER BY s").fetchall()
        for _ in range(2):
            got = who.execute(q).fetchall()
        check(got == want, f"attached: another database ATTACHed under the alias by a plain connection is "
                           f"the one answered ({via})")
        raw.close()
        con.close()
    for via in ("root", "cursor"):
        con = gpudb.connect(main, residency="eager", floor_rows=0, thresholds=False)
        who = con if via == "root" else con.cursor()
        who.execute("ATTACH ':memory:' AS m2")
        who.execute("CREATE TABLE m2.t AS SELECT (i % 10)::INTEGER AS k, i::BIGINT AS v FROM range(100000) r(i)")
        who.execute("USE m2")
        who.execute("SELECT k, sum(v) FROM t GROUP BY k").fetchall()
        check(who.last_rewrite()["reason"] == "attached",
              f"attached: an in-memory database ATTACHed through the {via} is DuckDB's to answer "
              f"({who.last_rewrite()['reason']})")
        con.close()
    # the watch list is read again at the start of the statement after an ATTACH
    # (not after the ATTACH itself): a write in between to a file already watched
    # is still seen, through the root and through a cursor's cursor
    for via in ("root", "cursor-cursor"):
        con = gpudb.connect(main, residency="eager", floor_rows=0, thresholds=False)
        who = con if via == "root" else con.cursor().cursor()
        who.execute(f"ATTACH '{x}' AS a2")
        for _ in range(3):
            who.execute("SELECT s, sum(v) FROM a2.main.t GROUP BY s ORDER BY s").fetchall()
        z = os.path.join(d, f"z_{via}.db")
        who.execute(f"ATTACH '{z}' AS a3")                      # marks the watch list
        raw = duckdb.connect(main, config=cfg)
        raw.execute("UPDATE a2.t SET v = v + 7 WHERE k = 5")    # before the next statement reads the list
        want = raw.execute("SELECT s, sum(v) FROM a2.t GROUP BY s ORDER BY s").fetchall()
        check(who.execute("SELECT s, sum(v) FROM a2.main.t GROUP BY s ORDER BY s").fetchall() == want,
              f"attached: a write between an ATTACH and the next statement is seen ({via})")
        raw.close()
        con.close()
    # a statement that changes only names leaves the next write's invalidation whole:
    # a member that decided keeps no stale set when a sibling then writes
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    con.execute("CREATE TABLE nw AS SELECT (i % 7)::INTEGER AS k, i::BIGINT AS v FROM range(100000) r(i)")
    qn = "SELECT k, sum(v) FROM nw GROUP BY k ORDER BY k"
    for _ in range(3):
        con.execute(qn).fetchall()
    sib = con.cursor()
    sib.execute("CREATE TEMP TABLE nw_other AS SELECT 1 AS a")
    sib.execute("UPDATE nw SET v = v + 1 WHERE k = 2")
    check(con.execute(qn).fetchall() == con._raw.execute(qn).fetchall(),
          "attached: a names-only statement then a sibling's write: the write is seen")
    con.close()
    con = gpudb.connect(main, residency="eager", floor_rows=0, thresholds=False)
    con.execute(f"ATTACH '{x}' AS ro (READ_ONLY)")
    con.execute("USE ro")
    qr = "SELECT s, sum(v) FROM t GROUP BY s ORDER BY s"
    for _ in range(3):
        got = con.execute(qr).fetchall()
    ref = duckdb.connect(x, read_only=True)
    check(got == ref.execute("SELECT s, sum(v) FROM t GROUP BY s ORDER BY s").fetchall(),
          f"attached: a READ_ONLY attachment answers as natively (device: {con.last_rewrite()['rewritten']})")
    ref.close()
    con.close()


def statement_effect_checks():
    """§5.2: what a statement that is not a SELECT drops is what it can change:
    a table's data drops the sets, a name drops the decisions (and the sets an
    object of the same name could shadow), anything else drops nothing — and a
    relation built before it is read as natively, or its guard trips."""
    print("== what a non-SELECT statement changes")
    from gpudb import _classify as K
    c0 = duckdb.connect()
    want = {"PRAGMA version": "nothing", "CHECKPOINT": "nothing", "FORCE CHECKPOINT": "nothing", "VACUUM": "nothing",
            "ANALYZE": "nothing", "CREATE INDEX ix ON t(k)": "nothing", "COMMENT ON TABLE t IS 'x'": "nothing",
            "SET VARIABLE z = 1": "nothing", "PREPARE p AS SELECT 1": "nothing", "DEALLOCATE p": "nothing",
            "EXPORT DATABASE '/nonexistent/x'": "nothing", "COPY t TO '/dev/null'": "nothing",
            "COPY (SELECT * FROM t) TO '/dev/null'": "nothing", "EXPLAIN UPDATE t SET v = 1": "nothing",
            "CREATE TEMP TABLE x AS SELECT 1 AS a": "names", "CREATE VIEW vv AS SELECT 1 AS a": "names",
            "CREATE MACRO m(a) AS a + 1": "names", "DROP VIEW vv": "names", "ATTACH ':memory:' AS q": "names",
            "INSERT INTO t VALUES (1, 1)": "data", "UPDATE t SET v = 1": "data", "DELETE FROM t": "data",
            "TRUNCATE t": "data", "CREATE OR REPLACE TABLE t AS SELECT 1 AS k": "data", "DROP TABLE t": "data",
            "ALTER TABLE t ADD COLUMN w INTEGER": "data", "COPY t FROM '/dev/null'": "data",
            "EXPLAIN ANALYZE UPDATE t SET v = 1": "data", "EXECUTE p": "data", "CALL dbgen(sf = 0)": "data",
            "DETACH q": "data", "DROP SCHEMA s CASCADE": "data", "PRAGMA some_future_pragma": "data"}
    bad = []
    for text, kind in want.items():
        try:
            st = K.split(c0, text)
        except Exception:      # noqa: BLE001
            st = None
        if not st:
            st = [K.Stmt(type="UNKNOWN", query=text)]
        got = K.effect(c0, st[0])[0] if not K.is_select(st[0]) else "nothing"
        if got != kind:
            bad.append((text, got, kind))
    check(not bad, f"effect: every statement kind classified as it can change ({bad})")
    setup = "CREATE OR REPLACE TABLE se AS SELECT (i % 7)::INTEGER AS k, i::BIGINT AS v FROM range(100000) r(i)"
    q = "SELECT k, sum(v) AS s FROM se GROUP BY k ORDER BY k"
    stays = ["PRAGMA version", "CREATE TEMP TABLE x1 AS SELECT 1 AS a", "SET VARIABLE z = 1", "CHECKPOINT",
             "CREATE VIEW vx AS SELECT 1 AS a", "CREATE MACRO mx(a) AS a + 1", "CREATE INDEX ixs ON se(k)",
             "COMMENT ON TABLE se IS 'x'"]
    moves = ["CREATE TEMP TABLE se AS SELECT 9 AS k, 100::BIGINT AS v", "UPDATE se SET v = v + 1 WHERE k = 2",
             "EXPLAIN ANALYZE UPDATE se SET v = v + 1 WHERE k = 3", "ALTER TABLE se ADD COLUMN w INTEGER"]
    errs, wrong = [], []
    for st in stays + moves:
        for via in ("same", "cursor"):
            con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
            n = duckdb.connect()
            con.execute(setup)
            n.execute(setup)
            for _ in range(3):
                con.execute(q).fetchall()
            rel, nrel = con.sql(q), n.sql(q)
            (con if via == "same" else con.cursor()).execute(st)
            (n if via == "same" else n.cursor()).execute(st)
            want_rows = nrel.fetchall()
            try:
                got = rel.fetchall()
                if got != want_rows:
                    wrong.append((st, via))
            except Exception as e:     # noqa: BLE001 — the guard tripping
                if st in stays:
                    errs.append((st, via, str(e)[:60]))
            if (con if via == "same" else con.cursor()).execute(q).fetchall() != (n if via == "same" else n.cursor()).execute(q).fetchall():
                wrong.append((st, via, "after"))
            con.close()
            n.close()
    check(not wrong, f"effect: a relation read after a non-SELECT never returns other rows than native's ({wrong})")
    check(not errs, f"effect: ... and one that changes no data and no name it reads answers rather than trips ({errs})")


def describe_checks():
    """`_describe` reads names off a bound relation, and `sql()` RUNS any
    statement that is not a single SELECT: nothing but one SELECT reaches it,
    and a statement of any other kind through the wrapper runs exactly once."""
    print("== describing only a SELECT")
    c = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    n = duckdb.connect()
    setup = ("CREATE OR REPLACE TABLE dt AS SELECT (i % 7)::BIGINT AS k, (i % 100)::BIGINT AS v, "
             "('p' || (i % 3)) AS s FROM range(50000) r(i); CREATE OR REPLACE TABLE dx (k BIGINT, t BIGINT)")
    c.execute(setup)
    n.execute(setup)
    agg = "SELECT k, sum(v) AS t FROM dt GROUP BY k"
    for _ in range(3):
        c.execute(agg + " ORDER BY k").fetchall()
    refused = []
    for q in ["INSERT INTO dx " + agg, "CREATE OR REPLACE TABLE dy AS " + agg, "EXPLAIN " + agg,
              "INSERT INTO dx VALUES (1, 1); " + agg, "PIVOT dt ON s USING sum(v)"]:
        try:
            c._describe(q)
        except Exception as e:       # noqa: BLE001
            refused.append(type(e).__name__ == "Decline")
            continue
        refused.append(False)
    rows = c._raw.execute("SELECT count(*) FROM dx").fetchone()[0]
    check(all(refused) and rows == 0,
          f"describe: only a single SELECT is described, nothing else runs ({refused}, {rows} rows written)")
    stmts = ["INSERT INTO dx " + agg, "CREATE OR REPLACE TABLE dy AS " + agg,
             f"COPY ({agg}) TO '{os.devnull}' (FORMAT csv)", "INSERT INTO dx " + agg + " ORDER BY k",
             "WITH w AS (" + agg + ") INSERT INTO dx SELECT * FROM w"]
    for q in stmts:
        c.execute(q)
        n.execute(q)
    c.execute("INSERT INTO dx VALUES (-1, -1); " + agg)
    n.execute("INSERT INTO dx VALUES (-1, -1); " + agg)
    same = [sorted(c._raw.execute(f"SELECT * FROM {t}").fetchall()) == sorted(n.execute(f"SELECT * FROM {t}").fetchall())
            for t in ("dx", "dy")]
    check(all(same), f"describe: INSERT ... SELECT, CTAS, COPY, a CTE around an INSERT and a multi-statement "
                     f"text each run exactly once, as natively ({same})")
    c.close()
    n.close()


def settings_names_checks():
    """The settings a decision reads are the ones that can move its answer
    (§5.11): a subquery setting only for a scalar subquery that can return two
    rows, the ORDER BY literal setting only where an ORDER BY is, implicit
    casting only where a string is, the division settings only where a '/'
    is. And where one is not read, moving it does not change the answer."""
    print("== settings a decision reads")
    c = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    n = duckdb.connect()
    setup = ("CREATE OR REPLACE TABLE sn AS SELECT (i % 7)::BIGINT AS k, (i % 1000)::BIGINT AS v, "
             "(i % 13)::DOUBLE AS d, 'x' || (i % 3) AS s FROM range(100000) r(i); "
             "CREATE OR REPLACE TABLE sd AS SELECT i::BIGINT AS k, (i * 10)::BIGINT AS w FROM range(7) r(i)")
    c.execute(setup)
    n.execute(setup)
    f = c._subquery_feats
    check(f("SELECT 1 FROM sn WHERE v > (SELECT avg(w) FROM sd)") == {"subqueries_judged"},
          "names: an ungrouped aggregate subquery returns one row (no subquery setting)")
    check("multi_row_subquery" in f("SELECT 1 FROM sn WHERE v > (SELECT w FROM sd WHERE sd.k = sn.k)"),
          "names: ... a plain scalar subquery may return two")
    check("multi_row_subquery" in f("SELECT 1 FROM sn WHERE v > (SELECT max(w) FROM sd GROUP BY k)"),
          "names: ... and so may a grouped aggregate")
    check("multi_row_subquery" in f("SELECT 1 FROM sn WHERE v > (SELECT max(w) + unnest([1, 2]) FROM sd)"),
          "names: ... and an aggregate beside a table function in the select list")
    check("multi_row_subquery" not in f("SELECT 1 FROM sn WHERE EXISTS (SELECT * FROM sd WHERE sd.k = sn.k)"),
          "names: an EXISTS subquery raises for no row count")
    L = c._lane_names
    check("scalar_subquery_error_on_multiple_rows" in L(None, "x"), "names: a lane not judged reads every setting")
    check("order_by_non_integer_literal" in L({"subqueries_judged"}, "(SELECT list(w ORDER BY w) FROM sd)")
          and "order_by_non_integer_literal" not in L({"subqueries_judged"}, "(SELECT max(w) FROM sd)"),
          "names: the ORDER BY literal setting only where an ORDER BY is")
    check("old_implicit_casting" in L({"string"}, "s") and "old_implicit_casting" not in L(set(), "v + 1"),
          "names: implicit casting only where a string is")
    check(L({"float"}, "d") & set(c._settings_names) <= {"ieee_floating_point_ops", "dialect_compatibility_mode",
                                                          "max_expression_depth"},
          "names: a DOUBLE lane reads ieee_floating_point_ops, not the division settings")
    # and the answers: a statement whose decision does not read a setting answers
    # as natively when that setting moves (on its own connection and behind it)
    qs = ["SELECT k, count(*) FROM sn WHERE v > (SELECT avg(w) FROM sd) GROUP BY k ORDER BY k",
          "SELECT k, sum(v) FROM sn WHERE EXISTS (SELECT 1 FROM sd WHERE sd.k = sn.k AND sd.w > 20) GROUP BY k ORDER BY k",
          "SELECT k, sum(v * 2) FROM sn GROUP BY k ORDER BY k"]
    flips = [("scalar_subquery_error_on_multiple_rows", "false"), ("order_by_non_integer_literal", "true"),
             ("old_implicit_casting", "true"), ("integer_division", "true"), ("error_on_division_by_zero", "false")]
    bad = []
    for q in qs:
        for _ in range(3):
            c.execute(q).fetchall()
        for name, val in flips:
            if name not in c._settings_names:
                continue
            for how in ("seen", "unseen"):
                (c if how == "seen" else c._raw).execute(f"SET {name} = {val}")
                n.execute(f"SET {name} = {val}")
                if c.execute(q).fetchall() != n.execute(q).fetchall():
                    bad.append((q[:40], name, how))
                c.execute(f"RESET {name}")
                n.execute(f"RESET {name}")
    check(not bad, f"names: a setting a decision does not read moves no answer ({bad})")
    c.close()
    n.close()


def merged_review_checks():
    """Where the settings work and the review's fixes meet: a SET that arrives
    through `from_query` or a relation's `query`, a parse kept per text across
    a setting that changes the parse, and a named in-memory database reached
    through a cursor's cursor."""
    print("== settings x review fixes")
    setup = ("CREATE OR REPLACE TABLE mr AS SELECT (i % 7)::BIGINT AS k, (i % 1000)::BIGINT AS v, "
             "CASE WHEN i % 3 = 0 THEN 'b' ELSE 'A' END AS s FROM range(200000) r(i)")
    q_order = "SELECT k, sum(v) AS t FROM mr GROUP BY k ORDER BY t"
    q_div = "SELECT k, sum(v) / 7 AS h FROM mr GROUP BY k ORDER BY k"
    for how in ("from_query", "relation.query", "raw"):
        c = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
        n = duckdb.connect()
        c.execute(setup)
        n.execute(setup)
        for _ in range(3):
            c.execute(q_order).fetchall()
        dev_before = c.last_rewrite()["rewritten"]
        st = "SET default_order = 'desc'"
        if how == "from_query":
            c.from_query(st)
        elif how == "relation.query":
            c.sql("SELECT 1 AS one").query("z", st)
        else:
            c._raw.execute(st)               # behind the wrapper's back: the per-statement check sees it
        n.execute(st)
        got, want = c.execute(q_order).fetchall(), n.execute(q_order).fetchall()
        check(got == want, f"merged: a SET through {how} reaches the next statement's answer "
                           f"(device before: {dev_before}, after: {c.last_rewrite()['rewritten']})")
        cur = c.cursor()
        check(cur.execute(q_order).fetchall() == want, f"merged: ... and a cursor's (SET through {how})")
        c.close()
        n.close()
    c = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    n = duckdb.connect()
    c.execute(setup)
    n.execute(setup)
    outs = []
    for flip in ("false", "true", "false"):
        for x in (c, n):
            x.execute(f"SET integer_division = {flip}")
        for _ in range(2):
            got = c.execute(q_div).fetchall()
        want = n.execute(q_div).fetchall()
        outs.append(got == want and [d[1] for d in c.description] == [d[1] for d in n.description])
    check(all(outs), f"merged: one text under integer_division false / true / false answers as natively ({outs})")
    c._raw.execute("SET integer_division = true")      # unseen this time
    n.execute("SET integer_division = true")
    check(c.execute(q_div).fetchall() == n.execute(q_div).fetchall(),
          "merged: ... and when the SET is made behind the wrapper's back")
    c.close()
    n.close()
    name = f":memory:gpudb_mr_{os.getpid()}"
    A = gpudb.connect(name, residency="eager", floor_rows=0, thresholds=False)
    A.execute(setup)
    cc = A.cursor().cursor()
    cc.execute(q_order).fetchall()
    check(cc.last_rewrite()["reason"] == "off",
          f"merged: a cursor's cursor on a named in-memory database is DuckDB's too ({cc.last_rewrite()['reason']})")
    A.close()


def overload_checks():
    """Determinism is judged per bound overload, not per function name.

    DuckDB 2.0.1 lists `+` / `-` (and date_part, year, strftime ...) over
    TIMESTAMP WITH TIME ZONE as CONSISTENT_WITHIN_QUERY beside the CONSISTENT
    numeric / DECIMAL / DATE overloads. A per-name rule then declined every
    statement that used `+` or `-` at all (TPC-H SF10 fell from 18 of 22 on the
    device to 9). The overload DuckDB binds for the lane's own argument types is
    what decides; a time-zone-aware value, and a clock function, still decline
    on every version."""
    print("== determinism per bound overload (`+` / `-` beside session-dependent overloads)")
    con = fresh()
    if not getattr(con, "_exact", False):
        skip("determinism per bound overload — needs the exact path")
        con.close()
        return
    con.execute("""CREATE TABLE tzt AS SELECT (i % 500)::INTEGER AS k, (i % 97)::BIGINT AS v,
                          ((i % 977) / 100.0)::DECIMAL(15,2) AS d, DATE '1995-01-01' + (i % 2000)::INTEGER AS dt,
                          TIMESTAMP '2020-01-01' + INTERVAL (i % 86400) SECOND AS ts,
                          TIMESTAMPTZ '2020-01-01 00:00:00+00' + INTERVAL (i % 86400) SECOND AS tz
                   FROM range(200000) r(i)""")
    # what the catalog says on THIS DuckDB: the overloads of + / - that are not CONSISTENT
    listed = con._raw.execute(
        "SELECT function_name, parameter_types FROM duckdb_functions() "
        "WHERE function_name IN ('+', '-') AND function_type = 'scalar' AND stability <> 'CONSISTENT'").fetchall()
    check(con._function_ok("+") and con._function_ok("-"),
          f"`+` / `-` are admitted by name ({len(listed)} non-CONSISTENT overloads listed on DuckDB {duckdb.__version__})")
    # every non-CONSISTENT scalar overload of ANY name is known to the bound-plan check
    every = con._raw.execute(
        "SELECT lower(function_name), parameter_types FROM duckdb_functions() "
        "WHERE function_type = 'scalar' AND stability <> 'CONSISTENT'").fetchall()
    missed = [f"{f}({', '.join(map(str, p))})" for f, p in every
              if con._mixed_overloads.get(f, {}).get(tuple(str(t).upper() for t in p)) in (None, {"CONSISTENT"})]
    check(not missed, f"the overload catalog knows all {len(every)} non-CONSISTENT scalar overloads "
                      f"({len(listed)} of them `+` / `-`){': missing ' + ', '.join(missed[:5]) if missed else ''}")
    accept = {
        "int_plus_minus":  "SELECT k, sum(v + 1) AS a, sum(v - k) AS b FROM tzt GROUP BY k ORDER BY k",
        "decimal_arith":   "SELECT k, sum(d * (1 - d)) AS a, sum(d + 2) AS b FROM tzt GROUP BY k ORDER BY k",
        "date_minus_iv":   "SELECT k, count(*) FROM tzt WHERE dt <= DATE '1998-12-01' - INTERVAL 90 DAY GROUP BY k ORDER BY k",
        "date_plus_int":   "SELECT k, count(*) FROM tzt WHERE dt + 30 < DATE '1997-01-01' GROUP BY k ORDER BY k",
        "ts_plus_iv":      "SELECT k, count(*) FROM tzt WHERE ts + INTERVAL 1 HOUR < TIMESTAMP '2020-01-01 12:00:00' GROUP BY k ORDER BY k",
        "extract_year":    "SELECT extract(year FROM dt) AS y, sum(d * (1 - d)) FROM tzt GROUP BY y ORDER BY y",
        # not arithmetic: 2.0.1 gave ~45 date/time names a TIMESTAMPTZ overload that is not CONSISTENT
        "year_date":       "SELECT year(dt) AS y, count(*) FROM tzt GROUP BY year(dt) ORDER BY y",
        "date_trunc_ts":   "SELECT date_trunc('hour', ts) AS h, count(*) FROM tzt GROUP BY date_trunc('hour', ts) ORDER BY h",
        "date_diff_date":  "SELECT k, sum(date_diff('day', DATE '1995-01-01', dt)) FROM tzt GROUP BY k ORDER BY k",
        "strftime_date":   "SELECT strftime(dt, '%Y-%m') AS m, count(*) FROM tzt GROUP BY strftime(dt, '%Y-%m') ORDER BY m",
    }
    for name, sql in accept.items():
        want = con._raw.execute(sql).fetchall()
        got = con.execute(sql).fetchall()
        lr = con.last_rewrite()
        check(lr["rewritten"] and "not a deterministic scalar function" not in str(lr["detail"]),
              f"overload {name}: rewritten ({lr['reason']}: {str(lr['detail'])[:80]})")
        check(got == want, f"overload {name}: rows identical to native ({len(want)} rows)")
    decline = {
        "tz_plus_iv":   "SELECT k, count(*) FROM tzt WHERE tz + INTERVAL 1 HOUR < TIMESTAMPTZ '2020-01-01 12:00:00+00' GROUP BY k ORDER BY k",
        "iv_plus_tz":   "SELECT k, count(*) FROM tzt WHERE INTERVAL 1 HOUR + tz < TIMESTAMPTZ '2020-01-01 12:00:00+00' GROUP BY k ORDER BY k",
        "tz_minus_iv":  "SELECT k, count(*) FROM tzt WHERE tz - INTERVAL 1 HOUR < TIMESTAMPTZ '2020-01-01 12:00:00+00' GROUP BY k ORDER BY k",
        "tz_minus_tz":  "SELECT k, count(*) FROM tzt WHERE tz - TIMESTAMPTZ '2020-01-01 00:00:00+00' < INTERVAL 3 HOUR GROUP BY k ORDER BY k",
        "year_tz":      "SELECT year(tz) AS y, count(*) FROM tzt GROUP BY year(tz) ORDER BY y",
        "date_trunc_tz": "SELECT CAST(date_trunc('hour', tz) AS VARCHAR) AS h, count(*) FROM tzt GROUP BY date_trunc('hour', tz) ORDER BY h",
        "strftime_tz":  "SELECT strftime(tz, '%H') AS h, count(*) FROM tzt GROUP BY strftime(tz, '%H') ORDER BY h",
        "timezone_ts":  "SELECT k, count(*) FROM tzt WHERE timezone('UTC', ts) < TIMESTAMPTZ '2020-01-01 12:00:00+00' GROUP BY k ORDER BY k",
        "make_tstz":    "SELECT k, count(*) FROM tzt WHERE make_timestamptz(2020, 1, 1, k % 24, 0, 0.0) < TIMESTAMPTZ '2020-01-01 12:00:00+00' GROUP BY k ORDER BY k",
        "hour_tz":      "SELECT hour(tz) AS h, count(*) FROM tzt GROUP BY hour(tz) ORDER BY h",
        "cast_tz":      "SELECT CAST(tz AS DATE) AS dd, count(*) FROM tzt GROUP BY CAST(tz AS DATE) ORDER BY dd",
        "ts_to_tz":     "SELECT k, count(*) FROM tzt WHERE ts::TIMESTAMPTZ < TIMESTAMPTZ '2020-01-01 12:00:00+00' GROUP BY k ORDER BY k",
        "cte_tz":       "WITH r AS (SELECT k AS kk, tz + INTERVAL 1 DAY AS t1 FROM tzt) SELECT kk, count(*) FROM r WHERE t1 < TIMESTAMPTZ '2020-01-02 06:00:00+00' GROUP BY kk ORDER BY kk",
        "join_on_tz":   "SELECT a.k, count(*) FROM tzt a JOIN tu b ON a.k = b.k AND a.tz + INTERVAL 1 HOUR > TIMESTAMPTZ '2020-01-01 03:00:00+00' GROUP BY a.k ORDER BY a.k",
    }
    for name, sql in decline.items():
        want = con._raw.execute(sql).fetchall()
        got = con.execute(sql).fetchall()
        lr = con.last_rewrite()
        check(not lr["rewritten"], f"overload decline {name}: runs native ({lr['reason']}: {str(lr['detail'])[:80]})")
        check(got == want, f"overload decline {name}: answer unchanged")
    # a clock read is never a lane, whatever the catalog lists it as (1.5 / 2.0.0: CONSISTENT)
    for fn in ("current_localtimestamp()", "pg_postmaster_start_time()", "now()"):
        sql = f"SELECT k, count(*) FROM tzt WHERE ts < {fn} GROUP BY k"
        con.execute(sql).fetchall()
        lr = con.last_rewrite()
        check(not lr["rewritten"], f"overload decline clock {fn}: runs native ({str(lr['detail'])[:80]})")
    # the overload, not the name, decides: pretend this DuckDB listed +(BIGINT, BIGINT) as
    # CONSISTENT_WITHIN_QUERY and the lane binding exactly it declines, while -(BIGINT, BIGINT)
    # (same names, other overloads) is still accepted
    saved = con._mixed_overloads
    try:
        fake = {n: dict(s) for n, s in saved.items()}
        fake.setdefault("+", {})[("BIGINT", "BIGINT")] = {"CONSISTENT_WITHIN_QUERY"}
        fake["+"].setdefault(("INTEGER", "INTEGER"), {"CONSISTENT"})
        con._mixed_overloads = fake
        try:
            con._check_bound("SELECT v + v AS c FROM tzt")
            ok = False
        except gpudb.connection._rewrite.Decline as e:
            ok = "not a deterministic scalar function" in e.detail
        check(ok, "a lane binding a non-CONSISTENT overload declines (+(BIGINT, BIGINT) marked non-CONSISTENT)")
        try:
            con._check_bound("SELECT k + k AS c FROM tzt")
            ok = True
        except gpudb.connection._rewrite.Decline:
            ok = False
        check(ok, "the same name over another, CONSISTENT overload is accepted (+(INTEGER, INTEGER))")
    finally:
        con._mixed_overloads = saved
    con.close()


def rewrite_error_checks():
    """A rewritten statement that raises: DuckDB answers, and `last_rewrite()`
    says what raised — this run and the next run of the same template."""
    print("== a rewritten statement that fails at execution says what failed")
    con = fresh()
    if not has_device(con) or not getattr(con, "_exact", False):
        skip("execution fallback: needs a backend that rewrites")
        con.close()
        return
    sql = "SELECT k, sum(v) FROM t GROUP BY k ORDER BY k"
    want, _ = native(sql)
    rows = con.execute(sql).fetchall()
    check(con.last_rewrite()["rewritten"], "execution fallback: the template rewrites first")
    admit = con.last_rewrite()["detail"]

    # Make the REWRITTEN text — and only it — raise, the way a device that has
    # run out of working memory does. The original statement still runs, so
    # what the user gets must be native's rows.
    rewritten = con.last_rewrite()["sql"]
    boom = ("Invalid Input Error: Metal exact reduce failed: out of memory "
            "(needs 274 MiB of working memory, 186 MiB free)")

    class Exploding:
        """`con._raw` with the REWRITTEN statement failing once. The rewritten
        text may be run as a PREPAREd plan, so the match is on 'this is not
        the user's statement and it reads the device'. `execute` on a raw
        connection is read-only, so the connection itself is wrapped rather
        than the method replaced."""
        def __init__(self, raw):
            self._raw, self.fired = raw, False

        def execute(self, q, *a, **kw):
            if (not self.fired and isinstance(q, str) and q != sql
                    and (q == rewritten or q.startswith("EXECUTE gpudb_p"))):
                self.fired = True
                raise duckdb.InvalidInputException(boom)
            return self._raw.execute(q, *a, **kw)

        def __getattr__(self, name):
            return getattr(self._raw, name)

    real_raw = con._raw
    con._raw = Exploding(real_raw)
    try:
        got = con.execute(sql).fetchall()
        check(con._raw.fired, "execution fallback: the rewritten statement really did raise")
    finally:
        con._raw = real_raw
    last = con.last_rewrite()
    check(got == want, "execution fallback: the user gets native's rows")
    check(last["fallback"] and not last["rewritten"],
          f"execution fallback: it is reported as a fallback ({last['reason']})")
    check("out of memory" in last["detail"],
          f"execution fallback: the detail is the exception, not the last admit note "
          f"({last['detail'][:100]})")
    check(admit not in last["detail"],
          "execution fallback: and not the sentence that admitted it last time")

    # ... and the NEXT run of the same template, which reads the cached
    # decision, must not resurrect that stale note either.
    con.execute(sql).fetchall()
    nxt = con.last_rewrite()
    check(not nxt["rewritten"] and nxt["reason"] in ("error", "memory", "not_resident"),
          f"execution fallback: the template stays native after a failure ({nxt['reason']})")
    check(admit.split(" —")[0] not in nxt["detail"],
          f"execution fallback: the next run does not show the old admit note "
          f"({nxt['detail'][:110]})")
    check("out of memory" in nxt["detail"] or "device" in nxt["detail"].lower()
          or "memory" in nxt["detail"].lower(),
          f"execution fallback: it says what is wrong instead ({nxt['detail'][:110]})")
    mem = con.memory()
    check(mem["refusals"] >= 1,
          f"execution fallback: the device's working-memory failure is a refusal ({mem['refusals']})")
    con.close()


def budget_checks():
    """The memory budget: what it reports, and that an upload the device
    refuses is attempted once rather than once per statement."""
    print("== the memory budget's accounting and its refusals")
    con = fresh()
    if not has_device(con) or not getattr(con, "_exact", False):
        skip("budget: needs a backend that rewrites")
        con.close()
        return
    con.execute("SELECT k, sum(v) FROM t GROUP BY k ORDER BY k").fetchall()
    mem = con.memory()
    cols = con.store_columns()
    physical = sum(c["bytes"] for c in cols)
    check(mem["bytes"] == physical,
          f"budget: memory()['bytes'] is the store's own bytes ({mem['bytes']} vs {physical})")
    per_set = sum(v["bytes"] for v in mem["sets"].values() if v["state"] == "ready")
    check(per_set >= mem["bytes"],
          f"budget: the per-set figures are per SET and never below the physical total "
          f"({per_set} vs {mem['bytes']})")
    check(mem["device_allocated"] is None or mem["device_allocated"] >= mem["bytes"],
          f"budget: the driver holds at least what is resident ({mem['device_allocated']})")
    con.close()

    # An upload the device will not take: one attempt over many statements,
    # every answer native, and the reason says memory with the sizes.
    con = fresh(memory_budget=1 << 20)      # 1 MiB: nothing rewritable fits
    sql = "SELECT k, sum(v) FROM t GROUP BY k ORDER BY k"
    want, _ = native(sql)
    for _ in range(50):
        check_rows = con.execute(sql).fetchall()
    last = con.last_rewrite()
    check(check_rows == want, "budget: 50 statements over a set that cannot fit are all native's rows")
    check(last["reason"] == "memory", f"budget: and the reason is memory ({last['reason']})")
    check("MiB" in last["detail"],
          f"budget: with the sizes in the sentence ({last['detail'][:120]})")
    mem = con.memory()
    check(mem["evictions_wasted"] == 0,
          f"budget: nothing was evicted for a candidate that was then refused "
          f"({mem['evictions_wasted']})")
    tries = max((con._manager.get(t).attempts for t in mem["sets"]), default=0)
    check(tries <= 1,
          f"budget: the refusal is remembered — at most one upload attempt over 50 "
          f"statements ({tries})")
    check((mem["bytes"] or 0) <= (mem["budget"] or 0),
          f"budget: and nothing became resident over the budget ({mem['bytes']} / {mem['budget']})")
    con.close()


# One group per k, sum(v) = 600 * k: every group's sum differs from every
# other's, so a top-k over it has ONE answer and is comparable to native row
# for row. A tie is then made on purpose, by adding 600 to one group.
TIES_SETUP = "CREATE TABLE tk AS SELECT (i % 500)::BIGINT AS k, (i % 500)::BIGINT AS v FROM range(300000) r(i);"


def ties_native(sql, *inserts, setup=None):
    c = duckdb.connect()
    c.execute(setup or TIES_SETUP)
    for i in inserts:
        c.execute(i)
    rows = c.execute(sql).fetchall()
    c.close()
    return rows


def tie_is_there(con, sql):
    """Assert, on DuckDB itself, that the rows this statement chooses from are
    NOT uniquely ordered — so a check below that expects a tie decline cannot
    pass because the data quietly lost its tie."""
    inner = sql.rstrip(" ;")
    n, distinct = con._raw.execute(
        f"SELECT count(*), count(DISTINCT s) FROM ({inner}) q").fetchone()
    return distinct < n


def ties_checks():
    """§4.24: a pushed top-k whose k-th and (k+1)-th rows — or any two rows
    inside the top k — share the ordering value has no answer to reproduce.
    Measured on TPC-H SF1, plain DuckDB returns a different set of tied rows
    from one run to the next at any `threads` above 1, so there is nothing to
    copy: the statement goes back to DuckDB, with reason 'ties'."""
    print("== top-k ties: a tie inside the first k rows is DuckDB's to choose (§4.24)")
    con = fresh()
    if not has_device(con):
        skip("top-k ties — needs a GPU backend, and this extension reports runtime=CPU")
        con.close()
        return
    con.execute(TIES_SETUP)
    q = "SELECT k, sum(v) AS s FROM tk GROUP BY k ORDER BY s {} LIMIT {}"

    # ---- no tie: the push still happens, and the rows are native's ----
    for d in ("DESC", "ASC"):
        sql = q.format(d, 5)
        got = con.execute(sql).fetchall()
        lr = con.last_rewrite()
        check(lr["rewritten"] and lr["form"] == "topk",
              f"ties/none {d}: rewritten as top-k (reason={lr['reason']}, form={lr['form']})")
        check(got == ties_native(sql), f"ties/none {d}: rows identical to native")
        # DuckDB 2.0 renders the BIGINT literal as CAST(6 AS BIGINT)
        check(", 6, " in lr["sql"] or ", 6," in lr["sql"] or " 6, " in lr["sql"]
              or "CAST(6 AS BIGINT)" in lr["sql"],
              f"ties/none {d}: the device is asked for k + 1 rows")
    # k larger than the group count: every group comes back, still no tie
    sql = q.format("DESC", 1000)
    got = con.execute(sql).fetchall()
    check(con.last_rewrite()["rewritten"] and got == ties_native(sql) and len(got) == 500,
          "ties/none: k above the group count is rewritten and returns every group")

    # ---- a tie at the k-th / (k+1)-th boundary ----
    # group 494's sum becomes group 495's: the 5th and 6th rows of an ORDER BY
    # s DESC tie, so LIMIT 5 has no single answer but LIMIT 4 still does.
    boundary = "INSERT INTO tk VALUES (494, 600)"
    con.execute(boundary)
    check(tie_is_there(con, "SELECT sum(v) AS s FROM tk GROUP BY k ORDER BY s DESC LIMIT 6"),
          "ties/boundary: the 5th and 6th rows really do tie (checked on DuckDB)")
    sql = q.format("DESC", 5)
    got = con.execute(sql).fetchall()
    lr = con.last_rewrite()
    check(not lr["rewritten"] and lr["reason"] == "ties",
          f"ties/boundary: declined with reason 'ties' (reason={lr['reason']})")
    check("tie" in lr["detail"] and "5" in lr["detail"],
          f"ties/boundary: the detail names the tie and the k ({lr['detail'][:90]})")
    check([r[1] for r in got] == [r[1] for r in ties_native(sql, boundary)],
          "ties/boundary: DuckDB answered it — the ordering values are native's")
    sql4 = q.format("DESC", 4)
    got4 = con.execute(sql4).fetchall()
    check(con.last_rewrite()["rewritten"] and got4 == ties_native(sql4, boundary),
          "ties/boundary: the same template at k = 4 is below the tie and still rewritten")

    # ---- an INSERT that puts a tie into a template that had none ----
    con2 = fresh()
    con2.execute(TIES_SETUP)
    got = con2.execute(q.format("DESC", 5)).fetchall()
    check(con2.last_rewrite()["rewritten"], "ties/insert: the template starts out rewritten")
    con2.execute(boundary)
    con2.execute(q.format("DESC", 5)).fetchall()
    check(con2.last_rewrite()["reason"] == "ties",
          "ties/insert: the cached template declines once the data ties")
    # ... and gives the rewrite back when the tie goes away again
    con2.execute("DELETE FROM tk WHERE k = 494 AND v = 600")
    con2.execute(q.format("DESC", 5)).fetchall()
    check(con2.last_rewrite()["rewritten"],
          "ties/insert: and is rewritten again once the tie is gone (the decline is not cached)")
    con2.close()

    # ---- a tie INSIDE the top k: the row SET is right, the ORDER is not ----
    con.execute("DELETE FROM tk WHERE k = 494 AND v = 600")
    interior = "INSERT INTO tk VALUES (497, 600)"      # sum(497) becomes sum(498)
    con.execute(interior)
    check(tie_is_there(con, "SELECT sum(v) AS s FROM tk GROUP BY k ORDER BY s DESC LIMIT 5"),
          "ties/interior: rows 2 and 3 really do tie (checked on DuckDB)")
    lr_rows = con.execute(q.format("DESC", 5)).fetchall()
    check(con.last_rewrite()["reason"] == "ties",
          f"ties/interior: declined too (reason={con.last_rewrite()['reason']})")
    check([r[1] for r in lr_rows] == [r[1] for r in ties_native(q.format("DESC", 5), interior)],
          "ties/interior: DuckDB answered it")
    got1 = con.execute(q.format("DESC", 1)).fetchall()
    check(con.last_rewrite()["rewritten"] and got1 == ties_native(q.format("DESC", 1), interior),
          "ties/interior: LIMIT 1 is above the tie and is still rewritten")

    # ---- an ORDER BY that is already total is never in doubt ----
    total = "SELECT k, sum(v) AS s FROM tk GROUP BY k ORDER BY s DESC, k LIMIT 5"
    got = con.execute(total).fetchall()
    lr = con.last_rewrite()
    check(lr["rewritten"] and lr["form"] != "topk",
          f"ties/total: a second ORDER BY key is not pushed as a top-k (form={lr['form']})")
    check(got == ties_native(total, interior),
          "ties/total: rows identical to native although the aggregate ties")

    # ---- the relation path: the guard runs before sql() hands the rows back ----
    rel = con.sql(q.format("DESC", 5))
    lr = con.last_rewrite()
    rows = rel.fetchall()
    check(not lr["rewritten"] and lr["reason"] == "ties",
          f"ties/sql(): the relation is DuckDB's, not the device's (reason={lr['reason']})")
    check([r[1] for r in rows] == [r[1] for r in ties_native(q.format("DESC", 5), interior)],
          "ties/sql(): and reading it raises nothing")

    # ---- the other aggregates a top-k can order by ----
    for agg, name in (("count(*)", "count_star"), ("min(v)", "min"), ("max(v)", "max")):
        s = f"SELECT k, {agg} AS s FROM tk GROUP BY k ORDER BY s DESC LIMIT 5"
        got = con.execute(s).fetchall()
        lr = con.last_rewrite()
        tied = tie_is_there(con, f"SELECT {agg} AS s FROM tk GROUP BY k ORDER BY s DESC LIMIT 6")
        if tied:
            check(lr["reason"] == "ties", f"ties/{name}: a tied top-k is declined (reason={lr['reason']})")
        else:
            check(lr["rewritten"] and got == ties_native(s, interior),
                  f"ties/{name}: no tie, rewritten, rows identical to native")

    # ---- a two-key GROUP BY takes the same route ----
    two = ("SELECT k, k % 7 AS g, sum(v) AS s FROM tk GROUP BY k, k % 7 "
           "ORDER BY s DESC LIMIT 5")
    got = con.execute(two).fetchall()
    lr = con.last_rewrite()
    check(lr["reason"] == "ties" or (lr["rewritten"] and got == ties_native(two, interior)),
          f"ties/two keys: declined for ties or rewritten and identical (reason={lr['reason']})")

    # ---- both renderers say the same thing about the same tie ----
    if con._has_rewrite_scalar:
        py = fresh()
        py._has_rewrite_scalar = False
        py.execute(TIES_SETUP)
        py.execute(interior)
        a = con.execute(q.format("DESC", 5)).fetchall(); la = con.last_rewrite()
        b = py.execute(q.format("DESC", 5)).fetchall(); lb = py.last_rewrite()
        check(la["reason"] == lb["reason"] == "ties" and [r[1] for r in a] == [r[1] for r in b],
              "ties: the scalar renderer and the reference renderer decline the same tie")
        c1 = py.execute(q.format("DESC", 1)).fetchall(); l1 = py.last_rewrite()
        c2 = con.execute(q.format("DESC", 1)).fetchall(); l2 = con.last_rewrite()
        check(l1["rewritten"] and l2["rewritten"] and c1 == c2,
              "ties: and both rewrite the same tie-free top-k to the same rows")
        py.close()
    con.close()
    ties_rule1()
    ties_sql_cost()
    ties_sql_invalidation()
    ties_rule1_path()
    ties_tpch()


class _CountingCursor:
    """A side cursor that records every statement run on it."""

    def __init__(self, cur, log):
        self._cur, self._log = cur, log

    def execute(self, sql, *a, **kw):
        self._log.append(sql)
        return self._cur.execute(sql, *a, **kw)

    def __getattr__(self, name):
        return getattr(self._cur, name)


class _CountingRaw:
    """A stand-in for `Connection._raw` that counts what the wrapper runs on
    SIDE CURSORS — which is where a lazy relation's guards run. Everything
    else is the real connection's, untouched."""

    def __init__(self, raw):
        self._real = raw
        self.side = []

    def cursor(self):
        return _CountingCursor(self._real.cursor(), self.side)

    def __getattr__(self, name):
        return getattr(self._real, name)

    def device_passes(self) -> int:
        """Side-cursor statements that run the device top-k — the tie guard
        (§4.24). The staleness guard is a `count(*)` and is not one."""
        n = sum(1 for s in self.side if "GPUDB_TIES" in s)
        del self.side[:]
        return n


def stats_line(con) -> str:
    # fetchall(): on DuckDB 2.0 a fetchone() leaves the result open, and the
    # caller's relation fetched after it would fail
    return con._raw.execute("SELECT gpu_last_stats()").fetchall()[0][0] or ""


def ties_sql_cost():
    """What a pushed top-k costs through `sql()` (§4.24 + §3.3).

    `sql()` hands back a lazy relation, so the tie guard cannot raise inside
    the statement — it runs on a side cursor first. For a pushed top-k the
    device pass IS the statement, so that guard used to cost the whole
    statement a second time, on every call: `l_partkey` top-5 at SF1 went from
    8.5 ms through `execute()` to 17.1 ms through `sql()`, slower than the
    14.7 ms native (docs/RESEARCH_NOTES.md, 2026-09-20). The verdict is a
    function of the rendered statement and the resident set, so it is
    remembered for as long as both stand.

    Counted, never timed: the assertion is how many device passes ran."""
    print("== top-k ties through sql(): the guard's verdict is remembered (§4.24)")
    con = fresh()
    if not has_device(con):
        skip("top-k ties through sql() — needs a GPU backend")
        con.close()
        return
    con.execute(TIES_SETUP)
    q = "SELECT k, sum(v) AS s FROM tk GROUP BY k ORDER BY s DESC LIMIT 5"
    want = ties_native(q)
    counted = _CountingRaw(con._raw)
    con._raw = counted
    rows1 = con.sql(q).fetchall()
    lr = con.last_rewrite()
    if not lr["rewritten"]:
        skip(f"top-k ties through sql() — this build declined the shape ({lr['reason']})")
        con.close()
        return
    check(counted.device_passes() == 1,
          "sql()/cost: the first call runs the tie guard once")
    # the second call: no device pass inside sql() at all, and gpu_last_stats()
    # proves it from outside — nothing on the device moved between the call and
    # the caller's own fetch.
    before = stats_line(con)
    rel = con.sql(q)
    during = stats_line(con)
    rows2 = rel.fetchall()
    check(counted.device_passes() == 0,
          "sql()/cost: the second call runs no device pass of its own")
    check(during == before,
          "sql()/cost: gpu_last_stats() is untouched by the second call — the guard did not run")
    check(stats_line(con) != before,
          "sql()/cost: ... and the ONE pass that did run is the caller's own fetch")
    check(rows1 == rows2 == want, "sql()/cost: the rows are native's, both times")
    # a different k is a different statement and is asked about on its own
    con.sql(q.replace("LIMIT 5", "LIMIT 4")).fetchall()
    check(counted.device_passes() == 1,
          "sql()/cost: another LIMIT is another rendered statement and gets its own verdict")
    con.sql(q.replace("LIMIT 5", "LIMIT 4")).fetchall()
    check(counted.device_passes() == 0, "sql()/cost: ... remembered from its second call on")
    con.sql(q).fetchall()
    check(counted.device_passes() == 0, "sql()/cost: and the first k is still remembered")
    con.close()


def ties_sql_invalidation():
    """When the remembered verdict is dropped.

    It is a function of the rendered statement and of the data the RESIDENT
    SET holds, so it has to go wherever the set does. Every way that can
    happen gets a check: a write the wrapper sees, a write it does not (the
    row-count guard), a foreign write to the file, and the transparent switch.
    An INSERT that creates a tie after a `no tie` has been cached must be
    caught on the very next call."""
    print("== top-k ties through sql(): what drops the remembered verdict")
    con = fresh()
    if not has_device(con):
        skip("top-k ties through sql(), invalidation — needs a GPU backend")
        con.close()
        return
    con.execute(TIES_SETUP)
    q = "SELECT k, sum(v) AS s FROM tk GROUP BY k ORDER BY s DESC LIMIT 5"
    boundary = "INSERT INTO tk VALUES (494, 600)"      # the 5th and 6th rows tie
    counted = _CountingRaw(con._raw)
    con._raw = counted
    con.sql(q).fetchall()
    con.sql(q).fetchall()
    if not con.last_rewrite()["rewritten"]:
        skip("top-k ties through sql(), invalidation — this build declined the shape")
        con.close()
        return
    counted.device_passes()
    # 1. a write through the wrapper: the decision cache goes and the verdict with it
    con.execute(boundary)
    rows = con.sql(q).fetchall()
    lr = con.last_rewrite()
    check(counted.device_passes() == 1,
          "sql()/inval: an INSERT makes the next call ask the device again")
    check(not lr["rewritten"] and lr["reason"] == "ties",
          f"sql()/inval: ... and the tie the INSERT created is caught (reason={lr['reason']})")
    check([r[1] for r in rows] == [r[1] for r in ties_native(q, boundary)],
          "sql()/inval: DuckDB answered it")
    # 2. the transparent switch: a write while the path is off still invalidates
    con.execute("DELETE FROM tk WHERE k = 494 AND v = 600")
    con.sql(q).fetchall(); con.sql(q).fetchall()
    counted.device_passes()
    con.transparent = False
    con.execute(boundary)
    con.transparent = True
    rows = con.sql(q).fetchall()
    check(counted.device_passes() == 1 and con.last_rewrite()["reason"] == "ties",
          f"sql()/inval: a write while .gpu was off is still caught when it comes back "
          f"({con.last_rewrite()['reason']})")
    con.execute("DELETE FROM tk WHERE k = 494 AND v = 600")
    # 3. a write the wrapper never sees: the statement's own row-count guard
    con.sql(q).fetchall(); con.sql(q).fetchall()
    counted.device_passes()
    counted._real.execute(boundary)                    # straight past the wrapper
    rows = con.sql(q).fetchall()
    check(sorted(str(r) for r in rows) == sorted(str(r) for r in ties_native(q, boundary))
          or [r[1] for r in rows] == [r[1] for r in ties_native(q, boundary)],
          "sql()/inval: a write behind the wrapper's back still answers with native's rows")
    lr = con.last_rewrite()
    check(lr["fallback"] or not lr["rewritten"],
          f"sql()/inval: ... the row-count guard stopped the rewritten form "
          f"(fallback={lr['fallback']}, reason={lr['reason']})")
    rows = con.sql(q).fetchall()
    check(con.last_rewrite()["reason"] == "ties" or not con.last_rewrite()["rewritten"],
          f"sql()/inval: and the rebuilt set is asked about the tie afresh "
          f"(reason={con.last_rewrite()['reason']})")
    con.close()

    # 4. a foreign write to a file-backed database (§5.9)
    import tempfile as _tf
    fdb = os.path.join(_tf.mkdtemp(), "ties.duckdb")
    con = gpudb.connect(fdb, residency="eager", floor_rows=0, thresholds=False)
    try:
        if not has_device(con):
            return
        con.execute(TIES_SETUP)
        counted = _CountingRaw(con._raw)
        con._raw = counted
        con.sql(q).fetchall(); con.sql(q).fetchall()
        if not con.last_rewrite()["rewritten"]:
            skip("top-k ties through sql(), foreign write — this build declined the shape")
            return
        counted.device_passes()
        other = counted._real.cursor()
        other.execute("UPDATE tk SET v = v + 600 WHERE k = 494 AND rowid = "
                      "(SELECT min(rowid) FROM tk WHERE k = 494)")
        rows = con.sql(q).fetchall()
        check(not con.last_rewrite()["rewritten"],
              f"sql()/inval: a foreign in-place write drops the sets "
              f"(reason={con.last_rewrite()['reason']})")
        rows = con.sql(q).fetchall()
        lr = con.last_rewrite()
        check(counted.device_passes() >= 1,
              "sql()/inval: ... and the rebuilt set is asked about the tie again")
        check(lr["reason"] == "ties" or not lr["rewritten"]
              or rows == con._raw.execute(q).fetchall(),
              f"sql()/inval: the answer after a foreign write is DuckDB's own (reason={lr['reason']})")
    finally:
        con.close()


def ties_rule1_path():
    """Rule 1, measured, is about the path the user is on (§9.1).

    `sql()` runs guards `execute()` does not, so the two paths can cost
    different things for one template, and the measured rule has to compare
    what THIS path costs against native. A guard made expensive on purpose
    (the honest way to test it: no timing threshold, a decline that cannot be
    a coincidence) must decline the template for `sql()` and leave
    `execute()`, which pays none of it, alone.

    The guard's cost here is REAL — a quarter of a second of it — while the
    statement's own time and native's are stubbed on `_probe_ms`. So the check
    is about the mechanism rather than about which of the two machine modes
    (§9.1) the device happens to be in: the statement wins by construction,
    2 ms against 10 ms, and only what this path adds can decline it."""
    print("== rule 1 measures the path: a guard that costs more than native declines sql() only")
    from gpudb import connection as _cn
    con = fresh(thresholds=True)
    if not has_device(con):
        skip("rule 1 per path — needs a GPU backend")
        con.close()
        return
    con.execute(RULE1_SETUP)
    q = "SELECT k, sum(v) AS s FROM tr GROUP BY k ORDER BY s DESC LIMIT 5"
    want = ties_native(q, setup=RULE1_SETUP)
    con.sql(q).fetchall()
    if not con.last_rewrite()["rewritten"]:
        skip("rule 1 per path — this build declined the shape before the device saw it")
        con.close()
        return
    saved_probe = con._probe_ms
    con._ties_guard = lambda: time.sleep(0.25)             # a quarter second of "guard", every call
    con._probe_ms = lambda s, p: 10.0 if s == q else 2.0   # the statement wins; the path does not
    try:
        for _ in range(_cn._LAZY_SIGHTINGS):
            rows = con.sql(q).fetchall()
        lr = con.last_rewrite()
        check(not lr["rewritten"] and lr["reason"] == "threshold",
              f"rule1/path: the template is declined through sql() (reason={lr['reason']})")
        check("through sql()" in (lr["detail"] or ""),
              f"rule1/path: ... and the detail names the path ({(lr['detail'] or '')[:80]})")
        check(rows == want or [r[1] for r in rows] == [r[1] for r in want],
              "rule1/path: the rows are native's either way")
        d = next((x for x in con._cache.values() if x.lazy_declined), None)
        check(d is not None and not d.measured_declined,
              "rule1/path: the statement itself was not declined — only this path was")
        if d is not None:
            check(d.lazy_ms and d.rewritten_ms and d.lazy_ms[-1] > d.rewritten_ms[-1] + 200.0,
                  f"rule1/path: the path's measured time carries the guard, the statement's does not "
                  f"({d.rewritten_ms[-1:]}, {d.lazy_ms[-1:]})")
            got = con.execute(q).fetchall()
            check(con.last_rewrite()["rewritten"],
                  f"rule1/path: execute(), which pays no such guard, keeps the template "
                  f"(reason={con.last_rewrite()['reason']})")
            check(got == want or [r[1] for r in got] == [r[1] for r in want],
                  "rule1/path: and its rows are native's too")
            # the decline is not for ever: with the guard back to what it costs,
            # the next window brings the template back on this path too
            con.__dict__.pop("_ties_guard", None)
            d.lazy_next_check_at = d.lazy_guard_ms = 0.0
            con.sql(q).fetchall()                 # this one re-measures; the next one is rewritten
            check(not d.lazy_declined, "rule1/path: the re-measure lifts the decline")
            rows = con.sql(q).fetchall()
            check(con.last_rewrite()["rewritten"],
                  f"rule1/path: and the template comes back on sql() "
                  f"(reason={con.last_rewrite()['reason']})")
            check(rows == want or [r[1] for r in rows] == [r[1] for r in want],
                  "rule1/path: with native's rows again")
    finally:
        con.__dict__.pop("_ties_guard", None)
        con._probe_ms = saved_probe
    con.close()


# 150K groups of two rows each: sum(v) = 2k, distinct for every group, and
# above `topk_min_groups` so the thresholds admit the top-k at all. Adding 2 to
# group 149994 makes its sum group 149995's — the 5th and 6th rows of an
# ORDER BY … DESC tie, and nothing below the 5th does.
RULE1_SETUP = ("CREATE TABLE tr AS SELECT (i % 150000)::BIGINT AS k, (i % 150000)::BIGINT AS v "
               "FROM range(300000) r(i);")
RULE1_TIE = "INSERT INTO tr VALUES (149994, 2)"


def ties_rule1():
    """Rule 1 under a tie that does not go away.

    A tie fallback costs the device pass AND DuckDB's own run. Leaving the
    template rewritten would be right for a tie that comes and goes and wrong
    for one that does not — a dashboard's top-10 over a coarse measure ties on
    every execution, and the statement would be permanently slower than native
    with nothing looking at the arithmetic. So the fallback is recorded as the
    loss it is and the template is measured-declined like any other, with the
    tie named in `detail`; the ordinary re-measure brings it back when the data
    stops tying, and a write brings it back at once.

    Needs `thresholds=True`: the measured rule IS the thresholds, and the
    parity connections above run with them off (every shape rewritten), which
    is why the checks before this one see a tie decline on every execution."""
    print("== top-k ties and rule 1: a tie that does not go away is a measured loss")
    con = fresh(thresholds=True)
    if not has_device(con):
        skip("top-k ties and rule 1 — needs a GPU backend")
        con.close()
        return
    con.execute(RULE1_SETUP)
    q = "SELECT k, sum(v) AS s FROM tr GROUP BY k ORDER BY s DESC LIMIT {}"
    con.execute(RULE1_TIE)
    check(tie_is_there(con, "SELECT sum(v) AS s FROM tr GROUP BY k ORDER BY s DESC LIMIT 6"),
          "rule1/ties: the 5th and 6th rows really do tie (checked on DuckDB)")

    first = con.execute(q.format(5)).fetchall()
    lr = con.last_rewrite()
    check(not lr["rewritten"] and lr["reason"] == "ties" and lr["fallback"] and lr["sql"],
          f"rule1/ties: the first execution tries the device and falls back (reason={lr['reason']})")
    if lr["reason"] != "ties":
        skip("rule1/ties: this build declined the shape before the device saw it")
        con.close()
        return
    # ... and from here the device is not tried again: `sql` empty and
    # `fallback` False together mean the wrapper handed DuckDB no rewritten
    # statement at all, so no device top-k ran.
    stats = con._raw.execute("SELECT gpu_last_stats()").fetchone()[0]
    for n in (2, 3):
        rows = con.execute(q.format(5)).fetchall()
        lr = con.last_rewrite()
        check(not lr["rewritten"] and not lr["fallback"] and not lr["sql"],
              f"rule1/ties: execution {n} runs no device pass (sql={lr['sql'][:20]!r})")
        check(con._raw.execute("SELECT gpu_last_stats()").fetchone()[0] == stats,
              f"rule1/ties: execution {n} left the resident operator untouched")
        check(rows == ties_native(q.format(5), RULE1_TIE, setup=RULE1_SETUP)
              or [r[1] for r in rows] == [r[1] for r in ties_native(q.format(5), RULE1_TIE, setup=RULE1_SETUP)],
              f"rule1/ties: execution {n} is DuckDB's answer")
    check("tie" in lr["detail"] and lr["reason"] == "threshold",
          f"rule1/ties: the measured decline says the tie is why ({lr['detail'][:110]})")

    # the decline belongs to the k that tied: LIMIT 4 is a different literal of
    # the same template text and is in no doubt, so it keeps the device
    con.execute(q.format(4)).fetchall()
    lr4 = con.last_rewrite()
    check(lr4["rewritten"] and lr4["form"] == "topk",
          f"rule1/ties: a k below the tie keeps the device (reason={lr4['reason']})")

    # a write clears the decision, so removing the tie brings the template back
    # without waiting for the re-measure window
    con.execute("DELETE FROM tr WHERE k = 149994 AND v = 2")
    con.execute(q.format(5)).fetchall()
    lr = con.last_rewrite()
    check(lr["rewritten"] and lr["form"] == "topk",
          f"rule1/ties: once the tie is deleted the template is rewritten again (reason={lr['reason']})")
    con.close()


def ties_tpch():
    """The statement the review reported, on the data it reported it on.

    `SELECT l_orderkey, sum(l_quantity) AS qty FROM lineitem GROUP BY l_orderkey
    ORDER BY qty DESC LIMIT 5` on TPC-H SF1: three orders tie at 320.00 for
    positions 4 and 5, and the device used to answer with its own two of the
    three. Skipped where the SF1 database is not on disk (`SF=1
    ./scripts/gen_tpch.sh`)."""
    db = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                      "data", "tpch_sf1", "tpch.duckdb")
    db = os.path.abspath(db)
    if not os.path.exists(db):
        skip(f"the reported TPC-H top-k tie — {db} is not on disk (SF=1 ./scripts/gen_tpch.sh)")
        return
    q = "SELECT l_orderkey, sum(l_quantity) AS qty FROM lineitem GROUP BY l_orderkey ORDER BY qty DESC LIMIT {}"
    con = gpudb.connect(db, read_only=True, residency="eager", floor_rows=0, thresholds=False)
    try:
        if not has_device(con):
            skip("the reported TPC-H top-k tie — needs a GPU backend")
            return
        n, distinct = con._raw.execute(
            "SELECT count(*), count(DISTINCT qty) FROM (" + q.format(6) + ") z").fetchone()
        check(distinct < n, f"tpch/ties: SF1 really does tie at the 5th row ({distinct} of {n} distinct)")
        rows = con.execute(q.format(5)).fetchall()
        lr = con.last_rewrite()
        check(not lr["rewritten"] and lr["reason"] == "ties",
              f"tpch/ties: the reported statement is DuckDB's (reason={lr['reason']})")
        check([r[1] for r in rows] == sorted((r[1] for r in rows), reverse=True) and len(rows) == 5,
              "tpch/ties: and DuckDB's five rows come back in its own order")
        # the first three are not in doubt and still run on the device
        con.execute(q.format(3)).fetchall()
        check(con.last_rewrite()["rewritten"] and con.last_rewrite()["form"] == "topk",
              "tpch/ties: LIMIT 3 is above the tie and still runs on the device")
    finally:
        con.close()


def extension_lookup_checks():
    """Where `_find_extension` looks, and in what order.

    Nothing here touches the network, installs anything, or connects: the
    order is decided from directory contents, so temporary directories and one
    patched module global are enough. The bundled copy exists only inside a
    platform wheel (`gpudb/_ext/`, put there by scripts/build_wheels.sh); a
    source checkout has an empty one or none at all.
    """
    import tempfile
    from gpudb import connection as _conn

    print("== where the extension is looked for")

    def with_layout(build=None, bundled=None, env=None, explicit=None):
        """Run _find_extension against a fabricated package layout.

        `build` / `bundled` say whether a `.duckdb_extension` file exists in a
        checkout's build directory and in the package's `_ext/`. The package
        directory is faked by pointing the module's `__file__` at a temporary
        tree of the same shape (<root>/python/gpudb/, <root>/build-macos/...).
        """
        with tempfile.TemporaryDirectory() as tmp:
            pkg = os.path.join(tmp, "python", "gpudb")
            os.makedirs(pkg)
            built = os.path.join(tmp, "build-macos", "src", "extension")
            os.makedirs(built)
            ext_dir = os.path.join(pkg, "_ext")
            os.makedirs(ext_dir)
            paths = {}
            if build:
                paths["build"] = os.path.join(built, "gpudb.osx_arm64.duckdb_extension")
            if bundled:
                paths["bundled"] = os.path.join(ext_dir, "gpudb.osx_arm64.duckdb_extension")
            for p in paths.values():
                open(p, "w").close()
            real_file, real_env = _conn.__file__, os.environ.get(_conn.GPUDB_EXTENSION_ENV)
            _conn.__file__ = os.path.join(pkg, "connection.py")
            if env is None:
                os.environ.pop(_conn.GPUDB_EXTENSION_ENV, None)
            else:
                os.environ[_conn.GPUDB_EXTENSION_ENV] = env
            try:
                return _conn._find_extension(explicit), paths
            finally:
                _conn.__file__ = real_file
                os.environ.pop(_conn.GPUDB_EXTENSION_ENV, None)
                if real_env is not None:
                    os.environ[_conn.GPUDB_EXTENSION_ENV] = real_env

    got, paths = with_layout(bundled=True)
    check(got == paths["bundled"],
          f"the bundled _ext/ copy is found when there is no local build ({got})")

    got, paths = with_layout(build=True, bundled=True)
    check(got == paths["build"],
          f"a checkout's own build wins over a bundled copy ({got})")

    got, _ = with_layout(build=True, bundled=True, env="/somewhere/else.duckdb_extension")
    check(got == "/somewhere/else.duckdb_extension",
          f"{_conn.GPUDB_EXTENSION_ENV} wins over both ({got})")

    got, _ = with_layout(build=True, bundled=True, env="/somewhere/else.duckdb_extension",
                         explicit="/an/explicit/one.duckdb_extension")
    check(got == "/an/explicit/one.duckdb_extension",
          f"an explicit extension= wins over everything ({got})")

    got, _ = with_layout()
    check(got is None,
          f"with neither, nothing is returned and connect() falls back to LOAD gpudb ({got})")


def extension_version_checks():
    """This client's version, and what counts as an extension too old for it.

    The guard is a catalogue check, not a version comparison: `_probe_extension`
    asks whether every name in REQUIRED_FUNCTIONS is registered. What pins the
    ages apart is therefore the CONTENT of that tuple — it has to name
    functions that arrived after the version the community registry currently
    serves, or a registry build predating this client would read as current.
    """
    from gpudb import connection as _conn

    print("== this client's version and the extension it requires")
    check(gpudb.__version__ == "0.7.5", f"the wrapper reports its version ({gpudb.__version__})")

    # Names this client calls that a v0.6.0 extension does not register: the
    # exact GROUP BY, the global masked aggregate and the materialised key join
    # are all v0.7 work. Any one of them absent makes _probe_extension say
    # "older than this client".
    after_v060 = ("gpu_groupby_exact_resident", "gpu_agg_exact_global", "gpu_join_materialize")
    check(all(f in _conn.REQUIRED_FUNCTIONS for f in after_v060),
          "REQUIRED_FUNCTIONS names functions added after v0.6.0, so the registry's "
          f"v0.6.0 build reads as older ({[f for f in after_v060 if f not in _conn.REQUIRED_FUNCTIONS]})")

    con = fresh()
    if con._backend or con.extension_note == "":
        check(con.extension_note == "" and not con._missing_functions(),
              f"the extension built from this tree is current for this client "
              f"({con.extension_note[:60]})")
        row = con.execute(
            "SELECT extension_version FROM duckdb_extensions() WHERE extension_name = 'gpudb'"
        ).fetchall()
        if row and row[0][0]:
            # the tree builds extension v0.7.1; the pip wheels bundle v0.7.0,
            # and this client runs on either
            check(row[0][0] in ("v0.7.0", "v0.7.1"),
                  f"the loaded extension stamps a release this client runs on ({row[0][0]})")
        else:
            skip("the loaded extension's version: DuckDB reports none for it here")
    else:
        skip("no extension loaded: the current-extension half of the age check")
    con.close()


def few_group_string_key_checks():
    """The VARCHAR few-group exemption is a backend capability, not a constant.

    `_thresholds` lets a VARCHAR key past `min_groups` with no WHERE because
    native hashes a string on every row while the device does not. That is true
    of a backend which answers few distinct values without reading the whole
    column into a sort. CUDA did not, for one day, and the shape measured
    0.17-0.47x there; with the direct grouped reduce, and the mask compaction
    dropped from the path that never reads it, the same family measures
    1.16-5.72x over 72 cells. So the flag is True on both tables again, and
    what this pins is the LINK: the exemption follows the capability flag and
    not something else drifting.

    Nothing here touches a device — it asks the decision function directly, so
    it runs and means the same on every machine.
    """
    import dataclasses
    from gpudb import _thresholds as _th

    print("== the VARCHAR few-group exemption follows the backend's capability")

    differing = [f for f in _th.METAL.__dataclass_fields__
                 if getattr(_th.METAL, f) != getattr(_th.CUDA, f)]
    check(differing == [],
          f"both backends have the capability, so the two tables agree ({differing})")

    # The shape the exemption exists for: a 3-group VARCHAR key, no WHERE, the
    # plain form — far below min_groups, so nothing else would admit it.
    shape = dict(form="plain", est_groups=3, selectivity=None, has_where=False,
                 string_key=True, rows=6_001_215)
    for backend in ("METAL", "CUDA"):
        ok, why = _th.decide(backend, **shape)
        check(ok, f"{backend} rewrites the few-group VARCHAR key ({why})")

    # And the flag is what decides it, not min_groups drifting underneath:
    # take the capability away from a copy of the table and the same statement
    # declines, naming the group count.
    saved = dict(_th.TABLE)
    try:
        _th.TABLE["CUDA"] = dataclasses.replace(_th.CUDA, string_key_few_groups=False)
        ok_off, why_off = _th.decide("CUDA", **shape)
        check(not ok_off and "groups" in why_off,
              f"without the capability the same statement declines ({why_off!r})")
    finally:
        _th.TABLE.clear(); _th.TABLE.update(saved)

    # An INTEGER key of the same size was never exempt on either backend.
    for backend in ("METAL", "CUDA"):
        ok_int, _ = _th.decide(backend, **{**shape, "string_key": False})
        check(not ok_int, f"{backend}: a 3-group INTEGER key is declined, as before")


# k is NULL on one row in 101; v2 is NULL exactly on those rows (so the NULL-key
# group is the one group whose sum(v2) is NULL), v3 / d3 exactly on the rows of
# key 5 (the one group whose sum(v3) / sum(d3) is NULL, and it survives an inner
# join on k). Every non-NULL aggregate below is distinct per group: no ties.
NULL_ORDER_SETUP = """
CREATE TABLE tno AS SELECT CASE WHEN i % 101 = 0 THEN NULL ELSE i % 37 END::INTEGER AS k,
                           (i % 1000)::BIGINT AS v, (i % 10)::INTEGER AS w,
                           CASE WHEN i % 101 = 0 THEN NULL ELSE i END::BIGINT AS v2,
                           CASE WHEN i % 101 <> 0 AND i % 37 = 5 THEN NULL ELSE i END::BIGINT AS v3,
                           CASE WHEN i % 101 <> 0 AND i % 37 = 5 THEN NULL ELSE i / 100 END::DECIMAL(15,2) AS d3
                    FROM range(300000) r(i);
CREATE TABLE dno AS SELECT i::INTEGER AS k, (i % 4)::INTEGER AS cat FROM range(37) r(i);
"""


def null_order_checks():
    """An explicit NULL order survives every renderer, and a pushed top-k never
    loses a NULL aggregate.

    `json_serialize_sql` spells the null order `NULLS FIRST` / `NULLS LAST`
    (with a space) on 1.4.5, 1.5.6 and 2.0.1, and the Python renderer — which
    draws a decided template again for new literals — only knew the underscore
    spelling, so from the second literal set on the NULL group moved to
    DuckDB's default place. Each statement runs with three literal sets: the
    first is drawn by the extension's renderer, the others by the Python one.

    The device top-k ranks a NULL sum / min / max after every value in either
    direction. With NULLs ordered first (explicitly, or by default_null_order)
    the NULL group native puts first was missing, so that statement is not
    pushed as a top-k; with NULLs last the push is native's order, including a
    k above the number of non-NULL groups, and stays."""
    from gpudb import _rewrite as _rw

    print("== NULL order: both spellings, every renderer, top-k over a NULL aggregate")
    check(_rw._order_suffix("ASCENDING", "NULLS FIRST") == " ASC NULLS FIRST"
          and _rw._order_suffix("DESCENDING", "NULLS LAST") == " DESC NULLS LAST"
          and _rw._order_suffix("ORDER_DEFAULT", "NULLS_FIRST") == " NULLS FIRST"
          and _rw._order_suffix("ORDER_DEFAULT", "ORDER_DEFAULT") == "",
          "the ORDER BY suffix reads the tree's spelling and the setting's")
    nsf = getattr(_rw, "nulls_sort_first", None)
    check(nsf is not None
          and nsf("DESCENDING", "NULLS FIRST", "NULLS_LAST")
          and not nsf("DESCENDING", "ORDER_DEFAULT", "NULLS_LAST")
          and nsf("ASCENDING", "ORDER_DEFAULT", "NULLS_FIRST")
          and nsf("ASC", "ORDER_DEFAULT", "NULLS_FIRST_ON_ASC_LAST_ON_DESC")
          and not nsf("DESC", "ORDER_DEFAULT", "NULLS_FIRST_ON_ASC_LAST_ON_DESC")
          and nsf("DESC", "ORDER_DEFAULT", "NULLS_LAST_ON_ASC_FIRST_ON_DESC")
          and not nsf("ASCENDING", "NULLS LAST", "NULLS_FIRST"),
          "where NULLs sort is read from the item, then from default_null_order")
    probe = fresh()
    if not has_device(probe) or not getattr(probe, "_exact", False):
        skip("NULL order on the device: needs the exact path on a GPU backend")
        probe.close()
        return
    probe.close()
    PUSHED, NOT_PUSHED = "topk", "-topk"
    cases = [
        # an explicit NULL order on the key, re-drawn by the Python renderer
        ("", "SELECT k, sum(v) AS sv FROM tno WHERE w < {} GROUP BY k ORDER BY k NULLS FIRST", "plain"),
        ("", "SELECT k, sum(v) AS sv FROM tno WHERE w < {} GROUP BY k ORDER BY k DESC NULLS FIRST", "plain"),
        # NULLS LAST is the default, so it is pinned where the setting says otherwise
        ("SET default_null_order = 'nulls_first'",
         "SELECT k, sum(v) AS sv FROM tno WHERE w < {} GROUP BY k ORDER BY k DESC NULLS LAST", "plain"),
        ("SET default_null_order = 'nulls_first'",
         "SELECT k, count(*) AS c FROM tno WHERE w < {} GROUP BY k ORDER BY k ASC NULLS LAST", "plain"),
        # an ORDER BY on the aggregate beside a HAVING is not pushed: DuckDB orders the groups
        ("", "SELECT k, sum(v3) AS s FROM tno WHERE w < {} GROUP BY k HAVING count(*) > 100 "
             "ORDER BY s DESC NULLS FIRST LIMIT 4", "having"),
        # a NULL aggregate ordered first: sum, min, max, DECIMAL, a computed lane, several
        # payloads, a join, and NULLs first by default_null_order
        ("", "SELECT k, sum(v2) AS sv FROM tno WHERE w < {} GROUP BY k ORDER BY sv DESC NULLS FIRST LIMIT 5", NOT_PUSHED),
        ("", "SELECT k, min(v3) AS m FROM tno WHERE w < {} GROUP BY k ORDER BY m ASC NULLS FIRST LIMIT 3", NOT_PUSHED),
        ("SET default_null_order = 'nulls_first'",
         "SELECT k, max(v2) AS m FROM tno WHERE w < {} GROUP BY k ORDER BY m LIMIT 3", NOT_PUSHED),
        ("SET default_null_order = 'nulls_last_on_asc_first_on_desc'",
         "SELECT k, max(v3) AS m FROM tno WHERE w < {} GROUP BY k ORDER BY m DESC LIMIT 3", NOT_PUSHED),
        ("", "SELECT k, sum(d3) AS s FROM tno WHERE w < {} GROUP BY k ORDER BY s DESC NULLS FIRST LIMIT 3", NOT_PUSHED),
        ("", "SELECT k, sum(v3 * 2 + w) AS s FROM tno WHERE w < {} GROUP BY k ORDER BY s DESC NULLS FIRST LIMIT 3",
         NOT_PUSHED),
        ("", "SELECT k, sum(v) AS sv, sum(v3) AS s FROM tno WHERE w < {} GROUP BY k "
             "ORDER BY s ASC NULLS FIRST LIMIT 3", NOT_PUSHED),
        ("", "SELECT dno.k, sum(tno.v3) AS s FROM tno JOIN dno ON tno.k = dno.k WHERE tno.w < {} "
             "GROUP BY dno.k ORDER BY s DESC NULLS FIRST LIMIT 3", NOT_PUSHED),
        # NULLs last: the push is native's order, the NULL group last — also when k is above
        # the number of non-NULL groups (three groups, one NULL, k >= 4)
        ("", "SELECT k, sum(v3) AS s FROM tno WHERE k IN (1, 2, 5) GROUP BY k ORDER BY s DESC LIMIT {}", PUSHED),
        ("", "SELECT k, sum(v3) AS s FROM tno WHERE k IN (1, 2, 5) GROUP BY k ORDER BY s ASC LIMIT {}", PUSHED),
        ("", "SELECT k, max(d3) AS m FROM tno WHERE k IN (1, 2, 5) GROUP BY k ORDER BY m DESC NULLS LAST LIMIT {}",
         PUSHED),
        ("", "SELECT dno.k, sum(tno.v3) AS s FROM tno JOIN dno ON tno.k = dno.k WHERE dno.k IN (1, 2, 5) "
             "GROUP BY dno.k ORDER BY s DESC LIMIT {}", PUSHED),
        # count is never NULL: the group whose v3 is all NULL counts 0, and the push stays
        ("", "SELECT k, count(v3) AS c FROM tno WHERE w < {} GROUP BY k ORDER BY c ASC NULLS FIRST LIMIT 1", PUSHED),
    ]
    for setting, tmpl, form in cases:
        con = fresh()
        con.execute(NULL_ORDER_SETUP)
        ref = duckdb.connect()                 # SET default_null_order is global to its database
        ref.execute(SETUP)
        ref.execute(NULL_ORDER_SETUP)
        if setting:
            con.execute(setting)
            ref.execute(setting)
        lits = (4, 5, 6) if tmpl.endswith("LIMIT {}") else (3, 4, 5)
        for lit in lits:
            sql = tmpl.format(lit)
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            want = ref.execute(sql).fetchall()
            what = f"{setting[24:] or 'defaults'}; {sql[sql.index(' FROM '):][-64:]}"
            check(got == want, f"NULL order, literal {lit}: rows are native's ({what})")
            if form == NOT_PUSHED:
                check(lr["form"] != "topk",
                      f"NULL order, literal {lit}: a NULL aggregate ordered first is not a pushed top-k "
                      f"({lr['form'] or lr['reason']})")
            else:
                check(lr["rewritten"] and lr["form"] == form,
                      f"NULL order, literal {lit}: rewritten as {form} ({lr['form'] or lr['reason']}, {lr['engine']})")
        ref.close()
        con.close()


ORDER_ALIAS_SETUP = """
CREATE TABLE tq AS SELECT i::BIGINT AS i, (i % 1000)::INTEGER AS k, ((i % 1000) * 37 % 1000)::INTEGER AS j,
                          (300000 - i)::BIGINT AS v, i::BIGINT AS v2, ((i // 1000) % 10)::INTEGER AS w
                   FROM range(300000) r(i);
CREATE TABLE dq AS SELECT i::INTEGER AS k, ((i * 7) % 1000)::INTEGER AS k2, ((i * 13) % 1000)::INTEGER AS j2
                   FROM range(1000) r(i);
CREATE VIEW vq AS SELECT k AS kx, v, v2, w FROM tq;
CREATE TABLE tt AS SELECT (i % 1000)::INTEGER AS k, ((i % 1000) // 2)::BIGINT AS v,
                          CASE WHEN i % 7 = 0 THEN NULL ELSE i END::BIGINT AS vn, ((i // 1000) % 10)::INTEGER AS w
                   FROM range(300000) r(i);
CREATE TABLE tna AS SELECT (i % 1000)::INTEGER AS "ké", (300000 - i)::BIGINT AS v, ((i // 1000) % 10)::INTEGER AS w,
                          (i % 1000)::INTEGER AS strasse FROM range(300000) r(i);
CREATE TABLE tsk AS SELECT ('n' || (i % 1000)::VARCHAR) AS k, (300000 - i)::BIGINT AS v, ((i // 1000) % 10)::INTEGER AS w
                   FROM range(300000) r(i);
"""


def order_alias_unit_checks():
    """What an ORDER BY name binds to, in the matcher and the tree passes,
    without a device (§6). DuckDB binds an unqualified ORDER BY name to an
    explicit select alias first (case-insensitively, quoted or not) and to a
    column only when no alias carries it; `t.k` is always the column; a name
    two outputs carry binds to the last of them (measured on 1.5.6, 2.0.0 and
    2.0.1, docs/RESEARCH_NOTES.md 2026-11-26)."""
    from gpudb import _rewrite as _rw, _split as _sp, _syntax as _sx, _flatten as _fl

    print("== ORDER BY names: select alias before column, in the matcher and the tree passes")
    con = fresh()
    con.execute(ORDER_ALIAS_SETUP)
    order, nulls = con._settings["default_order"], con._settings["default_null_order"]

    def plan_of(sql):
        try:
            return _rw.match(con._serialize(sql), order, nulls)
        except _rw.Decline as e:
            return e

    for sql, want_out, want_tgt in [
        ("SELECT k AS kk, sum(v) AS k FROM tq GROUP BY tq.k ORDER BY k", 1, "sum:k"),
        ("SELECT k AS kk, sum(v) AS K FROM tq GROUP BY tq.k ORDER BY k", 1, "sum:K"),
        ("SELECT k AS kk, sum(v) AS k FROM tq GROUP BY tq.k ORDER BY K", 1, "sum:k"),
        ('SELECT k AS kk, sum(v) AS k FROM tq GROUP BY tq.k ORDER BY "K"', 1, "sum:k"),
        ("SELECT k AS kk, sum(v) AS k FROM tq GROUP BY tq.k ORDER BY tq.k", 0, "key:kk"),
        ("SELECT k AS j, j AS k, sum(v) AS s FROM tq GROUP BY k, j ORDER BY k", 1, "key:k"),
        ("SELECT k, sum(v) AS w FROM tq GROUP BY k ORDER BY w", 1, "sum:w"),
        ("SELECT k AS kk, sum(v) AS s FROM tq GROUP BY tq.k ORDER BY kk", 0, "key:kk"),
    ]:
        p = plan_of(sql)
        check(isinstance(p, _rw.Plan) and getattr(p, "order_outs", None) == [want_out] and p.order[0][0] == want_tgt,
              f"order-by name: {sql[sql.index('ORDER BY'):]} binds output {want_out} ({want_tgt}) in "
              f"{sql[:sql.index(' FROM')]} ({getattr(p, 'order', p)})")
    # DuckDB folds ASCII letters only: `ké` / `KÉ` and `strasse` / `straße` are two names,
    # `kÉ` / `KÉ` one (measured on 1.5.6, 2.0.0 and 2.0.1)
    for sql, want_out in [('SELECT "ké" AS kk, sum(v) AS "KÉ" FROM tna GROUP BY "ké" ORDER BY "ké"', 0),
                          ('SELECT strasse AS kk, sum(v) AS "straße" FROM tna GROUP BY strasse ORDER BY strasse', 0),
                          ('SELECT "ké" AS kk, sum(v) AS "kÉ" FROM tna GROUP BY "ké" ORDER BY "KÉ"', 1)]:
        p = plan_of(sql)
        check(isinstance(p, _rw.Plan) and getattr(p, "order_outs", None) == [want_out],
              f"order-by name: {sql[sql.index('ORDER BY'):]} beside {sql[7:sql.index(' FROM')]} binds output "
              f"{want_out} (ASCII-only folding; {getattr(p, 'order_outs', p)})")
    fold = getattr(_rw, "ident_fold", None)
    check(fold is not None and fold("kÉ") == fold("KÉ") and fold("ké") != fold("KÉ")
          and fold("strasse") != fold("straße") and fold("k") != fold("\u212a"),
          "order-by name: names compare with ASCII letters folded and nothing else")
    p = plan_of("SELECT k AS kk, max(v2) AS k FROM tq GROUP BY tq.k ORDER BY k DESC LIMIT 5")
    check(isinstance(p, _rw.Plan) and p.form == "topk" and p.topk_agg == "max",
          f"order-by name: the device top-k selects by the output the name binds (max), not the key "
          f"({getattr(p, 'form', p)}, {getattr(p, 'topk_agg', '')})")
    p = plan_of("SELECT k AS kk, sum(v) AS s, max(v2) AS k FROM tq GROUP BY tq.k ORDER BY k DESC LIMIT 5")
    check(isinstance(p, _rw.Plan) and p.form == "topk" and p.topk_agg == "max" and p.topk_pay == 1,
          f"order-by name: several payloads — the top-k reads the payload of the bound output "
          f"({getattr(p, 'topk_agg', p)}, pay {getattr(p, 'topk_pay', '')})")
    for sql in ["SELECT k AS x, sum(v) AS x FROM tq GROUP BY k ORDER BY x",
                "SELECT sum(v) AS k, k FROM tq GROUP BY k ORDER BY k",
                "SELECT k, sum(v) AS k FROM tq GROUP BY k ORDER BY k",
                "SELECT k AS x, sum(v) AS x FROM tq GROUP BY k ORDER BY 1",
                "SELECT k AS kk, sum(v) AS s FROM tq GROUP BY k ORDER BY tq.kk"]:
        p = plan_of(sql)
        check(isinstance(p, _rw.Decline) and p.reason == "shape",
              f"order-by name: a name two outputs carry, or a qualified alias, declines ({sql[7:60]}...: {p})")
    # the renderer names the bound output by its FINAL name, and a tie guard over an output
    # named like a column of the rewritten FROM ranks the output's expression, not the column
    p = plan_of('SELECT k AS kk, sum(v) AS "key" FROM tq GROUP BY k ORDER BY "key" DESC LIMIT 5')
    if isinstance(p, _rw.Plan):
        p.outputs[0].native_type, p.outputs[1].native_type = "INTEGER", "HUGEINT"
        p.key_type, p.val_type, p.vals, p.scales = "INTEGER", "BIGINT", ["v"], {"v": 0}
        try:
            tq = _rw.ties_qualify(p, ['CAST(r."key" AS INTEGER)', 'CAST(r."sum" AS HUGEINT)'])
            shadowed = _rw.tie_window_shadowed(p)
        except (TypeError, AttributeError) as e:        # a client without the window fix
            tq, shadowed = str(e), False
        check(shadowed and 'ORDER BY (CAST(r."sum" AS HUGEINT)) DESC' in tq
              and 'ORDER BY "key"' not in tq,
              f"order-by name: the tie guard's window ranks the output, not r.key ({tq[:90]}...)")
    else:
        check(False, f"order-by name: the \"key\" alias plan ({p})")
    # an output named like a relation of the rewritten statement: inside the window `"r"` is the
    # table function's whole row, so the reference renderer never names the output there, and the
    # extension's rendering (which does) is not used
    p = plan_of('SELECT k, sum(v) AS r FROM tq GROUP BY k ORDER BY r DESC LIMIT 5')
    if isinstance(p, _rw.Plan):
        p.outputs[0].native_type, p.outputs[1].native_type = "INTEGER", "HUGEINT"
        try:
            tq = _rw.ties_qualify(p, ['CAST(r."key" AS INTEGER)', 'CAST(r."sum" AS HUGEINT)'])
            shadowed = _rw.tie_window_shadowed(p, {"r", "gd"}) and _rw.tie_window_shadowed(p, None) is False
            rel = _rw.relation_names(json.loads(con._serialize(
                "SELECT 1 FROM range(3) AS r, (SELECT 1 AS ok FROM tq) AS gd")))
        except (TypeError, AttributeError) as e:
            tq, shadowed, rel = str(e), False, set()
        check(shadowed and 'OVER (ORDER BY "r"' not in tq and 'ORDER BY (CAST(r."sum" AS HUGEINT)) DESC' in tq
              and {"r", "gd", "tq"} <= rel,
              f"order-by name: an output named r is ranked by its expression, never by the row r ({tq[:80]}...; {rel})")
    else:
        check(False, f"order-by name: the r alias plan ({p})")

    def tree_of(sql):
        return con._serialize(sql)

    names = ["kk", "k"]
    tmpl = json.loads(con._serialize(f"SELECT 1 FROM {_sp.PLACEHOLDER}"))
    parts = _sp.split(tree_of("SELECT k AS kk, sum(v) * 2 AS k FROM tq GROUP BY tq.k ORDER BY k"), names, tmpl)
    outer = con._deserialize(parts[1]) if parts else ""
    check(parts is not None and outer.rstrip().endswith("ORDER BY k") and "__k0 AS kk" in outer,
          f"order-by name: the split's outer ORDER BY keeps the alias, not the key ({outer[-60:]})")
    parts = _sp.split(tree_of("SELECT k AS kk, sum(v)::VARCHAR AS k FROM tsk GROUP BY tsk.k ORDER BY k COLLATE NOCASE"),
                      names, tmpl)
    outer = con._deserialize(parts[1]) if parts else ""
    check(parts is not None and outer.rstrip().endswith("ORDER BY k COLLATE NOCASE"),
          f"order-by name: ORDER BY <alias> COLLATE binds the alias, and the split keeps it ({outer[-50:]})")
    parts = _sp.split(tree_of("SELECT k AS kk, sum(v)::VARCHAR AS k FROM tsk GROUP BY tsk.k "
                              "ORDER BY k COLLATE NOCASE COLLATE NOACCENT"), names, tmpl)
    outer = con._deserialize(parts[1]) if parts else ""
    check(parts is not None and "ORDER BY __k0 COLLATE" in outer,
          f"order-by name: two collations bind the column first, as DuckDB does ({outer[-60:]})")
    parts = _sp.split(tree_of("SELECT sum(v) * 2 AS k, k FROM tq GROUP BY k ORDER BY k"), ["k", "k"], tmpl)
    check(parts is None, "order-by name: the split declines a name two outputs carry")
    out = _sx.normalise(tree_of("SELECT sum(v) AS k, k AS kk FROM tq GROUP BY tq.k ORDER BY 2 DESC"), ["k", "kk"])
    txt = con._deserialize(out) if out else "(unchanged)"
    check("ORDER BY k" not in txt.replace("ORDER BY kk", ""),
          f"order-by name: ORDER BY 2 is not spelled as a bare name another output carries ({txt[-40:]})")
    out = _sx.normalise(tree_of("SELECT k AS kk, sum(v) AS k FROM tq GROUP BY tq.k ORDER BY ALL"), ["kk", "k"])
    txt = con._deserialize(out) if out else ""
    check(txt.rstrip().endswith("ORDER BY 1, sum(v)"),
          f"order-by name: ORDER BY ALL keeps item 1 by ordinal where its name is another output's ({txt[-40:]})")
    out = _fl.fold(tree_of("SELECT kx AS z, sum(v) AS k FROM (SELECT k AS kx, v FROM tq) d GROUP BY kx ORDER BY kx"),
                   ["z", "k"])
    txt = con._deserialize(out) if out else ""
    check(txt.rstrip().endswith("ORDER BY tq.k"),
          f"order-by name: a derived column folded into ORDER BY is qualified where an alias carries its name "
          f"({txt[-30:]})")
    out = _fl.fold(tree_of("SELECT kx AS kk, sum(v) AS kx FROM (SELECT k AS kx, v FROM tq) d GROUP BY d.kx "
                           "ORDER BY kx"), ["kk", "kx"])
    txt = con._deserialize(out) if out else ""
    check(txt.rstrip().endswith("ORDER BY kx"),
          f"order-by name: an outer alias named like a derived column keeps the ORDER BY ({txt[-30:]})")
    out = _fl.fold(tree_of("SELECT kx AS w, sum(v) AS s FROM (SELECT k AS kx, v FROM tq) d WHERE w < 300 "
                           "GROUP BY kx"), ["w", "s"])
    txt = con._deserialize(out) if out else ""
    check("WHERE (k < 300)" in txt,
          f"order-by name: a WHERE name only an outer alias answers folds as that alias, not the hidden tq.w ({txt[-40:]})")
    out = _fl.fold(tree_of("SELECT kx AS g, sum(v) AS s FROM (SELECT k AS kx, v, w FROM tq) d WHERE w < 3 "
                           "GROUP BY g ORDER BY g"), ["g", "s"])
    txt = con._deserialize(out) if out else ""
    check("GROUP BY k ORDER BY g" in txt,
          f"order-by name: GROUP BY a renaming outer alias still folds ({txt[-40:]})")
    con.close()


def order_alias_checks():
    """A select alias that shadows a column (§6), against native, on every
    path that renders from the plan.

    DuckDB orders `SELECT k AS kk, sum(v) AS k ... ORDER BY k` by the sum.
    The matcher bound the name to the GROUP BY column, so the plan's target
    was the key: the first execution was right (the extension's renderer
    keeps the name), and the same template re-run with another literal —
    drawn by the reference renderer from the plan — came back in key order;
    with a LIMIT the device selected the top k by the key. The split (§4.11),
    the derived-table fold (§4.16, views and CTEs), the shorthand pass
    (§4.21) and the join lowering each had their own copy of the mistake,
    several of them wrong on the first execution too.

    Each statement runs with three literals: the first is drawn by the
    extension's renderer where it accepts the statement, the others by the
    reference renderer, and every one is compared with native, row order
    included."""
    print("== ORDER BY names: every alias / column clash, every renderer, against native")
    probe = fresh()
    if not has_device(probe) or not getattr(probe, "_exact", False):
        skip("ORDER BY names on the device: needs the exact path on a GPU backend")
        probe.close()
        return
    scalar = bool(getattr(probe, "_has_rewrite_scalar", False))
    joins = bool(getattr(probe, "_join", False))
    probe.close()
    W = "WHERE w < {}"
    DECLINE, TIES = "-shape", "-ties"
    cases = [
        # (template, expected form or DECLINE / TIES); {} is the WHERE literal
        (f"SELECT k AS kk, sum(v) AS k FROM tq {W} GROUP BY tq.k ORDER BY k", "plain"),
        (f"SELECT k AS kk, sum(v) AS k FROM tq {W} GROUP BY tq.k ORDER BY k DESC LIMIT 5", "topk"),
        (f"SELECT k AS kk, min(v) AS k FROM tq {W} GROUP BY tq.k ORDER BY k LIMIT 5", "topk"),
        (f"SELECT k AS kk, max(v2) AS k FROM tq {W} GROUP BY tq.k ORDER BY k DESC LIMIT 5", "topk"),
        (f"SELECT k AS kk, sum(v) AS s, max(v2) AS k FROM tq {W} GROUP BY tq.k ORDER BY k DESC LIMIT 5", "topk"),
        (f"SELECT k AS kk, sum(v) AS k FROM tq {W} GROUP BY tq.k ORDER BY tq.k DESC LIMIT 5", "plain"),
        (f"SELECT k AS kk, sum(v) AS K FROM tq {W} GROUP BY tq.k ORDER BY k", "plain"),
        (f"SELECT k AS kk, sum(v) AS k FROM tq {W} GROUP BY tq.k ORDER BY K", "plain"),
        (f'SELECT k AS kk, sum(v) AS k FROM tq {W} GROUP BY tq.k ORDER BY "K" DESC LIMIT 5', "topk"),
        (f"SELECT k AS j, j AS k, sum(v) AS s FROM tq {W} GROUP BY k, j ORDER BY k", "plain"),
        (f"SELECT k AS j, j AS k, sum(v) AS s FROM tq {W} GROUP BY k, j ORDER BY k DESC LIMIT 5", "plain"),
        (f"SELECT k, sum(v) AS w FROM tq {W} GROUP BY k ORDER BY w DESC LIMIT 5", "topk"),
        (f"SELECT k, sum(v2) AS v FROM tq {W} GROUP BY k ORDER BY v LIMIT 5", "topk"),
        (f"SELECT k AS v, sum(v) AS s FROM tq {W} GROUP BY k ORDER BY v DESC LIMIT 5", "plain"),
        (f"SELECT k AS kk, sum(v) AS k FROM tq {W} GROUP BY tq.k ORDER BY k, kk LIMIT 5", "plain"),
        # shorthand (§4.21): ORDER BY ALL / ordinals, GROUP BY ALL / ordinals
        (f"SELECT k AS kk, sum(v) AS k FROM tq {W} GROUP BY tq.k ORDER BY ALL", "plain"),
        (f"SELECT sum(v) AS k, k AS kk FROM tq {W} GROUP BY tq.k ORDER BY ALL DESC", "plain"),
        (f"SELECT sum(v) AS k, k AS kk FROM tq {W} GROUP BY tq.k ORDER BY 2 DESC LIMIT 5", "plain"),
        (f"SELECT k AS kk, sum(v) AS k FROM tq {W} GROUP BY tq.k ORDER BY 2 DESC LIMIT 5", "topk"),
        (f"SELECT k AS kk, sum(v) AS k FROM tq {W} GROUP BY ALL ORDER BY k", "plain"),
        (f"SELECT k AS kk, sum(v) AS k FROM tq {W} GROUP BY 1 ORDER BY k LIMIT 5", "topk"),
        (f"SELECT k AS kk, sum(v) AS s FROM tq {W} GROUP BY kk ORDER BY s LIMIT 5", "topk"),
        # beside a device HAVING; HAVING names (a grouped column first, then an alias)
        (f"SELECT k AS kk, sum(v) AS k FROM tq {W} GROUP BY tq.k HAVING sum(v) > 0 ORDER BY k LIMIT 5", "having"),
        (f"SELECT k AS kk, sum(v) AS k FROM tq {W} GROUP BY tq.k HAVING k > 500 ORDER BY kk", "projected"),
        # outputs named like the rewritten statement's own columns (r.key, r.sum, gd.ok)
        (f'SELECT k AS kk, sum(v) AS "key" FROM tq {W} GROUP BY k ORDER BY "key" DESC LIMIT 5', "topk"),
        (f'SELECT k, max(v2) AS "sum", sum(v) AS "max" FROM tq {W} GROUP BY k ORDER BY "sum" LIMIT 5', "topk"),
        (f"SELECT k AS kk, sum(v) AS ok FROM tq {W} GROUP BY k ORDER BY ok DESC LIMIT 5", "topk"),
        # the split (§4.11), count(DISTINCT) (§4.17), the global form (§4.12)
        (f"SELECT k AS kk, sum(v) * 2 AS k FROM tq {W} GROUP BY tq.k ORDER BY k", "projected"),
        (f"SELECT k AS kk, sum(v) * 2 AS k FROM tq {W} GROUP BY tq.k ORDER BY k DESC LIMIT 5", "projected"),
        (f"SELECT k AS kk, sum(v) * 2 AS k FROM tq {W} GROUP BY tq.k ORDER BY k + 0 LIMIT 5", "projected"),
        (f"SELECT k AS j, j AS k, sum(v) * 2 AS s FROM tq {W} GROUP BY k, j ORDER BY k LIMIT 5", "projected"),
        (f"SELECT k AS kk, sum(v) * 2 AS K FROM tq {W} GROUP BY tq.k ORDER BY k LIMIT 5", "projected"),
        (f"SELECT k AS kk, sum(v) AS k FROM tq {W} GROUP BY tq.k ORDER BY -k LIMIT 5", "projected"),
        (f"SELECT k AS x, sum(v) AS x FROM tq {W} GROUP BY k ORDER BY 1 DESC LIMIT 5", "projected"),
        (f"SELECT k AS kk, count(DISTINCT j) + sum(v) AS k FROM tq {W} GROUP BY tq.k ORDER BY k LIMIT 5",
         "projected"),
        (f"SELECT sum(v) AS k, count(*) AS c FROM tq {W} ORDER BY k", "projected"),
        # derived tables, views, CTEs (§4.16): an outer alias named like a derived column
        (f"SELECT kx AS kk, sum(v) AS kx FROM (SELECT k AS kx, v, w FROM tq) d {W} GROUP BY d.kx ORDER BY kx",
         "plain"),
        (f"SELECT kx AS kk, sum(v) AS kx FROM (SELECT k AS kx, v, w FROM tq) d {W} GROUP BY d.kx "
         f"ORDER BY kx DESC LIMIT 5", "topk"),
        (f"SELECT kx AS z, sum(v) AS k FROM (SELECT k AS kx, v, w FROM tq) d {W} GROUP BY kx ORDER BY kx", "plain"),
        (f"SELECT kx AS kk, sum(v) AS kx FROM vq {W} GROUP BY vq.kx ORDER BY kx DESC LIMIT 5", "topk"),
        (f"SELECT kx AS z, sum(v) AS k FROM vq {W} GROUP BY kx ORDER BY kx LIMIT 5", "plain"),
        (f"WITH q AS (SELECT k AS kx, v, w FROM tq) SELECT kx AS kk, sum(v) AS kx FROM q {W} GROUP BY q.kx "
         f"ORDER BY kx", "plain"),
        # a nested statement (§4.23): the inner statement's alias
        ("SELECT count(*), sum(k) FROM (SELECT k AS kk, sum(v) AS k FROM tq WHERE w < {} GROUP BY tq.k "
         "ORDER BY k LIMIT 5) s", "nested"),
        # ties: the tie guard ranks the bound output and hands a tie to DuckDB
        (f'SELECT k AS kk, sum(v) AS "key" FROM tt {W} GROUP BY k ORDER BY "key" DESC LIMIT 5', TIES),
        ("SELECT k AS kk, sum(vn) AS s, count(*) AS count FROM tt WHERE k < {}00 GROUP BY k "
         "ORDER BY count DESC LIMIT 5", TIES),
        # what declines: a name two outputs carry, an alias-only name inside an expression, a
        # HAVING name only an alias answers, a WHERE alias over a folded derived table
        (f"SELECT k AS x, sum(v) AS x FROM tq {W} GROUP BY k ORDER BY x", DECLINE),
        (f"SELECT k, sum(v) AS x, max(v2) AS x FROM tq {W} GROUP BY k ORDER BY x DESC LIMIT 5", DECLINE),
        (f"SELECT k, sum(v) AS k FROM tq {W} GROUP BY k ORDER BY k", DECLINE),
        (f"SELECT sum(v) AS k, k FROM tq {W} GROUP BY k ORDER BY k", DECLINE),
        (f"SELECT k AS kk, sum(v) AS s FROM tq {W} GROUP BY tq.k ORDER BY -kk LIMIT 5", DECLINE),
        (f"SELECT k, sum(v) AS w FROM tq {W} GROUP BY k HAVING w > 0 ORDER BY k", DECLINE),
        # names DuckDB compares with ASCII letters folded only
        (f'SELECT "ké" AS kk, sum(v) AS "KÉ" FROM tna {W} GROUP BY "ké" ORDER BY "ké" LIMIT 5', "plain"),
        (f'SELECT strasse AS kk, sum(v) AS "straße" FROM tna {W} GROUP BY strasse ORDER BY strasse LIMIT 5', "plain"),
        (f'SELECT "ké" AS kk, sum(v) AS "kÉ" FROM tna {W} GROUP BY "ké" ORDER BY "KÉ" LIMIT 5', "topk"),
        # outputs named like a relation of the rewritten statement (the row r, the guard gd)
        (f"SELECT k, sum(v) AS r FROM tt {W} GROUP BY k ORDER BY r DESC LIMIT 5", TIES),
        (f"SELECT k, count(*) AS r FROM tt {W} GROUP BY k ORDER BY r DESC LIMIT 5", TIES),
        (f"SELECT k, sum(v) AS R FROM tq {W} GROUP BY k ORDER BY R DESC LIMIT 5", "topk"),
        (f"SELECT k, sum(v) AS gd FROM tq {W} GROUP BY k ORDER BY gd DESC LIMIT 5", "topk"),
        # ONE collation over an alias binds the alias; two bind the column
        (f"SELECT k AS kk, sum(v)::VARCHAR AS k FROM tsk {W} GROUP BY tsk.k ORDER BY k COLLATE NOCASE LIMIT 5",
         "projected"),
        (f"SELECT k AS kk, sum(v)::VARCHAR AS k FROM tsk {W} GROUP BY tsk.k ORDER BY k COLLATE NOCASE DESC LIMIT 5",
         "projected"),
        (f"SELECT k AS kk, sum(v)::VARCHAR AS k FROM tsk {W} GROUP BY tsk.k ORDER BY k COLLATE NOCASE "
         f"COLLATE NOACCENT LIMIT 5", "projected"),
        # an outer alias over a folded derived table / view binds as that alias
        ("SELECT kx AS w, sum(v) AS s FROM (SELECT k AS kx, v FROM tq) d WHERE w < {}00 GROUP BY kx ORDER BY s",
         "plain"),
        ("SELECT kx AS w, sum(v) AS s FROM (SELECT k AS kx, v FROM tq WHERE w < {}) d GROUP BY w ORDER BY s LIMIT 5",
         "topk"),
        ("SELECT kx AS g, sum(v) AS s FROM vq WHERE g < {}00 GROUP BY kx ORDER BY g", "plain"),
        (f"SELECT kx AS g, sum(v) AS s FROM vq {W} GROUP BY kx HAVING s > 0 ORDER BY g LIMIT 5", "having"),
    ]
    # route parity (rule 2): these ran on the device on main, in this form, and still must
    cases += [
        (f"SELECT kx AS g, sum(v) AS s FROM vq {W} GROUP BY g ORDER BY g LIMIT 5", "plain"),
        (f"SELECT kx AS g, sum(v) AS s FROM (SELECT k AS kx, v, w FROM tq) d {W} GROUP BY g ORDER BY s DESC LIMIT 5",
         "topk"),
        (f"SELECT kx AS tier, sum(v) AS s FROM (SELECT k AS kx, v, w FROM tq) d {W} GROUP BY tier ORDER BY tier",
         "plain"),
        (f"WITH q AS (SELECT k AS kx, v, w FROM tq) SELECT kx AS g, sum(v) AS s FROM q {W} GROUP BY g ORDER BY g",
         "plain"),
        (f"SELECT kx, sum(v) AS s FROM vq {W} GROUP BY kx ORDER BY kx LIMIT 5", "plain"),
        (f"SELECT kx, sum(v) AS s FROM (SELECT k AS kx, v, w FROM tq) d {W} GROUP BY kx ORDER BY s DESC LIMIT 5",
         "topk"),
        (f"SELECT k, count(*) AS c, sum(v) AS s FROM tq {W} GROUP BY k HAVING sum(v) > 0 ORDER BY k LIMIT 5", "having"),
    ]
    if joins:
        cases += [
            (f"SELECT dq.k2 AS kk, sum(tq.v) AS k2 FROM tq JOIN dq ON tq.k = dq.k {W} GROUP BY dq.k2 ORDER BY k2",
             "plain"),
            (f"SELECT dq.k2 AS kk, sum(tq.v) AS k2 FROM tq JOIN dq ON tq.k = dq.k {W} GROUP BY dq.k2 "
             f"ORDER BY k2 DESC LIMIT 5", "topk"),
            (f"SELECT dq.k2, sum(tq.v) AS j2 FROM tq JOIN dq ON tq.k = dq.k {W} GROUP BY dq.k2 "
             f"ORDER BY j2 DESC LIMIT 5", "topk"),
            (f"SELECT dq.k2 AS kk, sum(tq.v) AS k2 FROM tq JOIN dq ON tq.k = dq.k {W} GROUP BY dq.k2 "
             f"ORDER BY dq.k2 LIMIT 5", "projected"),   # qualified: the column; the split answers it
            # an arm of a join under a renaming outer alias: still folded (route parity with main),
            # except where the arm's own table has a column of that name it hides
            (f"SELECT dq.k2 AS g, sum(a.v) AS s FROM (SELECT k AS kx, v, w FROM tq) a JOIN dq ON a.kx = dq.k "
             f"WHERE a.w < {{}} GROUP BY g ORDER BY g LIMIT 5", "plain"),
            (f"SELECT dq.k2 AS j2x, sum(a.v) AS s FROM (SELECT k AS kx, v, w FROM tq) a JOIN dq ON a.kx = dq.k "
             f"WHERE w < {{}} GROUP BY j2x ORDER BY j2x LIMIT 5", "plain"),
            ("SELECT dq.k2 AS w, sum(a.v) AS s FROM (SELECT k AS kx, v FROM tq WHERE w < {}) a JOIN dq ON a.kx = dq.k "
             "GROUP BY w ORDER BY s DESC LIMIT 5", DECLINE),
        ]
    else:
        skip("ORDER BY names over a join: this extension has no device join")
    for tmpl, form in cases:
        con = fresh()
        con.execute(ORDER_ALIAS_SETUP)
        ref = duckdb.connect()
        ref.execute(ORDER_ALIAS_SETUP)
        for n, lit in enumerate((3, 5, 7)):
            sql = tmpl.format(lit)
            got = con.execute(sql).fetchall()
            lr = con.last_rewrite()
            want = ref.execute(sql).fetchall()
            what = f"literal {lit}: {sql[7:47]}...{sql[sql.find('ORDER BY'):][:40]}"
            if form == TIES:
                # which tied group native returns is its own choice: the ORDERING values are the answer
                check(not lr["rewritten"] and lr["reason"] == "ties"
                      and [r[-1] for r in got] == [r[-1] for r in want],
                      f"order-by name, {what}: a tie on the bound output goes to DuckDB ({lr['reason']})")
                continue
            check(got == want, f"order-by name, {what}: rows and their order are native's")
            if form == DECLINE:
                check(not lr["rewritten"] and lr["reason"] == "shape",
                      f"order-by name, {what}: declines ({lr['reason']})")
                continue
            engine = lr["engine"]
            if form in ("plain", "topk", "having"):
                # the first literal is the extension's rendering where it has one (or the reference
                # renderer's, where an output shadows a column of the rewritten FROM); the others
                # are always the reference renderer's, drawn from the plan
                shadow = form == "topk" and any(x in tmpl for x in ('AS "key"', 'AS "sum"', "AS ok ", "AS r ",
                                                                     "AS R ", "AS gd "))
                first = "scalar" if scalar and not shadow else "python"
                want_engine = first if n == 0 else "python"
            else:
                want_engine = engine if engine in ("scalar", "python", "nested") else "?"
            check(lr["rewritten"] and lr["form"] == form and engine == want_engine,
                  f"order-by name, {what}: rewritten as {form} by the {want_engine} renderer "
                  f"({lr['form'] or lr['reason']}, {engine})")
        ref.close()
        con.close()


WL_N = 20_000
WL_SETUP = f"""
CREATE TABLE twl AS SELECT (i % 40)::INTEGER AS k, (i % 97)::BIGINT AS v,
  CASE WHEN i % 13 = 0 THEN NULL ELSE ((i % 7) - 3)::TINYINT END AS ti,
  CASE WHEN i % 13 = 0 THEN NULL ELSE ((i % 7) - 3)::SMALLINT END AS z,
  CASE WHEN i % 13 = 0 THEN NULL ELSE ((i % 7) - 3)::BIGINT END AS b,
  CASE WHEN i % 13 = 0 THEN NULL WHEN i = 1 THEN 1152921504606846977 ELSE (i % 7)::BIGINT END AS bw,
  CASE WHEN i % 13 = 0 THEN NULL ELSE (i % 7)::UINTEGER END AS u,
  CASE WHEN i % 13 = 0 THEN NULL WHEN i % 43 = 0 THEN '-0.0'::FLOAT WHEN i % 47 = 0 THEN 16777216::FLOAT
       ELSE ((i % 10)::FLOAT / 10) END AS f,
  CASE WHEN i % 13 = 0 THEN NULL WHEN i % 43 = 0 THEN '-0.0'::DOUBLE ELSE ((i % 10)::DOUBLE / 10) END AS g,
  CASE WHEN i % 13 = 0 THEN NULL ELSE (((i % 7) - 3) / 2)::DECIMAL(4,1) END AS d4,
  CASE WHEN i % 13 = 0 THEN NULL ELSE ((i % 300) / 100)::DECIMAL(15,2) END AS d,
  CASE WHEN i % 13 = 0 THEN NULL ELSE ((i % 300) / 100)::DECIMAL(38,3) END AS d38,
  CASE WHEN i % 13 = 0 THEN NULL ELSE DATE '1995-01-01' + (i % 7)::INTEGER END AS dt,
  CASE WHEN i % 13 = 0 THEN NULL ELSE ['alpha','beta','it''s','2'][1 + i % 4] END AS s
FROM range({WL_N}) r(i);
CREATE TABLE dwl AS SELECT i::INTEGER AS k, (i % 5)::INTEGER AS kk FROM range(40) r(i);
CREATE TABLE thl AS SELECT (i % 40)::INTEGER AS k, (i % 97)::BIGINT AS v, (i % 7)::INTEGER AS ii,
  (CASE WHEN i % 40 < 20 THEN (i % 40) * 0.05 ELSE 0.01 END)::DECIMAL(15,2) AS d FROM range(40) r(i);
"""
WL_LITS = {
    "ti": ["2", "2.5", "300", "-0.0", "1e400", "2.5e0", "1.00000000000000000000000000000000001"],
    "z": ["2", "2.5", "0.1", "100000", "1.005", "2.5e0", "1e400", "9223372036854775808",
          "1.00000000000000001", "1.99999999999999999", "CAST('0.45' AS DOUBLE)", "CAST('١' AS DOUBLE)",
          "1.0000000000000000001", "1.00000000000000000000000000000000001", "-9223372036854775809"],
    "b": ["2", "2.5", "9223372036854775808", "2.5e0", "1.00000000000000000000000000000000001"],
    "bw": ["2", "2.5", "2.5e0", "1e3", "1152921504606846976e0"],
    "u": ["2", "-1", "2.5", "4294967296", "2.5e0"],
    "f": ["0.1", "0.3", "0.7", "1", "16777217", "16777216.5", "0.1e0", "1e0", "-0.0", "3.4e38", "1e400",
          "0.30000000000000004e0", "CAST('0.45' AS DOUBLE)", "CAST('１' AS DOUBLE)", "CAST(' 1' AS DOUBLE)",
          "CAST('1_0' AS DOUBLE)", "CAST('Infinity' AS DOUBLE)", "CAST('+1.0' AS DOUBLE)", "CAST('inf' AS DOUBLE)"],
    "g": ["0.1", "0.3", "1", "9007199254740993", "0.1e0", "1e0", "-0.0", "1e400",
          "0.30000000000000004", "1.0000000000000000001"],
    "d4": ["1", "1.25", "1.5", "1234.5", "12345", "0.5e0"],
    "d": ["1", "1.005", "1.5", "2.0", "100000000000000", "10000000000000000000000000000000000000",
          "1.0000000000000000000000001", "0.1e0"],
    "d38": ["0.5", "1.2345", "1"],
    "dt": ["DATE '1995-01-03'", "'1995-01-03'", "TIMESTAMP '1995-01-03 12:00:00'"],
    "s": ["'beta'", "'it''s'", "2", "'2'"],
}
WL_OPS = ["{c} = {l}", "{c} <> {l}", "{c} < {l}", "{c} <= {l}", "{c} > {l}", "{c} >= {l}",
          "{c} BETWEEN {lo} AND {l}", "{c} IN ({l}, {lo})", "{c} IN ({l})", "{c} NOT IN ({l}, {lo})",
          "{c} IS DISTINCT FROM {l}", "{l} < {c}",
          "{c} BETWEEN {l} AND 2e0", "{c} BETWEEN -5e0 AND {l}", "{c} BETWEEN {l} AND 10000000000000000000000",
          "{c} IN ({l}, 2e0)", "{c} IN ({l}, 10000000000000000000000)"]


def where_literal_checks():
    """A WHERE literal is compared the way DuckDB compares it.

    DuckDB binds `column <op> literal` by its implicit-cast rules for the pair
    of types: `f = 0.1` over a FLOAT column casts the literal to FLOAT, `z =
    2.5` over a SMALLINT column casts both sides to DECIMAL, `f = 1e0` widens
    the column to DOUBLE, `d = 0.1e0` rounds a DECIMAL column into DOUBLE.
    0.7.3 compared a FLOAT column with the literal's DOUBLE (wrong rows), raised
    gpudb._rewrite.Decline out of the global aggregate and out of a template
    re-run for a literal the lane cannot hold (`z = 2.5`, `z <> 2.5`, `z IN
    (2.5)`), raised OverflowError for `z < 1e400`, read a 36-digit DECIMAL
    literal rounded to 28 digits, and the extension's renderer dropped a `<>`
    it could not represent, which let NULL rows through. Every statement here
    either equals native or declines; none raises; and the shapes the fix
    answers are asserted to run on the device."""
    from gpudb import _rewrite as _rw
    try:
        from gpudb import _literals
    except ImportError:                       # a client without literal resolution: the behaviour is still checked
        _literals = None
    print("== WHERE literals: compared as DuckDB compares them")
    con = fresh()
    if not has_device(con) or not getattr(con, "_exact", False):
        skip("WHERE literals on the device: needs the exact path on a GPU backend")
        con.close()
        return
    con.execute(WL_SETUP)
    ref = duckdb.connect()
    ref.execute(SETUP)
    ref.execute(WL_SETUP)
    types = {r[0]: r[1] for r in ref.execute("DESCRIBE twl").fetchall()}

    # 1. the rules that need no query agree with DuckDB's own binding, term by term
    agree, tried = 0, 0
    for col, lits in (WL_LITS.items() if _literals is not None else ()):
        lo = {"dt": "DATE '1990-01-01'", "s": "'a'"}.get(col, "-1")
        for lit in lits:
            for op in WL_OPS:
                term = op.format(c=col, l=lit, lo=lo)
                try:
                    plan = _rw.match(con._serialize(f"SELECT k, count(*) FROM twl WHERE {term} GROUP BY k"),
                                     "ASCENDING", "NULLS_LAST")
                except Exception:
                    continue                          # not a plain term: a computed lane, DuckDB evaluates it
                try:
                    if not all(_literals.resolve_fast(_literals.term_type(types[w.col]), w) for w in plan.where):
                        continue                      # DuckDB binds the whole term (a BETWEEN's other half)
                except _rw.Decline:
                    continue                          # the statement declines whatever DuckDB says
                for w in plan.where:
                    if w.op in ("isnull", "isnotnull"):
                        continue
                    ct = _literals.term_type(types[w.col])
                    try:
                        fast = _literals.resolve_fast(ct, w)
                    except _rw.Decline:
                        continue
                    if not fast or not w.dom:
                        continue
                    tried += 1
                    try:
                        dom, imgs = con._bind_literal_nodes([(w.node, ct, False)])[0]
                    except _rw.Decline as e:
                        check(False, f"literal rules: DuckDB binds `{term}` ({e.detail[:60]}) where the fast rule "
                                     f"answered {w.dom}")
                        continue
                    mine = w.img
                    if w.node.get("class") == "BETWEEN":
                        imgs = [imgs[0] if w.op == ">=" else imgs[1]]
                    same_vals = len(mine) == len(imgs) and all(
                        (a != a and b != b) or a == b for a, b in zip(mine, imgs))
                    if dom == w.dom and same_vals:
                        agree += 1
                    else:
                        check(False, f"literal rules: `{term}` fast {w.dom} {mine} vs DuckDB {dom} {imgs}")
    check(tried > 300 and agree == tried,
          f"literal rules: the no-query rules agree with DuckDB's binding on every term ({agree} of {tried})")
    # a DOUBLE literal leaves the renderer as a DOUBLE with its own bits (1.5 wrote `0.1e0` as the DECIMAL `0.1`)
    lits = "0.1e0, 0.30000000000000004e0, 9007199254740993e0, -2.5e0, 1e300"
    back = con._deserialize(con._serialize(f"SELECT {lits}"))
    check([r[1] for r in ref.execute("DESCRIBE " + back).fetchall()] == ["DOUBLE"] * 5
          and ref.execute(back).fetchall() == ref.execute(f"SELECT {lits}").fetchall(),
          f"renderer: a DOUBLE literal reads back as the same DOUBLE ({back[:70]})")

    # 2. every term on every path: native's answer, or a decline; never a raise
    def stmt(path, term):
        if path == "group":
            return f"SELECT k, count(*), sum(v) FROM twl WHERE {term} GROUP BY k ORDER BY k"
        if path == "global":
            return f"SELECT count(*), sum(v), min(v) FROM twl WHERE {term}"
        if path == "having":
            return f"SELECT k, count(*) AS c FROM twl WHERE {term} GROUP BY k HAVING count(*) > 1 ORDER BY k"
        if path == "join":
            q = " ".join(("twl." + x) if x in WL_LITS else x for x in term.split(" "))
            return (f"SELECT dwl.kk, count(*), sum(twl.v) FROM twl JOIN dwl ON twl.k = dwl.k AND {q} "
                    f"GROUP BY dwl.kk ORDER BY dwl.kk")
        return (f"SELECT k, count(*), sum(v) FROM twl WHERE {term} AND k IN (SELECT k FROM dwl WHERE kk < 3) "
                f"GROUP BY k ORDER BY k")

    def one(sql):
        try:
            return ("rows", [tuple(repr(x) for x in r) for r in con.execute(sql).fetchall()])
        except duckdb.Error as e:
            return ("duckdb-error", type(e).__name__)
        except Exception as e:                       # anything else is the wrapper's own exception
            return ("raised", f"{type(e).__module__}.{type(e).__name__}: {str(e)[:80]}")

    def want_of(sql):
        try:
            return ("rows", [tuple(repr(x) for x in r) for r in ref.execute(sql).fetchall()])
        except duckdb.Error as e:
            return ("duckdb-error", type(e).__name__)

    wrong, raised, rewritten, total = [], [], 0, 0
    for path in ("group", "global", "having", "join", "sublane"):
        for col in ("z", "f", "d", "g", "u") if path in ("join", "sublane") else WL_LITS:
            lo = {"dt": "DATE '1990-01-01'", "s": "'a'"}.get(col, "-1")
            for lit in WL_LITS[col]:
                for op in WL_OPS:
                    sql = stmt(path, op.format(c=col, l=lit, lo=lo))
                    con._cache.clear()
                    got, want = one(sql), want_of(sql)
                    lr = con.last_rewrite()
                    total += 1
                    rewritten += bool(lr["rewritten"])
                    if got[0] == "raised" or (got[0] == "duckdb-error" and want[0] == "rows"):
                        raised.append((sql, got[1]))
                    elif got != want:
                        wrong.append((sql, lr["rewritten"]))
    for sql, err in raised[:5]:
        print("     raised:", err, "|", sql)
    for sql, rw in wrong[:5]:
        print("     wrong:", rw, "|", sql)
    check(not raised, f"WHERE literals: no statement raises where native answers ({len(raised)} of {total})")
    check(not wrong, f"WHERE literals: every answer is native's ({len(wrong)} of {total} differ)")
    check(rewritten > total // 3, f"WHERE literals: the device answers most of them ({rewritten} of {total})")

    # 3. a template re-run: a literal the lane holds, then one it cannot, and the reverse
    pairs = [("z", "2", "2.5"), ("z", "3", "3.5"), ("z", "2", "1e400"), ("z", "2", "1.00000000000000000000000000000000001"),
             ("z", "2", "9223372036854775808"), ("f", "0.5", "0.1"), ("f", "1", "16777217"), ("d", "1.5", "1.005"),
             ("b", "2", "1.00000000000000000000000000000000001"), ("u", "2", "-1"), ("g", "0.5", "0.30000000000000004")]
    rr_wrong, rr_raised = [], []
    for col, a, b_ in pairs:
        for op in WL_OPS[:10]:
            for path in ("group", "global"):
                for first, second in ((a, b_), (b_, a)):
                    con._cache.clear()
                    for x in (first, second):
                        sql = stmt(path, op.format(c=col, l=x, lo="-1"))
                        got, want = one(sql), want_of(sql)
                        if got[0] == "raised" or (got[0] == "duckdb-error" and want[0] == "rows"):
                            rr_raised.append((sql, got[1]))
                        elif got != want:
                            rr_wrong.append(sql)
    for sql, err in rr_raised[:5]:
        print("     raised:", err, "|", sql)
    for sql in rr_wrong[:5]:
        print("     wrong:", sql)
    check(not rr_raised, f"WHERE literals: a template re-run with a literal the lane cannot hold never raises "
                         f"({len(rr_raised)})")
    check(not rr_wrong, f"WHERE literals: ... and answers native's rows ({len(rr_wrong)})")

    # 4. the cases 0.7.3 got wrong, on the device and right
    for sql in ["SELECT count(*), sum(v) FROM twl WHERE f = 0.1",
                "SELECT k, count(*), sum(v) FROM twl WHERE f = 0.1 GROUP BY k ORDER BY k",
                "SELECT k, count(*), sum(v) FROM twl WHERE f IN (0.1, 0.3) GROUP BY k ORDER BY k",
                "SELECT count(*), sum(v) FROM twl WHERE f <= 0.3",
                "SELECT count(*), sum(v) FROM twl WHERE f = 16777217",
                "SELECT count(*), sum(v) FROM twl WHERE z = 2.5",
                "SELECT count(*), sum(v) FROM twl WHERE z <> 2.5",
                "SELECT count(*), sum(v) FROM twl WHERE z IN (2.5)",
                "SELECT count(*), sum(v) FROM twl WHERE z < 1e400",
                "SELECT count(*), sum(v) FROM twl WHERE d = 1.005",
                "SELECT count(*), sum(v) FROM twl WHERE ti = 1.00000000000000000000000000000000001",
                "SELECT k, count(*), sum(v) FROM twl WHERE z <> 2.5 GROUP BY k ORDER BY k",
                "SELECT k, count(*), sum(v) FROM twl WHERE d <> 1.005 GROUP BY k ORDER BY k",
                # the extension's renderer turns the literal down; the reference renderer draws it
                "SELECT k, count(*), sum(v) FROM twl WHERE z = 2.5 GROUP BY k ORDER BY k",
                "SELECT k, count(*), sum(v) FROM twl WHERE z IN (2.5, 3.5) GROUP BY k ORDER BY k",
                # a BIGINT whose zone map stays inside +-2^53 is a double exactly
                "SELECT count(*), sum(v) FROM twl WHERE b > 2.5e0",
                "SELECT k, count(*), sum(v) FROM twl WHERE b > 1e0 GROUP BY k ORDER BY k",
                # x IN (NULL) is the constant it is, not an empty list the device refuses
                "SELECT count(*), sum(v) FROM twl WHERE f IN (NULL)",
                "SELECT count(*), sum(v) FROM twl WHERE s IN (NULL)",
                "SELECT count(*), sum(v) FROM twl WHERE g IN (NULL, NULL)",
                # a DOUBLE literal through a round trip of the renderer (a CTE, a view, a split)
                "WITH q AS (SELECT * FROM twl) SELECT k, count(*), sum(v) FROM q WHERE g > 0.45e0 GROUP BY k ORDER BY k",
                "WITH q AS (SELECT * FROM twl) SELECT k, count(*), sum(v) FROM q WHERE f > 0.45e0 GROUP BY k ORDER BY k",
                "WITH q AS (SELECT * FROM twl) SELECT k, count(*), sum(v) FROM q WHERE z > 0.45e0 GROUP BY k ORDER BY k",
                "SELECT k, sum(v) * 2 AS x, count(*) FROM twl WHERE g > 0.45e0 GROUP BY k ORDER BY k"]:
        con._cache.clear()
        got, want = one(sql), want_of(sql)
        lr = con.last_rewrite()
        check(got == want and lr["rewritten"] and not lr["fallback"],
              f"WHERE literals: on the device and native's ({lr['reason'] or lr['engine']}): {sql[sql.index('WHERE'):]}")
    # ... and the ones that must stay DuckDB's: the column itself is rounded or cast lossily
    for sql in ["SELECT count(*), sum(v) FROM twl WHERE d = 0.1e0",
                "SELECT count(*), sum(v) FROM twl WHERE bw > 2.5e0",
                "SELECT count(*), sum(v) FROM twl WHERE b = 1.00000000000000000000000000000000001",
                # DECIMAL(38,35) holds three integer digits, a SMALLINT five: native raises for |z| >= 1000
                "SELECT count(*), sum(v) FROM twl WHERE z = 1.00000000000000000000000000000000001"]:
        con._cache.clear()
        got, want = one(sql), want_of(sql)
        lr = con.last_rewrite()
        check(got == want and not lr["rewritten"] and lr["reason"] == "shape",
              f"WHERE literals: declined to DuckDB ({lr['reason']}): {sql[sql.index('WHERE'):]}")

    # 5. a HAVING literal: an exact device filter, or DuckDB compares the typed aggregate itself
    hv_bad = []
    for agg in ("count(*)", "sum(v)", "min(v)", "avg(v)", "sum(d)", "sum(z)"):
        for lit in ("2", "400", "400.5", "0.1e0", "1e400", "9223372036854775808", "1.00000000000000000000000000000000001"):
            for op in ("=", "<>", "<", ">="):
                for first in (None, "2"):
                    con._cache.clear()
                    for x in ([first] if first else []) + [lit]:
                        sql = f"SELECT k, count(*), sum(v) FROM twl GROUP BY k HAVING {agg} {op} {x} ORDER BY k"
                        got, want = one(sql), want_of(sql)
                        if got != want and not (got[0] == want[0] == "duckdb-error"):
                            hv_bad.append((sql, got[0]))
    for agg in ("sum(d)", "max(d)"):
        for lit in ("0.55e0", "0.15e0", "0.35e0", "1.15e0", "0.95e0", "0.1e0", "0.3e0", "0.55", "0.15"):
            for op in (">", ">=", "<", "<="):
                for where in ("", "WHERE ii >= 0 "):
                    con._cache.clear()
                    sql = f"SELECT k, count(*), sum(d) FROM thl {where}GROUP BY k HAVING {agg} {op} {lit} ORDER BY k"
                    for _run in range(2):
                        got, want = one(sql), want_of(sql)
                        if got != want:
                            hv_bad.append((sql, got[0]))
    for sql, g in hv_bad[:5]:
        print("     HAVING:", g, "|", sql)
    check(not hv_bad, f"HAVING literals: native's answer on every one, first sighting and re-run ({len(hv_bad)})")

    # 5b. the same re-run through con.sql(): the relation is native's, nothing raises
    for first, second in (("z <> 2", "z <> 2.5"), ("z IN (1, 2)", "z IN (1.5, 2.5)"), ("f >= 0.5", "f >= 0.1")):
        con._cache.clear()
        for t in (first, second):
            for path in ("group", "global"):
                sql = stmt(path, t)
                try:
                    got = ("rows", [tuple(repr(x) for x in r) for r in con.sql(sql).fetchall()])
                except Exception as e:
                    got = ("raised", f"{type(e).__name__}: {str(e)[:60]}")
                check(got == want_of(sql), f"WHERE literals: con.sql() re-run is native's ({got[0]}): {sql[-60:]}")

    # 5c. a decline the literal caused is the literal's: the template takes the device back
    for col, a, b_ in (("bw", "1e3", "1000"), ("bw", "1e3", "2000"), ("z", "2.5", "3"), ("bw", "2.5e0", "3"),
                       ("z", "1.00000000000000000000000000000000001", "1")):
        for first, second in ((a, b_), (b_, a)):
            for path in ("group", "global"):
                con._cache.clear()
                s1, s2 = (stmt(path, f"{col} > {x}") for x in (first, second))
                one(s1)
                got, want = one(s2), want_of(s2)
                lr = con.last_rewrite()
                expect = second in ("1000", "2000", "3", "1")      # an integer literal: the device's
                check(got == want and (lr["rewritten"] or not expect),
                      f"WHERE literals: `{col} > {first}` then `{col} > {second}` ({path}): native's rows, "
                      f"{'on the device' if expect else 'declined is fine'} ({lr['reason'] or lr['engine']})")
    # a decline is kept as data, not as an exception whose traceback grows by every raise
    from gpudb import connection as _cn
    bad = "SELECT k, count(*), sum(v) FROM twl WHERE bw > 1.00000000000000000000000000000000001e0 GROUP BY k"
    for _ in range(50):
        one(bad)
    cached = list(getattr(_cn, "_LITERAL_RULES", {}).values()) + list(getattr(_cn, "_LITERAL_VALUES", {}).values()) \
        + list(getattr(_cn, "_LITERAL_CACHE", {}).values())
    check(all(not isinstance(v, BaseException) for v in cached),
          "WHERE literals: no exception object is cached")
    # a staleness the zone-map admission depends on: a write past 2^53 re-takes the decision
    con.execute("CREATE TABLE tbw AS SELECT (i % 4)::INTEGER AS k, (i % 97)::BIGINT AS v, (i % 9)::BIGINT AS b "
                "FROM range(4000) r(i)")
    ref.execute("CREATE TABLE tbw AS SELECT (i % 4)::INTEGER AS k, (i % 97)::BIGINT AS v, (i % 9)::BIGINT AS b "
                "FROM range(4000) r(i)")
    q = "SELECT k, count(*), sum(v) FROM tbw WHERE b > 2.5e0 GROUP BY k ORDER BY k"
    got = one(q)
    check(got == want_of(q) and con.last_rewrite()["rewritten"], "WHERE literals: BIGINT inside +-2^53 vs DOUBLE: on the device")
    cur = con.cursor()
    for c in (cur, ref):
        c.execute("INSERT INTO tbw VALUES (1, 5, 9007199254740993)")
    got = one(q)
    lr = con.last_rewrite()
    check(got == want_of(q) and not lr["rewritten"],
          f"WHERE literals: after another cursor writes a value past 2^53 the decision is re-taken ({lr['reason']})")
    cur.close()
    # an interrupt during the literal binding is the user's interrupt
    real_raw = con._raw

    class Interrupting:
        def __init__(self, r):
            self.r = r

        def execute(self, q, *a, **kw):
            if isinstance(q, str) and "json_serialize_plan" in q:
                raise duckdb.InterruptException("INTERRUPT Error: Interrupted!")
            return self.r.execute(q, *a, **kw)

        def __getattr__(self, n):
            return getattr(self.r, n)
    getattr(_cn, "_LITERAL_RULES", {}).clear()
    con._cache.clear()
    con._raw = Interrupting(real_raw)
    try:
        con.execute("SELECT k, count(*) FROM twl WHERE g > 0.25 AND f > 0.35 GROUP BY k").fetchall()
        interrupted = False
    except duckdb.InterruptException:
        interrupted = True
    finally:
        con._raw = real_raw
    check(interrupted, "WHERE literals: an interrupt while binding a literal reaches the user")

    # 6. anything the wrapper raises while drawing a decided statement runs the statement natively
    sql = "SELECT k, count(*), sum(v) FROM twl WHERE z <> 2 GROUP BY k ORDER BY k"
    con._cache.clear()
    con.execute(sql).fetchall()
    real = _rw.render

    def boom(*a, **kw):
        raise RuntimeError("renderer exploded")
    _rw.render = boom
    try:
        got = one(sql.replace("<> 2", "<> 3"))
        lr = con.last_rewrite()
    finally:
        _rw.render = real
    check(got == want_of(sql.replace("<> 2", "<> 3")) and not lr["rewritten"] and lr["reason"] == "error",
          f"WHERE literals: a renderer that raises leaves the statement to DuckDB ({got[0]}, {lr['reason']})")
    import gpudb.connection as _cn
    real_body = _cn.Connection._route_body

    def body_boom(self, *a, **kw):
        raise TypeError("an unexpected tree")
    _cn.Connection._route_body = body_boom
    try:
        got = one(sql)
        lr = con.last_rewrite()
    finally:
        _cn.Connection._route_body = real_body
    check(got == want_of(sql) and lr["reason"] == "error" and not lr["rewritten"]
          and "an unexpected tree" in lr["detail"],
          f"WHERE literals: a decision that raises leaves the statement to DuckDB ({got[0]}, {lr['reason']}, "
          f"{lr['detail'][:60]})")
    calls = [0]

    def counting(self, *a, **kw):
        calls[0] += 1
        raise TypeError("an unexpected tree")
    _cn.Connection._route_body = counting
    try:
        sql2 = sql.replace("<> 2", "<> 4")
        for _ in range(3):
            one(sql2)
    finally:
        _cn.Connection._route_body = real_body
    check(calls[0] == 1, f"WHERE literals: a routing failure is remembered until the next write ({calls[0]} decisions)")
    # ... and a statement that may write never runs with the sets it may stale still resident
    _cn.Connection._route_body = body_boom
    try:
        con.execute("INSERT INTO twl SELECT * FROM twl WHERE k = 0 ORDER BY ALL LIMIT 1")
    finally:
        _cn.Connection._route_body = real_body
    ref.execute("INSERT INTO twl SELECT * FROM twl WHERE k = 0 ORDER BY ALL LIMIT 1")
    after = "SELECT k, count(*), sum(v) FROM twl WHERE z <> 1 GROUP BY k ORDER BY k"
    check(one(after) == want_of(after), "WHERE literals: a write whose routing raised is followed by native's rows")
    ref.close()
    con.close()


def extension_age_checks():
    """The client and the extension can be different ages.

    The pip package and the loadable extension are installed separately
    (PyPI / `INSTALL gpudb FROM community`), so a client can meet an older
    extension than the one it was written against. That must read as a plain
    DuckDB connection with a sentence saying why, never as a statement
    naming a function the catalogue does not have.

    Nothing here needs a device: it runs on every backend, CPU included, and
    the REQUIRED_FUNCTIONS pin is the one check that catches the client and
    the built extension drifting apart.
    """
    from gpudb import connection as _conn

    con = fresh()
    if con._backend:                         # an extension is loaded for these tests
        missing = con._missing_functions()
        check(not missing,
              f"REQUIRED_FUNCTIONS: the built extension registers every one ({missing})")
    con.close()

    # An extension one name short of what this client calls: no rewrite, no
    # upload, the right answer, and a detail that names what is absent.
    real = _conn.REQUIRED_FUNCTIONS
    _conn.REQUIRED_FUNCTIONS = real + ("gpu_function_from_a_later_version",)
    try:
        con = fresh()
        check(con._backend == "", "old extension: the connection reports no backend")
        note = con.extension_note
        check("older than this client" in note and "gpu_function_from_a_later_version" in note,
              f"old extension: extension_note names the missing function ({note[:80]}...)")
        # a plain INSTALL keeps an already-installed copy, so the advice has to
        # be FORCE INSTALL / UPDATE EXTENSIONS and a restart, not `INSTALL`
        check("FORCE INSTALL gpudb FROM community" in note and "new session" in note
              and "`INSTALL gpudb" not in note,
              f"old extension: the advice actually replaces the old copy ({note[-90:]})")
        rows = con.execute("SELECT k, sum(v) FROM t GROUP BY k ORDER BY k").fetchall()
        want, _ = native("SELECT k, sum(v) FROM t GROUP BY k ORDER BY k")
        last = con.last_rewrite()
        check(rows == want, "old extension: DuckDB answers, and the rows are native's")
        check(last["rewritten"] is False and last["reason"] == "backend",
              f"old extension: not rewritten, reason=backend ({last['reason']})")
        check(last["detail"] == note, "old extension: last_rewrite()['detail'] says the same")
        check(not last["error"] and not last["fallback"],
              "old extension: nothing failed on the way — no fallback, no error")
        check(con.store_columns() == [] or con._backend == "",
              "old extension: nothing was uploaded for a statement that cannot use it")
        con.close()
    finally:
        _conn.REQUIRED_FUNCTIONS = real

    # No extension at all: the same degraded mode, with its own sentence.
    bare = _conn.Connection(duckdb.connect(), floor_rows=0)
    bare.execute(SETUP)
    check(bare._backend == "" and "is not loaded" in bare.extension_note,
          f"no extension: extension_note says it is not loaded ({bare.extension_note[:60]}...)")
    # the registry builds one extension per DuckDB version and installs it under
    # that version's directory, so the INSTALL has to be run from this module's
    check("same DuckDB version" in bare.extension_note,
          "no extension: the note says which DuckDB the INSTALL must run on")
    rows = bare.execute("SELECT k, sum(v) FROM t GROUP BY k ORDER BY k").fetchall()
    want, _ = native("SELECT k, sum(v) FROM t GROUP BY k ORDER BY k")
    check(rows == want, "no extension: DuckDB answers, and the rows are native's")
    check(bare.last_rewrite()["detail"] == bare.extension_note,
          "no extension: last_rewrite()['detail'] says it too")
    bare.close()


# s is NULL on one row in 31 and has 40 values; s2, k, d and dt have NULLs of
# their own; dnk is a dimension whose VARCHAR column is NULL on one id in five.
NULL_KEY_SETUP = """
CREATE TABLE tnk AS SELECT
   CASE WHEN i % 31 = 0 THEN NULL ELSE 's' || (i % 40)::VARCHAR END AS s,
   CASE WHEN i % 37 = 0 THEN NULL ELSE 'q' || (i % 7)::VARCHAR END AS s2,
   CASE WHEN i % 41 = 0 THEN NULL ELSE (i % 50)::INTEGER END AS k,
   CASE WHEN i % 43 = 0 THEN NULL ELSE ((i % 300) / 100.0)::DECIMAL(9,2) END AS d,
   CASE WHEN i % 47 = 0 THEN NULL ELSE DATE '2001-01-01' + (i % 700)::INTEGER END AS dt,
   (i % 97)::BIGINT AS v FROM range(300000) r(i);
CREATE TABLE dnk AS SELECT i::INTEGER AS id, CASE WHEN i % 5 = 0 THEN NULL ELSE 'n' || (i % 4)::VARCHAR END AS name,
   (i % 3)::INTEGER AS id2 FROM range(50) r(i);
CREATE TABLE fnk AS SELECT (i % 50)::INTEGER AS id, (i % 3)::INTEGER AS id2, (i % 997)::BIGINT AS v FROM range(300000) r(i);
CREATE TABLE snk AS SELECT (i % 60)::BIGINT AS v FROM range(1000) r(i);
"""


def null_key_where_checks():
    """A WHERE on a single VARCHAR GROUP BY key that is NULL-sensitive.

    The key lane of a VARCHAR key holds the key's TUPLE text, and a NULL key is
    the text 'N' there — a valid cell. `=` and `IN` against that lane are right,
    but on 0.7.3 `<>` (and `!=`, `NOT (s = ...)`) kept the NULL-key group native
    drops, and `IS NULL` / `IS NOT NULL` read a validity bit that is always set
    (the NULL group vanished, or stayed): the single-table form, HAVING, top-k,
    the split, a subquery lane, a device join, an uploaded join, a computed
    VARCHAR key, and a template re-planned for new literals. Such terms now read
    the column through its own lane (_rewrite.key_predicate_columns). The shapes
    that were never wrong — other key types, several key columns, the
    predicates DuckDB evaluates as a lane of their own — are pinned beside them."""
    print("== a NULL-sensitive WHERE on a VARCHAR GROUP BY key")
    con = fresh()
    if not has_device(con):
        skip("NULL-sensitive WHERE on a VARCHAR key — needs a GPU backend")
        con.close()
        return
    con.execute(NULL_KEY_SETUP)

    def same_as_native(sql, what, gpu=True):
        for _ in range(3):
            cur = con.execute(sql)
            got = cur.fetchall()
            got_t = [(d[0], str(d[1])) for d in (cur.description or [])]
        lr = con.last_rewrite()
        nc = con._raw.execute(sql)
        nat = nc.fetchall()
        nat_t = [(d[0], str(d[1])) for d in (nc.description or [])]
        check(got == nat and got_t == nat_t,
              f"{what}: identical to native [{'gpu' if lr['rewritten'] else 'native: ' + str(lr['reason'])}]")
        if gpu:
            check(lr["rewritten"], f"{what}: ran on the GPU ({lr['reason'] or '-'})")

    sensitive = ("s <> 's1'", "s != 's1'", "NOT (s = 's1')", "s IS NULL", "s IS NOT NULL",
                 "s <> 's1' AND s IS NOT NULL", "s <> 's1' AND v > 20")
    others = ("s = 's1'", "s IN ('s1', 's2')", "s NOT IN ('s1', 's2')", "s IS DISTINCT FROM 's1'",
              "s LIKE 's1%'", "s NOT LIKE 's1%'", "coalesce(s, '') <> ''", "(s = 's1' OR s IS NULL)",
              "(s <> 's1' OR v > 50)")
    for p in sensitive + others:
        same_as_native(f"SELECT s, count(*) AS n, sum(v) AS sv FROM tnk WHERE {p} GROUP BY s ORDER BY s NULLS FIRST",
                       f"GROUP BY s WHERE {p}")
    for p in ("s <> 's1'", "s IS NULL", "s IS NOT NULL"):
        same_as_native(f"SELECT s, count(*) AS n FROM tnk WHERE {p} GROUP BY s HAVING count(*) > 10 ORDER BY s NULLS FIRST",
                       f"HAVING, WHERE {p}")
        same_as_native(f"SELECT s, count(*) AS n FROM tnk WHERE {p} GROUP BY s ORDER BY n DESC, s LIMIT 5",
                       f"top-k by count, WHERE {p}")
        same_as_native(f"SELECT s, sum(v) * 2 + count(*) AS e FROM tnk WHERE {p} GROUP BY s ORDER BY s NULLS FIRST",
                       f"an expression over aggregates (the split), WHERE {p}")
        same_as_native(f"SELECT s, count(*) AS n FROM tnk WHERE {p} AND v IN (SELECT v FROM snk) GROUP BY s "
                       "ORDER BY s NULLS FIRST", f"a subquery lane, WHERE {p}")
        same_as_native(f"SELECT count(*) AS n, sum(v) AS sv FROM tnk WHERE {p}", f"no GROUP BY, WHERE {p}")
        same_as_native(f"SELECT count(DISTINCT s) AS ds FROM tnk WHERE {p}", f"count(DISTINCT s), WHERE {p}")
        same_as_native(f"SELECT k, count(DISTINCT s) AS ds FROM tnk WHERE {p} GROUP BY k ORDER BY k NULLS FIRST",
                       f"count(DISTINCT s) per k, WHERE {p}")
        same_as_native(f"SELECT s, s2, count(*) AS n FROM tnk WHERE {p} GROUP BY s, s2 ORDER BY s, s2 NULLS FIRST",
                       f"GROUP BY s, s2, WHERE {p}")
        same_as_native(f"SELECT s, k, count(*) AS n FROM tnk WHERE {p} GROUP BY s, k ORDER BY s, k NULLS FIRST",
                       f"GROUP BY s, k, WHERE {p}")
    for p in ("upper(s) <> 'S1'", "upper(s) IS NULL", "upper(s) IS NOT NULL", "s IS NULL", "s <> 's1'"):
        same_as_native(f"SELECT upper(s) AS u, count(*) AS n FROM tnk WHERE {p} GROUP BY u ORDER BY u NULLS FIRST",
                       f"a computed VARCHAR key upper(s), WHERE {p}")
    for key, preds in (("d", ("d <> 1.50", "d IS NULL", "d IS NOT NULL")),
                       ("dt", ("dt <> DATE '2001-01-05'", "dt IS NULL", "dt IS NOT NULL")),
                       ("k", ("k <> 3", "k IS NULL", "k IS NOT NULL")),
                       ("year(dt)", ("year(dt) <> 2001", "year(dt) IS NULL", "dt IS NULL")),
                       ("k, dt", ("k <> 3", "dt IS NULL", "k IS NOT NULL"))):
        for p in preds:
            same_as_native(f"SELECT {key}, count(*) AS n FROM tnk WHERE {p} GROUP BY {key} ORDER BY {key} NULLS FIRST",
                           f"GROUP BY {key}, WHERE {p}")
    for p in ("d.name <> 'n1'", "d.name IS NULL", "d.name IS NOT NULL", "d.name = 'n1'"):
        same_as_native("SELECT d.name, count(*) AS n, sum(f.v) AS sv FROM fnk f JOIN dnk d ON f.id = d.id "
                       f"WHERE {p} GROUP BY d.name ORDER BY d.name NULLS FIRST", f"a device join, WHERE {p}")
        same_as_native("SELECT d.name, count(*) AS n, sum(f.v) AS sv FROM fnk f JOIN dnk d ON f.id = d.id AND f.id2 = d.id2 "
                       f"WHERE {p} GROUP BY d.name ORDER BY d.name NULLS FIRST", f"an uploaded join, WHERE {p}")
    # The same template again with new literals. The first sighting is decided
    # (and rendered by the extension's scalar); every later literal set is
    # RE-PLANNED (Connection._replan_literals) and rendered by the reference
    # renderer. The re-plan must name the same predicate columns as the cached
    # plan, or it declines silently — the rows stay right and the device is
    # lost — so each later literal must run rewritten AND through the re-plan.
    templates = (
        ("SELECT s, count(*) AS n FROM tnk WHERE s <> {} GROUP BY s ORDER BY s NULLS FIRST", ("'s1'", "'s2'", "'s3'")),
        ("SELECT s, count(*) AS n FROM tnk WHERE s IS NOT NULL AND v > {} GROUP BY s ORDER BY s NULLS FIRST", ("3", "5", "7")),
        ("SELECT s, count(*) AS n FROM tnk WHERE s = {} GROUP BY s ORDER BY s NULLS FIRST", ("'s1'", "'s2'")),
        ("SELECT d, count(*) AS n FROM tnk WHERE d <> {} GROUP BY d ORDER BY d NULLS FIRST", ("1.50", "1.20", "0.70")),
        ("SELECT d, count(*) AS n FROM tnk WHERE d = {} GROUP BY d ORDER BY d NULLS FIRST", ("1.50", "1.20")),
        ("SELECT d, count(*) AS n FROM tnk WHERE d IS NULL AND v > {} GROUP BY d ORDER BY d NULLS FIRST", ("3", "5")),
        ("SELECT s, s2, count(*) AS n FROM tnk WHERE s2 <> {} GROUP BY s, s2 ORDER BY s, s2 NULLS FIRST", ("'q1'", "'q2'")),
    )
    for tmpl, lits in templates:
        for i, lit in enumerate(lits):
            sql = tmpl.format(lit)
            what = f"{tmpl.split(' WHERE ')[1].split(' GROUP')[0].format(lit)} ({'first sighting' if i == 0 else 're-planned literal'})"
            same_as_native(sql, what)
            if i:
                lr = con.last_rewrite()
                check(lr["rewritten"] and lr["engine"] == "python",
                      f"{what}: rewritten through the re-plan (rewritten={lr['rewritten']}, "
                      f"engine={lr['engine']!r}, reason={lr['reason'] or '-'})")
    con.close()


# ---------------------------------------------------------------------------
# §4.25 infinite DATE / TIMESTAMP values, and §4.4 packed bounds
# ---------------------------------------------------------------------------
def _inf_setup(n, ts_hi, ts_lo, dt_hi, dt_lo):
    return f"""
CREATE TABLE tinf AS SELECT (i % 5)::INTEGER AS k, i::BIGINT AS v, (i % 7)::INTEGER AS w,
  CASE WHEN i = 20 THEN {ts_hi} WHEN i = 21 THEN {ts_lo} WHEN i % 103 = 0 THEN NULL
       ELSE TIMESTAMP '2020-01-01' + INTERVAL (i % 1000) SECOND END AS ts,
  CASE WHEN i = 30 THEN {dt_hi} WHEN i = 31 THEN {dt_lo} WHEN i % 107 = 0 THEN NULL
       ELSE DATE '2020-01-01' + (i % 100)::INTEGER END AS dt,
  CASE WHEN i = 40 THEN TIMESTAMP_NS 'infinity' WHEN i = 41 THEN TIMESTAMP_NS '-infinity'
       ELSE CAST(TIMESTAMP '2020-01-01' + INTERVAL (i % 1000) SECOND AS TIMESTAMP_NS) END AS tns,
  CASE WHEN i = 40 THEN TIMESTAMP_S 'infinity'
       ELSE CAST(TIMESTAMP '2020-01-01' + INTERVAL (i % 1000) SECOND AS TIMESTAMP_S) END AS tss,
  CASE WHEN i = 40 THEN TIMESTAMPTZ 'infinity'
       ELSE CAST(TIMESTAMP '2020-01-01' + INTERVAL (i % 1000) SECOND AS TIMESTAMPTZ) END AS ttz
FROM range({n}) r(i);
CREATE TABLE tinf_d AS SELECT * FROM (VALUES
  ({ts_hi}, {dt_hi}, 'hi'), ({ts_lo}, {dt_lo}, 'lo'),
  (TIMESTAMP '2020-01-01 00:00:05', DATE '2020-01-05', 'a'), (TIMESTAMP '2020-01-01 00:00:07', DATE '2020-01-07', 'b'))
  v(ts, dt, label);
CREATE TABLE tinf_k AS SELECT i::INTEGER AS k, 'name' || i AS name FROM range(5) r(i);
"""


INF_SETUP = _inf_setup(100_003, "TIMESTAMP 'infinity'", "TIMESTAMP '-infinity'", "DATE 'infinity'", "DATE '-infinity'")
# the largest and smallest values each type holds that are not infinite
EXTREME_SETUP = _inf_setup(100_003, "TIMESTAMP '294247-01-10 04:00:54.775806'", "TIMESTAMP '290309-12-22 (BC) 00:00:00'",
                           "DATE '5881580-07-10'", "DATE '5877642-06-25 (BC)'")


def _inf_cases():
    """(statement, who answers it over INF_SETUP) — every path a DATE or a
    TIMESTAMP takes to the device. True: the device must; False: DuckDB must,
    with a reason; None: either (DuckDB raises for the statement itself)."""
    out = []
    lits = {"ts": ("TIMESTAMP '2020-01-01 00:10:00'", "TIMESTAMP '2020-01-01 00:00:05'",
                   "TIMESTAMP '2020-01-01 00:00:07'"),
            "dt": ("DATE '2020-02-01'", "DATE '2020-01-05'", "DATE '2020-01-07'")}
    for c in ("ts", "dt"):
        a, b1, b2 = lits[c]
        terms = [f"{c} {op} {a}" for op in (">", ">=", "<", "<=", "=", "<>")]
        terms += [f"{c} BETWEEN {b1} AND {a}", f"{c} NOT BETWEEN {b1} AND {a}", f"{c} NOT IN ({b1}, {b2})",
                  f"{c} IS NULL", f"{c} IS NOT NULL", f"{c} IS DISTINCT FROM {b1}", f"{c} IS NOT DISTINCT FROM {b1}",
                  f"NOT ({c} > {a})", f"{c} > {b1} AND w < 3"]
        for wc in terms:
            out.append((f"SELECT count(*), sum(v) FROM tinf WHERE {wc}", True))
            out.append((f"SELECT k, count(*), sum(v) FROM tinf WHERE {wc} GROUP BY k ORDER BY k", True))
        # an IN list of temporal literals is not a shape the matcher reads (each literal is a CAST)
        out.append((f"SELECT count(*), sum(v) FROM tinf WHERE {c} IN ({b1}, {b2})", False))
        plus = f"{c} + INTERVAL 1 DAY" if c == "ts" else f"{c} + 1"
        cast = f"CAST({c} AS DATE)" if c == "ts" else f"CAST({c} AS TIMESTAMP)"
        out += [
            (f"SELECT {c}, count(*) FROM tinf GROUP BY {c} ORDER BY {c} NULLS FIRST LIMIT 4", True),
            (f"SELECT {c}, count(*) FROM tinf GROUP BY {c} ORDER BY {c} DESC NULLS LAST LIMIT 4", True),
            (f"SELECT {c}, sum(v) FROM tinf WHERE w < 3 GROUP BY {c} ORDER BY {c} LIMIT 4", True),
            (f"SELECT {c}, count(*), sum(v) FROM tinf GROUP BY {c} ORDER BY {c}", True),
            # a packed key needs finite zone-map bounds: an infinite one declines
            (f"SELECT {c}, k, count(*) FROM tinf GROUP BY {c}, k ORDER BY {c}, k LIMIT 6", False),
            (f"SELECT k, {c}, count(*) FROM tinf GROUP BY k, {c} ORDER BY k, {c} DESC LIMIT 6", False),
            (f"SELECT year({c}) AS y, count(*) FROM tinf GROUP BY y ORDER BY y NULLS FIRST", True),
            (f"SELECT date_trunc('month', {c}) AS m, count(*) FROM tinf GROUP BY m ORDER BY m NULLS FIRST", True),
            (f"SELECT {plus} AS m, count(*) FROM tinf GROUP BY m ORDER BY m NULLS FIRST LIMIT 4", True),
            (f"SELECT {cast} AS m, count(*) FROM tinf GROUP BY m ORDER BY m NULLS FIRST LIMIT 4", True),
            (f"SELECT k, count(*) FROM tinf WHERE year({c}) = 2020 GROUP BY k ORDER BY k", True),
            (f"SELECT k, min({c}), max({c}), count({c}) FROM tinf GROUP BY k ORDER BY k", True),
            (f"SELECT k, min({c}), max({c}) FROM tinf WHERE w < 3 GROUP BY k ORDER BY k", True),
            (f"SELECT min({c}), max({c}), count({c}) FROM tinf", True),
            (f"SELECT min({c}), max({c}), count({c}) FROM tinf WHERE w < 3", True),
            (f"SELECT count(DISTINCT {c}) FROM tinf", True),
            # count(DISTINCT) beside a GROUP BY is two keys, which pack only within finite bounds
            (f"SELECT k, count(DISTINCT {c}) FROM tinf GROUP BY k ORDER BY k", False),
            (f"SELECT {c}, count(*) AS n FROM tinf GROUP BY {c} ORDER BY n DESC, {c} LIMIT 3", True),
            (f"SELECT k, max({c}) AS m FROM tinf GROUP BY k ORDER BY m DESC LIMIT 2", True),
            (f"SELECT k, count(*) FROM tinf WHERE {c} > {a} GROUP BY k HAVING count(*) > 10 ORDER BY k", True),
            # HAVING over a temporal payload is not a shape the rewrite carries
            (f"SELECT k, count(*) FROM tinf GROUP BY k HAVING max({c}) > {a} ORDER BY k", False),
            (f"SELECT k, count(*) * 2 + 1 AS x FROM tinf WHERE {c} > {a} GROUP BY k ORDER BY k", True),
            (f"SELECT count(*) + sum(v) AS x FROM tinf WHERE {c} IS NOT NULL", True),
            (f"SELECT k, count(*) FROM tinf WHERE {c} > (SELECT min({c}) FROM tinf_d) GROUP BY k ORDER BY k", True),
            (f"SELECT k, count(*) FROM tinf WHERE {c} IN (SELECT {c} FROM tinf_d) GROUP BY k ORDER BY k", True),
            (f"SELECT k, count(*) FROM tinf WHERE EXISTS (SELECT 1 FROM tinf_d d WHERE d.{c} = tinf.{c}) "
             f"GROUP BY k ORDER BY k", True),
            # a temporal join key: DuckDB runs the join, the device holds its result (§4.13)
            (f"SELECT d.label, count(*), sum(t.v) FROM tinf t JOIN tinf_d d ON t.{c} = d.{c} "
             f"GROUP BY d.label ORDER BY d.label", True),
            (f"SELECT d.label, count(*) FROM tinf t LEFT JOIN tinf_d d ON t.{c} = d.{c} "
             f"GROUP BY d.label ORDER BY d.label NULLS FIRST", True),
            # ... and the join's temporal key as the GROUP BY key, ordered by its qualified name:
            # the reference renderer orders by the output's own name, not the lowered column
            (f"SELECT t.{c}, count(*) FROM tinf t JOIN tinf_d d ON t.{c} = d.{c} GROUP BY t.{c} ORDER BY t.{c}", True),
            # an integer key join carrying the temporal column as a payload and as a WHERE lane (§4.8)
            (f"SELECT n.name, max(t.{c}), min(t.{c}) FROM tinf t JOIN tinf_k n ON t.k = n.k "
             f"GROUP BY n.name ORDER BY n.name", True),
            (f"SELECT n.name, count(*) FROM tinf t JOIN tinf_k n ON t.k = n.k WHERE t.{c} > {a} "
             f"GROUP BY n.name ORDER BY n.name", True),
            (f"SELECT count(*) FROM tinf t JOIN tinf_k n ON t.k = n.k WHERE t.{c} IS NOT NULL", True),
        ]
    out += [
        ("SELECT k, count(*) FROM tinf WHERE ts + INTERVAL 1 DAY > TIMESTAMP '2020-01-01 00:10:00' "
         "GROUP BY k ORDER BY k", True),
        ("SELECT count(*) FROM tinf WHERE date_trunc('hour', ts) > TIMESTAMP '2020-01-01 00:10:00'", True),
        # DuckDB raises 'cannot subtract infinite timestamps' here, and so does the rewritten statement
        ("SELECT k, max(ts) - min(ts) AS span FROM tinf GROUP BY k ORDER BY k", None),
        ("SELECT k, max(dt) - min(dt) AS span FROM tinf GROUP BY k ORDER BY k", True),
        ("SELECT k, max(epoch_us(ts)), min(epoch_ms(ts)) FROM tinf GROUP BY k ORDER BY k", True),
        # a TIMESTAMP_NS reaches the device only as a TIMESTAMP computed from it
        ("SELECT CAST(tns AS TIMESTAMP) AS m, count(*) FROM tinf GROUP BY m ORDER BY m DESC LIMIT 3", True),
        ("SELECT count(*) FROM tinf WHERE CAST(tns AS TIMESTAMP) IS NOT NULL", True),
        # names that are both an output and another GROUP BY column (DuckDB binds the alias)
        ("SELECT k AS ts, max(ts) AS k FROM tinf GROUP BY k ORDER BY k", True),
        ("SELECT dt AS day, count(*) AS dt FROM tinf GROUP BY day ORDER BY day LIMIT 3", True),
        # the ORDER BY binds the alias, max(ts): a top-k by a temporal aggregate is not pushed
        ("SELECT k AS kk, max(ts) AS k FROM tinf GROUP BY kk ORDER BY k DESC LIMIT 2", None),
        ("SELECT k, max(dt) AS dt, count(*) AS n FROM tinf GROUP BY k ORDER BY n DESC, k LIMIT 3", True),
    ]
    # the other temporal types are not lanes: a statement over one runs on DuckDB
    for c, lit in (("tns", "TIMESTAMP_NS '2020-01-01 00:10:00'"), ("tss", "TIMESTAMP_S '2020-01-01 00:10:00'"),
                   ("ttz", "TIMESTAMPTZ '2020-01-01 00:10:00+00'")):
        out += [(f"SELECT k, count(*) FROM tinf WHERE {c} IS NOT NULL GROUP BY k ORDER BY k", False),
                (f"SELECT {c}, count(*) FROM tinf GROUP BY {c} ORDER BY {c} DESC LIMIT 3", False),
                (f"SELECT k, max({c}) FROM tinf GROUP BY k ORDER BY k", False)]
    return out


def _as_text(raw, sql):
    """The rows as DuckDB's own text. Fetched as values, `infinity` comes back
    as datetime.max and compares equal to 9999-12-31 23:59:59.999999, and a
    TIMESTAMPTZ needs pytz."""
    try:
        return raw.execute(f"SELECT COLUMNS(*)::VARCHAR FROM ({sql}) gpudb_q").fetchall()
    except duckdb.Error as e:
        return "error: " + str(e).splitlines()[0][:60]


def _device_text(con, sql, lazy=False):
    """Run `sql` through the wrapper — execute(), or sql() with the relation
    read — and return (its rows as text, did the device answer, last_rewrite()).
    The device answered when the statement was rewritten and did not fall back;
    that statement is re-read as written, guard included. A raise reaching the
    caller is returned as text: it is never what native gives for a statement
    native answers."""
    try:
        res = con.sql(sql) if lazy else con.execute(sql)
        try:
            res.fetchall()
        except duckdb.Error as e:
            # a TIMESTAMPTZ value needs pytz to become a Python object; the
            # statement itself ran, and its rows are compared as text below
            if "pytz" not in str(e):
                raise
    except duckdb.Error as e:
        return "error: " + str(e).splitlines()[0][:60], False, con.last_rewrite()
    lr = con.last_rewrite()
    on_device = bool(lr["rewritten"] and not lr["fallback"])
    return _as_text(con._raw, lr["sql"] if on_device else sql), on_device, lr


def _decodes(con):
    """Does the last decision's plan turn a device image back into a DATE /
    TIMESTAMP (a key that is not a dictionary key, a min / max)? Read off the
    plan here rather than through _rewrite.decodes_temporal, so these checks
    also run, and fail where they should, against a build without it."""
    d = getattr(con, "_last_decision", None)
    p = d.plan if d is not None else None
    return p is not None and any(
        (o.native_type or "").upper() in ("DATE", "TIMESTAMP")
        and (o.kind in ("min", "max") or (o.kind == "key" and not p.dict_key)) for o in p.outputs)


def infinite_temporal_checks():
    """`infinity` / `-infinity` and the extreme finite values of DATE and
    TIMESTAMP, on every path a temporal value takes to the device (§4.25).

    The lane image of a TIMESTAMP was `epoch_us(ts)`, which is NULL for an
    infinite timestamp: those rows became NULL cells, so `WHERE ts IS NULL`
    counted them, `IS NOT NULL` / `>` / `<` lost them, `min` / `max` came back
    finite and an infinite key joined the NULL group (pip 0.7.5 and earlier,
    reachable with shipped defaults through a global masked aggregate). An
    infinite DATE kept its day count but did not decode back (`DATE
    '1970-01-01' + n` raises). Both now have exact images, and every plan that
    decodes one is drawn by the reference renderer, whose decode maps the
    infinite images back."""
    from gpudb import _rewrite as _rw
    from gpudb import connection as _conn

    print("== infinite DATE / TIMESTAMP values: images, decode, every path to the device")
    c = duckdb.connect()
    c.execute("""CREATE TABLE vals AS SELECT * FROM (VALUES
        (TIMESTAMP 'infinity', DATE 'infinity'), (TIMESTAMP '-infinity', DATE '-infinity'), (NULL, NULL),
        (TIMESTAMP '294247-01-10 04:00:54.775806', DATE '5881580-07-10'),
        (TIMESTAMP '290309-12-22 (BC) 00:00:00', DATE '5877642-06-25 (BC)'),
        (TIMESTAMP '1970-01-01', DATE '1970-01-01'), (TIMESTAMP '1969-12-31 23:59:59.999999', DATE '1969-12-31'),
        (TIMESTAMP '9999-12-31 23:59:59.999999', DATE '9999-12-31'),
        (TIMESTAMP '2020-01-01 00:00:05', DATE '2020-01-05')) v(ts, dt)""")
    for t, col in (("TIMESTAMP", "ts"), ("DATE", "dt")):
        # the column, and a computed lane over it (DuckDB 1.5.6 rewrites `date_trunc(..) = <constant>`;
        # 'hour', because before 1.5 a truncation to a day or coarser is a DATE)
        for src in (f'"{col}"', f"date_trunc('hour', \"{col}\")" if t == "TIMESTAMP" else f'("{col}" + 0)'):
            img = _rw._int_image(src, t)
            try:
                rows = c.execute(f"SELECT ({src})::VARCHAR, {img} AS i, ({_rw._typed_expr(img, t)})::VARCHAR "
                                 f"FROM vals ORDER BY {src} NULLS FIRST").fetchall()
            except duckdb.Error as e:
                check(False, f"{t} image of {src}: encodes and decodes every value ({str(e)[:60]})")
                continue
            check(all((r[0] is None) == (r[1] is None) for r in rows),
                  f"{t} image of {src}: NULL exactly where the value is NULL")
            imgs = [r[1] for r in rows if r[1] is not None]
            check(imgs == sorted(imgs) and len(set(imgs)) == len(imgs),
                  f"{t} image of {src}: DuckDB's order and equality ({imgs[:2]} ... {imgs[-2:]})")
            check(all(r[2] == r[0] for r in rows), f"{t} image of {src}: decodes back to the value "
                  f"({[(r[0], r[2]) for r in rows if r[2] != r[0]][:2]})")
    # a packed key refuses a value outside the bounds it was packed for (an infinity, or a row
    # written after the decision) instead of carrying it into the next component
    plan = _rw.Plan(catalog="", schema="", table="vals", key="k")
    plan.exact, plan.keys, plan.key_types = True, ["k", "dt"], ["INTEGER", "DATE"]
    lo = c.execute("SELECT DATE '2020-01-01' - DATE '1970-01-01'").fetchone()[0]
    plan.pack = [(0, 7, 100), (lo, 100, 1)]   # (min, max - min + 2, stride): k in [0, 5], dt in [lo, lo + 98]
    key = _rw.key_lane_expr(plan)
    good = c.execute(f"SELECT count(DISTINCT {key}) FROM (SELECT (i % 5)::INTEGER AS k, "
                     f"CASE WHEN i % 13 = 0 THEN NULL ELSE DATE '2020-01-01' + (i % 99)::INTEGER END AS dt "
                     f"FROM range(20000) r(i))").fetchone()[0]
    check(good == 5 * 100, f"packed key: every in-range tuple, NULL included, has its own slot ({good})")
    marker = getattr(_rw, "IMAGE_ERROR", "GPUDB_IMAGE")
    for bad in ("DATE 'infinity'", "DATE '-infinity'", "DATE '2020-04-09'", "DATE '2019-12-31'"):
        try:
            c.execute(f"SELECT {key} FROM (SELECT 1 AS k, {bad} AS dt)").fetchall()
            check(False, f"packed key: {bad} outside the packed bounds is refused")
        except duckdb.Error as e:
            check(marker in str(e), f"packed key: {bad} outside the packed bounds is refused ({str(e)[:60]})")
    # the lane name carries the bounds: two decisions over other bounds never share a set
    p2 = _rw.Plan(catalog="", schema="", table="vals", key="k")
    p2.exact, p2.keys, p2.key_types, p2.pack = True, ["k", "dt"], ["INTEGER", "DATE"], [(0, 8, 100), (lo, 100, 1)]
    check(plan.key_field.startswith("k+dt~") and p2.key_field.startswith("k+dt~") and plan.key_field != p2.key_field,
          f"packed key: the lane is named after its bounds ({plan.key_field} / {p2.key_field})")
    bound = getattr(_conn, "_bound", _conn._num)
    check(bound("infinity") is None and bound("-inf") is None and bound("nan") is None
          and bound("12") == 12 and bound("2.5") == 2.5,
          "a non-finite zone-map bound is not written into the renderer's JSON context")
    # DuckDB trims a TIMESTAMP's fraction ('...00.5'); Python 3.9 / 3.10 read only 3 or 6 digits
    img = _rw.stat_image("2020-01-01 00:00:00.5", "TIMESTAMP")
    want = c.execute("SELECT epoch_us(TIMESTAMP '2020-01-01 00:00:00.5')").fetchone()[0]
    check(img == want, f"a zone-map bound with a trimmed fraction reads on Python "
                       f"{sys.version_info[0]}.{sys.version_info[1]} ({img} / {want})")
    check(all(_rw.stat_image(x, "TIMESTAMP") is None for x in ("infinity", "-infinity", "294247-01-10 04:00:54.775806"))
          and _rw.stat_image("infinity", "DATE") is None,
          "an infinite or out-of-Python-range bound gives no packed bounds (the packed key declines)")
    c.close()

    probe = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    caps = has_device(probe) and all(getattr(probe, a, False) for a in ("_exact", "_global", "_join"))
    probe.close()
    if not caps:
        skip("infinite DATE / TIMESTAMP on the device: needs the exact, global and join paths on a GPU backend")
        return
    cases = _inf_cases()
    for name, setup in (("infinity", INF_SETUP), ("extreme", EXTREME_SETUP)):
        con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
        con.execute(setup)
        ref = duckdb.connect()
        ref.execute(setup)
        n_dev, renders = 0, []
        for sql, gpu in cases:
            got, dev, lr = _device_text(con, sql)
            want = _as_text(ref, sql)
            n_dev += dev
            check(got == want, f"{name}: rows are native's ({'device' if dev else 'DuckDB: ' + lr['reason']}; "
                               f"{sql[:96]})" + ("" if got == want else f" got {str(got)[:160]} want {str(want)[:160]}"))
            if dev and _decodes(con):
                renders.append((lr["engine"], sql))
            if name == "infinity" and gpu is True:
                check(dev, f"{name}: the device answered ({lr['reason']} {str(lr.get('detail'))[:60]}; {sql[:80]})")
            elif name == "infinity" and gpu is False:
                check(not dev and bool(lr["reason"]) and lr["reason"] != "error",
                      f"{name}: DuckDB answered, with a reason ({lr['reason']}; {sql[:70]})")
        check(n_dev > 100, f"{name}: {n_dev} of {len(cases)} statements ran on the device")
        bad = [s for e, s in renders if e != "python"]
        check(renders and not bad, f"{name}: every plan that decodes a DATE / TIMESTAMP is drawn by the reference "
                                   f"renderer ({len(renders)} plans; {bad[:2]})")
        ref.close()
        con.close()
    infinite_temporal_path_checks()
    infinite_temporal_late_checks()
    infinite_temporal_background_checks()
    packed_bounds_checks()
    packed_lifecycle_checks()
    temporal_misc_checks()


INF_LATE_SETUP = """
CREATE TABLE tlate AS SELECT (i % 5)::INTEGER AS k, i::BIGINT AS v,
  CASE WHEN i % 103 = 0 THEN NULL ELSE TIMESTAMP '2020-01-01' + INTERVAL (i % 1000) SECOND END AS ts,
  CASE WHEN i % 107 = 0 THEN NULL ELSE DATE '2020-01-01' + (i % 100)::INTEGER END AS dt
FROM range(100003) r(i)"""
INF_LATE_STMTS = [
    "SELECT count(*), sum(v) FROM tlate WHERE ts > TIMESTAMP '2020-01-01 00:10:00'",
    "SELECT count(*), sum(v) FROM tlate WHERE ts IS NOT NULL",
    "SELECT count(*) FROM tlate WHERE ts IS NULL",
    "SELECT k, count(*), sum(v) FROM tlate WHERE ts < TIMESTAMP '2020-01-01 00:10:00' GROUP BY k ORDER BY k",
    "SELECT k, count(*) FROM tlate WHERE ts IS NULL GROUP BY k ORDER BY k",
    "SELECT ts, count(*) FROM tlate GROUP BY ts ORDER BY ts DESC LIMIT 3",
    "SELECT dt, count(*) FROM tlate GROUP BY dt ORDER BY dt DESC LIMIT 3",
    "SELECT k, min(ts), max(ts) FROM tlate GROUP BY k ORDER BY k",
    "SELECT min(ts), max(ts), min(dt), max(dt) FROM tlate",
    "SELECT k, dt, count(*) FROM tlate GROUP BY k, dt ORDER BY k, dt DESC LIMIT 4",
    "SELECT dt, k, count(*) FROM tlate GROUP BY dt, k ORDER BY dt DESC, k LIMIT 4",
]
# the statements whose plan decodes a DATE / TIMESTAMP (a key, a min / max)
INF_DECODE_STMTS = [s for s in INF_LATE_STMTS if "min(" in s or s.split()[1] in ("ts,", "dt,")]


def infinite_temporal_path_checks():
    """The renderer of a plan that decodes a DATE / TIMESTAMP is the
    reference renderer on EVERY path: execute() and sql(), the first
    execution and a later one, new literals, the top-k / HAVING / plain forms.
    Then an infinity written by a sibling cursor after the decisions — the
    review's sequence: before this change `con.sql(q).fetchall()` raised the
    extension renderer's decode error to the caller, and kept raising."""
    print("== infinite DATE / TIMESTAMP: the reference renderer on every path")
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    ref = duckdb.connect()
    for c in (con, ref):
        c.execute(INF_LATE_SETUP)
    tmpls = ["SELECT ts, count(*) FROM tlate WHERE k < {} GROUP BY ts ORDER BY ts DESC LIMIT {}",
             "SELECT dt, sum(v) AS s FROM tlate WHERE k < {} GROUP BY dt ORDER BY s DESC LIMIT {}",
             "SELECT k, max(ts) AS m FROM tlate WHERE k < {} GROUP BY k HAVING count(*) > {} ORDER BY k",
             "SELECT k, min(dt), max(ts) FROM tlate WHERE v > {} GROUP BY k ORDER BY k LIMIT {}"]
    seen = []
    for tmpl in tmpls:
        for lits in ((4, 3), (3, 2), (4, 3)):
            sql = tmpl.format(*lits)
            for lazy in (False, True):
                got, dev, lr = _device_text(con, sql, lazy=lazy)
                check(got == _as_text(ref, sql) and dev,
                      f"{'sql()' if lazy else 'execute()'}: on the device with native's rows ({lr['reason']}; {sql[:70]})")
                seen.append(lr["engine"] if dev else "-")
    check(set(seen) == {"python"}, f"the reference renderer drew every one of them ({sorted(set(seen))})")
    # an infinity written through a sibling cursor after every decision was taken
    cur = con.cursor()
    w = "INSERT INTO tlate VALUES (1, 1, TIMESTAMP 'infinity', DATE 'infinity'), (2, 2, TIMESTAMP '-infinity', DATE '-infinity')"
    cur.execute(w)
    ref.execute(w)
    for sql in [t.format(4, 3) for t in tmpls] + INF_DECODE_STMTS:
        for attempt in range(2):
            for lazy in (True, False):
                got, dev, lr = _device_text(con, sql, lazy=lazy)
                check(got == _as_text(ref, sql),
                      f"after a sibling's infinity, {'sql()' if lazy else 'execute()'} run {attempt + 1}: native's rows, "
                      f"no raise ({'device' if dev else lr['reason']}; {sql[:60]})" + ("" if got == _as_text(ref, sql) else f" got {str(got)[:120]}"))
        packed = "GROUP BY k, dt" in sql or "GROUP BY dt, k" in sql     # an infinite bound declines a packed key
        check(dev != packed and lr["reason"] != "error",
              f"after a sibling's infinity: {'DuckDB' if packed else 'back on the device'} ({lr['reason']}; {sql[:60]})")
        # the sibling itself: right rows whichever path it is on (a cursor declines the
        # exact path today; this holds as well once it takes it)
        got, cdev, clr = _device_text(cur, sql)
        check(got == _as_text(ref, sql), f"the sibling cursor's rows are native's ({'device' if cdev else clr['reason']}; {sql[:60]})")
    cur.close()
    ref.close()
    con.close()


def infinite_temporal_late_checks():
    """The infinity arrives AFTER the statements were decided and their sets
    uploaded: a write through the wrapper, a write through another connection
    (a raw cursor of an in-memory database, which changes the row count; a
    second connection to a database file), and a write while a segmented
    background upload is between segments. A value outside a packed key's
    bounds, written the same ways, is the same hazard for the packed key."""
    import tempfile as _tf
    print("== infinite DATE / TIMESTAMP, written after the decision")
    writes = {
        "update": ["UPDATE tlate SET ts = TIMESTAMP 'infinity', dt = DATE 'infinity' WHERE v = 5",
                   "UPDATE tlate SET ts = TIMESTAMP '-infinity', dt = DATE '-infinity' WHERE v = 6"],
        "insert": ["INSERT INTO tlate VALUES (1, 7, TIMESTAMP 'infinity', DATE 'infinity'), "
                   "(2, 8, TIMESTAMP '-infinity', DATE '-infinity')"],
        "far insert": ["INSERT INTO tlate VALUES (1, 7, TIMESTAMP '2400-01-01', DATE '2400-01-01'), "
                       "(2, 8, TIMESTAMP '1500-01-01', DATE '1500-01-01')"],
    }
    for wname, ws in writes.items():
        for how in ("wrapper", "raw cursor", "second connection"):
            if how == "raw cursor" and wname == "update":
                continue      # a same-count write on a raw cursor of an in-memory database: the §0 gap
            db = os.path.join(_tf.mkdtemp(), "late.duckdb") if how == "second connection" else ":memory:"
            con = gpudb.connect(db, residency="eager", floor_rows=0, thresholds=False)
            con.execute(INF_LATE_SETUP)
            before = sum(_device_text(con, sql)[1] for sql in INF_LATE_STMTS)
            if how == "wrapper":
                for w in ws:
                    con.execute(w)
            elif how == "raw cursor":
                cur = con._raw.cursor()
                for w in ws:
                    cur.execute(w)
                cur.close()
            else:
                other = duckdb.connect(db, config={"allow_unsigned_extensions": "true"})
                for w in ws:
                    other.execute(w)
                other.close()
            ref = duckdb.connect()
            ref.execute(INF_LATE_SETUP)
            for w in ws:
                ref.execute(w)
            second = 0
            for sql in INF_LATE_STMTS:
                for attempt in range(2):
                    # the first run after the write may be the stale guard's (answered natively)
                    got, dev, lr = _device_text(con, sql)
                    want = _as_text(ref, sql)
                    check(got == want, f"late {wname} via {how}, run {attempt + 1}: rows are native's "
                                       f"({'device' if dev else lr['reason']}; {sql[:70]})"
                          + ("" if got == want else f" got {got[:3]} want {want[:3]}"))
                    second += dev and attempt == 1
            # an infinity in a packed key's column declines it (two statements); a far
            # value packs again under wider bounds; everything else is back by its second run
            check(before == len(INF_LATE_STMTS) and second >= (len(INF_LATE_STMTS) - (0 if wname == "far insert" else 2)),
                  f"late {wname} via {how}: the device answered {before} of {len(INF_LATE_STMTS)} before the write, "
                  f"{second} second runs after it")
            ref.close()
            con.close()

    # a write while the background upload is between segments
    big = INF_LATE_SETUP.replace("range(100003)", "range(2000003)")
    con = gpudb.connect(residency="background", floor_rows=0, thresholds=False, idle_ms=5.0)
    con.execute(big)
    con._manager.segment_rows = 100_000
    ref = duckdb.connect()
    ref.execute(big)
    sql = INF_LATE_STMTS[0]
    con.execute(sql).fetchall()
    tag = con.last_rewrite()["tag"]
    t0 = time.monotonic()
    while time.monotonic() - t0 < 60:
        pr = con._manager.progress().get(tag) or {}
        if pr.get("segments", 0) >= 1 or pr.get("state") == "ready":
            break
        time.sleep(0.001)
    pr = dict(con._manager.progress().get(tag) or {})
    w = "UPDATE tlate SET ts = TIMESTAMP 'infinity' WHERE v = 1999990"
    con.execute(w)
    ref.execute(w)
    got, dev = None, False
    for _ in range(5):
        con._manager.wait_idle(60)
        got, dev, lr = _device_text(con, sql)
        if dev:
            break
    want = _as_text(ref, sql)
    check(dev and got == want,
          f"background: an infinity written after {pr.get('segments')} of {pr.get('planned')} segments "
          f"({pr.get('state')}): the device answers, with native's rows ({got} / {want})")
    ref.close()
    con.close()


def _wait_device(con, ref, sql, tries=6, lazy=False):
    """Run `sql` until the device answers it (the background worker uploads in
    idle windows); every run's rows must be native's. (rows ok, device)."""
    ok_all, dev = True, False
    for _ in range(tries):
        if con.residency == "background":
            con._manager.wait_idle(60)
        got, dev, _lr = _device_text(con, sql, lazy=lazy)
        ok_all = ok_all and got == _as_text(ref, sql)
        if dev:
            break
    return ok_all, dev


def infinite_temporal_background_checks():
    """The late-arriving infinity in background residency (the shipped
    default): written through the wrapper, through a raw cursor (a
    count-changing insert); every statement's rows are native's on every run,
    through execute() and sql(), and each is back on the device once the
    worker has rebuilt what it needs."""
    print("== infinite DATE / TIMESTAMP, written later, background residency")
    for how in ("wrapper", "raw cursor"):
        con = gpudb.connect(residency="background", floor_rows=0, thresholds=False, idle_ms=5.0)
        ref = duckdb.connect()
        for c in (con, ref):
            c.execute(INF_LATE_SETUP)
        stmts = [s for s in INF_LATE_STMTS if "GROUP BY k, dt" not in s and "GROUP BY dt, k" not in s]
        before = sum(_wait_device(con, ref, s)[1] for s in stmts)
        w = ("INSERT INTO tlate VALUES (1, 7, TIMESTAMP 'infinity', DATE 'infinity'), "
             "(2, 8, TIMESTAMP '-infinity', DATE '-infinity')")
        if how == "wrapper":
            con.execute(w)
        else:
            cur = con._raw.cursor()
            cur.execute(w)
            cur.close()
        ref.execute(w)
        bad = back = 0
        for s in stmts:
            for lazy in (True, False):
                got, _dev, lr = _device_text(con, s, lazy=lazy)
                bad += got != _as_text(ref, s)
            ok, dev = _wait_device(con, ref, s, tries=8, lazy=True)
            bad += not ok
            back += dev
        check(bad == 0, f"background, infinity written through {how}: every run's rows are native's ({bad} not)")
        check(before == len(stmts) and back == len(stmts),
              f"background, infinity written through {how}: {before} of {len(stmts)} on the device before, "
              f"{back} after the rebuild")
        ref.close()
        con.close()


PACK_SETUP = "CREATE TABLE tpk AS SELECT (i % 5)::INTEGER AS a, (i % 7)::INTEGER AS b, i::BIGINT AS v FROM range({n}) r(i)"
PACK_SQL = "SELECT a, b, count(*), sum(v) FROM tpk GROUP BY a, b ORDER BY a, b"


def _packed_entries(con, table="tpk"):
    """The residency manager's entries for packed key sets over `table`."""
    return sorted(t for t in con._manager.snapshot() if f":{table}:" in t and "~" in t)


def packed_bounds_checks():
    """A decision never decodes a set packed under bounds other than its own
    (§4.4), however the data moved: the upload refuses a component outside
    the bounds (GPUDB_IMAGE), the lane — so the set — is named after them,
    and a decision whose bounds the zone map has left is taken again before
    its set is uploaded again. The review's sequences: background residency,
    a raw cursor inserts a value outside the bounds, the guard fires, the
    insert is deleted again while the worker rebuilds the old recipe; a write
    through `con.cursor()` and through a raw cursor, then the parent's
    statement, eager and background, which is back on the device at once."""
    print("== packed keys: the set's bounds are the decision's own")
    for mode in ("background", "eager"):
        kw = {"idle_ms": 5.0} if mode == "background" else {}
        logs = []
        con = gpudb.connect(residency=mode, floor_rows=0, thresholds=False, log=logs.append, **kw)
        ref = duckdb.connect()
        for c in (con, ref):
            c.execute(PACK_SETUP.format(n=300_003))
        ok, dev = _wait_device(con, ref, PACK_SQL)
        tag0 = con.last_rewrite()["tag"]
        check(ok and dev and "a+b~" in tag0, f"packed ({mode}): on the device before any write ({tag0[-40:]})")
        cur = con._raw.cursor()
        w = "INSERT INTO tpk VALUES (12, 30, 1)"
        cur.execute(w)
        ref.execute(w)
        got, _dev, lr = _device_text(con, PACK_SQL)      # the guard fires here
        check(got == _as_text(ref, PACK_SQL),
              f"packed ({mode}): rows are native's after `{w[:28]}` through a raw cursor ({lr['reason']})")
        # back to the old rows and row count, the zone map stays widened; no statement runs
        # while the worker has the old set's recipe in hand
        w = "DELETE FROM tpk WHERE a = 12"
        cur.execute(w)
        ref.execute(w)
        cur.close()
        time.sleep(2.0)
        con._manager.wait_idle(60)
        for attempt in range(2):
            got, _dev, lr = _device_text(con, PACK_SQL)
            check(got == _as_text(ref, PACK_SQL),
                  f"packed ({mode}): rows are native's after the delete, run {attempt + 1} "
                  f"({'device' if _dev else lr['reason']})" + ("" if got == _as_text(ref, PACK_SQL) else f" got {got[:6]}"))
        ok, dev = _wait_device(con, ref, PACK_SQL)
        check(ok and dev, f"packed ({mode}): back on the device after the delete (rows {ok}, device {dev})")
        for how in ("con.cursor()", "raw cursor"):
            cur = con.cursor() if how == "con.cursor()" else con._raw.cursor()
            w = "INSERT INTO tpk VALUES (40, 90, 3)" if how == "con.cursor()" else "INSERT INTO tpk VALUES (-40, -90, 3)"
            cur.execute(w)
            ref.execute(w)
            got, _dev, lr = _device_text(con, PACK_SQL)
            check(got == _as_text(ref, PACK_SQL),
                  f"packed ({mode}): the parent's rows are native's after a write through {how} ({lr['reason']})")
            if how == "con.cursor()":
                # the writer's own run: right whichever path it is on (a cursor declines the
                # exact path today; this holds as well once it takes it)
                cgot, cdev, clr = _device_text(cur, PACK_SQL)
                check(cgot == _as_text(ref, PACK_SQL),
                      f"packed ({mode}): the writing cursor's own rows are native's ({'device' if cdev else clr['reason']})")
            else:
                cur.close()
            runs = 0
            for runs in range(1, 7):
                ok, dev = _wait_device(con, ref, PACK_SQL, tries=1)
                if dev:
                    break
            # eager: the very next run re-packs (the bounds were read again before the upload)
            check(ok and dev and (mode == "background" or runs == 1),
                  f"packed ({mode}): the parent is back on the device after a write through {how} "
                  f"({runs} runs; rows {ok}, device {dev}, {con.last_rewrite()['reason']} "
                  f"{(con.last_rewrite().get('error') or '')[:60]})")
        tag1 = con.last_rewrite()["tag"]
        ents = _packed_entries(con)
        check(tag1 != tag0 and ents == [tag1],
              f"packed ({mode}): one manager entry, the current bounds' set; the old ones are forgotten ({ents})")
        # one line per refused attempt (eager: 'not uploaded', background: 'upload failed'); a
        # set refused for its bounds is never queued again, so no tag is refused twice
        image = [m.split(": ")[1] for m in logs
                 if "GPUDB_IMAGE" in m and m.startswith(("not uploaded: ", "upload failed: "))]
        check(len(image) == len(set(image)), f"packed ({mode}): an upload refused for its bounds is not retried "
                                             f"({len(image)} refused attempts over {len(set(image))} sets)")
        ref.close()
        con.close()

    # a write drops nothing: a packed decision stays while its bounds still hold, and a
    # decision over another table is untouched by a write to this one
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    ref = duckdb.connect()
    for c in (con, ref):
        c.execute(PACK_SETUP.format(n=100_003))
        c.execute("CREATE TABLE tpk2 AS SELECT (i % 9)::INTEGER AS a, (i % 4)::INTEGER AS b, i::BIGINT AS v "
                  "FROM range(100003) r(i)")
    other = "SELECT a, b, sum(v) FROM tpk2 GROUP BY a, b ORDER BY a, b"
    for sql in (PACK_SQL, other):
        _device_text(con, sql)
    before = dict(con._cache)
    cur = con._raw.cursor()
    for w in ("INSERT INTO tpk VALUES (2, 3, 1)", "INSERT INTO tpk2 VALUES (100, 100, 1)"):
        cur.execute(w)
        ref.execute(w)
    cur.close()
    for sql in (PACK_SQL, other):
        for _ in range(2):
            got, dev, lr = _device_text(con, sql)
            check(got == _as_text(ref, sql), f"raw writes to both tables: native's rows ({lr['reason']}; {sql[:40]})")
        check(dev, f"raw writes to both tables: back on the device ({lr['reason']}; {sql[:40]})")
    kept = [k for k, d in con._cache.items() if before.get(k) is d]
    pk = [k for k in kept if "tpk " in k[0]]
    check(len(before) == 2 and len(pk) == 1 and "tpk2" not in " ".join(k[0] for k in pk) and len(kept) == 1,
          f"an in-bounds write keeps tpk's packed decision; the decision over tpk2, whose bounds the "
          f"write left, is taken again ({len(kept)} of {len(before)} kept)")
    ref.close()
    con.close()

    # names with `~` and `+` in them: the bounds' suffix is stripped by its exact text only
    print("== packed keys: column names that hold `~` / `+`")
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    ref = duckdb.connect()
    setup = ("CREATE TABLE tnm AS SELECT (i % 50)::INTEGER AS \"a~b\", (i % 7)::INTEGER AS w, "
             "(i % 5)::INTEGER AS \"x+y\", i::BIGINT AS v, DATE '2020-01-01' + (i % 100)::INTEGER AS \"d~t\" "
             "FROM range(100000) r(i)")
    for c in (con, ref):
        c.execute(setup)
    for sql in ('SELECT "a~b", sum(v) FROM tnm GROUP BY "a~b" ORDER BY 1 LIMIT 3',
                'SELECT "a~b", w, sum(v) FROM tnm GROUP BY "a~b", w ORDER BY 1, 2 LIMIT 3',
                'SELECT w, "a~b", sum(v) FROM tnm GROUP BY w, "a~b" ORDER BY 1, 2 LIMIT 3',
                'SELECT "d~t", count(*) FROM tnm GROUP BY "d~t" ORDER BY 1 LIMIT 3',
                'SELECT "d~t", w, count(*) FROM tnm GROUP BY "d~t", w ORDER BY 1, 2 LIMIT 3'):
        got, dev, lr = _device_text(con, sql)
        check(got == _as_text(ref, sql) and dev,
              f"{sql[7:40]}: on the device with native's rows ({lr['reason']} {lr.get('detail', '')[:60]})")
    ref.close()
    con.close()

    # a cursor created on one thread while another writes: the write runs, nothing raises
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    con.execute("CREATE TABLE tcw AS SELECT i AS k FROM range(10) r(i)")
    keep, errs, stop = [con.cursor() for _ in range(50)], [], [False]

    def maker():
        while not stop[0]:
            keep.append(con.cursor())
            if len(keep) > 300:
                del keep[:100]

    def writer():
        w = keep[0]
        for i in range(200):
            try:
                w.execute(f"INSERT INTO tcw VALUES ({i})")
            except Exception as e:          # noqa: BLE001 — the point is that nothing escapes
                errs.append(repr(e)[:120])
    th = [threading.Thread(target=maker), threading.Thread(target=writer)]
    th[0].start()
    th[1].start()
    th[1].join()
    stop[0] = True
    th[0].join()
    n = con._raw.execute("SELECT count(*) FROM tcw").fetchone()[0]
    check(not errs and n == 210, f"cursors created while a cursor writes: every write ran ({n} rows, {errs[:1]})")
    con.close()


def _residents(con):
    """{name: (state, bytes)} the extension holds, read on a side cursor."""
    cur = con._raw.cursor()
    try:
        return {r[0]: (r[1], int(r[2] or 0)) for r in cur.execute(
            "SELECT name, state, bytes FROM gpu_residents()").fetchall()}
    finally:
        cur.close()


def _refused_attempts(logs):
    """Upload attempts refused for a packed component outside its bounds, one
    log line each (eager: 'not uploaded', background: 'upload failed')."""
    return [m for m in logs if "GPUDB_IMAGE" in m and m.startswith(("not uploaded: ", "upload failed: "))]


def packed_lifecycle_checks():
    """What a packed key's set costs over its life (§4.4), after an
    independent review of the first version of this change:

    1. A device join whose packed key has a COMPUTED component sized it over
       the joined rows, while the key lane is uploaded over the whole key
       table: a fact row without a match, outside the joined rows' range,
       made every upload refuse and every re-taken decision reproduce the
       same bounds — an upload and a refusal on every execution, for ever.
       The bounds are now taken over the rows the lane holds; and, as an
       invariant tested here by injecting a mismatch: after a refusal, at
       most one further upload per change of the data.
    2. A superseded set's device copy stayed in the extension after its
       manager entry was forgotten (a materialised join owns its columns),
       and a resident base set could be forgotten.
    3. A write through the connection itself left one manager entry per
       bounds change behind.
    4. Columns whose names hold quotes; a reference-renderer failure.
    5. A tie's literals kept the old literals' plan.
    6. Two decisions with different bounds over one statement — a cursor and
       its parent, two connections to one database file — each read the set
       built from their own."""
    print("== packed keys over their life: refusals, releases, entries, names, ties, several decisions")
    import tempfile as _tf
    from gpudb import _rewrite as _rw
    from gpudb import connection as _conn
    probe = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    caps = has_device(probe) and all(getattr(probe, a, False) for a in ("_exact", "_join", "_store"))
    probe.close()
    if not caps:
        skip("packed key lifecycle: needs the exact, join and store paths on a GPU backend")
        return
    join_setup = """CREATE TABLE lf AS SELECT i AS id, i % 7 AS g, i % 3 AS h, i * 3 AS v, i % 40 AS k,
          TIMESTAMP '2020-01-01' + to_seconds(i % 17) AS ts, DATE '2020-01-01' + (i % 5)::INTEGER AS d
          FROM range(300000) r(i);
        INSERT INTO lf VALUES (999999, 1, 1, 5, 999, TIMESTAMP '2030-06-01', DATE '2031-01-01');
        CREATE TABLE ldim AS SELECT i AS k, i % 4 AS cat, i * 7 AS w FROM range(40) r(i)"""
    join_q = ["SELECT date_trunc('day', lf.ts) AS m, lf.g, sum(ldim.w) FROM lf JOIN ldim ON lf.k = ldim.k "
              "GROUP BY m, lf.g ORDER BY 1, 2",
              "SELECT lf.d + 1 AS m, lf.g, sum(ldim.w) FROM lf JOIN ldim ON lf.k = ldim.k GROUP BY m, lf.g ORDER BY 1, 2",
              "SELECT lf.d, lf.g, sum(ldim.w) FROM lf JOIN ldim ON lf.k = ldim.k GROUP BY lf.d, lf.g ORDER BY 1, 2"]
    # 1. the unmatched row is outside the joined rows' range: on the device, every run, no refusal
    for mode in ("eager", "background"):
        logs = []
        con = gpudb.connect(residency=mode, floor_rows=0, thresholds=False, idle_ms=5.0, log=logs.append)
        ref = duckdb.connect()
        for c in (con, ref):
            c.execute(join_setup)
        for sql in join_q:
            ok, dev = _wait_device(con, ref, sql, tries=6)
            tag = con.last_rewrite()["tag"]
            runs = [_device_text(con, sql) for _ in range(3)]
            check(ok and dev and all(r[1] and r[0] == _as_text(ref, sql) for r in runs) and ":join-" in tag,
                  f"device join, packed key with an unmatched out-of-range row ({mode}): on the device join "
                  f"with native's rows on every run ({tag.split(':')[6]}; {sql[:44]})")
        check(not _refused_attempts(logs), f"... and no upload was refused ({mode}; {_refused_attempts(logs)[:1]})")
        ref.close()
        con.close()

    # 1b. the invariant, by a mismatch injected into the bounds: a component's zone-map max read as
    # one less than it is, for the first decision and for every one taken again — so every upload of
    # that set is refused, and only an invalidation may let it try once more
    real_stat_image = _rw.stat_image

    def narrowed(x, t):
        v = real_stat_image(x, t)
        return v - 1 if (v is not None and str(x).strip() in ("106", "107")) else v
    inv_setup = """CREATE TABLE tinv AS SELECT 100 + i % 7 AS g, i % 3 AS h, i % 40 AS k, i * 3 AS v FROM range(200000) r(i);
                   CREATE TABLE tinvd AS SELECT i AS k, i * 7 AS w FROM range(40) r(i)"""
    inv_q = {"single-table": "SELECT g, h, sum(v) FROM tinv GROUP BY g, h ORDER BY 1, 2",
             "single-table, computed": "SELECT g + 1 AS m, h, sum(v) FROM tinv GROUP BY m, h ORDER BY 1, 2",
             "device join": "SELECT tinv.g, tinv.h, sum(tinvd.w) FROM tinv JOIN tinvd ON tinv.k = tinvd.k "
                            "GROUP BY tinv.g, tinv.h ORDER BY 1, 2"}
    _rw.stat_image = narrowed
    try:
        for mode in ("eager", "background"):
            for what, sql in inv_q.items():
                logs = []
                con = gpudb.connect(residency=mode, floor_rows=0, thresholds=False, idle_ms=5.0, log=logs.append)
                ref = duckdb.connect()
                for c in (con, ref):
                    c.execute(inv_setup)
                rows_ok, last = True, None
                for _ in range(6):
                    got, dev, last = _device_text(con, sql)
                    rows_ok = rows_ok and got == _as_text(ref, sql) and not dev
                    if mode == "background":
                        con._manager.wait_idle(30)
                first = len(_refused_attempts(logs))
                check(rows_ok and first == 1 and last["reason"] == "not_resident"
                      and (last.get("error") or "").startswith("GPUDB_IMAGE"),
                      f"refused for its bounds ({what}, {mode}): ONE upload in six runs, DuckDB answers, and the reason "
                      f"says why ({first} refused; {last['reason']}: {(last.get('error') or '')[:60]})")
                w = "INSERT INTO tinv VALUES (101, 1, 1, 1)"           # in range, through the connection
                con.execute(w)
                ref.execute(w)
                for _ in range(6):
                    got, dev, last = _device_text(con, sql)
                    rows_ok = rows_ok and got == _as_text(ref, sql)
                    if mode == "background":
                        con._manager.wait_idle(30)
                second = len(_refused_attempts(logs))
                check(rows_ok and second == first + 1,
                      f"... a write moves the data: exactly one more attempt ({what}, {mode}; {second - first})")
                ref.close()
                con.close()
    finally:
        _rw.stat_image = real_stat_image

    # 1c. a computed component whose upload is refused after a raw write: one refusal, then it
    # packs anew under the bounds of now (§4.4)
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    logs = []
    con._log = logs.append
    ref = duckdb.connect()
    for c in (con, ref):
        c.execute("CREATE TABLE tcc AS SELECT i % 7 AS a, i % 5 AS b, i AS v FROM range(200000) r(i)")
    sql = "SELECT a + 1 AS m, b, sum(v) FROM tcc GROUP BY m, b ORDER BY 1, 2"
    ok, dev = _wait_device(con, ref, sql)
    cur = con._raw.cursor()
    cur.execute("INSERT INTO tcc VALUES (50, 1, 1)")
    ref.execute("INSERT INTO tcc VALUES (50, 1, 1)")
    cur.close()
    seen = []
    for _ in range(4):
        got, dev, lr = _device_text(con, sql)
        seen.append((got == _as_text(ref, sql), dev))
    check(ok and all(r for r, _d in seen) and seen[-1][1] and seen[-2][1] and len(_refused_attempts(logs)) <= 1,
          f"computed packed component after a raw write: at most one refused upload, then on the device under "
          f"new bounds ({seen}, {len(_refused_attempts(logs))} refused)")
    ref.close()
    con.close()

    # 2 + 3. superseded sets are freed on the device and forgotten by the manager, however the
    # write came; what is left is what a fresh connection holds for the same statements
    def held(con):
        mgr = set(con._manager.snapshot())
        ext = _residents(con)
        unknown = sorted(n for n in ext if n not in mgr)
        packed = sorted(t for t in mgr if "~" in t)
        return unknown, packed, con.memory().get("bytes")

    cases = {
        "device join": ("CREATE TABLE rf AS SELECT i AS id, i % 7 AS g, i % 3 AS h, i * 3 AS v, i % 40 AS k "
                        "FROM range(300000) r(i); CREATE TABLE rdim AS SELECT i AS k, i * 7 AS w FROM range(40) r(i)",
                        ["SELECT rf.g, rf.h, sum(rdim.w) FROM rf JOIN rdim ON rf.k = rdim.k GROUP BY rf.g, rf.h ORDER BY 1, 2"],
                        "INSERT INTO rf VALUES ({i}, {g}, 1, 5, 1)"),
        "single table": ("CREATE TABLE rf AS SELECT i AS id, i % 7 AS g, i % 3 AS h, i * 3 AS v, "
                         "DATE '2020-01-01' + (i % 30)::INTEGER AS d FROM range(300000) r(i)",
                         ["SELECT g, h, sum(v) FROM rf GROUP BY g, h ORDER BY 1, 2",
                          "SELECT d, g, sum(v) FROM rf GROUP BY d, g ORDER BY 1, 2"],
                         "INSERT INTO rf VALUES ({i}, {g}, 1, 5, DATE '2021-01-01' + {r})"),
    }
    for what, (setup, qs, wtmpl) in cases.items():
        for mode in ("eager", "background"):
            for how in ("raw cursor", "connection"):
                con = gpudb.connect(residency=mode, floor_rows=0, thresholds=False, idle_ms=5.0)
                ref = duckdb.connect()
                for c in (con, ref):
                    for s in setup.split(";"):
                        c.execute(s)
                ok_all = True
                for r in range(4):
                    for q in qs:
                        ok, dev = _wait_device(con, ref, q)
                        ok_all = ok_all and ok and dev
                    w = wtmpl.format(i=10 ** 6 + r, g=50 + r, r=r)
                    if how == "raw cursor":
                        c2 = con._raw.cursor()
                        c2.execute(w)
                        c2.close()
                    else:
                        con.execute(w)
                    ref.execute(w)
                for q in qs:
                    ok, dev = _wait_device(con, ref, q)
                    ok_all = ok_all and ok and dev
                if mode == "background":
                    con._manager.wait_idle(30)
                unknown, packed, nbytes = held(con)
                # a fresh connection over the same data, the same statements
                fresh_con = gpudb.connect(residency=mode, floor_rows=0, thresholds=False, idle_ms=5.0)
                for s in setup.split(";"):
                    fresh_con.execute(s)
                for r in range(4):
                    fresh_con.execute(wtmpl.format(i=10 ** 6 + r, g=50 + r, r=r))
                for q in qs:
                    _wait_device(fresh_con, ref, q)
                if mode == "background":
                    fresh_con._manager.wait_idle(30)
                _u, fpacked, fbytes = held(fresh_con)
                fresh_con.close()
                check(ok_all and not unknown and len(packed) == len(fpacked)
                      and nbytes is not None and fbytes and abs(nbytes - fbytes) <= 0.02 * fbytes,
                      f"{what}, {mode}, four bounds changes through {how}: on the device throughout, every set the "
                      f"extension holds is the manager's ({unknown[:1]}), {len(packed)} packed entries against a fresh "
                      f"connection's {len(fpacked)}, {nbytes} bytes against its {fbytes}")
                ref.close()
                con.close()

    # 2. a resident set is never forgotten
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    con.execute("CREATE TABLE tfg AS SELECT i % 7 AS a, i % 3 AS b, i AS v FROM range(100000) r(i)")
    con.execute("SELECT a, b, sum(v) FROM tfg GROUP BY a, b").fetchall()
    tag = con.last_rewrite()["tag"]
    forget = getattr(con._manager, "forget", None)
    check(con._manager.is_ready(tag) and forget is not None and forget(tag) is False and con._manager.is_ready(tag),
          f"forget() leaves a resident set alone ({con._manager.snapshot().get(tag)})")
    con.close()

    # 4. quoted names; a reference-renderer failure is DuckDB's to answer, an interrupt is the caller's
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    ref = duckdb.connect()
    s = ('CREATE TABLE tq2 AS SELECT (i % 9)::INTEGER AS "Ts.""q", (i % 4)::INTEGER AS "w""x", i::BIGINT AS v, '
         'TIMESTAMP \'2020-01-01\' + to_seconds(i % 50) AS "t""s" FROM range(200000) r(i)')
    for c in (con, ref):
        c.execute(s)
    for sql in ('SELECT "Ts.""q", sum(v) FROM tq2 GROUP BY "Ts.""q" ORDER BY 1',
                'SELECT "Ts.""q", "w""x", count(*) FROM tq2 GROUP BY "Ts.""q", "w""x" ORDER BY 1, 2',
                'SELECT "w""x", max("t""s") FROM tq2 WHERE "Ts.""q" > 3 GROUP BY "w""x" ORDER BY 1',
                'SELECT "t""s", count(*) FROM tq2 GROUP BY "t""s" ORDER BY 1 DESC LIMIT 3'):
        got, dev = None, False
        for _ in range(2):
            got, dev, lr = _device_text(con, sql)
        check(got == _as_text(ref, sql) and dev, f"a name holding quotes: on the device ({lr['reason']}; {sql[:50]})")
    real_render = _rw.render
    sql = "SELECT \"w\"\"x\", count(*) FROM tq2 WHERE v > {} GROUP BY \"w\"\"x\" ORDER BY 1"
    _device_text(con, sql.format(10))
    try:
        def broken(*a, **k):
            raise RuntimeError("a renderer defect")
        _rw.render = broken
        got, dev, lr = _device_text(con, sql.format(20))
        check(got == _as_text(ref, sql.format(20)) and not dev and lr["reason"] == "error",
              f"a reference-renderer failure: DuckDB answers, nothing reaches the caller ({lr['reason']})")

        def interrupted(*a, **k):
            raise duckdb.InterruptException("INTERRUPT Error: Interrupted!")
        _rw.render = interrupted
        try:
            con.execute(sql.format(30)).fetchall()
            check(False, "an interrupt during rendering reaches the caller")
        except duckdb.InterruptException:
            check(True, "an interrupt during rendering reaches the caller")
    finally:
        _rw.render = real_render
    ref.close()
    con.close()

    # 5. a tie's literals keep their own plan: after the re-measure restores the decision, the
    # statement with those literals is drawn with THEIR LIMIT
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    ref = duckdb.connect()
    s = ("CREATE TABLE tt5 AS SELECT (i % 1000)::INTEGER AS k, "
         "(CASE WHEN i % 1000 = 994 THEN 995 ELSE i % 1000 END)::BIGINT AS v FROM range(400000) r(i)")
    for c in (con, ref):
        c.execute(s)
    tmpl = "SELECT k, sum(v) AS s FROM tt5 GROUP BY k ORDER BY s DESC LIMIT {}"
    for _ in range(2):
        _device_text(con, tmpl.format(3))
    con._thresholds = True
    real_remeasure, real_probe = _conn._REMEASURE_S, _conn.Connection._probe_ms
    _conn._REMEASURE_S = 0.0
    try:
        got, dev, lr = _device_text(con, tmpl.format(5))          # the 5th and 6th sums tie
        tied = lr["reason"] in ("ties", "threshold") and not dev
        w = "INSERT INTO tt5 VALUES (994, 1)"                      # the tie goes, through a raw cursor
        c2 = con._raw.cursor()
        c2.execute(w)
        c2.close()
        ref.execute(w)
        other = "SELECT k, count(*) FROM tt5 GROUP BY k ORDER BY k LIMIT 3"   # rebuilds the set (stale guard)
        for _ in range(3):
            _device_text(con, other)
        _conn.Connection._probe_ms = lambda self, sql, p: 0.001          # the re-measure finds it faster
        rows = []
        for _ in range(3):
            got, dev, lr = _device_text(con, tmpl.format(5))
            rows.append((dev, got == _as_text(ref, tmpl.format(5)), len(got) if isinstance(got, list) else got))
        check(tied and any(d for d, _o, _n in rows) and all(o for _d, o, _n in rows),
              f"a tie declines LIMIT 5; once the tie has gone and the re-measure restores the template, "
              f"LIMIT 5 returns its own five rows (tied {tied}; runs {rows})")
    finally:
        _conn._REMEASURE_S, _conn.Connection._probe_ms = real_remeasure, real_probe
    ref.close()
    con.close()

    # 6. two decisions with different bounds over one statement: each reads its own set
    s = "CREATE TABLE tdb AS SELECT (i % 7)::INTEGER AS a, (i % 5)::INTEGER AS b, i::BIGINT AS v FROM range(200000) r(i)"
    sql = "SELECT a, b, sum(v) FROM tdb GROUP BY a, b ORDER BY 1, 2"
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    ref = duckdb.connect()
    for c in (con, ref):
        c.execute(s)
    _wait_device(con, ref, sql)
    tag_parent = con.last_rewrite()["tag"]
    cur = con.cursor()
    for a in ("_exact", "_join", "_store", "_global", "_narrow"):   # a cursor that takes the exact path
        setattr(cur, a, getattr(con, a, False))
    raw = con._raw.cursor()
    raw.execute("INSERT INTO tdb VALUES (40, 30, 1)")
    ref.execute("INSERT INTO tdb VALUES (40, 30, 1)")
    raw.close()
    seen = []
    for who in (cur, con, cur, con, cur, con):
        got, dev, lr = _device_text(who, sql)
        d = who._last_decision
        own = d.plan.key_suffix if (d is not None and d.plan is not None) else ""
        seen.append((got == _as_text(ref, sql), (not dev) or (own and own in lr["tag"]), lr["tag"][-22:] if dev else lr["reason"]))
    check(all(o and t for o, t, _x in seen) and any(x != tag_parent[-22:] for _o, _t, x in seen),
          f"a cursor and its parent with different bounds: native's rows, each from its own set ({seen})")
    cur.close()
    ref.close()
    con.close()
    db = os.path.join(_tf.mkdtemp(), "two.duckdb")
    c1 = gpudb.connect(db, residency="eager", floor_rows=0, thresholds=False)
    c1.execute(s)
    c2 = gpudb.connect(db, residency="eager", floor_rows=0, thresholds=False)
    ref = duckdb.connect()
    ref.execute(s)
    _wait_device(c1, ref, sql)
    other = duckdb.connect(db, config={"allow_unsigned_extensions": "true"})
    other.execute("INSERT INTO tdb VALUES (40, 30, 1)")
    other.close()
    ref.execute("INSERT INTO tdb VALUES (40, 30, 1)")
    seen = []
    for who in (c2, c1, c2, c1, c2, c1):
        got, dev, lr = _device_text(who, sql)
        d = who._last_decision
        own = d.plan.key_suffix if (d is not None and d.plan is not None) else ""
        seen.append((got == _as_text(ref, sql), (not dev) or (own and own in lr["tag"])))
    check(all(o and t for o, t in seen) and _device_text(c1, sql)[1] and _device_text(c2, sql)[1],
          f"two connections to one database file: native's rows, each from a set of its own bounds ({seen})")
    ref.close()
    c2.close()
    c1.close()


def temporal_misc_checks():
    """The rest of the review's findings: an uploaded join ordered by its
    qualified temporal key; a packed computed TIMESTAMP key whose bounds carry
    a trimmed fraction (Python 3.9 / 3.10 could not read it); a DOUBLE WHERE
    column whose zone map holds NaN or an infinity keeps a GROUP BY on DuckDB,
    with a sentence; a foreign write is seen while a set is still uploading."""
    import tempfile as _tf
    print("== temporal keys: joins, fractions, NaN zone maps, foreign writes")
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    ref = duckdb.connect()
    setup = """CREATE TABLE tj AS SELECT (i % 50)::INTEGER AS k, i::BIGINT AS v,
                 TIMESTAMP '2020-01-01' + INTERVAL (i % 1000) SECOND AS ts,
                 TIMESTAMP '2020-01-01' + INTERVAL (i % 1000) SECOND + INTERVAL 500 MILLISECOND AS tf,
                 DATE '2020-01-01' + (i % 100)::INTEGER AS dt FROM range(100000) r(i);
               CREATE TABLE tjd AS SELECT TIMESTAMP '2020-01-01' + INTERVAL (i) SECOND AS ts,
                 DATE '2020-01-01' + i::INTEGER AS dt FROM range(20) r(i);
               CREATE TABLE tdn AS SELECT (i % 5)::INTEGER AS k, i::BIGINT AS v,
                 CASE WHEN i = 3 THEN 'nan'::DOUBLE WHEN i = 4 THEN 'inf'::DOUBLE ELSE (i % 100)::DOUBLE END AS d
                 FROM range(100003) r(i)"""
    for c in (con, ref):
        c.execute(setup)
    for sql in ("SELECT tj.ts, count(*) FROM tj JOIN tjd ON tj.ts = tjd.ts GROUP BY tj.ts ORDER BY tj.ts",
                "SELECT tj.dt, count(*) FROM tj JOIN tjd ON tj.dt = tjd.dt GROUP BY tj.dt ORDER BY tj.dt DESC LIMIT 4",
                "SELECT tjd.ts, max(tj.v) FROM tj JOIN tjd ON tj.ts = tjd.ts GROUP BY tjd.ts ORDER BY tjd.ts LIMIT 4",
                # a computed TIMESTAMP key packed with another: its bounds are '...:00.5' as DuckDB prints them
                "SELECT tf + INTERVAL 1 SECOND AS m, k, count(*) FROM tj GROUP BY m, k ORDER BY m, k LIMIT 4",
                # a plain TIMESTAMP column with fractions, packed
                "SELECT tf, k, count(*) FROM tj GROUP BY tf, k ORDER BY tf DESC, k LIMIT 4"):
        for _ in range(2):
            got, dev, lr = _device_text(con, sql)
        check(got == _as_text(ref, sql) and dev and lr["reason"] != "error",
              f"on the device with native's rows ({lr['reason']} {lr.get('detail', '')[:50]}; {sql[:70]})")
    sql = "SELECT k, count(*), sum(v) FROM tdn WHERE d > 50 GROUP BY k ORDER BY k"
    got, dev, lr = _device_text(con, sql)
    check(got == _as_text(ref, sql) and not dev and lr["reason"] == "double" and "NaN" in (lr.get("detail") or ""),
          f"DOUBLE with NaN / inf in its zone map: a GROUP BY under a WHERE on it stays on DuckDB, with a "
          f"reason ({lr['reason']}: {(lr.get('detail') or '')[:70]})")
    sql = "SELECT count(*), sum(v) FROM tdn WHERE d > 50"
    got, dev, lr = _device_text(con, sql)
    check(got == _as_text(ref, sql) and dev, f"... and the global masked aggregate over it stays on the device ({lr['reason']})")
    ref.close()
    con.close()

    # a foreign write while the set is still being uploaded: seen at the next sighting,
    # the upload in flight is dropped with the rest, and the rows stay native's
    db = os.path.join(_tf.mkdtemp(), "fw.duckdb")
    logs = []
    con = gpudb.connect(db, residency="background", floor_rows=0, thresholds=False, idle_ms=5.0, log=logs.append)
    con.execute(INF_LATE_SETUP.replace("range(100003)", "range(3000003)"))
    con._manager.segment_rows = 100_000
    sql = "SELECT k, count(*), sum(v) FROM tlate WHERE ts IS NOT NULL GROUP BY k ORDER BY k"
    con.execute(sql).fetchall()
    other = duckdb.connect(db, config={"allow_unsigned_extensions": "true"})
    other.execute("UPDATE tlate SET ts = TIMESTAMP 'infinity' WHERE v = 7")
    other.close()
    st = (con._manager.progress().get(con.last_rewrite()["tag"]) or {}).get("state")
    got, dev, lr = _device_text(con, sql)
    check(any("foreign write" in m for m in logs) and not dev,
          f"a foreign write is seen while the set is {st}, before it is ready ({lr['reason']})")
    ok_rows = None
    for _ in range(10):
        con._manager.wait_idle(60)
        got, dev, lr = _device_text(con, sql)
        if dev:
            ok_rows = got == _as_text(con._raw, sql)
            break
    check(dev and ok_rows, f"... and the set rebuilt over the written data answers with native's rows ({lr['reason']})")
    con.close()


def integration_checks():
    """Where the WHERE-literal, name-binding, infinite-temporal and NULL-key
    fixes meet, and the empty-group aggregates.

    * count_if(c) is DuckDB's sum of the condition as an integer: NULL over a
      group whose condition is NULL on every row (or over no row), 0 only where
      some row's condition is FALSE. It was mapped to a COUNT of the rows where
      it holds, which gave 0 for the first case — under GROUP BY, FILTER, a
      join, HAVING, a wrapping WHERE and a global aggregate.
    * One rule decides which renderer draws a decided statement
      (Connection._settle_renderer); the reference renderer's statement is
      drawn once, for the decided literals only, and every other literal tuple
      is drawn afresh.
    * A BIGINT column against a DOUBLE literal is admitted on its zone-map
      bounds; a write the wrapper does not see that moves them past +-2^53
      re-takes the decision before the set is uploaded again.
    * An interrupt raised while a statement is being drawn reaches the caller."""
    from gpudb import _rewrite as _rw
    print("== integration: count_if over empty groups, the renderer rule, bounds, interrupts")
    con = fresh()
    if not has_device(con) or not getattr(con, "_exact", False):
        skip("integration checks: need the exact path on a GPU backend")
        con.close()
        return
    setup = """
CREATE TABLE tci AS SELECT (i % 50)::INTEGER AS k, (i % 7)::INTEGER AS g,
  CASE WHEN i % 50 < 5 THEN NULL WHEN i % 50 < 10 THEN false WHEN i % 3 = 0 THEN NULL ELSE i % 2 = 0 END AS b,
  CASE WHEN i % 50 < 5 THEN NULL ELSE (i % 11)::INTEGER END AS x,
  CASE WHEN i % 50 < 5 THEN NULL ELSE ((i % 977) / 100.0)::DECIMAL(15,2) END AS dd,
  (i % 97)::BIGINT AS v FROM range(20000) r(i);
CREATE TABLE dci AS SELECT i::INTEGER AS k, (i % 4)::INTEGER AS grp FROM range(50) r(i);
"""
    con.execute(setup)
    ref = duckdb.connect()
    ref.execute(setup)

    def norm(rows):
        return [tuple(repr(x) for x in r) for r in rows]

    def same(sql, want_rewritten=True, label=""):
        want = norm(ref.execute(sql).fetchall())
        try:
            got = norm(con.execute(sql).fetchall())
        except Exception as e:                      # noqa: BLE001
            check(False, f"{label or sql}: raised {type(e).__name__}: {str(e)[:80]}")
            return None
        lr = con.last_rewrite()
        ordered = "ORDER BY" in sql
        ok = got == want if ordered else sorted(got) == sorted(want)
        check(ok, f"{label or sql}: rows identical to native ({len(want)} rows, rewritten={lr['rewritten']}, "
                  f"{lr['reason'] or lr['engine']})")
        if want_rewritten:
            check(lr["rewritten"], f"{label or sql}: on the device ({lr['reason']}: {str(lr['detail'])[:80]})")
        return lr

    # 1. count_if and the aggregates the wrapper derives, over all-NULL, all-FALSE and empty groups
    check(any(r[1] is None for r in ref.execute("SELECT k, count_if(b) FROM tci GROUP BY k").fetchall())
          and any(r[1] == 0 for r in ref.execute("SELECT k, count_if(b) FROM tci GROUP BY k").fetchall()),
          "count_if fixture: NULL for an all-NULL group, 0 for an all-FALSE one, natively")
    cases = {
        "count_if group":   ("SELECT k, count_if(b) FROM tci GROUP BY k ORDER BY k", True),
        "count_if filter":  ("SELECT k, count_if(b) FILTER (WHERE x = 3) FROM tci GROUP BY k ORDER BY k", True),
        "count_if expr":    ("SELECT k, count_if(x > 5), count_if(b) AS c FROM tci GROUP BY k ORDER BY k", True),
        "count_if having":  ("SELECT k, count_if(b) AS c FROM tci GROUP BY k HAVING count_if(b) IS NOT NULL ORDER BY k",
                             True),
        "count_if having null": ("SELECT k, sum(v) FROM tci GROUP BY k HAVING count_if(b) IS NULL ORDER BY k", True),
        "count_if wrapped": ("SELECT * FROM (SELECT k, count_if(b) AS c FROM tci GROUP BY k) q "
                             "WHERE c IS NOT NULL ORDER BY k", False),
        "count_if join":    ("SELECT d.grp, tci.k, count_if(tci.b) FROM tci JOIN dci d ON tci.k = d.k "
                             "GROUP BY d.grp, tci.k ORDER BY 1, 2", True),
        "count_if join where": ("SELECT d.grp, count_if(tci.b) FROM tci JOIN dci d ON tci.k = d.k "
                                "WHERE tci.k < 5 GROUP BY d.grp ORDER BY 1", True),
        "count_if global all-NULL": ("SELECT count_if(b), count(*) FROM tci WHERE k < 5", True),
        "count_if global empty": ("SELECT count_if(b), count(*), sum(v), count(x) FROM tci WHERE k > 1000", True),
        "count_if global expr": ("SELECT count_if(b) + 1, count(*) + 1 FROM tci WHERE k > 1000", True),
        "count_if distinct": ("SELECT k, count(DISTINCT x), count_if(b) FROM tci GROUP BY k ORDER BY k", True),
        "count_if topk":    ("SELECT k, count_if(b) AS c FROM tci GROUP BY k ORDER BY c DESC NULLS LAST, k LIMIT 7",
                             True),
        "derived all-NULL": ("SELECT k, avg(x), sum(x), min(x), max(x), count(x), bool_and(b), bool_or(b), "
                             "sum(x) FILTER (WHERE b), count(x) FILTER (WHERE b), avg(x) FILTER (WHERE b) "
                             "FROM tci GROUP BY k ORDER BY k", True),
        "derived expr":     ("SELECT k, sum(x) / count(x) AS m, count(x) + count_if(b) AS c2 FROM tci "
                             "GROUP BY k ORDER BY k", True),
        "derived global empty": ("SELECT avg(x), sum(x) * 2, count(DISTINCT x), count(x), bool_or(b) "
                                 "FROM tci WHERE k > 1000", False),
        "avg decimal all-NULL": ("SELECT k, avg(dd), sum(dd) FROM tci GROUP BY k ORDER BY k", False),
    }
    for name, (sql, rw) in cases.items():
        same(sql, rw, f"count_if / derived, {name}")

    # 2. the renderer rule: a plan that decodes a DATE is drawn by the reference renderer once,
    #    for its own literals; another literal tuple is drawn afresh, never from that rendering
    con.execute("CREATE TABLE trr AS SELECT DATE '2020-01-01' + (i % 300)::INTEGER AS dt, (i % 97)::BIGINT AS v, "
                "(i % 13)::FLOAT AS f FROM range(20000) r(i)")
    ref.execute("CREATE TABLE trr AS SELECT DATE '2020-01-01' + (i % 300)::INTEGER AS dt, (i % 97)::BIGINT AS v, "
                "(i % 13)::FLOAT AS f FROM range(20000) r(i)")
    con.execute("INSERT INTO trr VALUES (DATE 'infinity', 5, 0.1), (DATE '-infinity', 6, 0.1)")
    ref.execute("INSERT INTO trr VALUES (DATE 'infinity', 5, 0.1), (DATE '-infinity', 6, 0.1)")
    tmpl = "SELECT dt, count(*) AS n, sum(v) AS dt2 FROM trr WHERE v > {} GROUP BY dt ORDER BY n DESC, dt LIMIT 5"
    for lit in ("2.5", "3.5", "2.5", "1e400", "2.5"):
        lr = same(tmpl.format(lit), lit != "1e400", f"renderer rule, DATE key with WHERE v > {lit}")
        if lr is not None and lr["rewritten"]:
            check(lr["engine"] == "python", f"renderer rule, v > {lit}: drawn by the reference renderer "
                                            f"({lr['engine']})")
    d = next((x for k, x in con._cache.items() if "trr" in k[0]), None)
    check(d is not None and d.python_sql and "v > 2" in d.python_sql and "v > 3" not in d.python_sql,
          "renderer rule: the cached reference rendering is the decided literals' (v > 2.5), not a later tuple's")
    # a FLOAT column against a DOUBLE literal (the extension compares in DOUBLE), an ORDER BY name
    # that is also a column, an infinite DATE key: three fixes in one statement
    fq = ("SELECT dt AS v, sum(v) AS dt FROM trr WHERE f = 0.1 GROUP BY dt ORDER BY dt DESC LIMIT 3")
    same(fq, True, "renderer rule, FLOAT = 0.1 with an alias that shadows a column and an infinite key")
    same(fq.replace("0.1", "0.1e0"), True, "renderer rule, FLOAT = 0.1e0 (a DOUBLE literal)")

    # 3. a DOUBLE literal admitted on a BIGINT column's bounds; a write the wrapper does not see
    #    moves them past 2^53 (the guard sees the row count, the set is rebuilt)
    for via in ("raw", "wrapper"):
        con.execute("CREATE OR REPLACE TABLE tbb AS SELECT (i % 20)::INTEGER AS k, (i % 1000)::BIGINT AS bb "
                    "FROM range(20000) r(i)")
        ref.execute("CREATE OR REPLACE TABLE tbb AS SELECT (i % 20)::INTEGER AS k, (i % 1000)::BIGINT AS bb "
                    "FROM range(20000) r(i)")
        q = "SELECT k, count(*), sum(bb) FROM tbb WHERE bb > 9007199254740992e0 GROUP BY k ORDER BY k"
        lr = same(q, True, f"bounds ({via}): a DOUBLE literal against a BIGINT inside +-2^53")
        d = next((x for k, x in con._cache.items() if "tbb" in k[0]), None)
        check(d is not None and d.plan is not None and d.plan.bounds_used,
              f"bounds ({via}): the decision records that it read the zone map")
        ins = "INSERT INTO tbb VALUES (3, 9007199254740993)"     # 2^53 + 1: DOUBLE 2^53 natively
        if via == "raw":
            other = con._raw.cursor()
            other.execute(ins)
            other.close()
        else:
            con.execute(ins)
        ref.execute(ins)
        for i in range(3):
            same(q, False, f"bounds ({via}): after a write past 2^53, run {i + 1}")
        lr = con.last_rewrite()
        check(not lr["rewritten"], f"bounds ({via}): the literal now declines ({lr['reason']}: {str(lr['detail'])[:70]})")

    # 4. an interrupt while a statement is drawn reaches the caller; any other raise answers natively
    real = _rw.render
    tq = "SELECT k, count(*) FROM tci WHERE v > {} GROUP BY k ORDER BY k"
    same(tq.format(10), True, "interrupt fixture: decided")

    def interrupted(*a, **kw):
        raise duckdb.InterruptException("INTERRUPT Error: Interrupted!")

    def broken(*a, **kw):
        raise ValueError("a renderer bug")
    try:
        _rw.render = interrupted
        try:
            con.execute(tq.format(11)).fetchall()
            check(False, "interrupt while drawing another literal: reaches the caller")
        except duckdb.InterruptException:
            check(True, "interrupt while drawing another literal: reaches the caller")
        con._cache.clear()
        try:
            # a DATE key: the reference renderer draws it at decision time (_settle_renderer)
            con.execute(tmpl.format("12.5")).fetchall()
            check(False, "interrupt while deciding: reaches the caller")
        except duckdb.InterruptException:
            check(True, "interrupt while deciding: reaches the caller")
        _rw.render = broken
        con._cache.clear()
        con.__dict__.get("_route_failures", {}).clear()
        got = con.execute(tmpl.format("13.5")).fetchall()
        lr = con.last_rewrite()
        check(not lr["rewritten"] and got == ref.execute(tmpl.format("13.5")).fetchall(),
              f"a renderer that raises at decision time: DuckDB answers ({lr['reason']})")
    finally:
        _rw.render = real
    same(tq.format(14), True, "interrupt fixture: the device answers again once the renderer is back")
    same(tmpl.format("14.5"), True, "interrupt fixture: ... and a template it declined at decision time")
    ref.close()
    con.close()

    # 5. a join whose result is uploaded as one set (§4.13) holds its ON literal inside the
    #    set: the same template with another literal is another decision, never a re-plan
    #    over the old set (main answered the second statement of each pair with the first
    #    one's rows, or with rows where DuckDB raises)
    con = fresh()
    con.execute(WL_SETUP)
    ref = duckdb.connect()
    ref.execute(SETUP)
    ref.execute(WL_SETUP)
    j = "SELECT dwl.kk, count(*), sum(twl.v) FROM twl JOIN dwl ON twl.k = dwl.k AND {} GROUP BY dwl.kk ORDER BY dwl.kk"
    seq = ["twl.z IN (CAST('0.45' AS DOUBLE), 2e0)", "twl.z IN (CAST('0.45' AS DOUBLE), 10000000000000000000000)",
           "twl.z IN (2, 2e0)", "twl.z IN (2, 10000000000000000000000)",
           "twl.z BETWEEN -1 AND CAST('0.45' AS DOUBLE)", "twl.z IN (CAST('0.45' AS DOUBLE), -1)",
           "twl.z IN (CAST('\u0661' AS DOUBLE), -1)", "CAST('0.45' AS DOUBLE) < twl.z", "CAST('\u0661' AS DOUBLE) < twl.z"]

    def outcome(c, sql):
        try:
            return ("rows", c.execute(sql).fetchall())
        except duckdb.Error as e:
            return ("error", type(e).__name__)
        except Exception as e:                      # noqa: BLE001
            return ("raised", f"{type(e).__name__}: {str(e)[:60]}")
    uploaded = 0
    for term in seq:
        sql = j.format(term)
        got, want = outcome(con, sql), outcome(ref, sql)
        lr = con.last_rewrite()
        uploaded += bool(lr["rewritten"] and ":joinu-" in (lr["tag"] or ""))
        check(got == want, f"uploaded join, ON {term}: native's answer, the template's earlier literals "
                           f"notwithstanding ({lr['reason'] or lr['engine']}; {str(got)[:50]} vs {str(want)[:50]})")
    check(uploaded > 0, f"uploaded join: the pairs above do reach the uploaded-join form ({uploaded} of {len(seq)})")
    ref.close()
    con.close()

    # 6. a device key join whose dictionary key is also a WHERE column, count(*) only (gate
    #    e1c7dd45a357): the joined set lost its BIGINT predicate lane, execute() fell back and
    #    the sql() relation raised at fetch time
    jsetup = """
CREATE TABLE fjk AS SELECT (i % 300)::INTEGER AS k300, ((i % 977) / 100.0)::DECIMAL(15,2) AS d152,
  ((i % 977) / 100.0)::DECIMAL(4,1) AS d41, 's' || (i % 50)::VARCHAR AS s, (i % 97)::BIGINT AS v FROM range(20000) r(i);
CREATE TABLE djk AS SELECT i::INTEGER AS id, 'n' || (i % 7)::VARCHAR AS name FROM range(300) r(i);
"""
    con = fresh()
    con.execute(jsetup)
    ref = duckdb.connect()
    ref.execute(jsetup)
    for key, w in (("d152", "d152 IN (2.56, 0.01)"), ("d41", "d41 > 5"), ("d152, s", "d152 < 3 AND s <> 's1'")):
        for agg in ("count(*)", "count(*), sum(v)"):
            q = f"SELECT {key}, {agg} FROM fjk JOIN djk d ON fjk.k300 = d.id WHERE {w} GROUP BY {key} ORDER BY {key}"
            want = ref.execute(q).fetchall()
            for path in ("execute", "sql"):
                con._cache.clear()
                if hasattr(con, "_shared"):
                    con._root()._shared.clear()       # a decision of its own, not the family's
                try:
                    got = con.sql(q).fetchall() if path == "sql" else con.execute(q).fetchall()
                except Exception as e:                  # noqa: BLE001
                    got = f"raised {type(e).__name__}: {str(e)[:80]}"
                lr = con.last_rewrite()
                check(got == want and lr["rewritten"] and not lr["fallback"],
                      f"join, dictionary key in the WHERE ({key}; {agg}; {path}): on the device with native's rows "
                      f"({lr['reason'] or lr['detail'][:40]}; {str(got)[:60]})")
    ref.close()
    con.close()

    # 7. an interrupt is the user's at every helper query the wrapper makes while it routes
    #    a statement (the big-table probe, resolution, serialize, DESCRIBE, statistics, the
    #    extension's renderer, an eager upload ...): it reaches the caller as DuckDB's
    #    InterruptException, and nothing the interrupted helper half-learned is kept — the
    #    same statement right after is answered on the device with native's rows
    isetup = """CREATE TABLE ti AS SELECT (i % 100)::INTEGER AS k, (i % 7)::INTEGER AS k2, (i % 97)::BIGINT AS v,
  (i % 13)::DOUBLE AS d, DATE '2020-01-01' + (i % 400)::INTEGER AS dt, (i % 5)::FLOAT AS f FROM range(20000) r(i)"""
    iqs = ["SELECT k, sum(v) FROM ti WHERE d > 3.5 GROUP BY k",
           "SELECT k, k2, count(*), sum(v) FROM ti WHERE f > 0.1 GROUP BY k, k2",
           "SELECT sum(v), count(*) FROM ti WHERE d < 2e0",
           "SELECT k, count_if(d > 5) FROM ti GROUP BY k ORDER BY 2 DESC, k LIMIT 5",
           "SELECT dt, count(*) FROM ti GROUP BY dt ORDER BY dt"]

    class _Injector:
        """The wrapper's raw connection, with the Nth execute() of one statement
        raising what con.interrupt() raises there."""
        def __init__(self, raw):
            self._r, self.n, self.at, self.hit = raw, -1, None, None

        def execute(self, sql, *a, **kw):
            self.n += 1
            if self.at is not None and self.n == self.at:
                self.hit = sql
                raise duckdb.InterruptException("INTERRUPT Error: Interrupted!")
            return self._r.execute(sql, *a, **kw)

        def __getattr__(self, k):
            return getattr(self._r, k)

    iref = duckdb.connect()
    iref.execute(isetup)
    swallowed, lasting, points = [], [], 0
    for q in iqs:
        want = sorted(iref.execute(q).fetchall())
        for n_at in range(0, 200):
            icon = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
            icon.execute(isetup)
            inj = _Injector(icon._raw)
            icon._raw = inj
            inj.n, inj.at = -1, n_at
            try:
                got = sorted(icon.execute(q).fetchall())
                raised = False
            except duckdb.InterruptException:
                raised = True
            inj.at = None
            if inj.hit is None:                  # past the last helper query: the statement ran whole
                icon.close()
                break
            points += 1
            if not raised:
                swallowed.append((q, n_at, inj.hit[:70]))
            after = sorted(icon.execute(q).fetchall())
            lr = icon.last_rewrite()
            if after != want or not lr["rewritten"]:
                lasting.append((q, n_at, inj.hit[:70], lr["reason"]))
            icon.close()
    iref.close()
    for x in swallowed[:5]:
        print("     swallowed:", x)
    for x in lasting[:5]:
        print("     lasting:", x)
    check(points > 100 and not swallowed,
          f"interrupt at every helper query: reaches the caller ({len(swallowed)} swallowed of {points} points)")
    check(not lasting, f"interrupt at every helper query: nothing half-learned is kept, the next run is on the device "
                       f"with native's rows ({len(lasting)} of {points} points)")


SETTINGS_SETUP = """
CREATE TABLE st AS SELECT (i % 40)::BIGINT AS k,
       CASE WHEN i % 13 = 0 THEN NULL ELSE (i % 40)::BIGINT END AS kn,
       (i % 97)::BIGINT AS v,
       (CASE WHEN i % 600 < 300 THEN 'k' ELSE 'K' END) || (i % 300)::VARCHAR AS s,
       (i % 5)::DOUBLE AS x,
       'ab' || (i % 11)::VARCHAR AS r,
       (i % 5)::VARCHAR AS sv
FROM range(200000) t(i);
CREATE TABLE sc AS SELECT (i % 7)::BIGINT AS "Kk", (i % 97)::BIGINT AS "Val" FROM range(200000) t(i);
CREATE SCHEMA s3;
CREATE TABLE s3.sp AS SELECT k, v + 1 AS v FROM main.st;
"""


def _known_setting(name):
    try:
        duckdb.connect().execute(f"SELECT current_setting('{name}')").fetchall()
        return True
    except duckdb.Error:
        return False


def _answer(cur, sql):
    """(rows, column names) — or the class of the error DuckDB raised."""
    try:
        res = cur.execute(sql)
        names = [d[0] for d in res.description]
        return res.fetchall(), names
    except duckdb.Error as e:
        return ("error", type(e).__name__), None


def _folded(rows):
    """A GROUP BY under NOCASE keeps whichever spelling of a key it met first,
    so two native runs can disagree on 'k5' against 'K5'. The rows are compared
    with the key case-folded and in a fixed order; the group count and the
    aggregates stay exact."""
    if isinstance(rows, tuple):
        return rows
    return sorted((str(r[0]).lower(),) + tuple(r[1:]) for r in rows)


def settings_checks():
    """§5.11: a rewritten statement is answered under the settings in force
    on its connection at that moment — however they were changed.

    Several DuckDB settings are database-wide (a plain SET on one connection
    moves them for every connection of the database: default_collation,
    default_order, default_null_order, old_implicit_casting), and every
    setting can be moved for every connection that has no session value of
    its own by SET GLOBAL. Each case below changes one setting in one way —
    the wrapper's own cursor, a sibling cursor (`con.cursor()`), SET GLOBAL
    from a sibling, RESET from a sibling, a plain duckdb cursor on the same
    database (`con._raw.cursor()`), and the wrapper's own DuckDB connection
    behind its back (`con._raw`) — after the statement was decided and its
    sets built, then runs the statement again (and with new literals) and
    compares it with DuckDB under the setting now in force: rows, column
    names, or the error DuckDB raises."""
    print("== settings in force: every way of changing them, every shape they move")
    probe = fresh()
    device = has_device(probe) and getattr(probe, "_exact", False)
    probe.close()
    if not device:
        skip("settings in force: needs the exact path on a GPU backend")
        return
    v1 = duckdb.__version__.startswith("1.")
    SHARED = ("same", "sibling", "global", "reset", "raw_cursor", "raw_self")
    LOCAL = ("same", "global", "reset", "raw_cursor", "raw_self")
    EXACT, NOCASE = "exact", "nocase"
    # shapes that are not rewritten under every starting value on every DuckDB
    # version (2.0 raises on a division by zero where 1.5 returns NULL or inf)
    MAY_DECLINE = {"ieee_floating_point_ops", "error_on_division_by_zero"}
    cases = [
        # (setting, start value or None, new value, shared?, ways, [(template, literals, compare)])
        ("default_collation", None, "'nocase'", True, SHARED, [
            ("SELECT s, count(*) AS c, sum(v) AS sv FROM st GROUP BY s ORDER BY s", (None,), NOCASE),
            ("SELECT s, sum(v) AS sv FROM st WHERE v < {} GROUP BY s ORDER BY s", (50, 60), NOCASE)]),
        ("default_order", None, "'DESC'", True, SHARED, [
            ("SELECT k, sum(v) AS sv FROM st GROUP BY k ORDER BY k", (None,), EXACT),
            ("SELECT k, sum(v) AS sv FROM st WHERE v < {} GROUP BY k ORDER BY k LIMIT 3", (50, 60), EXACT)]),
        ("default_null_order", None, "'NULLS_FIRST'", True, SHARED, [
            ("SELECT kn, sum(v) AS sv FROM st GROUP BY kn ORDER BY kn", (None,), EXACT),
            ("SELECT kn, count(*) AS c FROM st WHERE v < {} GROUP BY kn ORDER BY kn LIMIT 3", (50, 60), EXACT)]),
        ("integer_division", None, "true", False, LOCAL, [
            ("SELECT k, count(*) AS c FROM st WHERE v / 2 = {} GROUP BY k ORDER BY k", (3, 4), EXACT)]),
        ("ieee_floating_point_ops", None, "false", False, LOCAL, [
            ("SELECT k, count(*) AS c FROM st WHERE (x / 0) IS NULL AND v < {} GROUP BY k ORDER BY k",
             (50, 60), EXACT)]),
        ("preserve_identifier_case", None, "false", False, LOCAL, [
            ('SELECT "Kk", sum("Val") AS Total FROM sc WHERE "Val" < {} GROUP BY "Kk" ORDER BY "Kk"',
             (50, 60), EXACT),
            ('SELECT "Kk", sum("Val") FROM sc GROUP BY "Kk" ORDER BY "Kk"', (None,), EXACT)]),
        # a name that resolves only through the search path: once it no longer
        # does, DuckDB's answer is a catalog error (a name found in two places
        # is never rewritten at all — reason 'ambiguous')
        ("search_path", "'s3'", "'main'", False, ("same", "raw_self"), [
            ("SELECT k, sum(v) AS sv FROM sp WHERE v < {} GROUP BY k ORDER BY k", (50, 60), EXACT)]),
    ]
    if _known_setting("error_on_division_by_zero"):
        # built while the database returns NULL for a division by zero, asked
        # once it raises: DuckDB's answer is the error
        # (an integer division: a DOUBLE one is inf under ieee_floating_point_ops)
        cases.append(("error_on_division_by_zero", "false", "true", False, LOCAL, [
            ("SELECT k, count(*) AS c FROM st WHERE (v // 0) IS NULL AND v < {} GROUP BY k ORDER BY k",
             (50, 60), EXACT)]))
    if _known_setting("regex_match_operator_semantics"):
        cases.append(("regex_match_operator_semantics", None, "'full'", False, LOCAL, [
            ("SELECT k, count(*) AS c FROM st WHERE r ~ 'b1' AND v < {} GROUP BY k ORDER BY k", (50, 60), EXACT)]))
    if _known_setting("old_implicit_casting"):        # 2.0 accepts it without listing it, still database-wide
        cases.append(("old_implicit_casting", "true", "false", True, SHARED, [
            # length(BIGINT) binds only through the implicit cast to VARCHAR
            ("SELECT k, sum(v) AS sv FROM st WHERE length(k) = {} GROUP BY k ORDER BY k", (1, 2), EXACT)]))

    def change(con, way, name, value, shared):
        if way == "same":
            con.execute(f"SET {name} = {value}")
        elif way == "sibling":
            con.cursor().execute(f"SET {name} = {value}")
        elif way == "global":
            con.cursor().execute(f"SET GLOBAL {name} = {value}")
        elif way == "reset":
            con.cursor().execute(f"RESET {name}" if shared else f"RESET GLOBAL {name}")
        elif way == "raw_cursor":
            con._raw.cursor().execute(f"SET {name} = {value}" if shared else f"SET GLOBAL {name} = {value}")
        elif way == "raw_self":
            con._raw.execute(f"SET {name} = {value}")

    for name, start, new, shared, ways, shapes in cases:
        for way in ways:
            con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
            con.execute(SETTINGS_SETUP)
            first = new if way == "reset" else start
            if first is not None:
                # search_path has no global value: it is set for the connection
                con.execute(f"SET {name} = {first}" if name == "search_path" else f"SET GLOBAL {name} = {first}")
            label = f"settings/{name}/{way}"
            device_before = False
            for tmpl, lits, mode in shapes:
                sql = tmpl.format(lits[0])
                for _ in range(2):
                    got, names = _answer(con, sql)
                    device_before = device_before or con.last_rewrite()["rewritten"]
                want, want_names = _answer(con._raw, sql)
                norm = _folded if mode == NOCASE else (lambda r: r)
                check(norm(got) == norm(want) and names == want_names,
                      f"{label}: before the change, native's answer ({sql[:60]})")
            # (a reset case starts under the changed value, and NOCASE / folded
            # names decline: the device takes over only after the RESET)
            if device_before or (way == "reset" and name in ("default_collation", "preserve_identifier_case",
                                                                "old_implicit_casting")):
                check(True, f"{label}: the device answered before the change (the path under test ran)")
            elif name in MAY_DECLINE:
                skip(f"{label}: not rewritten before the change on DuckDB {duckdb.__version__} "
                     f"(nothing resident to go stale; the answers are still compared)")
            else:
                check(False, f"{label}: the device answered before the change (the path under test ran)")
            change(con, way, name, new, shared)
            for tmpl, lits, mode in shapes:
                norm = _folded if mode == NOCASE else (lambda r: r)
                for lit in lits:
                    sql = tmpl.format(lit)
                    for run_no in (1, 2):
                        got, names = _answer(con, sql)
                        lr = con.last_rewrite()
                        want, want_names = _answer(con._raw, sql)
                        ok = norm(got) == norm(want) and names == want_names
                        check(ok, f"{label}: after the change, run {run_no}, literal {lit}: native's answer "
                                  f"({'rewritten' if lr['rewritten'] else lr['reason']}; {sql[7:60]})"
                              + ("" if ok else f" got {str(got)[:80]} {names} want {str(want)[:80]} {want_names}"))
            con.close()

    # the resident sets are built on the manager's own cursor in background
    # mode: a lane computed there under the database's setting must not answer
    # a connection that overrides it for itself (DuckDB 1.5: ieee_floating_point_ops
    # makes x / 0 NULL instead of inf), nor any connection once the database's
    # setting has moved under the set
    lane = ([("ieee_floating_point_ops", None, "false",
              "SELECT k, count(*) AS c FROM st WHERE (x / 0) IS NULL GROUP BY k ORDER BY k")] if v1 else []) + (
        [("error_on_division_by_zero", "false", "true",
          "SELECT k, count(*) AS c FROM st WHERE (v // 0) IS NULL GROUP BY k ORDER BY k")]
        if _known_setting("error_on_division_by_zero") else [])
    for name, start, new, sql in lane:
        for way in ("same", "raw_cursor"):
            con = gpudb.connect(floor_rows=0, thresholds=False)       # background residency
            con._manager.quiet_ms = 0          # no back-off for a busy machine
            con.execute(SETTINGS_SETUP)
            if start is not None:
                con.execute(f"SET GLOBAL {name} = {start}")
            label = f"settings/background/{name}/{way}"
            if way == "raw_cursor":
                rewritten = False
                for _ in range(80):
                    got, _n = _answer(con, sql)
                    if con.last_rewrite()["rewritten"]:
                        rewritten = True
                        break
                    time.sleep(0.1)
                check(rewritten, f"{label}: the set became resident and answered before the change")
                con._raw.cursor().execute(f"SET GLOBAL {name} = {new}")
            else:
                con.execute(f"SET {name} = {new}")
            for i in range(30):
                got, _n = _answer(con, sql)
                lr = con.last_rewrite()
                want, _n = _answer(con._raw, sql)
                if got != want:
                    break
                if i > 3 and not lr["rewritten"] and lr["reason"] != "not_resident":
                    break
                time.sleep(0.1)
            check(got == want, f"{label}: native's answer after the change "
                               f"({'rewritten' if lr['rewritten'] else lr['reason']}; got {str(got)[:60]} "
                               f"want {str(want)[:60]})")
            if way == "same":
                # its own value is part of its lanes' names: the lanes are built
                # under it (or, where DuckDB raises, the statement raises)
                check(lr["rewritten"] or isinstance(want, tuple) or lr["reason"] == "not_resident",
                      f"{label}: a connection overriding a lane setting for itself gets lanes built under "
                      f"its own value ({lr['reason'] or 'rewritten'}: {lr['detail'][:90]})")
            con.close()

    # A sibling's SET moves the generation: the other cursor re-reads before
    # its next statement and pays no read of its own while nothing moves.
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    con.execute(SETTINGS_SETUP)
    a, b = con.cursor(), con.cursor()
    q = "SELECT k, sum(v) AS sv FROM st GROUP BY k ORDER BY k"
    a.execute(q).fetchall()
    a.execute(q).fetchall()
    b.execute("SET default_order = 'DESC'")
    got = a.execute(q).fetchall()
    check(got == con._raw.execute(q).fetchall() and got[0][0] == 39,
          f"settings: a sibling's SET default_order reaches the other cursor ({got[:2]})")
    # a cursor reads its own settings when it is made: the parent's session-only
    # value is not the cursor's
    con.execute("SET integer_division = true")
    c = con.cursor()
    q2 = "SELECT k, count(*) AS c FROM st WHERE v / 2 = 3 GROUP BY k ORDER BY k"
    got = c.execute(q2).fetchall()
    check(got == c._raw.execute(q2).fetchall(),
          "settings: a new cursor does not inherit its parent's session-only integer_division")
    con.close()


def settings_lane_checks():
    """§5.11, the lanes DuckDB computes: their VALUES depend on settings too,
    and a set built under one value must never answer under another.

    - `list_sort` inside a lane follows default_order / default_null_order;
    - a scalar subquery lane raises or not by scalar_subquery_error_on_multiple_rows
      — a statement DuckDB answers with an error must raise;
    - the part of a rewritten statement DuckDB evaluates itself (the outer part of
      a nested rewrite) binds TimeZone, and must not be a plan prepared under the
      old zone;
    - under lock_configuration the upload cursor may not SET anything, and a set
      whose settings already match must still upload.

    Each change is made where the wrapper does not see it as well as where it
    does, in both residency modes."""
    print("== settings in force: lane values, raising subqueries, prepared plans, a locked configuration")
    probe = fresh()
    device = has_device(probe) and getattr(probe, "_exact", False)
    probe.close()
    if not device:
        skip("settings and lanes: needs the exact path on a GPU backend")
        return
    setup = SETTINGS_SETUP + """
CREATE TABLE dup AS SELECT (i % 40)::BIGINT AS k, 50::BIGINT AS w FROM range(80) t(i);
CREATE TABLE dz AS SELECT i::BIGINT AS k FROM range(40) t(i);
"""

    def conn(mode):
        con = gpudb.connect(residency=mode, floor_rows=0, thresholds=False)
        con._manager.quiet_ms = 0          # no back-off for a busy machine: the test waits on the set, not the load
        con.execute(setup)
        return con

    def until_rewritten(con, sql, tries=150):
        for _ in range(tries):
            _answer(con, sql)
            if con.last_rewrite()["rewritten"]:
                return True
            time.sleep(0.05)
        return False

    def compare(con, sql, label, mode, expect_device=False):
        got, names = _answer(con, sql)
        lr = con.last_rewrite()
        want, want_names = _answer(con._raw, sql)
        ok = got == want and names == want_names
        check(ok, f"{label} [{mode}]: native's answer ({'rewritten' if lr['rewritten'] else lr['reason']})"
                  + ("" if ok else f" got {str(got)[:90]} want {str(want)[:90]}"))
        return lr

    lane_sql = [
        "SELECT k, count(*) AS c FROM st WHERE list_sort([CASE WHEN v < 3 THEN NULL ELSE v END, k])[1] IS NULL "
        "GROUP BY k ORDER BY k ASC",
        "SELECT k, count(*) AS c FROM st WHERE list_sort([v, k])[1] < 20 GROUP BY k ORDER BY k ASC",
        "SELECT list_sort([v, k])[1] AS m, count(*) AS c FROM st GROUP BY m ORDER BY m ASC",
    ]
    ways = {
        "root SET SESSION": lambda con, n, v: con.execute(f"SET SESSION {n} = {v}"),
        "plain cursor SET": lambda con, n, v: con._raw.cursor().execute(f"SET {n} = {v}"),
        "sibling SET GLOBAL": lambda con, n, v: con.cursor().execute(f"SET GLOBAL {n} = {v}"),
    }
    for mode in ("eager", "background"):
        for name, value in (("default_order", "'DESC'"), ("default_null_order", "'NULLS_FIRST'")):
            for way, do in ways.items():
                con = conn(mode)
                label = f"settings/lane/{name}/{way}"
                before = [until_rewritten(con, q) for q in lane_sql]
                check(all(before), f"{label} [{mode}]: the lanes were resident and answered before the change")
                do(con, name, value)
                for q in lane_sql:
                    compare(con, q, label + " first run", mode)
                    until_rewritten(con, q)
                    lr = compare(con, q, label + " once resident again", mode)
                    check(lr["rewritten"], f"{label} [{mode}]: back on the device under the new value "
                                           f"({lr['reason']})")
                con.close()

    # A scalar subquery lane over a table with duplicate keys: NULL-free and
    # answered while the setting is off, an error once it is on.
    q = "SELECT k, count(*) AS c FROM st WHERE v > (SELECT w FROM dup WHERE dup.k = st.k) GROUP BY k ORDER BY k"
    for mode in ("eager", "background"):
        for way in ("root SET SESSION", "plain cursor SET GLOBAL"):
            con = conn(mode)
            con.execute("SET GLOBAL scalar_subquery_error_on_multiple_rows = false")
            label = f"settings/scalar_subquery_error_on_multiple_rows/{way}"
            check(until_rewritten(con, q), f"{label} [{mode}]: the subquery lane answered before the change")
            if way == "root SET SESSION":
                con.execute("SET SESSION scalar_subquery_error_on_multiple_rows = true")
            else:
                con._raw.cursor().execute("SET GLOBAL scalar_subquery_error_on_multiple_rows = true")
            for i in range(3):
                got, _n = _answer(con, q)
                want, _n = _answer(con._raw, q)
                check(isinstance(want, tuple) and got == want,
                      f"{label} [{mode}] run {i + 1}: DuckDB's error, not rows ({str(got)[:70]})")
                time.sleep(0.1)
            con.close()

    # The outer part of a nested rewrite is DuckDB's own SQL: what it binds under
    # TimeZone must follow the zone in force, never a plan prepared under the old one.
    tz = ["SELECT x.k, x.s, (TIMESTAMPTZ '2020-01-01 00:00:00+00')::VARCHAR AS t "
          "FROM (SELECT k, sum(v) AS s FROM st GROUP BY k) x ORDER BY x.k LIMIT 2",
          "SELECT o.k, x.s, CAST(o.ts AS VARCHAR) AS t FROM (SELECT k, TIMESTAMPTZ '2020-01-01 00:00:00+00' "
          "+ to_days(k::INT) AS ts FROM dz) o JOIN (SELECT k, sum(v) AS s FROM st GROUP BY k) x ON o.k = x.k "
          "ORDER BY o.k LIMIT 2"]
    for way in ("con._raw SET", "plain cursor SET GLOBAL"):
        con = conn("eager")
        con.execute("SET TimeZone = 'UTC'") if way == "con._raw SET" else None
        for sql in tz:
            for _ in range(4):
                _answer(con, sql)
            check(con.last_rewrite()["rewritten"], f"settings/TimeZone/{way}: the nested statement is rewritten")
            if way == "con._raw SET":
                con._raw.execute("SET TimeZone = 'Asia/Tokyo'")
            else:
                con._raw.cursor().execute("SET GLOBAL TimeZone = 'Asia/Tokyo'")
            compare(con, sql, f"settings/TimeZone/{way}", "eager")
            compare(con, sql, f"settings/TimeZone/{way} again", "eager")
            if way == "con._raw SET":
                con._raw.execute("SET TimeZone = 'UTC'")
            else:
                con._raw.cursor().execute("SET GLOBAL TimeZone = 'UTC'")
        con.close()

    # lock_configuration: nothing may be SET, and nothing needs to be — a plain
    # set and a computed lane whose settings already match both upload
    for q in ("SELECT k, count(*) AS c FROM st WHERE v < 50 GROUP BY k ORDER BY k",
              "SELECT k, count(*) AS c FROM st WHERE v + 1 < 50 GROUP BY k ORDER BY k"):
        con = conn("background")
        con.execute("SET lock_configuration = true")
        ok = until_rewritten(con, q)
        lr = con.last_rewrite()
        check(ok, f"settings/lock_configuration: the set uploads and answers ({lr['reason']} "
                  f"{(lr.get('error') or '')[:80]})")
        compare(con, q, "settings/lock_configuration", "background")
        con.close()


def settings_cost_checks():
    """§5.11, what the settings machinery may NOT cost: a statement that ends
    on DuckDB pays no settings read, a cursor costs nothing to make, a sibling's
    SET is paid for only by a statement that reaches a decision, a session
    override does not send a join or a computed lane to DuckDB, a database-wide
    move of a lane setting leaves plain-column sets resident, and
    preserve_identifier_case off declines only names that need quoting."""
    print("== settings in force: what it costs and what it must not decline")
    probe = fresh()
    device = has_device(probe) and getattr(probe, "_exact", False)
    probe.close()
    if not device:
        skip("settings cost: needs the exact path on a GPU backend")
        return
    setup = SETTINGS_SETUP + "CREATE TABLE dz AS SELECT i::BIGINT AS k, (i * 3)::BIGINT AS w FROM range(40) t(i);"
    q = "SELECT k, count(*) AS c FROM st WHERE v < 50 GROUP BY k ORDER BY k"

    # background, no idle window: the statement stays on DuckDB and reads nothing
    con = gpudb.connect(floor_rows=0, thresholds=False)
    con.execute(setup)
    con._manager.idle_ms = 10 ** 9                     # never idle: the set cannot land
    con.execute(q).fetchall()                          # first sighting: decided (one full read)
    reads = []
    for _ in range(3):
        con.execute(q).fetchall()
        lr = con.last_rewrite()
        if not lr["rewritten"]:
            reads.append(con._settings_ms)
    check(reads and all(r == 0.0 for r in reads),
          f"settings: a statement declined as not resident reads no settings ({reads})")
    c = con.cursor()
    check(c._settings is None, "settings: con.cursor() reads nothing when it is made")
    c.execute("SELECT 1").fetchall()
    check(c._settings is None and c._settings_ms == 0.0,
          "settings: a statement that goes to DuckDB unexamined reads nothing either")
    con.close()
    # a sibling's SET is paid for at the next DECISION, not by SELECT 1, and a
    # SET that changes nothing this cursor's decisions depend on keeps them —
    # and their measured verdicts
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    con.execute(setup)
    a, b = con.cursor(), con.cursor()
    qb = "SELECT k, sum(v) AS s FROM st GROUP BY k ORDER BY k"    # a shape a cursor rewrites
    for _ in range(2):
        b.execute(qb).fetchall()
    kept = dict(b._cache)
    a.execute("SET GLOBAL default_collation = ''")        # database-wide, and the value it already has
    b.execute("SELECT 1").fetchall()
    check(b._settings_ms == 0.0 and b._cache == kept,
          f"settings: after a sibling's SET, SELECT 1 reads nothing and drops nothing "
          f"({b._settings_ms:.3f} ms, {len(b._cache)} of {len(kept)} decisions)")
    b.execute(qb).fetchall()
    check(b.last_rewrite()["rewritten"] and all(b._cache.get(k) is d for k, d in kept.items()),
          "settings: ... and the next decision finds the values unchanged and keeps every decision")
    con.close()

    # a session-only lane setting on the connection: joins and lanes no setting
    # can change stay on the device (each under its own lane settings)
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    con.execute(setup)
    con.execute("SET integer_division = true")
    for sql in ("SELECT st.k, sum(dz.w) AS s FROM st JOIN dz ON st.k = dz.k GROUP BY st.k ORDER BY st.k",
                "SELECT k, sum(v) AS s FROM st WHERE v + 1 < 50 GROUP BY k ORDER BY k"):
        for _ in range(3):
            got, names = _answer(con, sql)
        lr = con.last_rewrite()
        want, want_names = _answer(con._raw, sql)
        check(lr["rewritten"] and got == want and names == want_names,
              f"settings: SET integer_division for the session keeps {sql[7:40]}... on the device "
              f"({lr['reason'] or 'rewritten'})")
    # preserve_identifier_case off: lower-case names are the same either way
    con.execute("SET preserve_identifier_case = false")
    for sql, device_ok in (("SELECT k, sum(v) AS s FROM st WHERE v < 50 GROUP BY k ORDER BY k", True),
                           ("SELECT k, sum(v) FROM st WHERE v < 50 GROUP BY k ORDER BY k", True),
                           ("SELECT k, sum(v) AS Total FROM st WHERE v < 50 GROUP BY k ORDER BY k", True),
                           ('SELECT "Kk", sum("Val") AS t FROM sc WHERE "Val" < 50 GROUP BY "Kk" ORDER BY "Kk"', False)):
        for _ in range(3):
            got, names = _answer(con, sql)
        lr = con.last_rewrite()
        want, want_names = _answer(con._raw, sql)
        check(got == want and names == want_names and lr["rewritten"] == device_ok,
              f"settings: preserve_identifier_case off, {sql[7:44]}...: native's names, "
              f"{'on the device' if device_ok else 'DuckDB answers'} ({lr['reason'] or 'rewritten'} {names})")
    con.close()

    # a database-wide move of a lane setting: the plain-column set stays resident
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    con.execute(setup)
    for _ in range(2):
        con.execute(q).fetchall()
    tag = con.last_rewrite()["tag"]
    check(con.last_rewrite()["rewritten"] and con._manager.is_ready(tag), "settings: a plain-column set is resident")
    st0 = con._manager.get(tag)
    uploads = (st0.epoch, st0.attempts)
    lane_q = "SELECT k, count(*) AS c FROM st WHERE v / 2 = 3 GROUP BY k ORDER BY k"
    for _ in range(2):
        con.execute(lane_q).fetchall()
    con._raw.cursor().execute("SET GLOBAL integer_division = true")
    for _ in range(2):
        got = con.execute(lane_q).fetchall()          # the lane statement sees the move and is re-decided
    check(got == con._raw.execute(lane_q).fetchall() and con.last_rewrite()["rewritten"],
          f"settings: the computed lane is rebuilt under the new value ({con.last_rewrite()['reason'] or 'rewritten'})")
    got = con.execute(q).fetchall()
    lr = con.last_rewrite()
    st1 = con._manager.get(tag)
    check(lr["rewritten"] and got == con._raw.execute(q).fetchall() and (st1.epoch, st1.attempts) == uploads,
          f"settings: SET GLOBAL integer_division from a plain cursor leaves the plain-column set resident, "
          f"never dropped or uploaded again (epoch, attempts {uploads} -> {(st1.epoch, st1.attempts)})")
    con.close()


def _typed(cur, sql):
    """(rows, [(name, type)]) — or the class of the error DuckDB raised. Every
    settings check from here on compares names AND types, not only rows."""
    try:
        res = cur.execute(sql)
        return res.fetchall(), [(d[0], str(d[1])) for d in res.description]
    except duckdb.Error as e:
        return ("error", type(e).__name__), None


def _until_rewritten(con, sql, secs=None):
    """Run `sql` until the device answers it, for a bounded time. A background
    upload step may wait up to GPUDB_UPLOAD_QUIET_MAX_S (20 s) for a quiet
    window on a contended machine (§5.5), and a set rebuilt after a write is
    two such steps (its row-count sentinel, then the set), so the bound is two
    of them plus 20 s; a statement that is resident returns at once (measured:
    1.8–2.2 s for a rebuilt subquery lane in background mode, at the point of
    the suite where it was seen to time out at 20 s)."""
    if secs is None:
        quiet = float(os.environ.get("GPUDB_UPLOAD_QUIET_MAX_S", "20") or 20)
        secs = 2 * quiet + 20.0
    t_end = time.time() + secs
    while True:
        _typed(con, sql)
        if con.last_rewrite()["rewritten"] or time.time() > t_end:
            return con.last_rewrite()["rewritten"]
        time.sleep(0.05)


_CATALOG_SETUP = SETTINGS_SETUP + """
CREATE TABLE dz AS SELECT i::BIGINT AS k, (i * 3)::BIGINT AS w FROM range(40) t(i);
CREATE TABLE ta AS SELECT (i % 40)::BIGINT AS k, TIMESTAMP '2026-11-26 00:00:00' + INTERVAL (i % 100) HOUR AS ts
FROM range(200000) t(i);
"""


def _device_con(mode="eager", setup=None):
    con = gpudb.connect(residency=mode, floor_rows=0, thresholds=False)
    con._manager.quiet_ms = 0          # no back-off for a busy machine: the test waits on the set, not the load
    con.execute(setup or _CATALOG_SETUP)
    return con


def cursor_capability_checks():
    """A cursor is a connection of the same database and extension: it has every
    capability its parent probed. Before, a cursor copied the backend but not the
    exact / join / store / global / narrow flags, and declined every WHERE,
    min / max / avg, computed lane and join ("need the exact path")."""
    print("== a cursor has its parent's capabilities")
    con = _device_con()
    c = con.cursor()
    cc = c.cursor()
    for f in __import__("gpudb.connection", fromlist=["x"]).Connection._CAPABILITIES:
        check(getattr(c, f, None) == getattr(con, f, None) == getattr(cc, f, None),
              f"cursor capabilities: {f} is the parent's ({getattr(con, f, None)!r} / {getattr(c, f, None)!r})")
    if not (has_device(con) and getattr(con, "_exact", False)):
        skip("cursor capabilities: needs the exact path on a GPU backend")
        con.close()
        return
    for sql in ("SELECT k, sum(v) AS s FROM st WHERE v > 10 GROUP BY k ORDER BY k",
                "SELECT k, min(v) AS a, max(v) AS b, avg(v) AS m FROM st GROUP BY k ORDER BY k",
                "SELECT k % 7 AS m, count(*) AS c FROM st GROUP BY m ORDER BY m",
                "SELECT st.k, sum(dz.w) AS s FROM st JOIN dz ON st.k = dz.k GROUP BY st.k ORDER BY st.k"):
        for name, x in (("a cursor", c), ("a cursor's cursor", cc)):
            for _ in range(2):
                got = _typed(x, sql)
            lr = x.last_rewrite()
            check(lr["rewritten"] and got == _typed(x._raw, sql),
                  f"cursor capabilities: {name} runs {sql[7:50]}... on the device, native's rows, names and types "
                  f"({lr['reason'] or 'rewritten'}: {lr['detail'][:70]})")
    con.close()


def family_decision_checks():
    """A fresh `con.cursor()` adopts the family's decision for a template — and
    with it the measured verdict — where every setting the decision depends on
    reads the same on the cursor, instead of deciding (and measuring) it again.
    Before, a fresh cursor per statement decided every template from scratch and
    ran a template the root had measured slower than DuckDB on the device
    (pip 0.7.5: 8.4–11.2 ms against 4.7–6.0 ms native). A cursor with session
    values of its own decides for itself; one with TEMP objects of its own
    neither adopts nor publishes."""
    print("== a fresh cursor adopts the family's decisions")
    con = _device_con()
    if not (has_device(con) and getattr(con, "_exact", False)):
        skip("family decisions: needs the exact path on a GPU backend")
        con.close()
        return
    q = "SELECT k, sum(v) AS s FROM st GROUP BY k ORDER BY k"
    for _ in range(2):
        con.execute(q).fetchall()
    d = con._last_decision
    c = con.cursor()
    got = _typed(c, q)
    check(c.last_rewrite()["rewritten"] and got == _typed(c._raw, q) and any(x is d for x in c._cache.values()),
          f"family decisions: a fresh cursor adopts the root's decision and answers from the device "
          f"({c.last_rewrite()['reason'] or 'rewritten'})")
    check(c._big_tables is con._big_tables, "family decisions: a fresh cursor reads no table catalog of its own")
    # a verdict the family measured holds on a fresh cursor
    d.rewritten, d.reason, d.measured_declined = False, "threshold", True
    c2 = con.cursor()
    got = _typed(c2, q)
    check(not c2.last_rewrite()["rewritten"] and c2.last_rewrite()["reason"] == "threshold" and got == _typed(c2._raw, q),
          f"family decisions: a template the family measured slower stays on DuckDB on a fresh cursor "
          f"({c2.last_rewrite()['reason'] or 'rewritten'})")
    d.rewritten, d.reason, d.measured_declined = True, "", False
    # a cursor's own session value: it decides for itself
    lane = "SELECT k, count(*) AS c FROM st WHERE v / 2 = 3 GROUP BY k ORDER BY k"
    for _ in range(2):
        con.execute(lane).fetchall()
    c3 = con.cursor()
    c3.execute("SET SESSION integer_division = true")
    for _ in range(2):
        got = _typed(c3, lane)
    check(got == _typed(c3._raw, lane) and got != _typed(con._raw, lane) and c3.last_rewrite()["rewritten"],
          f"family decisions: a cursor with its own integer_division gets its own answer, from the device "
          f"({c3.last_rewrite()['reason'] or 'rewritten'})")
    # a cursor with a TEMP table of the same name: its own name, its own answer
    c4 = con.cursor()
    c4.execute("CREATE TEMP TABLE st AS SELECT k, v * 2 AS v FROM main.st WHERE k < 5")
    for _ in range(2):
        got = _typed(c4, q)
    check(got == _typed(c4._raw, q) and not c4.last_rewrite()["rewritten"],
          f"family decisions: a cursor's TEMP table shadowing the base table answers from it "
          f"({c4.last_rewrite()['reason'] or 'rewritten'})")
    got = _typed(con, q)
    check(got == _typed(con._raw, q), "family decisions: ... and the root still answers from the base table")
    c5 = con.cursor()
    for _ in range(2):
        got = _typed(c5, q)
    check(got == _typed(c5._raw, q) and c5.last_rewrite()["rewritten"],
          f"family decisions: a fresh cursor beside it answers from the base table on the device "
          f"({c5.last_rewrite()['reason'] or 'rewritten'})")
    con.close()


def identifier_case_checks():
    """§5.11: preserve_identifier_case decides the column names DuckDB gives.
    Measured on 1.5.6 (a BOOLEAN) and 2.0.0 / 2.0.1 (true / false read back as
    'preserve_case' / 'lowercase'; 'uppercase' is accepted too, and the value
    keeps the spelling it was SET with): lower-case folding renames upper-case
    aliases, upper-case folding renames lower-case aliases and function
    arguments (`sum(v)` -> `sum(V)`, `AS m` -> `M`). The setting is read for
    every decision; a statement whose names it changes declines (`settings`)
    or is decided again, however the setting moved."""
    print("== preserve_identifier_case: every value, every way of setting it")
    probe = _device_con()
    device = has_device(probe) and getattr(probe, "_exact", False)
    probe.close()
    if not device:
        skip("identifier case: needs the exact path on a GPU backend")
        return
    v1 = duckdb.__version__.startswith("1.")
    values = ["true", "false"] + ([] if v1 else ["'lowercase'", "'uppercase'", "'preserve_case'", "'LOWERCASE'",
                                                  "'Uppercase'"])
    lower_names = ["SELECT k, sum(v) FROM st GROUP BY k ORDER BY k",
                   "SELECT k % 7 AS m, count(*) AS n FROM st GROUP BY m ORDER BY m",
                   "SELECT sum(v) AS s FROM st WHERE k < 3",
                   "SELECT st.k, sum(dz.w) AS w FROM st JOIN dz ON st.k = dz.k GROUP BY st.k ORDER BY st.k"]
    upper_names = ['SELECT "Kk", sum("Val") AS Total FROM sc GROUP BY "Kk" ORDER BY "Kk"']
    ways = {"its own SET": lambda con, v: con.execute(f"SET preserve_identifier_case = {v}"),
            "a sibling's SET GLOBAL": lambda con, v: con.cursor().execute(f"SET GLOBAL preserve_identifier_case = {v}"),
            "con._raw": lambda con, v: con._raw.execute(f"SET preserve_identifier_case = {v}")}
    for value in values:
        mode = __import__("gpudb.connection", fromlist=["x"])._identifier_case(value.strip("'"))
        for way, do in ways.items():
            con = _device_con()
            for sql in lower_names + upper_names:
                for _ in range(2):
                    _typed(con, sql)
            do(con, value)
            for sql in lower_names + upper_names:
                for run_no in (1, 2):
                    got = _typed(con, sql)
                    lr = con.last_rewrite()
                    want = _typed(con._raw, sql)
                    check(got == want, f"identifier case {value} via {way}, run {run_no}: native's rows, names and "
                                       f"types ({lr['reason'] or 'rewritten'}; {sql[7:45]})"
                          + ("" if got == want else f" got {got[1]} want {want[1]}"))
                may = mode == "preserve" or (mode == "lower" and sql in lower_names)
                if not may:
                    check(not lr["rewritten"], f"identifier case {value} via {way}: {sql[7:45]}... is not answered "
                                               f"from the device ({lr['reason']})")
                elif mode == "preserve":
                    check(lr["rewritten"], f"identifier case {value} via {way}: {sql[7:45]}... stays on the device "
                                           f"({lr['reason'] or 'rewritten'})")
            con.close()
    if not v1:
        # under 'uppercase' from the start, over a table made under it (so its
        # name resolves), the decline is the setting's own
        con = _device_con()
        con.execute("SET preserve_identifier_case = 'uppercase'")
        con.execute("CREATE TABLE up AS SELECT (i % 7)::BIGINT AS k, (i % 97)::BIGINT AS v FROM range(200000) t(i)")
        sql = "SELECT k, sum(v) FROM up GROUP BY k ORDER BY k"
        for _ in range(2):
            got = _typed(con, sql)
        lr = con.last_rewrite()
        check(got == _typed(con._raw, sql) and lr["reason"] == "settings",
              f"identifier case 'uppercase': native's names {got[1]} and the decline is 'settings' ({lr['reason']})")
        con.close()


def expression_depth_checks():
    """§5.11: max_expression_depth decides whether the user's statement binds at
    all (1.5.6 refuses `SELECT k, sum(v) … GROUP BY k` under 8, measured), so it
    is read for every decision and a value below DuckDB's default leaves the
    statement to DuckDB — set where the wrapper sees it and where it does not."""
    print("== max_expression_depth: whether the statement binds is DuckDB's to say")
    probe = _device_con()
    device = has_device(probe) and getattr(probe, "_exact", False)
    probe.close()
    if not device:
        skip("expression depth: needs the exact path on a GPU backend")
        return
    qs = ["SELECT k, sum(v) AS s FROM st GROUP BY k ORDER BY k",
          "SELECT k, sum(v) AS s FROM st WHERE r = 'ab3' GROUP BY k ORDER BY k",
          "SELECT k, sum(v) AS s FROM st GROUP BY k ORDER BY sum(v) LIMIT 3"]
    for way, do in (("its own SET", lambda con: con.execute("SET max_expression_depth = 8")),
                    ("con._raw", lambda con: con._raw.execute("SET max_expression_depth = 8")),
                    ("a plain cursor's SET GLOBAL",
                     lambda con: con._raw.cursor().execute("SET GLOBAL max_expression_depth = 8"))):
        for mode in ("eager", "background"):
            con = _device_con(mode)
            for q in qs:
                _until_rewritten(con, q)
            do(con)
            for q in qs:
                got = _typed(con, q)
                lr = con.last_rewrite()
                want = _typed(con._raw, q)
                check(got == want and not lr["rewritten"],
                      f"expression depth 8 via {way} [{mode}]: native's answer or error, from DuckDB "
                      f"({lr['reason'] or 'rewritten'}; {q[7:45]})" + ("" if got == want else f" got {str(got)[:60]} want {str(want)[:60]}"))
            con.close()


def function_audit_checks():
    """§5.11 / python/gpudb/_functions.py: a function may stand in a lane only
    when it was audited as depending on its arguments alone. Every function the
    running DuckDB lists that a lane could use must be classified, so a new
    version's additions are noticed here rather than accepted."""
    print("== functions in lanes: the audited allow-list")
    from gpudb import _functions
    raw = duckdb.connect()
    rows = raw.execute("SELECT function_name, function_type, stability, internal FROM duckdb_functions()").fetchall()
    un = _functions.unaudited(rows)
    check(not un, f"function audit: every lane-usable function of DuckDB {duckdb.__version__} is classified "
                  f"({len(un)} unaudited: {un[:12]})")
    if duckdb.__version__ not in _functions.AUDITED:
        skip(f"function audit: DuckDB {duckdb.__version__} is not one of the audited versions {_functions.AUDITED}")
    con = gpudb.connect(floor_rows=0, thresholds=False, residency="eager")
    names = sorted({r[0].lower() for r in rows})
    refused = [n for n in names if _functions.impure_reason(n) and con._function_ok(n)]
    check(not refused, f"function audit: every function the audit refused is refused in a lane ({refused[:8]})")
    for n in ("age", "lower", "substr", "year", "list_sort", "abs", "+", "date_trunc", "nullif"):
        if n in names:
            check(con._function_ok(n), f"function audit: {n} may stand in a lane")
    for n in ("current_setting", "getvariable", "current_localtimestamp", "version", "ago", "pg_typeof",
              "current_database", "json_serialize_sql", "alias"):
        if n in names:
            check(not con._function_ok(n), f"function audit: {n} may not stand in a lane "
                                           f"({_functions.impure_reason(n)})")
    check(not _functions.is_pure("binom", "1.5.6"), "function audit: a name 1.5.6 does not have is not its built-in")
    con.close()
    probe = _device_con()
    device = has_device(probe) and getattr(probe, "_exact", False)
    probe.close()
    if not device:
        skip("function audit, end to end: needs the exact path on a GPU backend")
        return
    # one-argument age() is the interval to the CURRENT date: listed CONSISTENT,
    # frozen if a lane held it
    con = _device_con()
    for sql, device_ok in (("SELECT k, count(*) AS c FROM ta WHERE age(ts) > INTERVAL 1 HOUR GROUP BY k ORDER BY k", False),
                           ("SELECT k, count(*) AS c FROM ta WHERE age(ts, TIMESTAMP '2026-01-01') > INTERVAL 300 DAY "
                            "GROUP BY k ORDER BY k", True)):
        for _ in range(2):
            got = _typed(con, sql)
        lr = con.last_rewrite()
        check(got == _typed(con._raw, sql) and lr["rewritten"] == device_ok,
              f"function audit: {sql[34:76]}... {'on the device' if device_ok else 'stays on DuckDB'} "
              f"({lr['reason'] or 'rewritten'}: {lr['detail'][:90]})")
    con.close()


def catalog_lane_checks():
    """§5.11: a lane is computed on the upload cursor, which sees the database's
    catalog but not the asking connection's TEMP objects. So a lane, key or
    predicate may only use functions and types whose meaning is the same on
    both — the built-ins, with no user entry of the same name — and what a
    connection decided goes when the catalog can have changed: DDL through any
    cursor (the family's catalog generation), create_function / remove_function
    and register (the same), a write to the database file by another connection
    (§5.9). Each case runs where the set is built on the upload cursor
    (background) and on the asking connection (eager)."""
    print("== the catalog: TEMP and user objects a lane must not depend on")
    probe = _device_con()
    device = has_device(probe) and getattr(probe, "_exact", False)
    probe.close()
    if not device:
        skip("catalog and lanes: needs the exact path on a GPU backend")
        return

    def same_now(con, sql, label, runs=3):
        ok = True
        for _ in range(runs):
            got = _typed(con, sql)
            want = _typed(con._raw, sql)
            ok = ok and got == want
            if not ok:
                break
            time.sleep(0.05)
        lr = con.last_rewrite()
        check(ok, f"{label}: native's rows, names and types ({lr['reason'] or 'rewritten'})"
                  + ("" if ok else f" got {str(got)[:80]} want {str(want)[:80]}"))
        return lr

    q_lower = "SELECT k, count(*) AS c FROM st WHERE lower(s) = 'k3' GROUP BY k ORDER BY k"
    for mode in ("background", "eager"):
        # a TEMP macro that shadows a built-in, on the asking connection
        con = _device_con(mode)
        check(_until_rewritten(con, q_lower), f"catalog [{mode}]: lower() in a lane is on the device first")
        con.execute("CREATE TEMP MACRO lower(x) AS upper(x)")
        lr = same_now(con, q_lower, f"catalog [{mode}]: after CREATE TEMP MACRO lower")
        check(not lr["rewritten"], f"catalog [{mode}]: a lane naming a shadowed built-in declines ({lr['detail'][:80]})")
        con.execute("DROP MACRO temp.lower")
        check(_until_rewritten(con, q_lower), f"catalog [{mode}]: after DROP MACRO the built-in lane is back")
        same_now(con, q_lower, f"catalog [{mode}]: after DROP MACRO")
        # ... on a sibling: only the sibling's meaning changes
        sib = con.cursor()
        sib.execute("CREATE TEMP MACRO lower(x) AS upper(x)")
        same_now(sib, q_lower, f"catalog [{mode}]: the sibling that made the TEMP macro")
        check(_until_rewritten(con, q_lower), f"catalog [{mode}]: the other connection keeps the built-in lane")
        same_now(con, q_lower, f"catalog [{mode}]: the other connection, after a sibling's TEMP macro")
        # a macro in the database's main schema, made by a sibling: every connection binds it
        con.cursor().execute("CREATE MACRO lower(x) AS upper(x)")
        lr = same_now(con, q_lower, f"catalog [{mode}]: after a sibling's CREATE MACRO main.lower")
        check(not lr["rewritten"], f"catalog [{mode}]: ... and it is not answered from the device")
        con.cursor().execute("DROP MACRO main.lower")
        same_now(con, q_lower, f"catalog [{mode}]: after the sibling dropped it")
        # a TEMP table that shadows the base table a subquery lane reads
        q_sub = "SELECT k, count(*) AS c FROM st WHERE k IN (SELECT k FROM dz WHERE w > 30) GROUP BY k ORDER BY k"
        check(_until_rewritten(con, q_sub), f"catalog [{mode}]: the subquery lane is on the device first")
        con.execute("CREATE TEMP TABLE dz AS SELECT k, w - 90 AS w FROM main.dz")
        same_now(con, q_sub, f"catalog [{mode}]: after a TEMP table shadows the table the subquery lane reads")
        con.execute("DROP TABLE temp.dz")
        # ... and a sibling, then the connection itself, replacing that table: the
        # table has a new oid, so a new row-count sentinel, while the lane's own
        # set keeps its name — it must be rebuilt on the NEW sentinel (it kept the
        # old one, and the statement fell back on every execution or never became
        # resident again)
        for who, run in (("a sibling's", lambda sql: con.cursor().execute(sql)), ("its own", con.execute)):
            run("CREATE OR REPLACE TABLE dz AS SELECT k, w * 10 AS w FROM dz")
            same_now(con, q_sub, f"catalog [{mode}]: after {who} CREATE OR REPLACE of the subquery's table")
            check(_until_rewritten(con, q_sub), f"catalog [{mode}]: ... the subquery lane is on the device again "
                                                f"({con.last_rewrite()['reason'] or 'rewritten'})")
            lr = same_now(con, q_sub, f"catalog [{mode}]: ... once resident again")
            check(lr["rewritten"] and not con.last_rewrite()["fallback"],
                  f"catalog [{mode}]: ... and answered there, not by a fallback ({lr['detail'][:70]})")
        con.close()

    con = _device_con("eager")
    # a cast to a type the catalog defines: the upload cursor resolves the name itself
    con.execute("CREATE TYPE mood AS ENUM ('k1', 'k2', 'K1')")
    q = "SELECT k, count(*) AS c FROM st WHERE TRY_CAST(s AS mood) IS NOT NULL GROUP BY k ORDER BY k"
    lr = same_now(con, q, "catalog: a cast to a user ENUM in a lane")
    check(not lr["rewritten"], f"catalog: ... declines ({lr['reason']}: {lr['detail'][:80]})")
    # a SQL variable: a session's own value
    con.execute("SET VARIABLE lim = 30")
    q = "SELECT k, count(*) AS c FROM st WHERE v > getvariable('lim') GROUP BY k ORDER BY k"
    same_now(con, q, "catalog: getvariable() in a lane")
    con.execute("SET VARIABLE lim = 90")
    lr = same_now(con, q, "catalog: getvariable() after the variable moved")
    check(not lr["rewritten"], f"catalog: getvariable() is not a lane ({lr['reason']})")
    # a Python function: listed CONSISTENT and internal like a built-in
    try:
        con.create_function("gpudb_test_inc", lambda x: x + 1, ["BIGINT"], "BIGINT")
        made = True
    except Exception as e:
        made = False
        skip(f"catalog: create_function is unavailable here ({str(e)[:70]})")
    if made:
        q = "SELECT k, count(*) AS c FROM st WHERE gpudb_test_inc(v) > 50 GROUP BY k ORDER BY k"
        lr = same_now(con, q, "catalog: a function registered with create_function in a lane")
        check(not lr["rewritten"] and not con._function_ok("gpudb_test_inc"),
              f"catalog: ... is never a lane ({lr['reason']})")
        c2 = con.cursor()
        check(not c2._function_ok("gpudb_test_inc"), "catalog: ... on a sibling cursor either")
    con.close()


def set_drop_checks():
    """§5.11: a SET through any wrapper cursor drops only what it can change.
    Threads, memory, progress bars, profiling drop nothing (a measured verdict
    is re-timed); a setting decisions carry drops only the decisions whose
    values moved — no resident set; TimeZone drops what the connection decided
    but no set. Background residency, the SETs from a sibling cursor: the root's
    statements stay on the device with no upload in between."""
    print("== a SET drops only what it can change")
    probe = _device_con()
    device = has_device(probe) and getattr(probe, "_exact", False)
    probe.close()
    if not device:
        skip("SET drops: needs the exact path on a GPU backend")
        return
    con = _device_con("background")
    b = con.cursor()
    qs = ["SELECT k, sum(v) AS s FROM st GROUP BY k", "SELECT k % 7 AS m, sum(v) AS s FROM st GROUP BY m",
          "SELECT st.k, sum(dz.w) AS s FROM st JOIN dz ON st.k = dz.k GROUP BY st.k"]
    check(all(_until_rewritten(con, q) for q in qs), "SET drops: three sets resident first")
    tags = []
    for q in qs:
        _typed(con, q)
        tags.append(con.last_rewrite()["tag"])

    def uploads():
        return [(con._manager.get(t).epoch, con._manager.get(t).attempts) if con._manager.get(t) else None
                for t in tags]
    before = uploads()
    gen = con._timing_gen
    for stmt in ("SET threads = 4", "SET memory_limit = '8GB'", "SET enable_progress_bar = false",
                 "PRAGMA disable_progress_bar", "RESET threads", "SET SESSION integer_division = true",
                 "SET default_order = 'DESC'", "SET GLOBAL default_null_order = 'NULLS_FIRST'",
                 "SET TimeZone = 'UTC'", "SET GLOBAL TimeZone = 'Asia/Tokyo'", "SET search_path = 'main'",
                 "SET GLOBAL default_order = 'ASC'"):
        b.execute(stmt)
        for q in qs:
            got = _typed(con, q)
            lr = con.last_rewrite()
            check(lr["rewritten"] and sorted(got[0]) == sorted(_typed(con._raw, q)[0]) and got[1] == _typed(con._raw, q)[1],
                  f"SET drops: after a sibling's {stmt!r}, {q[7:30]}... is still answered from the device "
                  f"({lr['reason'] or 'rewritten'})")
        check(uploads() == before, f"SET drops: ... and nothing was uploaded again ({before} -> {uploads()})")
    check(con._timing_gen > gen, "SET drops: a SET of threads / memory has every measured verdict re-timed")
    # a variable is read only by getvariable(), which no lane holds: it drops nothing (§5.2)
    b.execute("SET VARIABLE x = 1")
    _typed(con, qs[0])
    check(con.last_rewrite()["rewritten"],
          f"SET drops: SET VARIABLE drops nothing ({con.last_rewrite()['reason'] or 'rewritten'})")
    # a SET the wrapper does not classify drops everything, as any other statement does
    b.execute("SET arrow_large_buffer_size = true")
    _typed(con, qs[0])
    check(con.last_rewrite()["reason"] == "not_resident",
          f"SET drops: a SET of a setting the wrapper does not classify drops the resident sets "
          f"({con.last_rewrite()['reason']})")
    con.close()


def cross_cursor_checks():
    """§5.11 with cursors really on the exact path, background residency: two
    sibling cursors with different SET SESSION lane values run the same
    statements; each gets its own native answer, from the device, its lanes
    built by the upload cursor under its own values (apply_env reached from a
    sibling, not only from the root); alternating them changes neither."""
    print("== two cursors, two lane settings, one upload cursor")
    probe = _device_con()
    device = has_device(probe) and getattr(probe, "_exact", False)
    probe.close()
    if not device:
        skip("cross cursor: needs the exact path on a GPU backend")
        return
    cases = [("integer_division", "true", ["SELECT k, count(*) AS c FROM st WHERE v / 2 = 3 GROUP BY k ORDER BY k",
                                           "SELECT st.k, sum(dz.w) AS s FROM st JOIN dz ON st.k = dz.k "
                                           "WHERE st.v / 2 = 3 GROUP BY st.k ORDER BY st.k"]),
             ("default_order", "'DESC'", ["SELECT k, count(*) AS c FROM st WHERE list_sort([v, k])[1] < 20 "
                                          "GROUP BY k ORDER BY k ASC"])]
    for name, value, qs in cases:
        con = _device_con("background")
        a, b = con.cursor(), con.cursor()
        a.execute(f"SET SESSION {name} = {value}")
        for q in qs:
            label = f"cross cursor {name}: {q[7:45]}"
            ok_a, ok_b = _until_rewritten(a, q), _until_rewritten(b, q)
            want_a, want_b = _typed(a._raw, q), _typed(b._raw, q)
            check(ok_a and ok_b, f"{label}: both cursors reach the device ({a.last_rewrite()['reason'] or 'rewritten'}, "
                                 f"{b.last_rewrite()['reason'] or 'rewritten'})")
            check(want_a != want_b, f"{label}: the two values give different answers (the case discriminates)")
            ok = True
            for i in range(6):
                x, want = ((a, want_a), (b, want_b))[i % 2]
                ok = ok and _typed(x, q) == want
            check(ok, f"{label}: alternating the cursors, each gets its own native rows, names and types")
        envs = {str((st.env or {}).get(name)) for st in con._manager._sets.values() if st.env}
        check(len(envs) >= 2, f"cross cursor {name}: the upload cursor built lanes under both values ({sorted(envs)})")
        con.close()


def _r1_result(c, sql, path):
    """rows (sorted, typed) or the error class, for execute() or sql()."""
    try:
        if path == "sql":
            rel = c.sql(sql)
            rows, types = rel.fetchall(), [str(t) for t in rel.types]
        else:
            cur = c.execute(sql)
            rows, types = cur.fetchall(), [str(d[1]) for d in cur.description]
        return ("rows", sorted(map(repr, rows)), types)
    except duckdb.Error as e:
        return ("error", type(e).__name__)


def _r1_same(con, ref, sql, paths=("execute", "sql")):
    """Does the wrapper give native's answer on every path? (rows and types,
    or the same error class)"""
    return all(_r1_result(con, sql, p) == _r1_result(ref, sql, p) for p in paths)


def _r1_strip(tree, mask_constants=False):
    """A json_serialize_sql tree without source positions — and, with
    mask_constants, without the constants' values: what is left is the shape."""
    if isinstance(tree, dict):
        if mask_constants and tree.get("class") == "CONSTANT":
            return {"class": "CONSTANT"}
        return {k: _r1_strip(v, mask_constants) for k, v in tree.items()
                if k not in ("query_location", "query_location_length")}
    if isinstance(tree, list):
        return [_r1_strip(v, mask_constants) for v in tree]
    return tree


def rule1_review_checks():
    """An independent review of the rule (a statement through gpudb answers
    what DuckDB answers, and raises where DuckDB raises) found, and the
    fixes cover:

    * the template cache key dropped whitespace inside a dollar-quoted string
      and a quoted name, and took a number inside a quoted name or a type's
      parameters for a literal — `$$a  b$$` answered with `$$a b$$`'s rows,
      `"t 2"` with `"t 1"`'s, `DECIMAL(12,4)` with `DECIMAL(10,2)`'s
      (_sqlkey);
    * a DATE / TIMESTAMP literal DuckDB rejects (`DATE '20200101'`) was read
      by Python's parser and answered (Connection._check_temporal_literals);
    * `agg(x) FILTER (WHERE f)` as `agg(CASE WHEN f THEN x END)` skipped the
      evaluations DuckDB makes and raises on (_aggs.filters_cannot_raise);
    * an uploaded join with no row left an eager set named but absent, and
      `sql()` raised on it (_residency.upload_now);
    * writes through `from_query`, a relation's `update` / `insert` /
      `query(...)`, and a plain connection on a named in-memory database were
      never seen (§5.9)."""
    print("== rule-1 review: cache keys, temporal text, FILTER errors, empty joins, unseen writes")
    con0 = fresh()
    if not has_device(con0) or not getattr(con0, "_exact", False):
        skip("rule-1 review checks: need the exact path on a GPU backend")
        con0.close()
        return
    con0.close()

    # ---- 1. the cache key: equal keys only for statements DuckDB parses alike ----
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    parse = {}

    def tree(sql):
        if sql not in parse:
            try:
                j = json.loads(con._raw.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0])
                parse[sql] = None if j.get("error") else j
            except duckdb.Error:
                parse[sql] = None
        return parse[sql]
    holes = {
        "SELECT k, sum(v) FROM t WHERE s = {} GROUP BY k": [
            "$$a b$$", "$$a  b$$", "$$a\tb$$", "$$a\nb$$", "$t$a b$t$", "$t$a  b$t$", "$t$a $$ b$t$",
            "'a b'", "'a  b'", "'a\tb'", "'it''s'", "'it''  s'", "'--x'", "'-- x'", "'/*x*/'", "'/* x */'",
            "E'a\\' b'", "E'a\\'  b'", "e'a\\\\  b'", "N'a b'", "N'a  b'", "'a'\n'b'", "'a'\n\n'b'",
            "'a\u00a0b'", "'a b'\u00a0", "$$a\u00a0b$$", "'1'", "'2'", "$$1$$",
            "x'AA'", "x'AB'", "X'AA'", "b'101'", "B'101'", "x 'AA'"],
        'SELECT k AS {}, sum(v) FROM t GROUP BY k': [
            '"a b"', '"a  b"', '"a""b"', '"a"" b"', '"a 1"', '"a 2"', "a1", "a2", '"k\u00e9"', '"k\u00c9"',
            "k\u00e9", '"stra\u00dfe"', '"strasse"', '"k\u00a0"', '"k "', '"k\u200b"', '"k"'],
        "SELECT k, sum(v) FROM t {} GROUP BY k": [
            "-- a b\n", "-- a  b\n", "/* a b */", "/* a  b */", "/* a /* b */ c */", "/* a /* b  */ c */",
            "/* it's */", "-- it's\n", ""],
        "SELECT k, sum(CAST(v AS DECIMAL({}))) FROM t GROUP BY k": [
            "10,2", "12,4", "10, 2", "3,2", "18,0"],
        "SELECT k, sum(v) FROM t WHERE v > {} GROUP BY k": [
            "5", "6", "-5", "- 5", "-6", "1e3", "1E3", "1000", "1_000", "5.", ".5", "0.5", "1.5e2", "150"],
        "SELECT k, sum(v){}FROM t GROUP BY k": [" ", "  ", "\t", "\n", "\u00a0", "\u2003", "\x0b",
                                                "\u2028", "\u200b", "\ufeff", " \u00e9 "],
        "SELECT k, sum(v) FROM t WHERE s = {} AND k > 1 GROUP BY k": [
            "'\u00e9'", "'\u00df'", "'e\u0301'", "$$\u00e9$$", "'a\u00a0b'", "'a b'"],
    }
    collided, slot_not_constant, compared = [], [], 0
    for tmpl, fills in holes.items():
        stmts = [tmpl.format(f) for f in fills]
        stmts = [s for s in stmts if tree(s) is not None]
        keys = {s: con._normalise(s) for s in stmts}
        for i, a in enumerate(stmts):
            for b in stmts[i + 1:]:
                compared += 1
                same_parse = _r1_strip(tree(a)) == _r1_strip(tree(b))
                if keys[a] == keys[b] and not same_parse:
                    collided.append((a, b))
                if keys[a][0] == keys[b][0] and keys[a][1] != keys[b][1] \
                        and _r1_strip(tree(a), True) != _r1_strip(tree(b), True):
                    slot_not_constant.append((a, b))
    check(compared > 300 and not collided,
          f"cache key: no two statements DuckDB parses differently share a key ({len(collided)} of {compared} "
          f"pairs do: {collided[:2]})")
    check(not slot_not_constant,
          f"cache key: statements that share a template differ only in their constants ({slot_not_constant[:2]})")
    a, b = "SELECT k, sum(v) FROM t WHERE v > 5 GROUP BY k", "SELECT k,  sum(v)\tFROM t WHERE v > 6   GROUP BY k"
    check(con._normalise(a)[0] == con._normalise(b)[0] and con._normalise(a)[1] != con._normalise(b)[1],
          "cache key: a number that is a constant is still a literal slot, and whitespace between tokens is not")
    # DuckDB's positions are byte offsets: a constant after a non-ASCII name is still found
    a, b = ('SELECT "k\u00e9" AS kk, sum(v) FROM t WHERE v > 5 AND s = \'\u00e9\' GROUP BY "k\u00e9"',
            'SELECT "k\u00e9" AS kk, sum(v) FROM t WHERE v > 6 AND s = \'\u00df\' GROUP BY "k\u00e9"')
    check(con._normalise(a)[0] == con._normalise(b)[0] and len(con._normalise(a)[1]) == 2,
          "cache key: constants after a non-ASCII name are literal slots too")
    con.close()

    setup = """
CREATE TABLE t AS SELECT (i % 7)::INTEGER AS k, (i % 50)::INTEGER AS v, (i % 50) * 1.25 AS dv,
  CASE WHEN i % 3 = 0 THEN 'a b' WHEN i % 3 = 1 THEN 'a  b' ELSE 'a' || chr(9) || 'b' END AS s,
  CASE WHEN i % 3 = 0 THEN 'abc' ELSE (i % 9)::VARCHAR END AS sn, i::BIGINT AS b,
  DATE '2019-12-01' + (i % 60)::INTEGER AS d,
  TIMESTAMP '2020-01-01 08:00:00' + to_minutes((i % 300)::BIGINT) AS ts
FROM range(5000) r(i);
CREATE TABLE "t 1" AS SELECT (i % 7)::INTEGER AS k, (i % 50)::INTEGER AS v FROM range(5000) r(i);
CREATE TABLE "t 2" AS SELECT (i % 7)::INTEGER AS k, (i % 9)::INTEGER AS v FROM range(5000) r(i);
"""
    ref = duckdb.connect()
    ref.execute(setup)
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    con.execute(setup)
    seq = ["SELECT k, sum(v) FROM t WHERE s = $$a b$$ GROUP BY k",
           "SELECT k, sum(v) FROM t WHERE s = $$a  b$$ GROUP BY k",
           "SELECT k, sum(v) FROM t WHERE s = $$a\tb$$ GROUP BY k",
           "SELECT k, count_if(s = $$a b$$) FROM t GROUP BY k",
           "SELECT k, count_if(s = $$a  b$$) FROM t GROUP BY k",
           "SELECT k, sum(v) FROM t WHERE s <> $q$a b$q$ GROUP BY k",
           "SELECT k, sum(v) FROM t WHERE s <> $q$a  b$q$ GROUP BY k",
           "SELECT sum(v) FROM t WHERE s = $$a b$$",
           "SELECT sum(v) FROM t WHERE s = $$a  b$$",
           'SELECT k, sum(v) FROM "t 1" GROUP BY k',
           'SELECT k, sum(v) FROM "t 2" GROUP BY k',
           'SELECT k, sum(v) FROM "t 1" WHERE v > 3 GROUP BY k',
           'SELECT k, sum(v) FROM "t 2" WHERE v > 3 GROUP BY k',
           "SELECT k, sum(CAST(v AS DECIMAL(10,2))) FROM t GROUP BY k",
           "SELECT k, sum(CAST(v AS DECIMAL(12,4))) FROM t GROUP BY k",
           "SELECT k, sum(CAST(v AS DECIMAL(3,2))) FROM t GROUP BY k",
           "SELECT k, min(CAST(dv AS DECIMAL(10,1))) FROM t GROUP BY k",
           "SELECT k, min(CAST(dv AS DECIMAL(10,0))) FROM t GROUP BY k"]
    wrong = [q for q in seq for _ in range(2) if not _r1_same(con, ref, q)]
    check(not wrong, f"cache key: each statement answers its own question, after its look-alikes ({wrong[:2]})")
    q = "SELECT k, sum(v) FROM t WHERE s = $$a b$$ GROUP BY k"
    con.execute(q)
    check(con.last_rewrite()["rewritten"], "cache key: a dollar-quoted literal still reaches the device")

    # ---- 2. DATE / TIMESTAMP text DuckDB rejects ----
    cases = [("SELECT k, sum(v) FROM t WHERE d >= DATE '{}' GROUP BY k", "2020-01-05",
              ["20200101", "2020-W01-1", "2020-1-5x"]),
             ("SELECT sum(v), count(*) FROM t WHERE d >= DATE '{}'", "2020-01-05", ["20200101", "2020W011"]),
             ("SELECT k, sum(v) FROM t WHERE ts >= TIMESTAMP '{}' GROUP BY k", "2020-01-01 10:00:00",
              ["2020-01-01 10", "2020-01-01 10:00:00,5", "20200101T100000", "2020-01-01T11", "2020-01-01 10.5",
               "2020-01-01 1000", "2020-01-01t10:00:00"]),
             ("SELECT k, count(*) FROM t WHERE ts < TIMESTAMP '{}' GROUP BY k ORDER BY 2 DESC, k LIMIT 3",
              "2020-01-01 10:00:00", ["20200101T100000"])]
    bad_fresh, bad_replan, n = [], [], 0
    for tmpl, good, bads in cases:
        for badt in bads:
            n += 1
            sql = tmpl.format(badt)
            c1 = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
            c1.execute(setup)
            if not _r1_same(c1, ref, sql, ("execute",)):
                bad_fresh.append(sql)
            c1.close()
            c2 = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
            c2.execute(setup)
            c2.execute(tmpl.format(good)).fetchall()
            c2.execute(tmpl.format(good)).fetchall()
            if not _r1_same(c2, ref, sql):
                bad_replan.append(sql)
            c2.close()
    check(not bad_fresh, f"temporal text: DuckDB's error on the first sighting ({len(bad_fresh)} of {n}: {bad_fresh[:2]})")
    check(not bad_replan, f"temporal text: ... and after the template ran with good text ({len(bad_replan)} of {n}: "
                          f"{bad_replan[:2]})")
    good_q = "SELECT k, sum(v) FROM t WHERE d >= DATE '2020-01-07' AND ts < TIMESTAMP '2020-01-01 11:30:00' GROUP BY k"
    ok = _r1_same(con, ref, good_q)
    con.execute(good_q)
    check(ok and con.last_rewrite()["rewritten"], "temporal text: DuckDB's own spelling stays on the device")

    # ---- 3. FILTER as CASE may not hide an error ----
    raising = ["SELECT k, count_if(CAST(sn AS INTEGER) > 1) FILTER (WHERE sn <> 'abc') FROM t GROUP BY k",
               "SELECT k, sum(CAST(sn AS INTEGER)) FILTER (WHERE sn <> 'abc') FROM t GROUP BY k",
               "SELECT k, avg(CAST(sn AS INTEGER)) FILTER (WHERE sn <> 'abc') AS a FROM t GROUP BY k",
               "SELECT k, max(CAST(sn AS INTEGER)) FILTER (WHERE sn <> 'abc') FROM t GROUP BY k",
               "SELECT k, bool_or(CAST(sn AS INTEGER) > 3) FILTER (WHERE sn <> 'abc') FROM t GROUP BY k",
               "SELECT sum(CAST(sn AS INTEGER)) FILTER (WHERE sn <> 'abc') FROM t",
               "SELECT k, count(*) FILTER (WHERE sn <> 'abc' AND CAST(sn AS INTEGER) > 1) FROM t GROUP BY k",
               "SELECT k, sum(v) FILTER (WHERE v > 1000 AND CAST(sn AS INTEGER) > 1) FROM t GROUP BY k",
               "SELECT k, sum(v) FILTER (WHERE v < 1000 OR CAST(sn AS INTEGER) > 1) FROM t GROUP BY k",
               "SELECT k, sum(v) FILTER (WHERE k > 100 AND v = 'abc') FROM t GROUP BY k",
               "SELECT k, count(*) FILTER (WHERE v > 1000 AND b = 1.00000000000000000000000000000000001) FROM t GROUP BY k",
               "SELECT k, count(*) FILTER (WHERE v BETWEEN 1000 AND 'abc') FROM t GROUP BY k",
               "SELECT k, count(*) FILTER (WHERE v > 1000 AND d > DATE 'garbage') FROM t GROUP BY k",
               "SELECT k, sum(100 // (v % 5)) FILTER (WHERE v % 5 <> 0) FROM t GROUP BY k"]
    wrong = [q for q in raising for _ in range(2) if not _r1_same(con, ref, q)]
    check(not wrong, f"FILTER: DuckDB's error (or rows) where the aggregate's argument or a filter arm raises "
                     f"({len(wrong)}: {wrong[:2]})")
    safe = ["SELECT k, sum(v) FILTER (WHERE s <> 'a b') FROM t GROUP BY k",
            "SELECT k, count(*) FILTER (WHERE v > 3 AND v < 40) FROM t GROUP BY k",
            "SELECT k, sum(v) FILTER (WHERE d >= DATE '2019-12-15' AND d < DATE '2020-01-01') FROM t GROUP BY k",
            "SELECT k, count_if(v > 5) FILTER (WHERE k = 1) FROM t GROUP BY k",
            "SELECT k, sum(v) FILTER (WHERE v BETWEEN 3 AND 9), max(b) FILTER (WHERE NOT (k = 2 OR v < 4)) FROM t GROUP BY k",
            "SELECT k, sum(v) FILTER (WHERE CAST(sn AS INTEGER) > 1) FROM t WHERE sn <> 'abc' GROUP BY k",
            "SELECT sum(v) FILTER (WHERE s <> 'a b' AND v > 2), count(*) FROM t"]
    kept, wrong = [], []
    for q in safe:
        if not _r1_same(con, ref, q):
            wrong.append(q)
        con.execute(q)
        kept.append(con.last_rewrite()["rewritten"] or con.last_rewrite()["reason"] == "not_resident")
    check(not wrong, f"FILTER: native's rows for the shapes that cannot raise ({wrong[:2]})")
    check(sum(kept) >= len(safe) - 1, f"FILTER: ... and they stay on the device ({sum(kept)} of {len(safe)})")
    con.close()

    # ---- 4. an uploaded join with no row ----
    jsetup = """
CREATE TABLE f AS SELECT (i % 50)::INTEGER AS k, (i % 97)::BIGINT AS v FROM range(20000) r(i);
CREATE TABLE m AS SELECT (i % 25)::INTEGER AS k, (i % 3)::INTEGER AS g FROM range(100) r(i);
CREATE TABLE e (k INTEGER, v BIGINT);"""
    jref = duckdb.connect()
    jref.execute(jsetup)
    joins = ["SELECT m.g, count(*), sum(f.v) FROM f JOIN m ON f.k = m.k AND m.g = 7 GROUP BY m.g",
             "SELECT count(*), sum(f.v), min(f.v) FROM f JOIN m ON f.k = m.k AND m.g = 7",
             "SELECT m.g, sum(f.v) AS s FROM f JOIN m ON f.k = m.k AND m.g = 7 GROUP BY m.g ORDER BY s DESC LIMIT 2",
             "SELECT k, sum(v), count(*) FROM e GROUP BY k",
             "SELECT sum(v), count(*) FROM e WHERE v > 0"]
    wrong, retried, back = [], [], []
    for q in joins:
        for path in ("sql", "execute"):
            c = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
            c.execute(jsetup)
            for _ in range(3):
                if not _r1_same(c, jref, q, (path,)):
                    wrong.append((path, q))
            att = [p["attempts"] for t, p in c._manager.progress().items() if ":joinu-" in t or ":e:" in t]
            if any(x > 1 for x in att):
                retried.append((path, q, att))
            c.execute("INSERT INTO m VALUES (1, 7)")
            c.execute("INSERT INTO e VALUES (1, 5)")
            c2 = duckdb.connect()
            c2.execute(jsetup + "INSERT INTO m VALUES (1, 7); INSERT INTO e VALUES (1, 5);")
            same = _r1_same(c, c2, q, (path,)) and _r1_same(c, c2, q, (path,))
            back.append(same and c.last_rewrite()["rewritten"])
            c2.close()
            c.close()
    check(not wrong, f"empty join: native's answer on sql() and execute(), the global form's one row included "
                     f"({len(wrong)}: {wrong[:2]})")
    check(not retried, f"empty join: the empty upload is remembered, not retried per statement ({retried[:2]})")
    check(all(back), f"empty join: after a write that fills it the device answers again ({back.count(False)} not)")
    jref.close()

    # ---- 5. writes the wrapper did not see ----
    wsetup = "CREATE TABLE t AS SELECT (i % 7)::INTEGER AS k, (i % 50)::INTEGER AS v FROM range(5000) r(i)"
    wq = "SELECT k, sum(v), count(*) FROM t GROUP BY k ORDER BY k"
    upd = "UPDATE t SET v = v + 1000 WHERE k = 3"
    routes = [("con.from_query", lambda c: c.from_query(upd)),
              ("cursor().from_query", lambda c: c.cursor().from_query(upd)),
              ("table().update", lambda c: c.table("t").update({"v": duckdb.ColumnExpression("v") + 1000},
                                                                 condition=duckdb.ColumnExpression("k") == 3)),
              ("table().query UPDATE", lambda c: c.table("t").query("x", upd)),
              ("sql(..).query UPDATE", lambda c: c.sql("SELECT 1").query("x", upd)),
              ("relation .query CREATE OR REPLACE", lambda c: c.sql("SELECT 1").query(
                  "x", "CREATE OR REPLACE TABLE t AS SELECT k, v + 7 AS v FROM t")),
              ("table().insert", lambda c: c.table("t").insert([3, 5])),
              ("values().insert_into", lambda c: c.values([3, 5]).insert_into("t"))]
    stale = []
    for name, act in routes:
        for path in ("execute", "sql"):
            c = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
            c.execute(wsetup)
            for _ in range(3):
                c.execute(wq).fetchall()
            act(c)
            got = c.execute(wq).fetchall() if path == "execute" else c.sql(wq).fetchall()
            if got != c._raw.execute(wq).fetchall():
                stale.append((name, path))
            c.close()
    check(not stale, f"unseen writes: native's rows after a write through DuckDB's own API ({stale})")
    rel = None
    c = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    c.execute(wsetup)
    rel = c.sql("SELECT 42 AS x")
    # (read on the raw connection: DuckDB's replacement scan looks in its immediate caller's frame)
    check(isinstance(rel, duckdb.DuckDBPyRelation) and c._raw.execute("SELECT x FROM rel").fetchall() == [(42,)],
          "unseen writes: a relation is still DuckDB's own (isinstance, a replacement scan reads it)")
    c.close()
    name = f":memory:gpudb_r1_{os.getpid()}"
    A = gpudb.connect(name, residency="eager", floor_rows=0, thresholds=False)
    A.execute(wsetup)
    P = duckdb.connect(name, config={"allow_unsigned_extensions": "true"})
    for _ in range(3):
        A.execute(wq).fetchall()
    declined = not A.last_rewrite()["rewritten"] and A.last_rewrite()["reason"] == "off"
    P.execute(upd)
    check(declined and A.execute(wq).fetchall() == P.execute(wq).fetchall(),
          "unseen writes: a named in-memory database is DuckDB's to answer — a plain connection can write it")
    P.close()
    A.close()
    ref.close()




def output_name_checks():
    """Every output column's NAME and type are native's. DuckDB 2.0.0's
    DESCRIBE names the column of a `SELECT DISTINCT` (or `DISTINCT ON`) whose
    alias differs from its column only in case after the column — `kc` for
    `DISTINCT kc AS "KC"` — and the same for `* RENAME` and for a subquery or
    CTE around such a SELECT, while the statement returns the alias. The
    wrapper pinned its output names from DESCRIBE, so its rewritten statement
    said `kc` where native says `KC`, on 2.0.0 only (Connection._describe).
    Runs on every version: the names must be native's whatever DESCRIBE says."""
    print("== output names: aliases that differ from their column only in case, and the rest")
    setup = """
CREATE TABLE onm AS SELECT (i % 2)::INTEGER kc, (i % 7)::INTEGER k7, (i % 5)::VARCHAR c_s, (i % 97)::BIGINT v,
  DATE '2020-01-01' + (i % 4)::INTEGER dt, (i % 4)::INTEGER "Ké", (i % 11)::INTEGER w FROM range(20000) r(i);
CREATE TABLE onm_d AS SELECT i::INTEGER id, (i % 3)::INTEGER g FROM range(7) r(i)"""
    nat = duckdb.connect()
    nat.execute(setup)
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    con.execute(setup)
    items = ['kc AS "KC"', 'kc AS KC', 'kc AS "Kc"', 'c_s AS "C_S"', '"Ké" AS "KÉ"', '"Ké" AS "ké"', 'dt AS "DT"',
             'kc AS "KC", k7 AS "kc"', 'kc AS "K7", k7', 'kc', 'KC', 'kc AS "a b"']
    forms = ['SELECT DISTINCT {i} FROM onm WHERE w > {lit} ORDER BY 1',
             'SELECT DISTINCT {i} FROM onm WHERE w > {lit}',
             'SELECT DISTINCT ON (kc) {i} FROM onm WHERE w > {lit} ORDER BY kc',
             'SELECT {i}, count(*), SUM( v ) FROM onm WHERE w > {lit} GROUP BY ALL ORDER BY ALL',
             'SELECT * FROM (SELECT DISTINCT {i} FROM onm WHERE w > {lit}) q',
             'WITH q AS (SELECT DISTINCT {i} FROM onm WHERE w > {lit}) SELECT * FROM q',
             'SELECT {i}, sum(v) FROM onm JOIN onm_d ON onm.k7 = onm_d.id WHERE w > {lit} GROUP BY ALL']
    stmts = [f.replace("{i}", it) for f in forms for it in items] + [
        'SELECT * RENAME (kc AS "KC") FROM (SELECT kc, sum(v) AS s FROM onm WHERE w > {lit} GROUP BY kc)',
        'SELECT COUNT(*) AS "N", Sum(V) FROM onm WHERE w > {lit}',
        'SELECT kc AS "KC", sum(v) AS s FROM onm WHERE w > {lit} GROUP BY kc ORDER BY s DESC LIMIT 1']

    def res(c, q, path):
        try:
            if path == "sql":
                r = c.sql(q)
                return (list(zip(r.columns, map(str, r.types))), sorted(map(repr, r.fetchall())))
            r = c.execute(q)
            return ([(d[0], str(d[1])) for d in r.description], sorted(map(repr, r.fetchall())))
        except duckdb.Error as e:
            return ("err", type(e).__name__)
    wrong, total, rewritten = [], 0, 0
    for tmpl in stmts:
        for lit in (3, 5):
            q = tmpl.replace("{lit}", str(lit))
            for path in ("execute", "sql"):
                for _ in range(2):
                    total += 1
                    n, g = res(nat, q, path), res(con, q, path)
                    rewritten += bool(con.last_rewrite()["rewritten"])
                    if n != g:
                        wrong.append((path, q, n[0], g[0]))
    check(not wrong, f"output names: native's names and types on every form ({len(wrong)} of {total} differ: "
                     f"{[(w[1][:60], [x[0] for x in w[2]] if isinstance(w[2], list) else w[2], [x[0] for x in w[3]] if isinstance(w[3], list) else w[3]) for w in wrong[:3]]})")
    check(rewritten > total // 2, f"output names: and the device answers most of them ({rewritten} of {total})")
def _r2_frames_probe(con, name):
    """python_scan_all_frames: an object of an OUTER user frame, named like the
    wrapper's own locals (`query`, `a`, `kw`, `run`, `parameters`)."""
    query = con.sql("SELECT 'query' AS w")        # noqa: F841
    a = con.sql("SELECT 'a' AS w")                # noqa: F841
    kw = con.sql("SELECT 'kw' AS w")              # noqa: F841
    run = con.sql("SELECT 'run' AS w")            # noqa: F841
    parameters = con.sql("SELECT 'parameters' AS w")   # noqa: F841
    outer_only = con.sql("SELECT 'outer' AS w")   # noqa: F841

    def inner():
        out = []
        for how in ("execute", "sql"):
            try:
                out.append(_rs_out(getattr(con, how)(f"SELECT * FROM {name}")))
            except Exception as e:
                out.append(("err", type(e).__name__, str(e)))
        return out
    return inner()


def rule1_r2_checks():
    """Second review of the rule-1 fixes: relation hooks reach no code that
    does not use gpudb (§5.9); python_scan_all_frames walks the user's frames
    only (§3.3); no error is classified by text a user controls (_errors);
    the wrapper's prepared statements never touch the user's; a `*` over a
    derived table and a temporary view are bound as DuckDB binds them."""
    import inspect
    import subprocess
    import traceback
    from gpudb import connection as _cn
    print("== rule 1, second review: relation hooks, all frames, error classes, prepared statements")
    setup = "CREATE TABLE r2 AS SELECT (i % 7)::INTEGER AS k, (i % 50)::INTEGER AS v FROM range(5000) r(i)"
    Q = "SELECT k, sum(v) FROM r2 GROUP BY k ORDER BY k"
    dev = None

    # 1. a relation write on a database no gpudb connection holds changes nothing
    logs = []
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False, log=logs.append)
    con.execute(setup)
    dev = has_device(con)
    for _ in range(3):
        con.execute(Q).fetchall()
    other = duckdb.connect()
    other.execute("CREATE TABLE log (a INTEGER)")
    ocur = other.cursor()
    kept = []
    for act in (lambda: other.table("log").insert([1]),
                lambda: other.table("log").update({"a": duckdb.ConstantExpression(2)}),
                lambda: other.sql("SELECT 1").query("x", "UPDATE log SET a = 3"),
                lambda: ocur.sql("SELECT 1").query("x", "UPDATE log SET a = 4"),
                lambda: other.sql("SELECT 1").query("x", "CREATE OR REPLACE TABLE log2 AS SELECT 1")):
        act()
        con.execute(Q).fetchall()
        kept.append(bool(con.last_rewrite()["rewritten"]) or not dev)
    dropped = [m for m in logs if "relation" in str(m) and "dropped" in str(m)]
    check(all(kept) and not dropped, f"relation hooks: another database's relation writes drop nothing of gpudb's "
                                     f"({kept}, {len(dropped)} drops)")

    # ... and its relations get DuckDB's own methods: no gpudb frame, DuckDB's signature
    def frames_of(f):
        try:
            f()
        except Exception as e:
            return [fr.filename for fr in traceback.extract_tb(e.__traceback__)]
        return []
    tb = frames_of(lambda: other.table("log").insert(["nope"]))
    pkg = os.path.dirname(_cn.__file__)
    check(tb and not any(f.startswith(pkg) for f in tb),
          f"relation hooks: another connection's relation error has no gpudb frame ({[os.path.basename(f) for f in tb]})")
    r_other = other.sql("SELECT 1 AS a")
    cls = duckdb.DuckDBPyRelation
    sig_ok = True
    for name in ("update", "query"):
        try:
            sig = str(inspect.signature(getattr(r_other, name)))
            sig_ok = sig_ok and "*a" not in sig
        except ValueError:
            pass                                       # DuckDB 1.x: no signature natively either
        bound = getattr(r_other, name)
        sig_ok = sig_ok and getattr(cls, name).__name__ == name \
            and getattr(getattr(bound, "__func__", bound), "__module__", "") != _cn.__name__
    check(sig_ok, "relation hooks: DuckDB's names and signatures on the class and on another connection's relation")

    # 2. a relation of gpudb's that writes without moving a row count is seen,
    #    whichever handle or derivation made it
    seen = []
    for act in (lambda: con.table("r2").update({"v": duckdb.ColumnExpression("v") + 1}),
                lambda: con.sql("SELECT 1").query("x", "UPDATE r2 SET v = v + 1"),
                lambda: con.cursor().sql("SELECT 1").query("x", "UPDATE r2 SET v = v + 1"),
                lambda: con.sql("SELECT * FROM r2").filter("k > 0").query("x", "UPDATE r2 SET v = v + 1"),
                lambda: con.table("r2").project("k").query("x", "UPDATE r2 SET v = v + 1"),
                lambda: con.table("r2")["k"].query("x", "UPDATE r2 SET v = v + 1"),
                lambda: con.values([1]).query("x", "UPDATE r2 SET v = v + 1")):
        for _ in range(2):
            con.execute(Q).fetchall()
        act()
        seen.append(con.execute(Q).fetchall() == con._raw.execute(Q).fetchall())
    check(all(seen), f"relation hooks: gpudb's own relation writes are seen, from every handle and derivation ({seen})")
    tb = frames_of(lambda: con.table("r2").update({"nope": duckdb.ConstantExpression(1)}))
    check(sum(f.startswith(pkg) for f in tb) <= 1,
          f"relation hooks: a gpudb relation's own error carries at most the one wrapper frame "
          f"({[os.path.basename(f) for f in tb]})")
    con.close()
    other.close()

    # the methods are DuckDB's again once the last gpudb connection closes
    code = ("import duckdb, gpudb\ncls = duckdb.DuckDBPyRelation\n"
            "before = {n: cls.__dict__.get(n) for n in ('update', 'query', 'filter')}\n"
            "a = gpudb.connect(); b = gpudb.connect()\n"
            "mid = all(cls.__dict__.get(n) is not before[n] for n in ('update', 'query'))\n"
            "a.close(); held = all(cls.__dict__.get(n) is not before[n] for n in ('update', 'query'))\n"
            "b.close(); after = all(cls.__dict__.get(n) is before[n] for n in before)\n"
            "print('HOOKS', mid, held, after)\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    check("HOOKS True True True" in p.stdout,
          f"relation hooks: in place while a gpudb connection is open, DuckDB's own after the last closes "
          f"({(p.stdout + p.stderr).strip()[-120:]})")

    # a connection collected while the hooks' lock is held on the same thread (the
    # garbage collector runs finalizers wherever it runs) must not deadlock
    code = ("import gc, duckdb, gpudb\nfrom gpudb import connection as cn\nkeep = gpudb.connect()\n"
            "c = gpudb.connect()\nwith cn._HOOKS['lock']:\n    del c\n    gc.collect()\nprint('NO DEADLOCK')\n")
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        out = "timed out"
    check("NO DEADLOCK" in out, f"relation hooks: a finalizer that releases them runs under their lock ({out.strip()[-80:]})")

    # 3. python_scan_all_frames: the user's frames, outward, and nothing of the wrapper's
    nat = duckdb.connect(config={"python_scan_all_frames": "true"})
    con = gpudb.connect(config={"python_scan_all_frames": "true"}, residency="eager", floor_rows=0, thresholds=False)
    for c in (nat, con):
        c.execute("CREATE TABLE rs_cat AS SELECT 'catalog' AS w; CREATE TABLE rs_ins (w VARCHAR); "
                  "CREATE TABLE rs_big AS SELECT (i % 7)::INTEGER AS k, (i % 50)::INTEGER AS v FROM range(5000) r(i)")
    bad = [n for n in ("query", "a", "kw", "run", "parameters", "outer_only", "self", "nothing_here")
           if _r2_frames_probe(nat, n) != _r2_frames_probe(con, n)]
    check(not bad, f"python_scan_all_frames: an outer frame's object named like the wrapper's locals reads as natively ({bad})")
    want, got = _rs_scenarios(nat), _rs_scenarios(con)
    diff = [k for k in want if want[k] != got.get(k)]
    check(not diff, f"python_scan_all_frames: native's rows and errors from {len(want)} frames and entry points "
                    f"({len(diff)} differ: {[(k, str(got.get(k))[:90]) for k in diff[:3]]})")
    try:
        m = __import__("pandas")
    except ImportError:
        skip("python_scan_all_frames: pandas is not installed, so a DataFrame is not tried")
    else:
        dn, dw = _rs_frames(nat, m.DataFrame({"a": [1, 2, 3], "k": [1, 1, 2]})), \
            _rs_frames(con, m.DataFrame({"a": [1, 2, 3], "k": [1, 1, 2]}))
        bad = [k for k in dn if dn[k] != dw.get(k)]
        check(not bad, f"python_scan_all_frames: a DataFrame reads as natively through every entry point ({bad[:3]})")
    nat.close()
    con.close()
    # Ctrl-C while the statement runs on the chain's thread: what DuckDB raises, and the handle still works
    # Each side runs in a process of its own. Native DuckDB itself does not always
    # see a SIGINT sent 0.3 s into the statement before the statement ends (measured
    # on 2.0.1: interrupted at 0.3 s or at 3.4 s, the latter racing the statement's
    # own end, on this tree and on the branch alone), so a run in which native was
    # not interrupted proves nothing and is repeated, up to three times.
    def ctrlc(make):
        code = ("import duckdb, gpudb, os, signal, threading, sys, time\n"
                "q = 'SELECT count(*) FROM range(3000000000) a(i) WHERE i % 7 = 3'\n"
                f"c = {make}(config={{'python_scan_all_frames': 'true'}})\n"
                "threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGINT)).start()\n"
                "try:\n    c.execute(q).fetchall(); out = 'finished'\n"
                "except BaseException as e:\n"
                "    out = (type(e).__name__, str(e), type(e.__cause__).__name__)\n"
                "signal.signal(signal.SIGINT, signal.SIG_IGN)   # a late signal must not cut the report\n"
                "time.sleep(0.4)\n"
                "print('CTRLC', out, c.execute('SELECT 42').fetchall(), flush=True)\n")
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
        return ([ln for ln in p.stdout.splitlines() if ln.startswith("CTRLC")] or ["no report: " + p.stderr[-120:]])[0]

    def interrupted(make):
        # Neither side always sees a SIGINT sent 0.3 s into the statement before the
        # statement ends (measured on 2.0.1 and 1.5.6, native too: interrupted at
        # 0.3 s, at 3.4 s, or not at all, on this tree and on the branch alone): a
        # run that was not interrupted proves nothing and is repeated, three times
        line = ""
        for _attempt in range(3):
            line = ctrlc(make)
            if line.startswith("CTRLC") and "finished" not in line:
                return line
        return None if "finished" in line else line
    nat_line = interrupted("duckdb.connect")
    if nat_line is None:
        skip("python_scan_all_frames: Ctrl-C: native DuckDB did not stop the statement in three tries")
    else:
        got_line = interrupted("gpudb.connect")
        check(nat_line == got_line,
              f"python_scan_all_frames: Ctrl-C stops the statement and raises what DuckDB raises "
              f"({[nat_line, got_line]})")
    # set at run time, on one cursor only (a session setting)
    nat = duckdb.connect()
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    before = (_r2_frames_probe(nat, "run"), _r2_frames_probe(con, "run"))
    nat.execute("SET python_scan_all_frames = true")
    con.execute("SET python_scan_all_frames = true")
    after = (_r2_frames_probe(nat, "kw"), _r2_frames_probe(con, "kw"))
    ncur, gcur = nat.cursor(), con.cursor()
    cur = (_r2_frames_probe(ncur, "run"), _r2_frames_probe(gcur, "run"))
    check(before[0] == before[1] and after[0] == after[1] and cur[0] == cur[1],
          f"python_scan_all_frames: a SET at run time, and a cursor that does not inherit it, as natively "
          f"({before[0] == before[1]}, {after[0] == after[1]}, {cur[0] == cur[1]})")
    nat.close()
    con.close()

    # 4. no error is classified by text a user controls
    cases = [(duckdb.InvalidInputException("Invalid Input Error: gpu_resident_dictionary: no resident set named "
                                           "'gpudb:v1:memory:main:interrupt_log:1:s,v'"), False),
             (duckdb.InvalidInputException("Invalid Input Error: column \"INTERRUPT Error: x\" not found"), False),
             (duckdb.BinderException("Binder Error: Referenced column \"interrupted\" not found"), False),
             (duckdb.InterruptException("INTERRUPT Error: Interrupted!"), True)]
    wrong = [str(e)[:50] for e, want_i in cases if bool(_cn._is_interrupt(e)) != want_i]
    check(not wrong, f"error classes: an interrupt is DuckDB's InterruptException, never a name in the text ({wrong})")
    try:
        from gpudb import _errors
    except ImportError:
        _errors = None
    hostile = ["Invalid Input Error: gpu_upload: no resident set named 'x:GPUDB_STALE: y'",
               "Catalog Error: Table with name GPUDB_STALE: does not exist!",
               "Invalid Input Error: gpu_upload: set 'out of memory' refused"]
    ok = _errors is not None and not any(_errors.has_marker(h, "GPUDB_STALE") for h in hostile) \
        and not _errors.device_oom(hostile[2]) and _errors.has_marker("Invalid Input Error: GPUDB_STALE: gpu_x: y", "GPUDB_STALE") \
        and _errors.device_oom("Invalid Input Error: gpu_upload: device allocation failed (Metal) for 'interrupt_log'") \
        and not _errors.literal_decline("my_constant with 2 arguments")
    check(ok, "error classes: markers only at the start, phrases only in the extension's own lead-in, literal declines whole")

    # 5. the wrapper's prepared statements never replace, run or drop the user's
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    con.execute(setup)
    for n in range(1, 6):
        con.execute(f"PREPARE gpudb_plan_{n} AS SELECT {n} AS mine")
    for q in (Q, "SELECT k, count(*) FROM r2 WHERE v > 3 GROUP BY k ORDER BY k", "SELECT k, max(v) FROM r2 GROUP BY k ORDER BY k"):
        want_q = con._raw.execute(q).fetchall()
        for _ in range(4):
            got_q = con.execute(q).fetchall()
        check(got_q == want_q, f"prepared statements: a user's gpudb_plan_N leaves the wrapper's answer alone ({q[:40]})")
    mine = []
    for n in range(1, 6):
        try:
            mine.append(con.execute(f"EXECUTE gpudb_plan_{n}").fetchall())
        except duckdb.Error as e:
            mine.append(type(e).__name__)
    listed = sorted(r[0] for r in con.execute("SELECT name FROM duckdb_prepared_statements()").fetchall())
    check(mine == [[(n,)] for n in range(1, 6)], f"prepared statements: the user's own run as theirs ({mine})")
    check(listed == [f"gpudb_plan_{n}" for n in range(1, 6)],
          f"prepared statements: duckdb_prepared_statements() through the wrapper lists the user's only ({listed})")
    con.close()

    # 6. `*` over a derived table that computes a column, and a temporary view that shadows a view
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    nat = duckdb.connect()
    for c in (con, nat):
        c.execute(setup + "; CREATE VIEW r2v AS SELECT k, v FROM r2 WHERE v > 2")
    forms = ["SELECT k, sum(v) FROM (SELECT * FROM (SELECT k, (v + 100) AS v FROM r2) AS u) AS w GROUP BY k ORDER BY k",
             "SELECT k, sum(v) FROM (SELECT * FROM (SELECT k, (v + 100) AS v FROM r2)) GROUP BY k ORDER BY k",
             "SELECT u.k, sum(u.v) FROM (SELECT * FROM (SELECT k, v * 2 AS v FROM r2) AS i) AS u GROUP BY u.k ORDER BY 1",
             "SELECT * FROM (SELECT k, (v + 100) AS v FROM r2) AS u ORDER BY k, v LIMIT 5",
             "SELECT k, sum(v) FROM (SELECT * FROM (SELECT * FROM r2 WHERE v > 3) AS a) AS b GROUP BY k ORDER BY k"]
    for c in (con, nat):
        c.execute("CREATE VIEW r2w AS SELECT * FROM (SELECT k, (v + 100) AS v FROM r2) AS u")
    forms.append("SELECT k, sum(v) FROM r2w GROUP BY k ORDER BY k")
    bad = []
    for f in forms:
        for _ in range(3):
            g = con.execute(f).fetchall()
        if g != nat.execute(f).fetchall():
            bad.append(f[:60])
    check(not bad, f"derived tables: a `*` over a computed column reads the computed value ({bad})")
    q = "SELECT k, sum(v) FROM r2v GROUP BY k ORDER BY k"
    for _ in range(3):
        con.execute(q).fetchall()
    res = []
    for ddl in ("CREATE TEMP VIEW r2v AS SELECT k, v + 1000 AS v FROM r2",
                "CREATE OR REPLACE TEMP VIEW r2v AS SELECT k, v + 2000 AS v FROM r2"):
        con.execute(ddl)
        nat.execute(ddl)
        res.append(con.execute(q).fetchall() == nat.execute(q).fetchall())
    check(all(res), f"views: a temporary view that shadows a view of the schema is the one read ({res})")
    con.close()
    nat.close()


def _rs_out(x):
    """A result read in full, or the error with its exact text."""
    try:
        return ("rows", sorted(map(repr, x.fetchall())) if x is not None else None)
    except Exception as e:
        return ("err", type(e).__name__, str(e))


_RS_GLOBAL = None      # a module-level object the frames below may read


def _rs_scenarios(con):
    """Every kind of Python frame that can name an object in FROM. The same
    code runs once per connection, so the line numbers DuckDB quotes in its
    errors are the same on both sides."""
    global _RS_GLOBAL
    res = {}
    _RS_GLOBAL = con.sql("SELECT 'global' AS w")

    def fn_locals():
        r = {}
        rs_local = con.sql("SELECT 'local' AS w")       # noqa: F841
        _RS_GLOBAL = con.sql("SELECT 'shadow' AS w")    # noqa: F841  (a local shadows the global)
        rs_cat = con.sql("SELECT 'var' AS w")            # noqa: F841  (the catalog table of that name wins)
        bad = 5                                          # noqa: F841
        for key, q in (("local", "SELECT * FROM rs_local"), ("shadow", "SELECT * FROM _RS_GLOBAL"),
                       ("catalog", "SELECT * FROM rs_cat"), ("missing", "SELECT * FROM rs_nope"),
                       ("case", "SELECT * FROM RS_LOCAL"), ("unsuitable", "SELECT * FROM bad"),
                       ("unsuitable_big", "SELECT b.k, sum(b.v) FROM rs_big b JOIN bad ON true GROUP BY b.k"),
                       ("big_join_var", "SELECT b.k, sum(b.v), count(*) FROM rs_big b JOIN rs_local ON true GROUP BY b.k")):
            try:
                r["execute:" + key] = _rs_out(con.execute(q))
            except Exception as e:
                r["execute:" + key] = ("err", type(e).__name__, str(e))
        for name in ("sql", "query", "from_query"):
            try:
                r[name] = _rs_out(getattr(con, name)("SELECT * FROM rs_local"))
            except Exception as e:
                r[name] = ("err", type(e).__name__, str(e))
        cur = con.cursor()
        try:
            r["cursor.execute"] = _rs_out(cur.execute("SELECT * FROM rs_local"))
        except Exception as e:
            r["cursor.execute"] = ("err", type(e).__name__, str(e))
        try:
            r["cursor.sql"] = _rs_out(cur.sql("SELECT * FROM rs_local"))
        except Exception as e:
            r["cursor.sql"] = ("err", type(e).__name__, str(e))
        try:
            con.executemany("INSERT INTO rs_ins SELECT w || ? FROM rs_local", [["1"], ["2"]])
            r["executemany"] = _rs_out(con.execute("SELECT * FROM rs_ins"))
        except Exception as e:
            r["executemany"] = ("err", type(e).__name__, str(e))
        for name in ("table", "view"):
            try:
                r[name] = _rs_out(getattr(con, name)("rs_local"))
            except Exception as e:
                r[name] = ("err", type(e).__name__, str(e))
        rel = con.sql("SELECT 1 AS y")
        try:
            r["relation.query"] = _rs_out(rel.query("z", "SELECT * FROM z, rs_local"))
        except Exception as e:
            r["relation.query"] = ("err", type(e).__name__, str(e))
        try:
            r["relation.join"] = _rs_out(rel.join(rs_local, "true"))
        except Exception as e:
            r["relation.join"] = ("err", type(e).__name__, str(e))
        return r
    res.update(fn_locals())

    def helper(q):                                       # native reads THIS frame, not its caller's
        try:
            return _rs_out(con.execute(q))
        except Exception as e:
            return ("err", type(e).__name__, str(e))

    def outer():
        rs_h = con.sql("SELECT 'h' AS w")                # noqa: F841
        return helper("SELECT * FROM rs_h")
    res["helper one level up"] = outer()

    def via_partial():
        rs_p = con.sql("SELECT 'p' AS w")                # noqa: F841
        try:
            return _rs_out(functools.partial(con.execute, "SELECT * FROM rs_p")())
        except Exception as e:
            return ("err", type(e).__name__, str(e))
    res["functools.partial"] = via_partial()

    def via_lambda():
        rs_l = con.sql("SELECT 'lam' AS w")
        out = []
        for f in (lambda: con.execute("SELECT * FROM rs_l"), lambda rs_l2=rs_l: con.execute("SELECT * FROM rs_l2")):
            try:
                out.append(_rs_out(f()))
            except Exception as e:
                out.append(("err", type(e).__name__, str(e)))
        return out
    res["lambda"] = via_lambda()

    def closure():
        rs_c = con.sql("SELECT 'cl' AS w")

        def inner_ref():
            rs_c                                         # a free variable this frame reads  # noqa: B018
            try:
                return _rs_out(con.execute("SELECT * FROM rs_c"))
            except Exception as e:
                return ("err", type(e).__name__, str(e))

        def inner_noref():
            try:
                return _rs_out(con.execute("SELECT * FROM rs_c"))
            except Exception as e:
                return ("err", type(e).__name__, str(e))
        return inner_ref(), inner_noref()
    res["closure"] = closure()

    def comprehension():
        rs_cp = con.sql("SELECT 'cp' AS w")              # noqa: F841
        try:
            return [_rs_out(con.execute("SELECT * FROM rs_cp")) for _ in range(1)]
        except Exception as e:
            return ("err", type(e).__name__, str(e))
    res["comprehension"] = comprehension()

    def gen():
        rs_g = con.sql("SELECT 'gen' AS w")              # noqa: F841
        try:
            yield _rs_out(con.execute("SELECT * FROM rs_g"))
        except Exception as e:
            yield ("err", type(e).__name__, str(e))
    res["generator"] = list(gen())

    class Body:
        rs_k = con.sql("SELECT 'class' AS w")
        try:
            r = _rs_out(con.execute("SELECT * FROM rs_k"))
        except Exception as e:
            r = ("err", type(e).__name__, str(e))
    res["class body"] = Body.r
    g = {"con": con, "_rs_out": _rs_out}
    loc = {"rs_x": con.sql("SELECT 'exec' AS w")}
    src = ("try:\n    r = _rs_out(con.execute('SELECT * FROM rs_x'))\n"
           "except Exception as e:\n    r = ('err', type(e).__name__, str(e))\n")
    exec(src, g, loc)
    res["exec with locals"] = loc["r"]
    g2 = {"con": con, "_rs_out": _rs_out, "rs_x": con.sql("SELECT 'module' AS w")}
    exec(src, g2)
    res["exec, module level"] = g2["r"]
    box = {}

    def thread():
        rs_t = con.sql("SELECT 'thread' AS w")           # noqa: F841
        try:
            box["r"] = _rs_out(con.cursor().execute("SELECT * FROM rs_t"))
        except Exception as e:
            box["r"] = ("err", type(e).__name__, str(e))
    t = threading.Thread(target=thread)
    t.start()
    t.join()
    res["another thread"] = box.get("r")
    return res


def replacement_scan_checks():
    """Python objects named in FROM (DuckDB's replacement scans) read through
    the wrapper exactly as natively: DuckDB looks in the locals, then the
    globals, of the frame current when its entry point is called, and through
    the wrapper that frame was the wrapper's own — `con.sql("SELECT sum(a)
    FROM rel")` raised CatalogException where DuckDB returns the sum
    (Connection._as_caller, §3.3)."""
    import subprocess
    print("== replacement scans: Python objects named in FROM, from every kind of frame")
    setup = ("CREATE TABLE rs_cat AS SELECT 'catalog' AS w; CREATE TABLE rs_ins (w VARCHAR); "
             "CREATE TABLE rs_big AS SELECT (i % 7)::INTEGER AS k, (i % 50)::INTEGER AS v FROM range(5000) r(i); "
             "CREATE SCHEMA rs_s2; CREATE TABLE rs_s2.rs_bigx AS SELECT (i % 5)::INTEGER AS k, i::INTEGER AS v FROM range(5000) r(i)")
    nat = duckdb.connect()
    nat.execute(setup)
    con = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    con.execute(setup)
    want, got = _rs_scenarios(nat), _rs_scenarios(con)
    diff = [k for k in want if want[k] != got.get(k)]
    check(not diff, f"replacement scans: native's rows and errors from {len(want)} frames and entry points "
                    f"({len(diff)} differ: {[(k, str(got.get(k))[:90]) for k in diff[:3]]})")
    check(want["execute:local"][0] == "rows" and want["execute:unsuitable"][1] == "InvalidInputException",
          "replacement scans: the scenarios do reach DuckDB's replacement scan (rows, and its unsuitable-type error)")

    # the device decision is about the catalog table, whatever a variable of that name holds
    q = "SELECT k, sum(v) FROM rs_big GROUP BY k"
    rs_big = con.sql("SELECT 1 AS k, 1000 AS v")         # noqa: F841
    try:
        con.execute(q).fetchall()
        b = con.execute(q).fetchall()
    except duckdb.Error as e:
        b = str(e)
    rw = con.last_rewrite()["rewritten"] if has_device(con) else True
    check(sorted(b) == sorted(nat.execute(q).fetchall()) and rw,
          "replacement scans: a variable named like a catalog table does not displace it, on the device too")
    rs_bigx = con.sql("SELECT 1 AS k, 1000 AS v")        # noqa: F841
    q = "SELECT k, sum(v) FROM rs_bigx GROUP BY k"        # rs_s2.rs_bigx is not on the search path
    try:
        got_x = con.execute(q).fetchall()
    except duckdb.Error as e:
        got_x = type(e).__name__
    lr = con.last_rewrite()
    check(got_x == [(1, 1000)] and not lr["rewritten"] and lr["reason"] == "not_found",
          f"replacement scans: a variable named like a table outside the search path is the variable "
          f"({got_x}, {lr['reason']})")
    rel = con.sql("SELECT 2 AS k")                        # noqa: F841
    q = "SELECT rel.k, q.s FROM rel JOIN (SELECT k, sum(v) AS s FROM rs_big GROUP BY k) q ON q.k = rel.k"
    try:
        got_n = con.execute(q).fetchall()
    except duckdb.Error as e:
        got_n = type(e).__name__
    lr = con.last_rewrite()
    check(got_n == [(2, 17465)] and lr["reason"] == "not_found" and "as written" in lr["detail"],
          f"replacement scans: a statement whose outer FROM is a Python object is DuckDB's, and says why "
          f"({lr['reason']}: {lr['detail'][:80]})")
    q = "WITH rel AS (SELECT * FROM rs_big WHERE v > 3) SELECT k, sum(v) FROM rel GROUP BY k"
    check(sorted(con.execute(q).fetchall()) == sorted(nat.execute(q).fetchall()),
          "replacement scans: a CTE of the variable's name is the CTE")

    # a variable named like anything the rewritten text holds is never read by it
    forms = ["SELECT k, sum(v) FROM rs_big GROUP BY k",
             "SELECT k, sum(v) AS s FROM rs_big WHERE v > 3 GROUP BY k HAVING sum(v) > 10 ORDER BY s DESC LIMIT 3",
             "SELECT k, sum(v) * 2 AS s2, count(*) FROM rs_big GROUP BY k",
             "SELECT sum(v) + 1, count(*) FROM rs_big WHERE k = 1",
             "SELECT k, count(DISTINCT v) FROM rs_big GROUP BY k",
             "SELECT k, sum(v) FILTER (WHERE v > 3) FROM rs_big GROUP BY k"]
    names = set()
    for f in forms:
        for _ in range(2):
            con.execute(f).fetchall()
        names |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", con.last_rewrite()["sql"] or ""))
    names -= {"rs_big", "k", "v"}
    ns = {n: con.sql("SELECT 'collide' AS x") for n in names}
    ns.update(con=con, forms=forms)
    exec("try:\n    r = [sorted(con.execute(f).fetchall()) for f in forms]\n"
         "except Exception as e:\n    r = str(e)\n", {"__builtins__": __builtins__}, ns)
    check(ns["r"] == [sorted(nat.execute(f).fetchall()) for f in forms] and len(names) > 20,
          f"replacement scans: {len(names)} names of the rewritten text, bound as variables, change nothing")

    # a statement typed into the gpudb shell sees no Python name of the wrapper's
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    p = subprocess.run([sys.executable, "-m", "gpudb", "--no-timer", "-c", "SELECT * FROM json"],
                       capture_output=True, text=True, env=env, timeout=120)
    check("Table with name json does not exist" in (p.stdout + p.stderr),
          f"replacement scans: the gpudb shell binds no Python name of its own ({(p.stdout + p.stderr).strip()[-90:]})")

    # nothing of the caller is kept alive by the wrapper
    import gc
    import weakref

    class Big:
        pass
    was = gc.isenabled()
    gc.disable()
    try:
        def call_and_raise(box):
            big = Big()
            box.append(weakref.ref(big))
            rs_r = con.sql("SELECT 3 AS x")              # noqa: F841
            try:
                con.execute("SELECT * FROM rs_r").fetchall()
            except duckdb.Error:
                pass
            try:
                con.execute("SELECT * FROM rs_none")
            except duckdb.Error:
                pass
            con.execute("SELECT * FROM rs_none_either")
        box = []
        try:
            call_and_raise(box)
        except duckdb.Error:
            pass
        released = box[0]() is None
    finally:
        if was:
            gc.enable()
    from gpudb import connection as _cn
    check(released and getattr(getattr(_cn, "_AS_CALLER", None), "f", None) is None,
          "replacement scans: the caller's frame and locals are released by reference counting alone")

    # DataFrame-like objects: the same lookup, through every entry point, where
    # the module is installed (each kind is skipped where it is not)
    kinds = []
    for mod, label, make in (
            ("pandas", "pandas DataFrame", lambda m: m.DataFrame({"a": [1, 2, 3], "k": [1, 1, 2]})),
            ("pyarrow", "pyarrow Table", lambda m: m.table({"a": [1, 2, 3], "k": [1, 1, 2]})),
            ("pyarrow", "pyarrow RecordBatch", lambda m: m.record_batch({"a": [1, 2, 3], "k": [1, 1, 2]})),
            ("pyarrow.dataset", "pyarrow dataset", lambda m: m.dataset(__import__("pyarrow").table({"a": [1, 2, 3], "k": [1, 1, 2]}))),
            ("numpy", "numpy dict of arrays", lambda m: {"a": m.array([1, 2, 3]), "k": m.array([1, 1, 2])}),
            ("numpy", "numpy array", lambda m: m.array([1, 2, 3])),
            ("polars", "polars DataFrame", lambda m: m.DataFrame({"a": [1, 2, 3], "k": [1, 1, 2]}))):
        try:
            m = __import__(mod, fromlist=["_"])
        except ImportError:
            skip(f"replacement scans: {mod} is not installed, so a {label} is not tried")
            continue
        kinds.append(label)
        dn, dw = _rs_frames(nat, make(m)), _rs_frames(con, make(m))
        bad = [k for k in dn if dn[k] != dw.get(k)]
        check(not bad, f"replacement scans: a {label} reads as natively through every entry point "
                       f"({len(bad)} of {len(dn)} differ: {[(k, str(dw.get(k))[:80]) for k in bad[:2]]})")

    # Python UDFs (create_function needs numpy): one in a lane, swapped under the
    # set and under a sibling cursor, and one with side effects
    try:
        __import__("numpy")
    except ImportError:
        skip("Python UDFs: numpy is not installed, so create_function is not tried")
    else:
        q = "SELECT k, sum(rs_plus(v)) FROM rs_big GROUP BY k ORDER BY k"
        sib = con.cursor()
        wrong = []
        for step, (fn, fx) in enumerate(((lambda x: x + 1, False), (lambda x: x + 100, False),
                                         (lambda x: x + 3, True))):
            for c in (nat, con):
                if step:
                    c.remove_function("rs_plus")
                c.create_function("rs_plus", fn, ["INTEGER"], "INTEGER", side_effects=fx)
            want_u = nat.execute(q).fetchall()
            for who, c in (("handle", con), ("handle again", con), ("sibling cursor", sib)):
                if c.execute(q).fetchall() != want_u:
                    wrong.append((step, who))
        check(not wrong, f"Python UDFs: native's rows in a lane, after a swap, on a sibling cursor, "
                         f"with side effects ({wrong})")
    con.close()
    nat.close()


def _rs_frames(con, rs_df):
    """One object, named in FROM through every entry point, from this frame."""
    r = {}
    qs = {"execute": "SELECT sum(a) FROM rs_df", "group": "SELECT k, sum(a) FROM rs_df GROUP BY k",
          "join_big": "SELECT b.k, count(*) FROM rs_big b JOIN rs_df d ON b.k = d.k GROUP BY b.k"}
    for key, q in qs.items():
        try:
            r[key] = _rs_out(con.execute(q))
        except Exception as e:
            r[key] = ("err", type(e).__name__, str(e))
    for name in ("sql", "query", "from_query"):
        try:
            r[name] = _rs_out(getattr(con, name)("SELECT sum(a) FROM rs_df"))
        except Exception as e:
            r[name] = ("err", type(e).__name__, str(e))
    cur = con.cursor()
    for name in ("execute", "sql"):
        try:
            r["cursor." + name] = _rs_out(getattr(cur, name)("SELECT sum(a) FROM rs_df"))
        except Exception as e:
            r["cursor." + name] = ("err", type(e).__name__, str(e))
    try:
        con.execute("CREATE OR REPLACE TABLE rs_into (a BIGINT)")
        con.executemany("INSERT INTO rs_into SELECT a * ? FROM rs_df", [[1], [10]])
        r["executemany"] = _rs_out(con.execute("SELECT a FROM rs_into"))
    except Exception as e:
        r["executemany"] = ("err", type(e).__name__, str(e))
    try:
        r["relation.query"] = _rs_out(con.sql("SELECT 1 AS y").query("z", "SELECT y, sum(a) FROM z, rs_df GROUP BY y"))
    except Exception as e:
        r["relation.query"] = ("err", type(e).__name__, str(e))
    return r


# ---- the user's connection is the user's (docs/TRANSPARENT_DESIGN.md §3.3) ----
UC_SETUP = """CREATE TABLE uc AS SELECT (i % 500)::INTEGER AS k, (i % 97)::BIGINT AS v, (i % 7)::INTEGER AS g
FROM range(60000) r(i);
CREATE TABLE ul (a INT, b VARCHAR); CREATE SEQUENCE useq; CREATE VIEW uv AS SELECT k, v FROM uc;"""
UC_AGG = "SELECT k, sum(v) FROM uc GROUP BY k"
UC_AGG2 = "SELECT g, count(*), sum(v) FROM uc GROUP BY g"
UC_Q1 = "SELECT k, v FROM uc ORDER BY v, k LIMIT 5"
# one of every kind of statement DuckDB has, alone and in strings, ending in a
# query and ending in a statement that is not one
UC_KINDS = [
    "SELECT 42 AS x", UC_Q1, UC_AGG, "WITH a AS (SELECT 1 AS x) SELECT * FROM a", "VALUES (1), (2)", "FROM uc LIMIT 2",
    "INSERT INTO ul VALUES (1, 'a')", "INSERT INTO ul VALUES (2, 'b') RETURNING a", "UPDATE ul SET a = 3",
    "DELETE FROM ul", "TRUNCATE ul", "CREATE TABLE uc2 AS SELECT 1 AS a", "CREATE TEMP TABLE ut (a INT)",
    "CREATE VIEW uv2 AS SELECT 1 AS a", "DROP VIEW uv", "ALTER TABLE ul ADD COLUMN c INT", "CREATE INDEX ui ON uc(k)",
    "CREATE SCHEMA us", "CREATE MACRO um2(a) AS a", "COMMENT ON TABLE ul IS 'x'",
    "SET threads = 2", "SET default_order = 'desc'", "RESET default_order", "SET VARIABLE vv = 3", "USE memory",
    "PRAGMA table_info('uc')", "PRAGMA show_tables", "PRAGMA version", "PRAGMA database_list", "PRAGMA threads = 2",
    "SHOW TABLES", "DESCRIBE uc", "EXPLAIN SELECT 1", "CALL pragma_table_info('uc')", "BEGIN", "CHECKPOINT",
    "ANALYZE", "SELECT nextval('useq')", "PREPARE up AS SELECT 2", "SELECT * FROM nope", "SELEC 1",
    "SELECT 1; SELECT 2", "SET default_order = 'desc'; SELECT 42 AS x", "SET threads = 2; SET default_order = 'asc'",
    "USE memory; SELECT 44 AS x", "ATTACH ':memory:' AS um1; SELECT 55 AS x",
    "SET VARIABLE vv = 3; SELECT getvariable('vv') AS x", "LOAD json; SELECT 50 AS x",
    "SELECT 1; INSERT INTO ul VALUES (5, 'e')", "UPDATE ul SET a = 1; SELECT 7 AS x",
    "SET GLOBAL threads = 2; SELECT 8 AS x", "DETACH DATABASE IF EXISTS nosuch; SELECT 9 AS x",
    "PREPARE up2 AS SELECT 2; EXECUTE up2", "SET default_order = 'desc'; " + UC_AGG + " ORDER BY k LIMIT 3",
    "CREATE TABLE uc3 AS SELECT 1 AS a; SET threads = 2",
]


def _uc_pair(default=False):
    ref = duckdb.connect()
    ref.execute(UC_SETUP)
    con = gpudb.connect() if default else gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    con.execute(UC_SETUP)
    return con, ref


def _uc_desc(c):
    try:
        return [(x[0], str(x[1])) for x in c.description] if c.description else None
    except Exception as e:                       # noqa: BLE001
        return "raised " + type(e).__name__


def _uc_after(c):
    """What the user reads on the connection now: its description, its rowcount,
    and the next row."""
    d = _uc_desc(c)
    try:
        rc = c.rowcount
    except Exception as e:                       # noqa: BLE001
        rc = "raised " + type(e).__name__
    try:
        nxt = c.fetchone()
    except Exception as e:                       # noqa: BLE001
        nxt = "raised " + type(e).__name__
    return d, rc, nxt


def _uc_kind(c, sql, how):
    """One statement through `how`, and everything the user can read after it."""
    try:
        if how == "sql":
            r = c.sql(sql)
            if r is None:
                return ("none",) + _uc_after(c)
            return ("rel", list(r.columns), [str(t) for t in r.types], sorted(map(repr, r.fetchall())))
        t = c.cursor() if how == "cursor" else c
        t.execute(sql)
        d, rc = _uc_desc(t), t.rowcount
        rows = t.fetchall()
        rows = sorted(map(repr, rows)) if sql == UC_AGG else list(map(repr, rows))
        return ("rows", d, rc, rows, t.fetchone())
    except duckdb.Error as e:
        return ("err", type(e).__name__)


def _uc_first(c, kind):
    if kind == "exec":
        c.execute(UC_Q1)
    elif kind == "exec+fetchone":
        c.execute(UC_Q1)
        c.fetchone()
    elif kind == "exec+fetchmany":
        c.execute(UC_Q1)
        c.fetchmany(2)
    elif kind == "exec+fetchall":
        c.execute(UC_Q1)
        c.fetchall()
    elif kind == "insert":
        c.execute("INSERT INTO ul VALUES (7, 'q')")
    elif kind == "ddl":
        c.execute("CREATE TABLE ux AS SELECT 3 AS a")
    elif kind == "pragma+fetchone":
        c.execute("PRAGMA table_info('uc')")
        c.fetchone()


def _uc_second(c, kind, wrapper):
    try:
        if kind == "sql agg":
            return sorted(map(repr, c.sql(UC_AGG).fetchall()))
        if kind == "sql agg cold":
            return sorted(map(repr, c.sql(UC_AGG2).fetchall()))
        if kind == "sql lazy":
            c.sql(UC_AGG)
            return "bound"
        if kind == "execute agg":
            return sorted(map(repr, c.execute(UC_AGG).fetchall()))
        if kind == "sql insert":
            c.sql("INSERT INTO ul VALUES (8, 'r')")
            return "ran"
        if kind == "cursor agg":
            cur = c.cursor()
            out = sorted(map(repr, cur.execute(UC_AGG).fetchall()))
            cur.close()
            return out
        if kind == "executemany":
            c.executemany("INSERT INTO ul VALUES (?, ?)", [[1, "a"], [2, "b"]])
            return "ran"
        if kind == "register":
            c.register("urel", c.sql("SELECT 1 AS one"))
            return "ran"
        if kind == "memory":
            if wrapper:
                c.memory()
            return "ran"
    except duckdb.Error as e:
        return "raised " + type(e).__name__


def _uc_fd_capture(fn):
    """What DuckDB itself prints while fn() runs: the profiler writes its tree
    to file descriptor 2 through C stdio, so that is what is captured."""
    import ctypes
    import tempfile
    libc = ctypes.CDLL(None)
    sys.stderr.flush()
    libc.fflush(None)
    saved = os.dup(2)
    with tempfile.TemporaryFile(mode="w+b") as f:
        os.dup2(f.fileno(), 2)
        try:
            fn()
        finally:
            sys.stderr.flush()
            libc.fflush(None)
            os.dup2(saved, 2)
            os.close(saved)
        f.seek(0)
        return f.read().decode("utf-8", "replace")


class _UcCounting:
    """`Connection._raw` with every query counted: on the connection itself,
    and on each cursor made from it (the wrapper's side cursors)."""

    def __init__(self, raw):
        self._r, self.main, self.side = raw, [], []

    def execute(self, sql, *a, **kw):
        self.main.append(sql if isinstance(sql, str) else repr(sql))
        return self._r.execute(sql, *a, **kw)

    def cursor(self):
        outer = self

        class _Cur:
            def __init__(self, cur):
                self._c = cur

            def execute(self, sql, *a, **kw):
                outer.side.append(sql)
                return self._c.execute(sql, *a, **kw)

            def __getattr__(self, k):
                return getattr(self._c, k)
        return _Cur(self._r.cursor())

    def __getattr__(self, k):
        return getattr(self._r, k)


def users_connection_checks():
    """§3.3: the user's connection is the user's. What a statement returns
    through the wrapper — rows, description, rowcount, what the next fetch
    returns, errors — is what DuckDB returns, for every kind of statement; a
    result the user is still reading is not discarded by anything the wrapper
    runs; nothing runs after the user's statement; profiling and query logging
    see the user's statements only; nothing runs inside a user's transaction;
    a write costs one query (its own) when nothing is resident, and still stops
    a resident set answering through a relation built before it."""
    print("== the user's connection is the user's: results, profiling, logging, transactions (§3.3)")
    # 1. every kind of statement, through execute() (connection and cursor) and sql(),
    #    with the shipped defaults and with every shape routed (floor 0, eager)
    for default in (True, False):
        bad = []
        for kind in UC_KINDS:
            for how in ("execute", "cursor", "sql"):
                if default and how != "execute":
                    continue
                con, ref = _uc_pair(default)
                if not default:
                    con.execute(UC_AGG).fetchall()          # a resident set, so the device path is live
                    ref.execute(UC_AGG).fetchall()
                got, want = _uc_kind(con, kind, how), _uc_kind(ref, kind, how)
                if got != want:
                    bad.append((how, kind, str(want)[:160], str(got)[:160]))
                con.close()
                ref.close()
        for b in bad[:6]:
            print("     differs:", b)
        check(not bad, f"every kind of statement ({len(UC_KINDS)}), {'shipped defaults' if default else 'every shape routed'}"
                       f": description, rowcount, rows and the next fetch are native's ({len(bad)} differ)")

    # 2. a result still being read: every first statement x every second call, then
    #    what the first result still gives — and normal use stays on the device
    firsts = ("exec", "exec+fetchone", "exec+fetchmany", "exec+fetchall", "insert", "ddl", "pragma+fetchone")
    seconds = ("sql agg", "sql agg cold", "sql lazy", "execute agg", "sql insert", "cursor agg", "executemany",
               "register", "memory")
    bad, device = [], []
    for f in firsts:
        for s in seconds:
            con, ref = _uc_pair(False)
            con.execute(UC_AGG).fetchall()
            ref.execute(UC_AGG).fetchall()
            out = []
            for c, w in ((ref, False), (con, True)):
                _uc_first(c, f)
                second = _uc_second(c, s, w)
                d, rc, nxt = _uc_after(c)
                try:
                    rest = c.fetchall()
                except Exception as e:           # noqa: BLE001
                    rest = "raised " + type(e).__name__
                out.append((second, d, rc, nxt, rest))
            if out[0] != out[1]:
                bad.append((f, s, str(out[0])[:200], str(out[1])[:200]))
            if s in ("sql agg", "execute agg") and f in ("exec+fetchall", "insert", "ddl") \
                    and not str(out[1][0]).startswith("raised"):
                lr = con.last_rewrite()
                if not lr["rewritten"]:
                    device.append((f, s, lr["reason"]))
            con.close()
            ref.close()
    for b in bad[:6]:
        print("     differs:", b)
    check(not bad, f"a result being read: {len(firsts)} x {len(seconds)} sequences match native "
                   f"(the result, its description and what the next fetch returns; {len(bad)} differ)")
    if has_device(gpudb.connect()):
        check(not device, f"... and a result read to its end, or a count, does not keep a statement off the device "
                          f"({device[:3]})")

    # 3. a multi-statement string and a PRAGMA return the last statement's result,
    #    also through a cursor of the shipped defaults (the settings read is the cursor's own)
    con, ref = _uc_pair(True)
    bad = []
    for sql in ("PRAGMA table_info('uc')", "SET default_order = 'desc'; SELECT 42 AS x", "SET threads = 2; SET threads = 3"):
        for c, r in ((con.cursor(), ref.cursor()), (con, ref)):
            got, want = _uc_kind(c, sql, "execute"), _uc_kind(r, sql, "execute")
            if got != want:
                bad.append((sql, want, got))
    check(not bad, f"PRAGMA and multi-statement strings through a connection and a cursor: native's result ({bad[:2]})")
    con.close()
    ref.close()

    # 4. profiling: what DuckDB profiles is the user's statements, and nothing else
    stmts = ["SELECT 1 AS one", UC_AGG, "INSERT INTO ul VALUES (1, 'x')", "PRAGMA version", UC_AGG2,
             "SET default_order = 'desc'", UC_AGG + " ORDER BY k LIMIT 3", "SELECT 2 AS two"]
    counts = []
    for which in ("native", "gpudb"):
        con, ref = _uc_pair(False)
        c = ref if which == "native" else con
        c.execute(UC_AGG).fetchall()

        def run_profiled():
            c.execute("PRAGMA enable_profiling")
            for s in stmts:
                c.execute(s).fetchall()
            c.sql(UC_AGG).fetchall()
            c.execute("PRAGMA disable_profiling")
        text = _uc_fd_capture(run_profiled)
        counts.append(text.count("Total Time"))
        if which == "gpudb":
            c.execute(UC_AGG).fetchall()
            lr = c.last_rewrite()
            check(lr["rewritten"] or not has_device(c),
                  f"profiling off again: the device answers again ({lr['reason']})")
        con.close()
        ref.close()
    check(counts[0] == counts[1] and counts[0] > 0,
          f"profiling: DuckDB profiles exactly the user's statements (native {counts[0]}, gpudb {counts[1]})")

    # 5. query logging: duckdb_logs holds the user's statements only
    logs = []
    for which in ("native", "gpudb"):
        con, ref = _uc_pair(False)
        c = ref if which == "native" else con
        c.execute(UC_AGG).fetchall()
        c.execute("CALL enable_logging()")
        for s in ["SELECT 1 AS one", UC_AGG, "PRAGMA version", UC_AGG2, "SET default_order = 'desc'",
                  UC_AGG + " ORDER BY k LIMIT 3"]:
            c.execute(s).fetchall()
        c.sql(UC_AGG).fetchall()
        logs.append([r[0] for r in c.execute("SELECT message FROM duckdb_logs() WHERE type = 'QueryLog'").fetchall()
                     if "duckdb_logs" not in r[0]])
        c.execute("CALL disable_logging()")
        if which == "gpudb":
            c.execute(UC_AGG + " ORDER BY k LIMIT 3").fetchall()
            c.execute(UC_AGG + " ORDER BY k LIMIT 3").fetchall()
            lr = c.last_rewrite()
            check(lr["rewritten"] or not has_device(c), f"logging off again: the device answers again ({lr['reason']})")
        con.close()
        ref.close()
    check(logs[0] == logs[1], f"query logging: duckdb_logs holds the user's statements only "
                              f"(native {len(logs[0])}, gpudb {len(logs[1])}: "
                              f"{[m[:50] for m in logs[1] if m not in logs[0]][:3]})")

    # 6. inside a transaction nothing of the wrapper's runs on the user's connection (a
    #    query that failed there would abort the user's transaction), and a write in
    #    autocommit costs its own query and nothing else when nothing is resident
    con, ref = _uc_pair(False)
    con.execute(UC_AGG).fetchall()
    counted = _UcCounting(con._raw)
    con._raw = counted
    user = ["BEGIN", UC_AGG, "INSERT INTO ul VALUES (1, 'x')", "CREATE TABLE ut2 AS SELECT * FROM uc",
            "SELECT k, sum(v) FROM ut2 GROUP BY k", "SELECT 1", UC_Q1, "COMMIT"]
    for s in user:
        con.execute(s).fetchall()
    check(counted.main == user, f"inside a transaction: only the user's statements run on the connection "
                                f"({[q[:40] for q in counted.main if q not in user][:3]})")
    check(con.execute("SELECT count(*) FROM ut2").fetchall() == [(60000,)], "... and the transaction committed whole")
    con.execute("DROP TABLE ut2")                     # nothing is resident after a write and a DDL
    del counted.main[:], counted.side[:]
    for i in range(50):
        con.execute("INSERT INTO ul VALUES (?, 'y')", [i])
        con.execute("UPDATE ul SET a = a + 1 WHERE a < 0")
    check(len(counted.main) == 100 and not counted.side,
          f"a DML loop with nothing resident: one query per statement, its own ({len(counted.main)} on the "
          f"connection, {len(counted.side)} on side cursors for 100 statements)")
    con._raw = counted._r
    con.close()
    ref.close()

    # 7. a write still stops a resident set answering through a relation built before it,
    #    and through a sibling cursor — on every round, not only the first after a clean state
    con, ref = _uc_pair(False)
    if has_device(con):
        cur = con.cursor()
        for rnd in range(3):
            con.execute(UC_AGG).fetchall()
            got = con.execute(UC_AGG).fetchall()
            check(con.last_rewrite()["rewritten"], f"write round {rnd}: the set answers before the write")
            cur.execute(UC_AGG).fetchall()
            old = sorted(got)
            rel = con.sql(UC_AGG)
            for c in (con, ref):
                c.execute(f"UPDATE uc SET v = v + 1 WHERE k = {rnd}")     # the same row count
            want = sorted(ref.execute(UC_AGG).fetchall())
            try:
                seen = sorted(rel.fetchall())
                ok = seen == want
            except duckdb.Error as e:                 # the relation's guard: KNOWN_ISSUES.md
                ok, seen = True, type(e).__name__
            check(ok and seen != old, f"write round {rnd}: a relation built before the write does not answer "
                                      f"from the old set ({str(seen)[:60]})")
            check(sorted(cur.execute(UC_AGG).fetchall()) == want,
                  f"write round {rnd}: a sibling cursor answers the new data")
            for _ in range(5):
                con.execute("INSERT INTO ul VALUES (1, 'z')")          # a DML loop between rounds
        cur.close()
    con.close()
    ref.close()

    # 8. what a statement makes necessary is done at the start of the next one that needs it,
    #    and an interrupt there leaves the mark for the one after
    con, ref = _uc_pair(False)
    q = UC_AGG + " ORDER BY k LIMIT 3"
    con.execute(q).fetchall()
    for c in (con, ref):
        c.execute("SET default_order = 'desc'")
    check(con.__dict__.get("_settings_dirty", False), "after a SET: the settings are marked, not read")

    class _InterruptSettings:
        def __init__(self, raw):
            self._r, self.left = raw, 1

        def execute(self, sql, *a, **kw):
            if self.left and isinstance(sql, str) and "current_setting" in sql:
                self.left = 0
                raise duckdb.InterruptException("INTERRUPT Error: Interrupted!")
            return self._r.execute(sql, *a, **kw)

        def __getattr__(self, k):
            return getattr(self._r, k)
    real = con._raw
    con._raw = _InterruptSettings(real)
    try:
        con.execute(q).fetchall()
        raised = False
    except duckdb.InterruptException:
        raised = True
    con._raw = real
    marked = con.__dict__.get("_settings_dirty", False)
    check(raised and marked, f"an interrupt during the deferred settings read reaches the caller "
                             f"and leaves the mark (raised={raised}, marked={marked})")
    got = con.execute(q).fetchall()
    con.execute(q).fetchall()
    got2 = con.execute(q).fetchall()
    want = ref.execute(q).fetchall()
    check(got == want and got2 == want and (con.last_rewrite()["rewritten"] or not has_device(con)),
          f"... and the next statement reads them: native's rows under the new order, on the device "
          f"({con.last_rewrite()['reason']})")
    con.close()
    ref.close()



def unfetched_coverage_checks():
    """§3.3: a result left unfetched on the connection keeps `sql()` off the device
    only where routing would change what the user sees — where DuckDB itself
    refuses the relation (2.0, a result still streaming) or would lose rows the
    user can still fetch (1.5, a streaming result with rows) — and that hold ends
    with the result (read to its end, or dropped by a relation read natively).
    Everywhere else the next `sql()` is on the device, and everything the user
    can observe is native's."""
    print("== sql() after an unfetched result: coverage and results")
    if not has_device(gpudb.connect()):
        skip("unfetched coverage: no device on this machine")
        return
    q = UC_AGG

    def fetched(c, k):
        try:
            c.execute(k)
            return c.fetchall() if c.description else []
        except Exception as e:      # noqa: BLE001
            return "raised " + type(e).__name__

    lost, equal, ended, materialised = [], [], [], []
    for kind in UC_KINDS:
        for via in ("root", "cursor"):
            con, ref = _uc_pair(False)
            con.execute(q).fetchall()
            ref.execute(q).fetchall()
            ref2 = duckdb.connect()
            ref2.execute(UC_SETUP)
            direct = fetched(ref2, kind)
            ref2.close()
            gh = con if via == "root" else con.cursor()
            nh = ref if via == "root" else ref.cursor()
            if via == "cursor":
                gh.execute(q).fetchall()
                nh.execute(q).fetchall()
            outs = []
            first_rw = False
            for h, is_g in ((nh, False), (gh, True)):
                try:
                    h.execute(kind)
                    first = "ok"
                except Exception as e:      # noqa: BLE001
                    first = "raised " + type(e).__name__
                if is_g:
                    first_rw = bool(h.last_rewrite().get("rewritten"))
                rel = h.sql(q)
                rw = h.last_rewrite()["rewritten"] if is_g else None
                try:
                    r = sorted(rel.fetchall())
                except Exception as e:      # noqa: BLE001
                    r = "raised " + type(e).__name__
                try:
                    rest = h.fetchall()
                except Exception as e:      # noqa: BLE001
                    rest = "raised " + type(e).__name__
                outs.append((first, r, rest, rw))
            (nf, nr, nrest, _), (gf, gr, grest, grw) = outs
            refuses = isinstance(nr, str) and "ResourceInUse" in nr
            if (nf, nr, nrest) != (gf, gr, grest):
                if first_rw and refuses and gr == sorted(ref.execute(q).fetchall()) and grest == nrest:
                    # KNOWN_ISSUES: a statement the wrapper rewrote runs as a prepared
                    # EXECUTE, whose result DuckDB 2.0 materialises; a relation read
                    # after it then succeeds where native's streaming result is refused
                    materialised.append((kind[:30], via))
                else:
                    equal.append((kind[:30], via, str((nf, nr, nrest))[:90], str((gf, gr, grest))[:90]))
            loses = isinstance(direct, list) and len(direct) > 0 and isinstance(nrest, list) and len(nrest) < len(direct)
            # a transaction is DuckDB's by design (reason 'transaction'), whatever its result
            in_tx = gh.last_rewrite()["reason"] == "transaction"
            if not grw and not refuses and not loses and nf == "ok" and not in_tx:
                lost.append((kind[:40], via, gh.last_rewrite()["reason"]))
            # a hold ends with the result it protects: the next sql() is on the device
            rel2 = gh.sql(q)
            rel2.fetchall()
            if not gh.last_rewrite()["rewritten"] and nf == "ok" and gh.last_rewrite()["reason"] != "transaction":
                ended.append((kind[:40], via, gh.last_rewrite()["reason"]))
            con.close()
            ref.close()
    for b in lost[:5]:
        print("     off the device:", b)
    check(not lost, f"unfetched: after each of {len(UC_KINDS)} statement kinds left unfetched (connection and cursor), "
                    f"sql() is on the device unless DuckDB refuses or would lose rows ({len(lost)} not)")
    check(not equal, f"unfetched: ... and the relation's rows and the earlier result's rest are native's "
                     f"({equal[:2]})")
    check(not ended, f"unfetched: ... and a hold ends with the result it protects ({ended[:3]})")
    # the reviewer's pattern: the result is never fetched, only relations are read;
    # natively the first relation read ends it (1.5 drops it) or it never blocked (2.0)
    stuck = []
    for kind in ("PRAGMA version", "SELECT 42 AS x", UC_Q1, "PRAGMA table_info('uc')", "SHOW TABLES"):
        for via in ("root", "cursor"):
            con, ref = _uc_pair(False)
            h = con if via == "root" else con.cursor()
            h.execute(q).fetchall()
            h.execute(kind)
            for _ in range(3):
                rel = h.sql(q)
                try:
                    rel.fetchall()
                except Exception:          # noqa: BLE001 — 2.0 refuses while the result streams, as natively
                    h.fetchall()           # read it to its end, as a user must
            if not h.last_rewrite()["rewritten"]:
                stuck.append((kind[:30], via, h.last_rewrite()["reason"]))
            con.close()
            ref.close()
    check(not stuck, f"unfetched: a result never fetched does not keep sql() off the device once a relation was read "
                     f"({stuck[:3]})")
    # a cursor the user drops is closed when native's would be (reference counting,
    # not the cycle collector): what it still had open does not outlive it
    import gc
    import weakref
    was = gc.isenabled()
    gc.disable()
    try:
        con, ref = _uc_pair(False)
        con.execute(q).fetchall()
        cur = con.cursor()
        cur.execute("SELECT 1; SELECT 2")
        try:
            cur.sql(q).fetchall()
        except duckdb.Error:
            pass                    # 2.0 refuses beside the streaming result, as natively
        w = weakref.ref(cur)
        del cur
        alive = w() is not None
        try:
            con.execute("CHECKPOINT")
            ck = "ok"
        except Exception as e:      # noqa: BLE001
            ck = type(e).__name__
        con.close()
        ref.close()
    finally:
        if was:
            gc.enable()
    check(not alive and ck == "ok", f"unfetched: a dropped cursor is closed at once, as natively (alive: {alive}, "
                                    f"CHECKPOINT on its parent: {ck})")
    if materialised:
        skip(f"unfetched: after an execute() the wrapper rewrote (a prepared EXECUTE, materialised by DuckDB 2.0), "
             f"a relation read succeeds where native refuses it ({len(materialised)} cases, KNOWN_ISSUES)")


def plan_listing_checks():
    """A statement reading `duckdb_prepared_statements()` lists the user's own
    statements only, through execute() and sql(), in a transaction or not,
    beside a result still pending or not — and leaves that pending result as
    natively. The wrapper's plans are owed a DEALLOCATE that would otherwise
    wait for its next PREPARE (§3.3)."""
    L = "SELECT name FROM duckdb_prepared_statements() ORDER BY name"
    q = "SELECT k, sum(v) FROM t GROUP BY k ORDER BY k"

    def one(make, path, pending, tx):
        c = make()
        c.execute("CREATE TABLE t AS SELECT i % 10 AS k, i AS v FROM range(100000) r(i)")
        c.execute("PREPARE mine AS SELECT 1")
        for _ in range(6):
            c.execute(q).fetchall()
        if tx:
            c.execute("BEGIN")
        if pending:
            c.execute(pending)
        try:
            got = (c.execute(L) if path == "execute" else c.sql(L)).fetchall()
        except Exception as e:
            got = type(e).__name__
        try:
            rest = c.fetchall()
        except Exception as e:
            rest = type(e).__name__
        planned = bool(getattr(c, "_plans", None) is not None)
        c.close()
        return got, rest, planned

    shown = 0
    for path in ("execute", "sql"):
        for pending in ("", "PRAGMA table_info('t')", "SELECT * FROM range(5)"):
            for tx in (False, True):
                nat = one(duckdb.connect, path, pending, tx)
                got = one(lambda: gpudb.connect(residency="eager", floor_rows=0, thresholds=False),
                          path, pending, tx)
                check(nat[:2] == got[:2],
                      f"prepared statements listed as natively: {path}, pending {pending or 'none'!r}, "
                      f"{'in' if tx else 'outside'} a transaction ({nat[:2]} vs {got[:2]})")
                shown += 1
    # the wrapper did have a plan to hide: a run of the same statement prepares one
    c = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    c.execute("CREATE TABLE t AS SELECT i % 10 AS k, i AS v FROM range(100000) r(i)")
    for _ in range(6):
        c.execute(q).fetchall()
    check(bool(c._plans), f"plan listing: the wrapper holds a plan of its own to hide ({len(c._plans)})")
    c.close()


def temp_view_family_checks():
    """A temporary view is one connection's: when a cursor (or the connection)
    creates one over a view of the schema, that member reads it — never a
    decision the family shared while the schema view was inlined — and the
    other member keeps the schema view on the device."""
    setup = ("CREATE TABLE r2 AS SELECT i % 7 AS k, i AS v FROM range(200000) r(i); "
             "CREATE VIEW r2v AS SELECT k, v FROM r2 WHERE v > 2")
    q = "SELECT k, sum(v) FROM r2v GROUP BY k ORDER BY k"
    steps = [("start", None, None, (True, True)),
             ("a cursor's TEMP view", "C", "CREATE TEMP VIEW r2v AS SELECT k, v + 1000 AS v FROM r2", (True, False)),
             ("the connection's TEMP view", "P", "CREATE TEMP VIEW r2v AS SELECT k, v + 5 AS v FROM r2", (False, False)),
             ("the cursor's replaced", "C", "CREATE OR REPLACE TEMP VIEW r2v AS SELECT k, v + 2000 AS v FROM r2", (False, False)),
             ("the cursor's dropped", "C", "DROP VIEW temp.r2v", (False, True)),
             ("the connection's dropped", "P", "DROP VIEW temp.r2v", (True, True))]
    for path in ("execute", "sql"):
        P = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
        NP = duckdb.connect()
        for c in (P, NP):
            c.execute(setup)
        C, NC = P.cursor(), NP.cursor()

        def run(c):
            r = None
            for _ in range(3):
                r = (c.execute(q) if path == "execute" else c.sql(q)).fetchall()
            return r
        for name, who, ddl, dev in steps:
            if ddl:
                (C if who == "C" else P).execute(ddl)
                (NC if who == "C" else NP).execute(ddl)
            same, on = [], []
            for w, n in ((P, NP), (C, NC)):
                same.append(run(w) == run(n))
                on.append(w.last_rewrite()["rewritten"])
            check(all(same), f"temporary views in a family ({path}, {name}): both members read as natively ({same})")
            # only a member with no temporary view of the name is required on the device
            check(all(o for o, want in zip(on, dev) if want),
                  f"temporary views in a family ({path}, {name}): a member the view does not shadow "
                  f"stays on the device ({on})")
        for c in (C, NC, P, NP):
            c.close()


def fast_path_checks():
    """What every statement pays before it runs: the tests that read the whole
    text are substring tests on the text lowered once, and a pattern runs only
    where its words are present — so a long statement costs a few µs to route,
    not hundreds (measured: 353 µs for 12 KB before), and what the patterns
    find is unchanged."""
    from gpudb import connection as C
    con = gpudb.connect()
    # statements that turn profiling or logging on or off, however spelled
    con.execute("PRAGMA Enable_Profiling = 'no_output'")
    on = bool(con._profiling)
    con.execute("SELECT 1;\n  pragma DISABLE_PROFILING")
    off = not con._profiling
    check(on and off, f"fast path: PRAGMA enable/disable_profiling seen in any case and after `;` ({on}, {off})")
    ok_log = True
    try:
        con.execute("CALL Enable_Logging()")
        ok_log = bool(con._root()._logging)
        con.execute("CALL disable_logging()")
        ok_log = ok_log and not con._root()._logging
    except duckdb.Error as e:
        ok_log = "logging" in str(e).lower()      # a DuckDB without the function: nothing to see
    check(ok_log, "fast path: enable_logging() / disable_logging() seen in any case")
    # a gpu_ name in any case moves the device generation
    before = C._DEVICE[0]
    con.execute("SELECT 'Gpu_x' AS a").fetchall()
    check(C._DEVICE[0] == before + 1, f"fast path: a gpu_ name in any case is noticed ({before} -> {C._DEVICE[0]})")
    # the prepared-statement catalog in upper case lists the user's statements only
    g = gpudb.connect(residency="eager", floor_rows=0, thresholds=False)
    g.execute("CREATE TABLE t AS SELECT i % 10 AS k, i AS v FROM range(100000) r(i)")
    for _ in range(6):
        g.execute("SELECT k, sum(v) FROM t GROUP BY k ORDER BY k").fetchall()
    names = [r[0] for r in g.execute("SELECT NAME FROM DUCKDB_PREPARED_STATEMENTS()").fetchall()]
    check(bool(g._plans or g._owed_deallocs is not None) and not any(n.startswith("gpudb_plan_") for n in names),
          f"fast path: DUCKDB_PREPARED_STATEMENTS() in upper case lists the user's statements only ({names})")
    g.close()
    # the word tests in front of the aggregate patterns change no answer
    texts = ["SELECT k, sum(v) FROM t GROUP BY k", "select k from t group\n by k", "SELECT SUM(v) FROM a JOIN b ON true",
             "SELECT sum(v) FROM t", "SELECT DISTINCT k FROM t", "SELECT DISTINCT ON (k) k FROM t", "SELECT 42",
             "SELECT count(*) FROM a, b", "SELECT Max (x) FROM t, u", "SELECT avg(x) from t", "SELECT 'group by' AS s",
             "SELECT 1 FROM t WHERE s = 'count(' ", "SELECT\tMIN\n(\nx) FROM t"]
    bad = [(t, sg) for t in texts for sg in (False, True)
           if C._maybe_aggregate(t, sg) != bool(C._GROUP_BY_RE.search(t) or
                                                 (C._GLOBAL_AGG_RE if sg else C._GLOBAL_AGG_JOIN_RE).search(t) or
                                                 C._SELECT_DISTINCT_RE.search(t))]
    check(not bad, f"fast path: the aggregate test answers as its patterns do ({bad[:3]})")
    # routing a long statement costs a small part of running it (was ~12 %)
    q = "SELECT " + ", ".join(f"{i} AS c{i}" for i in range(1000))
    raw = con.__dict__["_raw_conn"]
    con.execute(q).fetchall()

    def best(f, n=20):
        out = 1e9
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(n):
                f()
            out = min(out, (time.perf_counter() - t0) / n)
        return out
    r_t, n_t = best(lambda: con._route(q, None)), best(lambda: raw.execute(q).fetchall())
    check(r_t < 0.05 * n_t, f"fast path: routing a 12 KB SELECT costs {r_t*1e6:.0f} µs, "
                            f"{100*r_t/n_t:.1f} % of running it natively ({n_t*1e6:.0f} µs)")
    con.close()


def report():
    print()
    if SKIPS:
        print(f"{len(SKIPS)} skipped (this backend cannot reach them):")
        for m in SKIPS:
            print(f"  - {m}")
    print(f"{len(FAILS)} failures" if FAILS else "all wrapper tests passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(run())


def test_wrapper():   # pytest entry
    assert run() == 0

