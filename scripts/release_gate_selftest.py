"""Self-tests of the release gate's own judgement (no extension needed):
    python3 scripts/release_gate_selftest.py
Each case is a comparison the gate must make one way and not the other."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from release_gate_lib import runner as R          # noqa: E402
from release_gate_lib import stmts as S           # noqa: E402
from release_gate_lib import report as P          # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def stmt(template, ordered=True, total=True, positions=None, alt=None):
    return S.Stmt(family="selftest", tags={}, template=template, lits=[(), ()], positions=positions,
                  total=total, ordered=ordered, alt_positions=alt)


def res(rows, text, desc):
    return R.Res("rows", rows, desc, text)


def zero_sign():
    print("== a zero's sign in DuckDB's text, where the grouping makes it arbitrary")
    desc = [("c_db", "DOUBLE"), ("n", "BIGINT")]
    rows = [(0.0, 3), (1.5, 2)]
    grouped = stmt("SELECT c_db, count(*) AS n FROM ft GROUP BY c_db ORDER BY 1", positions=[0])
    o, why = R.compare(grouped, res(rows, [("-0.0", "3"), ("1.5", "2")], desc),
                       res(rows, [("0.0", "3"), ("1.5", "2")], desc), False, None, False)
    check(o == R.PASS, f"GROUP BY over a DOUBLE: '-0.0' and '0.0' for one group are one answer ({o} {why})")
    plain = stmt("SELECT c_db, v AS n FROM ft ORDER BY 1, 2", positions=[0, 1])
    o, why = R.compare(plain, res(rows, [("-0.0", "3"), ("1.5", "2")], desc),
                       res(rows, [("0.0", "3"), ("1.5", "2")], desc), False, None, False)
    check(o == R.DIFF, f"no grouping: the sign DuckDB prints is the value's own, and differs ({o})")
    dtext = [("c_d", "DECIMAL(4,1)"), ("n", "BIGINT")]
    o, why = R.compare(grouped, res(rows, [("-0.0", "3"), ("1.5", "2")], dtext),
                       res(rows, [("0.0", "3"), ("1.5", "2")], dtext), False, None, False)
    check(o == R.DIFF, f"a DECIMAL column is not folded ({o})")
    o, why = R.compare(grouped, res(rows, [("-1.0", "3"), ("1.5", "2")], desc),
                       res(rows, [("1.0", "3"), ("1.5", "2")], desc), False, None, False)
    check(o == R.DIFF, f"only a zero's sign is folded, never another value's ({o})")



def equal_values():
    print("== values DuckDB holds equal and prints differently: only a group's representative")
    import duckdb
    import random
    ver = duckdb.__version__
    dd = [("c_db", "DOUBLE"), ("s", "DOUBLE")]
    g = stmt("SELECT c_db, sum(d) AS s FROM ft GROUP BY c_db ORDER BY 1", positions=[0])
    # typed: the representative's sign is DuckDB's choice, a sum's is not
    o, _ = R.compare(g, res([(-0.0, 1.0)], None, dd), res([(0.0, 1.0)], None, dd), False, None, False)
    check(o == R.PASS, f"typed: a grouped DOUBLE key -0.0 / 0.0 is one answer ({o})")
    o, _ = R.compare(g, res([(1.0, -0.0)], None, dd), res([(1.0, 0.0)], None, dd), False, None, False)
    check(o == R.DIFF, f"typed: ... but a sum's sign is determined and compared exactly ({o})")
    nan, mnan = float("nan"), -float("nan")
    o, _ = R.compare(g, res([(mnan, 1.0)], ["-nan", "1.0"] and [("-nan", "1.0")], dd),
                     res([(nan, 1.0)], [("nan", "1.0")], dd), False, None, False)
    check(o == R.PASS, f"a grouped NaN key: -nan / nan are one group ({o})")
    o, _ = R.compare(g, res([(1.0, mnan)], None, dd), res([(1.0, nan)], None, dd), False, None, False)
    check(o == R.DIFF, f"... a sum's NaN sign is compared exactly ({o})")
    m = stmt("SELECT min(c_db) AS c_db, max(c_db) AS s FROM ft", positions=None)
    o, _ = R.compare(m, res([(-0.0, 0.0)], [("-0.0", "0.0")], dd), res([(0.0, -0.0)], [("0.0", "-0.0")], dd),
                     False, None, False)
    check(o == R.PASS, f"min / max over -0.0 and 0.0: either spelling ({o})")
    p = stmt("SELECT c_db, d AS s FROM ft ORDER BY 1, 2", positions=[0, 1])
    o, _ = R.compare(p, res([(-0.0, 1.0)], None, dd), res([(0.0, 1.0)], None, dd), False, None, False)
    check(o == R.DIFF, f"a plain projection: -0.0 is the stored value and compared exactly ({o})")
    # INTERVAL: `1 month` and `30 days` are equal on every version
    di = [("c_iv", "INTERVAL"), ("n", "BIGINT")]
    td = __import__("datetime").timedelta(days=30)
    gi = stmt("SELECT c_iv, count(*) AS n FROM ft GROUP BY c_iv ORDER BY 1", positions=[0])
    o, _ = R.compare(gi, res([(td, 3)], [("1 month", "3")], di), res([(td, 3)], [("30 days", "3")], di),
                     False, None, False)
    check(o == R.PASS, f"a grouped INTERVAL key printed `1 month` / `30 days`: one answer ({o})")
    o, _ = R.compare(gi, res([(td, 3)], [("1 month", "3")], di), res([(td, 3)], [("31 days", "3")], di),
                     False, None, False)
    check(o == R.DIFF, f"... `31 days` is another value ({o})")
    pi = stmt("SELECT c_iv, v AS n FROM ft ORDER BY 1, 2", positions=[0, 1])
    o, _ = R.compare(pi, res([(td, 3)], [("1 month", "3")], di), res([(td, 3)], [("30 days", "3")], di),
                     False, None, False)
    check(o == R.DIFF, f"... and a plain projection's INTERVAL text is compared exactly ({o})")
    k2 = R.interval_key(R.interval_parts("1 month -1 day"), "2.0.1") == R.interval_key(R.interval_parts("29 days"), "2.0.1")
    k1 = R.interval_key(R.interval_parts("1 month -1 day"), "1.5.6") == R.interval_key(R.interval_parts("29 days"), "1.5.6")
    check(k2 and not k1, f"`1 month -1 day` = `29 days` on 2.x, not on 1.x, as DuckDB compares ({k2}, {k1})")
    # the normaliser against DuckDB's own `=`, on its own text, for random pairs
    c = duckdb.connect()
    rng = random.Random(7)
    vals = []
    for _ in range(300):
        mo, d, h = rng.choice([0, 0, 1, -1, 2, 12]), rng.choice([0, 30, -30, 1, -1, 29, 31, 60]), rng.choice(
            [0, 24, -24, 12, 36, 720, -1])
        vals.append(f"INTERVAL '{mo} months {d} days {h} hours'")
    pairs = [(rng.choice(vals), rng.choice(vals)) for _ in range(600)] + [(v, v) for v in vals[:20]]
    bad = []
    for a, b in pairs:
        ta, tb, eq = c.execute(f"SELECT CAST({a} AS VARCHAR), CAST({b} AS VARCHAR), {a} = {b}").fetchone()
        pa, pb = R.interval_parts(ta), R.interval_parts(tb)
        mine = pa is not None and pb is not None and R.interval_key(pa, ver) == R.interval_key(pb, ver)
        if mine != eq or pa is None or pb is None:
            bad.append((ta, tb, eq, mine))
    check(not bad, f"INTERVAL equality read off DuckDB's text agrees with DuckDB's `=` on {len(pairs)} pairs "
                   f"(DuckDB {ver}) {bad[:3]}")
    # NOCASE collation: a grouped string's spelling, only under the collation
    ds = [("c_s", "VARCHAR"), ("n", "BIGINT")]
    gs = stmt("SELECT c_s, count(*) AS n FROM ft GROUP BY c_s ORDER BY 2", positions=[1])
    o, _ = R.compare(gs, res([("A", 3)], [("A", "3")], ds), res([("a", 3)], [("a", "3")], ds), False, None, True)
    check(o == R.PASS, f"under NOCASE a grouped string's case is DuckDB's choice ({o})")
    o, _ = R.compare(gs, res([("A", 3)], [("A", "3")], ds), res([("a", 3)], [("a", "3")], ds), False, None, False)
    check(o == R.DIFF, f"... and without the collation it is compared exactly ({o})")


def order_binding():
    print("== an ORDER BY name inside an expression that can bind a table column")
    found_cast = found_alias = 0
    # the generator's own hazard statements
    for st in S.generate_pairwise(1, max_statements=40000) + S.generate_random(1, 4000):
        o = (st.tags or {}).get("order", "")
        if not str(o).startswith("hazard"):
            continue
        m = str(o)[len("hazard"):]
        if m in ("cast", "neg", "qualified", "paren"):
            if st.order_free and not st.total:
                found_cast += 1
        elif m == "paren" and st.order_free and not st.alt_positions:
            found_alias += 1                  # a parenthesised name keeps the alias's reading beside the other
    check(found_cast > 0, f"the generator marks such orders as not judged in order ({found_cast} statements)")
    check(found_alias == 0, f"... and keeps the alias's reading where there is one ({found_alias} without it)")
    # the measured case itself
    nat = [(1,), (3,), (2,)]
    got = [(2,), (1,), (3,)]
    st = stmt("SELECT DISTINCT c_d383 AS x FROM ft ORDER BY CAST(x AS VARCHAR)", total=False, positions=None, alt=None)
    o, why = R.compare(st, res(nat, None, [("x", "DECIMAL(38,3)")]), res(got, None, [("x", "DECIMAL(38,3)")]),
                       False, None, False)
    check(o == R.AMBIG, f"same rows in another order, the order not determined by the outputs: native-ambiguous ({o} {why})")
    o, why = R.compare(st, res(nat, None, [("x", "DECIMAL(38,3)")]), res([(1,), (3,)], None, [("x", "DECIMAL(38,3)")]),
                       False, None, False)
    check(o == R.DIFF, f"... and other rows are still a difference ({o})")
    st2 = stmt("SELECT c_s AS k7, count(*) FROM ft GROUP BY c_s ORDER BY k7", total=True, positions=None, alt=[[0]])
    o, why = R.compare(st2, res([("a", 1), ("b", 2)], None, [("k7", "VARCHAR"), ("n", "BIGINT")]),
                       res([("b", 2), ("a", 1)], None, [("k7", "VARCHAR"), ("n", "BIGINT")]), False, None, False)
    check(o == R.DIFF, f"a bare alias still orders by its output: out of order is a difference ({o})")
    # under a LIMIT such an order picks any rows of the full answer (measured:
    # 5a5983571f8e, SELECT DISTINCT kb AS v, k300, c_ti ... LIMIT 5)
    st3 = stmt("SELECT DISTINCT kb AS v, c_ti FROM ft ORDER BY CAST(v AS VARCHAR) LIMIT 2", total=False,
               positions=None, alt=None)
    st3.limit_free, st3.order_free = "SELECT DISTINCT kb AS v, c_ti FROM ft ORDER BY CAST(v AS VARCHAR)", True
    d3 = [("v", "SMALLINT"), ("c_ti", "TINYINT")]
    full = res([(0, 1), (0, 2), (0, 3), (1, 1)], None, d3)
    o, why = R.compare(st3, res([(0, 1), (0, 2)], None, d3), res([(0, 3), (1, 1)], None, d3), False, full, False)
    check(o == R.AMBIG, f"a LIMIT under such an order: other rows of the full answer are native-ambiguous ({o} {why})")
    o, why = R.compare(st3, res([(0, 1), (0, 2)], None, d3), res([(0, 1), (9, 9)], None, d3), False, full, False)
    check(o == R.DIFF, f"... and a row not in the full answer is a difference ({o})")
    # the parenthesised alias over ties at a LIMIT (5a5983571f8e on 2.0.0, where
    # native itself gave other rows of the tie run to run): judged under both readings
    st4 = stmt("SELECT DISTINCT kb AS v, k300, c_ti FROM ft ORDER BY (v) LIMIT 2", total=False,
               positions=None, alt=[[0]])
    st4.limit_free, st4.order_free = "SELECT DISTINCT kb AS v, k300, c_ti FROM ft ORDER BY (v)", True
    d4 = [("v", "SMALLINT"), ("k300", "INTEGER"), ("c_ti", "TINYINT")]
    full4 = res([(0, 174, 3), (0, 211, -3), (0, None, None), (0, None, -128), (1, 5, 5)], None, d4)
    o, why = R.compare(st4, res([(0, 174, 3), (0, 211, -3)], None, d4), res([(0, None, None), (0, None, -128)], None, d4),
                       False, full4, False)
    check(o == R.AMBIG, f"ties at a LIMIT under (v): other rows of the tie are native-ambiguous ({o} {why})")
    o, why = R.compare(st4, res([(0, 174, 3), (0, 211, -3)], None, d4), res([(0, 174, 3), (7, 7, 7)], None, d4),
                       False, full4, False)
    check(o == R.DIFF, f"... and a row native's full answer does not hold is a difference ({o})")
    st5 = stmt("SELECT DISTINCT kb AS v, c_ti FROM ft ORDER BY (v)", total=False, positions=None, alt=[[0]])
    st5.order_free = True
    o, why = R.compare(st5, res([(0, 1), (1, 1)], None, d3), res([(1, 1), (0, 1)], None, d3), False, None, False)
    check(o == R.AMBIG, f"without a LIMIT, the same rows under the table column's reading stand ({o} {why})")
    o, why = R.compare(st5, res([(0, 1), (1, 1)], None, d3), res([(0, 1), (1, 2)], None, d3), False, None, False)
    check(o == R.DIFF, f"... other rows do not ({o})")


def _rec(sid, outcome, ver, backend, sql="SELECT 1"):
    return {"sid": sid, "mode": "eager", "family": "random", "outcome": outcome, "duckdb": ver, "backend": backend,
            "tags": {}, "lits": [], "sql": sql, "sql_rerun": sql,
            "runs": [{"label": "first", "outcome": outcome, "sql": sql}] if outcome in P.FAIL else None}


def baseline_backends():
    print("\n-- a baseline serves several backends")
    import json
    import subprocess
    import tempfile
    # legacy entries (flat lists, as committed before the per-backend form): METAL only
    base = {"areas": {}, "entries": {
        "a": {"area": "x", "mode": "eager", "outcome": "DIFFERENT", "sql": "A", "duckdb": ["1.5.6", "2.0.1"],
              "backend": ["METAL"]},
        "b": {"area": "x", "mode": "eager", "outcome": "DIFFERENT", "sql": "B", "duckdb": ["2.0.1"],
              "backend": ["METAL"]},
        "c": {"area": "x", "mode": "eager", "outcome": "DIFFERENT", "sql": "C", "duckdb": ["2.0.1"],
              "backend": ["METAL"]}}}
    cuda = [P.ResultRecord(_rec("a", "DIFFERENT", "2.0.1", "CUDA")),    # fails on both
            P.ResultRecord(_rec("b", "pass", "2.0.1", "CUDA")),         # fails on METAL only
            P.ResultRecord(_rec("d", "RAISED", "2.0.1", "CUDA")),       # fails on CUDA only
            P.ResultRecord(_rec("e", "pass", "2.0.1", "CUDA"))]
    new, known, stale, stale_flaky, not_run = P.check_baseline(base, cuda, "2.0.1", "CUDA")
    check({r.sid for r in new} == {"a", "d"} and not known,
          f"on CUDA an entry listed only for METAL is not matched: NEW {sorted(r.sid for r in new)}")
    check(not stale and not not_run,
          f"... and STALE / listed-but-not-run are per backend (STALE {len(stale)}, not run {len(not_run)})")
    metal = [P.ResultRecord(_rec("a", "DIFFERENT", "2.0.1", "METAL")), P.ResultRecord(_rec("b", "pass", "2.0.1", "METAL"))]
    new, known, stale, _, not_run = P.check_baseline(base, metal, "2.0.1", "METAL")
    check(not new and [r.sid for r in known] == ["a"] and [s_ for s_, _ in stale] == ["b"] and not_run == ["c"],
          "on METAL the same entries are known-open, STALE and not run as before")
    others, fh, ph = P.backend_differences(base, cuda, "2.0.1", "CUDA")
    check(others == ["METAL"] and [r.sid for r, _ in fh] == ["d"] and [r.sid for r, _ in ph] == ["b"],
          f"backend differences: fails only on CUDA {[r.sid for r, _ in fh]}, passes on CUDA but fails on METAL "
          f"{[r.sid for r, _ in ph]}")
    with tempfile.TemporaryDirectory() as td:
        bp, rp = os.path.join(td, "base.json"), os.path.join(td, "cuda.jsonl")
        json.dump(base, open(bp, "w"))
        with open(rp, "w") as f:
            for r in ("a", "DIFFERENT"), ("b", "pass"), ("d", "RAISED"), ("e", "pass"):
                f.write(json.dumps(_rec(r[0], r[1], "2.0.1", "CUDA")) + "\n")
        gate = os.path.join(os.path.dirname(os.path.abspath(__file__)), "release_gate.py")
        p = subprocess.run([sys.executable, gate, "--merge-baseline", bp, "--from", rp],
                           capture_output=True, text=True)
        check(p.returncode == 1 and "BACKEND DIFFERENCES" in p.stdout,
              f"--merge-baseline prints backend differences loudly and exits 1 (exit {p.returncode})")
        m = json.load(open(bp))["entries"]
        on = {k: P.entry_on(v) for k, v in m.items()}
        check(on.get("a") == {"CUDA": ["2.0.1"], "METAL": ["1.5.6", "2.0.1"]},
              f"... an entry failing on both lists both, each with its own versions ({on.get('a')})")
        check(on.get("b") == {"METAL": ["2.0.1"]} and on.get("d") == {"CUDA": ["2.0.1"]} and "e" not in on,
              f"... METAL-only and CUDA-only failures stay on their own backend ({on.get('b')}, {on.get('d')})")
        check(on.get("c") == {"METAL": ["2.0.1"]}, "... an entry the CUDA file did not run is left as it was")
        new, known, *_ = P.check_baseline(json.load(open(bp)), [P.ResultRecord(_rec("a", "DIFFERENT", "1.5.6", "CUDA"))],
                                          "1.5.6", "CUDA")
        check([r.sid for r in new] == ["a"],
              "... and a version listed for METAL only is not matched on CUDA (no cross product of the lists)")
        p = subprocess.run([sys.executable, gate, "--merge-baseline", bp, "--from", rp], capture_output=True, text=True)
        check(p.returncode == 0 and "BACKEND DIFFERENCES" not in p.stdout and "(recorded)" in p.stdout,
              f"... merging the same file again: the differences are recorded, listed, not failed on (exit {p.returncode})")
        mb = json.load(open(bp))
        lines = []
        nd = P.print_backend_differences(*P.backend_differences(mb, [P.ResultRecord(_rec("d", "pass", "2.0.1", "METAL")),
                                                                     P.ResultRecord(_rec("b", "DIFFERENT", "2.0.1", "METAL"))],
                                                                "2.0.1", "METAL"), "2.0.1", "METAL", out=lines.append,
                                         base=mb)
        check(nd == 0, f"... and a METAL run does not fail on a recorded CUDA-only defect ({nd})")
        with open(rp, "w") as f:
            f.write(json.dumps(_rec("a", "pass", "2.0.1", "CUDA")) + "\n")
            f.write(json.dumps(_rec("b", "pass", "1.5.6", "CUDA")) + "\n")
        p = subprocess.run([sys.executable, gate, "--merge-baseline", bp, "--from", rp], capture_output=True, text=True)
        check(p.returncode != 0 and "one DuckDB version and backend" in (p.stdout + p.stderr),
              "... a results file mixing versions is refused")


def coverage_assertion():
    print("\n-- a statement that must have been rewritten")
    from release_gate_lib import modes as M
    st = stmt("SELECT k7, count(*) FROM ft GROUP BY k7 ORDER BY k7", positions=[0])
    p = M.R2Protocol("r2-unfetched", "execute", 0.0, None)
    for clean, lr, allowed, want in ((True, {"rewritten": False, "reason": "pending"}, (), R.DIFF),
                                     (True, {"rewritten": False, "reason": "pending"}, ("pending",), R.PASS),
                                     (True, {"rewritten": True, "reason": ""}, (), R.PASS),
                                     (False, {"rewritten": False, "reason": "threshold"}, (), R.PASS)):
        res = M.StmtResult(st.sid("x"), "x", st)
        p._coverage(res, "t", st.sql(0), clean, lr, allowed)
        check(res.outcome == want, f"coverage: clean={clean} {lr['reason'] or 'rewritten'} allowed={allowed} -> "
                                   f"{res.outcome}")


if __name__ == "__main__":
    zero_sign()
    equal_values()
    order_binding()
    baseline_backends()
    coverage_assertion()
    print(f"\n{len(FAILS)} failures" if FAILS else "\nall gate self-tests passed")
    sys.exit(1 if FAILS else 0)
