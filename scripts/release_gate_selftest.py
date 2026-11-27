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


def order_binding():
    print("== an ORDER BY name inside an expression that can bind a table column")
    found_cast = found_alias = 0
    # the generator's own hazard statements
    for st in S.generate_pairwise(1, max_statements=40000) + S.generate_random(1, 4000):
        o = (st.tags or {}).get("order", "")
        if not str(o).startswith("hazard"):
            continue
        m = str(o)[len("hazard"):]
        if m in ("cast", "neg", "qualified"):
            if st.alt_positions is None and not st.total:
                found_cast += 1
        elif m == "paren" and st.alt_positions is None and not st.total and "(" in st.sql(0).split(" ORDER BY ")[1]:
            found_alias += 1                  # a parenthesised name must keep the alias's judgement
    check(found_cast > 0, f"the generator marks such orders as not judged in order ({found_cast} statements)")
    check(found_alias == 0, f"... but never a parenthesised name, which binds the alias first ({found_alias} marked)")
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


if __name__ == "__main__":
    zero_sign()
    order_binding()
    baseline_backends()
    print(f"\n{len(FAILS)} failures" if FAILS else "\nall gate self-tests passed")
    sys.exit(1 if FAILS else 0)
