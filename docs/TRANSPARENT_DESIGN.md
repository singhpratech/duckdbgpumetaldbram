# v0.7 — transparent GPU execution (design)

Written 2026-09-01, revised 2026-09-03 after an adversarial review and a
first implementation spike, and kept in step with the code since. Companion
to `GROUPBY_RESIDENT_DESIGN.md` (v0.6). How the Linux release asset is built
so that it loads on older distributions is in
[CI_RECIPES.md](CI_RECIPES.md).

## 0. Two rules

**Rule 1 — never slower.** With gpudb loaded, a query is never slower than the
same query without it. Not on average: per query, per shape, per size, on
both backends. This is enforced by a benchmark gate (§9.3) that times every
shape the rewrite can produce against native on every release; a single row
under 1.0× blocks the release.

The one bounded exception, decided 2026-09-03: the wrapper cannot know
native's time before running a statement, so the **first sighting** of a new
statement template over a table of interest pays the parse round trip once
(0.12 ms measured, §3.2). The wrapper only parses statements that name a
table above the §9.1 floor, where native takes at least 50× the round trip,
so the one-time loss is under 2% of a single query; every later execution of
that template pays nothing. Tables below the floor are never parsed and are
therefore never slower. The gate carries the first-sighting row (§9.1) and
the bound is stated in the README.

**Rule 2 — never different.** A rewritten query returns exactly what native
returns: same rows, same order where native guarantees one, same column
names, same column types. Where the v0.6 resident operators and native
DuckDB differ today (NULLs, overflow, DECIMAL, output types), v0.7 makes the
device **exact** rather than falling through around the difference. Falling
through is allowed for shapes we do not handle yet; it is not allowed as a
way to avoid handling a shape correctly. Where exactness against native is
not definable (DOUBLE sums, §4.7) the shape is not rewritten.

The one documented gap, decided 2026-09-03: a writer on a **connection the
wrapper did not open** — another process, or a raw `duckdb.connect()` in
the same process — that changes values without changing the row count is
invisible to the wrapper and to the in-statement row-count check (§5.4).
DuckDB's single-writer rule already excludes the other-process case when the
wrapper's process holds the write lock, so the requirement is: the wrapper
opens the database read-write (the default) and every connection to that
database in the process is opened through the wrapper; anything else is
unsupported and stated in KNOWN_ISSUES.

The end state a user sees:

```python
import gpudb                      # pip package: DuckDB + the gpudb extension + the rewrite
con = gpudb.connect()             # same surface as duckdb.connect
con.sql("SELECT l_orderkey, sum(l_quantity) FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 300")
# their existing SQL, unchanged, gets faster where it can; native otherwise.
```

In the DuckDB CLI the explicit `gpu_*` functions remain the interface (§3.5).
No new function names to learn on the transparent path, no cast to BIGINT.
The v0.6 functions stay available as the explicit form and as the rewrite
targets.

## 1. What is being built

Five pieces, in dependency order:

| # | Piece | Why it exists |
|---|---|---|
| A | **Parser-level rewrite through the C API** (§3): DuckDB's own `json_serialize_sql` / `json_deserialize_sql` plus a pure `gpu_rewrite_ast` function in the extension, driven by a thin client wrapper | no C++ API, no DuckDB-version coupling, nothing that can break the base extension |
| B | **Exactness on the device** (§4): NULL-aware resident columns, 128-bit sums, DECIMAL as scaled integers, packed multi-column keys, native output types | rule 2 without fall-through |
| C | **Automatic residency** (§5): the wrapper decides what to keep on the device, uploads in the background, and invalidates on writes; the extension keys every set by table identity | rule 1 even on the first query; rule 2 across connections and catalogs |
| D | **The rewrite** (§6): `GROUP BY` with `WHERE`, `HAVING`, `ORDER BY … LIMIT`, over resident columns, with a device-side predicate mask | the user-visible feature |
| E | **The gate** (§9): break-even sweeps, thresholds per backend, `transparent_gate.sh`, three-way parity | rules 1 and 2 mechanically |

Joins on the transparent path (§4.8, §4.13) are designed for here so nothing
in A–E had to be redone for them.

## 2. Plan shapes covered

```sql
SELECT k1 [, k2, k3], sum(v) | count(v) | count(*) | min(v) | max(v) | avg(v)
FROM t [[INNER] JOIN d ON t.fk = d.key [JOIN ...]]      -- or: FROM t, d WHERE t.fk = d.key
[WHERE <predicate on columns of t, d, ...>]
GROUP BY k1 [, k2, k3]
[HAVING <agg> {> >= < <= = <>} <constant> [AND …]]
[ORDER BY <agg> | k [ASC|DESC] [NULLS FIRST|LAST]]
[LIMIT k]
```

- Keys: signed integer family, DATE, TIMESTAMP (all int64-representable), up
  to three of them packed into one 64-bit key when their ranges allow (§4.4),
  and VARCHAR through a dictionary when the column is low-cardinality enough
  that a dictionary is cheap and the collation is binary (§4.5). UBIGINT and
  HUGEINT keys are not int64-orderable and run native.
- `FROM`: one base table, or a join of base tables. An inner equi-join tree
  in which every join lands on a column that is unique in its table — the
  fact-to-dimension joins of a star or snowflake schema — is materialised on
  the device (§4.8). Any other INNER / LEFT join of base tables tied together
  by equalities — many-to-many, `USING`, composite or non-integer keys, extra
  `ON` predicates, self joins, keys or expressions that mix columns of several
  tables — is answered from an upload of the join's result (§4.13, Python
  wrapper). `A RIGHT JOIN B` is normalised to `B LEFT JOIN A` first (§4.21) and
  goes the same way. A derived table as a join input is folded in and then
  joined like any other input. `FULL` joins, `SEMI` / `ANTI` join syntax,
  `NATURAL` joins (`shape: … INNER NATURAL join`), a `USING` clause over a
  derived table that renamed the column (`shape: … JOIN ... USING`), cross
  products, and joins whose result is more than four times the largest table
  run native.
- No `GROUP BY` at all (`SELECT sum(x), count(*) FROM … WHERE …`) is its own
  device operator, a single fused pass with no key (§4.12): accepted over a
  join at any size, and over a single table above a measured row and
  predicate-term bound.
- Payloads: integer family, DECIMAL (§4.3); DATE / TIMESTAMP for `min`, `max`
  and `count` (days / microseconds on the device, typed on the way out).
  `count(DISTINCT x)`, one DISTINCT column per statement (§4.17).
- DATE / TIMESTAMP values include `infinity` / `-infinity` everywhere a
  temporal column reaches the device — key, WHERE, `min` / `max` / `count`,
  computed lanes, joins — and every plan that turns a device image back into a
  DATE / TIMESTAMP is drawn by the Python renderer (§4.25). A packed key whose
  zone map holds an infinity declines (`shape`, §4.4).
- A select-project-join derived table (or a single CTE) as the FROM is folded
  into the statement first (§4.16). DOUBLE/FLOAT payloads are not
  rewritten (§4.7); they stay available through the explicit `gpu_*` calls.
- Aggregates: `sum`, `count`, `count(*)`, `min`, `max`, `avg` (= sum/count,
  computed on the host from the two device results). Several aggregates over
  the same payload in one query are one device pass; aggregates over up to
  eight different payload columns share the mask and the grouping and add one
  reduce each (§4.9).
- `WHERE`: conjunctions of comparisons between a column of `t` and a
  constant, `IN (list)`, `BETWEEN`, `IS [NOT] NULL`. Evaluated on the device
  as a mask over the resident predicate columns (§4.6). Through the Python
  wrapper every other deterministic row-local conjunct — `OR`, `LIKE`, a
  function predicate, column-vs-column — is a computed BOOLEAN lane (§4.10);
  subqueries, correlated references and volatile functions run native.
- Expressions (§4.10, Python wrapper): a deterministic expression over the
  columns of one table may stand as an aggregate's argument
  (`sum(price * (1 - discount))`, `sum(CASE ...)`), as a GROUP BY key
  (`year(d)`, `substr(s, 1, 2)`, `a % 10`) and on the column side of a
  `WHERE` comparison.
- `HAVING`: any conjunction of aggregate-vs-constant comparisons (v0.6
  supports one; the `=`/`<>` cases and conjunctions are host-side over the
  device survivors until a kernel exists, which is still a device filter for
  the expensive comparison). Thresholds at a finer scale than the payload are
  rescaled exactly (§6 step 3).
- `ORDER BY agg LIMIT k`: device top-k, pushed only when the direction and
  NULL order are explicit in the tree or the connection's `default_order` /
  `default_null_order` have been read. The `ORDER BY` node itself is **never
  removed** from the tree: sorting an already-sorted group list is trivial
  and keeping it is what makes the direction, NULL order, VARCHAR ordering
  and session defaults native's problem, not ours.

  **Ties (§4.24).** `ORDER BY agg LIMIT k` is not a total order, and when
  groups share the ordering value the answer is not one answer. The device
  picks its k rows by its own rule; DuckDB picks by an order that depends on
  which thread finished which partition. Measured on TPC-H SF1
  (`SELECT l_orderkey, sum(l_quantity) qty FROM lineitem GROUP BY l_orderkey
  ORDER BY qty DESC LIMIT 5`, three groups tied at 320.00 for positions 4–5):
  plain DuckDB returned **5 different orderings and 3 different row SETS over
  20 runs** at `threads=16`, on 1.4.5 and 1.5.5 alike — deterministic only at
  `threads=1`. So there is nothing to reproduce and nothing to match; a tie is
  DuckDB's to choose, and the statement is handed back to it.

  The mechanism is inside the rewritten statement. The device is asked for
  **k + 1** rows instead of k, and the statement carries

  ```sql
  QUALIFY CASE WHEN rank() OVER w = row_number() OVER w OR rank() OVER w > k
               THEN TRUE ELSE error('GPUDB_TIES: …') END     -- w = (ORDER BY <agg> <dir>)
  ```

  `rank()` and `row_number()` differ on exactly the second and later member of
  a group of equal values, and `rank() > k` excludes the rows past the k-th,
  which no `LIMIT k` returns — so this raises when the k-th and (k+1)-th rows
  tie **and** when two rows inside the top k do (where the row set is right
  but the order is not). The wrapper answers the user's original statement on
  DuckDB when it sees `GPUDB_TIES` and reports `reason = "ties"`
  (`Connection._on_ties`); the shell footer reads
  `DuckDB (ties: two of the first 5 rows tie on qty, …)`.

  Cost with no tie: one extra row out of the device and two window functions
  over k + 1 rows — one window specification, so one pass. Measured on TPC-H
  SF1 (`l_partkey` top-5, round-robin against the pre-guard form so neither
  owns the device's clock state): **8.9 ms against 8.2 ms**, +0.4 ms of it the
  windows and the (k+1)-th row. `execute()` pays that and nothing else.

  `sql()` returns a lazy relation that is read after the call has returned,
  where a raise could not be answered, so it runs the guard on a side cursor
  first (`_guard_now`) — and for a pushed top-k the device pass IS the
  statement, so that is the whole statement a second time, not a `count(*)`
  like the staleness guard beside it. Paid on every call it would double the
  shape: 8.5 ms through `execute()` became 17.1 ms through `sql()`, against
  14.7–17.7 ms of native (the regression #164 shipped; docs/RESEARCH_NOTES.md,
  2026-09-20). So the verdict is **remembered** (`_ties_guard`): whether the
  first k ordering values tie is a function of the rendered statement — its
  tag, its lanes, its literals, its k — and of the data the resident set
  holds, and the device computes the top-k from that set rather than from the
  table. Neither can move without the sets being dropped, so the entry is
  dropped exactly where they are: `_invalidate_all` (any write, DDL, `SET`,
  `ATTACH` or foreign write the wrapper sees, from any cursor of the family),
  `_on_stale` (the row count moved under the set) and `_on_rewrite_error`. The
  statement's own `gpu_assert_rows` guard runs immediately before the verdict
  is read, so a row count that no longer matches the set has already raised. A
  *tie* verdict is never cached: it raises, and the template is measured-
  declined below, which is a stronger answer than a cache entry. From the
  second call on the guard costs a dict lookup, and `sql()` costs what
  `execute()` costs (8.7 ms against 8.6 ms, same statement, same session).

  **The fallback is a loss, and rule 1 is told so.** The tie is decided against
  the data on every execution, but a tie that does not go away would otherwise
  cost the device pass *and* DuckDB's run for ever — a dashboard's top-10 over
  a coarse measure ties every time, and the statement would be permanently
  slower than native with nothing looking at the arithmetic, which is rule 1's
  whole job. So the honest rewritten cost of a tied execution (device pass +
  the native run that followed) is compared against native alone, a comparison
  that can only go one way, and the template is measured-declined exactly as
  any losing template is (§9.1) — same reason code, same `measured_declined`
  flag, same window, with the tie named in `detail`:

  ```
  DuckDB (threshold: two of the first 5 rows tie on qty, so DuckDB answers it — and the
  device pass costs 10.19 ms on top of native's 11.52 ms, so the template is native from
  here (re-measured in 60 s))
  ```

  Coming back needs nothing of its own. After `_REMEASURE_S` the ordinary
  declined-template path probes the rewritten form on a side cursor; while the
  tie is there that probe raises and `_probe_ms` answers None, so the template
  stays native, and once the data stops tying the probe returns a time and the
  template is rewritten again. A tie that appears once and goes away therefore
  costs one window and no more — and a write clears the decision outright, so
  a `DELETE` that removes the tie does not wait for the window at all.

  The decline follows the **literals**, not just the template text: `LIMIT 4`
  and `LIMIT 5` normalise to one template and do not behave alike here, since
  the 5th row can tie with the 6th while the first four are in no doubt. The
  decision is made literal-sensitive and the decline attaches to the k that
  tied; every other k gets a decision of its own (the §4.10 `variants`
  machinery) and keeps the device.

  `gpudb.connect(thresholds=False)` turns the measured rule off along with the
  rest of the table, so there the tie is re-tested on every execution and no
  template is ever declined — which is what that setting means.

  Two shapes are *not* in doubt and keep the fast path: an `ORDER BY` that is
  already total (a second key — `ORDER BY qty DESC, k` — is never pushed as a
  top-k, so DuckDB sorts every group by a total order and the rows are
  native's), and a `LIMIT k` above the group count with no tie among the
  groups. `LIMIT … OFFSET` declines earlier, on shape.

  The **explicit** table functions (`gpu_groupby_*_resident_topk`,
  `gpu_topk_resident`) are unchanged: their documented contract is that the
  tie order is unspecified (KNOWN_ISSUES.md), and a caller who names them has
  asked for the device's answer.

  **What this does not cover.** The guard rides on the push, so a `LIMIT` whose
  top-k is *not* pushed does not carry it: an `ORDER BY` on an aggregate beside
  a `HAVING`, an `avg` or temporal ordering value on the exact path, and
  `ORDER BY count(*)` over a v0.6 sum set. Those statements hand every group
  the device produced to DuckDB, which applies the `ORDER BY … LIMIT` itself —
  the same multiset of rows native would sort, so the choice among ties is
  DuckDB's own both ways. It is still not *identical*: DuckDB's top-N is
  sensitive to the order its input arrives in, and the device's group order is
  not the hash aggregate's, so at `threads=1` — the one setting where native is
  reproducible — a tie there can still land differently. Covering it means a
  window sort over every group returned rather than over k + 1 rows, which is a
  cost with its own measurements; it is left open rather than guessed at.

**Rejected by field, not by node.** The matcher reads every field of every
node on the path and declines the statement when any of these is present
(field names as `json_serialize_sql` emits them, checked 2026-09-03 on
DuckDB 1.4.5): `GROUP BY ALL` (`aggregate_handling = FORCE_AGGREGATES`),
ordinal group references (a `CONSTANT` in `group_expressions`),
`ROLLUP`/`CUBE`/`GROUPING SETS` (more than one entry in `group_sets`),
`FILTER (WHERE …)` on an aggregate (`filter` on the function node),
`DISTINCT` inside an aggregate (`distinct: true`), `ORDER BY` inside an
aggregate (`order_bys` on the function node), `TABLESAMPLE` (`sample` on the
`BASE_TABLE`), `USING SAMPLE` (`sample` on the select node), `AT` clauses
(`at_clause` on the `BASE_TABLE`), window functions (class `WINDOW`),
`QUALIFY` (`qualify` non-null), set operations (`SET_OPERATION_NODE`),
`PARAMETER` nodes, and a non-empty `cte_map.map` at any scope that defines
the table's name (§5.1). The unit test for the matcher enumerates each of
these as a serialized tree that must come back unchanged. This is a list of
tree shapes the matcher declines, not a list of SQL the device cannot answer:
the Python wrapper normalises the statement before the decision, so
`GROUP BY ALL`, group and order ordinals, `ORDER BY ALL` and `SELECT DISTINCT`
are spelled out into plain keys first (§4.21) and `FILTER (WHERE …)`,
`count_if` and `bool_and` / `bool_or` are rewritten into their `CASE` /
`min` / `max` identities (§4.19) — what reaches the matcher no longer carries
the rejected field.

Everything above the matched subtree (projection, aliases, joins to the
result, further `ORDER BY`, enclosing CTEs) is untouched; the replacement
table-function reference exposes the same column names and types as the
aggregate it replaces (§6 step 3).

## 3. Where the rewrite happens: DuckDB's parser, through the C API (piece A)

### 3.1 Constraint
The loadable extension stays on the **stable C API** at the v1.2.0 API
struct it targets today. No C++ extension API, no DuckDB source submodule,
no per-DuckDB-version binaries, no internal classes, no raise of the API
floor. This was checked against the C API headers of v1.2 (vendored), v1.5.5
and DuckDB's `main` branch on 2026-09-01: the C API exposes no optimizer,
planner or parser hook, and `main` adds none. The only interception mechanism
it has — the replacement scan — is observed to fire only for table names
that do not resolve, so it cannot touch a query over a real table.

### 3.2 The mechanism
DuckDB exposes its own parser as SQL: `json_serialize_sql(sql)` returns the
statement as a structured JSON tree (select list, table reference, group
expressions, `HAVING` comparison, `ORDER BY`, `LIMIT`, `WHERE`, CTEs), and
`json_deserialize_sql(json)` turns such a tree back into SQL. Both are plain
SQL functions callable from any client and from the C API. The rewrite is
therefore done on the **statement before DuckDB plans it**:

```
statement text
  → statement classification (DuckDB's own splitter, §5.2)          every statement, memoised on the text
  → whitelist check: names a table above the §9.1 floor?              ~0.001 ms, regex on the text
  → template cache lookup (literal-normalised, §3.3)                  hit: 0 extra
  → one statement:
      SELECT json_deserialize_sql(gpu_rewrite_ast(json_serialize_sql(?), <context>))
                                                                       0.124 ms measured
  → the returned statement runs (rewritten, or the input unchanged)
       — as EXECUTE of a plan DuckDB already built, from its second sighting on
```

The rendered statement is **planned once, not per run**. DuckDB is handed SQL
text, so it parses, binds and optimises the rewritten two or three relations on
every execution; the text of a warm template is byte-identical run to run, so
the second sighting of a rendered statement is `PREPARE`d and every later one
is an `EXECUTE` (`connection.py:_planned`). Measured at SF1: 0.06–0.10 ms of a
0.7–0.9 ms few-group statement, 0.37–0.43 ms of a 6.5–7.6 ms one with more
relations (BENCHMARK.md, 2026-09-18). A statement whose literals change on
every execution renders a new text every time, never comes back, and is never
prepared.

The prepared statements live in the user's connection, beside the user's own.
Their names are `gpudb_plan_<random>_<n>`, the random part chosen once per
handle: until 2026-11-27 they were `gpudb_plan_<n>`, and a user's own
`PREPARE gpudb_plan_2` was replaced by the wrapper's plan and then
deallocated with the wrapper's (`EXECUTE gpudb_plan_2` raised "does not
exist"; every release with plans). A statement through the wrapper that
reads `duckdb_prepared_statements()` drops the wrapper's plans first, so it
lists the user's only; read on the raw DuckDB connection, the wrapper's are
visible (KNOWN_ISSUES). Not preparing at all was measured and rejected: the
plan saves 0.03–0.1 ms on a typical rewritten statement and 0.46–0.70 ms
(22–26%) on a global aggregate.

A plan may not freeze the answer, and it does not. The staleness guard (§5.4)
is a volatile scalar over a live `count(*)` of the base table, inside the plan:
it runs on every execution, and a write behind a prepared plan raises
`GPUDB_STALE` exactly as before. The table function's `init` runs again and
re-acquires the set. DuckDB re-binds a prepared statement when the catalog
moves under it (DDL, a view redefinition). What it does **not** re-bind is a
session setting or a name resolution — a temp table that shadows the name, a
`USE`, `SET default_order` — so the plans are dropped wherever a decision is
dropped: `_invalidate_all` (every non-SELECT the wrapper sees, including SET,
ATTACH, DDL, a transaction and a foreign write), `_refresh_settings` (which
also runs wherever the settings in force moved behind the wrapper, §5.11),
`_on_stale` and `_on_rewrite_error`. Names are never reused for a different
statement, so two threads on one connection cannot execute each other's plan.

Proven end to end on 2026-09-01 against the v0.6.0 build (Metal): a
40-line rewriter over the serialized tree turned
`SELECT l_orderkey, sum(l_quantity) AS q FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 300 ORDER BY q DESC LIMIT 10`
into
`SELECT "key" AS l_orderkey, sum AS q FROM gpu_groupby_sum_resident_having('lineitem', '>', 300) ORDER BY q DESC LIMIT 10`;
native and rewritten returned identical rows (6M rows, 1.5M groups,
`EXCEPT` both ways = 0), statement time 9–10 ms native vs 3–4 ms rewritten.
The three functions as three round trips cost 0.238 ms; nested in one
statement 0.124 ms (measured 2026-09-02, Python `duckdb` 1.4.5). That is the
first-sighting cost in rule 1. Statements longer than 16 KB are not parsed
(a 0.6 MB `IN` list produces 16 MB of JSON and a 140 ms round trip); they
run native.

The tree is **unbound**: `FROM t` serializes as
`{"table_name":"t","schema_name":"","catalog_name":""}` whether `t` is a
base table, a same-named CTE, a temp table, a view, a registered DataFrame,
or a table in another attached database. Name resolution is therefore the
wrapper's job (§5.1), done once per template and cached with the template.

### 3.3 Where each part lives

| Part | Lives in | Interface |
|---|---|---|
| `gpu_rewrite_ast(json VARCHAR, context VARCHAR) → VARCHAR`: matches the §2 shape on the serialized tree and returns the rewritten tree or the input unchanged. **Pure**: no shared state, no residency lookup, no "last statement" recording (DuckDB may evaluate a scalar in parallel per vector). Everything it needs — the resolved table identity, the resident-set key, its column list, the effective backend, the connection's `default_order`/`default_null_order`/`default_collation`, thresholds — arrives in `context` as a JSON string built by the wrapper | the `gpudb` extension | C API scalar function; strings in, string out; no DuckDB internals |
| Kernels, resident columns, exactness (§4), the resident registry keyed by identity (§5.3) | the `gpudb` extension | as today, plus one `prepare()` entry on `ResidentColumn` (§5.5) |
| Interception, classification, name resolution, the template cache, residency decisions, upload scheduling, settings, fallback, `last_rewrite()` | a client wrapper: Python first (`import gpudb; con = gpudb.connect(...)`, same call surface as `duckdb.connect`), then Node, R, JDBC | no DuckDB ABI at all; plain SQL through the client's own API |
| DuckDB CLI | explicit `gpu_*` functions as in v0.6 (§3.5) | — |

The wrapper is more than a hundred lines. It has to cover `execute`,
`executemany`, `sql`, cursors, the default connection, and the relational
API (`con.table('t').aggregate(...)`, which never produces SQL text and
therefore simply runs native — no rewrite, no risk). Its statement cache is
keyed on a **literal-normalised template** (constants replaced by
placeholders) plus the resolved table identity plus the connection's
relevant settings; literals that change the rewrite (`HAVING` threshold,
`LIMIT`, `IN` list) are re-substituted per statement from the current text,
never taken from the cached entry.

Two statements DuckDB reads differently must never share a key, and the key
is built so that it cannot (`gpudb/_sqlkey.py`). The text is read with
PostgreSQL's lexer rules as DuckDB keeps them — `'…'` with `''`, `E'…'` with
backslash escapes, `$$…$$` / `$tag$…$tag$`, `"…"` with `""`, `--` and nested
`/* */` comments — and the key may lose only what DuckDB's lexer loses: the
length of a run of whitespace between two tokens (a run that holds a line
break stays a line break: `'a'⏎'b'` is the string `'ab'`, and a `--` comment
ends at it). A string or number becomes a literal slot only where DuckDB's
own parse (`json_serialize_sql`) holds a constant of the same value at that
position (its `query_location`, a byte offset into the UTF-8 text), so digits
inside a quoted name (`"t 1"` / `"t 2"`) and a type's
parameters (`DECIMAL(10,2)` / `DECIMAL(12,4)`) stay in the template: both
pairs used to share one decision and the second answered the first's
question. Whitespace inside quotes, quoted names and comments is the
template's verbatim (`$$a  b$$` answered `$$a b$$`'s rows). A statement with a
non-ASCII space, separator, format or control character outside a confirmed
slot, an ASCII control character other than that whitespace, an unterminated
quote or comment, or a prefixed string other than `E` / `N` (`x'AA'` is a
BLOB on 2.x and the text `'xAA'` on 1.5.6) is keyed by its exact text: DuckDB
rewrites non-ASCII spaces outside what its own pre-pass takes for quoted
text, and that pre-pass is not the lexer (it knows `'`, `"` and `--`, not
`$$`, `E'\''` or `/* */`). It touches no other character, so a name such as
`"ké"` or `"straße"` is ordinary template text. An exact-text key is always
correct; it only shares nothing with other literals of the same shape. The parse is asked once per distinct text, and is usually
the one the fold (§4.16) has just asked for.

The rewriter never parses SQL text itself; every decision is made on the
tree DuckDB produced, and the SQL that runs is the SQL DuckDB unparsed.
Failure containment (see §5.4 for the transaction rule): the rewritten
statement raises a **typed** error for a stale set (the `gpu_assert_rows`
text); on that error the wrapper marks the set stale and re-runs the
original text natively. Any OTHER error from the rewritten statement is
answered the same way and the template is kept native from then on
(`_on_rewrite_error`, reason `error`, `last_rewrite()["fallback"]` true):
the user's statement is the original one, so whatever went wrong in a form
the wrapper substituted — a device allocation that failed, a set dropped
behind its back, a bug — DuckDB answers what was actually asked. If DuckDB
raises too, that error is the user's own and surfaces unchanged. This is not
a silent fallback: it is recorded, it is visible in `last_rewrite()`, and it
retires the template.

**Python objects named in FROM read as they do natively (2026-11-27).**
DuckDB resolves a FROM name the catalog does not have against Python objects
(a relation, a pandas DataFrame, an Arrow table, a numpy array — a
"replacement scan"): it reads the locals, then the globals, of the Python
frame that is current when its entry point is called, that frame alone, and
only when such a name is met (measured on 1.5.6, 2.0.0 and 2.0.1; the frame's
`f_locals` is read with `keys()` and item lookups, its `f_globals` as a dict,
and its file and line are quoted in the "not suitable for replacement scans"
error). Through the wrapper that frame was the wrapper's own, so
`con.sql("SELECT sum(a) FROM rel")` raised `CatalogException` in every
release, and a statement typed into the gpudb shell could bind a module of
the wrapper's (`FROM json`). Every call that hands DuckDB the user's
statement — `execute`, `sql` / `query` / `from_query`, `executemany`, their
native fallbacks, and the relation methods the wrapper counts (§5.9) — now
goes through `_as_caller`: it walks out to the first frame whose code is not
in the gpudb package and evaluates the call from a code object whose globals
are that frame's own dict and whose locals are a view that reads the
frame's `f_locals` only when DuckDB asks, named after that frame's file and
line. The call itself is the code object's one constant, a per-thread holder
emptied when the call returns, so the frame offers DuckDB no name of the
wrapper's. Lookup order, shadowing, the catalog's precedence over a variable,
class bodies, comprehensions, generators, closures (a free variable is seen
where the frame reads it, as natively), `exec` frames, module level, other
threads, `functools.partial`, and a helper function one level up (whose
caller's variables DuckDB does not see) all match native, as do both error
texts. A statement that arrives through the gpudb shell has no Python caller
and sees only `__builtins__`, which eval requires and through which DuckDB
imports modules. The added cost is ~0.6 µs per call; no frame is cached, and
the caller's locals are released by reference counting alone.

With `python_scan_all_frames` on (a session setting, off by default) DuckDB
walks `f_back` from that frame, each frame's locals then its globals, and
binds the first match (measured on 1.5.6, 2.0.0 and 2.0.1). Behind the one
synthetic frame lay the wrapper's own frames — `query`, `run`, `a`, `kw` bound
before the user's outer frames were reached. With the setting on, the call
runs at the end of a chain of synthetic frames, one per user frame in the same
order (each with that frame's globals, a lazy view of its locals, its file and
line), on a fresh thread so that nothing lies beyond the outermost; the caller
waits, and Ctrl-C interrupts the statement. The setting is read per handle,
once, and again after a SET / RESET / PRAGMA has run (a cursor does not
inherit a SET).

**What an error is, decided without user text (2026-11-27).** An error from a
rewritten statement can carry user-controlled text anywhere: a resident
set's name holds the table's and the columns' names. Deciding by substring — an
interrupt was any error whose text contained `INTERRUPT` — made every failure
of a rewritten statement over a table called `interrupt_log` re-raise to the
user instead of being answered natively (10 user-visible errors in 11 558
runs). `gpudb._errors` holds every such decision: an interrupt is DuckDB's
`InterruptException` (or text starting with its own `INTERRUPT Error:`
prefix); the extension's markers (`GPUDB_STALE`, `GPUDB_TIES`,
`GPUDB_UPLOAD_DISCARDED`, `GPUDB_UPLOAD_EMPTY`) count only at the start of
the message body; device out-of-memory and working-memory phrases count only
in the extension's fixed lead-in before the first quote; the renderer's
literal declines match whole.

The wrapper's own helper queries (DESCRIBE, the parse, statistics, uploads,
probes) still run from its own frames and never bind a user's object. A
statement whose FROM names a Python object therefore never resolves to a base
table for the matcher; it declines, and DuckDB answers it from the caller's
frame. `last_rewrite()` says `not_found` and names the table that did not
bind, also for a nested statement whose outer FROM is the object. The rewritten
text names only catalog tables and the extension's table functions, so a user
variable called like anything in it (`gpudb_q`, a set name,
`gpu_groupby_exact_resident`) is never read by it (51 such names bound as
variables in the suite change nothing).

**`execute()` and `sql()` take the same path.** `execute()` runs the
statement; `sql()` hands back a *relation* that is read after the call has
returned. Both go through one `_route`, one template cache, one set of
thresholds, and both fall back the same way. Two things the lazy relation
forces, and neither is papered over:

* **Rule 1 is measured from side cursors on the `sql()` side, and it is
  measured on the PATH.** `execute()` times the user's own run and probes
  native once per template per interval (§9.1). `sql()` has no run to time —
  timing the bind would be timing the wrong thing — so it times the rewritten
  form and the original on a cursor each, at most once per template per
  interval. The caller's relation is never the experiment. The pair costs one
  execution more than the single native probe `execute()` already pays, and it
  is spent on the same terms: `execute()` measures a template after its third
  rewritten run, so `sql()` measures one after its third sighting **on this
  path**, even when `execute()` has already measured the template. A statement
  asked once is never made three times as slow to settle a question about a
  template that is not coming back — and the thresholds, which cost nothing,
  have already decided that one. The third sighting rather than the first is
  also what makes the number honest: the first sighting through `sql()` is the
  call that asks the device for the §4.24 tie verdict, so it pays a cost no
  repeat caller pays.

  What is compared against native is the rewritten form's probe **plus what
  the guards below cost this call**, because that is what a caller on this
  path pays. The verdict then belongs to the path: `Decision.lazy_ms`,
  `lazy_declined`, `lazy_next_check_at` are the `sql()` path's, and a template
  declined there is still rewritten for `execute()` if it wins there
  (`last_rewrite()['detail']` says `measured … rewritten through sql() vs …
  native`). The asymmetry is real and only goes one way: `sql()` costs what
  `execute()` costs plus the guards, so a template whose STATEMENT is not
  faster than native loses on both paths and is declined on both — which is
  why the statement's own probe, and the verdict it supports, stay shared. The
  path is deliberately NOT in the decision's cache key: the plan, the
  residency decision and the output-size bound belong to the template, and a
  second decision per path would decide and upload twice while never reaching
  the output-size check at all (see the next bullet). Timing the statement
  instead of the path is what let a pushed top-k stay rewritten at 8 ms
  measured while the caller paid 17 (docs/RESEARCH_NOTES.md, 2026-09-20).
* **The output-size check waits.** `_check_output_size` reads the operator's
  `rows_out` *after* it has run, which through `sql()` is after the call has
  returned. The decision keeps `output_checked` false, so the first
  `execute()` of that template performs it. It is not attempted at bind
  time: the only stats available then are the previous statement's, and
  declining a template on another statement's numbers would be worse than
  declining it late.

Staleness is brought back inside `sql()` rather than left to the caller: the
rewritten statement's own `gpu_assert_rows` guard is run once, on a side
cursor, before the relation leaves the wrapper (one `count(*)` per base
table the statement reads). A write that commits between that check and the
caller's first fetch still reaches the relation's own guard and raises
there, where the wrapper is no longer in the call; `execute()` on the same
statement is the way back, and that is exactly what the shell's `recover()`
does. The same holds for any error that only appears at materialisation,
and for a relation read AGAIN after a write: DuckDB re-runs a relation on
every read, the rewritten text's guard finds its set gone and raises
`GPUDB_STALE`, where native would re-run the query over the new data. No
Python-only change closes this for every way a relation is consumed (a
relation built on it, a replacement scan, `.create()` all execute inside
DuckDB with no wrapper frame), so it is listed in KNOWN_ISSUES.md with the
options and what each costs.

A pushed top-k's tie guard (§2, §4.24) has to come back inside the call for
the same reason, and it is not a `count(*)`: it is the statement. So it runs
**after** the staleness guard — a set whose row count has moved is not worth
asking about ties — and its answer is remembered per rendered statement for
as long as the resident sets stand, which makes it one device pass per data
version rather than one per call. §2 has the invalidation rules and the
measurements.

**What runs on the user's connection.** The user's connection is the user's.
A DuckDB connection holds one result — the last statement's, which the user
reads with `fetchone` / `fetchmany` / `fetchall` / `df` / `arrow` and inspects
with `description` and `rowcount` — and anything executed there replaces it. It
also carries the session's profiling (`PRAGMA enable_profiling` is per
connection: measured, `SET GLOBAL enable_profiling` is refused), its
transaction, and its `query_progress` / `last_profiling_output`; query logging
(`duckdb_logs`) is the database's and records every connection. So:

1. **Nothing runs on the user's connection after the user's statement.** What
   a statement makes necessary is MARKED in Python and done at the start of the
   next statement that needs it: the settings after a `SET` / `USE` / `SET
   VARIABLE` / `ATTACH` / `LOAD` / a relation's write (`_settings_dirty`, read by
   `_ensure_settings` when a statement reaches a decision); the list of watched
   files after the same (`_files_dirty`, read by `_refresh_watched` when a
   statement is about to look for a foreign write — a file already watched keeps
   its snapshot, so a write that lands in between is still seen); the plans to
   `DEALLOCATE` (`_owed_deallocs`, dropped by the next `PREPARE`, or before the
   next `execute()` that parses outside a transaction; a name is never reused, so
   a plan waiting to be dropped is never executed — and at once, before a
   statement that reads `duckdb_prepared_statements()`, which lists the user's
   statements only: `execute()` drops them directly, in a transaction too (a
   `DEALLOCATE` never aborts one), `sql()` on 2.0 as relation statements, `sql()`
   on 1.5 at the read of the relation it handed back, `_settle_for_listing`). A statement that never
   reaches a decision pays for none of them, and an interrupt during the read
   leaves the mark for the statement after.
2. **Nothing runs before it that could discard a result the user is still
   reading.** `execute()`: the user's own statement replaces the result once
   DuckDB parses it — measured on 1.5.6, 2.0.0 and 2.0.1, a bind error, a
   parameter error and a conversion error all leave "No open result set" — so
   the wrapper's queries run first, after the text is known to parse (a text 2.0
   cannot parse leaves the result where it is; the fast path's catalog read
   therefore waits for the split, which runs nothing). `sql()` / `query` /
   `from_query`: native only binds a SELECT relation and leaves the result
   alone, so while `sql()` routes, the wrapper's queries run as RELATIONS on the
   user's connection (`_QuietConn`, `_raw` while `_QUIET.conn` is this
   connection on this thread). A relation executed there keeps a materialised
   result and the description of any result (measured on 1.5.6 and 2.0.1). What
   it cannot keep is a result DuckDB is still streaming: 2.0 refuses
   (`ResourceInUseException`, raised as `_ResultPending`, which travels the
   interrupt path — every handler lets it through and nothing half-learned is
   kept) and 1.5 silently drops one nothing was fetched from yet. In both cases
   the statement goes to DuckDB untouched (`reason == "pending"`), so the caller
   sees DuckDB's own behaviour — on 2.0 the `ResourceInUseException` native
   raises. On 2.0 nothing more is needed: the wrapper's first query is the
   exact test (it runs without touching a finished result, or it is refused),
   so nothing is marked up front. On 1.5 the drop is silent, and natively it
   happens only when a relation is READ, so the one sequence a quiet query
   would change is `execute(q1); rel = sql(q2); fetchall()`. There a mark
   (`_r_fresh`, 1.5 only) holds `sql()`: it is set by an `execute()` whose last
   statement's type streams (everything but INSERT, UPDATE, DELETE, CREATE,
   DROP, ALTER, SET, TRANSACTION, VACUUM, COPY, EXPORT, ATTACH, DETACH, LOAD,
   PREPARE, CALL — measured per type on 1.5.6, 2.0.0 and 2.0.1) and it goes
   with the result it protects: a read to its end (`fetchall`, `df`, `arrow`, a
   `fetchone` that comes back None, a `fetchmany` that comes back short), the
   next `execute()`, or a read of any relation `sql()` handed back on that
   connection, which drops the result natively too (`_RelationRead`, on the
   relation class's executing methods, 1.5 only). An earlier version marked on
   2.0 too and cleared the mark only on a read through the wrapper, so a
   statement left unfetched (`PRAGMA version`, never read) kept every later
   `sql()` on that connection off the device for good — 23 of 24 rounds of a
   reviewer's repro on 2.0.1.
3. **The extension's registry is the process's, so what reads or changes only
   it runs on a side cursor**: `gpu_invalidate` before a write
   (`_device_invalidate`), `gpu_drop_resident` (`_release_sets`), the guards and
   probes `sql()` and rule 1 already ran there, `memory()`. A side cursor is a
   connection of its own: it holds no user result, is not profiled by the user's
   `PRAGMA enable_profiling`, and has no part in the user's transaction.
   `gpu_invalidate('gpudb:v1')` is skipped when nothing can be resident in the
   process (`_DEVICE`: moved whenever a decision reaches residency, a set is put
   back in the queue, or a statement names a `gpu_` function; settled by the
   last call that succeeded). A write still drops every set before it runs, so a
   relation built before it — which reads its set by name — no longer answers
   from it, on every round (test_wrapper `users_connection_checks` §7).
4. **Inside a transaction nothing of the wrapper's runs on the user's
   connection**: nothing is rewritten there (§5.4), and a query that failed
   there would abort the user's transaction. The fast path declines
   `transaction` before its catalog read; the full path declined before any
   query already.
5. **While profiling or query logging is on, nothing of the wrapper's runs on
   the user's connection** (`reason == "observed"`): both record what ran. The
   wrapper knows they are on from the statements it sees — `PRAGMA
   enable_profiling` / `disable_profiling`, `SET` / `RESET enable_profiling`,
   `enable_logging()` / `disable_logging()` called or `FROM`-scanned, `SET` /
   `RESET enable_logging`, and `config={"enable_logging": …}` at connect. What
   remains visible is in KNOWN_ISSUES.md.

The inventory — every query the wrapper itself issues, where, and when:

| Where (connection.py unless named) | SQL | Connection | When | Session state it reads |
|---|---|---|---|---|
| `connect`, `_known_settings`, `_refresh_settings`, `_probe_extension`, `_missing_functions`, `_watched_files` | `LOAD`, `current_setting(…)` per name, the settings row, `gpu_build_info()`, `gpu_rewrite_ast` / `gpu_avg_decimal` probes, `duckdb_functions()`, `duckdb_databases()` | user's | at connect, before the user holds the connection | settings |
| `_classify.split` (`_split_of`) | `extract_statements` — a parse; runs nothing, keeps the result (measured) | user's | before, every uncached text | parser options |
| `_refresh_big_tables`, `_views.ViewCatalog` | `duckdb_tables()`, `current_database()`, `current_schema()`, `duckdb_views()` | user's (relations in `sql()`) | before, after a catalog change; not in a transaction or under a hold; after the split | current database / schema, the transaction's catalog |
| `_read` (`_ensure_settings`, `_decide_now`, `_adopt`, `_check_settings`) | one row of `current_setting(…)` / `current_database()` | user's (relations in `sql()`) | before, once per statement that reaches a decision; the full row only when marked | session settings — why it cannot move |
| `_refresh_watched` → `_watched_files` | `duckdb_databases()` | user's (relations in `sql()`) | before, when marked, on the statement that looks for a foreign write | — (the instance's) |
| decision helpers: `_serialize`, `_deserialize`, `_check_bound`, `_bind_rules_once`, `_bind_literal_nodes`, `_constant_casts`, `_check_temporal_literals`, `_expr_type`, `_folded`, `_inline_views`, `_inline_ctes`, `_normalise_syntax`, `_normalise_aggs`, `_rewrite_nested`, `_decide_split`, `_decide_body`, `_function_ok`, `_subquery_feats`, `_is_unique`, `_column_range`, `_resolve.*`, `_consumer_rows`, `_views_unchanged` | `DESCRIBE`, `json_serialize_sql` / `json_deserialize_sql` / `json_serialize_plan`, casts, `count(*)`, min / max / distinct counts, `duckdb_functions()` / `duckdb_tables()` / `duckdb_columns()`, statistics, `gpu_rewrite_ast` | user's (relations in `sql()`) | before, a template's first sighting (and a literal variant's) | temp objects, search path, current database, variables, macros, settings |
| `_rewrite_text` residency, `_store_upload`, `_extension_has_ready_set` | `gpu_store_columns()`, `gpu_residents()`, an eager upload's `gpu_upload_*` | user's (relations in `sql()`) | before, a statement whose set is not ready | settings the lanes are named after |
| `_planned`, `_settle_deallocs` | `PREPARE gpudb_plan_N AS …`, owed `DEALLOCATE`s | user's, `execute()` only | before, a rewritten statement seen twice; owed drops before a parsed `execute()` outside a transaction | — (plans are the connection's) |
| `_settle_for_listing` | owed `DEALLOCATE`s | user's: `execute()`; a relation statement in `sql()` on 2.0; the relation's read in `sql()` on 1.5 | before a statement that lists the prepared statements | — (plans are the connection's) |
| `_device_invalidate`, `_on_stale` | `gpu_invalidate(…)` | side cursor | before a write; skipped when nothing can be resident | — (the process's registry) |
| `_release_sets` | `gpu_drop_resident(…)` | side cursor | where a decision is dropped, also after a DDL | — |
| `_guard_now`, `_ties_guard`, `_probe_ms`, `_check_output_size`, `store_columns`, `memory`, `_device_allocated`, the residency worker | the guard `count(*)`, the tie pass, timing probes, `gpu_last_stats()`, `gpu_store_columns()`, `gpu_build_info()`, uploads | side cursor (worker: its own thread) | `sql()`: before the relation leaves; `execute()`: after the statement, off the user's connection; worker: when idle | settings via the upload's `SET SESSION` (§5.11) |
| — | — | user's | after the user's statement | nothing runs |

### 3.4 What this removes from the plan
No C++ extension API migration; `third_party/duckdb_capi/` and
`duckdb_loadable.cpp` stay; the community `Makefile` stays on the C-API
template (1-minute builds, forward-compatible binaries, one release asset per
platform regardless of DuckDB version); `-static-libstdc++` (#82) stays
correct, since nothing C++ ever crosses the boundary; `gpudb-sql` and
`get_duckdb_libs.sh` are unchanged. No `SET gpudb_*` options: the v1.2.0
API struct has no config-option registration, so settings are wrapper-side
(§6 step 5). The C++ optimizer-hook design is kept in git history only.

### 3.5 The CLI, and the upstream route
The DuckDB CLI offers no place to intercept a statement, so CLI users keep
the explicit v0.6 functions. Two routes close that gap later, neither
blocking v0.7:

1. **Upstream a C API hook.** Propose to DuckDB a statement-rewrite callback
   on the *serialized* statement (`duckdb_add_statement_rewriter(db,
   callback, data)`: JSON in, JSON or NULL out). It exposes no internal
   class, matches machinery they already ship, and would serve any extension
   that substitutes operators. If accepted, `gpu_rewrite_ast` plugs in
   unchanged and the CLI is covered with the same C-API binary.
2. **An optional, separate C++ shim extension** that only calls
   `gpu_rewrite_ast` from an optimizer hook. Isolated so its per-version
   breakage can never affect `gpudb`. Only if (1) is refused. Note from the
   review: in v1.5.2 the `OperatorExtension` bind path runs only when normal
   binding fails, so even the shim would need the optimizer hook, not the
   bind hook.

## 4. Exactness on the device (piece B)

Today's resident columns equal
`… WHERE k IS NOT NULL AND v IS NOT NULL` with 64-bit sums and BIGINT-only
payloads and outputs. Each gap below is closed on the device so the rewrite
never has to decline for a semantic reason.

### 4.1 NULL-aware resident columns
A resident column gains an optional validity bitmap (1 bit/row, uploaded
alongside; omitted when the source has no NULLs, which the set records). The
sort/segmented-reduce paths treat a NULL key as its own group (sorted last,
as DuckDB orders NULLs in `GROUP BY` output — verified per backend by parity)
and a NULL payload as contributing nothing to `sum`/`min`/`max` and nothing
to `count(v)` while still counting for `count(*)`. Cost: one extra mask read
per element in the reduce; measured, and the bitmap is skipped entirely for
NULL-free columns so v0.6 numbers are unchanged on the benchmark tables.

There is no spare int64 value to make NULL "sort last". The first revision of
this section partitioned the NULL-key rows out at upload (valid-key prefix,
NULL-key suffix) and sorted the prefix; **stage A of
`docs/RESIDENT_COLUMNS_DESIGN.md` dropped that layout and nothing should be
built against it.** A resident column keeps the table's row order — the store
places scan chunks at their row-id rank (§5.10) and every lane of a set has to
line up row for row — so **rows stay in input order and a NULL key is a zero
bit in the key lane's validity bitmap**. What the prefix used to be is now the
sort cache: `prepare()` compacts the valid rows through the bitmap and sorts
them, holding the keys at the key's storage width and the permutation as row
ids (stage C), so the sorted structure covers the valid keys only. The
NULL-key group is still one group at the end — `count(*)` and the sums of its
payloads — folded from the rows whose key bit is 0, and it is excluded from
join build/probe, which is what SQL join semantics need (NULL never matches).
NULL payloads are handled by identity injection in the
reduce (0 for sum, ±limits for min/max) and the per-group tuple becomes
`(sum, count_v, count_star, min, max)`. A group whose payload is all NULL
returns **NULL** for `sum`/`min`/`max`/`avg` and 0 for `count(v)`, as
native does — `count_v = 0` selects NULL on output, never the identity.

**Two algorithms, chosen inside the backend (2026-09-18).** Everything above
reads the key's sort cache: mask the rows, find the run starts of the sorted
keys, reduce each payload through the permutation. That is the right shape
for a key with many distinct values and the wrong one for a key with few —
at SF10 the run starts are a flat 2.9–3.1 ms whether the answer has four rows
or a hundred thousand, and the reduce gathers 60M rows through a permutation
to produce them. So a key whose distinct count is small enough gets a dense
**group-id lane** (`docs/RESIDENT_COLUMNS_DESIGN.md` §7) beside its sort
cache, and the exact operators run a **direct** pass instead: one pass over
the rows in storage order, the whole `WHERE` evaluated per row by §4.12's
`gpred_eval`, every payload folded into the accumulator of that row's group
id. No mask buffer, no run starts, no permutation, no gather.

Which of the two runs is decided inside the backend, and rule 1 applies there
too: the direct pass reads the id lane on top of the payloads, so it needs
`groups >= 3` and `rows × (payloads + WHERE terms) >= 6,000,000` before it is
worth taking — measured, BENCHMARK.md. Below that, or with two groups (where
the sort path's reduce over two runs is already a sequential scan), the sort
path runs and nothing is lost.

Nothing above the backend changes. The ids are the ranks of the ascending
distinct keys and a NULL key takes the reserved last id, so the output order,
the NULL-key group's place and the absence of a group the `WHERE` emptied are
what they were; `GroupByFilter` (HAVING, top-k) runs on the host over the few
group rows through `apply_group_filter_host`, the same reference the device
filter is tested against; and the interface is untouched
(`gpu_backend.hpp` is frozen for the CUDA port). Which algorithm ran is a word
in `gpu_last_stats()` — `path=direct` or `path=sort` — and in
`GPUDB_METAL_TRACE_EXACT`; `GPUDB_METAL_GROUPBY_EXACT_PATH=direct|sort|auto`
pins it for tests and sweeps.

### 4.2 128-bit sums, native output types
`sum(BIGINT)` in DuckDB is HUGEINT and never overflows. The device
accumulates in two 64-bit limbs. Metal does the carry by hand in the
segmented reduce. (A CUDA sketch from 2026-09-01, never measured: `nvcc`
supports `__int128` in device code (11.5+, 64-bit targets), so `reduce_by_key`
with an `__int128` accumulator through a transform iterator would avoid the
hand carry. It is a suggestion, not a requirement — `docs/CUDA_EXACT_PATH.md`
is what the CUDA port follows, and only the limb-for-limb result is fixed.)
The table function emits
the limbs directly as a HUGEINT vector (`duckdb_hugeint` in the C API), no
host conversion. The extra limb costs 16 B per element in the tree and per
group out — expected to be a small measurable hit at SF50 — so the
accumulation is skipped when the set's static bound `rows × max|v| < 2^63`
proves it unnecessary (the output column is still HUGEINT). The bound needs
the payload's min/max at upload: one `DeviceReduce`, cheap, and the same
statistics pass §4.4 uses.

Output types follow native exactly (`DESCRIBE` over every aggregate ×
input type, 2026-09-03): `sum` of any integer type, HUGEINT and UBIGINT
included, is HUGEINT; `sum` of `DECIMAL(p,s)` is `DECIMAL(38,s)`;
`count`/`count(*)` are BIGINT; `min`/`max` keep the input type; `avg` is
DOUBLE for **every** input, DECIMAL included. Native `avg` over integer and
DECIMAL inputs is the exact sum divided by the count (verified identical
across 1/2/8 threads and three insert orders, and equal to
`sum::DOUBLE / count`), so the device computes it the same way from the
two-limb sum and stays exact. Unaliased output names are DuckDB's
(`sum(v)`, `count_star()`, `avg(v)`); the wrapper obtains names and types
together once per template from the statement's bound relation — bind
only, no execution (`Connection._describe`). The parity harness compares
`typeof()` and the name of every output column (§9.2).

That source used to be `DESCRIBE <statement>`, and on DuckDB 2.0.0 DESCRIBE
does not name a statement's columns as the statement itself does: for a
`SELECT DISTINCT` (or `DISTINCT ON`) whose alias differs from its column only
in case it gives the column's name (`kc` for `DISTINCT kc AS "KC"`, `c_s` for
`AS "C_S"`, `Ké` for `"Ké" AS "ké"`), and the same for `* RENAME` and for a
subquery or CTE around such a SELECT — 37 of 798 generated statements, none
on 2.0.1 or 1.5.6. Every pass that pins output names (DISTINCT to GROUP BY,
the FILTER spellings, the fold, views, CTEs, the split, the nested pass) and
the outputs both renderers draw took the name from there, so a rewritten
statement said `kc` where native says `KC`, on 2.0.0 only, through
`execute()` and `sql()` and under the shipped defaults (found by the first
full correctness gate on 2.0.0; present in pip 0.7.5). The bound relation's
`columns` match the executed statement's names on all three versions, and its
type text matches DESCRIBE's for every type tried (DECIMAL, the TIMESTAMP and
TIME variants, INTERVAL, ENUM, UUID, BLOB, BIT, VARINT, JSON, LIST, ARRAY,
STRUCT, MAP, UNION). No shape declines for it.

### 4.3 DECIMAL
DuckDB stores `DECIMAL(p,s)` with `p ≤ 18` as an int64 scaled by `10^s`
(int16/int32 for smaller `p`). A DECIMAL payload is uploaded as its integer
representation; `sum` is the 4.2 path with the result typed `DECIMAL(38,s)`;
`min`/`max` are exact; `avg` is DOUBLE, the exact sum over the count on the
host, as native does it (§4.2). This is what
makes TPC-H's `l_quantity` / `l_extendedprice` match with no cast — the
README examples currently write `l_quantity::BIGINT` and v0.7 stops needing
to. `DECIMAL(p>18)` is int128-backed and is uploaded as two limbs (same
machinery as 4.2).


`avg` over a DECIMAL(p ≤ 18, s) payload is computed the way native computes
it — ONE division by the scaled count, `double(unscaled sum) / (count ×
10^s)` — in the rewritten select list (and in a host-side `HAVING avg(...)`),
from the exact `sum` and `count` the table function returns. Verified against
native over thousands of groups at four scales; `(sum / count) / 10^s`,
`(sum / 10^s) / count` and `sum(decimal)::DOUBLE / count` each differ from
native on 20–30% of groups. Native does this arithmetic in `long double`,
which is a plain `double` on arm64 (53-bit mantissa) and the 80-bit type on
x86-64 (64-bit), and SQL has no wider type to divide in: the derivation is
native's own expression only on arm64. Once a group's unscaled sum passes
2^53 the two widths round apart (measured on x86: 982 of 5000 groups over a
DECIMAL(18,2) payload, 4M rows), so the shape is offered only where
`gpu_build_info()` reports `avgf=53` and declines (`shape`) everywhere else —
an extension too old to report the field counts as not proven. The guard is
`_rewrite._check_avg_decimal`; it covers the select list and a `HAVING` over
an `avg` that is not selected. The permanent fix is to derive the column in
C++ (`native_avg_decimal`), which has no 53-bit ceiling.

### 4.4 Packed multi-column keys
`GROUP BY a, b [, c]` over integer/date/timestamp columns: at upload, each
column's `[min, max]` is read from DuckDB's statistics; if
`Π (range_i + 2) < 2^63` (one extra slot per column for NULL, since DuckDB
groups NULL per column and there are up to 2^n NULL combinations) the tuple
is packed as a mixed-radix integer
`((a−min_a)·R_b + (b−min_b))·R_c + (c−min_c)`, sorted and reduced as one
64-bit key, and unpacked on the way out. Mixed radix preserves lexicographic
order, so the sorted-by-key property holds for `ORDER BY a, b, c`. A
key-range predicate is a contiguous range only on the **first** packed
component; predicates on later components go through the mask (§4.6).
DuckDB's base-table min/max are conservative after updates (widened, never
wrong), which is the safe direction. Exact, no new kernels. When the product
does not fit, the shape is not resident (native).

The bounds are the zone map's when the decision is taken, and the data can
leave them afterwards — a row written through any connection, or while a
segmented upload is in flight. Three rules keep a packed set right whatever
happened since (2026-11-26; before that, such a row was packed into another
group's slot):

- **The upload refuses a component outside its bounds.** Each slot is
  `CASE WHEN image BETWEEN min AND max THEN image - min + 1 WHEN image IS NULL
  THEN 0 ELSE error('GPUDB_IMAGE: …') END` (`_rewrite.key_lane_expr`), so the
  upload fails, the set is not resident and DuckDB answers. The residency
  manager does not queue such a set again until an invalidation moves its
  epoch (`_residency.IMAGE_ERROR`): over the same data the same recipe can only
  fail again. A component's bounds are taken over exactly the rows its lane is
  uploaded over — a computed component of a device join's key over the whole
  key table, which is what the key lane holds, not over the joined rows (a
  fact row without a match, outside the joined rows' range, otherwise made
  every upload refuse a statement that was right).
- **The bounds are part of the key lane's name** (`a+b~<digest>`,
  `Plan.key_suffix`), and so of the set's tag and of the store column: a
  decision can only ever read a set built from its own bounds. The extension's
  renderer reads the key's components off the tag, so it is handed the tag with
  exactly that suffix removed, and the suffix is put back into the statement it
  renders (a column named `a~b` is untouched).
- **Before a packed set is uploaded again, its decision is looked at**
  (`Connection._packed_bounds_hold`), once per invalidation of the set: if
  the components' zone-map bounds — metadata only — no longer lie within the
  decision's, or if the upload refused a component, the decision is taken
  again on the spot. A write through the connection itself clears every
  decision it holds, as it always has; a write it does not see (a raw cursor,
  another connection, a cursor of this one) drops nothing, and a set whose
  data still lies within its bounds is right however it got there. Only the
  decision being run is touched; another connection's decision over the same
  set meets the same test at its own next sighting. A computed component has
  no zone map; for it the upload's refusal is the check: one refused upload,
  DuckDB answers, and the decision taken again scans the bounds of now.
- **After a refusal, at most one further upload per change of the data.**
  When the decision taken again names the same set — the same bounds — it is
  kept, the refused set stays refused, and DuckDB answers (reason
  `not_resident`, the error starting `GPUDB_IMAGE` and saying the zone map
  gives the same bounds) until an invalidation lets it try once more. Without
  this, a mismatch between the bounds and the uploaded rows was an upload and a
  refusal on every execution.
- **A superseded set is released.** A set no decision names any more — the one
  a re-taken decision left behind, or a packed decision's set when a write
  through the connection clears the decisions — is freed in the extension
  (`gpu_drop_resident`: an invalidation drops a table's store, not a
  materialised join's own columns nor a stale view's registry row) and only
  then forgotten by the residency manager (`Connection._release_sets`). A set
  that is resident or being uploaded is never forgotten: it is valid for
  whichever decision reads it, and the manager can still evict it. A new name
  per set of bounds also means a set refused for old bounds never stands in the
  way of the new ones (main's twenty-attempt cap applied to one name).

### 4.5 VARCHAR keys via dictionary
A VARCHAR key is uploaded as a dense int32 id against a host-side dictionary
built at upload (one pass, hash map). Results map ids back to strings. The
dictionary is byte-wise, so it is only built when the column's collation
(from `duckdb_columns()`) and the connection's `default_collation` are
binary; `NOCASE`, `NOACCENT` and any ICU collation merge groups natively
that a byte-wise dictionary would not, and those shapes run native. The
dictionary is only built when DuckDB's distinct-count estimate is below a
threshold measured in §9.1 (a 15M-distinct-string dictionary is not a win);
above it the shape runs native. Ids are hash-ordered, not string-ordered,
which is one more reason the `ORDER BY` node is kept (§2).

- **A WHERE on the key itself (2026-11-26).** The key lane holds the key's
  TUPLE text, and a NULL key is the text `N` there — a valid cell, not a NULL
  one. `=` and `IN` may read that lane (no literal's tuple text is `N`), but a
  `<>` term would keep the NULL-key rows native drops and `IS [NOT] NULL` would
  read a validity bit that is always set; through pip 0.7.3 both did, for a
  single VARCHAR key (a column or a computed VARCHAR expression) in every form
  that groups by it alone — plain, HAVING, top-k, the split, a subquery lane, a
  device join, an uploaded join, and a template re-planned for new literals.
  When the WHERE has such a term on the key, the key column is now also a
  predicate column of its own set (`_rewrite.key_predicate_columns`, the one
  rule for which key columns a WHERE reads through a lane of their own), and
  every term on it reads its own lane — the raw column, or for a computed key
  the expression, which DuckDB evaluates at upload — whose NULLs are NULL. That
  lane costs what any string predicate lane costs (§4.5, §4.6): 8 bytes a row
  of hashes and, where the column has NULLs, a validity bit; a host-side
  dictionary of every distinct text; and a second pass over the strings at
  upload, which hashes each one again. A store that already holds the column as
  a predicate lane for another statement shares it. The wrapper's
  `_lane_of` and the extension's `gpu_rewrite_ast` both look a column up among
  the predicate lanes first, so the fix is the wrapper's alone. Several key
  columns, DECIMAL / DATE / integer / packed / computed integer keys, and the
  predicates DuckDB evaluates as a lane of their own (`NOT IN`, `IS DISTINCT
  FROM`, `LIKE`, `coalesce(...)`, an `OR`) were never affected: they read the
  column's own lane already.

### 4.6 Device-side predicate mask (`WHERE`)
Most real `GROUP BY` queries filter first. The resident set for a table
includes the columns that appear in `WHERE` clauses of matched shapes (§5
decides which); at query time the conjunction of comparisons is compiled to a
small predicate program (column, op, constant) evaluated on the device into a
selection mask. Two execution variants, both built and both in the gate:
(a) a masked reduce that reads one flag per element (cost ∝ rows in), and
(b) compaction of the sorted permutation (`DeviceSelect::Flagged` on CUDA,
the v0.6 block compaction on Metal) followed by the ordinary reduce over
survivors (cost ∝ rows out plus one select pass). Variant (a) must drop
groups whose every row was masked out — native emits no row for an empty
group — which the `count_star = 0` test on the tuple gives for free. At 1%
selectivity (b) wins by a wide margin, at 90% (a) wins; the §9.1
selectivity sweep fixes the crossover per backend and it becomes a
threshold. A predicate on the **key** column (`WHERE k BETWEEN …`) is a
binary search on the sorted key cache — a contiguous range at zero per-row
cost — and is handled before either variant.

Comparisons on DOUBLE predicate columns use DuckDB's total order, not IEEE
compare: NaN is greatest, `NaN = NaN`, `-0.0 = 0.0`. The mask kernel maps
f64 to an order-preserving u64 (the mapping the f64 top-k already uses) and
compares integers. `'nan'::DOUBLE > 5` is true natively and must be true on
the device; the parity scenarios include NaN and ±inf rows under every
operator.

**The literal a lane is compared with is the literal DuckDB compares with
(2026-11-26).** A term `col <op> literal` is not compared in the column's type:
DuckDB binds the pair by its implicit-cast rules and casts one side or both.
`f = 0.1` over a FLOAT column casts the literal to FLOAT (0.10000000149011612);
`z = 2.5` over a SMALLINT casts both to DECIMAL(6,1); `f = 1e0` widens the
column to DOUBLE; `d = 0.1e0` rounds a DECIMAL column into DOUBLE; a literal
with 35 decimals casts a BIGINT column to DECIMAL(38,35), which raises
natively for any value past 999. A BETWEEN's three operands and an IN list's
members are bound to ONE type: `ii BETWEEN 1.00000000000000001 AND 2e0` is
compared in DOUBLE, lower bound included, and so is a DECIMAL beside a 23-digit
integer. The wrapper (`python/gpudb/_literals.py`) gives every term its literal
as the comparison type holds it, deciding from every literal of the term's node:

- an integer / DECIMAL column against integer / DECIMAL literals whose digits
  fit DECIMAL(37), a FLOAT / DOUBLE column against DOUBLE literals or integers
  the float type holds exactly, an integer column of at most 32 bits against
  DOUBLE literals, and a BIGINT column whose zone-map bounds stay inside
  ±2^53 against DOUBLE literals are decided from the types alone, with no query
  (the test suite pins these rules against DuckDB's own binding, term by term);
- anything else is bound by DuckDB — the term's own node over a NULL of the
  column's type, `json_serialize_plan(..., optimize := false)` — and the
  comparison type and every cast are read off the bound plan; DuckDB then casts
  each literal to that type itself. The binding depends on the operands' types,
  not on a DECIMAL or DOUBLE literal's value, so it is kept per term shape: the
  first sighting of a shape costs three round trips, a new literal of a known
  shape one (the cast), a literal seen before none;
- a comparison the lane image cannot reproduce declines with reason `shape`:
  the column rounded into DOUBLE (a DECIMAL column, or a BIGINT not known to
  stay inside ±2^53, against a DOUBLE literal), the column cast into a type that
  does not hold every value of its own, a literal that does not cast (native
  raises, or answers, itself), a `CAST('…' AS DOUBLE)` whose text is not the
  canonical spelling of a double (DuckDB's cast rejects texts Python's float()
  accepts). Such a decline is the literal's, not the template's: another
  literal of the same template is decided on its own;
- a value the lane cannot hold makes the term constant instead of raising:
  `=` and `IN` never true (`lane is null; lane is not null`, also for
  `IN (NULL)`), `<>` true on every non-NULL row (`lane is not null`), and a
  bound past the BIGINT range or ±inf is always or never true by DuckDB's order
  (NaN above everything).

**A DATE / TIMESTAMP literal's value is DuckDB's (2026-11-27).** The matcher
reads `DATE '…'` / `TIMESTAMP '…'` text with Python's `date.fromisoformat` /
`datetime.fromisoformat`, which take forms DuckDB's cast rejects —
`'20200101'`, `'2020-W01-1'`, `'2020-01-01 10'`, `'2020-01-01 10:00:00,5'`,
`'20200101T100000'`, a lower-case `t` — and which forms it takes depends on
the Python version. Those statements raise `ConversionException` natively and
answered rows through the wrapper, on the first sighting (the extension's
renderer declines such text as "not a plain literal", and that decline hands
the statement to the reference renderer, §4.25) and on a re-plan with new
literals alike. Now every temporal literal the matcher read is cast by DuckDB
too (`Connection._check_temporal_literals`, from `_resolve_literals`, so the
decision and every re-plan pass through it): a text DuckDB rejects, or reads
as another lane image, declines the statement (literal-sensitive: another
literal of the template is decided on its own). The parser in use is
therefore the intersection of the two — a subset of DuckDB's that yields the
same value by construction. The cast's answer does not depend on TimeZone
(measured under three zones on 1.5.6, 2.0.0 and 2.0.1; an offset in the text
is ignored by a TIMESTAMP cast on all three), so it is kept per (type, text)
for the process. DuckDB itself differs between versions here (`'2020-01-01 '`
with a trailing no-break space is a date on 1.5.6 and an error on 2.x; a zone
name after the time is accepted on 2.x only), which is why the text is never
judged by a rule of the wrapper's own. Of the other declines the extension's
renderer hands to this renderer (`_scalar_literal_decline`: "constant",
"threshold", "IN list with no representable value"), only typed text
literals can be rejected by DuckDB at all — a numeric or string token always
parses — and the one other text literal the matcher reads,
`CAST('…' AS DOUBLE)`, is accepted only in the canonical spellings
(`repr` of a double, `inf`, `-inf`, `nan`), each of which DuckDB's cast reads
to the same value on all three versions.

The admission on zone-map bounds is re-taken after any write: a write through
the wrapper drops the writing connection's decisions and counts the family's
writes (`_invalidate_all`), so a sibling cursor's cached decision that read
bounds is taken again too, and a foreign write to the database file goes the
same way (§5.9); an in-process writer the wrapper did not open stays the
documented gap of §0. A write the wrapper does not see that changes the row
count — a raw DuckDB cursor of the same database — is caught by the staleness
guard, which rebuilds the set but keeps the decision; before that set is
uploaded again, the bounds of every BIGINT WHERE column the decision could
admit a DOUBLE literal on are read again (metadata only, once per
invalidation of the set, at the same moment as a packed key's, §4.4), and if
they have left ±2^53 the decision is taken again and the literal declines
(`Connection._term_bounds_left`).

The extension's renderer (`gpu_rewrite_ast`, which draws a template's first
execution) compares a FLOAT column with the literal's DOUBLE, drops a `<>` it
cannot represent — which lets NULL rows through — and rescales a DOUBLE HAVING
threshold in double arithmetic (`sum(d) >= 0.55e0` on DECIMAL(15,2): 55.000000000000007,
ceiling 56, the group whose sum is 0.55 dropped). The wrapper draws the program
and the device HAVING filter itself first and keeps the extension's statement
only when it carries the same ones; otherwise, and when the extension declines
because of a literal alone (`z = 2.5`, a `CAST('0.45' AS DOUBLE)` that a round
trip through DuckDB 1.5's renderer writes), the reference renderer draws the
statement, as it already does for every later literal of the template. A HAVING
literal the device filter cannot take exactly (a DOUBLE, a value outside
BIGINT, more than nine decimals) is then compared, in the reference renderer's
statement, by DuckDB with the typed aggregate. Nothing raised while drawing a
decided statement reaches the user: the statement runs on DuckDB
(`_rewrite_text`, and a last net around routing that remembers the failure
until the next write, and that drops the resident sets — or fails the
statement — before a statement that may write runs). An interrupt is never
turned into a decline: every query the wrapper makes on the user's connection
while it routes a statement (the big-table probe, resolution, a serialize,
DESCRIBE, statistics, a bind probe, the extension's renderer, an eager upload)
is the statement's, so an interrupt of any of them reaches the user as DuckDB's
InterruptException and nothing that helper half-learned is kept — every broad
handler re-raises it first (`_interrupt.raise_if_interrupt`), and an
interrupted eager upload drops what it built and leaves the set waiting, with
no attempt counted and no refusal remembered. The residency worker's own
interrupts (it interrupts its upload cursor to yield to a user statement, §5.5)
stay on its thread.

**The mask stage is one pass (Metal, 2026-09-18).** It used to be one kernel
dispatch per term: each of them read a byte of the mask and wrote one back to
look at a single lane, so a five-term WHERE walked a 60 MB mask ten times and
cost 2.9 ms plus 3.3 ms a term at SF10, independent of the lane's width and of
what survived. `gpred_eval` — the per-row evaluation of a whole conjunction
that §4.12's global aggregate and the direct reduce (`docs/RESIDENT_COLUMNS_DESIGN.md`
§7) already call — now serves the mask stage too: `gbx_fused_mask_i64` reads
each distinct lane once, evaluates every term for the row and writes the byte
once. Term for term the answer is the one the loop produced (a NULL cell fails
every comparison and `In`, `IsNull` / `IsNotNull` read the validity bit, an F64
lane compares on the total-order image, a narrow lane widens on load).

Beside it, the mask the reduce reads. The sort path visits rows through the
permutation, so `mask[perm[i]]` was gathered once to count the survivors of the
key range and again for every payload. The counting pass (`gbx_sel_smask_i64`)
now keeps its gather as a second mask in SORTED order, and the masked reduce
(a) and the compaction (b) read that sequentially: one random gather per call
instead of one per payload plus one.

The lanes are bound one buffer pair each, so the fused pass holds the same
12-distinct-lane bound as the global aggregate; a WHERE over more columns than
that keeps the per-term loop, which binds one column at a time. So does a
device that will not build the fused pipelines — the capability lesson of
`docs/RESIDENT_COLUMNS_DESIGN.md` §7 applies unchanged, and a refusal is a
fallback, never a throw. `GPUDB_METAL_MASK_PATH=fused|legacy|permeval|auto`
chooses (default `auto` = fused), `gpu_last_stats()` reports it as
`path=sort/fused`, and `GPUDB_METAL_TRACE_EXACT=1` names it per call.
`permeval` is the third shape the sweep compared: evaluate the WHERE at
`row = perm[i]` and write only the sorted-order mask, which trades a
sequential read per lane for a random gather per lane and loses everywhere the
key range is large (BENCHMARK.md).

### 4.7 DOUBLE summation — not on the transparent path
Native `sum(DOUBLE)` is order-dependent: the same table gives different
last-ulp results across thread counts and insert orders, and a 1-ulp
difference flips a `HAVING` or a top-k tie, changing the row set. "Same as
native" is therefore not definable for DOUBLE sums, and v0.7 does **not**
rewrite statements whose aggregates have DOUBLE or FLOAT inputs (`sum`,
`avg`; `min`/`max`/`count` on DOUBLE are exact and are rewritten). Those
statements run native at native speed. The explicit `gpu_*` functions keep
their DOUBLE paths with the parity tolerance `groupby_parity_check.sh`
already applies, and the device result there is deterministic run to run
(fixed reduction tree, no atomics on either backend), which the docs may
state. The double-double option stays a setting on the explicit path.
This is revisited only if a definition of exactness against native ever
exists for it.

### 4.8 Key joins, materialised on the device
The join shapes analytics SQL is made of are fact-to-dimension: `lineitem
JOIN orders ON l_orderkey = o_orderkey`, then `orders JOIN customer`, and so
on. The dimension side is joined on a primary / unique key, so every fact row
has at most one match and the inner join is *a subset of the fact rows with
dimension columns attached*. That is an exact row set of the §4.6 kind, and
it is produced on the device once and kept:

`Aggregator::join_materialize(probe_key, build_key, out lanes)` takes two
resident row sets and returns a NEW one in the `upload_rows_exact` layout
(lane 0 = the GROUP BY key, probe order kept, NULLs under each lane's
validity bitmap as §4.1 describes — the joined set has no NULL join keys,
since an unmatched probe row is absent).
Each output lane is a probe lane (copied) or a build lane (gathered through
the match). Every form of §4.1–§4.6 then runs over the joined set unchanged —
plain, `WHERE` on columns of either table, device `HAVING`, top-k — and an
output lane can probe a further dimension, so snowflake chains are repeated
calls. Semantics are native's: NULL join keys never match, a fact row
without a match is absent, a gathered cell is NULL iff its source is. The
result is bit-identical across backends, row for row.

The build key MUST be unique among its non-NULL cells; the operator verifies
it on the device (one pass over the sorted keys) and throws `build key not
unique` otherwise, and the statement then runs native. Many-to-many joins,
outer / semi / anti joins, non-equality conditions and joins whose result is
returned row by row (no GROUP BY) are not rewritten: the first multiplies
rows (a different operator), the last is bound by moving the rows back
through DuckDB (rule 1, same finding as the plain form at millions of
groups).

Metal: the build key's sort cache (sorted keys + permutation) is the index;
one kernel binary-searches every probe key and classifies the row, block
counts + a host scan give the destinations, one gather kernel per output
lane clears validity bits atomically. TPC-H SF1 on an M4 Max: 6.0M × 1.5M
rows joined with four output lanes in 12 ms warm (25 ms including the build
side's sort); SF1 statements over the joined set, identical to native:
GROUP BY o_custkey 1.44×, top-10 customers 4.29×, three tables by
c_nationkey under a date predicate 4.17× (min of 5, statement vs statement,
operator-level).

SQL: `gpu_join_materialize(out, probe, probe_lane, build, build_lane,
'p.<lane>, b.<lane>, ...')` publishes the joined set under `out`; it goes
stale as soon as a base set it was built from is stale, dropped or replaced
(checked by identity on every use). A joined set built from another joined
set inherits that set's base sets as its sources — the rows were copied — so
the intermediate sets of a chain are dropped as soon as the chain is done.

**Plain SQL (the wrapper).** A statement whose `FROM` is a join is *lowered*
to the single-table shape before anything else looks at it
(`python/gpudb/_join.py`): the join tree is flattened, every `a.x = b.y`
conjunct of the `ON` clauses and of `WHERE` between two tables becomes a join
edge (the other `ON` conjuncts of an inner join are `WHERE` conjuncts and
move there), column references are resolved to their tables (aliases,
unqualified names that are unique across the join) and rewritten to the
columns of one virtual table named as the root table. The matcher, the type
checks, the thresholds, the pure rewrite scalar and the renderer then run
unchanged on the lowered tree. The root is the largest table from which every
edge points at a unique column; uniqueness comes from a `PRIMARY KEY` /
`UNIQUE` constraint or from one `count(c) = count(DISTINCT c)` scan, cached
until the next statement that can change data. No such root → native.

Residency: one exact set per base table under its own identity tag
(`…:<lanes>:join`; a dimension's lane `k` is its unique key, so its sort
cache is the join index), then the `gpu_join_materialize` chain from the root
outwards, the last step laying the lanes out as `key, payload, predicate
lanes` — the order the rewriter addresses. In the residency manager the
joined set is a *derived* set: it is picked only when every source is ready,
its steps run in idle windows like an upload's finish, and invalidating a
source invalidates it. The rewritten statement carries one staleness guard
per base table (`gpu_assert_rows(<base tag>, (SELECT count(*) FROM <table>))`,
context field `guards`), so a write to any joined table from any connection
is caught exactly as for a single table; the wrapper then re-uploads that
table and materialises again.

Thresholds (`_thresholds.py`, from `scripts/transparent_gate.py`'s join
sweep, TPC-H SF1 on an M4 Max, identical rows on every line): native has to
run the join whatever the group count, so there is no lower bound on groups
(25 groups: 2.3–4.4×); HAVING 1.4–7.4×, top-k 1.6–4.0×; the plain form
1.25–1.28× at 100K groups returned, 1.09–1.13× under a 9–49% `WHERE`, and
0.92–0.99× at 32K groups under a 3% `WHERE` — a selective dimension filter
makes native's join tiny while the resident operator still masks every fact
row; declined. SF10 (60M × 15M rows): all 78 swept rows win, the plain form
1.08–1.28× at 1M groups returned, HAVING / top-k 2.0–9.9×, few-group shapes
up to 18×.

Not covered yet: a multi-column GROUP BY whose components come from
different tables (the packed key is computed per table at upload), composite
and non-integer join keys, and other language wrappers (the lowering lives in the Python wrapper; the
scalar only needs the `guards` field).


A probe-side base set holds its lanes as (k, v, BIGINT, DOUBLE, VARCHAR); slot k
of a set that is not a dimension is whichever BIGINT lane comes first. When that
was a predicate lane — a dictionary key (DECIMAL, alone or with a VARCHAR) that
is also a WHERE column, with no integer payload — `gpu_join_materialize` read
it back as the set's key and the joined set had no BIGINT predicate lane: the
WHERE program's `i0` raised at execution (gate `e1c7dd45a357`, found 2026-11-27;
`execute()` fell back, `sql()` raised at fetch). The join column takes slot k
instead whenever a predicate lane would have (`_join.plan_residency`).
### 4.9 Several payload columns in one statement
`SELECT k, sum(a), min(b), avg(c) ... GROUP BY k` reads three payload columns.
The resident set needs no new layout: the first payload is lane `v`, every
other one is a BIGINT predicate lane of the same set (DECIMAL as its unscaled
integer, exactly like `v`), whether or not the `WHERE` also reads it — the
identity tag lists it among the set's columns, so one set serves both uses.

`Aggregator::groupby_exact_masked_multi(keys, payloads[], filter_payload,
preds, filter)` returns one row-aligned result per payload; the shared columns
(keys, `count(*)`) ride on the filtered payload's result. The default
implementation is one single-payload pass per column: every pass sees the
same keys and the same mask, hence the same groups in the same order, so the
passes are zipped by position, and under a HAVING / top-k the filtered
payload runs first and the others are looked up by key. Metal overrides it:
the mask, the selection (range, compaction) and the run starts are computed
once, only the reduce (chunk partials → finalized tuple) repeats per payload,
all extra payloads in one command buffer; the filter stage runs on the
filtered payload's tuple and the others are gathered from shared memory by
key. Measured with three payloads on TPC-H SF1: the unfused version lost 20
gate rows (0.56–0.99×, each extra payload repeating the mask and the
grouping), the fused one none.

SQL: `gpu_groupby_exact_multi(name, program, 'v, i0, i2', filter)` →
`key, count_star`, then per payload `sum<p> HUGEINT, count<p>, min<p>, max<p>,
avg<p> DOUBLE`; `filter` is `''`, `'having <p> <agg> <cmp> <threshold>'` or
`'topk <p> <agg> <k> <asc|desc>'`. Projection pushdown skips the payloads and
columns a statement does not read. Both rewrite engines emit it when a
statement aggregates more than one column (or one that is resident on a
predicate lane); a single payload on lane `v` keeps the single-payload
functions. Per-payload typing (DECIMAL scale, native `min`/`max` type) and the
HAVING threshold's rescale follow the payload the aggregate reads.

Thresholds: every extra aggregate is another output column on both sides, so
the plain form's margin shrinks (1.01–1.09× with three payloads, one 0.93×
under a three-term `WHERE`; 1.00–1.08× at 100K groups over a join) and
`_thresholds.py` sends the multi-payload plain form native under a `WHERE`,
above 50K groups on a single table and above 20K groups over a join. HAVING
and top-k keep their wins (1.06–3.0× single table, up to 4.8× over joins).

### 4.10 Computed lanes: expressions as columns
A deterministic, row-local expression over the columns of one table is, for a
GROUP BY, just another column of that table. The wrapper
(`python/gpudb/_exprs.py`) lowers such an expression to a *virtual column*
`x_<hash>` before the matcher sees the statement: DuckDB itself evaluates the
expression while the table is uploaded (`gpu_upload_rows_exact(..., <expr>,
...)`), so its semantics, NULL handling, casts and typing are native's by
construction, and everything downstream — matcher, type checks, thresholds,
the pure rewrite scalar, the renderer, the join planner — handles an ordinary
column. The scalar needed no change: it receives the lowered tree and a
context whose `columns` include the virtual ones.

Where an expression may stand:
- the argument of `sum` / `count` / `min` / `max` / `avg` → a payload lane;
- a GROUP BY expression, with its repeats in SELECT and ORDER BY → a key
  (BOOLEAN keys travel as 0 / 1 and come back typed BOOLEAN);
- `expr <op> constant`, `expr IN (...)`, `expr BETWEEN ...`,
  `expr IS [NOT] NULL` → a predicate lane compared on the device;
- any other `WHERE` conjunct (`OR`, `LIKE`, column-vs-column, a function
  predicate) → a BOOLEAN lane kept where it is TRUE, which is SQL's `WHERE`.

Accepted inside an expression: column references, constants, casts, `CASE`,
comparisons, `AND` / `OR` / `NOT`, `IS NULL`, `BETWEEN`, `IN` lists,
`COALESCE`, and every function `duckdb_functions()` lists as a scalar with
stability `CONSISTENT` in all its overloads (built-in macros such as `nullif`
when their definition names nothing else). Not accepted: `VOLATILE` and
`CONSISTENT_WITHIN_QUERY` functions (`random()`, `now()`, `nextval()` ...),
functions that read session state (`current_setting`, `getvariable`, ...),
user macros, subqueries, windows, lambdas, parameters, aggregates, and an
expression over columns of two joined tables (a lane belongs to one table's
set). The expression's type decides what it can be: integer family / DECIMAL
as a payload (DOUBLE declines as `double`, as for a column), those plus DATE /
TIMESTAMP / VARCHAR / BOOLEAN as a key, any of them plus DOUBLE as a
predicate. A DECIMAL wider than 18 digits is allowed for an expression (`a *
b` is typed wide but holds small values): a value that does not fit fails the
upload's BIGINT cast, the set is never published and the statement stays
native.

Identity: the virtual column's name is a hash of the table and the
expression's SQL, so the same expression in another statement reuses the
lane, and the identity tag lists it like a column. A literal *inside* an
expression (`substr(s, 1, 2)`, a LIKE pattern, the constants of an `OR`) is
part of that identity, while the statement cache normalises literals away —
so a decision that involves such a lane is marked literal-sensitive and each
literal tuple gets its own decision (at most 16 per template; beyond that the
statement runs native). Each distinct expression is its own resident lane:
an application that repeats its statements pays one upload per expression, an
ad-hoc stream of ever-new patterns never becomes resident and runs native
throughout.

Decision-time probes (selectivity, a computed key's bounds and distinct
estimate) read the virtual columns from a derived table `(SELECT *, <expr> AS
"x_..." FROM <table or join>)`; they run once per template.

TPC-H SF1 through the wrapper (M4 Max, identical rows): revenue by order
under a three-table join with date predicates (Q3 shape) 2.2×, revenue by
nation over four tables (Q5 shape) 3.8×, the Q12 `CASE` sums with
column-vs-column predicates 1.9×, `GROUP BY extract(year ...)` with `NOT
LIKE` 4.8×, `substr` key (Q22 shape) 2.3×; the gate's `--exprs` sweep
(`sum(l_extendedprice * (1 - l_discount))`, computed predicates) has 96
rewritten rows at 1.06–7.6×, none below native. Shapes with a handful of
groups over a single table (Q1) stay native under the existing `min_groups`
threshold: the resident reduce walks a huge group serially and loses there.

### 4.11 Expressions over aggregates, compound HAVING
`sum(a) / count(*)`, `100 * sum(x) / sum(y)`, `max(p) - min(p)`, `HAVING
sum(a) > 10 AND count(*) > 5`, `ORDER BY sum(b) - sum(a)` are not aggregates
the device computes; they are projections over aggregates it does. The
wrapper (`python/gpudb/_split.py`) splits such a statement in two: an INNER
GROUP BY that selects every group key (`__k<i>`) and every distinct plain
aggregate (`__g<i>`) the statement mentions, and an OUTER statement — the
original select list, HAVING and ORDER BY with those subtrees replaced by
column references — over `(<inner>) AS gpudb_q`. The inner statement is an
ordinary transparent shape (columns or computed lanes, joins, several
payloads) and goes through the whole existing path; the outer one is plain
SQL that DuckDB evaluates. Because the inner outputs carry native's values
AND types, the outer expressions see exactly what native's would and produce
the same values and types; their names are pinned by aliasing every outer
select item with the original statement's DESCRIBE name. A HAVING that is one
aggregate-vs-constant comparison stays in the inner statement (the device's
HAVING); anything else becomes the outer WHERE. The decision is
literal-sensitive (the outer text carries the literals). Declines: `avg` over
DECIMAL and DOUBLE aggregates inside the expression (the inner declines),
DISTINCT / FILTER aggregates, windows, subqueries, a bare column that is not
a group key.

### 4.12 Aggregates without GROUP BY
`SELECT sum(x), count(*) FROM a [JOIN b …] WHERE …` has one group — TPC-H Q6's
shape. It is not a GROUP BY with a constant key: there is no key at all, so
there is nothing to sort, nothing to permute and no sort cache to build. The
operator is `Aggregator::aggregate_exact_masked(pays, n_pays, preds, n_preds)`,
ONE pass over the rows in storage order: each thread evaluates the whole `WHERE`
program for its row on the (narrow) predicate lanes, folds the surviving row
into its payload accumulators — 128-bit sum, count, min, max per payload, plus
the shared `count(*)` — and the threadgroup reduces them into one partial block
that the host merges. `global_supported()` is its rule-1 gate, as
`exact_supported()` is the exact GROUP BY's. Semantics are exactly one group of
`groupby_exact_masked_multi`: a row failing the mask takes part in nothing
including `count(*)`, a NULL payload cell is skipped by the aggregates and
counted by `count(*)`, a payload with count 0 gives NULL sum / min / max / avg —
which is what native returns over an empty input, so the operator's single row
IS native's answer however selective the `WHERE` is.

SQL: `gpu_agg_exact_global(name, program, payloads)` → `count_star`, then per
payload `sum<p> HUGEINT, count<p>, min<p>, max<p>, avg<p> DOUBLE`; `payloads` is
`'v, i0, i2'` as §4.9 spells it, or `''` for `count(*)` alone; the `program` is
the WHERE program of §4.6. Projection pushdown skips the payload columns the
statement does not read. A set only global statements use carries the tag extra
`global` and writes lane 0 as `-`: the store view synthesised for it has no key
column, so neither `acquire()` nor the wrapper's `gpu_prepare_resident` post-step
sorts a 60M-row lane for nothing. Over a join the set is the join's materialised
result, whose lane 0 is an ordinary lane — it stays, and no operator reads it as
a key.

The statement still goes through the split of §4.11: the inner statement is the
aggregate, the outer selects it, and because a global aggregate's HAVING filters
one row it always sits in the outer statement (no row in, no row out). The outer
form is `FROM (SELECT 1) LEFT JOIN (<inner>) ON true` with `coalesce(count, 0)`,
which is now belt and braces — the operator returns its row whatever happens —
and costs nothing. The C++ statement rewriter has no global form (it matches a
GROUP BY), so a global plan is rendered by the reference renderer alone.

Thresholds. One row out means no output-size risk at all; what decides is how
much work native does per row, because a vectorised filter-and-sum is
memory-bandwidth-optimal on the CPU. Measured on `lineitem` slices of 3M to 60M
rows (M4 Max, warm, minimum of nine): the device wins from about
`rows × (1 + WHERE terms, counting at most three) = 60M` and nowhere below it —
20M × 3 terms 1.39×, 30M × 1 term 1.66×, 60M × 0 terms 1.42×, 60M × 5 terms
(Q6) 2.48× — while 10M × 3 terms 0.93×, 10M × 5 terms 0.97×, 20M × 1 term 0.99×
and 30M × 0 terms 0.99× all lose. `_thresholds.py` takes that bound with a row
floor of 16M under it, so TPC-H Q6 runs on the device at SF10 (15.0 ms native,
6.1 ms transparent, kernel 5.6 ms) and stays native at SF1, where `lineitem` is
6M rows and the two sides measure within noise of each other. Over a join the
comparison is against native's join rather than its scan and the device wins
from SF1 on — 3.9–7.1× at SF1, 10.5–17.7× at SF10 — so there is no floor there.

History: before this operator the shape was forced through the GROUP BY
machinery as a constant key, which built a sort cache and gathered a permutation
for one group and measured 2.9 ms against native's 2.0 at SF1 and 25 against 17
at SF10 — which is why the wrapper's fast path used to skip single-table
statements without a GROUP BY altogether.

### 4.13 Joins the device operator cannot express: upload the join's result
§4.8 covers joins that are "fact rows with dimension columns attached". A
LEFT JOIN, a many-to-many join, `USING`, a composite or non-integer key, an
`ON` clause with more than an equality, a GROUP BY whose keys come from two
tables, an expression that mixes columns of two tables (`CASE WHEN p_type LIKE
'PROMO%' THEN l_extendedprice * (1 - l_discount) …`, TPC-H Q14) are not that.
For them the computed-lane idea (§4.10) is applied to the FROM clause: DuckDB
executes the join — once, inside the background upload — and the resident set
holds lanes of the join's RESULT. Any lane is then an expression over the
joined row, evaluated by DuckDB, so semantics are native's by construction.

`_join.lower_upload` accepts INNER / LEFT joins (explicit or comma syntax) of
base tables in which every table is tied to the others by at least one
equality — a cross product is never uploaded — and lowers the statement to
the same single virtual table as §4.8. Equalities written in `WHERE` move
into the upload's `WHERE`; `ON` clauses stay where they are (a LEFT JOIN's
`ON` predicates decide matching, not filtering) and are validated like
computed lanes. `USING` columns resolve to the left side, which is the merged
column's value for the join types accepted. The upload statement is
`gpu_upload_rows_exact(...) FROM (SELECT <lanes>, <leftmost table>.rowid AS
rowid FROM <the FROM clause> WHERE <equalities>)`: every result row of an
INNER / LEFT join has exactly one row of the leftmost table, so the existing
row-id segmentation uploads the join in idle-time pieces like a table.

Staleness: a set built from a join has no table of its own to count. The
extension gains `gpu_note_rows(tag, n)`, a column-less SENTINEL set that
remembers a base table's row count at upload time; the rewritten statement
carries one `gpu_assert_rows(<sentinel>, (SELECT count(*) FROM <table>))` per
base table (the `guards` context field of §4.8), and the residency manager
makes the uploaded set depend on its sentinels.

Order of attempts: the device join first (its base sets are shared between
statements and re-materialise in milliseconds); when it declines for shape,
the upload; when the select list holds expressions over aggregates, the split
of §4.11 around whichever of the two answers the inner statement. A join
whose result exceeds four times its largest table (or 2^32 rows) is declined
before anything is uploaded (`threshold`).

Metal: a LEFT JOIN can put most rows into the NULL-key group (every unmatched
row has a NULL dimension key); that group is folded on the host, which cost
several ms serially (gate: 0.72–0.90× on such a shape) and is now folded by
up to eight threads. Gate, TPC-H SF1: LEFT JOIN with an `ON` predicate and a
composite-key join, all forms, 60 rewritten rows at 1.03–7.9×. Through the
wrapper: Q14 1.6×, a Q19-style `OR` across two tables 2.2×, the full Q3 with
its three-column GROUP BY over two tables 1.5×.

The set is the join's result, so a constant in the join's ON (or edge) text
is inside the set and its name, not in the rewritten statement. A decision
whose join text holds one is therefore literal-sensitive (each literal tuple
of the template is decided, and named, on its own); re-planning a new literal
over the old set answered for the old literal (found 2026-11-27, on main too).

### 4.14 Nested rewriting: a rewritable SELECT inside a statement DuckDB keeps
`o_orderkey IN (SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING
sum(l_quantity) > 300)` (TPC-H Q18), a derived table that aggregates before
the outer statement groups again (Q13), a CTE, a scalar subquery, the arms of
a UNION: the statement as a whole is not a transparent shape, but a SELECT
inside it is. When the whole statement declines for shape (or reads something
without an identity of its own — a CTE, a view, a derived table), the wrapper
walks the tree top-down, and every SELECT node that aggregates is offered to
the ordinary path as a statement of its own (`json_deserialize_sql` of the
node): its own decision, thresholds, residency, guards and measured check. A
SELECT that is accepted is not descended into; its rewritten SQL is
serialized back and spliced in place of the node, the outer statement stays
DuckDB's, and the result is one SQL text. A correlated subquery does not bind
on its own, so it declines by itself. The composed statement is checked once
against the original with `DESCRIBE` (names and types), cached by exact
statement text (a nested plan is literal-sensitive by construction), and
guarded per sub-statement: a stale set in any of them falls the whole
statement back to native.

TPC-H SF1: Q13 18.4 → 2.0 ms (the inner LEFT JOIN + GROUP BY is an uploaded
join, §4.13), Q18 13.6 → 8.7 ms (the IN-subquery is the device HAVING over
1.5M groups; the rest of Q18 stays native).

`GROUP BY <select alias>` (`SELECT l_suppkey AS supplier_no … GROUP BY
supplier_no`, Q15) is resolved during expression lowering, only when no
column of the statement has that name, so the resolution cannot differ from
DuckDB's.

### 4.15 Wide keys and DECIMAL keys
Up to three integer / temporal keys are packed (§4.4). Four to eight keys of
any supported type, and any key with a VARCHAR or DECIMAL component, are one
hashed tuple with a dictionary (§4.5): every component travels as text
(`CAST(col AS VARCHAR)`, exact for the integer, temporal and DECIMAL types)
and is cast back to its native type on the way out. A `WHERE` on a component
reads that column through its own predicate lane; a single DECIMAL key is no
exception (its key lane holds the hash of the TEXT, which a numeric literal
cannot be compared with) and the pure rewrite function declines such a
`WHERE` when the context gives the column no lane.

The dictionary of a wide key is large (TPC-H Q10 groups by seven customer
columns including the comment: ~100K tuples), and `gpu_resident_dictionary`
copies and sorts all of it per statement — Q10 measured 0.46×. After a device
HAVING or top-k only a handful of keys are left, so those forms decode each
surviving key with the scalar `gpu_resident_dict_component(tag, key, i)`
instead of joining the dictionary: Q10 17.5 → 4.0 ms (4.4×). The plain form
returns every group and keeps the join. Columns without a zone-map distinct
estimate (VARCHAR) get one `approx_count_distinct(hash(keys))` scan per
statement template.

### 4.16 Select-project-join derived tables
`SELECT supp_nation, l_year, sum(volume) FROM (SELECT n1.n_name AS
supp_nation, extract(year FROM l_shipdate) AS l_year, l_extendedprice * (1 -
l_discount) AS volume FROM supplier, lineitem, … WHERE …) AS shipping GROUP BY
…` (TPC-H Q7, Q8, Q9): the derived table only renames and computes columns of
a join — no aggregate, DISTINCT, GROUP BY, LIMIT, window, set operation or
sample — so folding it into the outer statement changes nothing, and the
folded statement is an ordinary shape (joins, computed lanes, the split).
`python/gpudb/_flatten.py` replaces every outer reference to a derived column
by a copy of its defining expression, merges the two WHERE clauses, takes the
inner FROM, and aliases every select item with the ORIGINAL statement's
output name (folding changes auto-names: `sum(vv)` would become `sum((v *
2))`); innermost derived tables fold first, a single CTE that is the FROM
folds the same way. The folded text is checked once against the original with
DESCRIBE and is only used to decide and to build the rewritten statement:
when the rewrite declines, the original text runs.

Q8 joins eight tables, and it exposed the cost of the multi-table staleness
guard: eight `(SELECT count(*) FROM t)` scalar subqueries in one SELECT took
3.8 ms — DuckDB's join-order search over eight one-row relations — against
0.05 ms for one count and 2.7 ms for the whole device operator (Q8 measured
0.96×). The guard is now `SELECT bool_and(ok) FROM (SELECT gpu_assert_rows(tag,
count(*)) AS ok FROM t1 UNION ALL …)`: 0.27 ms for eight tables. Q8 2.5×, and
every multi-table statement gained (Q5 3.6 → 4.8×, Q9 6.7 → 8.2×).

A `*` of the statement over a derived table expands to the derived table's
columns; folded, it would expand to the base table's, under the same names
but without their definitions. `SELECT k, sum(v) FROM (SELECT * FROM (SELECT
k, v + 100 AS v FROM t) u) w GROUP BY k` was folded innermost-first into
`SELECT * FROM t` and summed `t.v` (every release since folding; found
2026-11-27 through a view whose body DuckDB's relational API had written as
`SELECT * FROM (…) AS unnamed_relation_…`). A level whose own clauses hold a
`*` (a subquery's `*` is its own; `ORDER BY ALL`, a `*` that names the select
list, does not count) is now folded only over a derived table that is itself
a bare `SELECT *`. Declined: a `*` over a derived table that selects
named columns, even plain ones (`SELECT * FROM (SELECT k, v FROM t WHERE …)`),
which folding could not tell from a table with more columns.

### 4.17 count(DISTINCT x)
No kernel: `SELECT k, count(DISTINCT x), sum(v) … GROUP BY k` becomes an inner
device GROUP BY over (k, x) and an outer statement in which DuckDB counts the
pairs per key — `count(x)` over the inner rows skips a NULL x exactly as
`count(DISTINCT x)` does — and re-aggregates the rest exactly: sum of sums,
sum of counts cast back to BIGINT, min of mins, max of maxs. `avg` over a plain payload does not
decompose and declines. Since 2026-09-18 the pass also takes `sum` / `avg` /
`min` / `max` (DISTINCT x) — over rows unique per (keys, x) the plain
aggregate of the pair column is the DISTINCT one — several DISTINCT columns
(the device groups by the tuple, DuckDB keeps a DISTINCT per column over the
far smaller result) and, over a join, no GROUP BY at all. A single-table
`count(DISTINCT x)` without GROUP BY stays native: DuckDB does it in 4–13 ms
at SF1 and the device would first return every distinct value. Every (key, x) pair travels back through DuckDB, ~0.25 ms per 1K
pairs, so the form has its own bound (`_thresholds.py`): up to 17K pairs
1.3–7.1×, 70K pairs 2.1–2.5× without a WHERE but 0.82–1.13× under a 9–10% one,
700K pairs 0.39–0.51× — declined above 100K pairs, above 20K under a WHERE,
and under a WHERE that keeps less than 5%.

### 4.18 Subquery predicates: EXISTS / IN / a correlated scalar subquery as a lane
A WHERE term that contains a subquery — `EXISTS (…)`, `NOT EXISTS (…)`,
`x IN (SELECT …)`, `x NOT IN (SELECT …)`, `v < (SELECT 0.2 * avg(…) … WHERE
inner.k = outer.k)` — is row-local from the outer row's point of view: its
value depends on that row's columns and on the contents of the tables the
subquery reads. It is lowered like any other computed lane (§4.10): DuckDB
evaluates it once per row during the upload (decorrelating it into a join, as
it would natively), the BOOLEAN result is a predicate lane, and the device
answers `lane = 1`. Three-valued logic needs nothing special: a `NOT IN` over
a set that contains a NULL is NULL for every row, the lane holds NULL, and
`= 1` rejects it exactly as WHERE rejects NULL.

What the subquery may contain (`_exprs._validate_subquery`): a plain SELECT
over base tables — no LIMIT, ORDER BY, sample, QUALIFY, window, DISTINCT ON,
derived table or CTE reference; CONSISTENT scalar functions only; aggregates
whose value does not depend on evaluation order (`count min max sum avg
bool_and bool_or`, and `sum` / `avg` only over non-floating columns). GROUP BY
and HAVING inside are fine (TPC-H Q18). Anything else declines and the
statement runs native.

**Scoping.** The lowerings rename columns (a joined column becomes a lane of
the virtual table; a computed expression is re-emitted in the upload's SELECT).
Inside a subquery only the references that reach OUT may be renamed, and a
renamed outer reference must still not be captured by the subquery's own FROM:
`FROM t o WHERE EXISTS (SELECT 1 FROM t i WHERE i.k = o.k + 1)` rewritten
carelessly to `… WHERE i.k = k + 1` binds `k` to `i` and is true for no row —
a wrong answer with no error. `_scope.mark` resolves each reference the way
SQL does, innermost scope first, and tags the ones bound inside; every outer
reference inside a subquery is emitted qualified with an alias the outer
relation always carries (`gpudb_o` in uploads, DESCRIBE and single-table
probes; `gpudb_j0` in join probes). The test suite holds self-correlated cases
in which every column name exists on both sides.

**Staleness.** A lane computed from another table is stale when THAT table
changes. Every base table a subquery reads gets a sentinel set
(`gpu_note_rows`) and an arm in the statement's guard; the wrapper's own writes
to it invalidate the dependent set; a foreign write trips the guard, the
statement falls back to native, and the set is rebuilt.

**Thresholds.** Native has to run a join for such a statement whatever its FROM
says, so the join bounds apply (`join=True`).

Three fixes this work exposed, all general:
- *Decode choice for dictionary keys.* TPC-H Q18 returns 57 groups keyed by a
  five-column tuple whose dictionary holds 1.5M entries. Joining the dictionary
  cost 416 ms per statement; decoding per key costs 4 ms. With every group
  returned the order flips (1410 ms joined, 2200 ms per key). The wrapper
  passes `decode_per_key` in the context when the rows that survive the WHERE
  number at most a quarter of the distinct key tuples; device HAVING and top-k
  always decode per key (§4.15).
- *Measured rule 1 without a native observation.* A session with eager
  residency never sees the statement run native, so the measured check (§9.1)
  had nothing to compare with. After the first three rewritten runs native is
  timed once, on a cursor of its own, for every template — the short ones
  most of all, see "two modes of a short kernel" in §9.1 — and the usual
  comparison decides; the decision is re-measured every 60 s.

- *A VARCHAR key with few groups under a WHERE.* With ONE expression payload
  the cell is a coin flip (median 1.07×, below 1.0× in a quarter of process
  process starts, on the main branch as much as on this one); from two expression
  payloads on it wins every time (1.08–1.59×, 27 cells). The exemption from
  `min_groups` now requires two (`string_key_min_computed_payloads`);
  `count(DISTINCT)` beside one expression payload keeps its own (1.25–1.84×).

Measured (Metal, SF1, `transparent_gate.py --subqueries`): EXISTS on lineitem
3.1–8.3×, NOT IN 1.4–6.1×, the Q17-shaped correlated scalar 3.3–13.3×, EXISTS
over a join 2.6–36×, IN over a join 1.15–6.4×; 185 rewritten cells, none below
1.0×, 31 declined by the bounds. TPC-H: Q4, Q17, Q21 move to the device and
Q18 becomes one statement — 15 of 22.

### 4.19 Aggregate spellings: FILTER, count_if, bool_and / bool_or
Some aggregates are another aggregate in disguise, and the identity is SQL's own:

    agg(x) FILTER (WHERE c)      =  agg(CASE WHEN c THEN x END)        agg in sum count min max avg
    count(*) FILTER (WHERE c)    =  count(CASE WHEN c THEN 1 END)
    count_if(c)                  =  CAST(sum(CAST(CAST(c AS BOOLEAN) AS INTEGER)) AS HUGEINT)
    bool_and(b) / bool_or(b)     =  CAST(min / max (CAST(b AS TINYINT)) AS BOOLEAN)

An aggregate skips NULL inputs and a CASE without ELSE is NULL for the rows the
filter rejects; over no qualifying row sum / min / max / avg / bool_* are NULL
and the counts 0 on both sides (a fixture pins that). `count_if` is not a count:
DuckDB sums the condition as an integer, so over a group whose condition is
NULL on every row, or over no row, it is NULL, and 0 only where some row's
condition is FALSE (measured on 1.5.6, 2.0.0 and 2.0.1; with a FILTER, the rows
the filter rejects are skipped). Until 2026-11-27 it was mapped to
`count(CASE WHEN c THEN 1 END)`, which answered 0 for the all-NULL group; the
release gate found it. The explicit cast to BOOLEAN is the implicit cast
`count_if` binds, and evaluates the condition once per row. `_aggs.normalise` rewrites
the top-level SELECT (select list, HAVING, ORDER BY) before the decision, in
the stage that folds derived tables (§4.16): output names are pinned as
aliases and names + types verified with DESCRIBE, otherwise the text is left
as written. The CASE / cast is a computed lane (§4.10), so no operator changed;
a CAST around the aggregate makes the statement the projected form (§4.11).
Left alone: DISTINCT or ordered aggregates with a FILTER, and anything the
lane rules refuse (a volatile function in the filter).

**The FILTER identity holds for values, not for errors.** DuckDB evaluates a
filtered aggregate's argument on every input row — the rows its filter
rejects included — and evaluates every arm of an AND, OR or BETWEEN in the
filter; `CASE WHEN c THEN x END` evaluates `x` only where `c` holds, and stops
an AND at its first false arm (measured on 1.5.6, 2.0.0 and 2.0.1:
`sum(CAST(s AS INTEGER)) FILTER (WHERE s <> 'abc')` raises natively over a
column holding `'abc'`; `count(*) FILTER (WHERE v > 1000 AND v = 'abc')`
raises on the implicit cast of `'abc'` though no row passes `v > 1000`;
`sum(100 // (v % 5)) FILTER (WHERE v % 5 <> 0)` raises on 2.x). The CASE form
answered rows for all three. So a FILTER is rewritten only when the CASE
cannot hide an error (`_aggs.filters_cannot_raise`, read off DuckDB's bound,
unoptimised plan, where the types and implicit casts are explicit): every
filtered aggregate's argument raises for no row — a column, a constant, a
comparison / IN / BETWEEN / IS NULL / NOT / AND / OR over such, a widening
cast of a column, a numeric literal the binder cast to the comparison's type,
or a text literal DuckDB casts without error now (`DATE '2020-01-01'`; a
constant's cast does not depend on the row) — and a filter holding an AND, OR
or BETWEEN raises for no row either. A filter without them is evaluated on
every row by both forms and may be anything. Everything else — arithmetic
(it can overflow or divide by zero), a function, a cast of a column that
narrows or parses — keeps its FILTER and DuckDB answers. Coverage: `sum(v)
FILTER (WHERE s = 'x')`, date-range and conjunctive comparison filters over
columns, `count_if(v > 5) FILTER (…)` stay on the device; `sum(a * b) FILTER
(…)` and `FILTER` over a parsing cast do not. A count_if / bool_* without a
FILTER evaluates its condition on every row in both forms and is unaffected.

The device lanes themselves can only raise MORE than DuckDB, never less: a
computed lane (§4.10), a predicate lane and an uploaded join's lanes are
evaluated by DuckDB at upload over every row of the table (or of the join
result), a superset of the rows the statement evaluates them on after its
WHERE, with the same CASE / AND semantics. A row only the upload reaches
fails the upload, the set is refused, and DuckDB answers the statement
(`sum(CAST(s AS INTEGER)) … WHERE s <> 'abc'` is answered natively for that
reason). The split's outer statement (§4.11) evaluates its expressions over
the same groups native does.

### 4.20 Views
`FROM revenue0` means `FROM (SELECT …) AS revenue0` — that is what a view is —
so a statement over a view is a statement over a derived table once the
definition is spliced in, and §4.14 / §4.16 apply unchanged. `_views.inline`
replaces every `BASE_TABLE` node that names a view of the CURRENT catalog and
schema with a `SUBQUERY` node holding the view's SELECT (the view's column list
becomes the column aliases, the reference's alias or the view name the alias),
views over views up to four deep. Left as written: a view in another schema (its
unqualified names bind in the schema it was created in), a name that is both a
table and a view, a view whose body is not one SELECT (a set operation), and
anything the DESCRIBE check (names and types) rejects. The fast path treats a
view that names a big table as naming it, and a statement that names a view as
possibly aggregating.

A view is the one object whose text can change under a session without any
table changing, so a statement built on views remembers their definitions and
re-reads `duckdb_views()` for those names on every run (~0.2 ms): a view
redefined from any connection — or replaced by a table of the same name — is
noticed on the next statement, which is rebuilt from the new definition.
A TEMPORARY view of the same name shadows the schema's view (DuckDB binds an
unqualified name in `temp` first): it is left to the binder like a table of
the name, and a temporary view created later is noticed the same way as a
redefinition. Until 2026-11-27 the temporary one was ignored and the schema's
definition inlined (every release since views were inlined).

### 4.21 Shorthand: GROUP BY ALL, ordinals, ORDER BY ALL
DuckDB's shorthand is spelled out before the decision (`_syntax.normalise`), by
DuckDB's own definitions: `GROUP BY ALL` becomes every select item that holds no
aggregate; `GROUP BY 1, 2` and `ORDER BY 3 DESC` become the select items they
stand for; `ORDER BY ALL` becomes every select item in order. Two more identities in the same pass: `SELECT DISTINCT a, b` (no aggregate,
no GROUP BY) is `GROUP BY a, b`, and `A RIGHT JOIN B ON c` is `B LEFT JOIN A ON
c` (column order is not observable: `SELECT *` is never rewritten). ROLLUP / CUBE /
GROUPING SETS, `DISTINCT ON`, `SELECT *` and an ordinal past the select list are
left as written. Names pinned and verified with DESCRIBE, as §4.19.

### 4.22 CTEs
A CTE is a derived table with a name, and there are two kinds of them — which
is why there are two answers.

**A CTE that only projects and joins** (`WITH li AS (SELECT l_orderkey AS ok,
l_extendedprice * (1 - l_discount) AS vol FROM lineitem)`) is spliced in at
every reference, exactly as a view is (§4.20): `python/gpudb/_ctes.py` replaces
each `BASE_TABLE` node naming it with a `SUBQUERY` node holding its body, the
CTE's column list becomes the column aliases, the reference's alias (or the CTE
name) the alias, and the entry leaves the `WITH`. From there §4.16 folds it and
the statement is an ordinary shape. CTEs are processed in the order they are
written, so a CTE that reads an earlier one is spliced too, and a name is never
substituted inside its own body.

**A CTE that aggregates** (TPC-H Q15's `revenue`) is deliberately NOT spliced.
The nested pass (§4.14) already answers such a body ONCE on the device and
leaves the rest of the statement to DuckDB, which reuses that one result for
every reference — splicing would undo exactly that and run the aggregate per
reference. This is why a CTE read twice needs nothing new: it has worked since
§4.14, and the test suite pins it.

**A derived table that is an ARM of a join.** Before this section §4.16 folded
a derived table only when it was the whole `FROM`; a spliced CTE is usually one
side of a join, so `_flatten` now folds an arm too. The arm's `WHERE` is
hoisted above the join, so every join in sight has to be a plain inner or cross
join (no `USING`, no `NATURAL`) — an arm of an outer join keeps its own
`WHERE` and is left as written. Over a single base table the arm's columns are
re-qualified with that table, because a bare name that also exists on the other
side of the join would stop binding.

What is left as written, and why:
- `WITH RECURSIVE` — a recursive body is not a derived table.
- `AS MATERIALIZED` — the statement asks for exactly one evaluation; splicing
  a body into several references is not that. (`NOT MATERIALIZED` and the
  default are spliced.)
- a body holding a function the computed-lane rules do not vouch for
  (`random()`, `now()`): inlining it into several references would evaluate it
  a different number of times than the statement says, so the wrapper does not
  inline it at all.
- a body with `ORDER BY` / `LIMIT` / `DISTINCT` / a window / a set operation:
  not a derived table the fold can take (the nested pass may still take an
  aggregate inside it).
- an arm beside a subquery predicate (§4.18): substituting a bare name inside a
  subquery could bind it to the subquery's own relation, so those statements
  are left alone.
- a CTE joined to itself: both arms fold onto the same unaliased table and the
  flattened statement no longer binds; the DESCRIBE check catches it and the
  original text runs.

One name-resolution fix came with this. `_views.inline` replaced any
`BASE_TABLE` naming a view, without looking at the `WITH` above it; a CTE named
after a view would have been replaced by the view's body. It now skips names a
`cte_map` in scope defines, which is what SQL does.

### 4.23 An inner statement is not the statement the bounds were swept on
Every output-size bound in `python/gpudb/_thresholds.py` — the plain form's
group caps, its selectivity bound, the join form's two — was measured on a
statement whose groups the CLIENT fetches. At large outputs that fetch is what
the statement is bound by (§9.1, "Output cost"), which is why those bounds
exist at all.

When the nested pass (§4.14) lifts a `GROUP BY` out of a bigger statement, the
groups are not fetched. DuckDB reads them out of the table function inside the
same process, joins or re-aggregates or compares them, and one row — or a few —
leaves. TPC-H Q13 is a derived table feeding an outer `GROUP BY`; Q15's CTE
feeds a join and a scalar subquery and the statement returns one row. Applying
a fetch-bound number to those is applying a measurement of one thing to
another.

**What decides instead.** The same quantity §4.22 found for the join bound:
rows read per row returned, counted after the `WHERE`. The device wins by
reducing; when it hands back nearly as many rows as survive the filter there is
nothing left to win, whoever reads them. The sweep is
`scripts/transparent_gate.py --inner`, which wraps every cell four ways — an
outer aggregate, an outer `GROUP BY` over the inner aggregate (Q13's shape), a
CTE against a scalar subquery over itself (Q15's shape), and a join back to the
key's own table, which returns every group to the client after all. The numbers
and the losing cells are in `_thresholds.py` and BENCHMARK.md; the bound is
**7 rows read per group returned**.

Three conditions, and only inside all three do the output bounds step aside:

- the consumer **reduces**: the whole statement returns at least four times
  fewer rows than the inner one produces. The join-back form is the measured
  extreme — it reduces nothing — and it behaves exactly like the client-facing
  plain form, winning and losing where that form does, so anything that
  reducing is decided by the ordinary bounds;
- the device is **reducing**: at least 7 rows kept per group returned;
- the statement is inside the **measured envelope**: at most 2,000,000 groups,
  which is just above the largest inner statement the sweep saw (Q13 at SF10,
  1,488,128).

Everything else is unchanged. `min_groups`, the VARCHAR-key rules, HAVING and
top-k, the several-payload bounds and the `count(DISTINCT)` pair bounds all
decide an inner statement as they decide any other, and the continuous measured
rule 1 (§9.1) is the backstop for all of them.

**How the wrapper knows.** It measures, once per statement text, and only when
it would change the answer. The nested pass walks the statement offering each
aggregate `SELECT` to the ordinary path; when one is declined by a bound,
`decide()` is asked the same question a second time with the statement marked
inner (a pure call, no probe) and records `inner_relaxable` if the answer would
flip. Only then does `_consumer_rows` run one native `SELECT count(*) FROM
(<the whole statement>)` and the walk repeat with that number. A statement
whose sub-`SELECT` declines for any other reason — too few groups, too thin a
reduction — never pays the probe. The number is part of the cached decision's
key, because the same text decides differently where its groups go somewhere
else.

`last_rewrite()["detail"]` says which rule spoke: *the inner-statement bounds:
1488128 groups reduced to 45 row(s) inside DuckDB, 10.1 rows read per group
returned* when they admit, and when they decline it names both the bound that
fired and the reason the inner bounds did not apply either.

**The row floor is the same mistake, one level down.** The floor asks whether
there is enough work to be worth a device at all, and it counted the rows of
the statement's own `FROM`. A statement over a small table whose `WHERE` holds
`NOT EXISTS (SELECT … FROM <big>)` makes native read `<big>` on every run; the
device reads it once, during the upload, into a §4.18 lane. The join bounds
already make that argument — native runs a join whatever the `FROM` says — and
the floor did not. It now counts the largest table the answer depends on, the
tables a subquery lane reads included, and says so in the detail. TPC-H Q22 is
the case: 150,000 `customer` rows at SF1 over a `NOT EXISTS` on 1,500,000
`orders` rows.

### 4.24 A tie in a pushed top-k

`ORDER BY <aggregate> LIMIT k` is not a total order, and where it ties DuckDB
has no answer of its own to reproduce: plain DuckDB — no extension, no wrapper
— returned 3 different row *sets*, and up to 6 different orderings, over 20
runs of one such statement on TPC-H SF1, on 1.4.5 and 1.5.5 alike, and was
deterministic only at `threads=1`. The summary and the measurement are in §2
under *Ties*; this is where the mechanism lives.

The rewritten statement asks the device for **k + 1** rows and carries a
`QUALIFY` that raises `GPUDB_TIES` when `rank()` and `row_number()` disagree at
or above rank k. Those two differ on exactly the second and later member of a
group of equal values, and the `rank() > k` arm excludes the rows past the k-th
that no `LIMIT k` returns — so one clause covers both a tie at the k-th/(k+1)-th
boundary and a tie *inside* the top k, where the row set is right and the order
is not. The wrapper answers the user's original statement on DuckDB when it sees
that marker, with `reason = "ties"`.

Six properties worth stating, because each was a decision:

- **It is decided against the data, per execution**, not cached as a shape. The
  decline follows the *literals*: `LIMIT 4` and `LIMIT 5` share a template and
  not a fate, so a k below the tie keeps the device.
- **The fallback is still a loss**, and §9.1 has to hear about it — the
  statement paid a device pass and then DuckDB's own run. So the template is
  measured-declined exactly as any losing template is (same reason code, same
  window), with the tie named in `detail`; otherwise a dashboard's top-10 over
  a coarse measure would tie on every execution and be permanently slower than
  native with nothing looking at the arithmetic. Coming back is the ordinary
  declined-template path: while the tie is there the re-measure probe raises and
  the template stays native, and a write clears the decision outright.
- **With no tie it costs one extra row** and two window functions sharing one
  specification over k + 1 rows — measured at `LIMIT 3` on the reviewer's
  statement, best of 30 each, 7.21 ms with the guard against 7.35 ms without,
  inside the noise, against 9.5 ms native. `execute()` pays nothing else.
- **Through `sql()` the verdict is remembered**, because there the guard is not
  a clause of the statement. A lazy relation is read after the call has
  returned, where a raise could not be answered natively, so the guard runs on a
  side cursor inside the call (`_guard_now`) — and for a pushed top-k that side
  cursor IS the device pass, not a cheap `count(*)` like the staleness guard
  beside it. Paid per call it doubles the shape. So the answer is cached instead
  (`_ties_guard`, keyed by the rendered statement, on the family's root): whether
  the first k ordering values tie is a function of that rendered text — tag,
  lanes, literals, k — and of the data the resident set holds, and the device
  computes the top-k from the set rather than from the table, so neither can
  move without the sets being dropped. The entry is therefore dropped exactly
  where they are: `_invalidate_all` (any write, DDL, `SET`, `ATTACH` or foreign
  write the wrapper sees, from any cursor of the family), `_on_stale` and
  `_on_rewrite_error`; and the statement's own `gpu_assert_rows` guard now runs
  immediately *before* the verdict is read, so a row count that no longer
  matches the set has already raised. A *tie* verdict is never cached — it
  raises, and the template is measured-declined, which is the stronger answer.
  One device pass per data version instead of one per call; from the second call
  on the guard is a dict lookup and `sql()` costs what `execute()` costs.
  §3.3 has the path-measured rule that goes with it.
- **An `ORDER BY` that is already total** (`ORDER BY qty DESC, k`) is not pushed
  as a top-k at all and keeps the device.
- **A NULL aggregate ranks last on the device, so only NULLs-last orders are
  pushed.** The device top-k (`gpu_groupby_exact_resident[_where]_topk`, the
  `topk` filter of `gpu_groupby_exact_multi`) ranks a group whose `sum` / `min`
  / `max` is NULL after every value, in either direction. Where the `ORDER BY`
  item puts NULLs last — DuckDB's default — that is native's order: a NULL group
  that fills one of the k rows comes back last, and NULL groups that tie at the
  boundary go to DuckDB through the guard above. An item that puts NULLs first —
  `NULLS FIRST` written out, or `default_null_order` set to `nulls_first`,
  `nulls_first_on_asc_last_on_desc` under `ASC` or
  `nulls_last_on_asc_first_on_desc` under `DESC` (`_rewrite.nulls_sort_first`) —
  is not pushed when the ordering value is a `sum`, `min` or `max`: the matcher
  declines the top-k, and the split (§4.11) may still answer the GROUP BY on the
  device with DuckDB ordering and limiting the groups (form `projected`).
  `count(v)` and `count(*)` are never NULL and keep the push in either order.
  Before this rule, pip 0.7.2 on DuckDB 2.0.1 answered `SELECT g, sum(x) AS s
  FROM t GROUP BY g ORDER BY s DESC NULLS FIRST LIMIT 3` (2M rows, 200K groups,
  one group's `x` all NULL) with the three largest sums and without the NULL
  group native returns first, and the same for `min` / `max`, a DECIMAL payload,
  a computed lane, several payloads and a key join.

Not covered: a `LIMIT` whose top-k is not pushed — a `HAVING` beside it, an
`avg` or a temporal ordering value, `ORDER BY count(*)` over a v0.6 sum set —
hands every group to DuckDB, which does the `ORDER BY … LIMIT` itself. That is
the same multiset native sorts, so the tie is DuckDB's either way, but its
top-N depends on the order its input arrives in and the device's group order is
not the hash aggregate's, so at `threads=1` such a tie can still land
differently.

### 4.25 Infinite DATE / TIMESTAMP values, and who draws a temporal decode
A DATE or TIMESTAMP lane holds what DuckDB itself stores: days or
microseconds since the epoch, and for `infinity` / `-infinity` INT32_MAX /
INT64_MAX or their negation, which lie beyond every finite value — so order,
equality, `IS NULL`, `min` / `max` and grouping on the device are DuckDB's.
The TIMESTAMP image used to be `epoch_us(ts)`, which is NULL for an infinite
timestamp: those rows became NULL cells, so `WHERE ts IS NULL` counted them,
a comparison lost them and an infinite key joined the NULL group (pip 0.7.5
and earlier; with shipped defaults through the aggregate without GROUP BY,
and through every shape once the infinity arrived after the decision or came
from a computed TIMESTAMP such as `date_trunc`, `ts + INTERVAL …` or a cast
from DATE). It is now `CASE WHEN isinf(ts) THEN ±INT64_MAX ELSE epoch_us(ts)
END` (`_rewrite._int_image`); the DATE image, `date - DATE '1970-01-01'`,
already kept the infinite day counts. `isinf()` picks the infinite rows, not
`= TIMESTAMP 'infinity'`: DuckDB 1.5.6 rewrites `date_trunc(…) = <constant>`
into a range on the argument, which is empty for an infinite constant.

On the way out the infinite images are mapped back (`_rewrite._typed_expr`);
`make_timestamp(n)` and `DATE '1970-01-01' + n` raise for them, and those are
the forms the extension's renderer decodes with. An infinity can arrive after
any decision — a write through a cursor, a raw cursor, another connection —
so the first version of this change, which kept that renderer wherever the
zone map showed no infinity and retook a decision after its decode raised,
left the lazy `sql()` path raising to the caller (a relation is read after
`sql()` has returned) and grew a retake and a decline of its own. Instead,
**every plan that decodes a DATE / TIMESTAMP — a key that is not a dictionary
key, a `min` / `max`, a HAVING over one (`_rewrite.decodes_temporal`) — is
drawn by the Python renderer, always**: `execute()` and `sql()`, the first
execution and every later one, new literals, every form. The extension's
renderer still decides whether the statement is rewritten at all (its verdict
is unchanged), its rendering is set aside. The Python rendering is drawn once
per decision and kept (`Decision.python_sql`), as the extension's is. Measured
against it on TPC-H SF1 over the 17 affected plans, in one process over the
same resident sets, the per-execution times are within the noise of a loaded
machine (median ratio 0.99); the decode's own CASE costs 0.00–0.11 ms per
execution, the most where a LIMIT keeps 10 of 100K decoded groups
(`docs/RESEARCH_NOTES.md`, 2026-11-26), and the measured rule 1 (§9.1) still
judges every such template against native. Run over the wrapper's whole corpus
with the extension's rendering discarded for EVERY plan, the Python renderer
drew each one with the same rows, names and types; the one form it could not
draw — an output name that holds a quote, such as DuckDB's own `min("d~t")` —
it now quotes.

The bounds handed to the extension's renderer are written as null where they
are not finite (a temporal infinity, a DOUBLE's NaN / ±inf): `json.dumps`
wrote them as `Infinity` / `NaN`, which is not JSON, and the renderer failed
on the whole context — which is what kept every statement over a column with
an infinity off the device by accident (reason `error`). A GROUP BY under a
WHERE on a DOUBLE / FLOAT column whose zone map holds NaN or ±inf declined the
same way and is not about temporal values: it keeps declining, now with reason
`double` and a sentence, until it is admitted as a change of its own with its
own tests on both backends.

TIMESTAMP_S / _MS / _NS, TIMESTAMP WITH TIME ZONE, TIME and INTERVAL are not
lanes (a comparison over one is a computed BOOLEAN lane DuckDB evaluates).

**Which renderer draws a decided statement: one rule.** Three fixes each set
the extension's rendering aside for a reason of their own (a temporal decode,
here; a tie window whose name a FROM column shadows, §6; a WHERE program or a
device HAVING filter that is not the reference one, §4.6), and a packed key's
set name has to be put back into it (§4.4). They are one ordered rule now
(`Connection._settle_renderer`), applied when the decision is taken: the
reference WHERE program is drawn for the decision's literals first (a literal
it cannot draw declines the decision, as one another literal may not); the
extension's statement is kept only if it exists (no global form; a decline for
a literal alone leaves the statement to the reference renderer), names the
packed set, decodes no temporal image, has no shadowed tie window, carries the
reference WHERE program text for text and the reference device HAVING filter;
otherwise the reference renderer draws it there and then (`python_sql`), so a
statement it cannot draw declines with its decision rather than on every
execution. At routing the decided literals take whichever of the two was kept;
any other literal tuple is re-planned and drawn afresh, never from the cached
drawing, which stands for the decided literals alone; a tie loss that re-points
the decision's literals clears both.

**When a decision is taken again: three mechanisms, one story.** A decision
depends on three things that can move under it, and each has one mechanism;
none stands in for another.

| What moved | Event | What it bumps / drops | Where it is checked |
|---|---|---|---|
| The data, seen by the family | any non-SELECT through a wrapper connection or cursor, a foreign write to the file (§5.9), a routing failure of a statement that may write | the writer's caches and resident sets (`_invalidate_all`), the family's shared decisions, and `_write_seq` on the root | every lookup — this connection's cache, a literal variant, the family's shared decisions (`_adopt`) — passes `_current(d, seq)`: a decision admitted on zone-map bounds (`plan.bounds_used`, §4.6) is not used once the root's `_write_seq` moved since it was taken |
| The data, not seen (a raw DuckDB cursor of the same database) | the row-count guard raises (`GPUDB_STALE`) | the set's epoch in the residency manager (`_on_stale`); the decision is kept | before the set is uploaded again, once per epoch (`_packed_bounds_hold`): a packed key's components (§4.4) and the BIGINT WHERE columns a DOUBLE literal may be admitted on (`bounds_src`, §4.6) are read from the zone map again; bounds that left the decision's re-take it through `_decide_now`, and the new decision replaces the old one in this connection's cache and in the family's shared decisions |
| Names and settings | DDL, ATTACH, LOAD, a transaction's end, `register` / `create_function` (catalog generation); a SET the family can see (settings generation); a value moved where the family cannot see it (`SET GLOBAL` elsewhere, `con._raw`) | `_bump_catalog` / `_bump_generation` on the root; each member drops its own caches at its next decision (`_ensure_catalog`, `_ensure_settings` → `_prune_decisions`) | before every statement that runs on the device: the settings the decision depends on (`d.settings`, `_decision_settings`) are read in one round trip and compared (`_check_settings`); a difference raises `_SettingsMoved` and the statement is decided once more |

Whatever drops a decision — `_drop_local_caches`, `_prune_decisions`,
`_invalidate_all` — releases the packed sets only those decisions named (a set
still resident or being uploaded stays: it is valid for whoever reads it) and
clears the remembered routing failures, which were recorded under the old
state. A decision whose WHERE literal DuckDB itself bound (§4.6) also depends on
`old_implicit_casting`, `dialect_compatibility_mode` and `max_expression_depth`,
and the binding caches are keyed on their values as read on the connection.
Toggling every boolean and enumerated setting of 1.5.6, 2.0.0 and 2.0.1 changed
no comparison type, cast or cast value of a probed literal term (only
`max_expression_depth` decides whether such a probe binds at all), so this
records what binding is defined by, not a difference that was measured.

## 5. Automatic residency (piece C)

No pin call. The **wrapper** keeps a residency manager per connection
family (one per DuckDB database it opened); the extension keeps the
registry keyed by identity (§5.3) and knows nothing about workloads.

### 5.1 Name resolution — before anything else
The tree is unbound (§3.2), so before a template is considered the wrapper
resolves the table reference the way the binder will, on the same
connection:

1. If any `cte_map` at any scope in the tree defines the name, the
   statement runs native. (A project-and-join CTE is spliced out of the
   `cte_map` before this, §4.22; what reaches here is a CTE that aggregates
   or one the splice refused.)
2. An unqualified name is looked up in `duckdb_tables()` and
   `duckdb_views()` across the temp catalog and every catalog and schema on
   the search path (`current_setting('search_path')`, `current_database()`,
   `current_schemas(true)`). Temp objects live in the `temp` catalog with
   `temporary = true`; a `register()`ed DataFrame/Arrow object is a
   non-temporary **view** in the current catalog (checked 2026-09-03). The
   rule is conservative: the statement is rewritten only when exactly
   **one** object of that name exists across all of those, and it is a base
   table. Two candidates (a temp table shadowing a base table, a view beside
   a table in another catalog), a view outside the current schema, or no hit
   at all: native (a view of the current schema is inlined first, §4.20). This
   avoids reproducing the binder's precedence rules.
3. A qualified name is checked the same way against its catalog and schema.
4. The result is `(catalog, schema, table, table oid, column names)` — the
   **identity** — cached with the template together with the search path
   and catalog list that produced it.

Any statement that is not a `SELECT` or `EXPLAIN` (§5.2) clears every
cached resolution on that connection, as do `register()` / `unregister()`
in the client; the splitter's types are too coarse to single out the
catalog-changing ones (`USE` is typed `SET`), and clearing is cheap. The
rewritten statement always names the table fully qualified.

### 5.2 Statement classification — DuckDB's own splitter
`json_serialize_sql` serializes only `SELECT` statements; every other kind
returns an error, so DML cannot be recognised "on the tree". The wrapper
instead uses the classifier DuckDB ships in every client: in Python
`con.extract_statements(text)` returns one object per statement with its
`type`; in the C API `duckdb_extract_statements` +
`duckdb_prepared_statement_type`. Every incoming string is split; each
member is handled by type:

- `SELECT`: the rewrite path (§3.2). `SHOW`, `DESCRIBE`, `SUMMARIZE`,
  `VALUES` and `FROM t` are typed `SELECT` too; `json_serialize_sql` may
  refuse some of them, and a refusal simply means native.
- `EXPLAIN [ANALYZE] <select>`: the inner statement is rewritten and
  re-prefixed, so users can see the resident operator in the plan.
- `TRANSACTION` (one type for `BEGIN`/`COMMIT`/`ROLLBACK`): invalidates
  every set, then the first keyword decides open (`BEGIN`, `START`) or
  closed (`COMMIT`, `END`, `ROLLBACK`, `ABORT`); anything else is treated
  as open, the direction that never rewrites (§5.4).
- **Anything else** is classified by what it can change (`_classify.effect`,
  2026-11-27; before then every one of them dropped every resident set, which
  broke a `sql()` relation built before a `PRAGMA version` or a
  `CREATE TEMP TABLE` — its guard found no set — although nothing it reads had
  moved):
  - *a table's data or definition* — `INSERT`, `UPDATE`, `DELETE` (also
    `TRUNCATE`), `MERGE_INTO`, `COPY … FROM`, `COPY FROM DATABASE`, `ALTER`,
    `DROP TABLE` / `DROP SCHEMA`, `CREATE OR REPLACE TABLE`, `DETACH`,
    `EXECUTE`, `CALL` (other than a checkpoint), an `EXPLAIN ANALYZE` of any
    of these (it runs what it explains: before this an `EXPLAIN ANALYZE
    UPDATE` was taken for a read, and the sets kept answering from the old
    rows), a pragma that is not one of the read-only ones, and any kind a
    later DuckDB adds — drops every resident set and every decision, as before;
  - *what a name binds to* — a new table, view, macro, type or sequence, a
    dropped view or macro, `ATTACH`, `LOAD` / `INSTALL` — drops the
    decisions of the family (they are taken again) and keeps the sets, whose
    data has not moved, except the sets of a table whose name the new or
    dropped object carries: a relation built before it re-binds that name
    when it is read (a native relation reads a temp table created under its
    table's name afterwards, measured on 1.5.6, 2.0.0 and 2.0.1), so its guard
    must trip rather than answer from the old table. A `USE` or a change of
    `search_path` / `schema` that moves where an unqualified name is looked
    up (the current database and the search path with each entry's database
    spelled out: `''` and `'main'` are one scope) re-binds every such name on
    that connection, and drops every set for the same reason. The scope it
    leaves is read from its text against the values read before it runs —
    nothing of the wrapper's runs after the user's statement (§3.3) — and a
    text this reading does not follow, or a statement beside a result the user
    may still be reading, counts as a move;
  - *nothing a decision reads* — `PRAGMA version` and the other read-only
    pragmas, `CHECKPOINT`, `VACUUM` / `ANALYZE`, `EXPORT DATABASE`,
    `COPY … TO`, `CREATE INDEX`, `COMMENT ON`, `PREPARE` / `DEALLOCATE`,
    `SET VARIABLE`, a plain `EXPLAIN` — drops nothing.
  DuckDB's type is the first cut and it is coarse (`CHECKPOINT` and `CALL
  dbgen()` are both `CALL`, `PRAGMA version` is `PRAGMA` on 2.0 and `SELECT` on
  1.5, `IMPORT DATABASE` is `PRAGMA` on 2.0, every `CREATE` is `CREATE`), so
  the text decides within a type, and what the text does not settle is a
  change of data. A statement that drops no set first looks for a write by
  another connection (§5.9), since the file snapshot is retaken after it runs.
  Settings are §5.11. A relation built before a change of DATA still trips
  its guard when read (a relation is re-run on every read; it is DuckDB's own
  object once handed back): that class is known-open by decision.

The client's non-SQL write paths — `Appender`, `con.append`, `register` —
are wrapped by the same invalidation as an optimisation, but correctness does
not depend on the wrapper seeing them: the identity key (§5.1), the epoch
(§5.5) and the in-statement check (§5.4) stand on their own.

### 5.3 The registry, keyed by identity
`Globals::registry` in `gpu_resident.cpp` is today a process-global map
keyed by the free-form upload name, and re-upload replaces. Two databases
open in one process, or an `ATTACH`, with a same-count table of the same
name share one set, and any SQL user can replace a set with foreign data
through `gpu_upload_pair`. The registry becomes keyed by:

`(database handle, catalog, schema, table oid, column names, row count at upload, epoch at upload, origin)`

- The database handle comes from `duckdb_extension_info.get_database` at
  load and is attached as the function's extra_info, so one extension load
  serving two databases keeps two disjoint registries.
- The row count in the key means a set uploaded from a different-size
  snapshot is **unreachable** by construction, not merely detected.
- `origin ∈ {explicit, managed}`: sets created by a user's `gpu_upload*`
  call are `explicit` and are used only by the explicit functions; the
  rewriter consumes only `managed` sets, which the wrapper creates through
  the same upload functions with the identity tag as the name. A user
  cannot poison the transparent path from SQL.
- Today the upload functions do not know which table their input came from;
  the wrapper passes the identity as the set name. The registry stops
  treating the name as free-form and parses the tag.

`gpu_residents()` lists every set with its identity, origin, size, state
(§5.5), hit count and epoch. `gpu_last_stats()` is one process-global
string today and is meaningless with two connections; it becomes per-set
(a column of `gpu_residents()`) and the process-level string is documented
as "the last call in this process".

### 5.4 Invalidation — the part that has to be right
Four mechanisms, layered; every one is independent of the others.

1. **Classification** (§5.2): any non-`SELECT` through the wrapper
   invalidates every set on the database before it executes. The extension's
   half of it, `gpu_invalidate('gpudb:v1')`, runs on a side cursor (the user's
   result is not touched, §3.3) and only when something can be resident in the
   process; a DML statement after which no member of the family has decided or
   read anything finds nothing to drop, and pays only the file snapshot and the
   bounds sequence (`_learn_seq`).
2. **Row-count check inside the rewritten statement — mandatory.** The
   wrapper only sees its own connection; writers through other connections
   in the same process are invisible to it. A C-API table function reads
   its arguments as constants at bind (`Table function cannot contain
   subqueries`; the `LATERAL` form is rejected too), so the check cannot be
   an argument. It is a one-row derived table cross-joined to the resident
   call:

   ```sql
   SELECT "key" AS l_orderkey, sum AS q
   FROM gpu_groupby_sum_resident_having('<identity tag>', '>', 300) r,
        (SELECT gpu_assert_rows('<identity tag>', count(*)) AS ok FROM main.lineitem) gd
   WHERE gd.ok
   ORDER BY q DESC LIMIT 10
   ```

   `gpu_assert_rows` is a volatile C-API scalar
   (`duckdb_scalar_function_set_volatile` exists in the vendored v1.2.0
   header) returning BOOLEAN `true`, or raising a typed error when the count
   differs from the set's upload count. Two properties make this form
   correct, both established on 2026-09-03 with an `error()`-based
   stand-in on the real Metal resident function (2M rows, 100K groups):

   - The raising expression sits **inside** the one-row derived table, so it
     is evaluated in that subquery's own pipeline, once, before the cross
     product emits anything — with rows, with an **empty** resident result,
     under `fetchmany(1)` streaming, with `threads=1`, and with the optimizer
     disabled, the stale case raised every time and nothing reached the
     client. (A guard whose call is in the `WHERE` of the outer query is
     evaluated per output row and never fires on an empty result.)
   - `gd.ok` is **referenced** by the outer `WHERE`. Unreferenced, the
     optimizer's unused-column removal deletes the projection that carries
     the call, the plan contains no guard at all, and a stale set passes
     silently — the form in the first revision of this document had exactly
     that hole. The parity harness asserts on `EXPLAIN` that the `FILTER` on
     `ok` is present in every rewritten plan.

   `count(*)` runs inside the querying transaction, so it is the snapshot
   rule with no transaction introspection. Measured cost at SF1 (6M rows):
   0.18 ms clean, 0.47 ms after deleting 10% of rows; the whole guard adds
   0.3–0.5 ms to the rewritten statement. The §9.1 floor absorbs it. On the
   typed error the wrapper marks the set stale and re-runs the original text
   natively; on any other error it surfaces (§3.3).
3. **Epoch** (§5.5): every invalidation increments the set's epoch; an
   upload that started under an older epoch can never become ready.
4. **Transactions.** The wrapper tracks `BEGIN`/`COMMIT`/`ROLLBACK` on its
   connection and **never rewrites while an explicit transaction is open**:
   a rewritten statement that raises inside a transaction aborts it and the
   user's earlier writes are lost at `COMMIT`, and an upload scheduled from
   a writing transaction would read the committed snapshot and pass the
   count check after `COMMIT`. `COMMIT` on a connection that wrote
   invalidates every set again (the epoch moves), so a background upload
   that overlapped the transaction is discarded. Autocommit statements —
   the common case in Python — are rewritten as usual.

What is not caught: the same-count write from a connection the wrapper did
not open (§0). Everything else — any write through the wrapper, any write
through any connection that changes the count, any catalog change — is
caught by one of the four layers, and the write scenarios in §9.2 exercise
each one.

### 5.5 What becomes resident, and when it is ready
When the wrapper sees a rewritable shape over a resolved table above the
§9.1 floor whose columns are not resident, it records the template and runs
the statement **unchanged** (rule 1: the first query pays only the round
trip). The upload runs on the wrapper's own second connection to the
same database — the extension stays free of threads and hidden connections
— under these rules:

- **Idle segments, never beside a user statement.** One DuckDB process has
  one worker pool, so any scan on the second connection slows a statement
  running at the same time on the first — DuckDB's own `list()` over the
  same columns costs a concurrent native query 25–33% at p99 (§5.6). A
  single long upload scan therefore violates rule 1 for every statement the
  user runs during it, however cheap the callbacks are. The upload is
  instead a sequence of short statements, each over one segment of the
  table (`WHERE rowid >= a AND rowid < b`, the 8 MiB host segment the
  extension already buffers, a few ms of scan), appended to an open upload
  session in the extension (`gpu_upload_begin(tag)`, the aggregate with the
  same tag, `gpu_upload_finish(tag)` → device copy + `prepare()`). The
  wrapper issues a segment only when none of its connections has a
  statement in flight and the connection has been idle for at least the
  idle threshold (default 20 ms, a wrapper setting); a user statement that
  arrives mid-segment overlaps it for at most one segment, and the wrapper
  calls `interrupt()` on the upload connection when it sees the statement
  arrive, so the overlap is bounded by DuckDB's interrupt latency (checked
  between vectors) rather than the segment length. An interrupted segment
  is re-run; progress before it is kept: an append is one atomic step at
  the aggregate's finalize, so an interrupted scan never appends, and the
  wrapper reads `gpu_upload_status(tag).segments` after every interrupt to
  learn whether the segment landed just before the interrupt was seen (it
  does happen) rather than appending it twice. Consecutive interrupts pause
  the session — 50 ms, doubling per interrupt, capped at 1 s, reset by a
  landed segment — so a cadence whose statements keep landing on segments
  pays the interrupt latency at most once per pause, not once per
  statement. (Raising the idle threshold instead was tried first and
  stalled a session under 0–10 ms gaps: a threshold above the gaps is never
  met, a pause always expires.) `gpu_upload_finish` is one scalar call an
  interrupt cannot stop; an interrupt seen after it returns is recognised by
  the set being `ready` in `gpu_residents()`, not treated as a lost session.
  A session that never goes idle never uploads and runs native throughout
  — rule 1 holds, the win is simply not there yet.
- **The two steps an interrupt cannot stop, and the back-off that hides
  them.** A session has exactly two of them: `gpu_upload_finish` (the device
  copy, 107–142 ms for a lineitem-sized set at SF10) and the sort cache
  built after it (146–171 ms). Measured on 2026-09-20 they are the *whole*
  of the upload's p99 cost to a user statement: statements that arrive
  during a SEGMENT are not slower than the manual control on either an idle
  or a loaded machine (the interrupt does its job — 0.27 ms median, 0.58 ms
  p99 to be honoured with 8 of 16 cores busy), and statements that arrive
  inside those two calls are, but only when the cores are oversubscribed.
  On an idle machine they cost nothing at all (in-window statements
  measured *faster* than the control, because the upload's own work holds
  the clocks up). So the session asks the machine, for free, how many cores
  it is being given — CPU seconds per wall second of a completed segment
  scan, two clock reads per segment, 10.1 of 16 idle against 6.5 of 16 with
  8 cores busy — and calls the machine contended below half of
  `os.cpu_count()`. Only a segment DuckDB actually parallelised may vote:
  DuckDB parallelises a table scan by row group (122,880 rows), and a
  segment below four of them is serial by construction — measured, the
  wrapper suite's 100K-row segments report 2.6 cores of 16 with nothing
  else on the machine, at 1.4 ms and at 5 ms alike. Without that rule every
  hot loop over a small table read as a contended machine. With no votes
  the estimate is empty and the manager behaves exactly as it did before
  this mechanism existed. On a contended machine, and only there, a step an
  interrupt cannot stop waits for a genuinely quiet connection: an idle
  stretch of 400 ms (the longer of the two steps, with margin). That window
  **decays linearly to the ordinary idle threshold over 20 s**, so the step
  takes the best gap the connection offers in the meantime and, if the
  connection never offers one, runs unconditionally at the end of it. That
  decay is the whole worst case: **readiness is delayed by at most 20 s per
  such step plus the interrupt back-off its retries pay (about 5 s), and
  never withheld.** An idle machine takes the old path exactly (the
  estimate says free, the wait is the 20 ms idle threshold), which is why
  time-to-ready there does not move. While a step waits, the session's host
  buffer stays allocated, which is what `GPUDB_UPLOAD_POOL_MAX_MB` already
  caps. `residency='eager'` is untouched: the caller asked for the upload,
  so it runs beside nothing and waits for nothing.
- **An interrupted sort cache is retried, not skipped.** `ready` means
  uploaded *and prepared*, and an interrupt used to end the post-upload
  loop silently, leaving a set that claimed to be prepared and was not. It
  showed twice: the first statement to use the set paid the sort, and the
  set had no row in `gpu_residents()` at all — a store-backed set is a VIEW
  the extension synthesises only when something acquires it, and during a
  session the sort cache is what acquires it. Measured under the wrapper
  suite's cadence with 8 of 16 cores busy, that happened in 3 of 40 runs
  (and in 1 of 15 in a second batch); with the retry, 0 of 25. The retry is
  safe because `prepare()` is idempotent, it shares one quiet deadline
  across its attempts so the bound above still holds, and after 8
  interrupted attempts it gives up, says so in the log and leaves the cache
  to the first statement that needs it — the columns are resident either
  way, and no answer ever depended on the cache.
- **Segment size follows the yield, not the clock.** A segment's cost is
  host work — lanes × rows, plus validity bitmaps — so one `segment_rows` is
  a different number of milliseconds on different machines and for
  different sets, while the window a workload leaves between its statements
  is whatever it is. When the two do not fit, nearly every attempt is
  interrupted and the session makes no progress: measured on the x86 box on
  2026-09-20, 2 of 69 attempts landed against a 2.5 ms mean window and a
  4.9 ms segment, where this machine lands 58 of 95. So the manager counts
  the last 8 attempts and halves `segment_rows` when **1 or fewer** of them
  landed, doubling it back when 7 or more do. The threshold is deliberately
  that low: this machine's yield of 0.6 falls to 3-or-fewer in 8 about 17%
  of the time, so a 3-of-8 rule made the size oscillate here for nothing (58
  segments became 75–81 under load), where 1-of-8 trips 0.9% of the time on
  a yield of 0.6 and at once on the starving box's 0.03. It is a starvation
  guard, not a tuning knob. A landed segment is progress that is never
  undone, so a session terminates at the floor however crowded the
  connection is, and a pinned `segment_rows` (a test, a sweep) is never
  adapted.
- **How small is worth going is the machine's answer, not a constant.** A
  segment has a FIXED cost no smaller segment escapes: the statement's own
  parse and bind, and DuckDB's set-up of a scan over every row group of the
  table. Measured through the manager on 2026-09-20 over a 2M-row table —
  M4 Max, 8192-row segments at 0.40 ms against 2.6 ms for 524288-row ones,
  so the table costs 98 ms of scanning in small pieces and 10 ms in default
  ones; on the x86 box, ~1.5 ms fixed and 1.75 ms for 8192 rows against
  11.6 ms for 500000. Halving the size therefore adds a whole fixed cost per
  pair of segments, and below some size it buys almost nothing: 245
  attempts of 1.75 ms each is not progress over 4 of 11.6. So the floor is
  **the smallest size whose predicted total for this table stays within 4×
  of the total at the default size**, priced from the segments that actually
  landed here (the fastest per size — a segment that ran beside a statement
  read slower than it is, and the quantity wanted is the work, not the
  contention). Where a segment's cost really is `fixed + rows × per_row`
  that is exactly the size at which the two parts are equal. An untried
  halving is priced at the least it could be worth (a quarter off), which
  lets the size fall three halvings below the last measured one before the
  budget stops it, measuring each size on the way; a table is never cut into
  more than 2048 pieces; and until a segment has landed at the default size
  at all — pricing a halving needs TWO of them, one being the default — the
  floor is the old constant, 1/32 of the 8 MiB default, and the size goes on
  halving on the yield rule alone until it gets there. That matters because a
  connection starved from its first statement never collects a second size:
  measured on the x86 box, one segment of nine landed, the model stayed empty
  and a floor derived from that single point would stop the shrinking at the
  size already in use, with the window it was measuring (4.0 ms) twice what a
  segment an eighth that size costs there. The unpriced path is therefore
  exactly what it was before any of this was measured — bounded at five
  halvings, no retry loop, 1/32 still a floor — and starvation is reported
  there. Given the whole curve the priced rule derives 32768 rows on the x86
  box, where that constant happened to sit, and 65536 on the M4 Max. The
  measured window has one say of its own, in the direction it can be trusted:
  a connection plainly leaving several times what the cheapest segment cost
  here lets those blind halvings through a priced floor as well. It only ever
  ALLOWS — never forces a segment, never goes below the constant, never
  overrides a size that is landing.
- **A connection that leaves no window is told so, not ground finer.** When
  the yield asks for a smaller segment and the floor refuses, the manager
  records that the session is STARVED and `progress()` reports it with the
  numbers it was judged on: the window the workload has been leaving
  (measured from how long interrupted segments got to run), what a segment
  costs here, and where the floor is. Nothing is forced: the set does not
  become resident, every statement keeps its native answer and its native
  speed, and `KNOWN_ISSUES.md` carries the honest limit with the two things
  a user can do about it (`residency='eager'`, or a pause in the workload).
  Forcing one segment per second through the interrupt would buy progress at
  a user statement's expense, which is rule 1's line; it is measured in
  `docs/RESEARCH_NOTES.md` (2026-09-20) and not taken.
- **The segment statement is planned once per session.** The session
  `PREPARE`s it and then sends only the row range (`EXECUTE seg(a, b)`),
  which takes the parse and bind out of every segment: measured on an M4
  Max, 0.50 → 0.40 ms for an 8192-row segment and 0.93 → 0.81 ms for a
  13-lane one, about a tenth of a small segment. The range stays a literal
  because the plan then still prunes row groups by it — the wrapper's
  parameter path measured *slower* than the literal one (497 µs against
  368). An engine that will not take the `PREPARE` gets the statement
  rendered per segment as before; the rows read, and their order, are the
  same either way, which `rows_seen == rows` and the wrapper suite's
  tiling check are what prove.
- **Quiet period and rate cap.** No upload session starts within 2 s of the
  last invalidation of that table, and no more than one session per table
  per 30 s (wrapper settings). A write-heavy session therefore runs native
  rather than re-uploading after every write.
- **Epoch capture.** The upload records the set's epoch at start; when the
  device work finishes, the set becomes ready only if the epoch is
  unchanged; otherwise the buffers are freed.
- **Ready means uploaded *and prepared*.** On CUDA the expensive part of a
  set is the key sort, built today lazily on the first query
  (`ensure_join_cache` / `ensure_sort_cache`, `cuda_aggregator.cpp`); a set
  marked ready at upload would make the first hit pay seconds of sorting.
  The upload path calls a new `ResidentColumn::prepare()` (one ABI entry on
  the shared interface; Metal implements it too) that builds the sort cache
  on the upload stream and records a completion event; the set flips to
  ready after that event completes.
- **Ready for a VIEW is never a stored fact.** Since the store (§5.10) a
  single-table set — and a device join's base set — is a view synthesised on
  lookup from its table's columns, so it exists only while every lane it names
  is in the store and is gone the moment one of them leaves (a write's
  `gpu_invalidate`, `gpu_drop_column` under the budget). The manager may
  remember that such a set was ready, but never rely on that without the
  extension's word, and three rules keep the two in step. Its own invalidation
  takes a store PREFIX, as `gpu_invalidate` does, so every set over an
  invalidated table goes at once, the sources' tables of a join included — the
  error names the statement's set, not the table that moved. Re-queueing a set
  never touches its RECIPE (which lanes are missing, the upload statement, the
  sort cache): what the next upload must fetch depends on what the store holds
  then, which only the next sighting knows, and a recipe erased to "nothing to
  upload" would make a set ready for free over columns that are gone. And the
  one session that would otherwise take readiness on trust — a set whose recipe
  says every lane is already there — asks `gpu_store_columns()` first, as does a
  materialise step whose source the extension says is absent; a set the
  extension does not hold goes back to `missing`, where the next sighting
  rebuilds it, and a set materialised from it goes with it. None of this is on
  the warm path: a ready set is answered from the manager's own state, and these
  questions are asked only by a cold set's session or by a step that has already
  failed. Meanwhile the statement runs on DuckDB (rule 2) and
  `last_rewrite()["error"]` says what the set is waiting on.
- **Memory budget.** Wrapper setting `memory_budget` (bytes, or `'16GB'`;
  `0` / `'unlimited'` removes the cap; `GPUDB_MEMORY_BUDGET_MB` overrides the
  default). Default: 25% of unified memory on Apple silicon — the GPU shares
  it with DuckDB and everything else on the machine — and 50% of device
  memory on a discrete GPU (until the backend reports its device memory
  through `gpu_build_info()`, a discrete GPU gets the smaller of 25% of host
  memory and 8 GiB). Implemented in the wrapper (`_residency._make_room`),
  with the extension as the source of truth:
  - *Before an upload* the set's cost is estimated as `rows × (Σ lane widths +
    key width + 4 + 8) + rows × lanes / 8`: an upper bound on each lane, a
    validity bit per row and lane, the key lane's sort cache (its width plus a
    u32 row id) when that lane is the one being uploaded, and one row-sized
    scratch lane. The bound on a lane's width comes from two places, narrowest
    wins: the DuckDB type of the column (BOOLEAN / TINYINT 1, SMALLINT 2,
    INTEGER / DATE 4, everything else 8) and, for a lane that is a plain
    column, the column's own min and max from DuckDB's zone-map statistics
    (`SELECT stats(col) FROM t LIMIT 1` — metadata, 0.1–0.4 ms at SF10, read
    once per template and cached). Since stage C a backend stores a lane at
    the narrowest signed width its values fit
    (`docs/RESIDENT_COLUMNS_DESIGN.md` §6), and the type alone is a poor bound
    on that: an `INTEGER` key holding 0–999 is stored at two bytes and a
    `BIGINT` payload holding 0–96 at one, which made the estimate 2.4x the
    truth and refused sets that fit (2026-09-20). Statistics are bounds — loose
    if anything, never narrower than the data — which is the direction an upper
    bound needs; a lane whose statistics cannot be read, or whose min/max are
    not plain integers (a DECIMAL image, a string hash, a computed
    expression), keeps its type's width. On a backend that does not store
    lanes narrow (`gpu_build_info()` says `narrow=false`) every lane is
    charged 8; a set with no key (§4.12) is charged no sort cache. It is an
    UPPER bound by construction — that is what the admission rule needs — and
    a wrapper test pins it against what `gpu_residents()` /
    `gpu_store_columns()` report afterwards, on a BIGINT table and on a
    narrow-typed one. An uploaded join counts its result rows, a device join
    at most its probe table's.
  - *What is resident and what it costs* is ONE PHYSICAL THING COUNTED ONCE:
    the distinct columns of `gpu_store_columns()` (`bytes` includes the
    derived structures on the column — its sort cache, its group-id lane) plus
    every set in `gpu_residents()` that holds columns of its own. Neither
    surface is the total on its own, and getting that wrong is wrong in both
    directions: a store-backed set is a VIEW over shared columns and reports 0
    bytes in `gpu_residents()` by design, while `con.memory()["sets"]` reports
    per set what its lanes cost — so summing the first misses every view and
    summing the second counts a shared column once per reader (measured
    2026-09-20 over 26 sets: 0 MiB and 2143 MiB against 489 MiB physical).
    `con.memory()["bytes"]` is the physical total and is what the budget is
    compared with; the per-set figures are the policy's ranking quantities and
    are not summable. `con.memory()["device_allocated"]` is what the driver
    says the process holds, where a backend can say
    (`gpu_build_info()`'s `device_allocated=`, from a
    `src/include/backend_notes.hpp` note); it exceeds the physical total by
    the backend's own machinery and any operator's working memory, and that
    difference is exactly what the budget does not account for. Sets uploaded
    by hand count toward the total and are never evicted.
  - *Working memory* — the exact reduce's scratch, a sort's temporaries — is
    never resident, so no budget over resident bytes can hold it. When a
    statement fails for it the sets are refused (so the next statement over
    the same template does not repeat the failure), and where the backend says
    how much it needed and how much was free (`out of memory (needs 274 MiB of
    working memory, 186 MiB free)`) the shortfall becomes a headroom the
    budget holds back from then on, taken at its largest. It is the device's
    own measurement of this workload; a backend that reports no numbers leaves
    it at zero.
  - *A refused upload is remembered.* A set the budget or the device turned
    away is not asked for again until one of the things the answer was taken
    against moves: the set's epoch (a write), the budget, the anti-thrash
    window, the resident population (an eviction freed room), or the retry
    time (30 s). Without this an eager connection re-ran the whole admission —
    and, where the refusal came from the device, the whole upload — once per
    statement for ever. `max_attempts` is a rate limit under that rule, not a
    cliff: the attempt budget is given back when the refusal lapses.
  - *A set must be on the DEVICE or nowhere.* An upload that the GPU refuses
    is reported (`GPUDB_DEVICE_UPLOAD_REFUSED`) rather than placed on the host
    reference, because a host-resident exact set makes the wrapper rewrite
    onto the CPU reference — slower than the database — and because a store
    filled by several uploads, one of which landed on the host, is what
    produces "columns are resident on different backends" one statement later.
    As a second line `gpu_store_columns().on_gpu` reports where each lane
    actually is (NULL where no backend can say, which is not "on the host"),
    and the wrapper drops any host lane and refuses the set.
  - *Eviction* goes by what a set is WORTH (see "Value-aware residency"
    below), through `gpu_drop_resident` — and, since the store (§5.10),
    through `gpu_drop_column` for the columns views share: a view costs
    nothing, its columns are what the budget counts (`gpu_store_columns()`),
    and a column's worth is what the views over it are worth. Never evicted: a
    set an operator is using (`refs > 0`), a source of the set being uploaded,
    a source of another resident set and its store columns (the derived set
    goes first — dropping a base table's lane from under a join would turn
    every guard of that join stale).
  - *A set that does not fit* — larger than the budget, or not worth more than
    what it would have to displace — is not uploaded. Its statements keep
    running on DuckDB with `last_rewrite()["reason"] == "memory"`, and
    `detail` carries the arithmetic; a refused set is asked about again no
    sooner than the failed-upload retry time (30 s), not on every sighting.
  - *The gate* is `scripts/budget_gate.py` (§9.3): a long eager session over
    169 distinct templates under a budget too small for them, asserting at
    every sample that the physical resident total is at or under the budget,
    that `evictions_wasted` is 0, that no lane is on the host, that every
    statement's rows equal plain DuckDB's, that nothing declines with `error`,
    and that no set is uploaded more than once. The bound is EXACT rather than
    "the budget plus one upload in flight": admission decides before it
    uploads, so nothing is ever above the line. It runs in `local_check.sh`
    (56 s at SF1). With `--refuse-mb N` the Metal backend refuses any exact
    upload above N MiB, which is the only way to reach the device-refusal
    paths on a machine with memory to spare.
- **Value-aware residency (2026-09-19).** Least recently used says nothing
  about what a set is FOR. Under a budget smaller than the working set it lets
  a set that saves 25 ms a run hold memory a set saving 250 ms a run needs,
  and it lets a looping workload cycle evictions, each re-upload costing
  seconds in the background while its statements run native. The quantities,
  all in `python/gpudb/_residency.py`, all O(1) per statement:
  - *The value of a set* is a decaying rate — the milliseconds of DuckDB time
    it saves per second of wall time:
    `Σ_uses saved_ms · e^(−age/τ) / τ`, τ = 300 s. It is one float per set,
    updated on each use as `value ← value·e^(−Δt/τ) + saved_ms/τ`
    (`note_use`, one dict lookup and one `exp()` under the manager's lock), so
    a set that goes quiet stops holding memory a few minutes later without
    anybody sweeping anything. `saved_ms` comes from the statement that just
    ran (`Connection._note_value`): measured as `native − rewritten` where the
    template's native time is known, and otherwise estimated from this
    connection's own measured speedup S — the median of the templates that
    have both times, clamped to [1.2, 20] and 2.0 until three have been
    measured. A use of a set that is NOT resident (the statement ran native)
    is an estimate, not a measurement, and counts for half a resident use;
    that is what makes residency sticky, because at equal true value a
    resident set's accumulator then grows twice as fast as its challenger's
    and the two cannot trade places.
  - *Value per byte* is what admission compares, because bytes are what
    eviction frees. A set's value is spread over the store columns it reads in
    proportion to what each one costs, and a column read by several sets
    carries the sum of their shares — so evicting one reader of a shared
    column, which frees nothing, is never mistaken for a saving.
  - *The value of a candidate* that has never been resident: its native time
    and its sighting rate are known, its speedup is not, so its saving is
    estimated through S and credited on every sighting exactly like a use. A
    candidate nobody has measured at all — the first sighting of a template on
    a connection whose budget is already full — is priced at the MEDIAN value
    density of what is resident: absent evidence, a set is worth what this
    connection's sets are typically worth, which lets it displace the cheapest
    thing there is and nothing better. Being wrong is self-correcting, because
    one statement later the measurement replaces the guess in the same
    accumulator.
  - *Admission vs eviction: snapshot, plan, then execute.* `_make_room` takes
    a snapshot of what is resident, builds the WHOLE eviction plan over it
    without dropping anything (`_plan`), and only then executes it
    (`_evict`). A plan that cannot reach the budget, or is not worth
    executing, refuses with everything still resident. The earlier shape
    dropped one unit at a time inside the loop that was still deciding, so it
    could run out of acceptable victims *after* destroying several for a
    candidate it then declined anyway — measured at SF10/12 GiB: ~1.9 GiB of
    resident sets torn down in one loop by two candidates that both ended up
    native, and a third query pushed off the device as a result.
    `memory()["evictions_wasted"]` counts evictions that bought nothing and is
    0 by construction now except when a drop itself fails; a failed drop makes
    the caller re-plan against a fresh snapshot rather than carry on against a
    picture that is no longer true (three plans, then a refusal).
  - *Two quantities, two jobs.* **Value per byte decides WHO goes** — units
    are taken cheapest first, because a byte freed from a low-density unit
    costs the least value; ties break to least recently used, and a unit the
    minimum age protects sorts last whatever its value. **Total value decides
    WHETHER** — the plan runs only if the candidate is worth more than
    everything in it put together, by a hysteresis margin of 1.25. A candidate
    that needs three victims must beat the three together, not merely be
    denser than each; that is the exchange that makes the resident population
    better rather than only differently arranged, and it is why a small cheap
    set never displaces a large valuable one. The margin is also the whole
    anti-ping-pong argument: A displaces B only if v(A) > 1.25·v(B), and B
    cannot displace A back without v(B) > 1.25·v(A). When the candidate is
    refused, `detail` names the plan and what it would have cost.
  - *The minimum age* (60 s) is what it always was — anti-thrash — but stated
    as what it is for: a set gets the chance to pay back its upload, and
    paying back means answering a statement. So a unit is protected while it
    is younger than 60 s AND has not yet saved anybody anything; after that it
    competes on value, however young. This was decided by measurement: the
    22-query TPC-H run fills the budget inside 60 s and every set in it has
    already answered by the time the next statement arrives, so a wall-clock
    minute was refusing Q18 (15×) and Q19 (14.5×) the device that Q13 and Q15
    had just taken. A still-unproven unit can be interrupted only by a
    candidate worth twice the typical resident set, and a set that an override
    took off the device may not override its way back for 60 s — so two sets
    cannot ping-pong through a third.
  - *Where it runs, and what it costs.* `_make_room` is called from the
    background worker's thread in the default residency mode, and inline only
    under `residency='eager'`, which uploads synchronously by design. The
    policy's own arithmetic (`_plan`: densities, the median, the victim order,
    the two rules) measured 0.104 ms median and 0.115 ms maximum over 36 calls
    under real contention at SF10; the rest of `_make_room`'s wall time is the
    `gpu_drop_*` calls it executes, which is device work and only happens when
    a candidate has been accepted.
  - *Explainability.* `Connection.memory()` reports `value` (ms saved per
    second), `density` (the same per GiB) and `evictions_wasted`; the shell's
    `.residents` prints the density as `worth`; every eviction log line says
    what went and what it was worth against the set that displaced it, and
    every refusal ends "Nothing was evicted".
  - *Where index vectors plug in.* PR #142 (a join set held as row-index
    vectors: 1.2–1.9× slower to read, much smaller) is the other lever on this
    same pressure. In these terms it is a second FORM of a set with a
    different point on the value/bytes curve — lower value, far fewer bytes,
    so usually a higher density. The place it attaches is admission: when a
    candidate is refused, or when it would have to evict something denser,
    re-price it in its index-vector form and compare that density instead of
    declining. Nothing else in the policy changes; it is out of scope here.
  `GPUDB_UPLOAD_POOL_MAX_MB` stays what it is — the extension-side cap on
  **host** upload buffering — and is documented as such.
- **Upload cost (measured 2026-09-17).** A statement's time on the device is
  kernel-bound (wrapper ≈ 0, guard 0.2–0.5 ms, table function ≈ the whole
  statement); the upload was not: 30–58 ms for two 6M-row lanes that DuckDB
  itself materialises in 5–8 ms. Three changes, none of them the C API:
  the Metal copy from staged rows into device buffers runs per span in
  parallel with a NULL-free fast path (prefix sums give every span its output
  ranges, so the layout is byte-identical); the sort cache takes the sorter's
  output buffers instead of copying them and stages in parallel
  (`MetalRadixSort::sort_iota_take`), and the sorter no longer keeps gigabytes
  of staging alive after a large sort; and the host staging of an EXACT upload
  has its own cap (`GPUDB_EXACT_UPLOAD_POOL_MAX_MB`, default half of physical
  memory) — the general 4 GB cap, a guardrail against window-frame buffering,
  had kept every set above ~250M row-lanes off the device (TPC-H SF50: 0 of 22
  resident before, 10 of 22 after).
  What the CUDA backend has to implement to join this path, and the tests that
  prove it, is listed in `docs/CUDA_EXACT_PATH.md`.
- **When the rewritten statement itself fails.** Staleness was the only
  error the wrapper recovered from. Any other error of the rewritten form — a
  device allocation that fails at query time despite the budget, a set
  dropped behind the wrapper's back, a defect — is now answered by running
  the user's ORIGINAL statement on DuckDB (rule 2: if that raises too, it is
  DuckDB's own error for the user's own statement), the template stays native
  afterwards (`reason == "error"`), and the text is kept in
  `last_rewrite()["error"]`. A user interrupt is not retried.
- `residency = 'manual' | 'eager' | 'background'` is a wrapper setting:
  `'eager'` uploads on first sight (for scripts that know their workload),
  `'manual'` restores v0.6 behaviour (`gpu_upload_pair` only, no managed
  sets, no rewrite).
- **An upload with no row (2026-11-27).** A background session says so
  itself: `gpu_upload_finish` raises `GPUDB_UPLOAD_EMPTY`, the set is refused
  and the statement runs on DuckDB. An eager upload is one statement over the
  whole result and raises nothing — an uploaded join (§4.13) whose ON or WHERE
  keeps no row was marked ready with no set under its name, `execute()` paid a
  failed device attempt per run, and every `sql()` relation raised `no
  resident set named …` (`gpu_agg_exact_global` for the global form). An
  empty table's store upload left no lanes and was re-attempted on every
  statement. `ResidencyManager.upload_now` now asks the extension whether the
  set (or the view's lanes) exists before the post-upload steps; when it does
  not, the set is refused with `GPUDB_UPLOAD_EMPTY` and the refusal holds
  until the data, the budget or the resident population moves — not for the
  retry window, since emptiness is the data's. The statement is DuckDB's, so
  the global form returns its one row of NULL / 0 exactly as native does.

### 5.6 Concurrency — prerequisite of the background path
Before the residency work described here, `gpu_resident.cpp` took the global mutex inside
`upload_update` and `upload_combine` (DuckDB's per-thread aggregate
callbacks) and incremented one process-wide atomic (the host pool-cap
accounting) **per row** from every scan thread. Measured on SF10: Q18-inner
798–811 ms against an 80 ms baseline (0.10×) while an upload ran, and small
statements 1.5× slower for the whole window. Milestone 0b (PR #84, Linux
gate on the 4090, 2026-09-03) found that the per-row atomic, not the mutex,
was the starvation: removing it alone took a 60M-row upload from 1.8 s to
0.36 s and the concurrent native Q18 from 575–1450 ms spikes to
311–327 ms. The mutex removal, the 8 MiB segments and the device-side split
each mattered for footprint (host peak 2.8 GB → 0.9 GB, finalize
478–1018 ms → 172–232 ms), not for starvation. The structural changes:

- per-thread upload state with **no lock in `update`**; the lock is taken in
  `combine`/`finalize` only (already the contract for source states); pool
  accounting batched per chunk, never per row;
- a short registry lock for lookup only; per-set state
  `{uploading, prepared, ready, stale, epoch, completion event, refcount}`;
- upload and prepare work on their own device stream (CUDA stream; Metal
  command queue) outside any global lock; a per-set (not global) mutex
  around the sort-cache build;
- an operator call holds a **reference** on the set for the duration of the
  call instead of the global lock; eviction waits for the refcount to reach
  zero, so LRU can never free a column mid-query.

This is shared-extension plus CUDA-backend work carried as one
`feat/core-*` PR from the Linux machine (#84); the Metal
backend implements `prepare()` and the interleaved pair upload on its side
(#85).

**What the fixed upload still costs a neighbour, and why segments.** With
the callbacks fixed, a native statement on the other connection during a
whole-table upload measured 0.98× (Q18 inner), 0.94× (point lookup) and
0.82× (a 14 ms scan) of its p99 during a *control* — DuckDB's own `list()`
over the same two columns, no gpudb code — and that control itself costs
the native query 0.67–0.75× at p99 (a native `GROUP BY` 0.62×,
`count(DISTINCT)` 0.42×). One worker pool: any concurrent scan is a loss
for whoever shares it, and "≥ 1.0× at p99 during a background upload" is
not achievable in-process by any implementation. Swap, allocation, prepare
(41–51 ms on its own stream) and finalize were each ruled out as the cause.
So the upload is not allowed to be concurrent with the user's statements at
all: §5.5's idle segments with `interrupt()` bound the overlap to the
interrupt latency, and the gate row (§9.3) measures the user's statements
with the residency manager active, not a statement beside a running scan.
`scripts/residency_gate.sh` (from #84) remains the regression gate for the
callbacks themselves: the upload must stay no worse a neighbour than the
`list()` control, and its own duration is printed so the per-row atomic can
never come back unnoticed.

### 5.7 Shared with joins
A resident set is `{identity, columns, sorted key permutation, validity,
state}`. The v0.5 join build side is the same object, which is what lets the
transparent path's joins (§4.8, §4.13) go through the same manager.

### 5.9 Foreign writes: the file is the change log
The staleness guard (`gpu_assert_rows`) compares row counts, so a write from
another connection that keeps the count — an in-place `UPDATE`, a delete and
an insert of the same size — passed it, and the device answered from stale
values. Found and closed 2026-09-18. DuckDB has no table version to read, and
its storage metadata (`pragma_storage_info`, whose `has_updates` and block
positions would tell) costs 2.8 ms at SF1 and 175 ms at SF50 per look — not a
per-statement guard. What is: the database file and its write-ahead log. Every
committed write appends to the WAL (or, at a checkpoint, rewrites the file);
reads and rolled-back transactions touch neither; and only connections of the
same process can write a DuckDB file that is open, and they all share that WAL.
So before every rewritten statement the wrapper stats the database files and
their `.wal` (2–3 µs): a change since the last snapshot means some connection
committed a write, every resident set is dropped and the statement runs native
(`reason == "not_resident"`); the next statement rebuilds. The wrapper's own
writes re-take the snapshot after they run (a `stat`, nothing on the
connection), so they cost no second invalidation. Which files are watched is
read again after a statement that can attach one, at the start of the next
statement that looks for a foreign write (§3.3); a file already watched keeps
the snapshot it had, so a write that lands in between is still seen. Cursors of one connection share the snapshot.

Not covered by the file: an in-memory database, and a read-only connection
watches nothing because nobody can write the file while it is open
read-only. A checkpoint from another connection looks like a write and costs
one rebuild.

An in-memory database has no file, so every way to write it has to pass
through the wrapper's own write accounting (2026-11-27, after an independent
review found three that did not):

* **The connection's own methods.** `execute`, `executemany`, `sql` / `query`
  and the transaction calls always did. `from_query` runs a non-SELECT as-is
  and is now `sql()`; `abort`, `load_extension`, `create_function` and
  `remove_function` invalidate before they run. The last three change the
  database's function catalog under every handle, so they also move the
  process-wide count below: every handle then forgets which functions may
  stand in a lane, not only the one that called. `register`, `unregister` and
  `append` already invalidated. An `appender` adds rows only, which the
  row-count guard sees.
* **A relation's methods.** A relation can write inside DuckDB where the
  wrapper is not called: `insert`, `insert_into`, `create` / `to_table`,
  `update`, `create_view` / `to_view`, and `query(name, sql)`, which runs any
  SQL. Measured with no hook at all (1.5.6, 2.0.1): an insert moves the
  row-count guard, a new table or view is new to every decision, and a file
  database moves its file — only `update` and a `query` that is not one
  SELECT change data without moving anything the wrapper reads, on an
  in-memory database. Those two are counted, and only on a relation of a
  gpudb connection. The attribution is exact: on DuckDB 2.x a relation
  carries the very connection or cursor object that made it (`_con`), which
  the wrapper registers for each of its handles; on 1.x it does not, so the
  relations the wrapper hands out (`sql` / `query` / `from_query`, `table`,
  `values`, `read_*`, …) are tagged, and so is every relation a method of a
  tagged one makes (`filter`, `project`, `rel.k`, `rel["k"]`, …). A relation
  that outlives the cursor that made it counts for that cursor's family. The
  methods are replaced on the class by descriptors while a gpudb connection
  is open and put back when the last one closes: a relation of any other
  connection gets DuckDB's own bound method back from the attribute lookup —
  no frame, no counting, DuckDB's signature and traceback (~0.14 µs per
  lookup while installed). A gpudb relation's method calls DuckDB from the
  caller's frame (§3.3), keeps DuckDB's signature, and drops the wrapper's
  frames from an error's traceback but the one it raises from. The count is
  per family (`_note_family_write`): a member that sees it move drops its sets
  and decisions and reads its settings again before its next statement
  (`Connection._relation_write_check`). Introduced 2026-11-27 as a
  process-wide count over every relation method; a plain DuckDB connection's
  `insert` on an unrelated database then dropped every gpudb connection's
  sets, and plain DuckDB code saw the wrapper's signature and frames (found
  by the second independent review the same day).
* **Another connection to the same database.** `duckdb.connect(':memory:name')`
  anywhere in the process opens the one shared instance of that name, and a
  plain connection's UPDATE there leaves nothing the wrapper can read: no file,
  and the row count the guard compares is unchanged. There is no cheap exact
  signal (`pragma_storage_info` is the inexact one above), so a gpudb
  connection to a NAMED in-memory database declines every statement (reason
  `off`, the detail says why). Coverage cost: statements on `':memory:<name>'`
  run on DuckDB; `':memory:'` alone is private to its connection and is
  unaffected.

* **An attached database** (2026-11-27, a second independent review). The
  file watch covered the files attached when the root last looked: a file
  attached through a CURSOR was never watched, an attached in-memory database
  has no file, and a plain connection of the same instance could `DETACH` the
  alias and `ATTACH` another database under it — the guard counted the same
  rows, and the device answered from the first one. Now a table resolves for
  the device only where every write to it can be seen
  (`Connection._resolve_table`): the database `connect()` opened, as before,
  or an attached DuckDB database in a local file, whose file and WAL join the
  family's watch list whichever member (or connection the family does not
  see) attached it — a file watched before keeps its snapshot, so a write not
  yet looked at is still seen. An attached in-memory database, and one of
  another storage (a scanner, a remote file), decline with reason
  `attached`. And what is attached under the alias is part of the decision:
  every attached database a decision reads is named by its identity
  (`database_oid | path | type` from `duckdb_databases()`; a re-ATTACH, even
  of the same file, gives a new oid — measured on 1.5.6 and 2.0.1), read in
  the same round trip as the settings before every statement on the device
  (§5.11), so a database swapped under the alias takes the decision again
  over the new tables, whose sets are other sets. The read costs about 200 µs
  on 2.0.1 (100 on 1.5.6) for a statement over an attached database, and
  nothing for one over the database `connect()` opened. Not covered: that
  database itself DETACHed by a plain connection of the instance and another
  ATTACHed under its name (DuckDB allows it; the root's statements then fail
  natively until it is re-attached) — reading its identity before every
  statement would cost every statement the 200 µs, so it is left to the file
  watch, which sees a re-attach of a file that has a WAL or is checkpointed,
  and is otherwise open. An exact free signal would be the guard comparing
  the table's catalog oid in the extension (`gpu_assert_rows`), which a
  later extension release can add.

### 5.10 Resident columns: the store
The storage design that replaces per-statement sets with per-table columns —
one resident copy per column in row-id order, sort caches per key column, joins
as index vectors, chunks for appends and for tables above the budget — is
`docs/RESIDENT_COLUMNS_DESIGN.md`. Stage A (2026-09-18) changed the exact
columns' layout: rows stay in input order and a NULL key is a bit in the key's
validity bitmap, no longer a trailing block. Stage B (2026-09-18) is the
store: `gpu_upload_columns` uploads a table's lanes by name in row-id order
into its `TableStore`; a statement's set — and a device join's base set — is
a *view* synthesised from the store's columns on first use, sharing the
columns, the dictionaries and the key's sort cache with every other statement
on the table. The wrapper asks `gpu_store_columns()` what the table holds and
uploads only the missing lanes (`_rewrite.store_lanes` / `store_upload_sql`,
`connection._store_upload`); the budget counts and evicts columns
(`gpu_drop_column`) and a view whose lane went is re-synthesised once the lane
is back. Nothing in the rewrite, the guards or the gate changed; every suite
and the gate are the proof. Join results are still copies — stage D.

### 5.11 Settings: a statement is answered under the settings in force
Found 2026-11-26 in the released wrapper (pip 0.7.3): one cursor of a
`gpudb.connect()` family ran `SET default_collation = 'nocase'`, and its
sibling, which had decided `SELECT s, count(*) … GROUP BY s` under binary
collation, kept answering it from the device — 6000 groups where DuckDB
returns 3000. The wrapper re-read the settings of the cursor that ran the
`SET` and of nobody else, and a new cursor copied its parent's cached values
instead of reading its own. A second review (2026-11-27) found the output names
under `preserve_identifier_case = 'uppercase'`, the catalog as an input to a lane
(a TEMP macro, a Python function, one-argument `age()`), a `SET` that dropped
every resident set, and cursors without their parent's capabilities; each is
covered below.

**Which settings are shared.** Measured with pairs of connections on one
database (a `cursor()`, and a second `duckdb.connect()` of the same file in
the same process, behave alike), on DuckDB 1.5.6, 2.0.0 and 2.0.1, for every
name in `duckdb_settings()` that accepts a second value — not read from its
`scope` column, which says GLOBAL for both kinds:

- *Database-wide on a plain `SET`*: `default_collation`, `default_order`,
  `default_null_order` (and its alias `null_order`), `old_implicit_casting`
  (listed by 1.5; 2.0.x still accepts it without listing it, and it is still
  database-wide there), `preserve_insertion_order`, `enable_optimizer`,
  `disabled_optimizers`, the `arrow_*` output settings, `threads`,
  `memory_limit` and the other engine-wide resources. A `RESET` of one of
  these from any connection resets it for all.
- *Connection-local on a plain `SET`*: `integer_division`,
  `ieee_floating_point_ops`, `error_on_division_by_zero` and
  `regex_match_operator_semantics` (2.0; 2.0.1 accepts both although its
  `duckdb_settings()` does not list them), `legacy_disable_null_type` (2.0),
  `dialect_compatibility_mode` (2.0), `TimeZone`, `Calendar`, `preserve_identifier_case`, `search_path`,
  `errors_as_json`, `order_by_non_integer_literal`,
  `scalar_subquery_error_on_multiple_rows` and the rest.
- *Every* setting is moved for every connection without a session value of
  its own by `SET GLOBAL` (or `RESET GLOBAL`) from any connection — except
  `search_path` / `schema`, which have no global value — and `SET SESSION`
  makes even a database-wide one local.

So what the wrapper saw its own cursor do proves nothing about the settings
in force: a sibling, `SET GLOBAL`, `RESET`, a plain `duckdb` cursor on the
same database, or `con._raw` itself can move them.

**Which of them can change an answer.** Three different things depend on
settings, and each is made safe differently:

1. *The decision and its rendering.* Which table a name is (`search_path`, the
   current database); the rendered ORDER BY — which rows a top-k returns, where
   a NULL group sorts (`default_order`, `default_null_order`); whether a VARCHAR
   key, predicate or output may be taken at all (`default_collation`: only
   binary); what a `/` in the statement means and what x / 0 is
   (`integer_division` — applied by the PARSER on 2.0, where `v / 2` round-trips
   as `(v // 2)`, but at evaluation on 1.5, where the text stays `v / 2` —
   `ieee_floating_point_ops`, `error_on_division_by_zero`); the output names
   (`preserve_identifier_case`: measured on 1.5.6, where it is a BOOLEAN, and on
   2.0.0 / 2.0.1, where it is a VARCHAR that also takes `'uppercase'` and keeps
   the spelling it was SET with — false / `'lowercase'` fold unquoted aliases
   and arguments down, so `AS Total` comes back `total` and the rewritten
   statement's alias for `"Kk"` would come back `kk`; `'uppercase'` folds them
   up, so `sum(v)` comes back `sum(V)` and `AS m` `M`, and a lower-case name is
   no longer safe; a column reference keeps the catalog's spelling under every
   value, quoted names are never folded).
2. *The values of a lane DuckDB computes.* A computed lane (in a single-table
   set or in a key join's base set), a join result uploaded as one set and a
   subquery lane are SQL that
   DuckDB evaluates on the upload cursor — a connection of its own, without the
   user's session values. What they hold can depend on `default_order` /
   `default_null_order` (`list_sort`, ordered aggregates, a subquery's ORDER BY:
   `WHERE list_sort([v, k])[1] < 20` changes with the order), the collation,
   the division settings, `regex_match_operator_semantics`,
   `old_implicit_casting`, `dialect_compatibility_mode`,
   `legacy_disable_null_type`, `scalar_subquery_error_on_multiple_rows` (a
   subquery with two rows is an error or a value), `order_by_non_integer_literal`,
   `lambda_syntax` (listed by 1.5; 2.0.x accepts it unlisted, and no lane holds
   a lambda, so it is carried for safety only) and `max_expression_depth`
   (whether it binds at all).
   Measured on 1.5.6: `SET ieee_floating_point_ops = false` on the wrapper's own
   connection, with background residency, got `[]` for
   `… WHERE (x / 0) IS NULL GROUP BY k` where DuckDB returns every group. These
   are `_LANE_SETTINGS`. A plain column lane is a cast of the column and depends
   on none of them, and a key join over plain base sets is materialised inside
   the extension from them, so no setting reaches it either. A lane's value can
   also depend on the CATALOG — which function a name is, which type a cast
   names — and on things no setting describes: the clock, the current date, a
   random state, a session variable (below, *the catalog*).
3. *What DuckDB binds in a prepared plan.* The wrapper PREPAREs a rewritten
   statement it has seen before and EXECUTEs it from then on, and a prepared
   plan keeps what was bound when it was prepared: a nested rewrite whose outer
   part casts a `TIMESTAMPTZ` to VARCHAR kept returning the old zone's text
   after `SET TimeZone` (1.5.6). Any session setting can matter there, because
   that outer part is the user's SQL.

**The mechanism** (`connection.py`):

- *Each decision carries the settings it depends on and their values*
  (`_decision_settings`, from the table atop the module): always `search_path`,
  the current database, `preserve_identifier_case` and `max_expression_depth`
  (whether the user's statement binds at all: 1.5.6 refuses `SELECT k, sum(v) …
  GROUP BY k` under 8 while the rewritten statement answered it, measured; below
  DuckDB's default of 1000 every statement is left to DuckDB); the orders when the
  statement has an ORDER BY or a LIMIT; the collation when a key, predicate or
  output is VARCHAR; the division settings when the statement or its rendering
  has a `/` (an `avg` only where the wrapper finalises a DECIMAL avg in SQL, with
  a `/` of its own, instead of `gpu_avg_decimal`: avg itself follows none of the
  three, measured on 1.5.6 and 2.0.1 over DOUBLE with inf / NaN, DECIMAL, BIGINT
  and HUGEINT); the lane settings its lanes can follow (below) when DuckDB computes a
  lane the decision reads (`_lane_sensitive`: a computed lane in its own set or
  in a join's base set, a join result uploaded as one set, a subquery lane's
  sentinel — not a key join over plain base sets, which no setting reaches). A
  decision may be taken on
  values read earlier, or, for a new cursor, on its parent's values: those are a
  hint, never trusted — the values the new decision depends on are read fresh
  at once (a handful, not every setting), and a decision taken under a value not
  in force is taken again under a full read.
- *Before a statement runs on the device* — after the set is known to be ready
  and the foreign-write check has passed, so a statement that ends on DuckDB
  (not resident, refused for memory, manual, a foreign write) reads nothing — the
  wrapper reads exactly those settings on the user's connection in one
  `SELECT system.main.current_setting(…), …` (qualified, so a user macro of the
  same name cannot stand in) and compares (`_check_settings`). In eager mode the
  check comes before the upload, which runs on the user's connection. If a value
  moved, the decisions taken under values no longer in force are dropped, with
  the declines that were not measured (a shape that did not bind under the old
  value may bind now) — others, and their measured verdicts, stay
  (`_prune_decisions`) — and the statement is decided again.
- *A lane's settings are part of its identity.* The name of every lane DuckDB
  computes carries a digest of the lane settings its value can follow, read off
  the lane's bound plan, which `_check_bound` walks anyway (`_lane_env`):
  `dialect_compatibility_mode` and `max_expression_depth` always; the two
  default orders where something in it sorts (`list_sort`, the grade_up and
  reverse-sort forms, `list_aggregate` and the list macros over it); the
  collation and `old_implicit_casting` (implicit casts to and from VARCHAR, and
  nothing else) where any value in it is a string; the three division settings
  where it divides or takes a remainder, and `ieee_floating_point_ops` alone
  where it computes in floating point; the regex semantics where it matches one;
  the NULL type where it holds a NULL literal; the lambda syntax where it holds a
  lambda; `scalar_subquery_error_on_multiple_rows` where it holds a scalar
  subquery that can return two rows — not an EXISTS or IN subquery, and not an
  ungrouped aggregate query, which returns exactly one (read off DuckDB's parse,
  `_subquery_feats`; a lane whose parse cannot be read gets the setting); and
  `order_by_non_integer_literal` where its text holds an ORDER BY. Only what can
  move the value is named, because every name is one more value the statement
  reads before it runs (13–15 µs each on 2.0.1, about 6 on 1.5.6).
  `k % 7` follows 5 of the 14, `l_extendedprice * (1 - l_discount)` 2. The tag of
  a join result uploaded as one set carries those its conditions and lanes
  follow, and the set records the values (`SetState.env`). A decision reads only
  these before it runs: on TPC-H at SF1 a statement with lanes reads 8–10
  values (Q4 9, Q5 8, Q17 9, Q22 10; they read 11, 9, 12 and 14 before the
  names were narrowed, 17 before lanes carried their own). Only a set
  whose upload has DuckDB compute a lane gets an env; a plain base set, a
  row-count sentinel and a join materialised on the device get none. The upload
  cursor is brought to exactly those values once per upload session of the set,
  before its first statement — one read, then a `SET SESSION` for each value that
  differs and for nothing else (`ResidencyManager.apply_env`). So a connection
  that overrides a lane setting for its session gets lanes built under its own
  value, next to everyone else's (measured with two sibling cursors under
  different `integer_division`, `default_order`, `default_null_order`,
  `scalar_subquery_error_on_multiple_rows`, `error_on_division_by_zero`,
  `regex_match_operator_semantics`, `ieee_floating_point_ops` on 1.5: each gets
  its own native answer from the device, alternating changes neither); a
  database-wide move of one builds new lanes only for the statements whose
  lanes depend on it and leaves every plain-column set resident; and a set built
  under one value can never answer under another. A plain-column set sets
  nothing, so an upload under `lock_configuration = true` proceeds; a lane whose
  values could not be put in force is refused like any upload that raised.
- *What a SET drops* (`_set_kind`). Through any wrapper cursor: a setting that
  changes no answer, no resident value and nothing a decision is taken on —
  threads, memory, temp space, progress bars, profiling, logging, checkpointing
  (`_INERT_SETTINGS`, and the no-argument PRAGMAs of the same) — drops nothing; a
  measured verdict is re-timed at its next execution, since native's speed can
  move with threads or memory. A setting decisions carry (`_SETTINGS_READ`, its
  aliases `null_order` and `schema`, a `USE`) drops no resident set: when it has
  run, the connection marks its settings, and the next statement that reaches a
  decision re-reads them and drops the decisions whose values moved — never the
  statement that set them, whose result is the user's (§3.3) — and a
  SET other connections can see moves the family's generation, so each sibling
  does the same before its next decision. `TimeZone` / `Calendar` drop what the
  connection decided (no lane can hold a time-zone-aware value, so no set
  depends on them), and a GLOBAL one does so for every sibling. Anything else — a
  `SET VARIABLE`, a setting not classified here, a PRAGMA that is a statement, a
  LOAD — drops every resident set and decision, as any statement other than a
  SELECT does. Measured from a sibling cursor in background mode: after `SET
  threads`, `SET memory_limit`, `SET enable_progress_bar`, `PRAGMA
  disable_progress_bar`, `RESET threads`, `SET SESSION integer_division`, a
  plain and a GLOBAL `default_order` / `default_null_order`, `SET TimeZone`, `SET
  GLOBAL TimeZone`, `SET search_path`, a plain set, a computed lane `k % 7` and a
  key join were each answered from the device by the next statement, with no
  upload in between; on the unchanged wrapper each of them dropped every set of
  the family and the next statements waited for the uploads.
- *Only the wrapper's own text is prepared.* A rewritten statement is built from
  a closed set of constructs (the device table functions, the dictionary join,
  the guards, casts to the native output types, `make_timestamp`, integer
  arithmetic, the `avg` quotient, ORDER BY / LIMIT over its outputs); what they
  bind depends on the orders, the collation, the division settings and the
  output names, which the decision carries. A statement with text the USER wrote
  in it — expressions over aggregates, the outer part of a nested rewrite — is
  never prepared, so DuckDB binds it under the settings in force every time.
  That costs what the PREPARE saved on those two shapes: 0.12–0.15 ms per execution on DuckDB 2.0.1 and 0.01–0.35 ms (typically 0.17) on 1.5.6 — paired medians of 400 runs of the rewritten text against an EXECUTE of the same text, 4M rows, load average 31–41 — not nothing. Getting it
  back safely would need the plan keyed on every setting the user's text can
  bind under — TimeZone and Calendar for a time-zone-aware cast, the collation,
  the division and casting settings, the search path for a name — read before
  every execution; the read of that many values (0.17–0.43 ms measured for 12–16)
  costs more than the PREPARE saves, so it is not taken.
- *Cursors.* A cursor has every capability its parent probed (the exact path,
  joins, the store, the global aggregate, narrow lanes: `_CAPABILITIES`). It reads
  nothing when it is made, and it decides nothing the family has decided: a
  template's decision is kept on the family's root (`_shared`), and a cursor that
  has not seen the template ADOPTS it — measured verdict and all — when every
  setting the decision depends on reads the same on the cursor (a decline is
  adopted unread: DuckDB answers it either way), together with the folded text
  of the statement and the list of tables above the floor. A cursor with a TEMP
  object of its own (a CREATE with TEMP, `register`) neither adopts nor
  publishes; every write or catalog move empties the shared decisions, as it
  empties a connection's own. Measured on pip 0.7.5, a GROUP BY through a fresh
  `con.cursor()` per statement ran on the device at 8.4–11.2 ms against 4.7–6.0 ms
  native, and `SELECT 1` through one cost 1.1 ms against 0.19 ms: a reused cursor
  was as fast as the root (4.26 against 4.26 ms, 20M rows), so it was not the
  path the missing capabilities sent it down but the fresh cursor deciding every
  template again (3.2 ms of parse, resolution and probes), reading the table
  catalog for the floor filter (0.7 ms), and — never having measured anything —
  running on the device a template the root had measured slower than DuckDB.
  Now (perf gate, provisional, load 7): 4.60 ms against 4.72 native and 8.36 for
  0.7.5; `SELECT 1` 0.22 against 0.19 native and 1.14 for 0.7.5. A `SET` another connection can see (a database-wide setting,
  anything GLOBAL) moves the family's generation; a sibling re-reads only when its
  next statement reaches a decision.
- `preserve_identifier_case` is read for every decision. Under `true` /
  `'preserve_case'` nothing changes; under false / `'lowercase'` a statement whose
  output names carry upper case declines (`settings`) and lower-case names stay on
  the device (they come out the same); under `'uppercase'`, and any value this
  client has not measured, every statement declines — or, over a table whose name
  the folding changes, does not resolve (`not_found`). The answer is DuckDB's
  either way, names and types included.

*A wrapper query that fails leaves the statement to DuckDB.* Under `SET
max_expression_depth = 8` on 2.0.1 the wrapper's own `duckdb_tables()` read
during name resolution does not bind although the user's GROUP BY does, and the
wrapper raised a Binder Error for a statement DuckDB answers. Any DuckDB error
while a statement is routed is now a decline (`error`), and the statement runs as
written (`_route_guarded`).

**The catalog.** A lane is computed once, on the upload cursor, and answers every
later statement, so what a function or a type NAME means is an input to it as
much as a setting is, and so is anything a function reads besides its arguments.

- *Functions: an audited allow-list* (`python/gpudb/_functions.py`). DuckDB's
  `stability` column is not the statement needed — one-argument `age(TIMESTAMP)`
  is listed CONSISTENT and subtracts from the current date (`… WHERE age(ts) >
  INTERVAL 1 HOUR` ran on the device and its lane was frozen at upload);
  `current_localtimestamp` is CONSISTENT on 1.5 and 2.0.0; a function registered
  with `create_function` is listed CONSISTENT and `internal` like a built-in. So
  every scalar function and built-in macro with a CONSISTENT overload in
  `duckdb_functions()` on 1.5.6, 2.0.0 and 2.0.1 (626 names besides the 284 ICU
  collation functions) was read and classified: 514 depend on their arguments only (the allow-list); 112 do not or are not row-local values at all — 46 catalog and PostgreSQL-compatibility functions, 32 internal plumbing names, 16 that read the session or the connection (`current_setting`, `getvariable`, `version`, `current_database`, the `inet_*` family …), 10 aggregate and table macros, 5 that describe the expression rather than its value (`alias`, `get_type` …), 3 that read the clock — plus the 284 ICU collation functions and one-argument `age()`, refused by its argument count. Only a name in the
  allow-list may stand in a lane, key, predicate or uploaded join condition, and
  only where the running DuckDB has it as a built-in (37 of the names are absent
  on 1.5.6, so a user function registered under one of them there is not taken
  for it); the bound plan is judged as well, so a macro's expansion and an
  overload refused by its argument count (`age` with one argument) decline too.
  A name in neither list — what a new DuckDB adds — is refused until audited, and
  the suite fails on the running DuckDB when it lists one
  (`function_audit_checks`). The allow-list is the safer direction; what it cost
  in coverage, measured: none on what the project runs — every function called in the wrapper and shell suites, the SQL tests and the 22 TPC-H queries that a lane accepted before is still accepted (the names the scan found refused, `json_serialize_sql`, `version` and the like, are the wrapper's own calls, never a lane), and TPC-H at SF1 on 2.0.1 takes the same route query by query as on main, 16 of 22 on the device with the thresholds and 19 of 22 without, rows identical.
- *A name must mean the built-in on every connection.* A name with any entry the
  user made — a macro in any schema, a macro in the connection's TEMP catalog
  (which only that connection sees: the upload cursor binds the built-in), a
  function registered through `create_function` — is refused in a lane, and so
  is a built-in macro whose body names one. Measured before: a TEMP `lower`
  macro made after `… WHERE lower(s) = 'a3'` was resident in background mode
  left the device answering 40 groups where DuckDB returns none. A cast to a type
  the catalog defines (`CREATE TYPE`, which a TEMP type can shadow and DDL can
  redefine) declines; a base table a subquery lane reads is resolved like any
  other name (a TEMP table declines, §5.1); `getvariable` and the session
  functions decline.
- *When the catalog can have changed, the family forgets what it read from it.*
  Every statement through any wrapper cursor that can change what a name means —
  DDL, ATTACH / DETACH, LOAD, a PRAGMA, an unclassified SET, a COMMIT or ROLLBACK
  (not a BEGIN), `register` / `unregister`, `create_function` /
  `remove_function`, `load_extension` — moves the family's catalog generation,
  before it runs and again once it has run; every member drops its decisions and
  its function catalog before its next decision (`_ensure_catalog`), and the
  connection that ran it drops them at once. A write by a connection the wrapper
  did not open to a database FILE moves the file or its write-ahead log, which
  the §5.9 check sees before every rewritten statement: it drops every set and
  moves the generation. INSERT / UPDATE / DELETE / COPY drop the sets as before
  but leave the catalog alone.
- *Not detected*: DDL through a connection the wrapper did not open on an
  in-memory database, or through `con._raw` — the §0 requirement (every
  connection to the database in the process is opened through the wrapper)
  covers both; a DuckDB relation's own `create_view` / `insert_into`, which bypass
  the wrapper's statement path altogether.

**Cost.** One round trip per statement that runs on the device, of the settings
its decision depends on — at least four values (`search_path`, the database,
`preserve_identifier_case`, `max_expression_depth`), plus the orders, collation and division settings the
statement's own text needs and the lane settings its lanes follow; nothing for a
statement that ends on DuckDB, for making a cursor, for a fresh cursor's
statement the family has declined, or for a sibling's statement that never
reaches a decision. A new decision reads the few values it depends on instead of
all eighteen. Re-reading the function catalog after a catalog change is one
`duckdb_functions()` scan, 6–9 ms, paid by the next statement on each member that
judges a lane. The read is DuckDB evaluating `current_setting()`: 0.05 ms for the
round trip and ~0.01 ms a value on 2.0.1 (3 values 0.09 ms, 17 values 0.27 ms,
quiet machine), the same within noise as a PREPAREd read or the same comparisons
written into the rewritten statement's own guard (tried: 0.07 / 0.26 ms more on
2.0.1; free on 1.5.6, which re-binds a prepared statement when a setting moves).
Measured by the performance gate (`scripts/perf_gate.py --quick`, DuckDB 2.0.1,
provisional: load 3.2 and 11 of 89 statements measured while other work ran)
against pip 0.7.5: five rewritten TPC-H SF1 statements (Q4, Q5, Q8, Q12 through
`execute()`, Q22 through `sql()`) are slower by 0.35–0.5 ms (1.11–1.17×), and 21
statements by 0.2–0.5 ms in a noisier run (load 4.2), which is this read; a variant that trusts the values the wrapper has SEEN — re-reading
only after a SET through a wrapper cursor or a family generation move, and
preparing user text again with every plan dropped on any such SET — had none
slower than 0.7.5 in the same run. It was not taken: it answers wrongly after a
setting moved through a connection the wrapper did not open or through
`con._raw` (the review's raw-cursor and `con._raw` forms), which the read exists
to catch; taking it means extending the §0 requirement (every connection
through the wrapper) from writes to settings, which is the owner's decision.

**Not covered.** A setting moved by another connection between the read and the
statement's execution is the same window the foreign-write snapshot (§5.9) has;
a relation from `sql()` that is read later than the call that built it widens
it to the caller's first fetch. Lanes built under a lane-settings value nobody
uses any more stay resident until the memory budget evicts them. A decision
DECLINED under a setting stays declined after the setting is put back by a
connection the family does not see, until the family next sees a `SET`, a write
or DDL — the answer is DuckDB's either way, so this costs speed only. A catalog
move drops every member's measured verdicts with its decisions, so a template
measured slower runs on the device up to three more times before it is measured
again.

## 6. The rewrite (piece D)

`gpu_rewrite_ast(tree, context)` over the serialized statement, pure:

1. Walk the tree for the §2 shape, reading every field (§2 rejection
   list); on the first non-matching node or field, return the input
   unchanged. The cost of an unmatched tree is a target of 0.05 ms in the
   function, measured by a unit test over the §2 rejection corpus once it
   exists (§9.1 carries the row; nothing is measured yet).
2. Read residency and thresholds **from `context`** (the wrapper resolved
   the identity, looked up `gpu_residents()`, and passed the set key, its
   column list, the effective backend, the table's row count and the
   connection's `default_order` / `default_null_order` /
   `default_collation`). If the backend is CPU: unchanged, reason
   `backend`. If the set is missing or not ready: unchanged, reason
   `not_resident`. Below threshold: unchanged, reason `threshold`. A C-API
   scalar cannot read catalog statistics from a JSON string, which is why
   these come from the wrapper.
3. Build the replacement tree: the base-table reference becomes a
   `TABLE_FUNCTION` reference to the resident operator with constant
   arguments `{identity tag, predicate program, aggregates, filter, top-k}`
   cross-joined to the `gpu_assert_rows` derived table with `WHERE gd.ok`
   (§5.4). Every remapped output is wrapped in a `CAST` to the native type
   (§4.2) and carries the user's alias, or, when unaliased, DuckDB's
   auto-generated name (`sum(l_quantity)`, `count_star()`); names and types
   come from one `DESCRIBE` of the original statement per template, run by
   the wrapper and passed in `context`. `HAVING` thresholds
   are rescaled exactly to the payload's scale: `>` floors, `>=` ceils, `<`
   ceils, `<=` floors; `=`/`<>` only when exactly representable, otherwise
   constant false/true; 128-bit thresholds on the two-limb path.
   `GROUP BY`/`HAVING` are removed; `ORDER BY … LIMIT` are **kept** and
   additionally pushed as top-k when direction and NULL order are known;
   everything else in the tree (CTEs, projections, further `ORDER BY`,
   joins to the result) is left as is.
   - **What a name in `ORDER BY` binds to** (2026-11-26, measured on DuckDB
     1.5.6, 2.0.0 and 2.0.1, which agree): an *unqualified* name — or ONE
     `COLLATE` over it (`k COLLATE NOCASE`) — is an explicit select alias
     first, quoted or not, and a column of the `FROM` only when no alias
     carries it; `t.k` is always the column; a name two aliases carry binds
     to the LAST of them. So `SELECT k AS kk, sum(v) AS k … ORDER BY k`
     orders by the sum. Names compare with **ASCII letters folded and nothing
     else**: `k` / `K` and `kÉ` / `KÉ` are one name, `ké` / `KÉ`, `strasse` /
     `straße` and `k` / U+212A KELVIN SIGN are two — for aliases and columns
     alike — so the wrapper compares names through one table
     (`_rewrite.IDENT_FOLD`), never Python's `casefold()` or `lower()`. Any
     other `ORDER BY` expression (`-k`, `k::BIGINT`, `abs(k)`, `CASE`, two
     collations), and `GROUP BY`, `HAVING` and `WHERE`, bind the other way
     round: a column first, an alias only when no column carries the name
     (in `HAVING` a column that is not grouped does not count). The plan
     records the ORDER BY target as the index of the output it binds to, the
     renderers name that output by its final name, and a pushed top-k
     selects by that output's aggregate. Every pass that rewrites a tree
     before the matcher sees it keeps those bindings: the split (§4.11)
     keeps an alias, and its collation, in the outer `ORDER BY`; the
     shorthand pass (§4.21) leaves an ordinal as an ordinal where the bare
     select item would be a name another output carries; the fold (§4.16,
     views, CTEs) keeps an outer alias in `ORDER BY`, qualifies a substituted
     derived column whose bare name an output carries, and replaces a name
     no derived column carries — which DuckDB bound to an outer alias
     (`… FROM (SELECT k AS kx, v FROM t) d WHERE w < 3` with `kx AS w`) — by
     that alias's expression, so a column the derived table hid cannot take
     it over once folded; in an arm of a join such a name may be another
     table's column instead, so it stays as written unless the arm's own
     table has a column of that name (one catalog read, made only then), and
     then the statement is not folded; the join lowering leaves an
     alias-bound name alone and declines a resolved column whose virtual name
     another output's alias carries. What declines: a name two outputs carry
     (the rewritten statement names every output, so it could not say which
     one), an alias-only name inside an `ORDER BY` or `HAVING` expression the
     split cannot place. The tie guard's window (§4.24) is the one place in
     the rewritten statement where a name binds the `FROM` before an alias —
     a table-function column (`count(*) AS count`), or a relation, where
     `"r"` is the table function's whole row (`sum(v) AS r`) — so the
     reference renderer's window never names the output: it ranks the
     output's own expression, whose column references are qualified. The
     extension's tie guard does name it, so a top-k whose output is named
     like a table-function column or like any relation its rendered
     statement introduces is drawn by the reference renderer. No query is
     added on the path of a statement without such a name.
4. `last_rewrite()` is a **wrapper** method (not a SQL function: the scalar
   is pure and may run in parallel) reporting, for the last statement on
   that connection, whether it was rewritten and if not why (`shape` /
   `not_resident` / `threshold` / `memory` / `backend` /
   `transaction` / `too_long` / `double` / … — the full list is `REASONS` in
   `python/gpudb/connection.py`), which is also what the gate
   parses. `EXPLAIN` of the rewritten statement shows the `gpu_*` table
   function in the plan.
   Beside `reason` it carries **`detail`**: one sentence, for a person rather
   than a program, saying what the reason was about. `reason` stays the short
   code a caller matches on and never moves; `detail` explains it, and it is
   written by whoever took the decision rather than reconstructed afterwards —
   a threshold hands over its own text (`7 groups < 1000`, `selectivity 0.09 <
   0.5 for the plain form`), the matcher hands over the expression it could
   not express, a measured decline hands over the two times it compared
   (`measured 4.20 ms rewritten vs 3.10 ms native (re-measured in 60 s)`), a
   set that is not ready hands over what it is waiting on, and a rewritten
   statement names the path it took (`the resident GROUP BY`, `a key join
   materialised on the device`, `the global masked aggregate — no GROUP BY,
   one pass, one row`). It is empty when the reason is the whole answer. The
   quantities in it are the ones the decision actually used: a decline that
   measured 0.9x prints 0.9x. Every client reads the same sentence — the
   shell's footer and `.gpu` print `detail` verbatim rather than inventing
   their own wording, which is why it lives here and not in `_shell.py`.
   Two forms the reference renderer and the scalar both produce, settled
   while building them (2026-09-03): a `HAVING count(*) <cmp> n` beside
   `sum(v)` uses the SUM function and carries the count predicate in the
   outer `WHERE (gd.ok AND r.count <cmp> n)`; an `ORDER BY <ordinal>` is
   resolved to the select-list item and pushed as top-k when it names the
   aggregate with a known direction and a `LIMIT`. Reason order in the
   scalar: shape, backend, nulls, overflow, threshold, not_resident — a
   shape miss is reported as `shape` even when the set is not ready.
5. Settings are wrapper-side: `gpudb.connect(transparent=True,
   residency='background', memory_budget=None, floor_rows=None)` and
   `con.gpudb.transparent = False` at runtime. For scripts, the wrapper also
   honours `SET VARIABLE gpudb_transparent = false` (read back with
   `getvariable()`, plain SQL on every DuckDB version). No `SET gpudb_*`
   config options: the v1.2.0 API struct cannot register them and the API
   floor does not move.
6. A terminal is a client too, so the package carries one: `gpudb` (the
   console script, `python -m gpudb`, `python/gpudb/_shell.py`). It is a thin
   shell over this same wrapper — DuckDB's own tokenizer splits the input,
   `gpudb.connect()` answers each statement, DuckDB's own box renderer prints
   it — and after each statement one line says where it ran, read from
   `last_rewrite()`. It exists because the stock `duckdb` CLI cannot have the
   transparent path: with no statement hook in the stable C API, `LOAD gpudb`
   there gives the explicit `gpu_*` functions only. `python/README.md` has the
   invocation and the dot-commands.

## 7. Backend work (both, in parallel)

**Read this table as the 2026-09-01 plan, not as instructions.** The Metal
column is what was built; the CUDA column was a set of suggestions written
before anything was measured, and one of them (partitioning at upload) is a
layout the design has since dropped — see §4.1. **The authority for the CUDA
port is `docs/CUDA_EXACT_PATH.md`**: it lists the methods, the semantics, the
tests that already run for every compiled backend, and the sweep that sets the
thresholds. Nothing below overrides it.

| Kernel / path | Metal (macOS instance) — built | CUDA (Linux instance) — early suggestions, none measured |
|---|---|---|
| NULL keys as a validity bitmap over rows in input order + identity-injected reduce, all-NULL → NULL (4.1) | bitmap kept at upload, NULL-key group folded from the zero bits; `sum.metal` reduce tuple extended to `(sum, count_v, count_star, min, max)` | sort cache over the valid rows (compact through the bitmap, then `cub::DeviceRadixSort`); transform iterator injects identities. NOT an upload-time partition |
| two-limb sum, HUGEINT/DECIMAL(38,s) output vectors (4.2) | manual carry in the segmented reduce | `reduce_by_key` with an `__int128` accumulator |
| predicate mask, variants (a) masked reduce with empty-group drop and (b) compact-then-reduce; f64 total-order compare (4.6) | new kernels; (b) reuses the v0.6 block compaction | new kernels; (b) could use `DeviceSelect::Flagged` |
| min/max group-by | fused into the per-group tuple: one pass for all aggregates of a query | same, `reduce_by_key` on the tuple |
| `ResidentColumn::prepare()` on the upload stream + completion event (5.5) | command-queue event; the sort cache takes the sorter's output buffers (keys at the key's width, u32 row ids) | stream event; `ensure_*_cache` called from prepare |
| per-set state, refcount, lock-free `update` (5.6) | honours the shared state | owns the PR |

The CPU reference backend implements every one of these first, in plain C++,
and is the oracle the two GPU backends are checked against in unit tests
before parity against native. The CPU backend is an oracle only: on the
CPU-only registry binary the resident path is a single-threaded sort per
call, 108 ms against 16–18 ms native on 6M rows / 1.5M groups, so the
rewriter refuses on it (§6 step 2) and there is no CPU threshold to find.

## 8. Spike

The plan-surgery spike in the previous revision is no longer needed: the
parser-level rewrite was run end to end on 2026-09-01 (§3.2). What remains
to confirm before piece C/D is written, on the same throwaway branch:

1. The serialized tree for every §2 construct and every §2 rejection
   (`WHERE` conjunctions, multi-column keys, `count(*)`, `min`/`max`/`avg`,
   DECIMAL literals, CTEs wrapping the shape, `GROUP BY ALL`, ordinals,
   `FILTER`, `DISTINCT`, `ROLLUP`) and that `json_deserialize_sql`
   reproduces each rewritten form.
2. `gpu_assert_rows` in the cross-join form: that it is evaluated exactly
   once, before any row reaches the client, on a non-empty and on an empty
   resident result, under the streaming fetch path (`fetch_df_chunk`,
   `fetchmany`), and with the optimizer's filter pushdown and join
   reordering on; and its measured cost on a base table with and without
   deleted rows.
3. The wrapper's statement classification, cache and invalidation path with
   multi-statement strings, `EXPLAIN`, prepared statements with parameters,
   transactions, `register()`, temp tables and `ATTACH`.
4. The auto-generated column names and `typeof()` of every output for every
   aggregate/input-type pair in §4.2, against native.

Findings update this document before implementation. Status 2026-09-03:
item 1 done (every construct and rejection serialized and round-tripped;
fields recorded in §2; the `HAVING` literal `300.5` arrives as
`DECIMAL(4,1)` value `3005`, confirming the rescale in §6); item 2 done for
the evaluation-order and cost questions (§5.4) — the C-API scalar itself came
with the registry work; item 3 done for classification (§5.2) and resolution sources
(§5.1), open for the wrapper's cache and transaction handling until the
wrapper exists; item 4 done (§4.2).

## 9. The gate (piece E)

### 9.1 Break-even sweeps → thresholds
BENCHMARK.md gains, per backend, at SF1/SF10/SF50:
- group count: 1, 4, 100, 1K, 10K, 100K, 1M, 15M (all-groups, HAVING,
  top-k forms), with and without a `WHERE` mask at 1%/10%/50%/90%
  selectivity;
- VARCHAR dictionary cost vs distinct count (4.5);
- validity-bitmap and two-limb overheads on NULL-free vs 10%-NULL columns,
  and the two-limb path forced on;
- mask variant (a) vs (b) across the selectivity sweep;
- the `gpu_assert_rows` cross-join cost on a base table, clean and with 10%
  deleted rows, at each SF (SF1 on the M-series: 0.18 / 0.47 ms for the
  count, 0.3–0.5 ms for the whole guard — re-measured 2026-09-18 on DuckDB
  1.4.5 at **0.05 ms**: `EXPLAIN ANALYZE` of the rewritten statement shows
  the guard arm as a `COLUMN_DATA_SCAN` of one row, because an unfiltered
  `count(*)` over a base table is answered from row-group metadata and never
  scans. The 0.18 / 0.47 ms figures stand for the case the optimizer cannot
  do that for);
- wrapper overhead, measured on both machines: a plain `SELECT` (no
  `GROUP BY`) through `duckdb.connect` vs through `gpudb.connect` with
  `transparent=False` vs transparent — rule 1 has to hold for statements
  that are never rewritten; the **first-sighting** row (classification +
  whitelist + one nested round trip, 0.124 ms measured) against the SF10 hit
  case and against the smallest table above the floor; a
  **distinct-literal loop** (the same template with 1,000 different `HAVING`
  constants) which must hit the template cache and pay nothing after the
  first; a **two-connection** row; and the unmatched-tree cost of
  `gpu_rewrite_ast` over the §2 rejection corpus.

The **floor** is derived here: the smallest table size at which native
`GROUP BY` on that backend takes ≥ 50× the measured round trip. Tables
below it are never parsed. Thresholds in the wrapper (row count, group
estimate, selectivity crossover) are set from these tables, per backend,
and the losing side of every sweep stays printed. The group estimate comes
from the resident set itself once it exists (exact); before upload the
wrapper uses the row count only, which is why a miss never rewrites.
Today's row (F) (4 groups, 0.56–0.65× on Metal) stops losing because the
rewrite does not fire there. Numbers quoted in this section are from the
review's measurements and are replaced by BENCHMARK.md rows as they land;
thresholds are measured on both machines and the gate refuses to enable the
transparent path on a device whose margin at the floor is below 1.2×
(laptops, T4) rather than assuming the 4090 and M-series numbers transfer.

**Two modes of a short kernel (measured 2026-09-18).** A 2 ms exact GROUP
BY kernel on the M4 Max runs at 2.0 ms or at 6.5 ms — every stage 3× slower,
`GPUStartTime`→`GPUEndTime` — depending on what the rest of the *process* is
doing: with DuckDB's idle worker threads waking every few milliseconds
(`threads = 16`, the default) the slow mode sets in after native queries and
stays; `SET threads TO 1` restores the fast mode at once; a fresh process is
fast while the slow one idles beside it; 15 Python threads that merely sleep
5 ms in a loop turn the fast mode into the slow one (2.16 → 6.78 ms) and back
(2.14 ms). A bandwidth-bound kernel is unaffected (0.4 ms either way); the
device idling a few seconds has the same effect for a few runs. This is the
SoC's power management, not the extension: it is the same on `main`, with or
without the store, in the embedded CLI without Python. What it means for rule
1: the hot-loop minimums the gate reports for statements under ~10 ms are the
fast mode, and a shape that wins 1.8× there loses (0.85×) in the slow mode.
So the thresholds are not the last word — the process is: the wrapper times
native once per template after its first three rewritten runs (a side cursor,
whatever the statement's size), declines the template when the rewritten
runs are not faster, and re-measures every 60 s — native for a kept template,
the rewritten form for a declined one — so the answer follows the process's
state. The user's own statement is never the experiment. In the gate a row
that measures slower in the slow mode reads `declined after the first run
(threshold)`: no ratio, and no statement ran slower for a user.

**Inner bounds and client-facing bounds (measured 2026-09-19).** A threshold is
a measurement of a particular situation, and the situation every output-size
bound here was measured in is *the client fetches the groups*. Three TPC-H
declines turned out to be that measurement applied to a different situation —
a statement whose groups DuckDB reads out of the table function and consumes
itself — and a fourth, the row floor, was counting the wrong table. §4.23 has
the rule and the sweep; what belongs here is the shape of the argument. A bound
does not move because a query would be faster past it: `--no-thresholds` said
Q13 was worth 10.91×, but `--no-thresholds` is not the shipping plan forced
(for Q18 it picks a path that is 0.03× of native), so each of the three was
re-measured with **one bound overridden and everything else shipping**, which
is the path the code would actually take. Then the rule itself came from a
sweep of its own — the same cells as the plain and join forms, wrapped in four
different consumers — and it was placed where every admitted cell measured at
least 1.29× and every cell below 1.0× stayed declined, not where TPC-H wanted
it. Two cells that measure 1.05× are declined by it; that is the direction a
bound is allowed to be wrong in.

**A faster kernel is not a looser threshold (2026-09-18).** The direct grouped
reduce (§4.1, `docs/RESIDENT_COLUMNS_DESIGN.md` §7) makes a few-group exact
GROUP BY 1.65× to 8.57× faster at SF10, which is the obvious moment to ask
whether `min_groups` and the VARCHAR-key rules were set against a cost that no
longer exists. The sweep says no, and the reason is worth keeping: these bounds
are group counts, so they apply at every scale factor, and the scale factor
they have to hold at is the small one. At SF1 a 7-group aggregate over 6M rows
is 1.5–2.5 ms of native and about 2.5 ms of wrapper round trip; the reduce is
not what it is bound by, and the gate with `--no-thresholds` measures those
shapes at 0.80–0.94× with no WHERE and 0.52–0.55× under a 9% one, direct path
and all (the first 56 rows of that sweep; it was stopped there, the machine
being needed for the gate proper). A bound that admitted them would admit them at 0.5×. So the thresholds
are unchanged and the win lands where the shapes are already admitted — the
SF10 and SF50 end of the same rows.

### 9.2 Three-way parity
`groupby_parity_check.sh` runs every scenario native
(`transparent=False`), transparent, and explicit `gpu_*`, in one process
through the Python wrapper (the CLI has no interception, §3.5), and all
three must agree on **ordered rows, column names and `typeof()` of every
column** — not `EXCEPT`, which misses duplicates, order, names and types.
Every row of §4 is a scenario: NULL keys, NULL payloads, all-NULL groups,
`count(*)` vs `count(v)`, sums past 2^63, DECIMAL(15,2) and DECIMAL(38,4),
`HAVING` thresholds at a finer scale than the payload, packed 2- and
3-column keys at the range boundary, VARCHAR keys under binary and `NOCASE`
collation (the latter must not rewrite), NaN/±inf under each `WHERE`
operator, each `HAVING` operator, ties in top-k, `default_order='DESC'` and
`default_null_order='NULLS FIRST'` set on the connection, and the
fall-through shapes (assert the plan did **not** change and the answer still
matches). Plus the write scenarios, each between two identical queries:
insert / update keeping the count / delete / rollback / appender /
`register()` of a same-named DataFrame / temp table shadowing / CTE
shadowing / `ATTACH` + `USE` / a second connection writing / a write inside
an open transaction with the query before and after `COMMIT`.

### 9.3 `scripts/transparent_gate.sh` (rule 1)
Form groups the script adds on request, each the same grid of keys,
selectivities and joins seen through a different surface: `--exprs` (computed
lanes, §4.10), `--subqueries` (§4.18 lanes), `--ctes` (§4.22), `--inner` (the
same `GROUP BY` consumed inside DuckDB by four different consumers, §4.23) and
`--lane-floor` (a small table whose work is a lane over a large one — what the
row floor should count). `--forms` restricts a run to named forms and
`--no-thresholds` turns every bound off, which is how the tables those bounds
are read off are collected; neither is the shipping configuration.

**`--path` picks the entry point**, and both sides of a cell go through the
same one. The wrapper has two public ones and they do not cost the same: a
lazy relation runs the statement's own guards on side cursors inside the call
(§3.3). Until 2026-09-20 every cell here went through `execute()`, and a gate
that measures one door proves nothing about the other — it passed on the
commit that made every pushed top-k through `sql()`, the path the `gpudb`
shell takes, slower than native (RESEARCH_NOTES.md, 2026-09-20). The default
is now `auto`: `execute()` for every form, plus `sql()` for the top-k forms,
whose guard is a device pass of its own — about one minute on top of the
gate's twelve. `--path both` forces both everywhere, `--path sql` neither.
`scripts/tpch_coverage.py` takes the same flag with `execute|sql` (one row per
query, so `both` would be a second table rather than a wider one).
`wrapper_residency_gate.py` stays on `execute()`: every statement it times is
a *declined* one, where `sql()` adds a relation object and no guard at all.

Every rewritable shape and every §9.1 sweep point, transparent vs native,
same process, warm, min-of-N with N ≥ 5 and the GPU clock printed beside
each row (the 4090's boost clock is bimodal, 1665–2400 MHz, and a 1.0× row
can flip between runs otherwise), both backends. **Any row below 1.0×
fails**, except the first-sighting row, whose bound is the §0 2% and is
printed as such. Runs at SF1 in `local_check.sh` through the Python
wrapper, at SF10/SF50 before every tag on both machines, output pasted into
BENCHMARK.md unedited. The **residency-active** rows are in this table
too: each native shape run through the wrapper with the residency manager
uploading in idle segments (§5.5) versus the same shape with
`residency='manual'`, reported as p99 and max over N ≥ 200 statements
issued at the cadence of an interactive session (gaps of 0–50 ms, so
segments do get scheduled between them), and must be ≥ 1.0× within the
noise band the control rows establish. This is the row that proves the
background work never steals from the user's statements; min-of-N is
printed but never used, because it hides contention entirely (it reported
80 ms inside the 800 ms window in §5.6). These rows are produced by
`scripts/wrapper_residency_gate.py` (manual pass, background pass with the
upload of `lineitem` scheduled by a first sighting, manual pass again for
the noise band; per pass the segment count, per-segment scan time,
interrupt count, time-to-ready and the statements that started inside the
`gpu_upload_finish` call). Metal, SF10, 2026-09-04: Q18-shape native p99
84.2/88.7 ms manual vs 85.3 ms background (1.04×), small scan 12.4/13.7 vs
11.6 (1.18×), point lookup 1.9/2.0 vs 2.0 (1.00×, max 3.4 vs 2.8); the set
was ready 2.5–7 s into each run after 115 segments of 2–14 ms scan; the
313 ms finish call had 12 point lookups start inside it at 0.4–0.5 ms.
CUDA (RTX 4090, SM 1815 MHz), SF10, 2026-09-04, same script and branch:
Q18-shape 213.7/212.5 vs 214.9 ms (0.99×, inside the band), small scan
14.1/14.5 vs 14.4 (1.01×), point lookup 1.9/1.8 vs 1.4 (1.31×); 115
segments of 3.8–9.7 ms scan, 48–56 interrupts; the finish call (211–484 ms:
one `cudaMemcpyAsync` of the held segments plus the sort, on the column's
own stream, no device lock a query needs) had 2–10 statements start inside
it at their baseline latency, and the slowest statement of every run fell
outside it. The Q18 run took 19 s to go ready because 0–50 ms gaps rarely
clear the 20 ms idle bar beside a 200 ms statement — expected: a session
that cannot find idle time waits, it does not intrude.

Reworked 2026-09-19 (RESEARCH_NOTES.md, "The gate whose native shapes had
stopped being native"), because two of its three shapes had stopped being
native — the wrapper rewrote them in the background pass once the set was
ready, so that pass mixed device statements into a native-vs-native
comparison and the verdict followed whenever readiness happened to fall.
Now: the shapes are ones the rewriter declines structurally (`stddev`,
`quantile_cont`, a point lookup), every timed statement's rewrite is counted
and a rewritten shape voids the row (exit 2); each pass is warmed for 1.5 s
and replays the same gap sequence; and the verdict is taken on the pooled
samples of up to three rounds, passing at `p99(background) <= min(p99 A,
p99 B) / thresh`, losing above `max(p99 A, p99 B) / thresh`, and
re-measuring in between — a row fails only on a loss that survived the
re-measurement, and INCONCLUSIVE (exit 3) says the machine never held still
enough to resolve the margin. `--dump` keeps every latency.

Extended 2026-09-20 with the state the §5.5 back-off decides from, because a
row that passes for the wrong reason is worth no more than a row that fails.
The background pass now prints, per round, how many cores its segment scans
were given (and therefore whether the machine read as contended), how many
steps an interrupt cannot stop had to wait for a quiet connection, how long
they waited in total, and how many of them ran at the 20 s deadline; and when
the set is not ready by the end of the pass, how long after the last statement
it became ready. **That last number is the price**: on a machine with 8 of 16
cores busy the gate's own cadence never offers the window, so the set goes
ready shortly after the pass ends instead of in the middle of it, and the
session's wall time grows from ~4.7 s to ~11.7 s. The row is judged exactly as
before — the tolerance, the statistic and the shapes did not move.

**`scripts/budget_gate.py` (2026-09-20)** is the third gate, and the one §5.5
points at: a long eager session over 169 distinct templates under a budget too
small for them. Its assertions are listed under §5.5; what matters here is that
it is a different question from the two above. `transparent_gate.py` asks
whether a rewritten statement is faster and identical; this one asks whether
the engine stays inside the memory it was given while answering the same
statements correctly. It runs in `local_check.sh` (56 s at SF1), and
`--refuse-mb N` makes the Metal backend turn an exact upload down so the
device-refusal paths are exercised on a machine with memory to spare.

One thing `transparent_gate.py` no longer does is run without a budget.
Its `--memory-budget` default was `unlimited`, which meant the one long eager
session anybody runs was the one session with no cap: on a 16 GiB card a full
run climbed to 15.8 GiB and then measured a degraded machine, which is how two
cells came to read as losses that were nothing of the kind. The default is now
the wrapper's own — what ships, and therefore what a gate has to measure — and
`unlimited` stays available for seeing every shape the engine accepts.

### 9.4 Community path
Unchanged C-API template path (`make configure && make release && make
test`) on Linux plus the registry-smoke workflow. The registry's Linux
binary is CPU-only and the rewriter refuses on CPU (§6 step 2), so the
smoke probe asserts the **mechanism**, not a rewrite:
`SELECT gpu_rewrite_ast(json_serialize_sql(...), '{"backend":"CPU",...}')`
returns its input unchanged with reason `backend`, and separately the
explicit upload + `gpu_groupby_*` call returns the native answer. The GPU
node is demonstrated on the release assets (Metal, CUDA), not on the
community binary.

## 10. Not in v0.7, and why

Each of these runs on DuckDB. The statement is answered; it is simply not
answered on the device.

- **Window functions.** The `WINDOW` class is rejected in §2. There is no
  kernel: what one would look like over resident sorted columns is worked out
  in `WINDOW_FUNCTIONS_DESIGN.md`, which is a design note and not an
  implementation.
- **`sum` / `avg` over `DOUBLE` or `FLOAT`.** Not a gap but a decision (§4.7):
  native's own result depends on the order the values are added, so there is no
  single answer for a device to match, and rule 2 forbids guessing at one. This
  is revisited only if a definition of exactness against native ever exists.
- **`median`, `stddev`, quantiles.** No kernel and no decomposition that keeps
  rule 2.
- **`FULL` joins, `SEMI` / `ANTI` join *syntax*, `NATURAL` joins, cross
  products.** §2 rejects them on shape. The `EXISTS` / `IN` *forms* are
  rewritten — §4.18 lowers them to predicate lanes — and the fused semi / anti
  joins remain available as explicit `gpu_*` calls. A derived table as a join
  input is *not* in this list: it is folded in and joined like any other input
  (§4.16). A `USING` clause is rewritten over base tables, and declines over a
  derived table that renamed the join column.
- **Correlated subqueries outside a `WHERE` term** (TPC-H Q2, Q20). The inner
  statement does not bind on its own (§4.14). The decorrelation is expressible;
  the `GROUP BY` it produces is output-bound and the measured bounds decline it,
  which is rule 1 working rather than a missing feature.
- **Prepared-statement parameters, several statements in one call, and
  statements inside an explicit transaction.** §5.2 and §5.4.

`docs/RESEARCH_NOTES.md` ends with the open questions behind several of these,
with the measurements that produced them.
