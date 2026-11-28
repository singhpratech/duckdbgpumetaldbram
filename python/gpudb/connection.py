"""The client wrapper (§3.3): the same call surface as duckdb.connect, with
every statement passing through classification, name resolution, the
template cache and the rewrite before DuckDB sees it."""
from __future__ import annotations

import _thread
import builtins
import functools
import hashlib
import inspect
import json
import math
import os
import re
import secrets
import sys
import threading
import time
import types
import warnings
import weakref
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

import duckdb

from . import _interrupt
from . import (_aggs, _errors, _ast_compat, _classify, _ctes, _exprs, _flatten, _functions, _join, _literals, _resolve,
               _rewrite, _split, _sqlkey, _syntax, _thresholds, _views)
from ._residency import DEVICE_ERROR, MEMORY_ERROR, ResidencyManager
from ._resolve import _one

GPUDB_EXTENSION_ENV = "GPUDB_EXTENSION_PATH"

# Every SQL function this client can put in a rendered statement or call while
# deciding one. The loadable extension must register all of them before the
# transparent path may run at all (`_missing_functions`): the client and the
# extension are installed separately and can be different ages, and a name the
# extension does not have would surface as a failed statement rather than as
# "this is a plain DuckDB connection". Names composed at render time (the
# `_where` / `_having` / `_topk` suffixes in _rewrite.py) are spelled out.
# test_wrapper.py pins this list against a built extension, so it cannot rot.
REQUIRED_FUNCTIONS = (
    "gpu_build_info", "gpu_last_stats", "gpu_residents", "gpu_store_columns",
    "gpu_resident_dictionary", "gpu_resident_dict_component",
    "gpu_upload", "gpu_upload_pair", "gpu_upload_pair_exact", "gpu_upload_rows_exact",
    "gpu_upload_columns", "gpu_upload_begin", "gpu_upload_finish", "gpu_upload_abort",
    "gpu_upload_status", "gpu_prepare_resident", "gpu_invalidate",
    "gpu_drop_column", "gpu_drop_resident", "gpu_note_rows", "gpu_assert_rows",
    "gpu_groupby_sum_resident", "gpu_groupby_sum_resident_having",
    "gpu_groupby_sum_resident_topk",
    "gpu_groupby_count_resident", "gpu_groupby_count_resident_having",
    "gpu_groupby_count_resident_topk",
    "gpu_groupby_exact_resident", "gpu_groupby_exact_resident_having",
    "gpu_groupby_exact_resident_topk", "gpu_groupby_exact_resident_where",
    "gpu_groupby_exact_resident_where_having", "gpu_groupby_exact_resident_where_topk",
    "gpu_groupby_exact_multi", "gpu_agg_exact_global",
    "gpu_join_materialize", "gpu_rewrite_ast",
)

# The community registry builds one extension per DuckDB version and installs
# it under that version's own directory (~/.duckdb/extensions/v<version>/...),
# so an INSTALL only produces a file THIS client can load when it is run from
# the same DuckDB version as the `duckdb` module here. (Checked: from DuckDB
# 1.4.5 the same statement is a 404 while 1.5.5 installs.)
_NO_EXTENSION = ("the gpudb extension is not loaded on this connection — install it with "
                 "`INSTALL gpudb FROM community` run on the same DuckDB version as this "
                 "client's `duckdb` module, or point GPUDB_EXTENSION_PATH at a built one")

# (settings, column type, WHERE term SHAPE: its node with the DECIMAL / DOUBLE
# literals' values dropped) -> what DuckDB's binding of it decides
# (Connection._bind_literal_nodes), kept as data, never as an exception object
_LITERAL_RULES: Dict[str, Any] = {}
# (settings, the SQL of one literal's cast) -> the value DuckDB cast it to
_LITERAL_VALUES: Dict[str, Any] = {}
# (DATE | TIMESTAMP, literal text) -> the lane image DuckDB's cast gives, or
# "error: ..." where DuckDB rejects the text (Connection._check_temporal_literals)
_TEMPORAL_VALUES: Dict[Tuple[str, str], Any] = {}




def _scalar_literal_decline(info: Dict[str, Any]) -> bool:
    """Did gpu_rewrite_ast decline because of a LITERAL (see the reject()
    texts in src/extension/gpu_rewrite.cpp: 'not a constant', 'constant of
    type', 'WHERE equality against a constant the column cannot hold',
    'HAVING threshold ...', 'IN list with no representable value', ...)?"""
    return (info.get("reason") in ("shape", "overflow", "decimal")
            and _errors.literal_decline(str(info.get("detail") or "")))


# ---- the caller's frame (§3.3): Python objects named in FROM ----
# DuckDB resolves a FROM name that is not in the catalog against Python
# objects: the locals, then the globals, of the Python frame that is current
# when its entry point is called — that frame alone (measured on 1.5.6, 2.0.0
# and 2.0.1; `python_scan_all_frames` is off). Through the wrapper that frame
# was the wrapper's own, so `con.sql("SELECT sum(a) FROM rel")` raised where
# DuckDB reads `rel`. The user's statement is therefore handed to DuckDB from
# a frame that looks like the caller's: one code object, evaluated with the
# caller's globals and a view of its locals, named after the caller's file and
# line (DuckDB quotes them in its "not suitable for replacement scans" error).
# The code's one constant is a per-thread holder, so the frame carries no name
# of the wrapper's own; the holder is emptied when the call returns.
# A frame's co_filename is the module path as it was imported (it keeps a
# `tests/../gpudb` spelling of sys.path), so every spelling of the package
# directory is compared, not only the normalised one.
_PKG_DIR = tuple(dict.fromkeys(d + os.sep for d in (os.path.dirname(__file__), os.path.dirname(os.path.abspath(__file__)),
                                                  os.path.dirname(os.path.realpath(__file__)))))
_SHELL_FILES = (os.sep + "_shell.py", os.sep + "__main__.py")
_AS_CALLER = threading.local()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    _AS_CALLER_CODE = compile("(0).f(*(0).a, **(0).k)", "<gpudb>", "eval")
_AS_CALLER_CODE = _AS_CALLER_CODE.replace(co_consts=tuple(
    _AS_CALLER if (type(x) is int and x == 0) else x for x in _AS_CALLER_CODE.co_consts))
_AS_CALLER_CODES: Dict[Tuple[str, int], Any] = {}
# what a statement typed into the gpudb shell sees: no Python name but the
# `__builtins__` every module's globals carry — eval requires the key, and
# DuckDB imports Python modules through it while it binds a statement
_NO_NAMES: Dict[str, Any] = {"__builtins__": builtins}


class _CallerLocals:
    """The caller's locals as DuckDB reads them — read through the frame only
    when DuckDB asks (it does so only for a FROM name the catalog does not
    have), so a statement that needs no Python object costs nothing here, and
    what it finds is what `frame.f_locals` holds at that moment, as natively."""
    __slots__ = ("_frame",)

    def __init__(self, frame):
        self._frame = frame

    def keys(self):
        return self._frame.f_locals.keys()

    def items(self):
        return self._frame.f_locals.items()

    def values(self):
        return self._frame.f_locals.values()

    def __getitem__(self, key):
        return self._frame.f_locals[key]

    def __contains__(self, key):
        return key in self._frame.f_locals

    def get(self, key, default=None):
        return self._frame.f_locals.get(key, default)

    def __iter__(self):
        return iter(self._frame.f_locals)

    def __len__(self):
        return len(self._frame.f_locals)


class _Step:
    """One synthetic frame's constant: what its one line of code calls."""
    __slots__ = ("f", "a", "k", "ev", "c", "g", "l", "r", "e", "exc_info", "lock")


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    _CHAIN_INNER = compile("(0).f(*(0).a, **(0).k)", "<gpudb>", "eval")
    _CHAIN_MID = compile("(0).ev((0).c, (0).g, (0).l)", "<gpudb>", "eval")
    _CHAIN_TOP = compile("try:\n    (0).r = (0).ev((0).c, (0).g, (0).l)\nexcept BaseException:\n"
                         "    (0).e = (0).exc_info()[1]\nfinally:\n    (0).lock.release()\n", "<gpudb>", "exec")


def _with_const(code, step, filename="<gpudb>", lineno=1):
    return code.replace(co_consts=tuple(step if (type(x) is int and x == 0) else x for x in code.co_consts),
                        co_filename=filename, co_firstlineno=max(1, lineno or 1))


def _as_caller_all_frames(frames, fn, a, kw):
    """`python_scan_all_frames` on: DuckDB walks `f_back` from the current
    frame, each frame's locals then its globals, and binds the first match
    (measured on 1.5.6, 2.0.0, 2.0.1). Through the wrapper that walk would pass
    the wrapper's own frames — `query`, `run`, `a`, `kw`, the module's names —
    before it reached the user's outer frames. So the call runs at the end of a
    chain of synthetic frames, one per user frame in the same order, each with
    that frame's globals, a view of its locals and its file and line, started
    on a fresh thread so that nothing lies beyond the outermost of them (whose
    namespace holds only `__builtins__`, as every module's globals do). The
    caller waits; Ctrl-C interrupts the statement as natively."""
    steps, codes, gs, ls = [], [], [], []
    if not frames:
        st = _Step(); st.f, st.a, st.k = fn, a, kw
        steps.append(st); codes.append(_with_const(_CHAIN_INNER, st)); gs.append({"__builtins__": builtins}); ls.append({})
    for i, fr in enumerate(frames):
        st = _Step()
        if i == 0:
            st.f, st.a, st.k = fn, a, kw
            base = _CHAIN_INNER
        else:
            st.ev, st.c, st.g, st.l = eval, codes[-1], gs[-1], ls[-1]
            base = _CHAIN_MID
        g = fr.f_globals
        steps.append(st)
        codes.append(_with_const(base, st, fr.f_code.co_filename, fr.f_lineno))
        gs.append(g if "__builtins__" in g else dict(g))
        ls.append(_CallerLocals(fr))
    frames = None
    lock = _thread.allocate_lock()
    lock.acquire()
    top = _Step()
    top.ev, top.c, top.g, top.l, top.exc_info, top.lock = eval, codes[-1], gs[-1], ls[-1], sys.exc_info, lock
    top.r = top.e = None
    steps.append(top)
    _thread.start_new_thread(exec, (_with_const(_CHAIN_TOP, top), {"__builtins__": builtins}, {}))
    ki = None
    try:
        # in slices: a signal raised as `_thread.interrupt_main()` does wakes no
        # blocked wait, and its handler runs only between two of them
        while not lock.acquire(timeout=0.05):
            pass
    except BaseException as x:
        # Ctrl-C while DuckDB runs on the other thread, where it cannot see the
        # signal: interrupt the statement (again, until it has stopped — it may
        # not have started yet)
        ki = x
        owner = getattr(fn, "__self__", None)
        stop = getattr(owner, "interrupt", None) or getattr(getattr(owner, "_con", None), "interrupt", None)
        while not lock.acquire(timeout=0.02):
            if stop is not None:
                stop()
    finally:
        r, e = top.r, top.e
        for st in steps:                     # no reference cycle through the error's traceback
            for name in _Step.__slots__:
                setattr(st, name, None)
        codes = gs = ls = steps = top = None
    if ki is not None:
        if e is not None and _errors.is_interrupt(e):
            # what DuckDB raises for Ctrl-C during a statement (1.5.6, 2.0.0,
            # 2.0.1); 1.x chains the KeyboardInterrupt
            e = RuntimeError("Query interrupted")
            if not duckdb.__version__.startswith("1."):
                raise e
            e.__context__ = ki
            raise e from ki
        raise ki
    if e is not None:
        raise e
    return r


def _as_caller(fn, *a, _all_frames=False, **kw):
    """`fn(*a, **kw)` — a DuckDB entry point given the user's statement — run
    from a frame DuckDB reads as the caller's: the first frame outside this
    package. A statement that arrives through the gpudb shell has no Python
    caller and sees no Python names. `_all_frames`: the session has
    `python_scan_all_frames` on (_as_caller_all_frames)."""
    f = sys._getframe(1)
    shell = False
    while f is not None and f.f_code.co_filename.startswith(_PKG_DIR):
        if f.f_code.co_filename.endswith(_SHELL_FILES):
            shell = True
        f = f.f_back
    if _all_frames:
        chain = []
        while f is not None and not shell:
            chain.append(f)
            f = f.f_back
        return _as_caller_all_frames(chain, fn, a, kw)
    if f is None or shell:
        g, loc, key = _NO_NAMES, {}, ("<gpudb>", 1)
    else:
        g = f.f_globals
        if "__builtins__" not in g:
            g = dict(g)                      # eval would add the key to the caller's own dict
        loc, key = _CallerLocals(f), (f.f_code.co_filename, f.f_lineno)
    f = None
    code = _AS_CALLER_CODES.get(key)
    if code is None:
        code = _AS_CALLER_CODE.replace(co_filename=key[0], co_firstlineno=max(1, key[1] or 1))
        if len(_AS_CALLER_CODES) >= 512:
            _AS_CALLER_CODES.clear()
        _AS_CALLER_CODES[key] = code
    h = _AS_CALLER
    h.f, h.a, h.k = fn, a, kw
    try:
        return eval(code, g, loc)
    finally:
        h.f = h.a = h.k = None


def _is_interrupt(e: BaseException) -> bool:
    """An interrupt is the user's, never a reason to decline: every handler
    that turns an exception into a decline lets it through."""
    return _errors.is_interrupt(e)

_GROUP_BY_RE = re.compile(r"\bGROUP\s+BY\b", re.IGNORECASE)
# an aggregate without GROUP BY (§4.12). Over a join it was always worth
# parsing; over a SINGLE table it is worth parsing since the global masked
# aggregate exists (one fused pass, no key, no sort cache) — on a build whose
# backend reports that operator, which is what the wider regex is gated on.
_GLOBAL_AGG_JOIN_RE = re.compile(
    r"\b(?:sum|count|min|max|avg)\s*\(.*\bFROM\b.*(?:\bJOIN\b|,)", re.IGNORECASE | re.DOTALL)
_GLOBAL_AGG_RE = re.compile(
    r"\b(?:sum|count|min|max|avg)\s*\(.*\bFROM\b", re.IGNORECASE | re.DOTALL)


_SELECT_DISTINCT_RE = re.compile(r"\bSELECT\s+DISTINCT\b(?!\s+ON\b)", re.IGNORECASE)   # a GROUP BY in disguise (§4.21)


_AGG_WORDS = ("sum", "count", "min", "max", "avg")


def _maybe_aggregate(sql: str, single_global: bool = False, lowered: Optional[str] = None) -> bool:
    """Each pattern tries its alternation at every character (~330 µs over
    12 KB of text with no aggregate in it): it runs only where the lowered text
    holds the words it needs. (What only Unicode case folding would add to a
    match — a dotless ı for the i of `min` — is no aggregate to DuckDB.)"""
    ql = sql.lower() if lowered is None else lowered
    if "group" in ql and _GROUP_BY_RE.search(sql):
        return True
    if "from" in ql and any(w in ql for w in _AGG_WORDS):
        glob = _GLOBAL_AGG_RE if single_global else _GLOBAL_AGG_JOIN_RE
        if glob.search(sql):
            return True
    return "distinct" in ql and bool(_SELECT_DISTINCT_RE.search(sql))
_SELECT_START_RE = re.compile(r"^\s*(SELECT|FROM|VALUES)\b", re.IGNORECASE)
_TABLE_REF_RE = re.compile(r'\bFROM\s+((?:"[^"]+"|[A-Za-z_][A-Za-z0-9_]*)(?:\.(?:"[^"]+"|[A-Za-z_][A-Za-z0-9_]*)){0,2})', re.IGNORECASE)
_MAX_STATEMENT_BYTES = 16 * 1024
STALE_MARKER = "GPUDB_STALE"
_TIES_GUARD_RE = re.compile(r"""(?:\berror|"error")\('""" + _rewrite.TIES_MARKER + r": the first ")
# ... and what a pushed top-k's tie guard says when it stops (_rewrite.ties_qualify):
# the k it was rendered for and the column the ORDER BY named.
_TIES_RE = re.compile(r"GPUDB_TIES: the first (\d+) rows are not ordered uniquely by (.*?)(?:\n|$)")
# A lane name that is a plain column, so `stats()` can be asked about it — a
# computed lane, a packed key or a dictionary lane ('k#...') is not one.
_PLAIN_COL_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9$]*")
# The integer min/max of DuckDB's `stats()` summary. Only a WHOLE-number pair
# is taken: a DECIMAL prints '1.00' there and its stored lane is the unscaled
# integer, which is not what these digits say.
_STATS_RANGE_RE = re.compile(r"\[Min:\s*(-?\d+),\s*Max:\s*(-?\d+)\]")
# measured rule 1 (§9.1): a template is re-measured against native at most this often — one
# side-cursor probe per template per interval, the user's own statement never the experiment
_REMEASURE_S = 60.0
# ... and how many times sql() must see a template before it measures one. The
# same number execute() waits for (three rewritten runs): sql() has no time of
# its own to collect, so it counts sightings instead.
_LAZY_SIGHTINGS = 3
REASONS = ("shape", "not_resident", "threshold", "backend", "double", "nulls", "overflow",
           "decimal", "collation", "too_long", "transaction", "view", "temp", "ambiguous",
           "not_found", "manual", "error", "off", "params", "multi", "memory",
           # 'ties': a pushed top-k found the k-th and (k+1)-th rows — or two
           # rows inside the top k — equal on the value the ORDER BY names, so
           # which rows come back, and in what order, is DuckDB's to choose
           # (_rewrite.ties_qualify). Decided per execution, on the data.
           "ties",
           # 'settings' (§5.11): preserve_identifier_case changes the names
           # DuckDB gives the statement's outputs ('lowercase' with upper-case
           # names, 'uppercase' always), which the rewritten statement cannot follow
           "settings")

# §5.11: the settings a decision depends on are read, in ONE round trip, before
# a statement that is about to run on the device, and compared with the values
# the decision was taken under. Several are database-wide in DuckDB (a plain SET
# on any connection of the database moves them for all), and every one can be
# moved for every connection without a session value of its own by SET GLOBAL,
# so what the wrapper saw its own cursor do proves nothing. Which ones a
# decision reads depends on the decision (`_decision_settings`):
#
#   always                 search_path and the current database — which table a
#                          name is; connection-local, but `con._raw` moves them
#   an ORDER BY or a LIMIT default_order, default_null_order
#   a VARCHAR key, predicate or output       default_collation
#   a '/' (or an avg the   integer_division (on 2.0 the parser turns `/` into
#   wrapper finalises in   `//`), ieee_floating_point_ops and
#   SQL with one)          error_on_division_by_zero (what x / 0 is, or raises);
#                          avg itself follows none of them (measured)
#   every decision         preserve_identifier_case ('uppercase' renames
#                          even lower-case outputs: `sum(v)` -> `sum(V)`)
#   a lane DuckDB computes _LANE_SETTINGS (below)
#
# A name the running DuckDB does not know is dropped once per family; the read
# is qualified (`system.main.`) so a user macro of the same name cannot stand in.
_ORDER_SETTINGS = ("default_order", "default_null_order")
_DIVISION_SETTINGS = ("integer_division", "ieee_floating_point_ops", "error_on_division_by_zero")
# Everything that can change the VALUE of a lane DuckDB computes on the upload
# cursor (a computed lane — in a single-table set or a key join's base set — a
# join result uploaded as one set, a subquery lane), or whether computing it raises:
# list_sort / ordered aggregates / a subquery's ORDER BY follow the default
# orders, comparisons the collation, `/` and `~` integer_division and
# regex_match_operator_semantics (parser-level on 2.0, evaluation-level for
# integer_division on 1.5), x / 0 the division settings, implicit casts
# old_implicit_casting, a scalar subquery with two rows
# scalar_subquery_error_on_multiple_rows, a NULL literal's type
# legacy_disable_null_type, a lambda lambda_syntax (listed by 1.5; 2.0.x
# accepts it unlisted — no lane holds a lambda, so it is carried for safety), the expression's
# depth max_expression_depth. They are part of the lane's IDENTITY (its name
# and the set's tag carry a digest of their values, `_env_token`), and the
# upload of such a set runs under exactly those values (pinned on the upload
# cursor, `SetState.env`), so sets built under different values are different
# sets and cannot be confused. TimeZone / Calendar / disable_timestamptz_casts
# are not among them: no time-zone-aware value may stand in a lane, key or
# predicate (_check_bound declines it, measured), so they cannot move one.
_LANE_SETTINGS = _ORDER_SETTINGS + ("default_collation",) + _DIVISION_SETTINGS + (
    "regex_match_operator_semantics", "old_implicit_casting", "dialect_compatibility_mode",
    "legacy_disable_null_type", "scalar_subquery_error_on_multiple_rows", "order_by_non_integer_literal",
    "lambda_syntax", "max_expression_depth")
# which lane settings a lane's value can follow, by what its bound plan holds (`_lane_env`).
# Only what can move the value is named, since every name is one more value the
# statement reads before it runs (§5.11, 13–15 µs each on 2.0.1):
#   old_implicit_casting      implicit casts to and from VARCHAR only (DuckDB's own
#                             description), so a lane with no string-typed
#                             expression anywhere in its bound plan cannot follow it
#   ieee_floating_point_ops   NaN / inf against errors and NULLs, for any DOUBLE /
#                             FLOAT value; integer_division and
#                             error_on_division_by_zero only for `/`, `//`, `%`
#                             (avg follows none of the three: measured on 1.5.6
#                             and 2.0.1 over DOUBLE with inf / NaN, DECIMAL, BIGINT
#                             and HUGEINT)
#   scalar_subquery_error_on_multiple_rows   a scalar subquery that can return more
#                             than one row: not EXISTS / IN, and not an ungrouped
#                             aggregate, which returns exactly one (_subquery_feats)
#   order_by_non_integer_literal             whether `ORDER BY <non-integer literal>`
#                             binds: only where the lane's text holds an ORDER BY
_LANE_ALWAYS = ("dialect_compatibility_mode", "max_expression_depth")
# §4.6: the settings a WHERE literal's binding by DuckDB (_bind_literals) is read
# under. Toggling every boolean and enumerated setting on 1.5.6, 2.0.0 and 2.0.1
# changed neither the comparison type, nor the casts, nor a literal's cast value
# for any probed term (s2/bindset.py in the integration notes); only
# max_expression_depth changed whether the probe binds at all. The implicit-cast
# settings are still what binding is defined by, so a decision whose literals
# DuckDB bound depends on them, and the binding caches are keyed on their values
# as read on the connection, never on a parent's hint.
_LITERAL_SETTINGS = ("old_implicit_casting", "dialect_compatibility_mode", "max_expression_depth")
_LANE_BY_FEATURE = {"sort": _ORDER_SETTINGS, "string": ("default_collation", "old_implicit_casting"),
                    "division": _DIVISION_SETTINGS, "float": ("ieee_floating_point_ops",),
                    "regex": ("regex_match_operator_semantics",), "null": ("legacy_disable_null_type",),
                    "lambda": ("lambda_syntax",)}
_DIVISION_FUNCTIONS = frozenset(("/", "//", "%", "divide", "fdiv", "fmod", "mod"))
_SETTINGS_READ = _LANE_SETTINGS + ("preserve_identifier_case", "search_path")
_READ_SETTING_NAMES = frozenset(n.lower() for n in _SETTINGS_READ) | {"null_order", "schema"}
# The SETs whose value another connection of the database can see: a plain SET
# of these is database-wide (measured on 1.5.6, 2.0.0, 2.0.1); any GLOBAL
# one is too. Only those move the family's generation (§5.11).
_SHARED_SETTINGS = ("default_collation", "default_order", "default_null_order", "null_order",
                    "old_implicit_casting")
# §5.11, what a SET through a wrapper connection drops. Settings that change no
# answer DuckDB gives, no value a resident set holds and nothing a decision is
# taken on — how many threads and how much memory DuckDB uses, progress bars,
# profiling, logging, when it checkpoints — drop nothing (a measured verdict is
# re-timed, since native's speed can move with them). The settings decisions
# carry (_SETTINGS_READ, their aliases, USE) are checked before every statement
# that runs on the device, and lanes are named after theirs: a SET of one drops
# only the decisions whose values moved, and no resident set. Anything else —
# a variable, a setting not listed here — drops everything, as any statement
# other than a SELECT does.
_INERT_SETTINGS = frozenset((
    "threads", "worker_threads", "external_threads", "async_threads", "pin_threads",
    "memory_limit", "max_memory", "operator_memory_limit", "max_temp_directory_size", "temp_directory",
    "enable_progress_bar", "enable_progress_bar_print", "progress_bar_time",
    "enable_profiling", "profiling_mode", "profiling_output", "profile_output", "profiling_coverage",
    "custom_profiling_settings", "profiling_renderer_settings", "tracked_metrics", "explain_output",
    "enable_logging", "logging_level", "logging_mode", "logging_storage", "logging_sink", "log_query_path",
    "enabled_log_types", "disabled_log_types", "enable_http_logging", "http_logging_output",
    "checkpoint_threshold", "wal_autocheckpoint", "wal_autocheckpoint_entries",
    "allocator_background_threads", "allocator_flush_threshold", "allocator_bulk_deallocation_flush_threshold"))
_INERT_PRAGMAS = frozenset(("enable_progress_bar", "disable_progress_bar", "enable_print_progress_bar",
                            "disable_print_progress_bar", "enable_profiling", "enable_profile", "disable_profiling",
                            "disable_profile", "enable_logging", "disable_logging"))
_SET_RE = re.compile(r'^\s*(?:(?:SET|RESET)\s+(?:(?:GLOBAL|SESSION|LOCAL)\s+)?|PRAGMA\s+)"?([A-Za-z_][A-Za-z0-9_]*)"?'
                     r'\s*(?:=|\bTO\b|;|$)', re.IGNORECASE)
_USE_RE = re.compile(r"^\s*USE\s", re.IGNORECASE)
_PRAGMA_RE = re.compile(r"^\s*PRAGMA\s+([A-Za-z_][A-Za-z0-9_]*)\s*;?\s*$", re.IGNORECASE)
_UPPER_RE = re.compile(r"[A-Z]")
# §5.9: what is attached under a name NOW — a re-ATTACH under the same alias (even of
# the same file) gives the database a new oid (measured on 1.5.6 and 2.0.1)
_DB_IDENTITY_SQL = ("(SELECT database_oid::VARCHAR || '|' || coalesce(path, '') || '|' || type "
                    "FROM system.main.duckdb_databases() WHERE database_name = {})")


def _name_scope(settings) -> tuple:
    """Where an unqualified table name is looked up: the current database and
    the search path with each entry's database spelled out (`''` and `'main'`
    are one scope, measured on 1.5.6 and 2.0.1)."""
    st = settings or {}
    db = str(st.get("database") or "")
    entries = [e.strip().strip('"') for e in str(st.get("search_path") or "").split(",") if e.strip()] or ["main"]
    return db, tuple(e if "." in e else f"{db}.{e}" for e in entries)


def _scope_after(text: str, settings) -> Optional[tuple]:
    """The lookup scope (`_name_scope`) a USE or a SET search_path / schema
    leaves, read from its text; None when the text is not one this follows."""
    st = dict(settings or {})
    if not st:
        return None
    t = (text or "").strip().rstrip(";").strip()
    m = re.match(r'(?i)^USE\s+("?)([^".\s]+)\1(?:\s*\.\s*("?)([^".\s]+)\3)?\s*$', t)
    if m:
        db, sch = m.group(2), m.group(4) or "main"
        return db, (f"{db}.{sch}",)
    m = re.match(r"(?i)^(?:SET|RESET)\s+(?:(?:SESSION|LOCAL|GLOBAL)\s+)?(search_path|schema)\s*(?:(?:=|\bTO\b)\s*'([^']*)')?\s*$", t)
    if not m:
        return None
    st["search_path"] = m.group(2) or ""
    return _name_scope(st)


def _q(s: str) -> str:
    return "'" + str(s).replace("'", "''") + "'"
_DEFAULT_EXPRESSION_DEPTH = 1000
_TEMP_RE = re.compile(r"\btemp(?:orary)?\b", re.IGNORECASE)
_ORDER_RE = re.compile(r"\b(?:ORDER\s+BY|LIMIT)\b", re.IGNORECASE)


# ---- the user's connection is the user's (§3.3, "What runs on the user's connection") ----
#
# A DuckDB connection holds ONE result: the last statement's, which the user
# reads with fetchone / fetchall / df / description / rowcount. Anything the
# wrapper itself executes there replaces it. So nothing is executed there after
# the user's statement (what a statement makes necessary is marked and done at
# the start of the next statement that needs it), and nothing before it that
# could discard a result the user is still reading:
#
#   * `execute()`: the user's own statement replaces the result once DuckDB
#     parses it (measured on 1.5.6, 2.0.0, 2.0.1: a bind error, a parameter
#     error, a conversion error all leave "No open result set"), so the
#     wrapper's queries may run first — after the text is known to parse.
#   * `sql()` (`query`, `from_query`): native leaves the result alone (a SELECT
#     relation is only bound). The wrapper's queries run as RELATIONS on the
#     user's connection (`_QuietConn`), which keep a materialised result and its
#     description; a result DuckDB is still streaming is the one thing they
#     cannot keep: on 2.0 DuckDB refuses (ResourceInUseException, raised here as
#     `_ResultPending`), on 1.5 it drops one nothing was fetched from yet
#     (`Connection._r_fresh`). In both cases the statement goes to DuckDB
#     untouched and DuckDB's own behaviour is what the caller sees.
#
# Statement types whose result DuckDB materialises (measured with a relation
# executed between the statement and its fetch on 1.5.6 and 2.0.1: rows and
# description kept). Every other type — SELECT, EXPLAIN, PRAGMA, EXECUTE, MULTI
# (PIVOT) — streams on at least one of them.
_MATERIALISED_TYPES = frozenset(("INSERT", "UPDATE", "DELETE", "CREATE", "DROP", "ALTER", "SET", "TRANSACTION",
                                 "VACUUM", "COPY", "EXPORT", "ATTACH", "DETACH", "LOAD", "PREPARE", "CALL"))
# what the user reads the connection's result with; a call of any of them means
# the result is no longer one nothing was fetched from (`_r_fresh`)
# the reads that consume the whole result (the others may leave rows)
_READS_TO_END = frozenset(("fetchall", "fetchnumpy", "fetchdf", "df", "fetch_df", "fetch_arrow_table", "arrow", "pl",
                           "torch", "tf", "to_arrow_table"))
# §3.3, DuckDB 1.5 only: a relation executed on a connection silently drops a
# result DuckDB is still streaming there (measured on 1.5.6: every row-returning
# kind but CALL / INSERT / CREATE ...). 2.0 refuses instead
# (ResourceInUseException) and leaves a finished result intact — measured on
# 2.0.0 and 2.0.1 — so the wrapper's quiet queries either run without touching
# the result or raise `_ResultPending`, the exact signal, and nothing is marked.
_MARK_PENDING = int(str(duckdb.__version__).split(".")[0] or 0) < 2
# 1.5: the relations `sql()` handed back, by connection; reading one drops a
# pending result natively, so the connection's mark goes with it
import weakref as _weakref
_REL_CONN: "_weakref.WeakKeyDictionary" = _weakref.WeakKeyDictionary()
# 1.5: those of them that list the prepared statements (`_settle_for_listing`)
_REL_SETTLE: "_weakref.WeakKeyDictionary" = _weakref.WeakKeyDictionary()
_REL_EXECUTES = ("fetchall", "fetchone", "fetchmany", "fetchnumpy", "fetchdf", "df", "to_df", "fetch_df",
                 "fetch_df_chunk", "arrow", "fetch_arrow_table", "to_arrow_table", "fetch_arrow_reader",
                 "record_batch", "fetch_record_batch", "pl", "torch", "tf", "execute", "show", "create",
                 "to_table", "insert_into", "write_csv", "to_csv", "write_parquet", "to_parquet")


class _RelationRead:
    """DuckDB 1.5: the class attribute standing in for a relation method that
    executes the relation. Reading a relation `sql()` handed back drops what the
    connection still had pending (natively), so that connection's mark goes."""
    __slots__ = ("orig",)

    def __init__(self, orig):
        self.orig = orig

    def __get__(self, inst, owner=None):
        bound = self.orig.__get__(inst, owner)
        if inst is None:
            return bound
        try:
            conn = _REL_CONN.get(inst) or _relation_owner(inst)   # derived relations are tagged too
        except TypeError:
            conn = None
        if conn is None:
            return bound

        def run(*a, **kw):
            try:
                if _REL_SETTLE.get(inst) and conn.__dict__.get("_owed_deallocs"):
                    conn._settle_deallocs()     # the read drops what is pending anyway
                return bound(*a, **kw)
            finally:
                conn._r_fresh = False
        return run


def _install_relation_reads() -> None:
    cls = getattr(duckdb, "DuckDBPyRelation", None)
    if cls is None or not _MARK_PENDING or getattr(cls, "_gpudb_reads", False):
        return
    try:
        for name in _REL_EXECUTES:
            orig = cls.__dict__.get(name)
            if orig is not None and hasattr(orig, "__get__") and not isinstance(orig, _RelationRead):
                setattr(cls, name, _RelationRead(orig))
        cls._gpudb_reads = True
    except (AttributeError, TypeError):
        pass


_install_relation_reads()

_RESULT_READS = frozenset(("fetchone", "fetchmany", "fetchall", "fetchnumpy", "fetchdf", "df", "fetch_df",
                           "fetch_df_chunk", "fetch_arrow_table", "arrow", "pl", "torch", "tf",
                           "fetch_record_batch", "fetch_arrow_reader", "to_arrow_reader", "to_arrow_table",
                           "fetch_record_batch_reader"))
# a statement that can turn profiling or query logging on or off: what is profiled
# or logged is what ran, so while either is on the wrapper runs nothing of its own
# on the user's connection (§3.3)
_OBSERVER_RE = re.compile(
    r"(?:^|;)\s*(?P<verb>PRAGMA|SET|RESET)\s+(?:(?:GLOBAL|SESSION|LOCAL)\s+)?"
    r"(?P<name>enable_profil\w*|disable_profil\w*|enable_logging)\b(?P<value>\s*(?:=|\bTO\b)\s*'?\w*)?"
    r"|\b(?P<fn>enable_logging|disable_logging)\s*\(", re.IGNORECASE | re.MULTILINE)
# §5.4: the extension's registry is the process's. [0] moves whenever anything may
# have become resident (a decision reached residency, a set was put back in the
# queue, a statement named a gpu_ function); [1] is [0] as it stood before the last
# `gpu_invalidate('gpudb:v1')` that succeeded. Equal: nothing can be resident, and a
# write has nothing to drop on the device.
_DEVICE = [0, 0]
_QUIET = threading.local()        # .conn: the Connection whose `sql()` is routing on this thread


class _ResultPending(duckdb.InterruptException):
    """A query the wrapper ran as a relation while `sql()` routed met a result
    DuckDB is still streaming on the user's connection. It travels the path an
    interrupt does — every handler lets it through and nothing half-learned is
    kept — and `sql()` hands the statement to DuckDB untouched."""


class _QuietResult:
    """What `execute()` returns for a query run through `_QuietConn`: its rows,
    read to the end when it ran."""
    __slots__ = ("_rows", "description")

    def __init__(self, rows, description):
        self._rows, self.description = list(rows), description

    def fetchall(self):
        rows, self._rows = self._rows, []
        return rows

    def fetchone(self):
        return self._rows.pop(0) if self._rows else None

    def fetchmany(self, size=1):
        rows, self._rows = self._rows[:size], self._rows[size:]
        return rows


class _QuietConn:
    """`Connection._raw` while that connection's `sql()` routes a statement:
    the user's connection, with the wrapper's own queries run as relations, so
    the result the user may still be reading — rows and description — stays
    where it is. Outside that window (a `ViewCatalog` keeps the object it was
    built with) it is the connection itself. It holds its connection WEAKLY:
    a strong reference made every Connection part of a reference cycle, so a
    cursor the user dropped lived on until the cycle collector ran, its DuckDB
    cursor with it — and a transaction or result still open there kept, for
    instance, a CHECKPOINT on the parent failing ("other write transactions
    active") where native had already closed it (measured on 1.5.6)."""
    __slots__ = ("_ref",)

    def __init__(self, owner):
        self._ref = _weakref.ref(owner)

    @property
    def _owner(self):
        owner = self._ref()
        if owner is None:
            raise duckdb.ConnectionException("Connection already closed!")
        return owner

    def execute(self, query, parameters=None, *a, **kw):
        raw = self._owner.__dict__["_raw_conn"]
        if getattr(_QUIET, "conn", None) is not self._owner or a or kw:
            return raw.execute(query, parameters, *a, **kw) if parameters is not None else raw.execute(query, *a, **kw)
        try:
            rel = raw.sql(query, params=parameters) if parameters is not None else raw.sql(query)
            if rel is None:                       # not a query: it ran when it was handed over
                return _QuietResult([], None)
            return _QuietResult(rel.fetchall(), rel.description)
        except duckdb.Error as e:
            if type(e).__name__ == "ResourceInUseException":
                raise _ResultPending(str(e)) from None
            raise

    def __getattr__(self, name):
        return getattr(self._owner.__dict__["_raw_conn"], name)


def _identifier_case(value: Any) -> str:
    """preserve_identifier_case as the names it gives: 'preserve', 'lower',
    'upper', or 'unknown'. Measured on 1.5.6 (a BOOLEAN) and 2.0.0 / 2.0.1 (a
    VARCHAR that keeps the spelling it was SET with: 'LOWERCASE' and 'Uppercase'
    are accepted, true reads back 'preserve_case', false 'lowercase')."""
    if value is True:
        return "preserve"
    if value is False:
        return "lower"
    v = str(value).strip().lower()
    return {"true": "preserve", "preserve_case": "preserve", "false": "lower", "lowercase": "lower",
            "uppercase": "upper"}.get(v, "unknown")


class _SettingsMoved(Exception):
    """Raised inside one statement's decision when the settings in force on
    the connection are no longer the ones its caches were filled under; the
    statement is decided again from scratch (`_route`)."""


def _host_memory_bytes() -> int:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return 0


def parse_memory_budget(value) -> Optional[int]:
    """None -> the default for the backend; 0 / 'unlimited' -> no cap; an int is
    bytes; a string takes a unit: '512MB', '16GB', '1.5 GiB'."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if value < 0:
            raise ValueError("memory_budget must be >= 0")
        return int(value)
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([KMGT]?)I?B?\s*", str(value).upper())
    if str(value).strip().lower() in ("unlimited", "none", "off"):
        return 0
    if not m:
        raise ValueError(f"memory_budget: cannot read {value!r} (examples: 8589934592, '512MB', '16GB', 'unlimited')")
    return int(float(m.group(1)) * 1024 ** " KMGT".index(m.group(2) or " "))


def default_memory_budget(backend: str, device_bytes: int = 0) -> int:
    """§5.5: a quarter of unified memory on Apple silicon (the GPU shares it
    with DuckDB and everything else), half of device memory on a discrete GPU.
    `device_bytes` is what gpu_build_info() reports (Metal: the recommended
    working-set size; CUDA: total device memory once that backend reports it).
    When it is 0, a discrete GPU gets the smaller of a quarter of host memory
    and 8 GiB — conservative on purpose. GPUDB_MEMORY_BUDGET_MB overrides."""
    env = os.environ.get("GPUDB_MEMORY_BUDGET_MB")
    if env:
        try:
            return max(0, int(float(env) * 2 ** 20))
        except ValueError:
            pass
    host = _host_memory_bytes()
    if backend == "CUDA":
        if device_bytes > 0:
            return device_bytes // 2
        return min(host // 4, 8 * 2 ** 30) if host else 8 * 2 ** 30
    # unified memory: a quarter of host memory; never above what Metal recommends keeping resident
    quarter = host // 4 if host else 8 * 2 ** 30
    return min(quarter, device_bytes) if device_bytes > 0 else quarter


# An UPPER bound on a lane's storage width, from the DuckDB type of the column
# it holds (docs/RESIDENT_COLUMNS_DESIGN.md §6: since stage C a lane is stored
# at the narrowest signed width its values fit, which the wrapper cannot know
# before the upload — the type is what bounds it). A computed lane, a DECIMAL
# image and a string hash fill the range and take 8.
_LANE_WIDTH = {"BOOLEAN": 1, "TINYINT": 1, "UTINYINT": 1,
               "SMALLINT": 2, "USMALLINT": 2,
               "INTEGER": 4, "UINTEGER": 4, "DATE": 4}


def lane_width(col_type: str) -> int:
    return _LANE_WIDTH.get((col_type or "").upper(), 8)


def estimate_set_bytes(rows: int, lanes: int, widths=None, key_width: int = 8) -> int:
    """What a resident set costs on the device: the lanes, a validity bit per
    row and lane, the key's sort cache (the sorted key plus a u32 row id per
    row) and one row-sized scratch lane the exact operators keep beside it.
    `widths` is the per-lane upper bound in bytes (see lane_width) and is only
    passed on a backend that stores lanes narrow; without it every lane is
    charged 8. `key_width` 0 = the set has no key (§4.12): no sort cache.
    It must stay an UPPER bound — it is the budget's admission rule."""
    rows, lanes = max(0, int(rows)), max(1, int(lanes))
    if widths:
        lanes = max(lanes, len(widths))
        per = sum(max(1, int(w)) for w in widths)
    else:
        per = 8 * lanes
    cache = (max(1, int(key_width)) + 4) if key_width else 0
    return rows * (per + cache + 8) + (rows * lanes) // 8 + (64 << 10)


def _tag_lanes(tag: str) -> int:
    """Lanes of a set from its identity tag (…:oid:<k>,<v>,<pred>,…[:suffix]); a
    several-column key (a+b+c) is one lane."""
    parts = tag.split(":")
    return parts[6].count(",") + 1 if len(parts) > 6 and parts[6] else 1


@dataclass
class Decision:
    """Cached per (normalised template, identity, settings)."""
    rewritten: bool
    reason: str = ""
    # The measured or estimated quantity the decision turned on, in the words
    # of whoever took it — a threshold's own text ('7 groups < 1000'), the
    # matcher's decline text, the two times a measurement compared. It is what
    # last_rewrite()['detail'] is built from and it is never a second reason:
    # a decision without anything to add leaves it empty.
    why: str = ""
    plan: Optional[_rewrite.Plan] = None
    fqn: str = ""
    tag: str = ""
    upload_sql: str = ""
    form: str = ""
    literals: Tuple[str, ...] = ()     # literal values of the template this was decided on
    scalar_sql: str = ""               # gpu_rewrite_ast's rendering for exactly those literals
    python_sql: str = ""               # the reference renderer's, drawn once, for exactly those literals
    # §4.4: a packed key's components, where each one's zone-map bounds can be
    # read again — (table identity, column, type), None for a computed one —
    # and the epoch of its set (ResidencyManager) they were last read at, so
    # they are read once per invalidation (-2: the decision read them itself)
    pack_src: List[Optional[Tuple[Any, str, str]]] = field(default_factory=list)
    pack_epoch: int = -3
    pack_refused: int = -3               # ... and the epoch at which a refused upload was looked at
    # §4.6: the BIGINT WHERE columns whose zone-map bounds (Plan.term_bounds) a
    # DOUBLE literal may be admitted on — column -> (table identity, column) —
    # read again at the same moments as a packed key's (_packed_bounds_hold)
    bounds_src: Dict[str, Tuple[Any, str]] = field(default_factory=dict)
    output_checked: bool = False       # the first rewritten run's rows_out was compared to the plain-form bound
    join: Optional[Any] = None         # _join.JoinResidency for a statement over a key join (§4.8)
    # computed lanes (§4.10) that embed a literal: the normalised template does
    # not identify the statement, so each literal tuple gets its own decision
    literal_sensitive: bool = False
    write_seq: int = 0                 # the family's write count when decided (a bounds-admitted plan re-takes)
    # expressions over aggregates (§4.11): the rewritten INNER group by is
    # spliced into this outer statement text at the placeholder
    wrap: Optional[Tuple[str, str]] = None
    is_join: bool = False              # the statement's FROM is a join (decides the §4.13 fallback)
    sentinels: List[Any] = field(default_factory=list)   # §4.18: row-count sentinels of tables read by subquery lanes
    set_rows: int = 0                                     # §5.5: rows the resident set will hold (the memory budget's estimate)
    store_key: str = ""                                   # stage B: the table store a single-table set is a view over
    store_lanes: List[str] = field(default_factory=list)  # ... and the lanes it reads there
    store_all: List[tuple] = field(default_factory=list)  # (name, sql, kind) of every lane, for the upload of missing ones
    # §5.5 + docs/RESIDENT_COLUMNS_DESIGN.md §6: an upper bound on each store
    # lane's storage width, from its DuckDB type, and which lane carries the
    # sort cache ("" = none, §4.12). Only used where the backend stores narrow.
    lane_widths: Dict[str, int] = field(default_factory=dict)
    key_lane: str = ""
    base_rows: Dict[str, int] = field(default_factory=dict)   # ... and of each base set of a device join, by tag
    # measured rule 1 (§9.1): this statement's own native time, seen while it
    # was not resident yet, against its first rewritten runs
    native_ms: Optional[float] = None
    rewritten_ms: List[float] = field(default_factory=list)
    # sightings through sql(), which produces no time of its own: the measured
    # rule waits for as many of them as execute() waits for timed runs
    lazy_sightings: int = 0
    timing_checked: bool = False
    measured_declined: bool = False      # sent native by a measurement, not by the thresholds
    # The same measured state, for the `sql()` path ALONE (§9.1). That path pays for
    # guards `execute()` does not — a lazy relation is read after the call has
    # returned, so the statement's own guards have to run on a side cursor
    # inside it — so its rewritten cost is its own and it may decline a
    # template `execute()` keeps. What it does NOT need of its own is a native
    # time: DuckDB answers the same statement either way, so `native_ms` is
    # shared. The other direction is not symmetric and needs no field: a
    # template that loses on `execute()` loses on `sql()` too, since `sql()`
    # costs what `execute()` costs plus the guards, so an eager decline
    # (`measured_declined`) declines both paths.
    lazy_ms: List[float] = field(default_factory=list)
    lazy_declined: bool = False
    lazy_why: str = ""
    lazy_next_check_at: float = 0.0
    lazy_guard_ms: float = 0.0           # what the guards cost the last time this template ran through sql()
    # §4.23: an output-size bound declined it, and the SAME bounds would admit
    # it if its groups were consumed inside DuckDB instead of by the client —
    # so it is worth measuring what the statement around it returns
    inner_relaxable: bool = False
    inner_out: Optional[int] = None      # ... and, once measured, what that statement returns
    next_check_at: float = 0.0           # when the next side-cursor probe may run
    probe_sql: str = ""                  # the rewritten statement, for the probe of a declined template
    variants: Dict[Tuple[str, ...], "Decision"] = field(default_factory=dict)
    # §5.11: the settings this decision depends on, with the values it was taken
    # under — compared before every statement it puts on the device — and, for a
    # decision whose lanes DuckDB computes, the lane settings those lanes are built
    # under (pinned on the upload cursor; their digest is in the lanes' names)
    settings: Dict[str, Any] = field(default_factory=dict)
    env: Optional[Dict[str, Any]] = None
    upper_names: bool = True             # an output name carries upper case (or the names are not known)
    timing_gen: int = 0                  # the family's _timing_gen its measured verdict was taken under
    read_ms: float = 0.0                 # what the settings read cost its last rewritten run (§5.11)


@dataclass
class LastRewrite:
    statement: str = ""
    rewritten: bool = False
    reason: str = ""
    form: str = ""
    tag: str = ""
    sql: str = ""
    fallback: bool = False       # the rewritten statement raised (GPUDB_STALE or any other error), native re-run
    error: str = ""              # ... the error text, when it was not staleness; or, when the
                                 # statement declined for residency, what the set is waiting on
    round_trip_ms: float = 0.0
    engine: str = ""             # 'scalar' (gpu_rewrite_ast) | 'python' (reference renderer)
    # One sentence saying WHY, in the words of whoever decided: which path a
    # rewritten statement took, or which bound declined it and the quantity it
    # was measured or estimated against. `reason` stays the short code a
    # program matches on; `detail` is for a person reading a footer. Empty
    # when there is nothing to add beyond the reason.
    detail: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def _is_device_oom(err: str) -> bool:
    """Did this statement fail because the DEVICE ran out of memory? The
    backends word it their own way ('CUDA exact where mask failed: out of
    memory', 'device allocation failed (Metal)'), so the test is on the words
    they have in common rather than on a code none of them carries."""
    return _errors.device_oom(err)


def _num(x: Optional[str]):
    if x is None:
        return None
    try:
        return int(x)
    except ValueError:
        try:
            return float(x)
        except ValueError:
            return None


def _bound(x: Optional[str]):
    """A zone-map bound as a JSON number for the extension's renderer, or None.
    A temporal column's `infinity` / `-infinity` and a DOUBLE's inf / nan read
    as non-finite floats, which json.dumps writes as `Infinity` / `NaN` — not
    JSON — and the renderer then failed on the whole context, declining the
    statement with reason 'error'. The renderer reads the bounds of an integer
    payload only (the v0.6 overflow test), so None loses nothing."""
    v = _num(x)
    return v if not isinstance(v, float) or math.isfinite(v) else None


def _first_extension_in(d: str) -> Optional[str]:
    """The one `.duckdb_extension` file in `d`, or None. Sorted, so a
    directory that somehow holds two is resolved the same way every time."""
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return None
    for f in names:
        if f.endswith(".duckdb_extension"):
            return os.path.join(d, f)
    return None


def _find_extension(explicit: Optional[str]) -> Optional[str]:
    """Where the extension binary comes from, in order:

    1. the `extension=` argument,
    2. GPUDB_EXTENSION_PATH,
    3. a source checkout's own fresh build (`build-macos` / `build-linux`),
    4. the copy bundled in this package (`gpudb/_ext/`), present only in a
       platform wheel,
    5. nothing — and `connect()` then falls back to `LOAD gpudb`, the copy
       DuckDB itself has installed from the community registry.

    A checkout's build comes before the bundled copy on purpose: someone who
    has just built the extension is testing THAT binary, and an installed
    wheel's `_ext/` would otherwise shadow it silently. The bundled copy comes
    before `LOAD gpudb` because the two are released on different clocks — the
    package is published before the registry serves the matching extension, and
    an older registry build is declined by the catalogue check in
    `_probe_extension` anyway, which would leave a pip-only install with no GPU
    at all."""
    if explicit:
        return explicit
    env = os.environ.get(GPUDB_EXTENSION_ENV)
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", ".."))
    for build in ("build-macos", "build-linux"):
        found = _first_extension_in(os.path.join(root, build, "src", "extension"))
        if found:
            return found
    return _first_extension_in(os.path.join(here, "_ext"))


class Connection:
    """Wraps a duckdb.DuckDBPyConnection. Attributes not defined here are
    delegated to it unchanged (relational API, appenders, fetch helpers)."""

    def __init__(self, raw: duckdb.DuckDBPyConnection, *, transparent: bool = True,
                 residency: str = "background", floor_rows: int = 1_000_000,
                 idle_ms: float = 20.0, log=None, memory_budget=None, read_only: bool = False,
                 _parent: Optional["Connection"] = None):
        self._raw = raw
        self._raw_quiet = _QuietConn(self)
        # §3.3: what the wrapper knows of the user's result and of what observes
        # the connection. `_r_fresh`: the last statement left a result DuckDB may
        # be streaming and nothing has been read from it yet; `_r_streams`: the
        # statement being routed would leave one; `_hold`: why the statement being
        # routed may not run anything of the wrapper's on this connection ('' when
        # it may); `_profiling` / `_logging` (root): turned on through the wrapper.
        self._r_fresh = False
        self._r_streams = True
        self._hold = ""
        self._profiling = False
        self._logging = False
        # bookkeeping a statement made necessary, done at the start of the next
        # statement that needs it rather than after this one (§3.3): the settings
        # in force, the files watched for foreign writes (root), the plans to
        # DEALLOCATE (the next PREPARE does)
        self._settings_dirty = False
        self._files_dirty = False
        self._owed_deallocs: List[str] = []
        # (root) moved whenever any member learns something a write would have to
        # drop: a decision, a catalog read (`_learn`); `_learned_at` is its value
        # when this family last dropped everything (§3.3: a DML loop pays nothing
        # for an invalidation that would find nothing to drop)
        self._learn_seq = 0
        self._learned_at = -1
        self._transparent = transparent
        self._residency_mode = residency
        self._floor_rows = floor_rows
        self._log = log or (lambda m: None)
        self._tx_open = False
        self._last = LastRewrite()
        self._cache: Dict[Tuple[str, str], Decision] = {}
        # §4.24: rendered statements whose pushed top-k was found NOT to tie,
        # against the resident data as it stands. Kept on the family's root so
        # a write through any cursor drops every member's verdict at once.
        self._ties_ok: Dict[str, bool] = {}
        self._lazy = False               # this call is sql()'s, not execute()'s
        self._guard_ms = 0.0             # ... and what its side-cursor guards cost it
        self._unique_cache: Dict[Tuple[int, str], bool] = {}     # (table oid, column) -> unique among non-NULLs
        self._nested_cache: Dict[Tuple[str, str], Any] = {}      # exact statement text -> nested plan | False
        self._flat_cache: Dict[str, str] = {}                    # statement text -> the same with SPJ derived tables folded in
        self._flat_views: Dict[str, Dict[str, str]] = {}         # statement text -> {view: definition} it was built on (§4.20)
        self._split_cache: Dict[str, Any] = {}                   # statement text -> DuckDB's split of it (§5.2)
        self._plans: Dict[str, str] = {}                         # rendered statement -> the name it is PREPAREd under
        self._plan_seen: Dict[str, bool] = {}                    # rendered statements seen once (see _planned)
        self._plan_seq = 0
        self._plan_mu = threading.Lock()
        self._resnap_after = False                                # take a new file snapshot after this statement (our own write)
        self._read_only = False
        self._watch_files: List[str] = []
        self._write_snapshot: tuple = ()
        self._last_tags: List[str] = []
        self._last_inner_note = ""        # §4.23: the inner-statement rule that admitted the last nested rewrite
        self._inner_admit = ""
        self._function_stability: Optional[Dict[str, bool]] = None   # name -> may stand in a lane (see _function_ok)
        # name -> {parameter types: stabilities} for every scalar name with an overload
        # that is not CONSISTENT: the bound overload decides (see _check_bound)
        self._mixed_overloads: Dict[str, Dict[Tuple[str, ...], set]] = {}
        # (table fqn, expression sql) -> DuckDB type, or the Decline its bound plan raised
        self._expr_types: Dict[Tuple[str, str], object] = {}
        # ... and what its bound plan holds that a lane setting can move (§5.11)
        self._expr_feats: Dict[Tuple[str, str], set] = {}
        self._decision_lane_names: set = set()
        self._decision_dbs: set = set()          # attached databases the decision reads (§5.9)
        self._select_template: Optional[dict] = None
        # §5.11: the settings in force as last read (None until this connection
        # first needs them: a cursor costs nothing to make), the names this
        # DuckDB knows, the family's settings generation (moved on the root by a
        # SET another connection can see), what this statement has read, and
        # what reading it cost
        self._settings: Optional[Dict[str, Any]] = None
        self._settings_key = ""
        self._settings_names: Tuple[str, ...] = ()
        self._settings_sqls: Dict[Tuple[str, ...], str] = {}
        self._settings_gen = 0
        self._settings_seen = 0
        # §5.11: the family's catalog generation, moved by every statement that can
        # change what a name means (DDL, ATTACH, LOAD, a transaction's end,
        # register / create_function, a foreign write to the file): a connection
        # that sees it moved forgets what it decided and read from the catalog
        self._catalog_gen = 0
        self._catalog_seen = 0
        self._udf_names: set = set()     # (root) names registered through create_function
        # (root) the family's decisions, by template: a fresh cursor adopts one
        # where the settings it depends on read the same on the cursor, measured
        # verdict and all, instead of deciding (and measuring) it again (§5.11)
        self._shared: Dict[Tuple[str, str], "Decision"] = {}
        self._shared_flat: Dict[str, Tuple[str, Optional[Dict[str, str]]]] = {}   # (root) text -> (folded, views)
        # this connection made a TEMP object (or registered one): what its names
        # mean is its own, so it neither adopts nor publishes decisions
        self._private = False
        self._catalog_after = False
        self._timing_gen = 0             # (root) moved by a SET of threads / memory: verdicts are re-timed
        self._stmt_vals: Dict[str, Any] = {}
        self._settings_ms = 0.0
        self._last_plannable = False
        self._bump_after = False
        self._backend = ""
        self._backend_note = ""          # why there is no backend, when there is none
        self._has_rewrite_scalar = False
        self._has_avg_decimal = False
        self._refresh_after = False
        self._big_tables: Optional[set] = None    # names of tables above the floor (§0)
        self._speedups: List[float] = []          # §5.5: measured native/rewritten ratios, newest last
        self._parent = _parent
        if _parent is None:
            self._manager = ResidencyManager(lambda: self._raw.cursor(), mode=residency,
                                             idle_ms=idle_ms, log=self._log)
            self._settings_names = self._known_settings()
            self._refresh_settings()
            self._probe_extension()
            self._read_only = bool(read_only)
            try:
                self._primary_db = str(_one(self._raw.execute("SELECT current_database()"))[0])
            except Exception:
                _interrupt.raise_if_interrupt()
                self._primary_db = ""
            self._watch_files = self._watched_files()
            self._write_snapshot = self._snapshot_files()
            budget = parse_memory_budget(memory_budget)
            if budget is None:
                budget = default_memory_budget(self._backend, getattr(self, "_device_bytes", 0))
            self._manager.memory_budget = budget or None       # 0 = no cap
        else:
            self._manager = _parent._manager
            # A cursor is a connection of its own: a setting the parent set for
            # its session only is not the cursor's, so nothing is copied — the
            # cursor reads its own settings when a statement first needs them.
            self._settings_names = _parent._settings_names
            self._settings_sqls = _parent._settings_sqls
            self._settings_seen = self._root()._settings_gen
            self._catalog_seen = self._root()._catalog_gen
            # what costs a fresh cursor a catalog read before its first statement
            # and depends on nothing a connection holds of its own: which tables
            # are above the floor (a filter — a name too many costs a parse, one too
            # few the device), and DuckDB's split of a text
            if _parent._catalog_seen == _parent._root()._catalog_gen and _parent._big_tables is not None:
                self._big_tables = _parent._big_tables
                self._big_tables_rx = getattr(_parent, "_big_tables_rx", None)
            self._split_cache = _parent._split_cache
            # What the extension can do is the database's, not the connection's: a
            # cursor has every capability its parent probed (without them a cursor
            # declined every WHERE, min / max / avg, computed lane and join as
            # "needs the exact path")
            for name in self._CAPABILITIES:
                if hasattr(_parent, name):
                    setattr(self, name, getattr(_parent, name))

    @property
    def _raw(self):
        """The user's DuckDB connection — through `_QuietConn` while this
        connection's `sql()` routes a statement on this thread (§3.3)."""
        if getattr(_QUIET, "conn", None) is self:
            return self.__dict__["_raw_quiet"]
        return self.__dict__["_raw_conn"]

    @_raw.setter
    def _raw(self, value) -> None:
        self.__dict__["_raw_conn"] = value

    def _side(self, sql: str, params=None) -> List[tuple]:
        """One query of the wrapper's on a cursor of its own: for what reads or
        changes only the extension's registry, which is the process's, so it
        needs nothing of the user's session and must leave the user's result,
        profiling and transaction alone (§3.3)."""
        cur = self.__dict__["_raw_conn"].cursor()
        try:
            return (cur.execute(sql, params) if params is not None else cur.execute(sql)).fetchall()
        finally:
            cur.close()

    def _device_invalidate(self, prefix: str = "gpudb:v1") -> None:
        """`gpu_invalidate(prefix)` on a side cursor, before the statement that
        makes it necessary runs (§5.4: a relation `sql()` built earlier reads the
        set by name, and only the extension dropping it stops it answering). For
        the whole prefix it is skipped when nothing can be resident in the
        process (`_DEVICE`), which is what keeps a DML loop at native's cost."""
        whole = prefix == "gpudb:v1"
        seen = _DEVICE[0]
        if whole and seen == _DEVICE[1]:
            return
        try:
            self._side("SELECT gpu_invalidate(?)", [prefix])
        except Exception:
            _interrupt.raise_if_interrupt()
            return
        if whole:
            _DEVICE[1] = seen

    # ---- settings ----
    @property
    def transparent(self) -> bool:
        return self._transparent

    @transparent.setter
    def transparent(self, v: bool) -> None:
        self._transparent = bool(v)

    @property
    def residency(self) -> str:
        return self._residency_mode

    @property
    def extension_note(self) -> str:
        """Empty while the loaded extension can serve this client. Otherwise
        one sentence saying why it cannot — it is not loaded, or it is older
        than the client and lacks functions the client calls — which is also
        what `last_rewrite()['detail']` says for every statement."""
        return getattr(self, "_backend_note", "")

    def last_rewrite(self) -> Dict[str, Any]:
        return self._last.as_dict()

    def memory(self) -> Dict[str, Any]:
        """The memory budget (§5.5) and, per resident set, the size the wrapper
        expected, the size the extension reports, and what the set is worth:
        `value`, the milliseconds it saves per second of wall time, and
        `density`, the same per GiB it holds — the quantity admission and
        eviction compare.

        `bytes` is what is PHYSICALLY resident: every store column counted
        once plus every set that holds columns of its own. It is the number
        the budget is compared with, and it is not the sum of the per-set
        `bytes` below — a store-backed set is a view over shared columns and
        reports what its lanes cost, so summing those counts a shared column
        once per set that reads it (measured: 4.5x). None when the extension
        could not be asked.

        `device_allocated` is what the DRIVER says this process holds, when a
        backend can say (gpu_build_info's `device_allocated=`). It is larger
        than `bytes` by whatever the backend's own machinery and an
        in-progress operator's working memory cost, and that difference is
        exactly what the budget does not account for."""
        out = self._manager.memory()
        try:
            # read on a side cursor: this is the extension's registry, and the
            # user's connection may hold a result still being read (§3.3)
            out["bytes"] = self._manager.physical_bytes(lambda q: self._side(q))
        except Exception:
            _interrupt.raise_if_interrupt()
            out["bytes"] = None
        out["device_allocated"] = self._device_allocated()
        return out

    def _device_allocated(self) -> Optional[int]:
        """What the driver says this process holds on the device, or None
        where no backend installed a reporter (src/include/backend_notes.hpp).
        An absent answer is an answer: it is not 0."""
        try:
            info = (self._side("SELECT gpu_build_info()") or [("",)])[0][0] or ""
        except Exception:
            _interrupt.raise_if_interrupt()
            return None
        for f in info.split():
            if f.startswith("device_allocated="):
                return _num(f.split("=", 1)[1])
        return None

    def residents(self) -> Dict[str, str]:
        return self._manager.snapshot()

    def store_columns(self) -> List[Dict[str, Any]]:
        """One entry per resident table column (stage B): the table it belongs
        to, its name and dtype, the rows it holds and the bytes per row it is
        stored at (`width`, None where the backend leaves no note), the backend
        memory it costs, and whether it is on the device at all (`on_gpu`, None
        where no backend could say — an absent answer, not "on the host").
        Read on a side cursor, so `last_rewrite()` still describes the user's
        last statement; an empty list on a build with no extension loaded.

        These bytes are the PHYSICAL ones: a column is here once however many
        resident sets read it, so this is what may be summed for what the
        device holds (`memory()['bytes']` is that sum)."""
        try:
            cur = self._raw.cursor()
            try:
                rows = cur.execute(
                    'SELECT "table", "column", dtype, rows, width, bytes, prepared, on_gpu '
                    "FROM gpu_store_columns() ORDER BY \"table\", \"column\"").fetchall()
            finally:
                cur.close()
        except Exception:
            _interrupt.raise_if_interrupt()
            return self._store_columns_without_placement()
        names = ("table", "column", "dtype", "rows", "width", "bytes", "prepared", "on_gpu")
        return [dict(zip(names, r)) for r in rows]

    def _store_columns_without_placement(self) -> List[Dict[str, Any]]:
        """The same, for an extension built before `on_gpu` existed: the
        column is reported absent rather than the call failing."""
        try:
            cur = self._raw.cursor()
            try:
                rows = cur.execute(
                    'SELECT "table", "column", dtype, rows, width, bytes, prepared '
                    "FROM gpu_store_columns() ORDER BY \"table\", \"column\"").fetchall()
            finally:
                cur.close()
        except Exception:
            _interrupt.raise_if_interrupt()
            return []
        names = ("table", "column", "dtype", "rows", "width", "bytes", "prepared")
        return [dict(zip(names, r), on_gpu=None) for r in rows]

    # ---- settings in force (§5.11) ----
    def _known_settings(self) -> Tuple[str, ...]:
        """The names of _SETTINGS_READ this DuckDB knows. Probed by reading:
        DuckDB 2.0.x accepts settings its duckdb_settings() does not list
        (error_on_division_by_zero, regex_match_operator_semantics,
        old_implicit_casting)."""
        names = []
        for n in _SETTINGS_READ:
            try:
                self._raw.execute(f"SELECT system.main.current_setting('{n}')").fetchall()
                names.append(n)
            except duckdb.Error:
                _interrupt.raise_if_interrupt()
                pass
        return tuple(names)

    def _read(self, names) -> Dict[str, Any]:
        """The values of `names` ('database' is the current database) in force
        on this connection now, in one round trip for whatever this statement
        has not read yet; what it costs is charged to the statement."""
        want = tuple(n for n in names if n not in self._stmt_vals)
        if want:
            sql = self._settings_sqls.get(want)
            if sql is None:
                sql = "SELECT " + ", ".join(
                    "system.main.current_database()" if n == "database"
                    else _DB_IDENTITY_SQL.format(_q(n[3:])) if n.startswith("db:")
                    else f"system.main.current_setting('{n}')" for n in want)
                self._settings_sqls[want] = sql
            t0 = time.perf_counter()
            row = _one(self._raw.execute(sql))
            self._settings_ms += (time.perf_counter() - t0) * 1000.0
            for n, v in zip(want, row):
                self._stmt_vals[n] = "" if v is None else v
        return {n: self._stmt_vals[n] for n in names}

    def _refresh_settings(self) -> bool:
        """Read every setting this client depends on. True when something
        moved since the last read (then the plans go: a prepared plan keeps
        what was bound under the old values)."""
        s = self._read(self._settings_names + ("database",))
        moved = s != self._settings
        self._settings = s
        self._settings_key = "|".join(str(v) for v in s.values())
        if moved:
            self._drop_plans()
            self._drop_parses()
        return moved

    def _drop_parses(self) -> None:
        """The parses kept per exact text (the cache key, the last tree) are
        DuckDB's parse under the settings as they were: on 2.0 `integer_division`
        turns `/` into `//` and `preserve_identifier_case` the names' case in
        json_serialize_sql (measured on 2.0.1; 1.5.6 parses the same)."""
        self.__dict__.pop("_ser_memo", None)
        self.__dict__.get("_key_cache", {}).clear()

    def _ensure_settings(self) -> None:
        root = self._root()
        if self._settings is None and self._parent is not None and self._parent._settings is not None \
                and not self._settings_dirty:
            # a new cursor starts from its parent's values as a HINT: nothing is
            # decided on them unchecked (`_decide_now` reads what each decision
            # depends on, `_check_settings` before every statement on the device)
            self._settings = dict(self._parent._settings)
            self._settings_key = self._parent._settings_key
            self._settings_seen = root._settings_gen
            return
        # `_settings_dirty`: a SET (or a write through a relation) ran on this
        # connection since the last read. It is read here, at the start of the
        # statement that needs it, never after the statement that made it
        # necessary (§3.3); the mark stays if the read is interrupted.
        if self._settings is None or self._settings_seen != root._settings_gen or self._settings_dirty:
            self._settings_seen = self._root()._settings_gen
            if self._refresh_settings():
                self._prune_decisions()
            self._settings_dirty = False

    def _root(self) -> "Connection":
        c = self
        while c._parent is not None:
            c = c._parent
        return c

    def _bump_generation(self) -> None:
        root = self._root()
        root._settings_gen += 1
        self._settings_seen = root._settings_gen

    @staticmethod
    def _family_visible(text: str) -> bool:
        """Can this SET / PRAGMA / LOAD move a setting another connection of the
        database reads? A GLOBAL one, a LOAD, or a plain SET / RESET / PRAGMA of a
        database-wide setting; a SET SESSION, a USE, a search_path or a variable
        cannot. A miss here costs speed only: every statement that runs on the
        device reads the settings its decision depends on anyway."""
        t = (text or "").lower()
        if re.search(r"\bglobal\b", t) or t.lstrip().startswith("load"):
            return True
        if re.search(r"\bsession\b", t):
            return False
        return any(re.search(r"\b" + n + r"\b", t) for n in _SHARED_SETTINGS)

    @staticmethod
    def _set_kind(s) -> Optional[str]:
        """What a SET / RESET / USE / PRAGMA statement can change (§5.11):
        'inert' — no answer, no resident value and no decision (threads, memory,
        progress, profiling, logging: `_INERT_SETTINGS`); 'read' — one of the
        settings decisions carry and check before every statement they put on the
        device, or a USE; 'zone' — TimeZone / Calendar, which no lane may depend on
        (a time-zone-aware value declines) but a decision's DuckDB-evaluated part
        can; None — anything else (a variable, an unlisted setting, a PRAGMA that
        is a statement), which drops everything as any other statement does."""
        text = s.query or ""
        if s.type == "PRAGMA":
            m = _PRAGMA_RE.match(text)
            return "inert" if m and m.group(1).lower() in _INERT_PRAGMAS else None
        if _USE_RE.match(text):
            return "read"
        m = _SET_RE.match(text)
        if not m:
            return None
        name = m.group(1).lower()
        if name in _INERT_SETTINGS:
            return "inert"
        if name in _READ_SETTING_NAMES:
            return "read"
        if name in ("timezone", "calendar"):
            return "zone"
        return None

    def _on_set(self, kind: str, text: str) -> None:
        if kind == "inert":
            # native's speed may move with threads / memory: every measured verdict
            # of the family is re-measured at its next execution (§9.1), and
            # nothing else is dropped
            self._root()._timing_gen += 1
            return
        if kind == "zone":
            # no resident value depends on the zone; what this connection decided
            # and prepared goes, and a GLOBAL one reaches every sibling's
            self._drop_local_caches()
            if re.search(r"\bglobal\b", text, re.IGNORECASE):
                self._bump_catalog()
            return
        # 'read': re-read when it has RUN, drop what the new values change; a SET
        # other connections see moves the family's generation (each sibling
        # re-reads before its next decision)
        m = _SET_RE.match(text or "")
        if _USE_RE.match(text or "") or (m and m.group(1).lower() in ("search_path", "schema")):
            # what an unqualified name binds to on this connection: a relation built
            # here earlier re-binds when read (measured: a native relation follows a
            # USE or a search_path to another database's table of the same name), so
            # if the scope MOVES the sets go and its guard trips rather than answer
            # from the old table. Judged from the statement's text against the
            # values last read, before it runs (nothing runs after it, §3.3); a text
            # this reading does not follow counts as a move.
            now = {}
            if not self._hold:
                # before the statement runs; never beside a result the user may
                # still be reading (`_hold`, §3.3): then the scope counts as moved
                try:
                    now = self._read(("search_path", "database"))
                except _ResultPending:
                    now = {}
                except Exception:
                    _interrupt.raise_if_interrupt()
                    now = {}
            if not now or _scope_after(text, now) != _name_scope(now):
                self._drop_sets_named({"*"})
        self._refresh_after = True
        self._bump_after = self._bump_after or self._family_visible(text)

    def _prune_decisions(self) -> None:
        """The settings in force moved: what was decided under values that are
        no longer in force goes — and nothing else. A decision whose own
        settings still read the same keeps its measured verdict (§9.1). The
        caches keyed on the whole settings row (nested statements, folds,
        bound expression types) are rebuilt."""
        cur = self._settings or {}
        def stale(d) -> bool:
            # a decline that was not measured (a shape that did not bind, a
            # collation, an identifier case) may not hold under the new values: it
            # is decided again at its next sighting, which costs one parse
            return any(cur.get(n, object()) != v for n, v in d.settings.items()) or \
                (not d.rewritten and not d.measured_declined)
        gone = [k for k, d in self._cache.items()
                if stale(d) or any(stale(v) for v in d.variants.values())]
        packed = self._packed_of(self._cache[k] for k in gone)
        for k in gone:
            del self._cache[k]
        self.__dict__.get("_route_failures", {}).clear()
        self._release_sets(packed)
        self._nested_cache.clear()
        self._flat_cache.clear()
        self._flat_views.clear()
        self._expr_types.clear()
        self._expr_feats.clear()
        self._drop_plans()
        (self._root())._ties_ok.clear()

    def _env_token(self, names=_LANE_SETTINGS) -> str:
        """A digest of the lane settings in force (§5.11): part of the name of
        every lane DuckDB computes and of the tag of a join result uploaded as one
        set, so a lane built under other values is another lane."""
        s = self._settings or {}
        text = "|".join(f"{n}={s[n]!r}" for n in names if n in s)
        return "e" + hashlib.sha1(text.encode()).hexdigest()[:10]

    def _lane_env(self, src: str, sql: str) -> str:
        """The digest a computed lane over `sql` (from `src`) carries: the lane
        settings its value can follow, judged on its bound plan (`_check_bound`):
        `old_implicit_casting`, `dialect_compatibility_mode` and
        `max_expression_depth` always; the default orders where something in it
        sorts (`list_sort`, the grade_up and reverse-sort forms, a
        `list_aggregate`); the collation where any value in it is a string; the
        division settings where it divides or takes a remainder; the regex
        semantics where it matches one; the NULL type where it holds a NULL
        literal; the lambda syntax where it holds a lambda; every one of them
        where it holds a subquery. A database-wide `SET default_order` therefore
        renames — and rebuilds — no lane that does not sort, and the statement
        reads only these values before it runs. The names are collected for the
        decision being taken (`_decision_lane_names`)."""
        names = self._lane_names(self._expr_feats.get((src, sql)), sql)
        self._decision_lane_names |= names
        return self._env_token(tuple(n for n in _LANE_SETTINGS if n in names))

    @staticmethod
    def _lane_names(feats: Optional[set], text: str) -> set:
        if feats is None:
            return set(_LANE_SETTINGS)          # not judged: every one
        names = set(_LANE_ALWAYS)
        for f in feats:
            names.update(_LANE_BY_FEATURE.get(f, ()))
        # a subquery (planned as a join, so its text says it) is a value or an
        # error by scalar_subquery_error_on_multiple_rows when it is a scalar one
        # that can return two rows (_subquery_feats); what it computes is in the
        # plan walked above, so its features are already counted
        if "subquery" in feats or re.search(r"\bselect\b", text, re.IGNORECASE):
            if "subqueries_judged" not in feats or "multi_row_subquery" in feats:
                names.add("scalar_subquery_error_on_multiple_rows")
        # whether `ORDER BY 'x'` binds: only a text with an ORDER BY can hold one
        if re.search(r"\border\s+by\b", text, re.IGNORECASE):
            names.add("order_by_non_integer_literal")
        return names

    @staticmethod
    def _tag_computes(tag: str) -> bool:
        """Does the set named `tag` hold a lane DuckDB computes: a computed lane
        (`x_...`, a subquery lane among them) in its column list, or a join
        result uploaded as one set (`:joinu-`)?"""
        if ":joinu-" in (tag or ""):
            return True
        lanes = tag.split(":")[6] if tag.count(":") >= 6 else ""
        return any(p.startswith("x_") for p in re.split(r"[,#]", lanes))

    @classmethod
    def _computes_lanes(cls, tag: str, kw: Dict[str, Any]) -> bool:
        return cls._tag_computes(tag) or any(str(l).startswith("x_") for l in (kw.get("store_lanes") or []))

    @classmethod
    def _lane_sensitive(cls, d: "Decision") -> bool:
        """Does the decision read a lane whose values DuckDB computes — a
        computed lane (`x_...`) in its own set or a join's base set, a join
        result uploaded as one set, a subquery lane (which comes with a
        sentinel)? A plain column lane is a cast of the column and is the same
        under every setting, and a key join over plain base sets is
        materialised inside the extension from them: no setting reaches
        either."""
        if d.sentinels or cls._tag_computes(d.tag):
            return True
        if d.join is not None and any(b.sentinel or cls._tag_computes(b.tag) or
                                      any(str(l[0]).startswith("x_") for l in (b.store_lanes or []))
                                      for b in d.join.base):
            return True
        return any(str(l[0]).startswith("x_") for l in (d.store_all or []))

    def _decision_settings(self, d: "Decision", sql: str) -> None:
        """Record, on a decision just taken, the settings it depends on and the
        values it was taken under (the table atop this module), and the lane
        environment its uploads must run under."""
        names = {"search_path", "database"}
        sensitive = self._lane_sensitive(d)
        plan = d.plan
        text = sql + (d.scalar_sql or "") + (d.python_sql or "")
        if sensitive:
            # the lane settings the decision's lanes can follow (`_lane_env`); a
            # join result uploaded as one set, or a lane not judged here, all of them
            lane = set(self._decision_lane_names) or set(_LANE_SETTINGS)
            names.update(lane)
            d.env = {n: self._settings[n] for n in _LANE_SETTINGS if n in lane and n in self._settings}
        if _ORDER_RE.search(text):
            names.update(_ORDER_SETTINGS)
        strings = plan is None or plan.dict_key or \
            any(t in _rewrite._STRING_TYPES for t in (plan.pred_types or {}).values()) or \
            any("CHAR" in str(o.native_type).upper() or "STRING" in str(o.native_type).upper()
                for o in (plan.outputs or []))
        if strings:
            names.add("default_collation")
        # a '/' anywhere (the user's text or a rendering); an avg only where the
        # wrapper finalises a DECIMAL avg in SQL with a '/' of its own (without
        # gpu_avg_decimal) — avg itself follows none of them (_LANE_ALWAYS note)
        if "/" in text or (re.search(r"\bavg\s*\(", text, re.IGNORECASE)
                           and (plan is None or not getattr(plan, "native_avg_decimal", False))):
            names.update(_DIVISION_SETTINGS)
        # every answer's names can depend on preserve_identifier_case: 'uppercase'
        # (DuckDB 2.0) folds lower-case aliases and arguments too, so it is read
        # for every decision, not only for one with upper-case names
        names.add("preserve_identifier_case")
        if plan is not None and plan.literals_bound:
            # §4.6: DuckDB bound a WHERE literal of this decision (its comparison type,
            # its cast), under these settings
            names.update(_LITERAL_SETTINGS)
        # ... and max_expression_depth: whether the user's statement binds at all
        # (1.5.6 refuses `SELECT k, sum(v) … GROUP BY k` under 8, measured; the
        # rewritten statement would still answer)
        names.add("max_expression_depth")
        d.upper_names = plan is None or any(_UPPER_RE.search(o.name or "") for o in (plan.outputs or []))
        d.settings = {n: self._settings[n] for n in names if n in self._settings}
        if d.rewritten and self._decision_dbs:
            # §5.9: the identity of each attached database the decision reads, read
            # with the settings before every statement on the device — a database
            # re-attached under the alias (another file, or the same one again)
            # takes the decision again, and its sets are other sets
            dbn = tuple(f"db:{x}" for x in sorted(self._decision_dbs))
            d.settings.update(self._read(dbn))

    def _check_settings(self, d: "Decision") -> Optional[str]:
        """§5.11: before a statement runs on the device, the settings its
        decision depends on, read on THIS connection now, must be the values it
        was taken under. One round trip, at most once per statement (nested
        statements share it), and only for a statement about to run on the
        device. Raises _SettingsMoved when one moved (the statement is decided
        again); returns None to go on, or a decline reason."""
        now = self._read(tuple(d.settings))
        if now != d.settings:
            raise _SettingsMoved()
        depth = d.settings.get("max_expression_depth", _DEFAULT_EXPRESSION_DEPTH)
        try:
            shallow = int(depth) < _DEFAULT_EXPRESSION_DEPTH
        except (TypeError, ValueError):
            shallow = True
        if shallow:
            # below DuckDB's default, the user's own statement may not bind; the
            # wrapper cannot tell where the binder's count ends, so DuckDB answers
            self._last.detail = (f"max_expression_depth = {depth} is below the default {_DEFAULT_EXPRESSION_DEPTH}: "
                                 f"whether the statement binds is DuckDB's to say, so DuckDB answers it")
            return "settings"
        pic = d.settings.get("preserve_identifier_case", True)
        mode = _identifier_case(pic)
        if mode == "preserve":
            return None
        if mode == "lower" and not d.upper_names:
            # names without upper case come out the same under lower-case folding
            # (measured on 1.5.6, 2.0.0, 2.0.1: `k`, `sum(v)`, `AS total`, `count_star()`)
            return None
        # 'lowercase' (or false) folds the rewritten statement's unquoted aliases:
        # `"Kk"` would come back `kk`. 'uppercase' (2.0) folds unquoted aliases and
        # function arguments up — DuckDB names `sum(v)` `sum(V)` and `AS m` `M` —
        # which the rewritten statement's names cannot follow. Any other value is
        # one this client has not measured.
        self._last.detail = (f"preserve_identifier_case = {pic!r} changes the column names DuckDB gives "
                             f"this statement, which the rewritten statement cannot reproduce, so DuckDB answers it")
        return "settings"

    def _probe_extension(self) -> None:
        try:
            info = _one(self._raw.execute("SELECT gpu_build_info()"))[0]
        except Exception:
            _interrupt.raise_if_interrupt()
            self._backend = ""
            self._backend_note = _NO_EXTENSION
            return
        missing = self._missing_functions()
        if missing:
            # The client and the extension ship separately: the pip package is
            # installed from PyPI, the extension by `INSTALL gpudb FROM
            # community`, and the registry serves one version at a time. A
            # client newer than the extension would otherwise render
            # statements naming functions that are not in the catalogue —
            # every one of them failing and being answered natively, after the
            # work of uploading a table for it. One catalogue query decides
            # it, and the connection then behaves exactly as it does with no
            # extension at all: every statement on DuckDB, and `detail` saying
            # which functions are absent.
            self._backend = ""
            # A plain `INSTALL` does nothing when a copy is already installed —
            # it keeps the file it finds, which is the old one. `FORCE INSTALL`
            # fetches the current build (measured: the installed file changes
            # only under FORCE); `UPDATE EXTENSIONS` is the same thing for every
            # installed extension at once. Neither reaches a process that has
            # already loaded the old copy, so the advice ends in a restart.
            self._backend_note = (
                "the loaded gpudb extension is older than this client: it does not provide "
                + (", ".join(missing[:3]) + (" and %d more" % (len(missing) - 3) if len(missing) > 3 else ""))
                + " — update it with `FORCE INSTALL gpudb FROM community;` (or `UPDATE EXTENSIONS;`), "
                  "then start a new session")
            return
        self._backend_note = ""
        m = re.search(r"runtime=(\w+)", info)
        self._backend = (m.group(1) if m else "").upper()   # CPU | METAL | CUDA
        self._exact = "exact=true" in info                   # the v0.7 exact path runs on the GPU side
        self._join = self._exact and "join=true" in info     # ... and so does the materialised key join (§4.8)
        self._store = self._exact and "store=true" in info   # stage B: per-table column store (docs/RESIDENT_COLUMNS_DESIGN.md)
        # §4.12: the global masked aggregate on the GPU side; it answers over a
        # store view, so it needs the store too
        self._global = self._exact and self._store and "global=true" in info
        # stage C: lanes stored at their narrowest width — the memory estimate sizes them by type
        self._narrow = "narrow=true" in info
        # The mantissa width the extension finalises avg() in. native avg over an
        # integer type is a long double quotient, and the SQL derivation used for a
        # DECIMAL payload can only reproduce it where long double IS double (53
        # bits). An extension too old to report the field leaves this 0, which is
        # "not proven" and declines the same way — see _rewrite.check_types.
        am = re.search(r"avgf=(\d+)", info)
        self._avg_float_bits = int(am.group(1)) if am else 0
        dm = re.search(r"device_memory=(\d+)", info)
        self._device_bytes = int(dm.group(1)) if dm else 0   # 0 = the backend does not report it (§5.5)
        try:
            self._raw.execute("SELECT gpu_rewrite_ast('{}', '{}')").fetchall()
            self._has_rewrite_scalar = True
        except Exception:
            _interrupt.raise_if_interrupt()
            self._has_rewrite_scalar = False
        # avg over a DECIMAL payload is finalised in C++ when the extension
        # provides it (native's long double quotient, which SQL cannot
        # express). An older extension does not, and the shape is declined.
        try:
            self._raw.execute("SELECT gpu_avg_decimal(0::HUGEINT, 1, 0)").fetchall()
            self._has_avg_decimal = True
        except Exception:
            _interrupt.raise_if_interrupt()
            self._has_avg_decimal = False

    def _missing_functions(self) -> List[str]:
        """Which of the functions this client can name are absent from the
        loaded extension, in the order REQUIRED_FUNCTIONS lists them. An empty
        list means the extension is at least as new as the client."""
        try:
            have = {r[0] for r in self._raw.execute(
                "SELECT function_name FROM duckdb_functions() "
                "WHERE function_name LIKE 'gpu\\_%' ESCAPE '\\'").fetchall()}
        except Exception:
            _interrupt.raise_if_interrupt()
            return []              # no catalogue to read: leave the decision to the probe
        return [f for f in REQUIRED_FUNCTIONS if f not in have]

    # what _probe_extension (and the constructor) learn about the extension and
    # the database, which every cursor of the family shares
    _CAPABILITIES = ("_backend", "_backend_note", "_has_rewrite_scalar", "_has_avg_decimal", "_exact", "_join",
                     "_store", "_global", "_narrow", "_avg_float_bits", "_device_bytes", "_read_only")

    # ---- duckdb surface ----
    def cursor(self) -> "Connection":
        c = Connection(self._raw.cursor(), transparent=self._transparent,
                       residency=self._residency_mode, floor_rows=self._floor_rows,
                       log=self._log, _parent=self)
        c._thresholds = getattr(self, "_thresholds", True)
        now = getattr(self._manager, "_gpudb_writes", 0)
        if self.__dict__.get("_rel_seen") == now:
            c._rel_seen = now                     # it copied settings that are current (_relation_write_check)
        _OWNED[c._raw] = c._owner_ref = _OwnerRef(c)   # its relations are this family's (§5.9)
        return c

    def duplicate(self) -> "Connection":
        return self.cursor()

    def close(self) -> None:
        if self._parent is None:
            self._manager.close()
        self._raw.close()
        h = self.__dict__.get("_hook_hold")
        if h is not None:
            _relation_hooks_release(h)          # the last one open puts DuckDB's methods back (§5.9)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def interrupt(self) -> None:
        self._raw.interrupt()

    def begin(self):
        self._tx_open = True
        return self._raw.begin()

    def commit(self):
        self._invalidate_all("commit")
        self._tx_open = False
        return self._raw.commit()

    def rollback(self):
        self._invalidate_all("rollback")
        self._tx_open = False
        return self._raw.rollback()

    def register(self, name, obj):
        self._private = True                       # a registered object is this connection's temp view
        self._invalidate_all("register")
        return self._raw.register(name, obj)

    def unregister(self, name):
        self._invalidate_all("unregister")
        return self._raw.unregister(name)

    def create_function(self, name, *a, **kw):
        """DuckDB's create_function. A function registered here is listed as a
        CONSISTENT built-in, so its name is remembered: it never stands in a lane
        (its body is Python the upload cursor would run once, for every later
        statement), and the family re-reads the catalog (§5.11)."""
        self._raw.create_function(name, *a, **kw)
        self._root()._udf_names.add(str(name).lower())
        self._bump_catalog()
        return self

    def remove_function(self, name):
        self._raw.remove_function(name)
        self._bump_catalog()
        return self

    def load_extension(self, *a, **kw):
        self._invalidate_all("LOAD")
        return self._raw.load_extension(*a, **kw)

    def append(self, table, df, **kw):
        self._invalidate_all("append")
        return self._raw.append(table, df, **kw)

    def executemany(self, query, parameters=None):
        self._invalidate_all("executemany")
        self._manager.statement_begin()
        try:
            _as_caller(self._raw.executemany, query, parameters, _all_frames=self._scan_all_frames())
        finally:
            # what it leaves to read is its last statement's result (§3.3): a count
            # for the DML executemany is for, which DuckDB materialises
            stmts = self._split_of(query) if isinstance(query, str) else None
            self._r_fresh = _MARK_PENDING and (not stmts or stmts[-1].type not in _MATERIALISED_TYPES)
            self._manager.statement_end()
        return self

    # §5.9: the rest of duckdb's surface that runs SQL or changes the catalog.
    # `from_query` runs a non-SELECT as-is, exactly as `sql()` does, so it is
    # `sql()` (below); the others invalidate before they run, as a write does.
    def abort(self, *a, **kw):
        self._invalidate_all("rollback")
        self._tx_open = False
        return self._raw.abort(*a, **kw)

    # The function catalog is the database's, not this handle's: every other
    # handle's decisions and its record of which functions may stand in a lane
    # go too, through the same count a relation's write moves.
    def load_extension(self, *a, **kw):
        self._invalidate_all("LOAD")
        self._refresh_after = True            # the settings may grow as well
        try:
            return self._raw.load_extension(*a, **kw)
        finally:
            _note_family_write(self)
            self._function_stability = None
            self._after()

    def create_function(self, *a, **kw):
        self._invalidate_all("create_function")
        try:
            return self._raw.create_function(*a, **kw)
        finally:
            _note_family_write(self)
            self._function_stability = None   # a lane may not read the new definition from a cache

    def remove_function(self, *a, **kw):
        self._invalidate_all("remove_function")
        try:
            return self._raw.remove_function(*a, **kw)
        finally:
            _note_family_write(self)
            self._function_stability = None

    def _scan_all_frames(self) -> bool:
        """Is `python_scan_all_frames` on for this session? Read once, and
        again after a SET / RESET / PRAGMA has run (it is a session setting: a
        cursor does not inherit a SET). The statement that may move it runs
        under the value read before it, and is not the one remembered."""
        v = self.__dict__.get("_scan_all")
        if v is None:
            # read as a RELATION, never by execute(): this runs around the user's
            # statement (sql(), a relation method), where an execute() would
            # replace the result the user may still be reading (§3.3). A relation
            # keeps a finished result; beside one still streaming, 2.0 refuses and
            # 1.5 would drop it (`_r_fresh`), and then the value last read stands
            last = self.__dict__.get("_scan_all_last", False)
            if self.__dict__.get("_r_fresh") or self.__dict__.get("_profiling") or \
                    self.__dict__.get("_observer_stmt") or getattr(self._root(), "_logging", False):
                return last          # nothing of the wrapper's runs beside an unread result or an observer
            try:
                v = bool(self.__dict__["_raw_conn"].sql(
                    "SELECT current_setting('python_scan_all_frames')").fetchall()[0][0])
            except Exception as e:
                _interrupt.raise_if_interrupt()
                if type(e).__name__ == "ResourceInUseException":
                    return last
                v = False
            self._scan_all_last = v
            if self.__dict__.pop("_scan_all_once", False):
                return v
            self._scan_all = v
        return v

    def _relation_write_check(self) -> None:
        """A relation of this family wrote without moving a row count
        (`update`, `query(name, sql)` with more than one SELECT), or the
        function catalog moved (`create_function`, `load_extension`): those run
        inside DuckDB where the wrapper never sees them, and on an in-memory
        database no file moves to say so (§5.9). They are counted per family
        (_note_family_write; the relation's connection is known exactly, see
        _relation_owner); a member that sees the count move invalidates
        everything before its next statement, as for a foreign write, and reads
        the settings again (`query` can SET)."""
        now = getattr(self._manager, "_gpudb_writes", 0)
        if self.__dict__.get("_rel_seen") == now:
            return
        self._rel_seen = now
        if getattr(self._manager, "_gpudb_rel_seen", None) != now:
            # the first member of the family to see it drops the family's sets
            self._manager._gpudb_rel_seen = now
            self._log("a relation wrote through DuckDB's relational API — resident sets dropped")
            self._invalidate_all("a write through a relation")
            self._resnap_after = False               # a file change of that write is noticed on its own
        else:
            self._drop_local_caches()                # another member caught up; this one's decisions go too
        self._function_stability = None              # `create_function` / `load_extension` move the count too
        # read by the next statement that needs them, not by every statement
        # that sees the count move (§3.3)
        self._settings_dirty = True
        self._scan_all = None
        self.__dict__.get("_route_failures", {}).clear()

    def _note_timing(self, ms: float, query=None, parameters=None) -> None:
        """Rule 1, measured: the thresholds PREDICT the win; the process is the
        judge. After a template's first three rewritten runs its native time is
        known — seen while the set was not resident yet, or timed once on a side
        cursor — and if the best rewritten run is not faster, the template runs
        native from then on (reason 'threshold'). The decision is not final:
        a short kernel runs up to 3x slower on Apple silicon while other threads
        of the process keep waking (DuckDB's idle workers do) or after the device
        idled, and that state comes and goes. So at most once per _REMEASURE_S a
        kept template re-times native, and a declined one re-times its rewritten
        form, on a side cursor; whichever is faster in the process's current
        state wins. The user's own statement is never the experiment."""
        d = getattr(self, "_timing_decision", None)
        if d is None or not getattr(self, "_thresholds", True) or self._last.fallback:
            return
        now = time.monotonic()
        gen = self._root()._timing_gen
        if d.timing_gen != gen:
            # a SET of threads / memory since the verdict (§5.11): re-time it now
            d.timing_gen = gen
            d.next_check_at = 0.0
        if not self._last.rewritten:
            # 'memory' belongs here with the other two: the budget refused the
            # set, so this run IS the template's native time — and it is what
            # the set's value as a candidate is estimated from (§5.5)
            if self._last.reason in ("not_resident", "threshold", "memory"):
                d.native_ms = ms if d.native_ms is None else min(d.native_ms, ms)
            if d.measured_declined and now >= d.next_check_at and d.probe_sql and isinstance(query, str):
                d.next_check_at = now + _REMEASURE_S
                probe = self._probe_ms(d.probe_sql, None)
                if probe is not None:
                    # the side cursor runs the statement alone: the settings read
                    # the user's run pays before it (§5.11) is added back
                    probe += d.read_ms
                if probe is not None and probe < ms:
                    self._log(f"threshold: measured {probe:.2f} ms rewritten vs {ms:.2f} ms native — "
                              f"template rewritten again")
                    d.rewritten, d.reason, d.measured_declined = True, "", False
                    d.why = ""
                    d.rewritten_ms = [probe]
                    d.native_ms = ms
            return
        d.rewritten_ms.append(ms)
        del d.rewritten_ms[:-5]
        d.read_ms = self._settings_ms
        if not d.probe_sql:
            d.probe_sql = self._last.sql or ""
        if not d.timing_checked:
            if len(d.rewritten_ms) < 3:
                return
            if d.native_ms is None:
                if not isinstance(query, str):
                    return
                d.native_ms = self._probe_ms(query, parameters)
                if d.native_ms is None:
                    d.timing_checked = True
                    return
            d.timing_checked = True
            d.next_check_at = now + _REMEASURE_S
            native = d.native_ms
        elif now >= d.next_check_at and isinstance(query, str):
            d.next_check_at = now + _REMEASURE_S
            native = self._probe_ms(query, parameters)
            if native is None:
                return
            d.native_ms = native
        else:
            return
        best = min(d.rewritten_ms[-3:])
        self._decide_measured(d, best, native)

    def _decide_measured(self, d: "Decision", best: float, native: float,
                         lazy: bool = False) -> None:
        """The comparison itself, shared by the two ways it is reached: the
        user's own timed run (execute) and the pair of side-cursor probes
        sql() has to use. Slower or even means native from here on.

        `lazy` says the times compared are the `sql()` path's — the statement
        plus the guards that path runs on side cursors — and the decline is
        recorded against that path alone. `execute()`, which pays none of
        them, keeps deciding on its own numbers."""
        if best < native:
            return
        where = " through sql()" if lazy else ""
        why = (f"measured {best:.2f} ms rewritten{where} vs {native:.2f} ms native "
               f"(re-measured in {_REMEASURE_S:.0f} s)")
        self._log(f"threshold: {why} — template declined{where}")
        if lazy:
            d.lazy_declined, d.lazy_why = True, why
            return
        d.rewritten = False
        d.reason = "threshold"
        d.measured_declined = True
        d.why = why

    def _note_timing_lazy(self, query) -> None:
        """Rule 1, measured, for `sql()`. `sql()` hands back a relation before
        the statement has run, so there is no time of the user's own run to
        compare — and timing the bind would be timing the wrong thing. The
        comparison still happens, from side cursors alone: the rewritten form
        and the original are each timed once on a cursor of their own, at most
        once per template per _REMEASURE_S, and the verdict is written into
        the same Decision `execute()` uses. So a template first seen through
        `sql()` is decided by measurement like any other, and a template the
        two calls share is measured once for both.

        The caller's relation is never touched. What the pair costs is one
        execution more than the single native probe execute() already pays,
        and it is spent on the same terms: `execute()` measures a template
        after its third rewritten run, so this measures one after its third
        sighting. A statement asked once is never made three times as slow to
        answer a question about a template that is not coming back — and the
        thresholds, which cost nothing, have already decided that one.

        **What is timed is the PATH, not the statement.** A lazy relation
        makes the wrapper run the statement's own guards on side cursors
        inside this call (`_guard_now`: the staleness guard always, the §4.24
        tie guard on the first sighting of a pushed top-k against this data),
        and the user pays for them. So the rewritten cost compared here is the
        side-cursor probe of the statement PLUS what those guards cost this
        call, and the verdict is recorded against the `sql()` path alone
        (`Decision.lazy_*`). A template that wins through `execute()` and
        loses through `sql()` is therefore declined where it loses and kept
        where it wins, which is the only reading of rule 1 that is about what
        a user pays. Before this the probe timed the statement alone, and a
        top-k whose guard cost as much again as the statement measured 8 ms
        against native's 15 and was kept while the caller paid 17
        (docs/RESEARCH_NOTES.md, 2026-09-20).

        The statement's own probe is still shared with `execute()`, and so is
        the verdict it supports: a template whose STATEMENT is not faster than
        native is slower on both paths, so it is declined on both, exactly as
        before. Only the part `sql()` pays alone is recorded alone."""
        d = getattr(self, "_timing_decision", None)
        if d is None or not getattr(self, "_thresholds", True) or self._last.fallback:
            return
        if not isinstance(query, str):
            return
        now = time.monotonic()
        if self._last.rewritten:
            rewritten_sql = self._last.sql or ""
            if not d.probe_sql:
                d.probe_sql = rewritten_sql
            d.lazy_guard_ms = self._guard_ms
            d.lazy_sightings += 1
            # Three sightings on THIS path before it is measured, even when
            # `execute()` has already measured the template: the first sighting
            # through `sql()` is the one that pays the §4.24 tie guard in full
            # (it is the call that asks the device), and measuring there would
            # charge a repeat caller a cost only the first call has. By the
            # third the guard is a dict lookup, which is what the fourth call
            # and every call after it pays.
            if d.lazy_sightings < _LAZY_SIGHTINGS:
                return
        elif (d.lazy_declined or d.measured_declined) and d.probe_sql:
            rewritten_sql = d.probe_sql
        else:
            return
        if now < d.lazy_next_check_at:
            return
        if not rewritten_sql:
            return
        d.lazy_next_check_at = d.next_check_at = now + _REMEASURE_S
        probe = self._probe_ms(rewritten_sql, None)
        if probe is None:
            return
        native = self._probe_ms(query, None)
        if native is None:
            return
        # what the guards of THIS path cost when the template last ran through
        # it — a declined template runs none, and would pay them again the
        # moment it came back, so the last measured cost is what it is
        # re-measured with
        here = probe + d.lazy_guard_ms
        d.rewritten_ms.append(probe)
        del d.rewritten_ms[:-5]
        d.lazy_ms.append(here)
        del d.lazy_ms[:-5]
        d.native_ms = native
        d.timing_checked = True
        if self._last.rewritten:
            self._decide_measured(d, probe, native)                # the statement: both paths
            self._decide_measured(d, here, native, lazy=True)      # ... plus this path's guards
            return
        if d.measured_declined and probe < native:
            self._log(f"threshold: measured {probe:.2f} ms rewritten vs {native:.2f} ms native — "
                      f"template rewritten again")
            d.rewritten, d.reason, d.measured_declined, d.why = True, "", False, ""
        if d.lazy_declined and here < native:
            self._log(f"threshold: measured {here:.2f} ms rewritten through sql() vs "
                      f"{native:.2f} ms native — template rewritten again on that path")
            d.lazy_declined, d.lazy_why = False, ""

    # ---- what a resident set is worth (§5.5) ----
    def _speedup(self) -> float:
        """This connection's measured speedup: the median of the templates that
        have both a native and a rewritten time. It is what the value of a set
        nobody has measured yet is estimated from — a distribution the
        connection collected itself rather than a constant picked here. 2.0
        until three templates have been measured, and clamped either side, so
        that one 40x template cannot make every unmeasured candidate look
        golden and one barely-winning one cannot make them all look worthless."""
        root = self._root()
        got = sorted(root._speedups)
        s = got[len(got) // 2] if len(got) >= 3 else 2.0
        return min(20.0, max(1.2, s))

    def _note_value(self, ms: Optional[float] = None) -> None:
        """After a statement: credit the sets it read with what they saved.

        This is the whole of the residency policy's bookkeeping on the
        statement path, and it is O(1) per set (`ResidencyManager.note_use`).
        Three cases, all one function of the connection's measured speedup S:

          * the set answered and its template's native time is known — the
            saving is measured, native - rewritten;
          * it answered and no native time is known yet — estimate
            rewritten * (S - 1);
          * it did NOT answer (not resident, or the budget refused it) and the
            statement ran native — estimate native * (1 - 1/S).

        The estimate is what a candidate is admitted on. Being wrong is
        self-correcting: the first time the set is resident and used, the
        measurement replaces the estimate in the same accumulator."""
        d = getattr(self, "_detail_decision", None)
        if d is None or self._last.fallback:
            return
        tags = [t for t in (getattr(self, "_last_tags", None) or [self._last.tag]) if t]
        if not tags:
            return
        if ms is None:
            ms = (d.rewritten_ms[-1] if (self._last.rewritten and d.rewritten_ms) else d.native_ms)
            if ms is None:
                return
        if self._last.rewritten:
            native = d.native_ms
            if getattr(self, "_uploaded_now", False):
                # the upload ran inside this statement (residency='eager'): this
                # time is the upload's, not the set's, and there is nothing
                # honest to read as a saving. The use is recorded and the set
                # stays worth nothing — which is also what keeps the minimum age
                # over it until a statement has actually been answered from it.
                saved, measured = 0.0, False
            elif native is not None and native > 0.0 and ms > 0.0:
                root = self._root()
                root._speedups.append(native / ms)
                del root._speedups[:-16]
                saved, measured = max(0.0, native - ms), True
            else:
                saved, measured = ms * (self._speedup() - 1.0), False
        elif self._last.reason in ("not_resident", "memory"):
            saved, measured = ms * (1.0 - 1.0 / self._speedup()), False
        else:
            return          # native for a reason no amount of residency changes
        self._manager.note_use(tags, saved, measured=measured)

    def _probe_ms(self, sql: str, parameters) -> Optional[float]:
        """Time one execution of `sql` on a side cursor (the caller still
        fetches from self._raw); None when it fails."""
        try:
            cur = self._raw.cursor()
            t0 = time.perf_counter()
            cur.execute(sql, parameters)
            out = (time.perf_counter() - t0) * 1000.0
            cur.close()
            return out
        except duckdb.Error as e:
            _interrupt.raise_if_interrupt()
            self._log(f"timing probe failed: {e}")
            return None

    def execute(self, query, parameters=None):
        self._lazy = False
        # §3.3: what the wrapper runs before the statement is replaced by the
        # statement's own result, so it may run there — unless profiling or query
        # logging would record it
        self._hold = "observed" if (self._profiling or self._root()._logging) else ""
        sql = self._route(query, parameters)
        self._manager.statement_begin()
        try:
            try:
                t0 = time.perf_counter()
                # A rewritten statement DuckDB has planned before runs as
                # EXECUTE; an EXPLAIN (whose sql carries its prefix) and
                # everything native run as text. The run that PREPAREs pays for
                # it inside the timed region, so the measured rule 1 sees it.
                run = self._planned(sql) if (self._last.rewritten and not parameters and self._last_plannable
                                             and sql == self._last.sql) else sql
                # the connection itself, not `_raw`: execute() never runs inside
                # this connection's own sql() routing, where `_raw` is the quiet one
                _as_caller(self.__dict__["_raw_conn"].execute, run, parameters, _all_frames=self._scan_all_frames())
                _ms = (time.perf_counter() - t0) * 1000.0
                if self._last.rewritten:
                    # §5.11: the settings read is a cost only the rewritten
                    # path pays, so the measured rule (§9.1) is charged it
                    _ms += self._settings_ms
                self._note_timing(_ms, query, parameters)
                self._note_value(_ms)
                if self._last.rewritten:
                    self._check_output_size()
            except duckdb.Error as e:
                _interrupt.raise_if_interrupt()
                if self._last.rewritten and _errors.has_marker(e, _rewrite.TIES_MARKER):
                    # what the device pass cost before it stopped, and what
                    # DuckDB then charged for the same statement: together they
                    # are this execution's honest rewritten time (_note_ties_loss)
                    device_ms = (time.perf_counter() - t0) * 1000.0
                    self._on_ties(e)
                    t1 = time.perf_counter()
                    _as_caller(self._raw.execute, query, parameters, _all_frames=self._scan_all_frames())
                    self._note_ties_loss(device_ms, (time.perf_counter() - t1) * 1000.0)
                elif self._last.rewritten and _errors.has_marker(e, STALE_MARKER):
                    self._on_stale(sql)
                    _as_caller(self._raw.execute, query, parameters, _all_frames=self._scan_all_frames())
                elif self._last.rewritten and not _errors.is_interrupt(e):
                    # Rule 2: the user's statement is the ORIGINAL one. Whatever went wrong in the
                    # rewritten form (a device allocation that failed, a set dropped behind the
                    # wrapper's back, a bug), DuckDB answers the original — and if that raises too,
                    # it is DuckDB's own error for the user's own statement.
                    self._on_rewrite_error(e)
                    _as_caller(self._raw.execute, query, parameters, _all_frames=self._scan_all_frames())
                else:
                    raise
        except BaseException:
            self._r_fresh = False        # the result is gone, or (a parse error on 2.0) DuckDB keeps it and says so
            raise
        else:
            self._r_fresh = _MARK_PENDING and self._r_streams
        finally:
            self._manager.statement_end()
            self._after()
        return self

    def _guard_now(self) -> None:
        """Run the rewritten statement's OWN staleness guard now, before the
        relation `sql()` is about to build leaves the wrapper.

        A rewritten statement carries `gpu_assert_rows(<tag>, count(*))`, and
        for `execute()` that is enough: the guard runs inside the statement,
        raises GPUDB_STALE there, and the wrapper answers natively in the
        `except` around it. A relation is read after `sql()` has returned, so
        its guard fires where nothing can catch it — the user would see a
        GPUDB_STALE error for a statement plain DuckDB answers. Running the
        same guard here, on a side cursor, moves that raise back inside
        `sql()`, where `_on_stale` and the native re-run are.

        It costs one `count(*)` per base table the statement reads (DuckDB
        answers it from the table's own count, ~0.05 ms). What it does NOT do
        is close the window completely: a write that commits between this
        check and the caller's first fetch still reaches the relation's own
        guard. `execute()` on the same statement is the way back from that,
        and it is what `_shell.Shell.recover` does.

        What it costs the caller is left in `_guard_ms`, so that rule 1 can
        measure the path the user is actually on (§9.1) rather than the
        statement alone."""
        self._guard_ms = 0.0
        if not self._last.rewritten:
            return
        t0 = time.perf_counter()
        try:
            d = getattr(self, "_last_decision", None)
            if d is not None and d.plan is not None:
                cur = self._raw.cursor()
                try:
                    cur.execute(_rewrite.guard_statement(d.plan, d.fqn, d.tag)).fetchall()
                finally:
                    cur.close()
            self._ties_guard()
        finally:
            # ... and the settings read (§5.11), which only this path pays too
            self._guard_ms = (time.perf_counter() - t0) * 1000.0 + self._settings_ms

    # §4.24: the rendered statements whose top-k was found not to tie. Small,
    # and emptied rather than aged: the entries are per rendered text, so a
    # session that keeps asking new questions is the session that needs none of
    # the old answers.
    _TIES_OK_MAX = 64

    def _ties_guard(self) -> None:
        """The tie guard of a pushed top-k (`_rewrite.ties_qualify`), for the
        one caller that cannot let it raise where it stands.

        Inside `execute()` the guard raising is enough: the wrapper answers
        natively in the `except` around the statement. A relation is read after
        `sql()` has returned, so it has to run HERE, where `_on_ties` and the
        native re-run still are — and for a pushed top-k the device pass IS the
        statement, so running it twice is the whole cost of the statement
        twice. That is what this caches.

        Whether the first k ordering values tie is a function of two things and
        nothing else: the rendered statement (its tag, its lanes, its literals,
        its k) and the data the resident set holds. Both are fixed here — the
        text is the cache key, and the device computes the top-k from the
        resident set, not from the table — so the verdict cannot change while
        neither does. The set is what every rewritten statement already trusts,
        and this trusts exactly as much: the entry is dropped wherever the sets
        are (`_invalidate_all`: any write, DDL, SET, ATTACH or foreign write
        the wrapper sees; `_on_stale`: the row count moved under the set;
        `_on_rewrite_error`), and the statement's own `gpu_assert_rows` guard
        has run immediately above this, so a row count that no longer matches
        the set has raised before the verdict is read. A tie verdict is not
        cached at all: it raises, and `_note_ties_loss` declines the template
        by measurement (§4.24), which is a stronger answer than a cache entry.

        Cost from the second call on: one dict lookup instead of one device
        pass (SF1 `l_partkey` top-5: 8.6 ms → 0.001 ms)."""
        sql = self._last.sql or ""
        # the guard's own call (the serialized text quotes the name: `"error"(`);
        # a user's string inside the statement is a quoted literal, so it can
        # hold `(''GPUDB_TIES` but never `('GPUDB_TIES`
        if not _TIES_GUARD_RE.search(sql):
            return
        root = self._root()
        self._ties_device_ms = 0.0
        if sql in root._ties_ok:
            return
        cur = self._raw.cursor()
        t0 = time.perf_counter()
        try:
            cur.execute(sql).fetchall()
        finally:
            # what it cost, whether it stopped at a tie or not: `sql()` has
            # it ready for _note_ties_loss and never times it twice
            self._ties_device_ms = (time.perf_counter() - t0) * 1000.0
            cur.close()
        if len(root._ties_ok) >= self._TIES_OK_MAX:
            root._ties_ok.clear()
        root._ties_ok[sql] = True

    def _on_ties(self, e: Exception) -> None:
        """The rewritten statement stopped at a tie: two of the first k rows
        share the value the ORDER BY names, so which rows a LIMIT returns — and
        in what order — is DuckDB's to choose. It is given the statement.

        This call is the ANSWER: the statement runs natively from here. What
        happens to the TEMPLATE is `_note_ties_loss`, below, and the two are
        separate because only the caller knows what the native run cost.

        The k and the column come out of the raised message rather than off the
        cached decision: a statement whose LIMIT differs from the template's is
        re-rendered from its own literals, and only the message that was
        rendered with it knows which k this run asked for."""
        m = _TIES_RE.match(_errors.body(e))
        k, col = (m.group(1), m.group(2).strip()) if m else ("", "")
        rows = f"the first {k} rows" if k else "the top rows"
        on = f" on {col}" if col else ""
        self._ties_phrase = f"two of {rows} tie{on}"
        self._last.rewritten = False
        self._last.fallback = True
        self._last.reason = "ties"
        self._last.detail = (
            f"two of {rows} tie{on}, so which rows come back — and in what order — is "
            f"DuckDB's to choose, and DuckDB answered the original")
        self._log(f"ties: {rows} are not ordered uniquely{on} — DuckDB answered the statement")

    def _note_ties_loss(self, device_ms: float, native_ms: Optional[float]) -> None:
        """A tie fallback is a LOSS for the template, and the measured rule
        (§9.1) has to hear about it.

        A tie is a property of the DATA, so the first version of this left the
        template rewritten and tested the data again on every execution. That
        is right for a tie that comes and goes, and wrong for one that does
        not: a dashboard's top-10 over a coarse measure ties every time, and
        the statement would pay the device pass AND DuckDB's own run for ever,
        permanently slower than native, with nothing looking at the arithmetic
        — rule 1's whole job.

        So it is recorded as what it is. The honest rewritten cost of this
        execution is the device pass plus the native run that followed it;
        native alone is what the statement costs without us. That comparison
        can only go one way, so the template is declined by measurement
        exactly as any losing template is: same reason code, same
        `measured_declined` flag, same window. No second mechanism, and
        `last_rewrite()['detail']` says the tie is why.

        Coming back is the ordinary declined-template path and needs nothing
        of its own: after _REMEASURE_S it probes the rewritten form on a side
        cursor, and while the tie is there that probe raises — `_probe_ms`
        answers None and the template stays native. Once the data no longer
        ties, the probe returns a time and the template is rewritten again. So
        a tie that appears once and goes away costs one window and no more,
        and a write clears the decision outright (`_invalidate_all`), which is
        why an INSERT that removes a tie does not wait for the window at all.

        `native_ms` is None on the `sql()` path, where the wrapper hands back a
        relation and never sees the native run: the device pass is a certain
        loss there too, since DuckDB answers the statement either way, and the
        native time the re-measure needs arrives with the next execution."""
        d = getattr(self, "_timing_decision", None) or getattr(self, "_last_decision", None)
        if d is None or not getattr(self, "_thresholds", True):
            return
        if not d.probe_sql:
            d.probe_sql = self._last.sql or ""
        if not d.probe_sql:
            return
        # A tie belongs to the k that was asked for. `LIMIT 4` and `LIMIT 5`
        # normalise to ONE template and share one decision, and they do not
        # behave alike here: the 5th row can tie with the 6th while the first
        # four are in no doubt at all. So the decision is made literal-sensitive
        # and the decline attaches to THIS statement's literals; every other k
        # gets a decision of its own (`variants`, the §4.10 machinery) and keeps
        # the device. `scalar_sql` was rendered for whatever literals the
        # decision used to carry, so it goes with them.
        lits = getattr(self, "_last_literals", None)
        if lits is not None and lits != d.literals:
            d.literals, d.scalar_sql, d.python_sql = lits, "", ""
            # ... and so does the plan: the decision now stands for THESE literals,
            # and a re-measure that restores it renders d.plan for them (its LIMIT,
            # its HAVING threshold, its WHERE literals) without re-planning
            rp = getattr(self, "_last_render_plan", None)
            if rp is not None:
                d.plan = rp
        d.literal_sensitive = True
        if native_ms is not None:
            d.native_ms = native_ms if d.native_ms is None else min(d.native_ms, native_ms)
        cost = device_ms + (native_ms or 0.0)
        d.rewritten_ms.append(cost)
        del d.rewritten_ms[:-5]
        d.timing_checked = True
        d.next_check_at = time.monotonic() + _REMEASURE_S
        d.rewritten = False
        d.reason = "threshold"
        d.measured_declined = True
        against = (f"native's {native_ms:.2f} ms" if native_ms is not None
                   else "whatever native costs")
        d.why = (f"{getattr(self, '_ties_phrase', 'the top rows tie')}, so DuckDB answers it — "
                 f"and the device pass costs {device_ms:.2f} ms on top of {against}, so the "
                 f"template is native from here (re-measured in {_REMEASURE_S:.0f} s)")
        self._log(f"threshold: {d.why}")

    def _on_rewrite_error(self, e: Exception) -> None:
        """The rewritten statement failed for a reason that is not staleness:
        answer natively now, and keep this template native from here on (its
        sets are re-noted as stale so a healthy upload can replace them)."""
        # The statement that ANSWERED was DuckDB's, so the record says so: a
        # run reported `rewritten` although the rewrite is what failed is the
        # one line a reader takes at face value and should not (this is what
        # `_on_ties` has always done for its own fallback).
        self._last.rewritten = False
        self._last.reason = "error"
        self._last.fallback = True
        self._drop_plans()
        (self._root())._ties_ok.clear()   # §4.24: whatever the sets are now, nothing was verified against them
        self._last.error = str(e)[:512]
        # the decision was taken before the statement ran, so its sentence is
        # re-read now that the statement's own answer is known
        self._last.detail = ("the rewritten statement failed and DuckDB answered the original: "
                             + self._last.error.splitlines()[0])
        self._log(f"rewritten statement failed, answered natively: {str(e)[:160]}")
        d = getattr(self, "_last_decision", None)
        if d is not None:
            d.rewritten = False
            d.reason = "error"
            # ... and the sentence goes with the reason. The decision is
            # cached, so a `why` left over from the run that ADMITTED this
            # template would be shown for every later run of it — a statement
            # declined with 'error' reporting the row floor that let it
            # through last time (the defect this replaces).
            d.why = ("the rewritten statement failed at execution and DuckDB answered the "
                     "original: " + self._last.error.splitlines()[0][:240])
        tags = [t for t in (getattr(self, "_last_tags", None) or [self._last.tag]) if t]
        for tag in tags:
            self._manager.invalidate(tag)
        # A statement that failed for want of memory ON THE DEVICE failed over
        # working memory the budget never held — the operator's scratch, not
        # the resident bytes — so dropping the sets is not enough on its own:
        # the next statement over the same template would upload them again
        # and fail the same way. The manager is told, and holds the refusal
        # until an eviction, a write, a budget change or its retry window says
        # the answer could have changed. After the invalidation and never
        # before it: `invalidate` moves the epoch and the resident
        # population's sequence, which is what a refusal is recorded against.
        if _is_device_oom(str(e)):
            self._manager.note_execution_refusal(tags, str(e))

    def _check_output_size(self) -> None:
        """Once per template, after its first rewritten run: the shape's
        thresholds predict the win from the key's distinct count and the
        WHERE selectivity, but a HAVING or top-k that keeps most groups is
        output-bound like the plain form (§9.1). Read the operator's rows_out
        from gpu_last_stats() on a side cursor (the user's result stays
        untouched) and, when it exceeds the plain-form bound, decline this
        template from now on with reason 'threshold'."""
        d = getattr(self, "_last_decision", None)
        if d is None or d.output_checked or not getattr(self, "_thresholds", True):
            return
        d.output_checked = True
        t = _thresholds.TABLE.get((self._backend or "").upper())
        if t is None:
            return
        try:
            cur = self._raw.cursor()
            try:
                line = cur.execute("SELECT gpu_last_stats()").fetchone()[0] or ""
            finally:
                cur.close()
        except Exception:
            _interrupt.raise_if_interrupt()
            return
        m = re.search(r"rows_out=(\d+)", line)
        if not m:
            return
        rows_out = int(m.group(1))
        has_where = bool(d.plan is not None and d.plan.where)
        # §4.23: an inner statement's rows are read by DuckDB, not materialised
        # by the client, so it is measured against the inner bounds
        inner = d.inner_out is not None
        if d.join is not None:
            bound = (t.inner_join_plain_max_groups if inner   # a key join has its own measured bound (§4.8)
                     else t.join_plain_max_groups)
        elif inner:
            bound = t.inner_plain_max_groups_where if has_where else t.inner_plain_max_groups
        else:
            bound = t.plain_max_groups_where if has_where else t.plain_max_groups
        if rows_out > bound:
            self._log(f"threshold: {rows_out} rows returned by the resident operator > {bound} — "
                      f"template declined from now on")
            d.rewritten = False
            d.reason = "threshold"
            d.why = f"{rows_out} rows returned by the resident operator > {bound} (output-bound)"

    def sql(self, query, **kw):
        self.__dict__.pop("_settle_at_read", None)
        rel = self._sql(query, **kw)
        settle = self.__dict__.pop("_settle_at_read", False)
        if _MARK_PENDING and rel is not None:
            # 1.5: reading this relation drops a result still pending on the
            # connection, natively; the mark goes with it (`_note_relation_read`)
            try:
                _REL_CONN[rel] = self
                if settle:
                    _REL_SETTLE[rel] = True     # it lists the prepared statements
            except TypeError:
                pass
        return rel

    def _sql(self, query, **kw):
        """`duckdb.sql`: a RELATION over the statement, rewritten where the
        decision says so. It takes the same decision path as `execute()` —
        the same cache, the same thresholds, the same staleness and error
        fallbacks, the same measured rule 1 — with the two differences a lazy
        relation forces, both written up in docs/TRANSPARENT_DESIGN.md §3.3:

          * rule 1 is measured from side cursors on both sides here, because
            the statement has not run when this call returns
            (`_note_timing_lazy`) — and it is measured on what THIS path
            costs, the statement plus the guards below, so a template that
            loses here is declined here and kept on `execute()` if it wins
            there (`Decision.lazy_*`);
          * the statement's own guards run ahead of the relation
            (`_guard_now`), because a raise after this call has returned is
            outside the wrapper. The staleness guard is a `count(*)`; the
            §4.24 tie guard of a pushed top-k is the device pass itself, so
            its verdict is remembered per rendered statement for as long as
            the resident sets stand (`_ties_guard`);
          * the operator's output size (`_check_output_size`) is read after a
            run, so it is left to the first `execute()` of the same template;
            the decision keeps `output_checked` False until then.

        An error the rewritten form raises only when the relation is finally
        read is outside this call and cannot be answered here; the wrapper's
        `execute()` re-run remains the way back (the shell does exactly that,
        `_shell.Shell.recover`)."""
        # DuckDB's own `params` kwarg: a parameterised statement is one the
        # rewrite may not touch, exactly as in execute().
        parameters = kw.get("params")
        self._lazy = True
        # §3.3: native `sql()` leaves the connection's result alone, so routing
        # does too: the wrapper's queries run as relations (`_QuietConn`), and a
        # result DuckDB may still be streaming sends the statement to DuckDB
        # untouched — up front when nothing was read from it yet (1.5 would drop
        # it), or when the first of those queries meets it (2.0 refuses)
        self._hold = ("pending" if self._r_fresh else
                      "observed" if (self._profiling or self._root()._logging) else "")
        prev, _QUIET.conn = getattr(_QUIET, "conn", None), self
        try:
            sql = self._route(query, parameters)
        except _ResultPending:
            self._hold = "pending"
            self._last = LastRewrite(statement=query if isinstance(query, str) else "")
            self._timing_decision = self._detail_decision = None
            self._last_tags = []
            sql = self._held(query)
        finally:
            _QUIET.conn = prev
        self._manager.statement_begin()
        try:
            try:
                self._guard_now()
                rel = _as_caller(self._raw.sql, sql, _all_frames=self._scan_all_frames(), **kw)
                # the relation binds here; reading its columns is what forces
                # that bind to have happened, so a rewritten statement that
                # cannot even bind fails inside this call. (The guard itself
                # runs when the relation is executed — measured: neither one
                # bind nor two raise on a stale set.) Binding it a second time
                # cost a second bind of two or three relations and changed
                # nothing.
                if self._last.rewritten:
                    _ = rel.columns
                self._note_timing_lazy(query)
                self._note_value()
                return _tag_relation(rel, self)
            except duckdb.Error as e:
                _interrupt.raise_if_interrupt()
                if self._last.rewritten and _errors.has_marker(e, _rewrite.TIES_MARKER):
                    self._on_ties(e)
                    # the relation is handed back unread, so there is no native
                    # time here; the next execution of the template brings one
                    self._note_ties_loss(getattr(self, "_ties_device_ms", 0.0), None)
                    return _tag_relation(_as_caller(self._raw.sql, query, _all_frames=self._scan_all_frames(), **kw), self)
                if self._last.rewritten and _errors.has_marker(e, STALE_MARKER):
                    self._on_stale(sql)
                    return _tag_relation(_as_caller(self._raw.sql, query, _all_frames=self._scan_all_frames(), **kw), self)
                if self._last.rewritten and not _errors.is_interrupt(e):
                    # Rule 2, as in execute(): the user's statement is the ORIGINAL
                    # one. Whatever went wrong in the rewritten form, DuckDB answers
                    # the original — and if that raises too, it is DuckDB's own error
                    # for the user's own statement.
                    self._on_rewrite_error(e)
                    return _tag_relation(_as_caller(self._raw.sql, query, _all_frames=self._scan_all_frames(), **kw), self)
                raise
        finally:
            self._manager.statement_end()
            self._after()

    query = sql
    from_query = sql

    def _after(self) -> None:
        """What the statement that just ran makes necessary. Nothing here runs
        on the user's connection: the result the user reads is the statement's
        own (§3.3). The settings and the watched files are MARKED, and read at
        the start of the next statement that needs them (`_ensure_settings`,
        `_rewrite_text`); a statement that never reaches a decision pays
        nothing for them."""
        if self._refresh_after:
            self._refresh_after = False
            self._stmt_vals = {}                 # what this statement read is from before it ran
            # what was decided under values no longer in force goes when they are
            # read (§5.11); a failed routing recorded under the old ones goes now
            self._settings_dirty = True
            self.__dict__.get("_route_failures", {}).clear()
            # an ATTACH / DETACH by ANY member (a cursor too): the family's watch list (§5.9)
            self._root()._files_dirty = True
            # §5.11: a SET another connection can see (a database-wide setting,
            # anything GLOBAL) moves the family's generation: each sibling re-reads
            # when its next statement reaches a decision, and drops only what the
            # new values change
            if self._bump_after:
                self._bump_after = False
                self._bump_generation()
        if self._catalog_after:
            # ... and once more when the statement has RUN: a sibling deciding
            # between the first bump and the DDL itself read the old catalog
            self._catalog_after = False
            self._bump_catalog()
        if self._resnap_after:
            self._resnap_after = False
            root = self._root()
            root._write_snapshot = root._snapshot_files()

    # ---- foreign writes (§5.9): the database file and its WAL change on every committed write ----
    def _watched_files(self) -> List[str]:
        """The files whose size / mtime move on a committed write: every attached
        database file and its write-ahead log. Nothing for :memory: databases and
        nothing for a read-only connection (nobody can write the file while it is
        open read-only)."""
        out: List[str] = []
        try:
            for (name, path, ro) in self._raw.execute(
                    "SELECT database_name, path, readonly FROM duckdb_databases() "
                    "WHERE NOT internal AND path IS NOT NULL AND path <> ''").fetchall():
                if getattr(self, "_read_only", False) and name == getattr(self, "_primary_db", None):
                    continue            # opened read-only here: nobody can write it while it is open
                if path and path != ":memory:":
                    out += [path, path + ".wal"]
        except Exception:
            _interrupt.raise_if_interrupt()
            pass
        return out

    def _snapshot_files(self) -> tuple:
        snap = []
        for f in self._watch_files:
            try:
                st = os.stat(f)
                snap.append((st.st_size, st.st_mtime_ns))
            except OSError:
                snap.append(None)
        return tuple(snap)

    def _resolve_table(self, catalog: str, schema: str, name: str):
        """`_resolve.resolve`, and then §5.9: a resident set may stand for a table
        only where every write to it can be seen. The database opened by
        `connect()` is watched (its file, or no other connection can open it); an
        attached one must be a DuckDB database in a file — whose writes the file
        watch sees, by whichever connection or process — and is named by its
        identity (`_decision_dbs`), read with the settings before every
        statement on the device. An attached in-memory database, or one of
        another storage (a SQLite or Postgres scanner, a remote or object-store
        file), can be written by any connection of the instance with no trace
        the wrapper can read: DuckDB answers."""
        ident, why = _resolve.resolve(self._raw, catalog, schema, name)
        if ident is None:
            return ident, why
        root = self._root()
        if ident.catalog == getattr(root, "_primary_db", None):
            return ident, why
        try:
            row = self._raw.execute(
                "SELECT path, type, readonly FROM duckdb_databases() WHERE database_name = ?",
                [ident.catalog]).fetchone()
        except Exception:
            _interrupt.raise_if_interrupt()
            row = None
        path, kind = (row[0], str(row[1]).lower()) if row else (None, "")
        local = bool(path) and path != ":memory:" and "://" not in path and os.path.isfile(path)
        if kind != "duckdb" or not local:
            what = (f"an attached database of type {kind or '?'}" if kind != "duckdb"
                    else "an attached in-memory database" if not path or path == ":memory:"
                    else "an attached database that is not a local file")
            self._last.detail = (f"{ident.catalog}.{ident.schema}.{ident.table} is in {what}: a write to it by "
                                 f"any connection of the instance leaves no trace the wrapper can read, so "
                                 f"DuckDB answers")
            return None, "attached"
        if path not in root._watch_files:
            root._rewatch()
        self._decision_dbs.add(ident.catalog)
        return ident, why

    def _rewatch(self) -> None:
        """The watch list read again now (a table of an attached database not on
        it is about to be decided on): `_refresh_watched`, forced."""
        self._root()._files_dirty = True
        self._refresh_watched()

    def _foreign_write_seen(self) -> bool:
        """Did any watched file change since the last snapshot? 2-3 us per
        statement. A change means some connection committed a write (an
        in-place UPDATE keeps the row count and passes gpu_assert_rows: this is
        the check that catches it); the sets are dropped and rebuilt."""
        root = self._root()                # cursors share the family's snapshot
        if not root._watch_files:
            return False
        now = root._snapshot_files()
        if now == root._write_snapshot:
            return False
        root._write_snapshot = now
        return True

    def _refresh_watched(self) -> None:
        """The list of watched files, read again where a statement (ATTACH, a
        SET, LOAD ...) marked it (`_after`), at the start of the next statement
        that looks for a foreign write rather than after the one that marked it
        (§3.3). A file already watched keeps the snapshot it had, so a write
        that landed in between is still seen; a file new to the list is
        snapshotted now — nothing of its database can be resident yet, since
        only a decision taken after this point uploads anything."""
        root = self._root()
        if not root._files_dirty:
            return
        files = self._watched_files()          # duckdb_databases() is the instance's: any member reads it
        known = dict(zip(root._watch_files, root._write_snapshot))
        root._watch_files = files
        now = root._snapshot_files()
        root._write_snapshot = tuple(known.get(f, s) for f, s in zip(files, now))
        root._files_dirty = False

    # the three reads of the connection's result that a statement loop calls: real
    # methods, so that a read costs no attribute fallback and no closure (§3.3: on
    # 1.5 each one ends the mark of a result left pending, as `__getattr__` does
    # for the other reads; on 2.0 nothing is marked)
    def fetchall(self):
        out = self.__dict__["_raw_conn"].fetchall()
        self._r_fresh = False
        return out

    def fetchone(self):
        out = self.__dict__["_raw_conn"].fetchone()
        if out is None:
            self._r_fresh = False
        return out

    def fetchmany(self, *a, **kw):
        out = self.__dict__["_raw_conn"].fetchmany(*a, **kw)
        want = a[0] if a else kw.get("size", 1)
        if out is None or len(out) < (want or 1):
            self._r_fresh = False
        return out

    def __getattr__(self, name):
        attr = getattr(self._raw, name)
        if _HOOKS["has_con"] is False and name in _HOOKS["factories"]:
            return _gpudb_relation_call(attr, "derive", self)   # DuckDB 1.x: its relation is tagged
        if _MARK_PENDING and name in _RESULT_READS:
            # §3.3: a read of the connection's result. The mark (`_r_fresh`) goes
            # once nothing is left to read: a read to the end, or a partial read
            # that came back short; a partial read that may leave rows keeps it
            def read(*a, **kw):
                out = attr(*a, **kw)
                if name == "fetchone":
                    if out is None:
                        self._r_fresh = False
                elif name == "fetchmany":
                    want = a[0] if a else kw.get("size", 1)
                    if out is None or len(out) < (want or 1):
                        self._r_fresh = False
                elif name in _READS_TO_END:
                    self._r_fresh = False
                return out
            return read
        return attr

    # ---- the statement path ----
    def _on_stale(self, sql: str) -> None:
        self._last.fallback = True
        self._drop_plans()
        (self._root())._ties_ok.clear()   # §4.24: the set is being rebuilt from data that moved
        self._last.detail = ("the data moved under the resident set, so DuckDB answered "
                             "the original and the set is being rebuilt")
        tags = [t for t in (getattr(self, "_last_tags", None) or [self._last.tag]) if t]
        # a joined set: the error does not say which table moved, so every table the
        # statement reads is suspect — the sources' stores go with the set's own
        suspect = list(tags)
        for t in tags:
            st = self._manager.get(t)
            suspect += st.deps if st is not None else []
        # stage B: the table's STORE holds the stale columns — drop it (and every view on it)
        # in the extension, or the next upload would find its lanes "already there"
        _DEVICE[0] += 1                           # the sets are put back in the queue below
        for prefix in {":".join(t.split(":")[:6]) for t in suspect if t.startswith("gpudb:v1:")}:
            self._device_invalidate(prefix)       # a side cursor: the user's result is not touched (§3.3)
            # ... and the store took every view on it, not only this statement's:
            # the manager's sets over that table went with their columns (§5.5)
            self._manager.invalidate(prefix=prefix)
        for tag in suspect:
            self._manager.invalidate(tag)
        for tag in suspect:
            # after every invalidation, or one set's would put a sibling's dependent back
            # to stale. The recipe is not touched here: what the next upload must fetch
            # depends on what the store holds now, which the next sighting works out.
            self._manager.requeue(tag)

    # statements that change data but never what a name means: everything else a
    # wrapper connection runs (DDL, ATTACH, LOAD, PRAGMA, an unclassified SET, a
    # transaction's end, register, a foreign write) moves the catalog generation
    _CATALOG_NEUTRAL = ("INSERT", "UPDATE", "DELETE", "COPY", "ANALYZE", "VACUUM", "append", "BEGIN")

    def _invalidate_names(self, why: str, names) -> None:
        """§5.2: a statement that can change what a NAME binds to, and no table's
        data. Every decision of the family goes (`_bump_catalog`); a resident set
        stays — its data has not moved — unless an object of its table's name was
        created or dropped, which a relation built earlier re-binds to when it
        is read (measured on 1.5.6, 2.0.0, 2.0.1: a native relation reads a temp
        table created under its table's name after it): those sets go, so the
        relation's guard trips instead of answering from the old table."""
        self._bump_catalog()
        self._catalog_after = True
        self._resnap_after = True
        if names:
            self._drop_sets_named(names)
        self._log(f"{why}: what names mean may have changed — decisions dropped, resident data kept")

    def _drop_sets_named(self, names) -> None:
        """Drop the resident sets over tables called one of `names` ('*': all),
        in the manager and in the extension; a join result uploaded as one set
        reads several tables, so it goes whenever any set does."""
        names = {n for n in names if n}
        tags = list(self._manager._sets) if hasattr(self._manager, "_sets") else []
        if "*" in names:
            hit = tags
        else:
            hit = [t for t in tags if t.startswith("gpudb:v1:") and len(t.split(":")) > 5
                   and (t.split(":")[4].lower() in names or t.split(":")[4] in names)]
            if hit:
                hit += [t for t in tags if ":joinu-" in t]
        if not hit:
            return
        if "*" in names:
            prefixes = {None}
        else:
            prefixes = {":".join(t.split(":")[:6]) for t in hit}
        for p in prefixes:
            if p is None:
                self._manager.invalidate(None)
                self._device_invalidate("gpudb:v1")
            else:
                self._manager.invalidate(prefix=p)
                self._device_invalidate(p)

    def _invalidate_all(self, why: str) -> None:
        # §4.4: a packed decision's set is named after its bounds; the decisions go
        # below (_bump_catalog / _drop_local_caches), so their sets are collected
        # first and released at the end, once the manager has marked them stale
        packed = self._packed_of(self._cache.values())
        # a decision reads the data too (selectivity, uniqueness, statistics): what
        # the writer decides again, a fresh cursor must not adopt the old form of
        self._root()._shared.clear()
        self._root()._shared_flat.clear()
        if why not in self._CATALOG_NEUTRAL:
            self._bump_catalog()
            self._catalog_after = True
        self._resnap_after = True                 # the file changes when THIS write commits: not foreign
        if why in ("ATTACH", "DETACH"):
            self._refresh_after = True
        self._manager.invalidate(None)
        self.__dict__.get("_route_failures", {}).clear()
        root = self._root()
        root._write_seq = getattr(root, "_write_seq", 0) + 1     # decisions that read zone-map bounds re-take
        (self._root())._ties_ok.clear()   # §4.24: the data may tie now where it did not
        # the estimate's lane widths are read from the table's statistics, and
        # a write can widen a column's range — a stale range under-estimates a
        # set, which is the one direction an admission bound may not be wrong in
        getattr(self._root(), "_range_cache", {}).clear()
        self._drop_local_caches()
        self._device_invalidate()                 # a side cursor, and only when something can be resident (§3.3)
        self._release_sets(packed)

    def _drop_local_caches(self) -> None:
        """What THIS connection decided or learnt under the catalog and the
        settings as they were. A sibling runs it for itself when a setting
        moves under it (§5.11)."""
        packed = self._packed_of(self._cache.values())
        self._drop_plans()
        self._cache.clear()
        self.__dict__.get("_route_failures", {}).clear()
        self._nested_cache.clear()
        self._flat_cache.clear()
        self._unique_cache.clear()
        self._expr_types.clear()
        self._expr_feats.clear()
        self._big_tables = None
        self._view_catalog = None
        self._flat_views.clear()
        (self._root())._ties_ok.clear()   # §4.24: verdicts on rendered texts that are re-rendered
        # §5.11: what a function name means here (a TEMP macro, a registered
        # function) is read again before the next lane is judged
        self._function_stability = None
        self._mixed_overloads = {}
        # §4.4: the packed sets only these decisions named (one still resident or
        # uploading is left: it is valid for whichever decision reads it)
        self._release_sets(packed)

    def _bump_catalog(self) -> None:
        """Something may have changed what a name means — a function, a macro,
        a table, a type — for this connection or for every connection of the
        database: every member of the family forgets what it decided and read
        from the catalog before its next decision (`_ensure_catalog`)."""
        root = self._root()
        root._shared.clear()
        root._shared_flat.clear()
        root._catalog_gen += 1
        self._catalog_seen = root._catalog_gen
        self._drop_local_caches()

    def _ensure_catalog(self) -> None:
        root = self._root()
        if self._catalog_seen != root._catalog_gen:
            self._catalog_seen = root._catalog_gen
            self._drop_local_caches()

    def _refresh_big_tables(self) -> set:
        """Tables whose estimated size is at or above the floor: only a
        statement naming one of them is ever split, parsed or cached, so a
        statement over a small table costs the wrapper two regex matches."""
        self._learn()
        try:
            rows = self._raw.execute(
                "SELECT table_name FROM duckdb_tables() WHERE NOT internal AND NOT temporary "
                "AND estimated_size >= ?", [self._floor_rows]).fetchall()
            # built whole before it is kept: an interrupt (or a result still being
            # read, §3.3) between the two reads must not leave the tables without
            # the views that stand for them
            big = {r[0] for r in rows}
            # a view whose definition names a big table stands for it (§4.20)
            vc = _views.ViewCatalog(self._raw)
            for vname, (body, _cols) in vc.views.items():
                if any(re.search(r"(?<![A-Za-z0-9_])" + re.escape(t) + r"(?![A-Za-z0-9_])", body, re.I)
                       for t in list(big)):
                    big.add(vname)
            self._big_tables, self._view_catalog = big, vc
        except Exception:
            _interrupt.raise_if_interrupt()
            self._big_tables = set()
        return self._big_tables

    def _names_view(self, sql: str) -> bool:
        vc = getattr(self, "_view_catalog", None)
        if vc is None:
            self._learn()
            vc = self._view_catalog = _views.ViewCatalog(self._raw)
        return any(re.search(r"(?<![A-Za-z0-9_])" + re.escape(v) + r"(?![A-Za-z0-9_])", sql, re.I) for v in vc.views)

    def _names_big_table(self, sql: str) -> bool:
        """Does the statement name a table at or above the floor — anywhere
        (FROM a, b / JOIN b / a subquery), not only right after the first
        FROM? A word match: a false positive only costs one parse."""
        big = self._big_tables if self._big_tables is not None else self._refresh_big_tables()
        if not big:
            return False
        rx = getattr(self, "_big_tables_rx", None)
        if rx is None or rx[0] is not big:
            pat = "|".join(re.escape(t) for t in sorted(big, key=len, reverse=True))
            rx = (big, re.compile(r'(?<![A-Za-z0-9_])(?:' + pat + r')(?![A-Za-z0-9_])', re.IGNORECASE))
            self._big_tables_rx = rx
        return rx[1].search(sql) is not None

    # ---- cached plans: DuckDB plans a rewritten statement once, not per run ----
    _MAX_PLANS = 48

    def _planned(self, sql: str) -> str:
        """`EXECUTE <name>` for a rewritten statement DuckDB has already
        planned, or the text itself the first time it is seen.

        DuckDB is handed the rewritten statement as TEXT on every run, so it
        parses, binds and optimises two or three relations every time, while
        the text of a warm template is byte-identical run to run. A statement
        that comes back is PREPAREd once and EXECUTEd after that.

        What a plan may never do is freeze the answer, and it does not: the
        staleness guard is a volatile scalar over a live `count(*)` of the base
        table, so it runs inside the plan on every execution (a write behind a
        prepared plan still raises GPUDB_STALE), the table function's `init`
        runs again and re-acquires the set, and DuckDB re-binds a prepared
        statement when the catalog moves under it (DDL, a view redefinition).
        What it does NOT re-bind is a session setting or a name resolution, so
        the plans die wherever a decision dies — `_invalidate_all` (every
        non-SELECT the wrapper sees: DDL, DML, SET, ATTACH, a transaction, a
        foreign write), `_refresh_settings`, `_on_stale` and
        `_on_rewrite_error`.

        The first sighting of a rendered text runs as text: a statement whose
        literals change on every execution renders a new text every time, and
        preparing each one would be pure loss."""
        with self._plan_mu:
            name = self._plans.get(sql)
            if name is not None:
                return "EXECUTE " + name
            if sql not in self._plan_seen:
                if len(self._plan_seen) > self._MAX_PLANS:
                    self._plan_seen.clear()
                self._plan_seen[sql] = True
                return sql
            # A name is never reused for a different statement — two threads on
            # one connection must not be able to EXECUTE each other's plan. Old
            # names are deallocated, and a thread that reaches a name a moment
            # after it was deallocated gets an error, which execute() answers
            # natively like any other error from a rewritten statement.
            self._plan_seq += 1
            # A user's prepared statement is never replaced by this PREPARE nor
            # removed by its DEALLOCATE: the name carries a random token per
            # connection, so it is not a name anyone types (`gpudb_plan_1` was:
            # a user's `PREPARE gpudb_plan_2` was overwritten here and then
            # deallocated). Every PREPARE / DEALLOCATE / EXECUTE the user runs
            # is a non-SELECT and drops these plans before it runs.
            token = self.__dict__.get("_plan_token")
            if token is None:
                token = self._plan_token = secrets.token_hex(6)
            name = "gpudb_plan_%s_%d" % (token, self._plan_seq)
            self._settle_deallocs()
            try:
                self._raw.execute("PREPARE " + name + " AS " + sql)
            except duckdb.Error as e:
                _interrupt.raise_if_interrupt()
                self._log(f"plan cache: {str(e).splitlines()[0][:120]}")
                return sql
            self._plans[sql] = name
            if len(self._plans) > self._MAX_PLANS:
                old = next(iter(self._plans))
                self._deallocate([self._plans.pop(old)])
            return "EXECUTE " + name

    def _deallocate(self, names) -> None:
        """A plan is the user's connection's, so it can only be dropped there —
        and a DEALLOCATE there replaces the result the user is reading. The names
        are kept and dropped by the next PREPARE (`_planned`), which runs on that
        connection just before a statement of the user's anyway (§3.3). A name is
        never reused, so a plan waiting to be dropped is never EXECUTEd."""
        if names:
            self._owed_deallocs.extend(names)

    def _settle_deallocs(self) -> None:
        names = self._owed_deallocs
        if not names:
            return
        try:
            self._raw.execute("; ".join("DEALLOCATE " + n for n in names))
        except duckdb.Error:
            _interrupt.raise_if_interrupt()
            pass
        del names[:]

    def _settle_for_listing(self) -> None:
        """The plans owed a DEALLOCATE are dropped now, not by the next PREPARE,
        when the statement about to run lists the prepared statements — even in
        a transaction or beside a pending result (measured on 1.5.6, 2.0.0,
        2.0.1: a DEALLOCATE never aborts a transaction, whether the name exists
        or not). execute(): the user's statement replaces the connection's
        result anyway. sql() on 2.0: as a relation statement, which leaves a
        finished result in place and is refused beside one still streaming —
        a read of the user's relation would be refused there too. sql() on 1.5,
        where a relation statement drops what is pending: at the read of the
        relation handed back, which drops it natively (`_RelationRead`)."""
        if not self._owed_deallocs:
            return
        if not self._lazy:
            self._settle_deallocs()
        elif _MARK_PENDING:
            self._settle_at_read = True
        else:
            names = self._owed_deallocs
            while names:
                try:
                    self._raw.sql("DEALLOCATE " + names[0])
                except duckdb.Error as e:
                    _interrupt.raise_if_interrupt()
                    if type(e).__name__ == "ResourceInUseException":
                        return
                del names[0]

    def _drop_plans(self) -> None:
        """Every cached plan goes: the statements it was built on are being
        re-decided, and a plan DuckDB does not re-bind by itself (a session
        setting, a name resolution) would otherwise outlive its decision."""
        with self._plan_mu:
            names = list(self._plans.values())
            self._plans.clear()
            self._plan_seen.clear()
        self._deallocate(names)

    def _route(self, query: Any, parameters) -> Any:
        """Return the SQL to run in place of `query`, and leave
        `last_rewrite()` describing the decision — including its `detail`,
        which the body fills in where it knows better and `_detail()`
        composes from the decision otherwise."""
        self._r_streams = True                  # until the statement's type says otherwise
        # the text lowered once, for the substring tests below and in _route_body:
        # a case-insensitive regex search costs per character, on every statement
        # (~32 µs over 10 KB against ~7 for lower() and `in`), and lower() maps
        # nothing else onto the ASCII letters these names are spelled with
        ql = self._query_lower = query.lower() if isinstance(query, str) else ""
        self._query_lower_of = query
        if "gpu_" in ql:
            _DEVICE[0] += 1                     # a gpu_ call by hand may upload a set (§5.4)
        fkey = (query, self._settings_key) if isinstance(query, str) else None
        failures = self.__dict__.setdefault("_route_failures", {})
        if fkey is not None and fkey in failures:
            # this statement's routing raised before, and nothing has been invalidated
            # since: the same raise again would only cost a decision per execution
            self._last = LastRewrite(statement=query, reason="error", detail=failures[fkey])
            self._timing_decision = self._detail_decision = None
            self._last_tags = []
            return query
        self._stmt_vals = {}
        self._settings_ms = 0.0
        try:
            try:
                out = self._route_body(query, parameters)
            except _SettingsMoved:
                # §5.11: a setting this statement's decision depends on moved where the
                # family did not see it (another connection, SET GLOBAL, RESET,
                # `con._raw`): what was decided under the old values goes, and the
                # statement is decided again under the values this read found. The
                # second pass reads nothing new for the names already read, so it
                # cannot find them moved again.
                self._log("settings: a setting moved behind the wrapper — the statement is decided again")
                self._refresh_settings()
                self._prune_decisions()
                self._bump_generation()
                out = self._route_body(query, parameters)
        except Exception as e:
            _interrupt.raise_if_interrupt()
            # Deciding is the wrapper's business, never the user's: whatever raised
            # on the way (a renderer, a probe, a catalog or settings read that does
            # not bind under the session's settings, a tree it did not expect), the
            # statement runs on DuckDB as written. An interrupt stays an interrupt,
            # and so does a second _SettingsMoved (it cannot happen: the retry reads
            # nothing new), which must never pass for a decline.
            if _is_interrupt(e) or isinstance(e, _SettingsMoved):
                raise
            self._log(f"routing raised, the statement runs native: {type(e).__name__}: {str(e)[:160]}")
            read_only = isinstance(query, str) and ";" not in query and bool(_SELECT_START_RE.match(query))
            if not read_only:
                # The statement may write, and the raise may have come before the
                # resident sets were dropped for it: drop them now, or fail the
                # statement — never run a write with sets that may go stale behind it.
                try:
                    self._invalidate_all("the wrapper raised while routing")
                except Exception:
                    _interrupt.raise_if_interrupt()
                    raise e
            why = (f"the wrapper raised while deciding ({type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}); "
                   "DuckDB answered the statement")
            if fkey is not None and read_only:
                if len(failures) > 256:
                    failures.clear()
                failures[fkey] = why
            self._last = LastRewrite(statement=query if isinstance(query, str) else "", reason="error", detail=why)
            self._timing_decision = None
            self._detail_decision = None
            self._last_tags = []
            return query
        if not self._last.detail:
            try:
                self._last.detail = self._detail()
            except Exception:                       # a diagnostic never fails a statement
                _interrupt.raise_if_interrupt()
                self._last.detail = ""
        return out

    # The sentence behind a reason code that has nothing else to say. Kept
    # here rather than in the shell: the reason is the wrapper's, so its
    # wording is too, and every client reads the same words.
    _REASON_TEXT = {
        "off": "the transparent path is off on this connection",
        "backend": "this build has no GPU backend to rewrite for",
        "transaction": "a transaction is open, so the resident sets cannot be trusted",
        "too_long": f"the statement is longer than the {_MAX_STATEMENT_BYTES} bytes the wrapper parses",
        "params": "the statement takes parameters",
        "multi": "more than one statement in the call",
        "shape": "not a shape the rewrite expresses",
        "manual": "residency is manual and this set was not uploaded by hand",
        "not_found": "the statement's FROM does not resolve to one base table",
        "view": "the name is a view, which has no identity of its own",
        "temp": "the table is temporary",
        "ambiguous": "the name resolves to more than one table",
        "nulls": "a column this path needs carries NULLs",
        "overflow": "the sum can leave the 64-bit range",
        "double": "a DOUBLE this path does not carry",
        "decimal": "a DECIMAL this path does not carry",
        "collation": "a collation other than binary is in force",
        "error": "the rewrite raised while deciding",
        "ties": "the top rows are not ordered uniquely, so the order is DuckDB's to choose",
        "settings": "preserve_identifier_case changes the output names in a way the rewritten statement cannot follow",
        "pending": "a result on this connection may still be read, so DuckDB answers the statement untouched",
        "observed": "profiling or query logging is on, so DuckDB answers the statement untouched",
    }

    def _detail(self) -> str:
        """`last_rewrite()['detail']`: one sentence for a person."""
        last = self._last
        d = getattr(self, "_detail_decision", None)
        if last.fallback and last.error:
            return ("the rewritten statement failed and DuckDB answered the original: "
                    + last.error.splitlines()[0])
        if last.rewritten:
            return self._rewritten_detail(d)
        why = (d.why if d is not None else "") or ""
        reason = last.reason
        if reason in ("not_resident", "memory"):
            base = ("the resident set is not ready yet" if reason == "not_resident"
                    else ("the device would not take the set"
                          if (last.error or "").startswith(DEVICE_ERROR)
                          else "the set does not fit the device-memory budget"))
            first = (last.error or "").splitlines()[0] if last.error else ""
            return f"{base}: {first}" if first else base
        if reason == "error" and why:
            # the decision's own sentence already says what raised and when;
            # prefixing it with 'the rewrite raised while deciding' would say
            # the opposite of the truth for a statement that raised at
            # EXECUTION
            return why
        text = self._REASON_TEXT.get(reason, "")
        if reason == "backend" and getattr(self, "_backend_note", ""):
            text = self._backend_note        # absent, or older than this client
        if why and text:
            return f"{text}: {why}"
        return why or text

    def _rewritten_detail(self, d: Optional["Decision"]) -> str:
        """Which path a rewritten statement took."""
        if self._last.engine == "nested":
            n = len([t for t in self._last_tags if t])
            note = getattr(self, "_last_inner_note", "")
            return (f"a rewritable SELECT inside the statement runs on the device "
                    f"({n} resident set{'' if n == 1 else 's'}); the rest stays DuckDB's"
                    + (f" — {note}" if note else ""))
        if d is None:
            return "the resident exact path"
        if d.join is not None:
            path = ("a key join whose result is uploaded as one set" if ":joinu-" in (d.tag or "")
                    else "a key join materialised on the device")
        elif d.plan is not None and getattr(d.plan, "no_key", False):
            path = "the global masked aggregate — no GROUP BY, one pass, one row"
        else:
            path = "the resident GROUP BY"
        if d.wrap is not None:
            path += ", with DuckDB evaluating the expressions over its aggregates"
        if d.why:
            path += f" — {d.why}"
        return path

    def _route_body(self, query: Any, parameters) -> Any:
        self._last = LastRewrite(statement=query if isinstance(query, str) else "")
        self._last_plannable = False
        self._timing_decision = None
        self._detail_decision = None
        self._last_tags = []
        self._last_inner_note = ""
        self._uploaded_now = False
        self._relation_write_check()
        ql = (self.__dict__["_query_lower"] if self.__dict__.get("_query_lower_of") is query else
              query.lower() if isinstance(query, str) else "")
        if (self._plans or self._owed_deallocs) and isinstance(query, str) and \
                "prepared_statements" in ql:
            # a statement that reads the prepared-statement catalog sees the
            # user's own statements only: this connection's plans go first, and
            # are prepared again by later runs
            self._drop_plans()
            self._settle_for_listing()
        if not isinstance(query, str):
            self._last.reason = "shape"
            return query
        self._observer_stmt = False
        # every text the pattern matches names `profil…` or `…logging`: the search
        # (which tries its alternation at every character) runs only then
        if ("profil" in ql or "logging" in ql) and _OBSERVER_RE.search(query):
            self._note_observers(query)
            # the statement itself turns profiling / logging on or off: nothing of
            # the wrapper's may run right before it either (`_scan_all_frames`)
            self._observer_stmt = True
        # Fast path (rule 1 for statements that can never be rewritten): a
        # single SELECT-looking statement that does not name a table above
        # the floor, or has no GROUP BY, is passed through untouched — no
        # split, no parse, no cache. A statement that starts with SELECT/FROM/
        # VALUES and carries no ';' cannot be DML (a CTE prefix can, so WITH
        # takes the full path), so nothing is invalidated either.
        if ";" not in query and _SELECT_START_RE.match(query):
            if self._big_tables is None or self.__dict__.get("_view_catalog") is None:
                # the catalog is read below, on the user's connection (§3.3): not
                # for a statement that may run nothing there; not inside a
                # transaction, where nothing is rewritten and a read that failed
                # would abort the user's transaction; and only once the text is
                # known to parse — a statement DuckDB cannot parse leaves the
                # user's result where it is (2.0)
                if self._hold:
                    return self._held(query)
                if self._tx_open:
                    return self._declined(query, "transaction")
                if self._split_of(query) is None:
                    self._last.reason = "error"
                    return query
            big = self._names_big_table(query)
            # a view stands for its definition: the aggregate may be inside it (§4.20)
            sg = getattr(self, "_global", False)
            agg = _maybe_aggregate(query, sg, ql)     # two DOTALL regexes over the text: run once
            if not big or (not agg and not self._names_view(query)):
                self._last.reason = "threshold" if agg else "shape"
                self._last.detail = (
                    f"the statement names no table at or above the {self._floor_rows}-row floor"
                    if not big else "no GROUP BY and no aggregate the rewrite reads")
                return query
        # DuckDB's splitter is a round trip, and what it answers depends on the
        # text alone — so the same text is split once (§5.2 is unchanged: every
        # statement is still classified, and a non-SELECT still invalidates
        # before it runs)
        stmts = self._split_of(query)
        if stmts is None:
            self._last.reason = "error"
            return query
        # §3.3: what the statement leaves for the user to read. DuckDB answers a
        # string with its last statement's result.
        self._r_streams = not stmts or stmts[-1].type not in _MATERIALISED_TYPES
        # a plain EXPLAIN runs nothing; an EXPLAIN ANALYZE runs what it explains
        non_select = [s for s in stmts if not (_classify.is_select(s) or
                                               (_classify.is_explain(s) and not _classify.strip_explain(s.query)[0]
                                                .upper().rstrip().endswith("ANALYZE")))]
        tx_before = self._tx_open
        for s in non_select:
            if s.type in ("SET", "VARIABLE_SET", "PRAGMA", "RESET"):
                self._scan_all = None           # python_scan_all_frames may move: read again once it has run
                self._scan_all_once = True
            if _classify.is_transaction(s):
                self._tx_open = _classify.transaction_opens(s)
            if s.type == "CREATE" and _TEMP_RE.search(s.query or ""):
                self._private = True
            kind = self._set_kind(s) if s.type in ("SET", "PRAGMA") else None
            if kind is not None:
                # §5.11: a SET that can change no resident data and no decision drops
                # nothing; one of the settings decisions carry drops only what
                # depends on it, at the next statement that reads it
                self._on_set(kind, s.query)
                continue
            if _classify.is_transaction(s):
                eff, objs = "data", set()
            else:
                eff, objs = _classify.effect(self._raw, s)
            if eff in ("nothing", "names") and self._foreign_write_seen():
                # the file snapshot is about to be retaken after this statement (it
                # may write the file itself: a CHECKPOINT, an index, a catalog
                # entry): a write by another connection before it is looked for first
                self._invalidate_all("foreign write")
                self._resnap_after = True
                continue
            if eff == "nothing":
                # §5.2: no row, no name, no setting a decision reads moves; the
                # database file may (a CHECKPOINT, an index), by this connection
                self._resnap_after = True
                continue
            if eff == "names":
                self._invalidate_names(s.type, objs)
            else:
                # a BEGIN changes no name's meaning (its COMMIT / ROLLBACK does)
                why = "BEGIN" if _classify.is_transaction(s) and self._tx_open else s.type
                root = self._root()
                if why in self._CATALOG_NEUTRAL and root._learned_at == root._learn_seq and _DEVICE[0] == _DEVICE[1]:
                    # §3.3: no member of the family has decided or read anything since it
                    # last dropped everything, and nothing can be resident: there is
                    # nothing to drop. What the write still changes is this
                    # connection's view of which tables are above the floor, the file
                    # snapshot (its own write is not a foreign one) and the sequence
                    # decisions on zone-map bounds are checked against.
                    self._big_tables = None
                    self._resnap_after = True
                    root._write_seq = getattr(root, "_write_seq", 0) + 1
                    self.__dict__.get("_route_failures", {}).clear()
                else:
                    seq = root._learn_seq
                    self._invalidate_all(why)
                    if why in self._CATALOG_NEUTRAL:
                        root._learned_at = seq
            if s.type in ("SET", "VARIABLE_SET", "ATTACH", "DETACH", "PRAGMA", "LOAD"):
                self._refresh_after = True      # settings change when it has RUN
                self._bump_after = self._bump_after or self._family_visible(s.query)
        if self._owed_deallocs and not (self._lazy or self._hold or self._tx_open or tx_before):
            # the text parses, and execute() is about to replace the user's result
            # with its own: the plans owed a DEALLOCATE go first (§3.3) — never
            # inside a transaction, where one that failed would abort it
            self._settle_deallocs()
        if not self._transparent:
            self._last.reason = "off"
            return query
        if len(stmts) != 1:
            self._last.reason = "multi" if stmts else "shape"
            return query
        if parameters:
            self._last.reason = "params"
            return query
        stmt = stmts[0]
        prefix, inner = "", stmt.query
        if _classify.is_explain(stmt):
            prefix, inner = _classify.strip_explain(stmt.query)
            if prefix is None:
                self._last.reason = "shape"
                return query
        elif not _classify.is_select(stmt):
            self._last.reason = "shape"
            return query
        if self._hold:
            return self._held(query)
        rewritten = self._rewrite_select(inner)
        if rewritten is None:
            return query
        return prefix + rewritten

    def _split_of(self, query: str):
        """DuckDB's split of `query` (§5.2), once per text. `extract_statements`
        parses and runs nothing, so the user's result stays where it is
        (measured on 1.5.6, 2.0.0, 2.0.1)."""
        stmts = self._split_cache.get(query, False)
        if stmts is False:
            stmts = _classify.split(self.__dict__["_raw_conn"], query)
            if len(self._split_cache) > 256:
                self._split_cache.clear()
            self._split_cache[query] = stmts
        return stmts

    # why a statement may not run anything of the wrapper's on the user's connection
    _HOLD_TEXT = {
        "pending": ("a result of an earlier statement on this connection may still be read, and anything the "
                    "wrapper ran first would discard it, so DuckDB answers the statement untouched (on DuckDB "
                    "1.5: read that result to its end, run another statement with execute(), or read any "
                    "relation sql() returned on this connection, and sql() reaches the device again)"),
        "observed": ("profiling or query logging is on for this connection, and the wrapper's own queries would "
                     "appear in it, so DuckDB answers the statement untouched"),
    }

    def _held(self, query: str) -> str:
        self._last.reason = self._hold
        self._last.detail = self._HOLD_TEXT.get(self._hold, "")
        return query

    def _declined(self, query: str, reason: str) -> str:
        self._last.reason = reason
        return query

    def _note_observers(self, text: str) -> None:
        """§3.3: a statement that turns profiling (this connection's) or query
        logging (the database's) on or off, in the order the text gives them.
        Profiling and logging record what ran; while either is on, a statement
        is handed to DuckDB untouched (`_hold` 'observed')."""
        root = self._root()
        for m in _OBSERVER_RE.finditer(text):
            name = (m.group("name") or "").lower()
            fn = (m.group("fn") or "").lower()
            verb = (m.group("verb") or "").upper()
            value = (m.group("value") or "").lower()
            off_value = re.search(r"'?(false|0|off|default)$", value.strip()) is not None
            if name.startswith("disable_profil") or (name.startswith("enable_profil") and (verb == "RESET" or
                                                                                         value.strip().endswith("default"))):
                self._profiling = False
            elif name.startswith("enable_profil"):
                self._profiling = True
            elif fn == "disable_logging" or (name == "enable_logging" and (verb == "RESET" or off_value)):
                root._logging = False
            elif fn == "enable_logging" or name == "enable_logging":
                root._logging = True

    def _learn(self) -> None:
        """Something a write would have to drop is about to be learnt (§3.3)."""
        self._root()._learn_seq += 1

    def _rewrite_select(self, sql: str) -> Optional[str]:
        self._learn()
        if self._tx_open:
            self._last.reason = "transaction"
            return None
        if getattr(self._root(), "_shared_memory", False):     # a cursor's cursor too
            # §5.9: `duckdb.connect(':memory:name')` anywhere in the process
            # opens THIS database, and its writes leave no trace the wrapper can
            # read — no file moves, and a plain connection's UPDATE keeps the
            # row count the guard compares. Nothing is rewritten here.
            self._last.reason = "off"
            self._last.detail = ("a named in-memory database (':memory:<name>') can be written by any "
                                 "connection in the process without a trace the wrapper can read, so "
                                 "DuckDB answers every statement on it")
            return None
        if self._backend in ("", "CPU"):
            self._last.reason = "backend"
            return None
        if len(sql) > _MAX_STATEMENT_BYTES:
            self._last.reason = "too_long"
            return None
        if not _maybe_aggregate(sql, getattr(self, "_global", False)) and not self._names_view(sql):   # a view may hold the aggregate (§4.20)
            self._last.reason = "shape"
            return None
        out = self._rewrite_text(sql)
        # the statement as a whole is not a transparent shape (or reads a CTE / view /
        # derived table, which has no identity of its own): a SELECT inside it may be
        if out is None and getattr(self, "_exact", False) and \
                self._last.reason in ("shape", "not_found", "view", "temp", "ambiguous", "double", "decimal"):
            whole = self._last.reason
            # the nested pass walks the statement with its views spliced in (§4.20): a view's
            # GROUP BY is a rewritable SELECT like any derived table's
            out = self._rewrite_nested(self._inline_views(sql) if self._names_view(sql) else sql)
            if out is None and self._last.reason == "shape":
                self._last.reason = whole
        return out

    # ---- nested rewriting (§4.14): subqueries, derived tables and CTEs that are rewritable themselves ----
    _AGG_NAMES = ("sum", "count", "count_star", "min", "max", "avg")

    @classmethod
    def _is_aggregate_select(cls, node) -> bool:
        if not isinstance(node, dict) or node.get("type") != "SELECT_NODE":
            return False
        if node.get("group_expressions"):
            return True
        def has_agg(e):
            if isinstance(e, dict):
                if e.get("class") == "FUNCTION" and (e.get("function_name") or "").lower() in cls._AGG_NAMES:
                    return True
                return any(has_agg(v) for k, v in e.items() if k != "subquery")
            if isinstance(e, list):
                return any(has_agg(v) for v in e)
            return False
        return has_agg(node.get("select_list") or [])

    def _consumer_rows(self, sql: str) -> Optional[int]:
        """§4.23: how many rows the whole statement returns — what an inner
        GROUP BY's groups are reduced to before anything reaches the client.
        One native count over the statement, once per statement text, and only
        when an output-size bound declined an inner statement that the inner
        bounds could admit."""
        try:
            n = int(_one(self._raw.execute("SELECT count(*) FROM (" + sql + ")"))[0])
        except Exception as e:
            _interrupt.raise_if_interrupt()
            self._log(f"consumer row count failed: {str(e).splitlines()[0][:120]}")
            return None
        self._log(f"the statement around the declined GROUP BY returns {n} row(s)")
        return n

    def _rewrite_nested(self, sql: str) -> Optional[str]:
        """The statement as a whole is not a transparent shape, but a SELECT
        inside it may be: `o_orderkey IN (SELECT l_orderkey FROM lineitem GROUP
        BY l_orderkey HAVING sum(l_quantity) > 300)`, a derived table, a CTE, a
        scalar subquery. Each such SELECT is rewritten on its own (its own
        decision, thresholds, residency and guards) and spliced back; the
        outer statement stays DuckDB's. A correlated subquery does not bind on
        its own and declines by itself."""
        key = (sql, self._settings_key)
        entry = self._nested_cache.get(key)
        if isinstance(entry, tuple):            # declined, and the bound that did it is worth saying
            self._last.reason, self._last.detail = entry
            return None
        if entry is False:
            self._last.reason = "shape"
            return None
        first = entry is None
        if first:
            try:
                tree = json.loads(self._serialize(sql))
            except Exception:
                _interrupt.raise_if_interrupt()
                self._nested_cache[key] = False
                return None
            stmts = tree.get("statements") or []
            if len(stmts) != 1:
                self._nested_cache[key] = False
                self._last.reason = "shape"
                return None

            def walk(e, path, top, inner_out, subs, relaxable, bounded):
                if isinstance(e, dict):
                    if not top and self._is_aggregate_select(e):
                        try:
                            sub_sql = self._deserialize(json.dumps(
                                {"error": False, "statements": [{"node": e, "named_param_map": []}]}))
                        except Exception:
                            _interrupt.raise_if_interrupt()
                            sub_sql = None
                        if sub_sql:
                            self._rewrite_text(sub_sql, inner_out=inner_out)
                            if self._last.rewritten or self._last.reason == "not_resident":
                                subs.append((list(path), sub_sql))
                                return                      # rewritten as a whole: do not descend
                            sd = getattr(self, "_detail_decision", None)
                            if self._last.reason == "threshold" and sd is not None:
                                # the log tail is not the reason: a SELECT inside the
                                # statement was rewritable and a BOUND declined it
                                bounded.append(sd.why or "")
                                if sd.inner_relaxable:
                                    relaxable.append(sub_sql)
                    for k, v in e.items():
                        walk(v, path + [k], False, inner_out, subs, relaxable, bounded)
                elif isinstance(e, list):
                    for i, v in enumerate(e):
                        walk(v, path + [i], False, inner_out, subs, relaxable, bounded)

            subs: List[Tuple[list, str]] = []
            relaxable: List[str] = []
            bounded: List[str] = []
            root, path0 = stmts[0].get("node"), ["statements", 0, "node"]
            walk(root, path0, True, None, subs, relaxable, bounded)
            inner_out = None
            if relaxable:
                # §4.23: an aggregate inside this statement was declined by an
                # output-size bound that was swept on statements whose groups
                # the CLIENT materialises. These groups do not go to the
                # client — DuckDB reads them out of the table function and
                # consumes them. How much is left when it has? One native
                # count over the whole statement, once per statement text.
                inner_out = self._consumer_rows(sql)
                if inner_out is not None:
                    subs2: List[Tuple[list, str]] = []
                    walk(root, path0, True, inner_out, subs2, [], [])
                    if len(subs2) > len(subs):
                        subs = subs2
                    else:
                        inner_out = None
            if not subs or len(self._nested_cache) > 512:
                self._last = LastRewrite(statement=sql, reason="shape")
                if bounded:
                    self._last.reason = "threshold"
                    self._last.detail = (bounded[0] or
                                         "a rewritable SELECT inside the statement was declined by a bound")
                    self._nested_cache[key] = (self._last.reason, self._last.detail)
                else:
                    self._nested_cache[key] = False
                return None
            entry = {"tree": tree, "subs": subs, "final": {}, "inner_out": inner_out,
                     "decision": Decision(True, form="nested")}
            self._nested_cache[key] = entry
        d = entry["decision"]
        if not d.rewritten:
            self._last = LastRewrite(statement=sql, reason=d.reason or "threshold")
            return None
        outs, tags, pending, notes = [], [], False, []
        for _path, sub_sql in entry["subs"]:
            o = self._rewrite_text(sub_sql, inner_out=entry.get("inner_out"))
            if o is None:
                pending = pending or self._last.reason == "not_resident"
                outs.append(None)
            else:
                outs.append(o)
                tags.append(self._last.tag)
                sd = getattr(self, "_detail_decision", None)
                if sd is not None and sd.why:
                    notes.append(sd.why)
        self._last_inner_note = notes[0] if notes else ""
        self._last = LastRewrite(statement=sql)
        self._timing_decision = None
        self._last_decision = None
        self._detail_decision = d        # the nested statement's own decision, not a sub-statement's
        if not any(outs):
            self._last.reason = "not_resident" if pending else "threshold"
            if pending:
                self._timing_decision = d            # its native runs are this statement's native time
            return None
        fkey = tuple(outs)
        final = entry["final"].get(fkey)
        if final is None:
            try:
                tree = json.loads(json.dumps(entry["tree"]))
                for (path, _sub_sql), o in zip(entry["subs"], outs):
                    if o is None:
                        continue
                    node = json.loads(self._serialize(o))["statements"][0]["node"]
                    holder = tree
                    for k in path[:-1]:
                        holder = holder[k]
                    holder[path[-1]] = node
                final = self._deserialize(json.dumps(tree))
                want = self._describe(sql)
                have = self._describe(final)
                if want != have:
                    raise ValueError(f"names / types changed: {want} -> {have}")
            except Exception as e:
                _interrupt.raise_if_interrupt()
                self._log(f"nested rewrite failed: {str(e)[:160]}")
                if isinstance(e, duckdb.CatalogException):
                    # a name the statement reads is not a table here — a Python
                    # object DuckDB reads from the caller's scope (§3.3)
                    self._last.reason = "not_found"
                    self._last.detail = ("a SELECT inside the statement is rewritable, but DuckDB does not "
                                         "bind the whole statement on its own (" + str(e).splitlines()[0][:160]
                                         + "); it answers it as written")
                    self._nested_cache[key] = (self._last.reason, self._last.detail)
                    return None
                self._nested_cache[key] = False
                self._last.reason = "shape"
                return None
            if len(entry["final"]) < 32:
                entry["final"][fkey] = final
        self._timing_decision = d
        self._last.rewritten = True
        self._last.form = "nested"
        self._last.tag = tags[0] if tags else ""
        self._last_tags = tags
        self._last.engine = "nested"
        self._last_plannable = False             # the outer part is the user's text (§5.11)
        self._last.sql = final
        return final

    def _folded(self, sql: str) -> str:
        """§4.16: the statement with select-project-join derived tables folded
        into it — what the rewrite decides on and builds from. The original
        text is what runs when the rewrite declines."""
        flat = self._flat_cache.get(sql)
        if flat is not None and sql in self._flat_views and not self._views_unchanged(self._flat_views[sql]):
            # a view the statement uses was redefined (any connection): rebuild from the new definition
            self._flat_cache.pop(sql, None); self._flat_views.pop(sql, None)
            self._view_catalog = None
            self._cache.pop((self._normalise(flat)[0], ""), None)
            flat = None
        if flat is None:
            flat = self._inline_ctes(self._inline_views(sql))
            sql_v = flat
            if "(" in flat or flat.lstrip()[:4].upper() == "WITH":
                try:
                    folded = None
                    tree = self._serialize(sql_v)
                    seen_cols: Dict[tuple, object] = {}

                    def columns_of(bt):
                        # a join arm's table, asked only when an outer alias names a
                        # column the arm does not show (§6): could the table's own
                        # column take that name over once the arm is folded?
                        key = (bt.get("catalog_name") or "", bt.get("schema_name") or "", bt.get("table_name") or "")
                        if key not in seen_cols:
                            ident, _why = self._resolve_table(*key)
                            seen_cols[key] = (None if ident is None else
                                              {_rewrite.ident_fold(c) for c in ident.columns})
                        return seen_cols[key]
                    if _flatten.fold(tree, columns_of=columns_of) is not None:     # cheap structural test first
                        want = self._describe(sql_v)
                        folded = _flatten.fold(tree, [w[0] for w in want], columns_of)
                    if folded is not None:
                        cand = self._deserialize(folded)
                        have = self._describe(cand)
                        if want == have:
                            flat = cand
                        else:
                            self._log(f"fold: names / types changed ({want} -> {have}); not folded")
                except Exception as e:
                    _interrupt.raise_if_interrupt()
                    self._log(f"fold failed: {str(e)[:120]}")
            flat = self._normalise_aggs(self._normalise_syntax(flat))
            if len(self._flat_cache) > 1024:
                self._flat_cache.clear()
            self._flat_cache[sql] = flat
            if not self._private:
                shared = self._root()._shared_flat
                if len(shared) > 1024:
                    shared.clear()
                shared[sql] = (flat, dict(self._flat_views[sql]) if sql in self._flat_views else None)
        return flat

    def _inline_views(self, sql: str) -> str:
        """§4.20: views named by the statement become derived tables holding their
        definition — the statement is then a statement over base tables and the
        fold / nested passes apply. Names pinned, names + types verified with
        DESCRIBE; anything else keeps the text."""
        vc = getattr(self, "_view_catalog", None)
        if vc is None:
            vc = self._view_catalog = _views.ViewCatalog(self._raw)
        named = [v for v in vc.views
                 if re.search(r"(?<![A-Za-z0-9_])" + re.escape(v) + r"(?![A-Za-z0-9_])", sql, re.I)]
        if not named:
            return sql
        try:
            want = self._describe(sql)
            out = _views.inline(self._serialize(sql), vc, self._serialize, [w[0] for w in want])
            if out is None:
                return sql
            cand = self._deserialize(out)
            have = self._describe(cand)
            if want == have:
                # remembered so a redefinition of any of these views (from any connection) is noticed
                self._flat_views[sql] = {v: vc.views[v][0] for v in named}
                return cand
            self._log(f"views: names / types changed ({want} -> {have}); left as written")
        except Exception as e:
            _interrupt.raise_if_interrupt()
            self._log(f"views: {str(e)[:120]}")
        return sql

    def _inline_ctes(self, sql: str) -> str:
        """§4.22: a CTE that only projects and joins becomes the derived table it
        is — at every reference, however many — so the fold (§4.16) and the
        nested pass (§4.14) apply. A CTE that aggregates is left in place: the
        nested pass answers it ONCE on the device and DuckDB reuses that result.
        Names pinned, names + types verified with DESCRIBE; anything else keeps
        the text."""
        if "WITH" not in sql.upper():
            return sql
        try:
            tree = self._serialize(sql)
            # `AS MATERIALIZED` has to be read off the TEXT: json_serialize_sql
            # does not round-trip the hint (see _ctes), so the tree cannot say.
            blocked = _ctes.materialized_names(sql)
            if _ctes.inline(tree, self._function_ok, blocked) is None:   # cheap structural test first
                return sql
            want = self._describe(sql)
            out = _ctes.inline(tree, self._function_ok, blocked, [w[0] for w in want])
            if out is None:
                return sql
            cand = self._deserialize(out)
            have = self._describe(cand)
            if want == have:
                return cand
            self._log(f"CTEs: names / types changed ({want} -> {have}); left as written")
        except Exception as e:
            _interrupt.raise_if_interrupt()
            self._log(f"CTEs: {str(e)[:120]}")
        return sql

    def _views_unchanged(self, snapshot: Dict[str, str]) -> bool:
        """One catalog read: do the views a cached statement was built on still have
        the same definition? (~0.2 ms; a view is the one object whose text can change
        under a running session without any table changing.)"""
        try:
            rows = self._raw.execute(
                "SELECT lower(view_name), sql, temporary FROM duckdb_views() WHERE NOT internal "
                "AND (temporary OR database_name = current_database() AND schema_name = current_schema()) "
                "AND lower(view_name) IN (" + ",".join("?" * len(snapshot)) + ")", list(snapshot)).fetchall()
        except Exception:
            _interrupt.raise_if_interrupt()
            return False
        now = {}
        for name, sql, temporary in rows:
            if temporary:
                return False                 # a temporary view of the name now shadows it
            m = _views._CREATE_RE.match(sql or "")
            now[name] = m.group("body") if m else None
        return all(now.get(v) == body for v, body in snapshot.items())

    _SYNTAX_RE = re.compile(r"\b(?:GROUP|ORDER)\s+BY\s+(?:ALL\b|\d|[^;]*?,\s*\d+\s*(?:,|$|\)|ASC|DESC|NULLS|LIMIT|HAVING|OFFSET))"
                            r"|\bSELECT\s+DISTINCT\b|\bRIGHT\s+(?:OUTER\s+)?JOIN\b", re.IGNORECASE)

    def _normalise_syntax(self, sql: str) -> str:
        """§4.21: GROUP BY ALL / ordinals and ORDER BY ALL / ordinals spelled out as
        the select items they stand for. Names pinned, names + types verified."""
        if not self._SYNTAX_RE.search(sql):
            return sql
        try:
            want = self._describe(sql)
            out = _syntax.normalise(self._serialize(sql), [w[0] for w in want])
            if out is None:
                return sql
            cand = self._deserialize(out)
            have = self._describe(cand)
            if want == have:
                return cand
            self._log(f"syntax: names / types changed ({want} -> {have}); left as written")
        except Exception as e:
            _interrupt.raise_if_interrupt()
            self._log(f"syntax: {str(e)[:120]}")
        return sql

    _AGG_SPELLING_RE = re.compile(r"\bFILTER\s*\(|\bcount_if\s*\(|\bbool_(?:and|or)\s*\(", re.IGNORECASE)
    _FILTER_RE = re.compile(r"\bFILTER\s*\(", re.IGNORECASE)

    def _constant_casts(self, value: dict, target: dict) -> bool:
        """Does DuckDB cast this text constant to `target` without error? A
        constant's cast does not depend on the row, so if it succeeds now it
        succeeds on every row (_aggs._never_raises)."""
        tsql = _literals.type_sql(target)
        v = value.get("value")
        if tsql is None or (value.get("type") or {}).get("id") != "VARCHAR" or not isinstance(v, str):
            return False
        try:
            self._raw.execute("SELECT CAST('" + v.replace("'", "''") + "' AS " + tsql + ")").fetchall()
            return True
        except duckdb.Error as e:
            if _is_interrupt(e):
                raise
            return False

    def _normalise_aggs(self, sql: str) -> str:
        """§4.19: FILTER aggregates, count_if and bool_and / bool_or as the
        plain aggregates over a CASE / cast they are equal to. Names are pinned
        and names + types verified with DESCRIBE; anything else keeps the text."""
        if not self._AGG_SPELLING_RE.search(sql):
            return sql
        try:
            want = self._describe(sql)
            # a FILTER becomes a CASE only where the CASE cannot hide an error
            # DuckDB raises (_aggs.filters_cannot_raise, on the bound plan)
            filters_ok = True
            if self._FILTER_RE.search(sql):
                filters_ok = _aggs.filters_cannot_raise(
                    _one(self._raw.execute("SELECT json_serialize_plan(?, optimize := false)", [sql]))[0],
                    self._constant_casts)
            out = _aggs.normalise(self._serialize(sql), [w[0] for w in want], filters_ok)
            if out is None:
                return sql
            cand = self._deserialize(out)
            have = self._describe(cand)
            if want == have:
                return cand
            self._log(f"aggregate spelling: names / types changed ({want} -> {have}); left as written")
        except Exception as e:
            _interrupt.raise_if_interrupt()
            self._log(f"aggregate spelling failed: {str(e)[:120]}")
        return sql

    @staticmethod
    def _current(d: Optional["Decision"], seq: int) -> Optional["Decision"]:
        """`d`, unless it was admitted on zone-map bounds (§4.6) and the family has
        written since it was taken (`_write_seq`): then None, and it is taken again."""
        if d is not None and d.plan is not None and d.plan.bounds_used and d.write_seq != seq:
            return None
        return d

    def _adopt(self, key, borrowed_flat: bool = False) -> Optional["Decision"]:
        """The family's decision for this template, when one was taken and every
        setting it depends on reads the same on THIS connection now (one read of
        those few values, which the statement's own check then reuses). A
        connection with TEMP objects of its own takes none: a name may mean
        something else there. Without this a fresh `con.cursor()` decided every
        template again — parse, resolution, probes — and, never having measured
        it, ran a template the family had measured slower than DuckDB on the
        device (measured on pip 0.7.5: 8.4–11.2 ms against 4.7–6.0 ms native)."""
        if self._private:
            return None
        d = self._root()._shared.get(key)
        if d is None:
            return None
        # a decline sends the statement to DuckDB, which is right under any
        # values: it is adopted unread (a decline that would not hold here costs
        # speed, as a decline already does after a change the family cannot see)
        # (a decline is adopted unread even on a borrowed folded text: whatever
        # template that text names, DuckDB answers the statement as written)
        if d.rewritten and self._read(tuple(d.settings)) != d.settings:
            return None
        self._cache[key] = d
        return d

    def _decide_now(self, sql: str, inner_out: Optional[int]) -> "Decision":
        """A new decision, taken under the settings in force NOW (read fresh:
        `_settings` may be from before a change made where the wrapper does not
        look), with the settings it depends on recorded on it (§5.11)."""
        self._decision_lane_names = set()
        self._decision_dbs = set()
        d = self._decide(sql, inner_out=inner_out)
        self._decision_settings(d, sql)
        # The values `_settings` holds may be from before a change made where the
        # wrapper does not look, or a new cursor's copy of its parent's: they are
        # only a hint. What the decision depends on is read fresh — the few values
        # `_decision_settings` names, not all of them (a new cursor's first
        # statement read 18) — and a decision taken under a value not in force is
        # taken again under a full read. The statement's own check below reads
        # nothing more: these values are this statement's.
        if self._read(tuple(d.settings)) != d.settings:
            self._refresh_settings()
            self._prune_decisions()
            self._decision_lane_names = set()
            self._decision_dbs = set()
            d = self._decide(sql, inner_out=inner_out)
            self._decision_settings(d, sql)
        d.timing_gen = self._root()._timing_gen
        return d

    def _rewrite_text(self, sql: str, inner_out: Optional[int] = None) -> Optional[str]:
        """The rewritten SQL of ONE statement, or None with _last.reason set.
        `inner_out` (§4.23): this statement is an inner one and the statement
        around it returns that many rows — part of the cache key, because the
        same text decides differently where its groups go somewhere else."""
        self._last = LastRewrite(statement=sql)
        # `AS MATERIALIZED` asks for exactly ONE evaluation of the body, and
        # json_serialize_sql does not round-trip the hint: on DuckDB 1.5.5
        # `AS MATERIALIZED`, `AS NOT MATERIALIZED` and a plain CTE all
        # serialize to CTE_MATERIALIZE_DEFAULT and deserialize to a plain
        # `WITH r AS (...)`. So no rewritten form can carry the instruction,
        # and a statement that gives it is left to DuckDB whole rather than
        # rewritten into something that quietly ignores it. (Inner statements
        # come from deserialized trees and never contain the word, so this
        # costs them nothing.)
        if _ctes.materialized_names(sql):
            self._last.reason = "shape"
            self._last.detail = ("a CTE is declared AS MATERIALIZED, which the rewrite "
                                 "cannot preserve (json_serialize_sql drops the hint)")
            return None
        self._ensure_catalog()
        self._ensure_settings()
        original = sql
        # a fresh cursor may borrow the family's folded text of this statement: it
        # is used only with a decision adopted under the same search path, current
        # database and settings (`_adopt`), and folded here again otherwise
        borrowed = None if (self._private or original in self._flat_cache) else \
            self._root()._shared_flat.get(original)
        if borrowed is not None and borrowed[1]:
            borrowed = None             # a text built on views is checked against them: fold it here
        sql = borrowed[0] if borrowed is not None else self._folded(original)
        t0 = time.perf_counter()
        template, literals = self._normalise(sql)
        # kept for _note_ties_loss: a tie belongs to the k this statement asked
        # for, not to every k the template is ever called with
        self._last_literals = literals
        # §5.11: not keyed on the settings — each decision carries the values of
        # the settings it depends on and is checked against them before it runs
        key = (template, "" if inner_out is None else f"|inner:{inner_out}")
        seq = getattr(self._root(), "_write_seq", 0)
        # every lookup — this connection's cache, the family's shared decisions —
        # passes the same test: a decision admitted on zone-map bounds is not used
        # once the family has written since it was taken (§4.6)
        d = self._current(self._cache.get(key), seq)
        if d is None:
            d = self._current(self._adopt(key, borrowed_flat=borrowed is not None), seq)
        if d is not None and borrowed is not None:
            self._flat_cache[original] = sql
        elif borrowed is not None:
            sql = self._folded(original)
            template, literals = self._normalise(sql)
            self._last_literals = literals
            key = (template, "" if inner_out is None else f"|inner:{inner_out}")
            d = self._current(self._cache.get(key), seq)
        if d is None:
            d = self._decide_now(sql, inner_out)
            d.literals = literals
            d.write_seq = seq
            self._cache[key] = d
            if not self._private:
                shared = self._root()._shared
                if self._current(shared.get(key), seq) is None:
                    shared[key] = d             # a stale one is replaced, never kept beside
        elif d.literal_sensitive and literals != d.literals:
            # a computed lane embeds a literal (substr(s, 1, 2), a LIKE pattern,
            # an OR of comparisons): another literal tuple is another statement
            v = self._current(d.variants.get(literals), seq)
            if v is None:
                if len(d.variants) >= 16:
                    self._last.reason = "threshold"
                    self._last.detail = "16 literal variants of one template already decided"
                    return None
                v = self._decide_now(sql, inner_out)
                v.literals = literals
                v.write_seq = seq
                d.variants[literals] = v
            d = v
        if d.rewritten and d.plan is not None and ((d.plan.exact and d.plan.packed) or d.bounds_src):
            d = self._packed_bounds_hold(d, key, literals, sql, inner_out)
        self._detail_decision = d
        self._last.round_trip_ms = (time.perf_counter() - t0) * 1000.0
        if d.rewritten and d.lazy_declined and self._lazy:
            # §9.1: this template was measured slower than native ON THIS PATH —
            # `sql()` pays for guards `execute()` does not. The decision object
            # is one; the verdict is per path, so `execute()` keeps it.
            self._last.reason = "threshold"
            self._last.detail = d.lazy_why
            self._timing_decision = d       # ... and it is re-measured on this path like any other
            return None
        if not d.rewritten:
            self._last.reason = d.reason
            if d.measured_declined:
                self._timing_decision = d        # its native runs keep its native time; it may be re-measured
            return None
        # §5.11: an eager upload runs on THIS connection, under its settings, so a
        # stale decision is caught before anything is uploaded for it. Otherwise the
        # check waits until the statement is known to run on the device (below):
        # a statement that ends up on DuckDB pays no read. (A background upload
        # queued for a stale decision is waste, not a wrong answer: its lanes are
        # named after the settings they are built under, and built under them.)
        if self._residency_mode == "eager":
            declined = self._check_settings(d)
            if declined is not None:
                self._last.reason = declined
                return None
        self._timing_decision = d
        self._last.form = d.form
        self._last.tag = d.tag
        self._last_decision = d
        # §5.4: from here a set can be noted, uploaded or found ready, so a write
        # from now on has something to drop on the device (`_device_invalidate`)
        _DEVICE[0] += 1
        self._refresh_watched()
        if self._foreign_write_seen():
            # some connection committed a write since the last look: every set may be stale
            # (an in-place UPDATE keeps the row count, so the guard would not know). Looked at
            # before residency, so a set still being uploaded is dropped with the rest rather
            # than finishing over data that moved under it.
            self._log("foreign write: the database file changed — resident sets dropped, statement runs native")
            self._invalidate_all("foreign write")
            self._resnap_after = False
            self._last.reason = "not_resident"
            return None
        # residency — every upload that has DuckDB compute a lane of this decision
        # runs under the lane settings those lanes are named after (§5.11). A plain
        # base set, a row-count sentinel and a join materialised on the device get
        # no env: no setting changes them, and an upload cursor under
        # lock_configuration must not be asked to SET anything for them.
        def note(tag, *a, **k):
            return self._manager.note_candidate(tag, *a, env=d.env if self._computes_lanes(tag, k) else None, **k)
        if self._residency_mode == "manual":
            if not self._manager.is_ready(d.tag) and not self._extension_has_ready_set(d.tag):
                self._last.reason = "manual"
                return None
        elif not self._manager.is_ready(d.tag):
            if d.join is not None:
                for b in d.join.base:
                    if b.sentinel:
                        note(b.tag, "", steps=[b.upload_sql])
                    elif getattr(self, "_store", False) and b.store_lanes:
                        # stage B: a base set is a view over its table's store
                        parts = b.tag.split(":")
                        skey = ":".join(parts[:6])
                        try:
                            have = {r[0] for r in self._raw.execute(
                                "SELECT \"column\" FROM gpu_store_columns() WHERE store = ?", [skey]).fetchall()}
                        except Exception:
                            _interrupt.raise_if_interrupt()
                            have = set()
                        missing = [l for l in b.store_lanes if l[0] not in have]
                        bident = _resolve.Identity(parts[2], parts[3], parts[4], int(parts[5]), {})
                        up_name, up_sql = _rewrite.store_upload_sql(bident.tag, missing, f"{b.fqn} AS {_join.OUTER_ALIAS}") if missing else ("", "")
                        note(b.tag, up_sql, fqn=b.fqn,
                                                     est_bytes=estimate_set_bytes(d.base_rows.get(b.tag, d.set_rows), max(1, len(missing))),
                                                     upload_name=up_name, store_key=skey,
                                                     store_lanes=[l[0] for l in b.store_lanes],
                                                     post_sql=["SELECT gpu_prepare_resident('%s')" % b.tag.replace("'", "''")])
                    else:
                        note(b.tag, b.upload_sql, fqn=b.fqn,
                                                     est_bytes=estimate_set_bytes(d.base_rows.get(b.tag, d.set_rows),
                                                                                  _tag_lanes(b.tag)))
            for b in d.sentinels:
                note(b.tag, "", steps=[b.upload_sql])
            if d.store_key and d.join is None:
                up_name, up_sql, missing = self._store_upload(d)
                # the sort cache is charged only when the key lane itself is being
                # uploaded: a lane already in the store carries its cache with it
                narrow = getattr(self, "_narrow", False)
                widths = [d.lane_widths.get(n, 8) for n in missing] if narrow and missing else None
                kw = (d.lane_widths.get(d.key_lane, 8) if narrow else 8) if d.key_lane in missing else 0
                st = note(d.tag, up_sql, fqn=d.fqn,
                                                  deps=[b.tag for b in d.sentinels] or None,
                                                  est_bytes=estimate_set_bytes(d.set_rows, max(1, len(missing)),
                                                                               widths, kw),
                                                  upload_name=up_name, store_key=d.store_key,
                                                  store_lanes=list(d.store_lanes),
                                                  post_sql=["SELECT gpu_prepare_resident('%s')" % d.tag.replace("'", "''")])
            else:
                # §4.12: a keyless set has no key lane and no sort cache. The
                # estimate stays an upper bound either way — it still charges
                # the '-' slot a full 8-byte lane — but not a cache that will
                # never be built.
                st = note(d.tag, d.upload_sql, fqn=d.fqn,
                                                  deps=([b.tag for b in d.join.base] if d.join is not None
                                                        else [b.tag for b in d.sentinels] or None),
                                                  steps=d.join.steps_sql if d.join is not None else None,
                                                  est_bytes=estimate_set_bytes(d.set_rows, _tag_lanes(d.tag),
                                                                               key_width=0 if (d.plan is not None and d.plan.no_key) else 8))
            if self._residency_mode == "eager" and st.state == "pending":
                self._manager.upload_now(d.tag, lambda s: self._raw.execute(s).fetchall())
                # this statement paid for the upload, so its time is not what the
                # set will cost from now on and must not be read as its saving (§5.5)
                self._uploaded_now = self._manager.is_ready(d.tag)
            if not self._manager.is_ready(d.tag):
                # the budget's arithmetic and the device's own refusal are the
                # same answer to the user — the data does not fit — and they
                # read as one reason, `memory`, with the sentence saying which
                self._last.reason = ("memory" if st.state == "failed" and
                                     st.error.startswith((MEMORY_ERROR, DEVICE_ERROR))
                                     else "not_resident")
                # what the set is waiting on, in its own words (a source that has to be
                # uploaded again, the budget's arithmetic, an upload that raised)
                # long enough for a whole refusal sentence: the budget's is one
                # sentence carrying five numbers and two set names, and cutting
                # it mid-word is how a reader loses the part that says nothing
                # was evicted (measured at 313 characters once the estimate
                # stopped rounding sets up)
                self._last.error = st.error[:512]
                if d.plan is not None and d.plan.key_suffix and self._image_failed(d):
                    self._last.error = (f"{_rewrite.IMAGE_ERROR}: the upload refused a GROUP BY value outside the "
                                        f"bounds the packed key was sized for, and the zone map gives the same bounds; "
                                        f"DuckDB answers until the data changes")
                return None
        # the plan this statement's rendering is for (_note_ties_loss keeps it with
        # the literals a tie declines)
        self._last_render_plan = d.plan
        if d.scalar_sql and literals == d.literals:
            out = d.scalar_sql
            self._last.engine = "scalar"
        elif d.python_sql and literals == d.literals:
            # the decided literals, drawn by the reference renderer once (a plan
            # that decodes a DATE / TIMESTAMP, a global aggregate)
            out = d.python_sql
            self._last.engine = "python"
        else:
            # literals differ from the cached template (or no scalar): re-render
            # from the current statement's tree with the reference renderer
            # (one serialize, no catalog work, no scalar call). It draws the first
            # execution of every plan that decodes a DATE / TIMESTAMP, so a failure
            # of its own is the statement's to answer natively, never the caller's
            # to see; an interrupt is the caller's and goes through.
            plan = d.plan
            try:
                if literals != d.literals and (plan.having is not None or plan.limit is not None or plan.where):
                    plan = self._replan_literals(sql, plan)
                    if plan is not None and plan.bounds_used:
                        # these literals were admitted on the decision's zone-map bounds
                        d.plan.bounds_used = True
                        if d.write_seq != seq:
                            self._cache.pop(key, None)       # stale bounds: decided again next time
                            plan = None
                    if plan is None:
                        self._last.reason = "shape"
                        self._last.detail = ("the template was decided for other literals, and the rewritten "
                                             "form cannot take these")
                        self._timing_decision = None
                        return None
                out = _rewrite.render(plan, d.fqn, self._settings["default_order"])
            except Exception as e:
                _interrupt.raise_if_interrupt()
                # The decision is taken; this statement's own rendering is not. Nothing
                # raised here may reach the user: DuckDB answers the statement. An
                # interrupt is the caller's and goes through.
                if _is_interrupt(e):
                    raise
                reason = e.reason if isinstance(e, _rewrite.Decline) else "error"
                self._log(f"the reference renderer declined ({reason}): {e}")
                self._last.reason = reason
                self._last.detail = f"the reference renderer could not draw the statement, so DuckDB answers: {str(e)[:160]}"
                self._timing_decision = None
                return None
            self._last_render_plan = plan
            self._last.engine = "python"
            if literals == d.literals:
                d.python_sql = out
        if d.wrap is not None:
            out = d.wrap[0] + out + d.wrap[1]
        if self._residency_mode != "eager":
            declined = self._check_settings(d)
            if declined is not None:
                self._last.reason = declined
                return None
        # §5.11: a prepared plan keeps what DuckDB bound when it was prepared. The
        # rewritten statement's own text is built from a closed set of constructs
        # whose binding depends only on settings the decision carries; text the
        # USER wrote (expressions over aggregates, the outer part of a nested
        # statement) can depend on any session setting, so it is never prepared.
        self._last_plannable = d.wrap is None
        self._last.rewritten = True
        self._last.sql = out
        return out

    def _packed_bounds_hold(self, d: "Decision", key, literals, sql: str,
                            inner_out: Optional[int]) -> "Decision":
        """§4.4: a packed key's slots are sized by the zone-map bounds its
        decision read, and its set is named after them (Plan.key_suffix). This
        is where a decision whose bounds the data has left is taken again.

        A write through this connection clears every decision it holds
        (`_invalidate_all`, which also releases their packed sets); a write
        the connection does not see — a raw cursor, another connection, a
        cursor of this one — drops nothing, and a set whose data still lies
        within its bounds is right however it got there. So before a set is
        (re)uploaded, its decision is looked at, once per invalidation of the
        set (its epoch in the residency manager):

          * the components' zone-map bounds are read again (stats(), metadata
            only) and, if they are no longer within the decision's, the
            decision is taken again now, so the upload that follows packs for
            the bounds of now under a set of its own;
          * the upload refused a component outside the bounds (IMAGE_ERROR,
            key_lane_expr): the decision is taken again once. A computed
            component has no zone map, so this is its check.
          * §4.6: a BIGINT WHERE column whose bounds a DOUBLE literal is
            admitted on (Decision.bounds_src) has left +-2^53: the decision
            is taken again, and declines that literal (_term_bounds_left).

        When the decision taken again names the same set — the same bounds —
        nothing would change by uploading it again: the decision is kept, the
        refused set stays refused (`ResidencyManager`), and DuckDB answers
        until the next invalidation lets it try once more. So after a refusal
        at most one further upload is attempted per change of the data. A set
        the new decision no longer names is released (`_release_sets`); only
        this decision is touched, and another connection's decision over the
        same set meets the same test at its own next sighting."""
        st = self._manager.get(d.tag)
        state = st.state if st is not None else "missing"
        epoch = st.epoch if st is not None else 0     # a new SetState starts at epoch 0
        if d.pack_epoch == -2:
            d.pack_epoch = epoch                       # the decision read them itself, just now
        if state in ("ready", "uploading"):
            return d
        failed = self._image_failed(d)
        if d.pack_epoch == epoch and (not failed or d.pack_refused == epoch):
            return d                                   # already looked at, at this epoch
        d.pack_epoch = epoch
        terms_left = False
        if failed:
            d.pack_refused = epoch
        elif not self._pack_left(d):
            terms_left = self._term_bounds_left(d)
            if not terms_left:
                return d
        why = ("the upload refused a value outside the key's packed bounds" if failed
               else "a WHERE column's zone map left the bounds a DOUBLE literal was admitted on" if terms_left
               else "the zone map left the key's packed bounds")
        # through _decide_now: the new decision records the settings it depends on
        # (§5.11), and is checked against them like every other
        nd = self._decide_now(sql, inner_out)
        nd.literals = literals
        nd.write_seq = getattr(self._root(), "_write_seq", 0)
        if nd.rewritten and nd.tag == d.tag and not terms_left:
            # the same bounds again: uploading the same set again could only be refused
            # the same way, so the decision stays as it is until the data changes
            self._log(f"packed key: {why}, and the zone map gives the same bounds — DuckDB "
                      f"answers until the data changes ({d.tag})")
            return d
        self._log(f"packed key: {why} — the decision is taken again ({d.tag})")
        self._release_sets(self._packed_tags(d))
        # replaced wherever it is held: this connection's cache and the family's
        # shared decisions (a fresh cursor would otherwise adopt the old one back)
        shared = self._root()._shared
        for holder in (self._cache, shared):
            top = holder.get(key)
            if top is d:
                nd.variants = d.variants
                holder[key] = nd
            elif top is not None and top.variants.get(literals) is d:
                top.variants[literals] = nd
        return nd

    @classmethod
    def _packed_of(cls, decisions) -> List[str]:
        """The packed sets named by these decisions and their literal variants (§4.4)."""
        return list(dict.fromkeys(t for dd in decisions for vd in [dd] + list(dd.variants.values())
                                  for t in cls._packed_tags(vd)))

    @staticmethod
    def _packed_tags(d: "Decision") -> List[str]:
        """The sets named after a packed decision's bounds: its own, and a device
        join's base set holding the key lane (its name carries the same suffix).
        A base set of another table is any join's to share and is not listed."""
        if d.plan is None or not d.plan.key_suffix:
            return []
        return [d.tag] + [b.tag for b in (d.join.base if d.join is not None else [])
                          if d.plan.key_suffix in b.tag]

    def _release_sets(self, tags: List[str]) -> None:
        """Free sets no decision of this connection names any more, on the
        device and in the residency manager. A set that is resident or being
        uploaded is left alone: it is valid for whichever decision uses it, and
        the manager can still evict it. Anything else is invalid anyway (stale,
        refused, queued for bounds the data has left); `gpu_drop_resident` frees
        what the extension still holds of it — an invalidation drops a table's
        store but not a materialised join's own columns, nor a stale view's
        registry row — and only then is the manager's entry dropped."""
        for t in tags:
            st = self._manager.get(t)
            if st is None or st.state in ("ready", "uploading"):
                continue
            try:
                self._side("SELECT gpu_drop_resident(?)", [t])    # the extension's registry: a side cursor (§3.3)
            except duckdb.Error:
                _interrupt.raise_if_interrupt()
                pass                     # nothing of it left on the device
            self._manager.forget(t)

    def _image_failed(self, d: "Decision") -> bool:
        """Is an upload of this decision's set — or, for a device join, of the
        base set holding its key lane — refused for a value outside the packed
        bounds (IMAGE_ERROR), with no invalidation since?"""
        for t in [d.tag] + ([b.tag for b in d.join.base] if d.join is not None else []):
            if self._manager.image_refused(t):
                return True
        return False

    def _term_bounds_left(self, d: "Decision") -> bool:
        """§4.6: has a BIGINT WHERE column whose bounds were inside +-2^53 when
        the decision read them (Decision.bounds_src) left that range? A DOUBLE
        literal against it was admitted, or would be for another literal of the
        template (_replan_literals reuses the decision's bounds), on those
        bounds alone. A write the wrapper sees re-takes the decision anyway
        (_write_seq); this is the check for one it does not see, made before the
        set is uploaded again."""
        for col, (ident, c) in d.bounds_src.items():
            st = _resolve.column_stats(self._raw, ident, c)
            if st is None or not _literals.bigint_exact((_num(st.min), _num(st.max))):
                return True
        return False

    def _pack_left(self, d: "Decision") -> bool:
        """Do the zone map's bounds of a packed key's components lie outside
        the bounds the decision packed for? (A component without a zone map —
        a computed one — is left to the upload's own check.)"""
        for (mn, rng, _stride), src in zip(d.plan.pack, d.pack_src):
            if src is None:
                continue
            ident, col, typ = src
            st = _resolve.column_stats(self._raw, ident, col)
            lo = _rewrite.stat_image(st.min, typ) if st is not None else None
            hi = _rewrite.stat_image(st.max, typ) if st is not None else None
            if lo is None or hi is None or lo < mn or hi > mn + rng - 2:
                return True
        return False

    def _narrow_widths(self, ident, widths: Dict[str, int]) -> None:
        """Bring each lane's estimated width down to the width the backend will
        actually store it at, where the table's own statistics say so.

        Since stage C a lane is stored at the narrowest SIGNED width holding
        its values, and the type is a poor bound on that: `l_orderkey` is a
        BIGINT whose values fit four bytes, `l_suppkey` and `l_partkey` too,
        so the type charges twice what the lane costs and the sort cache with
        it. Measured before this, one lineitem set estimated 217 MiB against
        69 MiB stored — and that estimate is the budget's admission rule, so
        it refused sets that fit.

        DuckDB's `stats()` reads the column's zone-map summary, which is
        metadata: 0.1-0.4 ms per column at SF10, once per template, never per
        statement. Min and max there are BOUNDS — loose if anything, never
        narrower than the data — which is the direction an upper bound needs.
        A lane whose statistics cannot be read, or whose min/max are not plain
        integers (a DECIMAL image, a string hash, a computed expression),
        keeps the width its type gives it."""
        for lane, have in list(widths.items()):
            if have <= 1:
                continue                       # already the narrowest a lane can be
            lo, hi = self._column_range(ident, lane)
            if lo is None or hi is None:
                continue
            w = 8
            for cand, bound in ((1, 127), (2, 32767), (4, 2147483647)):
                if lo >= -bound - 1 and hi <= bound:
                    w = cand
                    break
            if w < have:
                widths[lane] = w

    def _column_range(self, ident, column: str):
        """(min, max) of a plain column from the table's statistics, or
        (None, None). Cached per (table, column) for the connection: the
        answer only moves when the table does, and every write through the
        wrapper drops the sets that depend on it."""
        root = self._root()
        cache = getattr(root, "_range_cache", None)
        if cache is None:
            cache = root._range_cache = {}
        key = (ident.catalog, ident.oid, column)
        if key in cache:
            return cache[key]
        out = (None, None)
        if _PLAIN_COL_RE.fullmatch(column or ""):
            try:
                text = _one(self._raw.execute(
                    'SELECT stats("%s") FROM %s LIMIT 1' % (column.replace('"', '""'), ident.fqn)
                ))[0] or ""
                m = _STATS_RANGE_RE.search(text)
                if m:
                    out = (int(m.group(1)), int(m.group(2)))
            except Exception:
                _interrupt.raise_if_interrupt()
                out = (None, None)
        cache[key] = out
        return out

    def _store_upload(self, d: "Decision"):
        """(session name, upload statement, missing lanes) for a store-backed set:
        what the table's store lacks of the lanes the set reads (stage B). An
        empty statement means every lane is there and only the view's sort cache
        may be missing."""
        try:
            have = {r[0] for r in self._raw.execute(
                "SELECT \"column\" FROM gpu_store_columns() WHERE store = ?", [d.store_key]).fetchall()}
        except Exception:
            _interrupt.raise_if_interrupt()
            have = set()
        missing = [l for l in d.store_all if l[0] not in have]
        if not missing:
            return "", "", []
        ident = self._identity_of(d)
        tag, sql = _rewrite.store_upload_sql(ident.tag, missing, f"{d.fqn} AS {_join.OUTER_ALIAS}")
        return tag, sql, [l[0] for l in missing]

    def _identity_of(self, d: "Decision"):
        parts = d.store_key.split(":")
        return _resolve.Identity(parts[2], parts[3], parts[4], int(parts[5]), {})

    def _extension_has_ready_set(self, tag: str) -> bool:
        try:
            row = _one(self._raw.execute(
                "SELECT state FROM gpu_residents() WHERE name = ? AND origin = 'managed'",
                [tag]))
        except Exception:
            _interrupt.raise_if_interrupt()
            return False
        if row and row[0] == "ready":
            self._manager.note_candidate(tag, "")
            self._manager.mark_ready(tag)
            return True
        return False

    _KEY_CACHE_MAX = 1024

    def _normalise(self, sql: str) -> Tuple[str, Tuple[str, ...]]:
        """(template, literals): the cache key of a statement (_sqlkey). A
        literal slot is only what DuckDB's own parse holds as a constant at
        that position; whitespace inside quotes, quoted names, comments and
        type parameters is the template's. Kept per exact text: the parse it
        may need is asked once per text."""
        cache = self.__dict__.setdefault("_key_cache", {})
        out = cache.get(sql)
        if out is None:
            out = _sqlkey.template(sql, lambda s: json.loads(self._serialize(s)))
            if len(cache) >= self._KEY_CACHE_MAX:
                cache.clear()
            cache[sql] = out
        return out

    def _describe(self, sql: str) -> List[Tuple[str, str]]:
        """(name, type) of each column `sql` returns, as executing it names
        them: read off the bound relation, which is not run. Not DESCRIBE:
        DuckDB 2.0.0's DESCRIBE names the column of a `SELECT DISTINCT` (or
        `DISTINCT ON`) whose alias differs from its column only in case after
        the column (`kc` for `DISTINCT kc AS "KC"`), and the same for `*
        RENAME` and for a subquery or CTE around such a SELECT, while the
        statement itself returns the alias — and every name the wrapper pins
        came from here (measured over 798 generated statements: 37 differ on
        2.0.0, none on 2.0.1 or 1.5.6; the relation's names match execution on
        all three, and its type text matches DESCRIBE's for every type tried)."""
        # `sql()` binds a SELECT without running it, but RUNS every other kind of
        # statement at once, and every statement but the last of a multi-statement
        # text: only one SELECT may reach it. (A PIVOT is a CREATE TYPE and a SELECT
        # on 1.5.6 and MULTI on 2.0; CREATE TABLE AS, INSERT ... SELECT, COPY and
        # EXPLAIN are their own kinds — measured with extract_statements on 1.5.6,
        # 2.0.0 and 2.0.1.) It is not run through `_as_caller`: a name the
        # statement reads must not bind to a Python object here.
        stmts = self._raw.extract_statements(sql)
        if len(stmts) != 1 or stmts[0].type != duckdb.StatementType.SELECT:
            raise _rewrite.Decline("shape", "only a single SELECT is described "
                                            f"({', '.join(str(x.type).split('.')[-1] for x in stmts)})")
        rel = self._raw.sql(sql)
        return list(zip(rel.columns, [str(t) for t in rel.types]))

    def _serialize(self, sql: str) -> str:
        # one tree shape for every reader: DuckDB 2.0's is converted to the
        # 1.4/1.5 shape here, the single place a tree enters (see _ast_compat).
        # The parse is a function of the text alone, so the last one is kept:
        # the cache key (_normalise) reads the tree the fold has just asked for.
        memo = self.__dict__.get("_ser_memo")
        if memo is not None and memo[0] == sql:
            return memo[1]
        out = _ast_compat.normalise_json(_one(self._raw.execute("SELECT json_serialize_sql(?)", [sql]))[0])
        self._ser_memo = (sql, out)
        return out

    def _deserialize(self, tree: str) -> str:
        return _one(self._raw.execute("SELECT json_deserialize_sql(?)",
                                 [_ast_compat.for_renderer(tree)]))[0]

    # ---- key joins (§4.8) ----
    def _is_unique(self, ident: _resolve.Identity, col: str) -> bool:
        """Is `col` unique among its non-NULL values? A PRIMARY KEY / UNIQUE
        constraint answers from the catalog; otherwise one scan, cached until
        the next statement that can change data."""
        key = (ident.oid, col)
        hit = self._unique_cache.get(key)
        if hit is not None:
            return hit
        ok = False
        try:
            rows = self._raw.execute(
                "SELECT constraint_column_names FROM duckdb_constraints() WHERE table_oid = ? "
                "AND constraint_type IN ('PRIMARY KEY', 'UNIQUE')", [ident.oid]).fetchall()
            ok = any(list(r[0] or []) == [col] for r in rows)
            if not ok:
                ok = bool(_one(self._raw.execute(
                    f'SELECT count({_rewrite.quote_ident(col)}) = count(DISTINCT {_rewrite.quote_ident(col)}) FROM {ident.fqn}'))[0])
        except Exception as e:
            _interrupt.raise_if_interrupt()
            self._log(f"uniqueness probe failed: {e}")
            ok = False
        self._unique_cache[key] = ok
        return ok

    def _lower_join(self, tree: str) -> "_join.Lowered":
        return _join.lower(
            tree,
            lambda c, sch, t: self._resolve_table(c, sch, t),
            lambda ident: _one(self._raw.execute(f"SELECT count(*) FROM {ident.fqn}"))[0],
            self._is_unique)

    # ---- computed lanes (§4.10) ----
    # Listed CONSISTENT, but they read session state a resident lane must not depend on.
    # current_localtime / current_localtimestamp read the clock: DuckDB 1.5 and 2.0.0
    # list them CONSISTENT (2.0.1 lists them CONSISTENT_WITHIN_QUERY).
    _SESSION_FUNCTIONS = {"current_setting", "getvariable", "getenv", "version", "current_schema", "current_schemas",
                          "current_database", "current_catalog", "current_user", "user", "session_user",
                          "current_query", "in_search_path", "current_role",
                          "current_localtime", "current_localtimestamp"}

    def _function_ok(self, name: str) -> bool:
        """May `name` stand inside a computed lane? A scalar function whose
        every overload DuckDB lists as CONSISTENT is accepted outright. A name
        with CONSISTENT and other overloads side by side (DuckDB 2.0.1 lists
        `+` / `-` / date_part ... over TIMESTAMP WITH TIME ZONE as
        CONSISTENT_WITHIN_QUERY: they read the TimeZone / Calendar settings) is
        accepted here only provisionally: the overload DuckDB actually binds is
        judged by _check_bound, which every lane and every uploaded join runs
        before anything reaches the device. A name with no CONSISTENT overload
        is refused. A built-in macro (nullif, ...) is accepted when its
        definition names no refused function.

        §5.11: and in every case the name must be in the audited allow-list of
        functions of their arguments only (`_functions`), and must mean the
        built-in on every connection: a name with any entry the user made — a
        macro in any schema or in this connection's TEMP catalog (the upload
        cursor would bind the built-in), a function registered through
        `create_function` (listed `internal` like a built-in) — is refused. The
        catalog is read again whenever the family's catalog generation moved."""
        if self._function_stability is None:
            ok: Dict[str, bool] = {}
            mixed: Dict[str, Dict[Tuple[str, ...], set]] = {}
            version = duckdb.__version__
            try:
                rows = self._raw.execute(
                    "SELECT lower(function_name), function_type, stability, internal, macro_definition, "
                    "parameter_types FROM duckdb_functions()").fetchall()
                scalar: Dict[str, Dict[Tuple[str, ...], set]] = {}
                for r in rows:
                    if r[1] == "scalar":
                        sig = tuple(str(t).upper() for t in (r[5] or []))
                        scalar.setdefault(r[0], {}).setdefault(sig, set()).add(r[2])
                for fname, sigs in scalar.items():
                    stabs = set().union(*sigs.values())
                    if stabs != {"CONSISTENT"}:
                        mixed[fname] = sigs
                shadowed = {r[0] for r in rows if not r[3]} | set(self._root()._udf_names)
                bad = {f for f, sigs in mixed.items()
                       if not any(s == {"CONSISTENT"} for s in sigs.values())} | self._SESSION_FUNCTIONS | shadowed
                macros: Dict[str, List[str]] = {}
                for fname, ftype, stab, internal, mdef, _ in rows:
                    if ftype == "scalar":
                        ok[fname] = ok.get(fname, True) and fname not in bad and _functions.is_pure(fname, version)
                    elif ftype == "macro" and internal:
                        macros.setdefault(fname, []).append(mdef or "")
                    else:
                        ok[fname] = False
                for fname, defs in macros.items():
                    if fname in ok and not ok[fname]:
                        continue
                    tokens = set()
                    for d in defs:
                        tokens |= {t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", d)}
                    ok[fname] = (ok.get(fname, True) and not (tokens & bad) and "select" not in tokens
                                 and fname not in shadowed and _functions.is_pure(fname, version))
            except Exception as e:
                _interrupt.raise_if_interrupt()
                self._log(f"function catalog probe failed: {e}")
                ok, mixed = {}, {}
            self._mixed_overloads = mixed
            self._function_stability = ok
        return self._function_stability.get(name.lower(), False)

    # A value of a time-zone-aware type is read through the session's TimeZone
    # (and ICU Calendar) settings by every function, cast and comparison that
    # touches it, so a lane computed from one would go stale when the setting
    # changes. DuckDB 2.0.1 lists those overloads CONSISTENT_WITHIN_QUERY;
    # 1.5 and 2.0.0 list several of them CONSISTENT, so the type itself is the
    # rule, not the listing.
    @staticmethod
    def _zoned_type(t) -> bool:
        if isinstance(t, dict):
            tid = str(t.get("id") or "").upper()
            if "TIME ZONE" in tid or tid.startswith("TIMESTAMPTZ") or tid.startswith("TIMETZ"):
                return True
            return any(Connection._zoned_type(v) for k, v in t.items() if k != "id")
        if isinstance(t, list):
            return any(Connection._zoned_type(v) for v in t)
        return False

    @staticmethod
    def _string_type(t) -> bool:
        """Is a bound type (or anything nested in it) a string, which the
        collation can compare differently?"""
        if isinstance(t, dict):
            tid = str(t.get("id") or "").upper()
            if tid in ("VARCHAR", "CHAR", "BLOB") or "STRING" in tid:
                return True
            return any(Connection._string_type(v) for k, v in t.items() if k != "id")
        if isinstance(t, list):
            return any(Connection._string_type(v) for v in t)
        return False

    @staticmethod
    def _plan_type_name(t: dict) -> str:
        """A bound type as duckdb_functions() prints a parameter: DECIMAL
        without its width, LIST as `<child>[]`, ARRAY as `<child>[n]`."""
        tid = str((t or {}).get("id") or "").upper()
        info = (t or {}).get("type_info") or {}
        if tid == "LIST":
            return Connection._plan_type_name(info.get("child_type") or {}) + "[]"
        if tid == "ARRAY":
            return Connection._plan_type_name(info.get("child_type") or {}) + f"[{info.get('size')}]"
        return tid

    def _check_bound(self, stmt: str) -> None:
        """Bind `stmt` (the SELECT a lane or an uploaded join is computed by)
        and judge what DuckDB bound: every function whose name has a
        non-CONSISTENT overload must have bound a CONSISTENT one, and no
        expression may produce or read a time-zone-aware value. Raises
        Decline; a plan that cannot be obtained declines too."""
        self._function_ok("")                      # loads the overload catalog
        plan = None
        for call in ("SELECT json_serialize_plan(?, optimize := false)", "SELECT json_serialize_plan(?)"):
            try:
                plan = json.loads(_one(self._raw.execute(call, [stmt]))[0])
                break
            except Exception as e:
                _interrupt.raise_if_interrupt()
                if _is_interrupt(e):
                    raise
                why = str(e)[:80]
        if plan is None:
            raise _rewrite.Decline("shape", f"expression plan unavailable: {why}")
        if plan.get("error"):
            raise _rewrite.Decline("shape", f"expression plan unavailable: {str(plan.get('error_message'))[:80]}")

        feats = set()

        def walk(x) -> None:
            if isinstance(x, list):
                for v in x:
                    walk(v)
                return
            if not isinstance(x, dict):
                return
            if "expression_class" in x:
                if self._zoned_type(x.get("return_type")):
                    raise _rewrite.Decline("shape", "time-zone-aware value inside an expression")
                # §5.11: what the lane's value can follow (`_lane_env`)
                cls = x.get("expression_class")
                if self._string_type(x.get("return_type")):
                    feats.add("string")
                if str((x.get("return_type") or {}).get("id") or "").upper() in ("DOUBLE", "FLOAT", "REAL"):
                    feats.add("float")         # ieee_floating_point_ops: NaN / inf against errors and NULLs
                if cls == "BOUND_SUBQUERY":
                    feats.add("subquery")
                elif cls == "BOUND_LAMBDA":
                    feats.add("lambda")
                elif cls == "BOUND_CONSTANT" and (x.get("value") or {}).get("is_null", False):
                    feats.add("null")
                elif cls in ("BOUND_FUNCTION", "BOUND_AGGREGATE"):
                    nm = str(((x.get("qname") or {}).get("path") or [x.get("name") or ""])[-1]).lower()
                    if nm in _DIVISION_FUNCTIONS:
                        feats.add("division")
                    elif "sort" in nm or "grade_up" in nm or "aggr" in nm:
                        feats.add("sort")
                    elif nm.startswith("regexp") or nm in ("~", "!~", "similar_to"):
                        feats.add("regex")
                if x.get("expression_class") == "BOUND_FUNCTION":
                    path = (x.get("qname") or {}).get("path") or [x.get("name") or ""]
                    fname = str(path[-1]).lower()
                    args = x.get("arguments") or []
                    if self._zoned_type(args):
                        raise _rewrite.Decline("shape", f"function {fname} over a time-zone-aware value")
                    if fname == "error" and all(isinstance(ch, dict) and ch.get("expression_class") == "BOUND_CONSTANT"
                                                for ch in x.get("children") or []):
                        # DuckDB 1.x binds a scalar subquery with its own guard,
                        # CASE WHEN count_star() > 1 THEN error('More than one row ...'):
                        # it raises rather than returns a value, so it is not a value
                        # that varies. An error() the statement writes itself never gets
                        # here (no CONSISTENT overload: _function_ok refuses it).
                        return
                    if fname in self._SESSION_FUNCTIONS:
                        raise _rewrite.Decline("shape", f"function {fname} reads session state")
                    # §5.11: what a macro expanded to is judged too, and an overload
                    # the audit refused by its argument count (age(TIMESTAMP) reads
                    # the current date) declines although its name may stand
                    why = _functions.impure_bound(fname, len(args))
                    if why is not None:
                        raise _rewrite.Decline(
                            "shape", f"function {fname} with {len(args)} argument(s) depends on more than "
                                     f"its arguments ({why})")
                    sigs = self._mixed_overloads.get(fname)
                    if sigs is not None:
                        sig = tuple(self._plan_type_name(a) for a in args)
                        if sigs.get(sig) != {"CONSISTENT"}:
                            raise _rewrite.Decline(
                                "shape", f"function {fname}({', '.join(sig)}) is not a deterministic scalar function")
            for v in x.values():
                walk(v)

        walk(plan.get("plans"))
        feats |= self._subquery_feats(stmt)
        return feats

    _AGGREGATE_NAMES: Optional[frozenset] = None

    def _subquery_feats(self, stmt: str) -> set:
        """What the subqueries of `stmt` can do, read off DuckDB's parse:
        'subqueries_judged' when the parse could be read, and
        'multi_row_subquery' when a scalar subquery may return more than one
        row — anything but an ungrouped aggregate query (no GROUP BY, no
        grouping sets, a set operation or a table function in its select
        list), which returns exactly one row (zero under a HAVING). EXISTS and
        IN subqueries never raise for their row count. Without the mark every
        subquery setting is read (_lane_names)."""
        try:
            tree = json.loads(self._serialize(stmt))
        except Exception:
            _interrupt.raise_if_interrupt()
            return set()
        if Connection._AGGREGATE_NAMES is None:
            try:
                Connection._AGGREGATE_NAMES = frozenset(
                    str(r[0]).lower() for r in self._raw.execute(
                        "SELECT function_name FROM duckdb_functions() GROUP BY function_name "
                        "HAVING bool_and(function_type = 'aggregate')").fetchall())   # only ever an aggregate
            except Exception:
                _interrupt.raise_if_interrupt()
                return set()
        aggs = Connection._AGGREGATE_NAMES
        multi = [False]

        def has_agg(x) -> bool:
            if isinstance(x, list):
                return any(has_agg(v) for v in x)
            if not isinstance(x, dict):
                return False
            if x.get("class") in ("WINDOW", "SUBQUERY"):
                return False
            if x.get("class") == "FUNCTION" and str(x.get("function_name") or "").lower() in aggs:
                return True
            return any(has_agg(v) for v in x.values())

        def table_fn(x) -> bool:
            if isinstance(x, list):
                return any(table_fn(v) for v in x)
            if not isinstance(x, dict):
                return False
            if x.get("class") == "SUBQUERY":
                return False
            if x.get("class") == "FUNCTION" and str(x.get("function_name") or "").lower() in (
                    "unnest", "unlist", "generate_series", "range"):
                return True
            return any(table_fn(v) for v in x.values())

        def one_row(node) -> bool:
            return (isinstance(node, dict) and node.get("type") == "SELECT_NODE"
                    and not node.get("group_expressions") and not node.get("group_sets")
                    and has_agg(node.get("select_list")) and not table_fn(node.get("select_list")))

        def walk(x) -> None:
            if isinstance(x, list):
                for v in x:
                    walk(v)
                return
            if not isinstance(x, dict):
                return
            if x.get("class") == "SUBQUERY" and str(x.get("subquery_type") or "").upper() == "SCALAR":
                if not one_row(((x.get("subquery") or {}).get("node"))):
                    multi[0] = True
            for v in x.values():
                walk(v)

        walk(tree)
        return {"subqueries_judged"} | ({"multi_row_subquery"} if multi[0] else set())

    def _expr_to_sql(self, expr_json: str) -> str:
        if self._select_template is None:
            self._select_template = json.loads(self._serialize("SELECT 1"))
        stmt = json.loads(json.dumps(self._select_template))
        stmt["statements"][0]["node"]["select_list"] = [json.loads(expr_json)]
        return self._deserialize(json.dumps(stmt))

    def _expr_type(self, fqn: str, sql: str) -> str:
        """DuckDB's type of lane `sql` over `fqn`, once its bound plan has
        passed _check_bound (a lane is only ever registered through here)."""
        key = (fqn, sql)
        t = self._expr_types.get(key)
        if t is None:
            try:
                t = self._raw.execute(f"DESCRIBE SELECT {sql} AS c FROM {fqn}").fetchall()[0][1]
            except Exception as e:
                _interrupt.raise_if_interrupt()
                raise _rewrite.Decline("shape", f"expression does not bind: {str(e)[:80]}")
            try:
                self._expr_feats[key] = self._check_bound(f"SELECT {sql} AS c FROM {fqn}")
            except _rewrite.Decline as d:
                t = _rewrite.Decline(d.reason, d.detail)      # kept without its traceback
            self._expr_types[key] = t
        if isinstance(t, _rewrite.Decline):
            # a fresh exception each time: re-raising the cached one grows its
            # traceback (and the frames it pins) by every raise
            raise _rewrite.Decline(t.reason, t.detail)
        return t

    def _lower_exprs(self, tree: str, low: Optional["_join.Lowered"]):
        """(tree with expressions lowered to virtual columns, {name: Computed},
        single-table identity or None)."""
        upload = isinstance(low, _join.LoweredUpload)
        # §5.11: a computed lane's name carries the lane settings its value can
        # depend on (`_lane_env`), so a lane built under other values is another lane
        if upload:
            # §4.13: lanes are expressions over the JOINED row — any tables, qualified names
            columns = low.columns
            table_of = lambda c: 0                           # noqa: E731
            real_of = lambda c: low.tables[low.colmap[c][0]].alias + "\x00" + low.colmap[c][1]   # noqa: E731
        elif low is not None:
            columns = low.columns
            idents = [t.ident for t in low.tables]
            table_of = lambda c: low.colmap[c][0]            # noqa: E731
            real_of = lambda c: low.colmap[c][1]             # noqa: E731
        else:
            j = json.loads(tree)
            ft = ((j.get("statements") or [{}])[0].get("node") or {}).get("from_table") or {}
            if ft.get("type") != "BASE_TABLE":
                raise _rewrite.Decline("shape", "from is not a base table")
            ident, why = self._resolve_table(ft.get("catalog_name") or "", ft.get("schema_name") or "",
                                          ft.get("table_name") or "")
            if ident is None:
                raise _rewrite.Decline(why or "shape", "table")
            columns, idents = ident.columns, [ident]
            table_of = lambda c: 0                           # noqa: E731
            real_of = lambda c: c                            # noqa: E731
        if upload:
            src = low.from_text + (f" WHERE {low.edge_where}" if low.edge_where else "")
            lw = _exprs.Lowerer(columns, table_of, real_of, probe_of=real_of,
                                deserialize=self._expr_to_sql,
                                describe=lambda ti, sql: self._expr_type(src, sql),
                                function_ok=self._function_ok, identity=lambda ti: src,
                                resolve_table=lambda c, sch, t: self._resolve_table(c, sch, t),
                                env_of=lambda ti, sql: self._lane_env(src, sql))
        else:
            oa = _join.OUTER_ALIAS
            lw = _exprs.Lowerer(columns, table_of, real_of, probe_of=lambda c: c,
                                deserialize=self._expr_to_sql,
                                describe=lambda ti, sql: self._expr_type(f"{idents[ti].fqn} AS {oa}", sql),
                                function_ok=self._function_ok,
                                identity=lambda ti: idents[ti].fqn,
                                resolve_table=lambda c, sch, t: self._resolve_table(c, sch, t),
                                sql_qualifier=oa, probe_qualifier=oa if low is None else "gpudb_j0",
                                env_of=lambda ti, sql: self._lane_env(f"{idents[ti].fqn} AS {oa}", sql))
        return lw.lower(tree), lw.computed

    def _validate_join_condition(self, e) -> None:
        """An ON conjunct of an uploaded join (§4.13) is evaluated by DuckDB
        during the upload: it must be deterministic like a computed lane."""
        if isinstance(e, dict):
            cls = e.get("class")
            if cls in ("SUBQUERY", "WINDOW", "PARAMETER", "LAMBDA", "STAR"):
                raise _rewrite.Decline("shape", f"{cls} in a join condition")
            if cls == "FUNCTION" and not self._function_ok(e.get("function_name") or ""):
                raise _rewrite.Decline("shape", f"function {e.get('function_name')} in a join condition")
            for v in e.values():
                self._validate_join_condition(v)
        elif isinstance(e, list):
            for v in e:
                self._validate_join_condition(v)

    def _lower_join_upload(self, tree: str) -> "_join.LoweredUpload":
        low = _join.lower_upload(
            tree,
            lambda c, sch, t: self._resolve_table(c, sch, t),
            lambda ident: _one(self._raw.execute(f"SELECT count(*) FROM {ident.fqn}"))[0],
            lambda stmt: self._deserialize(stmt),
            self._validate_join_condition)
        # the ON conditions run during the upload: judge the overloads they bind
        # (_validate_join_condition only saw the function names)
        src = low.from_text + (f" WHERE {low.edge_where}" if low.edge_where else "")
        key = ("", src)
        hit = self._expr_types.get(key)
        if hit is None:
            hit = "ok"
            try:
                self._expr_feats[key] = self._check_bound(f"SELECT 1 FROM {src}")
            except _rewrite.Decline as d:
                hit = _rewrite.Decline(d.reason, d.detail)    # kept without its traceback
            self._expr_types[key] = hit
        if isinstance(hit, _rewrite.Decline):
            raise _rewrite.Decline(hit.reason, hit.detail)
        # §5.11: the join DuckDB computes on the upload cursor follows the lane
        # settings its conditions can follow, like a lane
        self._decision_lane_names |= self._lane_names(self._expr_feats.get(key), src)
        return low

    def _match(self, sql: str, mode: str = "device"):
        """(plan, lowered join or None, computed lanes). Raises _rewrite.Decline.
        mode 'device': a join is materialised on the device (§4.8); 'upload':
        the join's result is uploaded (§4.13)."""
        tree = self._serialize(sql)
        order, nulls = self._settings["default_order"], self._settings["default_null_order"]
        try:
            return _rewrite.match(tree, order, nulls), None, {}
        except _rewrite.Decline as e:
            first = e
        low = None
        if _join.is_join_statement(tree):
            if not getattr(self, "_join", False):
                raise first
            low = self._lower_join(tree) if mode == "device" else self._lower_join_upload(tree)
            tree = low.tree_json
            try:
                return _rewrite.match(tree, order, nulls), low, {}
            except _rewrite.Decline as e:
                first = e
        if not getattr(self, "_exact", False):
            raise first
        tree2, computed = self._lower_exprs(tree, low)
        if not computed and tree2 == tree:
            raise first
        if low is not None:
            low.tree_json = tree2
        plan = _rewrite.match(tree2, order, nulls)
        plan.lowered_tree = tree2
        return plan, low, computed

    def _resolve_literals(self, plan: _rewrite.Plan) -> None:
        """Every WHERE literal as DuckDB compares it (_literals): from the
        types alone where they decide it (no query), from DuckDB's own binding
        otherwise. Raises Decline for a comparison no lane image reproduces.
        A BIGINT column met by a DOUBLE literal is admitted when its zone-map
        bounds (plan.term_bounds, read with the decision's statistics) stay
        inside +-2^53; the plan then records that it read them
        (plan.bounds_used), so a write anywhere in the family re-takes it."""
        self._check_temporal_literals(plan)
        bounds = (plan.term_bounds or {}).get

        def used(c):
            plan.bounds_used = True
            return bounds(c)
        pending = []
        for w in plan.where:
            ct = _literals.term_type(_rewrite.term_type(plan, w.col))
            if not _literals.resolve_fast(ct, w, used):
                exact_double = ct == "BIGINT" and _literals.bigint_exact(used(w.col))
                pending.append((w, ct, exact_double))
        if pending:
            plan.literals_bound = True          # the decision depends on _LITERAL_SETTINGS (§5.11)
            try:
                self._bind_literals(pending)
            except _rewrite.Decline:
                raise
            except Exception as e:                  # a bound plan of a shape this reader does not know
                _interrupt.raise_if_interrupt()
                if _is_interrupt(e):
                    raise
                raise _rewrite.Decline("shape", f"the WHERE literals' binding could not be read: "
                                                f"{type(e).__name__}: {str(e)[:80]}")

    def _literal_env(self) -> str:
        """The values of _LITERAL_SETTINGS in force on THIS connection now (one
        read per statement, shared with the statement's other settings reads),
        as the key of the binding caches."""
        names = tuple(n for n in _LITERAL_SETTINGS if n in self._settings_names)
        if not names:
            return ""
        vals = self._read(names)
        return "|".join(f"{n}={vals[n]!r}" for n in names)

    def _check_temporal_literals(self, plan: _rewrite.Plan) -> None:
        """Every DATE / TIMESTAMP literal the matcher read in Python
        (Plan.temporal_lits) is read by DuckDB too, and the plan stands only
        where DuckDB takes the same text to the same lane image. A text DuckDB
        rejects (`DATE '20200101'`, `TIMESTAMP '2020-01-01 10'`) raises
        natively, so the statement is DuckDB's; a text it reads otherwise is
        too. Run for the decision and for every re-plan with new literals, so a
        literal is never used before DuckDB has read it. The cast does not
        depend on a session setting (measured under three TimeZone values on
        1.5.6, 2.0.0 and 2.0.1), so its answer is kept per (type, text) for
        the process — whose DuckDB is one version."""
        for typ, text, image in getattr(plan, "temporal_lits", None) or []:
            key = (typ, text)
            got = _TEMPORAL_VALUES.get(key)
            if got is None:
                lit = "'" + text.replace("'", "''") + "'"
                q = (f"SELECT epoch_us(CAST({lit} AS TIMESTAMP))" if typ == "TIMESTAMP"
                     else f"SELECT CAST(CAST({lit} AS DATE) - DATE '1970-01-01' AS BIGINT)")
                try:
                    got = int(_one(self._raw.execute(q))[0])
                except duckdb.Error as e:
                    if _is_interrupt(e):
                        raise
                    got = "error: " + str(e).splitlines()[0][:100]
                except (TypeError, ValueError, OverflowError) as e:
                    got = f"error: {type(e).__name__}"
                if len(_TEMPORAL_VALUES) > 4096:
                    _TEMPORAL_VALUES.clear()
                _TEMPORAL_VALUES[key] = got
            if isinstance(got, str):
                raise _rewrite.Decline("shape", f"DuckDB does not read the {typ} literal '{text[:40]}' "
                                                f"({got[7:]}), so the statement is DuckDB's")
            if got != image:
                raise _rewrite.Decline("shape", f"DuckDB reads the {typ} literal '{text[:40]}' as another "
                                                f"value than the wrapper's parser does")

    def _bind_literals(self, pending) -> None:
        """Bind the pending terms the way DuckDB binds them in the statement —
        each term's own node, its column replaced by a NULL of the column's
        type — read the comparison type and the casts off the unoptimised
        plan, and let DuckDB cast each literal to that type.

        What DuckDB's binding decides (the comparison type, the casts on
        either side) depends on the operands' types, not on a DECIMAL or
        DOUBLE literal's value, so it is kept per term SHAPE (_LITERAL_RULES):
        a new literal of the same types costs one SELECT of its cast, a literal
        seen before costs nothing (_LITERAL_VALUES). The first sighting of a
        shape costs three round trips (deserialize, json_serialize_plan, the
        SELECT). A decline is kept as (reason, detail) and raised afresh."""
        out = self._bind_literal_nodes([(w.node, ct, ex) for w, ct, ex in pending])
        for (w, _ct, _ex), r in zip(pending, out):
            dom, imgs = r
            if w.op == "in":
                if len(imgs) != len(w.lit):
                    raise _rewrite.Decline("shape", "an IN list DuckDB bound differently")
                w.dom, w.img = dom, list(imgs)
            elif len(imgs) == 2 and w.node is not None and w.node.get("class") == "BETWEEN":
                w.dom, w.img = dom, [imgs[0] if w.op == ">=" else imgs[1]]
            elif len(imgs) == 1:
                w.dom, w.img = dom, [imgs[0]]
            else:
                raise _rewrite.Decline("shape", "a WHERE term DuckDB bound differently")

    @staticmethod
    def _term_literals(node) -> List[Any]:
        """The literal operands of a term node, in source order (NULLs included)."""
        cls = node.get("class")
        if cls == "COMPARISON":
            return [node.get("right") if (node.get("left") or {}).get("class") == "COLUMN_REF"
                    else node.get("left")]
        if cls == "BETWEEN":
            return [node.get("lower"), node.get("upper")]
        return list((node.get("children") or [])[1:])

    @staticmethod
    def _shape_key(node, ct: str, exact_double: bool, settings: str) -> Optional[str]:
        """The rule cache key of a term: its node with every DECIMAL / DOUBLE
        literal's VALUE dropped (an integer's is kept: whether it fits decides
        its binding), or None when a literal is not a plain constant."""
        def strip(e):
            if isinstance(e, dict):
                if e.get("class") == "CONSTANT":
                    v = e.get("value") or {}
                    t = v.get("type") or {}
                    keep = t.get("id") not in ("DECIMAL", "DOUBLE", "FLOAT")
                    return {"c": t, "n": bool(v.get("is_null")), "v": v.get("value") if keep else None}
                return {k: strip(x) for k, x in e.items() if k not in ("query_location", "alias")}
            if isinstance(e, list):
                return [strip(x) for x in e]
            return e
        if any(not isinstance(x, dict) or x.get("class") != "CONSTANT" for x in Connection._term_literals(node)):
            return None
        return settings + "\x00" + ct + ("\x00exact" if exact_double else "") + "\x00" + \
            json.dumps(strip(node), sort_keys=True)

    def _bind_literal_nodes(self, items) -> List[Any]:
        """[(domain, [image per non-NULL literal])] for [(term node, column type,
        exact_double)]; Decline when one of them cannot be reproduced."""
        for cache in (_LITERAL_RULES, _LITERAL_VALUES):
            if len(cache) > 4096:
                cache.clear()
        rules: List[Any] = [None] * len(items)
        env = self._literal_env()
        keys = [self._shape_key(n, ct, ex, env) for n, ct, ex in items]
        todo = []
        for i, k in enumerate(keys):
            r = _LITERAL_RULES.get(k) if k is not None else None
            if r is None:
                todo.append(i)
            else:
                rules[i] = r
        if todo:
            fresh = self._bind_rules([items[i] for i in todo])
            for i, r in zip(todo, fresh):
                rules[i] = r
                if keys[i] is not None and r[0] != "bound":
                    _LITERAL_RULES[keys[i]] = r
        # a rule is ("decline", reason, detail) | ("rule", dom, [(casts, cmp_type)] per literal)
        # | ("bound", dom, [(constant, casts, cmp_type)]) for a binding that is not kept per shape
        sqls: List[str] = []
        wanted: List[Any] = []
        plans = []
        for (node, _ct, _ex), r in zip(items, rules):
            if r[0] == "decline":
                raise _rewrite.Decline(r[1], r[2])
            dom = r[1]
            if r[0] == "rule":
                lits = [x for x in self._term_literals(node) if not (x.get("value") or {}).get("is_null")]
                if len(lits) != len(r[2]):
                    raise _rewrite.Decline("shape", "a WHERE term DuckDB bound differently")
                pairs = [(c, casts, cmp) for c, (casts, cmp) in zip(lits, r[2])]
            else:
                pairs = r[2]
            slots = []
            for c, casts, cmp in pairs:
                sql = _literals.image_sql(c, casts, cmp)
                vkey = env + "\x00" + sql
                if vkey in _LITERAL_VALUES:
                    slots.append(("v", _LITERAL_VALUES[vkey]))
                else:
                    slots.append(("q", len(sqls)))
                    sqls.append(sql)
                    wanted.append(vkey)
            plans.append((dom, slots))
        row: tuple = ()
        if sqls:
            try:
                row = _one(self._raw.execute("SELECT " + ", ".join(sqls)))
            except duckdb.Error as e:
                _interrupt.raise_if_interrupt()
                if _is_interrupt(e):
                    raise
                # natively the same cast raises (or the statement is answered without it): DuckDB's call
                raise _rewrite.Decline("shape", "a literal does not cast to the type DuckDB compares it in: "
                                                + str(e).splitlines()[0][:100])
            for vkey, v in zip(wanted, row):
                _LITERAL_VALUES[vkey] = v
        out = []
        for dom, slots in plans:
            imgs = []
            for kind, ref in slots:
                v = ref if kind == "v" else row[ref]
                if v is None:
                    raise _rewrite.Decline("shape", "a literal cast to NULL")
                if dom == "f":
                    imgs.append(float(v))
                elif isinstance(v, float):
                    imgs.append(Decimal("NaN") if v != v else Decimal(v))
                else:
                    imgs.append(Decimal(v) if isinstance(v, int) else Decimal(str(v)))
            out.append((dom, imgs))
        return out

    def _bind_rules(self, items) -> List[Any]:
        """Bind the terms and read, per term, the domain and each literal's
        cast chain; a term the lane cannot reproduce gets a decline rule. One
        deserialize and one json_serialize_plan for all of them; a batch that
        does not bind is retried term by term."""
        try:
            return self._bind_rules_once(items)
        except _rewrite.Decline as e:
            if len(items) == 1:
                return [("decline", e.reason, e.detail)]
            out = []
            for it in items:
                try:
                    out += self._bind_rules_once([it])
                except _rewrite.Decline as e1:
                    out.append(("decline", e1.reason, e1.detail))
            return out

    def _bind_rules_once(self, items) -> List[Any]:
        sel = []
        cols = []
        for i, (node, ct, _ex) in enumerate(items):
            e = json.loads(json.dumps(node))
            name = f"gpudb_c{i}"
            ref = {"class": "COLUMN_REF", "type": "COLUMN_REF", "alias": "",
                   "query_location": 18446744073709551615, "column_names": [name]}
            cls = e.get("class")
            if cls == "COMPARISON":
                side = "left" if (e.get("left") or {}).get("class") == "COLUMN_REF" else "right"
                e[side] = ref
            elif cls == "BETWEEN":
                e["input"] = ref
            elif cls == "OPERATOR" and (e.get("children") or []):
                e["children"][0] = ref
            else:
                raise _rewrite.Decline("shape", f"WHERE term {cls}")
            e["alias"] = f"gpudb_e{i}"
            sel.append(e)
            cols.append(f"CAST(NULL AS {ct}) AS {name}")
        if self._select_template is None:
            self._select_template = json.loads(self._serialize("SELECT 1"))
        stmt = json.loads(json.dumps(self._select_template))
        stmt["statements"][0]["node"]["select_list"] = sel
        try:
            text = self._deserialize(json.dumps(stmt))
            bind_sql = f"{text} FROM (SELECT {', '.join(cols)}) gpudb_b"
            raw = _one(self._raw.execute("SELECT json_serialize_plan(?, optimize := false)", [bind_sql]))[0]
            bound = json.loads(raw)
        except Exception as e:
            _interrupt.raise_if_interrupt()
            if _is_interrupt(e):
                raise
            raise _rewrite.Decline("shape", f"the WHERE literals could not be bound: {str(e).splitlines()[0][:80]}")
        if not isinstance(bound, dict) or bound.get("error"):
            raise _rewrite.Decline("shape", "the WHERE literals could not be bound")
        exprs = ((bound.get("plans") or [{}])[0]).get("expressions") or []
        if len(exprs) != len(items):
            raise _rewrite.Decline("shape", "the bound WHERE literals do not line up")
        out = []
        for (node, ct, exact_double), ex in zip(items, exprs):
            try:
                ops = _literals.operands(ex)
                colops = [o for o in ops if self._bound_is_column(o)]
                if len(colops) != 1:
                    raise _rewrite.Decline("shape", "a WHERE term DuckDB bound with no single column side")
                colop = colops[0]
                cast_to, col_type = _literals.column_side(colop)
                cmp_type = colop.get("return_type") or {}
                dom = _literals.decide_domain(ct, cast_to, col_type, cmp_type, exact_double)
                parse_lits = self._term_literals(node)
                lit_ops = [o for o in ops if o is not colop]
                cacheable = len(parse_lits) == len(lit_ops)
                pairs, chains = [], []
                for k, o in enumerate(lit_ops):
                    if (o.get("return_type") or (o.get("value") or {}).get("type")) != cmp_type:
                        raise _rewrite.Decline("shape", "a literal DuckDB compares in another type than its column")
                    c, casts = _literals.literal_chain(o)
                    p = parse_lits[k] if cacheable else None
                    if not (isinstance(p, dict) and p.get("class") == "CONSTANT"
                            and (p.get("value") or {}) == (c.get("value") or {})):
                        cacheable = False                 # the binder changed the literal: no rule per shape
                    if (c.get("value") or {}).get("is_null"):
                        continue
                    pairs.append((c, casts, cmp_type))
                    chains.append((casts, cmp_type))
                out.append(("rule", dom, chains) if cacheable else ("bound", dom, pairs))
            except _rewrite.Decline as e:
                out.append(("decline", e.reason, e.detail))
        return out

    @staticmethod
    def _bound_is_column(x) -> bool:
        while isinstance(x, dict) and _literals._is_cast(x):
            x = _literals._cast_child(x)
        return isinstance(x, dict) and x.get("expression_class") in ("BOUND_COLUMN_REF", "BOUND_REF")

    def _join_text_has_literal(self, low) -> bool:
        """Does an uploaded join's FROM / edge text (what its set is built from)
        hold a constant? Read off DuckDB's own parse of it; when that cannot be
        read, assume it does (a decision per literal tuple costs speed only)."""
        text = "SELECT 1 FROM " + low.from_text + (f" WHERE {low.edge_where}" if low.edge_where else "")
        try:
            tree = json.loads(self._serialize(text))
        except Exception as e:
            _interrupt.raise_if_interrupt()
            if _is_interrupt(e):
                raise
            return True
        if not isinstance(tree, dict) or tree.get("error"):
            return True

        def walk(o) -> bool:
            if isinstance(o, dict):
                if o.get("class") == "CONSTANT":
                    return True
                return any(walk(v) for v in o.values())
            if isinstance(o, list):
                return any(walk(v) for v in o)
            return False
        return walk(((tree.get("statements") or [{}])[0].get("node") or {}).get("from_table")) or \
            walk(((tree.get("statements") or [{}])[0].get("node") or {}).get("where_clause"))

    def _replan_literals(self, sql: str, cached: _rewrite.Plan) -> Optional[_rewrite.Plan]:
        try:
            plan, _low, _computed = self._match(sql, "upload" if cached.tag and ":joinu-" in cached.tag else "device")
        except _rewrite.Decline:
            return None
        if plan.keys != cached.keys:
            return None
        plan.guards = cached.guards
        plan.key_type, plan.val_type, plan.scale = cached.key_type, cached.val_type, cached.scale
        plan.outputs, plan.tag = cached.outputs, cached.tag
        plan.exact, plan.pred_types = cached.exact, cached.pred_types
        plan.native_avg_decimal = cached.native_avg_decimal     # check_types is not run again here
        if plan.vals != cached.vals:
            return None
        plan.val_types, plan.scales = cached.val_types, cached.scales
        plan.keys, plan.key_types, plan.pack, plan.dict_key = cached.keys, cached.key_types, cached.pack, cached.dict_key
        _rewrite.key_predicate_columns(plan)
        if plan.pred_cols != cached.pred_cols:
            return None
        if plan.form == "topk" and cached.form != "topk":
            plan.form = cached.form
        # the new literals, as DuckDB compares them (a template's literal can move
        # between a value the lane holds and one it cannot, or between types)
        plan.term_types = cached.term_types
        plan.term_bounds = cached.term_bounds
        try:
            self._resolve_literals(plan)        # the program itself is drawn by render(), inside its own guard
        except _rewrite.Decline as e:
            self._log(f"declined (re-planned literals): {e.detail}")
            return None
        return plan

    def _decide_split(self, sql: str, inner_out: Optional[int] = None) -> Optional[Decision]:
        """§4.11: answer the GROUP BY on the device and let DuckDB evaluate
        the expressions over its aggregates (and a compound HAVING) on top."""
        try:
            names = [r[0] for r in self._describe(sql)]
            tmpl = json.loads(self._serialize(f"SELECT 1 FROM {_split.PLACEHOLDER}"))
            tree = self._serialize(sql)
            parts = _split.split(tree, names, tmpl)                       # §4.11 / §4.12
            reagg = parts is None
            if parts is None:
                parts = _split.split_distinct(tree, names, tmpl)          # §4.17
            if parts is None:
                return None
            inner_sql, outer_sql = (self._deserialize(x)
                                    for x in parts[:2])
            is_global = parts[2]
        except duckdb.BinderException as e:
            # a subquery the nested pass lifted out of its statement can be correlated (TPC-H Q2:
            # `p_partkey` belongs to the outer query): it does not bind on its own, by design
            self._log(f"split: the statement does not bind on its own (correlated): {str(e).splitlines()[0][:120]}")
            return None
        except Exception as e:
            _interrupt.raise_if_interrupt()
            self._log(f"split failed: {e}")
            return None
        if outer_sql.count(_split.PLACEHOLDER) != 1:
            return None
        # the split's outer statement returns one row per group of the inner
        # one, so the consumer of §4.23 is whatever consumes THIS statement
        d = self._decide(inner_sql, allow_split=False, reagg=reagg, global_agg=is_global,
                         inner_out=inner_out)
        if not d.rewritten:
            self._log(f"split: the inner GROUP BY declined ({d.reason})")
            return Decision(False, d.reason, why=d.why or "the GROUP BY under the expressions declined",
                            inner_relaxable=d.inner_relaxable, literal_sensitive=d.literal_sensitive)
        head, tail = outer_sql.split(_split.PLACEHOLDER)
        if is_global:
            # no GROUP BY: one row even when nothing qualifies, as native
            d.wrap = (head + "(SELECT 1) AS gpudb_one LEFT JOIN (", ") AS gpudb_q ON (true)" + tail)
        else:
            d.wrap = (head + "(", ") AS gpudb_q" + tail)
        d.literal_sensitive = True          # the outer text carries this statement's literals
        if d.form == "plain":
            d.form = "projected"
        return d

    def _decide(self, sql: str, allow_split: bool = True, reagg: bool = False,
                global_agg: bool = False, inner_out: Optional[int] = None) -> Decision:
        """Device path first; a join it cannot express falls back to uploading
        the join's result (§4.13); expressions over aggregates fall back to the
        split (§4.11), whose inner statement comes back through here.
        `inner_out`: §4.23 — this statement's groups are consumed inside DuckDB
        by a statement that returns that many rows."""
        d = self._decide_once(sql, "device", reagg, global_agg, inner_out)
        if d.rewritten or d.reason != "shape" or not getattr(self, "_exact", False):
            return d
        if d.is_join and getattr(self, "_join", False):
            du = self._decide_once(sql, "upload", reagg, global_agg, inner_out)
            if du.rewritten or du.reason != "shape":
                return du
        if allow_split:
            ds = self._decide_split(sql, inner_out)
            if ds is not None:
                if not ds.rewritten and d.literal_sensitive:
                    ds.literal_sensitive = True     # the literals declined the device form first
                return ds
        return d

    def _decide_once(self, sql: str, mode: str, reagg: bool = False,
                     global_agg: bool = False, inner_out: Optional[int] = None) -> Decision:
        self._inner_admit = ""
        d = self._decide_body(sql, mode, reagg, global_agg, inner_out)
        d.inner_out = inner_out
        if d.rewritten and self._inner_admit and not d.why:
            d.why = self._inner_admit
        try:
            d.is_join = _join.is_join_statement(self._serialize(sql))
        except Exception:
            _interrupt.raise_if_interrupt()
            pass
        return d

    def _decide_body(self, sql: str, mode: str, reagg: bool = False,
                     global_agg: bool = False, inner_out: Optional[int] = None) -> Decision:
        if global_agg and not getattr(self, "_global", False):
            return Decision(False, "backend", why="this backend has no global masked aggregate")
        try:
            plan, low, computed = self._match(sql, mode)
        except _rewrite.Decline as e:
            if e.detail:
                self._log(f"declined ({e.reason}, {mode}): {e.detail}")
            return Decision(False, e.reason, why=e.detail or "")
        except Exception as e:
            _interrupt.raise_if_interrupt()
            if _is_interrupt(e):
                raise
            self._log(f"rewrite error: {e}")
            return Decision(False, "error", why=str(e)[:160])
        if low is None:
            ident, why = self._resolve_table(plan.catalog, plan.schema, plan.table)
            if ident is None:
                return Decision(False, why)
            columns, probe_from = ident.columns, ident.fqn
            idents = [ident]
            col_home = lambda c: (ident, c)                     # noqa: E731
            base_from = f"{ident.fqn} AS {_join.OUTER_ALIAS}"
        else:
            # a key join lowered to one virtual table: the root (fact) table
            # carries the identity, every column knows its own table
            ident = low.tables[low.root].ident
            columns = low.columns
            probe_from = (low.from_sql + " gpudb_j") if not isinstance(low, _join.LoweredUpload) else ""
            idents = [t.ident for t in low.tables]
            col_home = lambda c: (low.tables[low.colmap[c][0]].ident, low.colmap[c][1])   # noqa: E731
            base_from = (low.from_sql + " gpudb_j0") if not isinstance(low, _join.LoweredUpload) else ""
        upload_mode = isinstance(low, _join.LoweredUpload)
        if upload_mode:
            # §4.13: the set holds the join's result; how big is it? (one native join, once per template)
            where = f" WHERE {low.edge_where}" if low.edge_where else ""
            try:
                join_rows = _one(self._raw.execute(f"SELECT count(*) FROM {low.from_text}{where}"))[0]
            except Exception as e:
                _interrupt.raise_if_interrupt()
                self._log(f"join count failed: {e}")
                return Decision(False, "error", is_join=True)
            biggest = max(t.rows for t in low.tables)
            if join_rows > min(4 * biggest, 0xFFFFFFFF - 64):
                self._log(f"declined (threshold): the join returns {join_rows} rows from tables of at most {biggest}")
                return Decision(False, "threshold", is_join=True,
                                why=f"the join returns {join_rows} rows from tables of at most {biggest}")
            columns = dict(columns)
            for cname, comp in computed.items():
                columns[cname] = comp.lane_type
            names = list(dict.fromkeys(list(plan.keys or [plan.key]) + list(plan.vals or ([plan.val] if plan.val else []))
                                       + list(plan.pred_cols)))
            probe_from = low.derived(names, computed, with_rowid=False) + " gpudb_c"
        elif computed:
            # computed lanes (§4.10) are columns of the statement from here on;
            # decision-time probes read them from a derived table
            columns = dict(columns)
            for cname, comp in computed.items():
                columns[cname] = comp.lane_type
            proj = ", ".join(
                (f"CAST({c.probe_sql} AS TINYINT)" if c.native_type == "BOOLEAN" else c.probe_sql) + f' AS {_rewrite.quote_ident(n)}'
                for n, c in computed.items())
            probe_from = f"(SELECT *, {proj} FROM {base_from}) gpudb_c"
        try:
            plan.native_avg_decimal = getattr(self, "_has_avg_decimal", False)
            _rewrite.check_types(plan, columns, exact=getattr(self, "_exact", False),
                                 avg_float_bits=getattr(self, "_avg_float_bits", 0))
        except _rewrite.Decline as e:
            return Decision(False, e.reason, why=e.detail or "")
        # thresholds: the row count floor (§9.1); group estimate comes from
        # the resident set once it exists
        nrows = (max(t.rows for t in low.tables) if low is not None     # the largest joined table decides
                 else _one(self._raw.execute(f"SELECT count(*) FROM {ident.fqn}"))[0])
        # §4.23: the floor asks whether there is enough work to be worth a
        # device at all, so it counts the rows the statement's answer depends
        # on — including the ones a subquery lane (§4.18) reads. A statement
        # over a small table whose WHERE holds `NOT EXISTS (SELECT … FROM
        # <big>)` makes native read <big> on every run; the device reads it
        # once, into the lane. The join bounds already make that argument
        # ("native runs a join whatever the FROM says"); the floor did not.
        floor_rows_seen, floor_from = nrows, ""
        for c in computed.values():
            for dep in c.dep_tables:
                try:
                    dr = int(_one(self._raw.execute(f"SELECT count(*) FROM {dep.fqn}"))[0])
                except Exception as e:
                    _interrupt.raise_if_interrupt()
                    self._log(f"lane table row count failed: {e}")
                    continue
                if dr > floor_rows_seen:
                    floor_rows_seen, floor_from = dr, dep.table
        if floor_rows_seen < self._floor_rows:
            return Decision(False, "threshold",
                            why=f"{nrows} rows < the {self._floor_rows}-row floor")
        if floor_rows_seen > nrows:
            self._inner_admit = (f"the row floor counted the {floor_rows_seen} rows of {floor_from}, which a "
                                 f"subquery lane reads, beside the {nrows} of the statement's own FROM")
            self._log("floor: " + self._inner_admit)
        # NULLs and the overflow bound from zonemap statistics
        stats: Dict[str, Dict[str, Any]] = {}
        # a key column can also be a predicate column (key_predicate_columns): probe it once
        stat_cols = list(dict.fromkeys(list(plan.keys or [plan.key]) + ([plan.val] if plan.val else [])
                                       + list(plan.pred_cols)))
        for col in stat_cols:
            if col in computed:
                st = None
                if col in (plan.keys or [plan.key]):
                    # a computed key: bounds and the distinct estimate from one scan
                    try:
                        # the bounds as DuckDB's own text, as stats() gives them for a
                        # plain column: fetched as values, an infinite DATE / TIMESTAMP
                        # became Python's date.max / datetime.max — a finite bound, which
                        # a packed key then sized its slots by
                        qc = _rewrite.quote_ident(col)
                        mn, mx, uq, nn = _one(self._raw.execute(
                            f'SELECT CAST(min({qc}) AS VARCHAR), CAST(max({qc}) AS VARCHAR), '
                            f'approx_count_distinct({qc}), count(*) - count({qc}) FROM {probe_from}'))
                        if low is not None and not upload_mode and plan.exact and plan.packed:
                            # a device join uploads the key lane over the WHOLE key table
                            # (_join.plan_residency), not over the joined rows: a packed
                            # component's bounds must cover exactly those rows, or a fact
                            # row without a match, outside the joined rows' range, makes
                            # every upload refuse (GPUDB_IMAGE) a statement that is right
                            kt = low.tables[computed[col].table].ident
                            mn, mx = _one(self._raw.execute(
                                f"SELECT CAST(min({computed[col].sql}) AS VARCHAR), "
                                f"CAST(max({computed[col].sql}) AS VARCHAR) FROM {kt.fqn} AS {_join.OUTER_ALIAS}"))
                        st = _resolve.ColumnStats(has_null=bool(nn), min=None if mn is None else str(mn),
                                                  max=None if mx is None else str(mx), approx_unique=int(uq))
                    except Exception as e:
                        _interrupt.raise_if_interrupt()
                        self._log(f"computed key statistics failed: {e}")
            else:
                st = _resolve.column_stats(self._raw, *col_home(col))
            if plan.exact:
                # the exact path keeps NULLs and never wraps: statistics are
                # informative only (thresholds), never a gate
                if st is not None:
                    stats[col] = {"has_null": st.has_null, "min": _bound(st.min), "max": _bound(st.max),
                                  "approx_unique": st.approx_unique,
                                  "min_raw": st.min, "max_raw": st.max}   # temporal bounds stay text
                continue
            if st is None or st.has_null:
                return Decision(False, "nulls",
                                why=f"no statistics for {col}" if st is None else f"{col} carries NULLs")
            stats[col] = {"has_null": st.has_null, "min": _bound(st.min), "max": _bound(st.max),
                          "approx_unique": st.approx_unique}
            if col == plan.val and plan.needs_sum:
                try:
                    bound = max(abs(float(st.min)), abs(float(st.max))) * (10 ** plan.scale)
                except ValueError:
                    return Decision(False, "overflow",
                                    why=f"the bounds of {col} do not read as numbers")
                if nrows * bound >= 2.0 ** 63:
                    return Decision(False, "overflow",
                                    why=f"{nrows} rows x a bound of {bound:.0f} can pass 2^63")
        if plan.dict_key or any(t in _rewrite._STRING_TYPES for t in plan.pred_types.values()):
            # byte-wise dictionary: only under binary collation, column and session
            coll = (self._settings["default_collation"] or "").lower()
            if coll and coll != "binary":
                return Decision(False, "collation")
            try:
                for idn in idents:
                    ddl = _one(self._raw.execute("SELECT sql FROM duckdb_tables() WHERE table_oid = ?", [idn.oid]))
                    if ddl and ddl[0] and "COLLATE" in ddl[0].upper():
                        return Decision(False, "collation")
            except Exception:
                _interrupt.raise_if_interrupt()
                return Decision(False, "collation")
        # packed keys (§4.4): each component's integer image bounds from stats()
        pack_src: List[Optional[Tuple[Any, str, str]]] = []
        if plan.exact and plan.packed:
            pack = []
            for kc, kt in zip(plan.keys, plan.key_types):
                pack_src.append(None if kc in computed else (*col_home(kc), kt))
                st = stats.get(kc) or {}
                lo, hi = _rewrite.stat_image(st.get("min_raw"), kt), _rewrite.stat_image(st.get("max_raw"), kt)
                if lo is None or hi is None or hi < lo:
                    return Decision(False, "shape")
                pack.append((lo, hi - lo + 2))
            stride, packs = 1, []
            for mn, rng in reversed(pack):
                if stride > (2 ** 63 - 1) // rng:
                    return Decision(False, "shape")      # does not fit in 64 bits: native
                packs.append((mn, rng, stride))
                stride *= rng
            plan.pack = list(reversed(packs))
        # every WHERE literal as DuckDB compares it (_literals): a computed lane is
        # compared as its expression's own type, not as its lane's; a BIGINT
        # column's zone-map bounds come from the statistics read just above
        plan.term_types = {w.col: (computed[w.col].native_type if w.col in computed else columns.get(w.col, ""))
                           for w in plan.where}
        plan.term_bounds = {c: (stats[c].get("min"), stats[c].get("max")) for c in plan.term_types
                            if c in stats and c not in computed}
        try:
            self._resolve_literals(plan)
        except _rewrite.Decline as e:
            self._log(f"declined ({e.reason}): {e.detail}")
            # a decline that this statement's LITERALS caused: another literal of the
            # same template is another statement (`bi > 1e3` then `bi > 1000`)
            return Decision(False, e.reason, why=e.detail or "", literal_sensitive=True)
        # per-backend thresholds (§9.1): distinct-count estimate of the key and,
        # under a WHERE, the selectivity of THIS statement's literals (one
        # count(*) scan at decision time, cached with the template)
        if plan.exact and getattr(self, "_thresholds", True):
            # §4.12: an aggregate without GROUP BY has exactly one group and no
            # output-size risk, so neither the zone map nor the distinct-count
            # scan says anything about it
            est = 1 if global_agg else (stats.get(plan.key) or {}).get("approx_unique")
            if not global_agg and len(plan.keys) > 1:
                est = 1
                for kc in plan.keys:
                    u = (stats.get(kc) or {}).get("approx_unique")
                    est = None if (u is None or est is None) else est * u
                if est is not None:
                    est = min(est, nrows)
            if est is None and not global_agg:
                # no zone-map estimate (VARCHAR columns carry none): count the key's distinct
                # values once — one scan per statement template
                try:
                    cols = ", ".join(_rewrite.quote_ident(kc) for kc in plan.keys)
                    src = probe_from if probe_from else ident.fqn
                    est = int(_one(self._raw.execute(
                        f"SELECT approx_count_distinct(hash({cols})) FROM {src}"))[0])
                except Exception as e:
                    _interrupt.raise_if_interrupt()
                    self._log(f"distinct-count probe failed: {e}")
            sel = None
            if plan.where:
                try:
                    kept, total = _one(self._raw.execute(
                        f"SELECT count(*) FILTER (WHERE {_rewrite.where_sql(plan)}), count(*) "
                        f"FROM {probe_from}"))
                    sel = (kept / total) if total else 0.0
                    # there cannot be more groups than rows that survive the WHERE (the
                    # product of several keys' distinct counts overshoots wildly under a filter)
                    if est is not None:
                        # few rows survive next to the number of distinct key tuples: a dictionary
                        # key decodes per returned row, not by joining the whole dictionary
                        # (Q18: 57 groups out of 1.5M entries, 416 ms vs 4 ms; all 1.5M groups
                        # out: 1410 ms joined vs 2200 ms per key — the crossover is near a third)
                        plan.decode_per_key = bool(plan.dict_key) and int(kept) * 4 <= est
                        est = max(1, min(est, int(kept)))
                except Exception as e:
                    _interrupt.raise_if_interrupt()
                    self._log(f"selectivity probe failed: {e}")
                    return Decision(False, "threshold",
                                    why=f"the WHERE's selectivity could not be measured: {str(e)[:100]}")
            # a lane with a subquery (EXISTS / IN / correlated scalar, §4.18) makes native run a
            # join too, whatever the FROM says: the join bounds apply
            ok, why = _thresholds.decide(self._backend, plan.form, est, sel, bool(plan.where),
                                         join=low is not None or any(c.dep_tables for c in computed.values()), payloads=max(1, len(plan.vals)),
                                         string_key=bool(plan.dict_key),
                                         limited=plan.limit is not None and plan.limit <= 10_000,
                                         computed_payloads=sum(1 for v in set(plan.vals) if v in computed),
                                         reaggregated=reagg, global_agg=global_agg, rows=nrows,
                                         where_terms=len(plan.where), inner_out=inner_out)
            if not ok:
                self._log(f"threshold: {why}")
                # §4.23: would the same bounds admit it if DuckDB consumed its
                # groups instead of the client? (the same pure call, no probe)
                relax = inner_out is None and _thresholds.decide(
                    self._backend, plan.form, est, sel, bool(plan.where),
                    join=low is not None or any(c.dep_tables for c in computed.values()),
                    payloads=max(1, len(plan.vals)), string_key=bool(plan.dict_key),
                    limited=plan.limit is not None and plan.limit <= 10_000,
                    computed_payloads=sum(1 for v in set(plan.vals) if v in computed),
                    reaggregated=reagg, global_agg=global_agg, rows=nrows,
                    where_terms=len(plan.where), inner_out=0)[0]
                if inner_out is None and not relax:
                    blocked = _thresholds.inner_blocked(self._backend, est, sel, bool(plan.where), nrows)
                    if blocked:
                        why = f"{why}; {blocked}"
                return Decision(False, "threshold", why=why, inner_relaxable=bool(relax))
            if why:                          # §4.23: names the rule that admitted it
                self._inner_admit = (self._inner_admit + "; " + why) if self._inner_admit else why
        try:
            _rewrite.apply_describe(plan, self._describe(sql))
        except _rewrite.Decline as e:
            return Decision(False, e.reason, why=e.detail or "")
        except Exception as e:
            _interrupt.raise_if_interrupt()
            self._log(f"describe failed: {e}")
            if isinstance(e, duckdb.CatalogException):
                # a FROM name that is not a table here: a Python object DuckDB
                # reads from the caller's scope (§3.3), or DuckDB's own error
                return Decision(False, "not_found",
                                why="DuckDB does not bind the statement the way it was planned ("
                                    + str(e).splitlines()[0][:160] + "); it answers it as written")
            return Decision(False, "error")
        if global_agg:
            # §4.12: from here the plan has no GROUP BY, and the key lane goes
            # with it — over a single table (the set names no key lane at all)
            # and over a join alike (an uploaded set's lane-0 slot arrives NULL
            # and is dropped at publish; a device join gathers no key lane).
            # Nothing uploads, stores or sorts a key for these statements.
            _rewrite.make_global(plan)
        q = (lambda c: computed[c].sql if c in computed else _rewrite.quote_ident(c))   # noqa: E731
        if low is None:
            try:
                plan.tag = ident.tag(plan.upload_columns) + (":global" if plan.no_key else "")
            except ValueError:
                return Decision(False, "shape")
            d = Decision(True, "", plan=plan, fqn=ident.fqn, tag=plan.tag,
                         upload_sql=_rewrite.upload_sql(plan, f"{ident.fqn} AS {_join.OUTER_ALIAS}", q),
                         form=plan.form)
            if getattr(self, "_store", False):
                # stage B: the set is a view over the table's store; only lanes the store lacks are uploaded
                lanes = _rewrite.store_lanes(plan, q)
                # a lane that is a plain column is stored at most as wide as its type;
                # a computed lane, a packed or dictionary key and a DECIMAL image take 8
                if len(plan.keys) == 1 and plan.keys[0] not in computed and plan.key_types:
                    d.lane_widths[plan.key_field] = lane_width(plan.key_types[0])
                if plan.val and plan.val not in computed:
                    d.lane_widths[plan.val] = lane_width(plan.val_types.get(plan.val, plan.val_type))
                for c in plan.pred_cols:
                    if c not in computed:
                        d.lane_widths[c] = lane_width(plan.pred_types.get(c, ""))
                self._narrow_widths(ident, d.lane_widths)
                d.key_lane = "" if plan.no_key else (("k#" + plan.key_field) if plan.dict_key else plan.key_field)
                d.store_key = f"gpudb:v1:{ident.catalog}:{ident.schema}:{ident.table}:{ident.oid}"
                d.store_lanes = [l[0] for l in lanes]
                d.store_all = lanes
        else:
            try:
                jr = (_join.plan_upload_residency(low, plan, computed,
                                                  env=self._env_token(tuple(n for n in _LANE_SETTINGS if n in (
                                                      self._decision_lane_names or set(_LANE_SETTINGS)))))
                      if isinstance(low, _join.LoweredUpload)
                      # a join over base sets is materialised in the extension: no
                      # setting reaches the materialisation, and a computed lane in a
                      # base set carries its settings in its own name, which is in the
                      # base set's tag and so in the final set's digest (§5.11)
                      else _join.plan_residency(low, plan, computed))
            except _rewrite.Decline as e:
                self._log(f"declined ({e.reason}): {e.detail}")
                return Decision(False, e.reason, why=e.detail or "")
            except ValueError:
                return Decision(False, "shape")          # an identifier the tag cannot carry
            plan.tag = jr.tag
            plan.guards = [(g, f) for g, f, _i in jr.guards]
            d = Decision(True, "", plan=plan, fqn=jr.root_fqn or ident.fqn, tag=plan.tag,
                         upload_sql=jr.upload_sql, form=plan.form, join=jr)
        d.literal_sensitive = any(c.has_constant for c in computed.values())
        if upload_mode and not d.literal_sensitive and self._join_text_has_literal(low):
            # §4.13: the uploaded set IS the join's result, so a literal in its ON or
            # WHERE edge is inside the set (and its name), not in the rewritten
            # statement: re-planning another literal over the same set answered for
            # the old one (`ON t.k = d.k AND t.z IN (0.45e0, 2)` then `IN (0.45e0,
            # 10000000000000000000000)`). Each literal tuple is its own decision.
            d.literal_sensitive = True
        if plan.exact and plan.packed:
            d.pack_src, d.pack_epoch = pack_src, -2
        # §4.6: a BIGINT WHERE column whose bounds admitted, or may admit for another
        # literal of the template, a DOUBLE literal — every write the wrapper sees
        # re-takes the decision (_write_seq); one it does not see is caught here
        d.bounds_src = {c: col_home(c) for c, b in (plan.term_bounds or {}).items()
                        if _literals.term_type(_rewrite.term_type(plan, c)) == "BIGINT" and _literals.bigint_exact(b)}
        if d.bounds_src:
            d.pack_epoch = -2
        # §5.5: what the set(s) will hold — an uploaded join its result, a device join at most its
        # largest (probe) table, each base set its own table
        d.set_rows = int(join_rows) if upload_mode else int(nrows)
        if d.join is not None and not upload_mode:
            d.base_rows = {b.tag: int(low.tables[b.table].rows) for b in d.join.base if not b.sentinel}
        # §4.18: tables read only inside subquery lanes get a row-count sentinel and a guard
        covered = {(i.catalog, i.oid) for i in idents}
        extra: List[_resolve.Identity] = []
        for c in computed.values():
            for t in c.dep_tables:
                if (t.catalog, t.oid) not in covered:
                    covered.add((t.catalog, t.oid))
                    extra.append(t)
        if extra:
            try:
                sent = [_join.BaseSet(table=0, tag=t.tag(["rows"]) + ":sentinel", fqn=t.fqn, sentinel=True,
                                      upload_sql="SELECT gpu_note_rows('%s', (SELECT count(*) FROM %s))" % (
                                          (t.tag(["rows"]) + ":sentinel").replace("'", "''"), t.fqn))
                        for t in extra]
            except ValueError:
                return Decision(False, "shape")
            if d.join is not None:
                d.join.base = list(d.join.base) + sent
                d.join.guards = list(d.join.guards) + [(b.tag, b.fqn, t) for b, t in zip(sent, extra)]
                plan.guards = [(g, f) for g, f, _i in d.join.guards]
            else:
                d.sentinels = sent
                plan.guards = [(plan.tag, ident.fqn)] + [(b.tag, b.fqn) for b in sent]
        # §4.12: the C++ statement rewriter has no global form — it matches a
        # GROUP BY and nothing else — so a global plan is rendered by the
        # reference renderer alone, as the split's outer statement already is.
        scalar_tag, scalar_tree = plan.tag, None
        if self._has_rewrite_scalar and not plan.global_agg:
            # A DOUBLE / FLOAT WHERE column whose zone map holds NaN or an
            # infinity has always declined here: its bound reached the
            # renderer's context as `NaN` / `Infinity`, which is not JSON, and the
            # renderer failed on it (reason 'error'). The bounds are now written
            # as null (_bound), which would admit these statements; admitting
            # them is a change of its own, with its own tests on both backends,
            # so until then they decline — with a sentence that says why.
            for c in plan.pred_cols:
                st = stats.get(c) or {}
                if (columns.get(c, "").upper() in ("DOUBLE", "FLOAT", "REAL")
                        and any(isinstance(_num(st.get(k)), float) and not math.isfinite(_num(st.get(k)))
                                for k in ("min_raw", "max_raw"))):
                    return Decision(False, "double",
                                    why=f"the zone map of {c} holds NaN or an infinity, and a GROUP BY under "
                                        f"a WHERE on such a column is not on the device yet")
            # The extension's pure scalar is the authority on the decision and
            # renders the statement for these literals; `ready` is passed as
            # true because residency is enforced here, not in the scalar, and
            # the decision must not depend on it.
            #
            # A packed key's lane name carries its bounds (Plan.key_suffix); the
            # extension's renderer reads the key's components off the tag's key
            # field, so it is handed the tag without exactly that suffix, and the
            # suffix is put back into the statement it renders.
            if plan.key_suffix:
                parts = plan.tag.split(":")
                cols6 = parts[6].split(",") if len(parts) > 6 else []
                if cols6 and cols6[0] == plan.key_field and cols6[0].endswith(plan.key_suffix):
                    cols6[0] = cols6[0][:-len(plan.key_suffix)]
                    scalar_tag = ":".join(parts[:6] + [",".join(cols6)] + parts[7:])
            ctx = {
                "tag": scalar_tag,
                "exact": plan.exact,
                "keys": [{"name": kc, "type": kt, **({"min": mn, "max": mn + rng - 2} if plan.packed else {})}
                         for kc, kt, (mn, rng, _st) in zip(plan.keys, plan.key_types,
                                                          plan.pack if plan.packed else [(0, 2, 1)] * len(plan.keys))],
                "table": {"catalog": ident.catalog, "schema": ident.schema, "name": ident.table,
                          "oid": ident.oid},
                "columns": {c: {"type": t, "scale": (_rewrite.decimal_scale(t) or (0, 0))[1]}
                            for c, t in columns.items()},
                "backend": self._backend, "rows": nrows, "ready": True,
                "decode_per_key": bool(getattr(plan, "decode_per_key", False)),
                "default_order": "DESC" if self._settings["default_order"].upper().startswith("DESC") else "ASC",
                "default_null_order": self._settings["default_null_order"],
                "default_collation": self._settings["default_collation"],
                "outputs": [{"name": o.name, "type": o.native_type} for o in plan.outputs],
                "thresholds": {"min_rows": self._floor_rows},
                "stats": stats,
            }
            if low is not None:
                ctx["guards"] = [{"tag": g, "catalog": i.catalog, "schema": i.schema, "table": i.table}
                                 for g, _f, i in d.join.guards]
            elif d.sentinels:
                ctx["guards"] = [{"tag": scalar_tag, "catalog": ident.catalog, "schema": ident.schema,
                                  "table": ident.table}] + \
                                [{"tag": b.tag, "catalog": t.catalog, "schema": t.schema, "table": t.table}
                                 for b, t in zip(d.sentinels, extra)]
            try:
                tree = (getattr(plan, "lowered_tree", None)
                        or (low.tree_json if low is not None else self._serialize(sql)))
                if _ast_compat.ENGINE_MAJOR >= 2:
                    # rendered through for_renderer, as every other tree is on 2.0
                    r = _one(self._raw.execute("SELECT gpu_rewrite_ast(?, ?)", [tree, json.dumps(ctx)]))[0]
                    out = json.loads(r)
                    row = (r, self._deserialize(r) if (out.get("gpudb") or {}).get("rewritten") else None)
                else:
                    row = _one(self._raw.execute(
                        "SELECT r, json_deserialize_sql(r) FROM (SELECT gpu_rewrite_ast(?, ?) AS r) s",
                        [tree, json.dumps(ctx)]))
                    if row[1] is not None and ('"DOUBLE"' in row[0] or '"FLOAT"' in row[0]):
                        # 1.5's renderer writes a DOUBLE constant as a DECIMAL: the
                        # wrapper's renderer pass draws it as the DOUBLE it is
                        row = (row[0], self._deserialize(row[0]))
                info = (json.loads(row[0]).get("gpudb") or {})
            except Exception as e:
                _interrupt.raise_if_interrupt()
                self._log(f"gpu_rewrite_ast failed: {e}")
                return Decision(False, "error")
            if not info.get("rewritten"):
                if info.get("reason") in ("not_resident", "threshold"):
                    pass                       # static checks passed; residency is ours
                elif _scalar_literal_decline(info):
                    # The extension's renderer turned these LITERALS down (`z = 2.5`, a
                    # CAST('0.45' AS DOUBLE) that a round trip through the renderer
                    # writes on DuckDB 1.5, a HAVING DOUBLE); the reference renderer
                    # draws every literal of a template after the first anyway, and
                    # draws this one.
                    self._log(f"scalar declined a literal ({info.get('detail', '')}); rendering in Python")
                else:
                    self._log(f"scalar declined ({info.get('reason')}: {info.get('detail', '')}); "
                              f"reference matcher accepted — following the scalar")
                    return Decision(False, info.get("reason") or "shape",
                                    why=((info.get("detail") or "") +
                                         " (the extension's renderer declined)").strip())
            else:
                d.scalar_sql = row[1]
                d.form = info.get("form") or d.form
                scalar_tree = row[0]
        return self._settle_renderer(d, plan, scalar_tag, scalar_tree)

    def _settle_renderer(self, d: "Decision", plan: _rewrite.Plan, scalar_tag: str,
                         scalar_tree: Optional[str]) -> "Decision":
        """Which renderer draws a decided statement — the one rule, in this order.

        The decision's own literals (d.literals) are drawn ONCE, here:

          1. The reference WHERE program for these literals (_literals): a
             literal it cannot draw declines the decision now, as one that
             another literal of the template may not (literal-sensitive).
          2. The extension's statement (d.scalar_sql) is kept only when every
             one of these holds; the first that fails discards it:
               a. there is one: the plan is not a global aggregate (the
                  extension has no global form) and the extension rewrote it
                  (a decline for a LITERAL, _scalar_literal_decline, leaves the
                  statement to this renderer; any other decline declined it);
               b. its set name is the packed key's own (§4.4: the tag it was
                  handed without the bounds suffix is put back);
               c. it decodes no DATE / TIMESTAMP image (§4.25: its decode
                  raises for an infinity, which can arrive after the decision);
               d. its top-k tie window cannot bind a FROM name instead of the
                  output (§6);
               e. its WHERE program is the reference program, text for text
                  (§4.6: it compares a FLOAT with the literal's DOUBLE, drops a
                  `<>` it cannot represent);
               f. its device HAVING filter is the reference one (§4.6: it
                  rescales a DOUBLE threshold in double arithmetic).
          3. Otherwise the reference renderer draws it, here (d.python_sql), so
             a statement it cannot draw declines with the decision instead of
             on every execution.

        At routing (_rewrite_text) the decided literals take whichever of the
        two is set; any other literal tuple is re-planned and drawn by the
        reference renderer every time — never from d.python_sql, which stands
        for d.literals alone — and a tie loss that re-points d.literals clears
        both (_note_ties_loss)."""
        prog = None
        if plan.where:
            try:
                prog = _rewrite._where_program(plan)
            except _rewrite.Decline as e:
                return Decision(False, e.reason, why=e.detail or "", literal_sensitive=True)
        why = ""
        if d.scalar_sql and scalar_tag != plan.tag:
            lit = "'" + scalar_tag.replace("'", "''") + "'"
            if lit in d.scalar_sql:
                d.scalar_sql = d.scalar_sql.replace(lit, "'" + plan.tag.replace("'", "''") + "'")
            else:
                why = "the packed key's set name is not in it"
        if d.scalar_sql and not why and _rewrite.decodes_temporal(plan):
            # the extension's renderer decodes a DATE / TIMESTAMP image with forms
            # that raise for `infinity` / `-infinity`; this renderer maps them back.
            # The extension's verdict above still decides whether it is rewritten.
            why = "it decodes a DATE / TIMESTAMP image"
        if d.scalar_sql and not why and d.form == "topk" and scalar_tree is not None \
                and _rewrite.tie_window_shadowed(
                    plan, _rewrite.relation_names(json.loads(_ast_compat.normalise_json(scalar_tree)))):
            # its tie guard names the output inside its window, where the name binds
            # the FROM first (`count(*) AS count`, `sum(v) AS r`); this renderer's
            # window ranks the output's expression
            why = "its tie window names an output the FROM shadows"
        if d.scalar_sql and not why and prog is not None \
                and ("'" + prog.replace("'", "''") + "'") not in d.scalar_sql:
            why = "its WHERE program differs from the reference one"
        mine = None
        if not d.scalar_sql or why or plan.having is not None:
            try:
                mine = _rewrite.render(plan, d.fqn, self._settings["default_order"])
            except Exception as e:
                _interrupt.raise_if_interrupt()
                if _is_interrupt(e):
                    raise
                if isinstance(e, _rewrite.Decline):
                    return Decision(False, e.reason, why=e.detail or "", literal_sensitive=True)
                self._log(f"the reference renderer failed: {type(e).__name__}: {e}")
                return Decision(False, "error", why=f"the reference renderer failed: {str(e)[:160]}",
                                literal_sensitive=True)
        if d.scalar_sql and not why and plan.having is not None \
                and _rewrite.device_having(mine) != _rewrite.device_having(d.scalar_sql):
            why = (f"its HAVING filter {_rewrite.device_having(d.scalar_sql)} differs from the "
                   f"reference {_rewrite.device_having(mine)}")
        if why:
            self._log(f"the extension's statement is not used ({why}); the reference renderer draws it")
            d.scalar_sql = ""
        if not d.scalar_sql:
            d.python_sql = mine
        return d


def connect(database: str = ":memory:", read_only: bool = False, config: Optional[dict] = None,
            *, extension: Optional[str] = None, transparent: bool = True,
            residency: str = "background", floor_rows: int = 1_000_000,
            idle_ms: float = 20.0, thresholds: bool = True, log=None,
            memory_budget=None) -> Connection:
    """duckdb.connect with the gpudb extension loaded and the transparent path
    on. `residency`: 'background' (upload in short row-id segments, each only
    while the connection is idle for `idle_ms`; §5.5), 'eager' (upload on first
    sighting, synchronously), 'manual' (v0.6 behaviour: only sets uploaded
    under an identity tag are used). `floor_rows`: tables smaller than this
    are never parsed (§0). `thresholds`: apply the per-backend shape thresholds
    (§9.1, gpudb/_thresholds.py); False rewrites every exact shape regardless
    of the predicted win — for parity testing, never for production.
    `memory_budget`: device memory the resident sets may use — bytes, or a string
    such as '16GB'; 0 or 'unlimited' removes the cap. Default: a quarter of
    unified memory on Apple silicon, half of device memory on a discrete GPU
    (§5.5). Under pressure the sets that save the most time per byte are the
    ones that stay: a candidate evicts the least valuable resident thing only
    when it is worth more per byte than that, and otherwise it is not uploaded
    and its statements keep running on DuckDB
    (`last_rewrite()["reason"] == "memory"`, with the arithmetic in `detail`)."""
    if residency not in ("background", "eager", "manual"):
        raise ValueError("residency must be 'background', 'eager' or 'manual'")
    cfg = dict(config or {})
    ext = _find_extension(extension)
    if ext:
        cfg.setdefault("allow_unsigned_extensions", "true")
    raw = duckdb.connect(database, read_only=read_only, config=cfg)
    if ext:
        raw.execute(f"LOAD '{ext}'")
    else:
        # no local build: the extension DuckDB itself has installed (INSTALL gpudb FROM community),
        # if any; without it every statement runs native and gpu_build_info() says so. A locally
        # INSTALLed unsigned build needs config={"allow_unsigned_extensions": "true"} to LOAD.
        try:
            raw.execute("LOAD gpudb")
        except duckdb.Error as e:
            _interrupt.raise_if_interrupt()
            if log:
                log(f"extension not loaded ({str(e).splitlines()[0][:120]}); every statement runs native")
    con = Connection(raw, transparent=transparent, residency=residency,
                     floor_rows=floor_rows, idle_ms=idle_ms, log=log, memory_budget=memory_budget,
                     read_only=read_only)
    con._thresholds = thresholds
    # §3.3: profiling or query logging asked for in the configuration observes
    # every statement from the first one on
    for k, v in cfg.items():
        if str(k).lower() == "enable_profiling":
            con._profiling = True
        elif str(k).lower() == "enable_logging" and str(v).strip().lower() not in ("false", "0", "off", ""):
            con._logging = True
    # §5.9: ':memory:' alone is private to this connection; ':memory:<name>' is
    # the process's shared instance of that name
    con._shared_memory = isinstance(database, str) and database.startswith(":memory:") and database != ":memory:"
    _OWNED[raw] = con._owner_ref = _OwnerRef(con)
    _relation_hooks_hold(con)
    con._rel_seen = con._manager._gpudb_rel_seen = 0
    return con


# §5.9: relation methods that can change data WITHOUT moving a row count —
# `update`, and `query(name, sql)` with anything but one SELECT — on a database
# a gpudb connection holds. An insert or a new table moves the row-count guard
# and a file database moves its file; these two move neither on an in-memory
# database (measured: with no hook, every other relation write is caught).
# They are attributed to their connection exactly: on DuckDB 2.x a relation
# carries it (`_con`, the very connection or cursor object that made it); on
# 1.x it does not, so a relation the wrapper hands out is tagged, and so is
# every relation derived from a tagged one. A relation that is not gpudb's —
# any other database or connection in the process — gets DuckDB's own bound
# method back from the class attribute, untouched: no frame, no counting, no
# changed signature or traceback. The methods are replaced on the class while
# at least one gpudb connection is open, and put back when the last closes.
_OWNED: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()    # raw connection -> _OwnerRef
_TAGGED: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()   # 1.x: relation -> _OwnerRef
# an RLock: the release also runs as a finalizer, which the garbage collector
# may call on this very thread while the lock is held
_HOOKS: Dict[str, Any] = {"lock": threading.RLock(), "holders": 0, "originals": {}, "has_con": None,
                          "factories": frozenset()}
_REL_RETURNS = ("-> _duckdb.DuckDBPyRelation", "-> duckdb.duckdb.DuckDBPyRelation", "-> duckdb.DuckDBPyRelation")


def _note_family_write(conn: "Connection") -> None:
    """A write this connection's family did not route: its members drop their
    sets and decisions before their next statement (_relation_write_check)."""
    m = conn._manager
    m._gpudb_writes = getattr(m, "_gpudb_writes", 0) + 1


class _OwnerRef:
    """Which gpudb connection a relation is from: the handle itself while it
    lives, else its family's root (a relation can outlive the cursor that made
    it, `con.cursor().sql(...)`; the cursor holds its root, not the reverse)."""
    __slots__ = ("conn", "root")

    def __init__(self, conn: "Connection"):
        self.conn, self.root = weakref.ref(conn), weakref.ref(conn._root())

    def __call__(self) -> Optional["Connection"]:
        return self.conn() or self.root()


def _relation_owner(rel) -> Optional["Connection"]:
    try:
        if _HOOKS["has_con"]:
            con = getattr(rel, "_con", None)
            ref = _OWNED.get(con) if con is not None else None
        else:
            ref = _TAGGED.get(rel)
    except TypeError:                         # not hashable / not weakly referable
        return None
    return ref() if ref is not None else None


def _tag_relation(rel, conn: "Connection"):
    """DuckDB 1.x: remember that this relation is `conn`'s (2.x reads `_con`)."""
    if _HOOKS["has_con"] is False and isinstance(rel, duckdb.DuckDBPyRelation):
        try:
            _TAGGED[rel] = conn.__dict__.get("_owner_ref") or _OwnerRef(conn)
        except TypeError:
            pass
    return rel


def _select_only(a, kw) -> bool:
    q = kw.get("sql_query", a[1] if len(a) > 1 else None)
    return isinstance(q, str) and ";" not in q and bool(_SELECT_START_RE.match(q))


def _user_traceback(tb):
    """The traceback without the wrapper's frames: its module frames and the
    synthetic frames _as_caller runs the call from."""
    keep = []
    while tb is not None:
        co = tb.tb_frame.f_code
        if not (co.co_filename.startswith(_PKG_DIR)
                or any(c is _AS_CALLER or type(c) is _Step for c in co.co_consts)):
            keep.append(tb)
        tb = tb.tb_next
    out = None
    for t in reversed(keep):
        out = types.TracebackType(out, t.tb_frame, t.tb_lasti, t.tb_lineno)
    return out


def _gpudb_relation_call(bound, kind: str, conn: "Connection"):
    """A gpudb relation's method: called from the caller's frame (§3.3),
    counted when it can write without moving a row count, and on 1.x its
    relation result tagged. A DuckDB error is the user's and comes back without
    the wrapper's frames below theirs."""
    def call(*a, **kw):
        writes = kind == "update" or (kind == "query" and not _select_only(a, kw))
        try:
            r = _as_caller(bound, *a, _all_frames=conn._scan_all_frames(), **kw)
        except Exception as e:
            raise e.with_traceback(_user_traceback(e.__traceback__))
        finally:
            if writes:
                _note_family_write(conn)
        return _tag_relation(r, conn) if kind != "update" else r
    functools.update_wrapper(call, bound)
    try:
        call.__signature__ = inspect.signature(bound)
    except (TypeError, ValueError):
        pass
    return call


class _RelationMethod:
    """The class attribute that stands in for one DuckDBPyRelation method."""
    __slots__ = ("orig", "kind")

    def __init__(self, orig, kind: str):
        self.orig, self.kind = orig, kind

    def __get__(self, inst, owner=None):
        bound = self.orig.__get__(inst, owner)
        if inst is None:
            return bound
        conn = _relation_owner(inst)
        return bound if conn is None else _gpudb_relation_call(bound, self.kind, conn)


def _install_relation_hooks() -> None:
    cls = getattr(duckdb, "DuckDBPyRelation", None)
    if cls is None:
        return
    has_con = "_con" in (getattr(cls, "__slots__", None) or ())
    kinds = {"update": "update", "query": "query"}
    if not has_con:
        # follow derivations: every method that returns a relation tags its result
        for name in dir(cls):
            if (name.startswith("_") and name not in ("__getattr__", "__getitem__")) or name in kinds:
                continue                      # `rel.k` / `rel["k"]` make a relation too
            doc = (getattr(getattr(cls, name, None), "__doc__", None) or "").split("\n", 1)[0]
            if any(m in doc for m in _REL_RETURNS):
                kinds[name] = "derive"
    originals = {}
    try:
        for name, kind in kinds.items():
            orig = cls.__dict__.get(name)
            if orig is None or not hasattr(orig, "__get__"):
                continue
            setattr(cls, name, _RelationMethod(orig, kind))
            originals[name] = orig
    except (AttributeError, TypeError):
        for name, orig in originals.items():
            setattr(cls, name, orig)
        return
    _HOOKS["originals"], _HOOKS["has_con"] = originals, has_con
    if not has_con:
        # the connection's methods that make a relation (`table`, `values`, `read_csv`, …)
        ccls = getattr(duckdb, "DuckDBPyConnection", None)
        _HOOKS["factories"] = frozenset(
            n for n in dir(ccls) if not n.startswith("_") and n not in ("sql", "query", "from_query")
            and any(m in (getattr(getattr(ccls, n, None), "__doc__", None) or "").split("\n", 1)[0]
                    for m in _REL_RETURNS))


def _remove_relation_hooks() -> None:
    cls = getattr(duckdb, "DuckDBPyRelation", None)
    for name, orig in _HOOKS["originals"].items():
        try:
            setattr(cls, name, orig)
        except (AttributeError, TypeError):
            pass
    _HOOKS["originals"] = {}


class _HookHold:
    __slots__ = ("held",)


def _relation_hooks_hold(conn: "Connection") -> None:
    with _HOOKS["lock"]:
        if _HOOKS["holders"] == 0:
            _install_relation_hooks()
        _HOOKS["holders"] += 1
    h = _HookHold()
    h.held = True
    conn._hook_hold = h
    weakref.finalize(conn, _relation_hooks_release, h)


def _relation_hooks_release(h: "_HookHold") -> None:
    with _HOOKS["lock"]:
        if not h.held:
            return
        h.held = False
        _HOOKS["holders"] -= 1
        if _HOOKS["holders"] == 0:
            _remove_relation_hooks()
