"""An interrupt belongs to the user's statement (docs/TRANSPARENT_DESIGN.md §5.2).

Everything the wrapper asks of DuckDB while it routes a statement — the
big-table probe, name resolution, a serialize, DESCRIBE, statistics, the
extension's renderer, an eager upload — runs on the user's connection, so
`con.interrupt()` (or Ctrl-C in a client) lands on whichever of them is running.
DuckDB itself would raise `InterruptException` for the statement; the wrapper
must too, and must keep nothing the interrupted helper half-learned (no
decision, no decline, no verdict, no half-built set).

Every handler in the wrapper that catches a broad exception calls
`raise_if_interrupt()` first. On the residency worker's own thread an
interrupt is the worker's (§5.5: it interrupts its own upload cursor to yield
to a user statement) and is handled there, never raised into the foreground.
"""
from __future__ import annotations

import sys
import threading

import duckdb  # noqa: F401  (kept for callers that import it from here)

from . import _errors

BACKGROUND_THREAD = "gpudb-residency"     # _residency.ResidencyManager's worker


def is_interrupt(e: BaseException) -> bool:
    return _errors.is_interrupt(e)


def raise_if_interrupt(e: BaseException = None) -> None:
    """Re-raise `e` (default: the exception being handled) when it is an
    interrupt on a foreground thread."""
    if e is None:
        e = sys.exc_info()[1]
    if e is not None and is_interrupt(e) and threading.current_thread().name != BACKGROUND_THREAD:
        try:
            raise e
        finally:
            # this frame joins the exception's traceback: holding the exception in
            # a local would make the two a reference cycle, keeping every frame
            # under it (and the connection they hold) until the cycle collector runs
            e = None
