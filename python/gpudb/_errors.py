"""What an error IS, decided without reading text a user can put in it
(docs/TRANSPARENT_DESIGN.md §3.3).

An error from a rewritten statement can carry user-controlled text anywhere
in it: a resident set's name holds the table's and the columns' names, a
literal's text is quoted back, a function's name leads some messages. So no
handling decision may rest on a substring found anywhere in the message — a
table called `interrupt_log` made every failure of its rewritten statements
read as an interrupt, which the wrapper re-raised instead of answering
natively. Measured on DuckDB 1.5.6, 2.0.0 and 2.0.1:

  * an interrupt is `duckdb.InterruptException`, whose text is
    `INTERRUPT Error: Interrupted!` — also when it lands inside the
    extension's own functions (an upload, a resident GROUP BY);
  * every error of the extension's functions is `InvalidInputException`,
    `Invalid Input Error: ` followed by the extension's message, and that
    message starts either with a fixed marker (`GPUDB_STALE: `,
    `GPUDB_TIES: `, `GPUDB_UPLOAD_DISCARDED: `, `GPUDB_UPLOAD_EMPTY: `) or with
    the function's name and `: `, and puts every user-controlled value
    (a set's name, a key) between single quotes after a fixed lead-in.

So a marker is recognised only at the start of the message body, a phrase
only in the fixed lead-in before the first quote of a message shaped like
the extension's, and an interrupt only by its type (or, for an error kept
as text, by DuckDB's own type prefix at the start)."""
from __future__ import annotations

import re

import duckdb

INTERRUPT_PREFIX = "INTERRUPT Error:"
# DuckDB's "<Type> Error: " at the start of every exception's text
_TYPE_PREFIX = re.compile(r"[A-Z][A-Za-z]*(?: [A-Za-z]+)* Error: ")
# how the extension's and the backends' messages begin: an optional marker,
# then unquoted words and `: ` (`gpu_upload: `, `CUDA exact where mask failed: `)
_EXT_LEAD = re.compile(r"(?:GPUDB_[A-Z_]+: )?[A-Za-z][A-Za-z0-9_ ()]*: |GPUDB_[A-Z_]+: ")
_QUOTE = re.compile(r"['\"]")
_NOT_RESIDENT = re.compile(r"(?:GPUDB_STALE: )?[a-z][a-z0-9_]*: no resident (?:set|column) named '")


def _text(e) -> str:
    return e if isinstance(e, str) else str(e)


def body(e) -> str:
    """The message without DuckDB's leading `<Type> Error: `."""
    t = _text(e).lstrip()
    m = _TYPE_PREFIX.match(t)
    return t[m.end():] if m else t


def is_interrupt(e) -> bool:
    """An interrupt: DuckDB's InterruptException, or — for an error kept as
    text — text that starts with that exception's own type prefix."""
    if isinstance(e, BaseException):
        return isinstance(e, duckdb.InterruptException)
    return isinstance(e, str) and e.lstrip().startswith(INTERRUPT_PREFIX)


def has_marker(e, marker: str) -> bool:
    """Does the message body START with `marker:` (the extension's markers
    never stand anywhere else)?"""
    return body(e).startswith(marker + ":")


def fixed_part(e) -> str:
    """The part of an extension-shaped message before its first quote (single
    or double: DuckDB quotes names with the latter) — the text the extension
    or a backend writes itself — or '' for any other message."""
    b = body(e)
    if not _EXT_LEAD.match(b):
        return ""
    return _QUOTE.split(b, 1)[0]


def not_resident(e) -> bool:
    """A set or column the statement reads is not (or no longer) there."""
    b = body(e)
    return bool(_NOT_RESIDENT.match(b)) or b.startswith(("GPUDB_STALE:", "GPUDB_UPLOAD_DISCARDED:"))


def device_oom(e) -> bool:
    """The device (or the extension's host pool) ran out of memory: DuckDB's
    own out-of-memory error, or the backends' wording in the extension's
    fixed lead-in ('… failed: out of memory', 'device allocation failed
    (Metal)', 'out of buffer memory', GPUDB_DEVICE_UPLOAD_REFUSED)."""
    if isinstance(e, duckdb.OutOfMemoryException) or _text(e).lstrip().startswith("Out of Memory Error:"):
        return True
    f = fixed_part(e).lower()
    return ("out of memory" in f or "allocation failed" in f or "out of buffer memory" in f
            or "gpudb_device_upload_refused" in f)


# The extension renderer's declines that are about a LITERAL (src/extension/
# gpu_rewrite.cpp, reject()), matched whole: a decline that starts with a
# user's function name ('<fn> with 2 arguments') may contain the same words.
_LITERAL_DETAILS = frozenset((
    "DECIMAL constant wider than int64", "constant does not fit int64 at the column's scale",
    "threshold does not fit int64 at the payload scale", "HAVING threshold is not a constant",
    "IN list with no representable value", "IN over a non-constant", "NULL HAVING threshold",
    "NULL constant", "NULL temporal constant", "VARCHAR column against a non-VARCHAR constant",
    "VARCHAR column against a non-constant", "WHERE equality against a constant the column cannot hold",
    "floating constant outside the exact integer range", "floating threshold outside the exact integer range",
    "non-integer constant payload", "non-numeric constant", "non-numeric floating constant", "not a constant"))
_LITERAL_DETAIL_FORMS = re.compile(r"(?:HAVING threshold of type|constant of type) [A-Z][A-Z0-9_ ]*"
                                   r"|temporal constant '.*' is not a plain literal", re.S)


def literal_decline(detail: str) -> bool:
    """Is this extension-renderer decline detail one about a literal?"""
    d = detail or ""
    return d in _LITERAL_DETAILS or bool(_LITERAL_DETAIL_FORMS.fullmatch(d))
