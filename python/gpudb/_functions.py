"""Which built-in functions may stand inside a lane DuckDB computes (a computed
lane, a key, a predicate, an uploaded join's condition): docs/TRANSPARENT_DESIGN.md
§4.10 and §5.11.

A lane is evaluated ONCE, on the upload cursor, and answers every later
statement, so a function in it must depend on nothing but its arguments: not
the clock or the current date, the time zone, a random state, a session
variable, the connection, the catalog. DuckDB's `stability` column is not that
statement — one-argument `age(TIMESTAMP)` is listed CONSISTENT and subtracts
from the current date, `current_localtimestamp` is CONSISTENT on 1.5 and 2.0.0 —
and a user-registered Python function is listed CONSISTENT and `internal` like a
built-in. So the rule is an ALLOW-list, audited by hand against
`duckdb_functions()` on DuckDB 1.5.6, 2.0.0 and 2.0.1: `_PURE` holds every scalar
function and built-in macro name with a CONSISTENT overload that was read and
found to depend on its arguments only; `_IMPURE` (and `impure_reason`) holds the
ones that do not, with the reason. A name in neither — what a new DuckDB adds —
is refused until it is audited, and `python/tests/test_wrapper.py`
(`function_audit_checks`) fails on the running DuckDB when it lists such a name.

Settings are not a reason to refuse here: a function whose value follows a
setting (`list_sort` and the default orders, `/` and integer_division, string
comparison and the collation) is pure GIVEN the lane settings, which are part of
the lane's identity (connection.py, `_LANE_SETTINGS`). A time-zone-aware
overload is judged on the bound plan, not by name (Connection._check_bound).
Generated from the three versions' catalogs; edit by hand only to move a name
between the lists after reading what it does.
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

AUDITED = ("1.5.6", "2.0.0", "2.0.1")

_PURE = frozenset({
    '!=', '!__postfix', '!~~', '!~~*', '%', '&', '&&', '*', '**', '+', '-', '->>', '/', '//', '<',
    '<->', '<<', '<=', '<=>', '<@', '=', '>', '>=', '>>', '@', '@>', '^', '^@', 'abs', 'acos',
    'acosh', 'add', 'age', 'aggregate', 'apply', 'array_aggr', 'array_aggregate', 'array_append',
    'array_apply', 'array_cat', 'array_concat', 'array_contains', 'array_cosine_distance',
    'array_cosine_similarity', 'array_cross_product', 'array_distance', 'array_distinct',
    'array_dot_product', 'array_extract', 'array_filter', 'array_grade_up', 'array_has',
    'array_has_all', 'array_has_any', 'array_indexof', 'array_inner_product', 'array_intersect',
    'array_length', 'array_negative_dot_product', 'array_negative_inner_product', 'array_pop_back',
    'array_pop_front', 'array_position', 'array_prepend', 'array_push_back', 'array_push_front',
    'array_reduce', 'array_resize', 'array_reverse', 'array_reverse_sort', 'array_select',
    'array_slice', 'array_sort', 'array_to_json', 'array_to_string',
    'array_to_string_comma_default', 'array_transform', 'array_unique', 'array_value',
    'array_where', 'array_zip', 'ascii', 'asin', 'asinh', 'assert_true', 'atan', 'atan2', 'atanh',
    'bar', 'base64', 'bin', 'binom', 'bit_count', 'bit_length', 'bit_position', 'bitstring',
    'bitstring_byte_comparable', 'can_cast_implicitly', 'cardinality', 'cast_to_type', 'cbrt',
    'ceil', 'ceiling', 'century', 'char_length', 'character_length', 'chr', 'combine', 'concat',
    'concat_ws', 'constant_or_null', 'contains', 'cos', 'cosh', 'cot', 'create_sort_key',
    'damerau_levenshtein', 'date_add', 'date_diff', 'date_part', 'date_sub', 'date_trunc',
    'datediff', 'datepart', 'datesub', 'datetrunc', 'day', 'dayname', 'dayofmonth', 'dayofweek',
    'dayofyear', 'days_in_month', 'decade', 'decimal_division', 'decode', 'degrees', 'divide',
    'editdist3', 'element_at', 'encode', 'ends_with', 'enum_code', 'enum_first', 'enum_last',
    'enum_range', 'enum_range_boundary', 'epoch', 'epoch_ms', 'epoch_ns', 'epoch_us',
    'equi_width_bins', 'era', 'even', 'exp', 'factorial', 'fdiv', 'filter', 'finalize', 'flatten',
    'floor', 'fmod', 'format', 'format_bytes', 'formatreadabledecimalsize', 'formatreadablesize',
    'from_base64', 'from_binary', 'from_hex', 'from_json', 'from_json_strict', 'gamma', 'gcd',
    'generate_series', 'get_bit', 'grade_up', 'greatest', 'greatest_common_divisor', 'hamming',
    'hash', 'hex', 'hive_partition_component', 'hour', 'icu_sort_key', 'if', 'ilike_escape',
    'instr', 'is distinct from', 'is not distinct from', 'is_histogram_other_bin', 'isfinite',
    'isinf', 'isnan', 'isodow', 'isoyear', 'jaccard', 'jaro_similarity', 'jaro_winkler_similarity',
    'json', 'json_array', 'json_array_length', 'json_contains', 'json_copy_strftime_if_date',
    'json_copy_strftime_if_timestamp', 'json_deep_merge', 'json_exists', 'json_extract',
    'json_extract_path', 'json_extract_path_text', 'json_extract_string', 'json_insert',
    'json_keys', 'json_merge_patch', 'json_merge_patch_diff', 'json_normalize', 'json_object',
    'json_pretty', 'json_quote', 'json_remove', 'json_replace', 'json_set', 'json_strip_nulls',
    'json_structure', 'json_transform', 'json_transform_strict', 'json_type', 'json_valid',
    'json_value', 'julian', 'last_day', 'lcase', 'lcm', 'least', 'least_common_multiple', 'left',
    'left_grapheme', 'len', 'length', 'length_grapheme', 'levenshtein', 'lgamma', 'like_escape',
    'list_aggr', 'list_aggregate', 'list_any_value', 'list_append', 'list_apply',
    'list_approx_count_distinct', 'list_avg', 'list_bit_and', 'list_bit_or', 'list_bit_xor',
    'list_bool_and', 'list_bool_or', 'list_cat', 'list_concat', 'list_contains',
    'list_cosine_distance', 'list_cosine_similarity', 'list_count', 'list_distance',
    'list_distinct', 'list_dot_product', 'list_element', 'list_entropy', 'list_extract',
    'list_filter', 'list_first', 'list_grade_up', 'list_has', 'list_has_all', 'list_has_any',
    'list_histogram', 'list_indexof', 'list_inner_product', 'list_intersect', 'list_kurtosis',
    'list_kurtosis_pop', 'list_last', 'list_mad', 'list_max', 'list_median', 'list_min',
    'list_mode', 'list_negative_dot_product', 'list_negative_inner_product', 'list_pack',
    'list_position', 'list_prepend', 'list_product', 'list_reduce', 'list_resize', 'list_reverse',
    'list_reverse_sort', 'list_select', 'list_sem', 'list_skewness', 'list_slice', 'list_sort',
    'list_stddev_pop', 'list_stddev_samp', 'list_string_agg', 'list_sum', 'list_transform',
    'list_unique', 'list_value', 'list_var_pop', 'list_var_samp', 'list_where', 'list_zip', 'ln',
    'log', 'log10', 'log2', 'lower', 'lpad', 'ltrim', 'make_date', 'make_time', 'make_timestamp',
    'make_timestamp_ms', 'make_timestamp_ns', 'make_timestamptz', 'map', 'map_concat',
    'map_contains', 'map_contains_entry', 'map_contains_value', 'map_entries', 'map_extract',
    'map_extract_value', 'map_from_entries', 'map_keys', 'map_values', 'md5', 'md5_number',
    'md5_number_lower', 'md5_number_upper', 'microsecond', 'millennium', 'millisecond', 'minute',
    'mismatches', 'mod', 'month', 'monthname', 'multiply', 'nanosecond', 'nextafter',
    'nfc_normalize', 'normalized_interval', 'not_ilike_escape', 'not_like_escape', 'nullif',
    'octet_length', 'ord', 'overlay', 'parse_dirname', 'parse_dirpath', 'parse_duckdb_log_message',
    'parse_filename', 'parse_formatted_bytes', 'parse_path', 'path_join', 'pi', 'position', 'pow',
    'power', 'prefix', 'printf', 'quarter', 'radians', 'range', 'reduce', 'regexp_escape',
    'regexp_extract', 'regexp_extract_all', 'regexp_full_match', 'regexp_matches',
    'regexp_replace', 'regexp_split_to_array', 'remap_struct', 'repeat', 'replace', 'replace_type',
    'reverse', 'right', 'right_grapheme', 'round', 'round_even', 'roundbankers', 'row',
    'row_to_json', 'rpad', 'rtrim', 'second', 'set_bit', 'sha1', 'sha256', 'sign', 'signbit',
    'sin', 'sinh', 'split', 'split_part', 'sqrt', 'st_asbinary', 'st_asgeojson', 'st_astext',
    'st_aswkb', 'st_aswkt', 'st_crs', 'st_geomfromgeojson', 'st_geomfromwkb',
    'st_intersects_extent', 'st_setcrs', 'starts_with', 'str_split', 'str_split_regex', 'strftime',
    'string_split', 'string_split_regex', 'string_to_array', 'strip_accents', 'strlen', 'strpos',
    'strptime', 'struct_concat', 'struct_contains', 'struct_extract', 'struct_extract_at',
    'struct_has', 'struct_indexof', 'struct_insert', 'struct_keys', 'struct_pack',
    'struct_position', 'struct_update', 'struct_values', 'substr', 'substring',
    'substring_grapheme', 'subtract', 'suffix', 'switch', 'tan', 'tanh', 'time_bucket',
    'timetz_byte_comparable', 'timezone', 'timezone_hour', 'timezone_minute', 'to_aggregate_state',
    'to_base', 'to_base64', 'to_binary', 'to_centuries', 'to_days', 'to_decades', 'to_hex',
    'to_hours', 'to_json', 'to_microseconds', 'to_millennia', 'to_milliseconds', 'to_minutes',
    'to_months', 'to_quarters', 'to_seconds', 'to_timestamp', 'to_weeks', 'to_years', 'translate',
    'trim', 'trunc', 'try_strptime', 'typeof', 'ucase', 'unbin', 'unhex', 'unicode',
    'union_extract', 'union_tag', 'union_value', 'unpivot_list', 'upper', 'url_decode',
    'url_encode', 'uuid_extract_timestamp', 'uuid_extract_version', 'variant_array_length',
    'variant_bytes_to_variant', 'variant_comparator', 'variant_contains', 'variant_exists',
    'variant_extract', 'variant_extract_string', 'variant_keys', 'variant_normalize',
    'variant_to_parquet_variant', 'variant_type', 'variant_typeof', 'vertex_extract', 'week',
    'weekday', 'weekofyear', 'xor', 'year', 'yearweek', '|', '||', '~', '~~', '~~*', '~~~',
})

# names in _PURE that a given audited DuckDB does not have (so a user function
# registered under one of them there is not taken for the built-in)
_ABSENT = {
    '1.5.6': frozenset({
        '!=', '<', '<=', '=', '>', '>=', 'assert_true', 'binom', 'bitstring_byte_comparable',
        'decimal_division', 'hive_partition_component', 'if', 'is distinct from',
        'is not distinct from', 'json_copy_strftime_if_date', 'json_copy_strftime_if_timestamp',
        'json_deep_merge', 'json_insert', 'json_merge_patch_diff', 'json_normalize', 'json_remove',
        'json_replace', 'json_set', 'json_strip_nulls', 'overlay', 'path_join', 'st_asgeojson',
        'st_geomfromgeojson', 'to_aggregate_state', 'variant_array_length', 'variant_comparator',
        'variant_contains', 'variant_exists', 'variant_extract_string', 'variant_keys',
        'variant_type', 'vertex_extract',
    }),
    '2.0.0': frozenset({

    }),
    '2.0.1': frozenset({

    }),
}

_IMPURE = {
    'ago': 'time',
    'alias': 'expression',
    'col_description': 'catalog',
    'current_catalog': 'session',
    'current_database': 'session',
    'current_date': 'time',
    'current_localtime': 'time',
    'current_localtimestamp': 'time',
    'current_query': 'session',
    'current_role': 'session',
    'current_schema': 'session',
    'current_schemas': 'session',
    'current_setting': 'session',
    'current_time': 'time',
    'current_timestamp': 'time',
    'current_user': 'session',
    'currval': 'random',
    'epoch_ms_now': 'time',
    'format_pg_type': 'catalog',
    'format_type': 'catalog',
    'gen_random_uuid': 'random',
    'generate_subscripts': 'not row-local',
    'geomean': 'not row-local',
    'geometric_mean': 'not row-local',
    'get_block_size': 'catalog',
    'get_current_time': 'time',
    'get_current_timestamp': 'time',
    'get_type': 'expression',
    'getenv': 'session',
    'getvariable': 'session',
    'in_search_path': 'session',
    'index_key': 'catalog',
    'inet_client_addr': 'session',
    'inet_client_port': 'session',
    'inet_server_addr': 'session',
    'inet_server_port': 'session',
    'invoke': 'expression',
    'json_deserialize_sql': 'catalog',
    'json_execute_serialized_sql': 'catalog',
    'json_group_array': 'not row-local',
    'json_group_object': 'not row-local',
    'json_group_structure': 'not row-local',
    'json_serialize_plan': 'catalog',
    'json_serialize_sql': 'catalog',
    'localtime': 'time',
    'localtimestamp': 'time',
    'make_type': 'expression',
    'map_to_pg_oid': 'catalog',
    'map_type_id_to_pg_oid': 'catalog',
    'nextval': 'random',
    'now': 'time',
    'obj_description': 'catalog',
    'random': 'random',
    'regexp_split_to_table': 'not row-local',
    'session_user': 'session',
    'setseed': 'random',
    'shobj_description': 'catalog',
    'today': 'time',
    'transaction_timestamp': 'time',
    'txid_current': 'random',
    'unnest': 'not row-local',
    'user': 'session',
    'uuid': 'random',
    'uuidv4': 'random',
    'uuidv7': 'random',
    'variant_group_array': 'not row-local',
    'vector_type': 'expression',
    'version': 'session',
    'wavg': 'not row-local',
    'weighted_avg': 'not row-local',
}

# overloads that depend on something other than their arguments, by argument
# count: age(TIMESTAMP) is the interval from the argument to the CURRENT date
# (measured: '12:00:00' for noon yesterday, a day later something else)
_IMPURE_ARITY = {"age": {1: "time"}}


def impure_reason(name: str) -> Optional[str]:
    """Why `name` may not stand in a lane, or None when the audit did not
    refuse it (it may still be unaudited: see `is_pure`)."""
    n = name.lower()
    if n.startswith("__"):
        return "internal"
    if n.startswith("collate_") or n.startswith("icu_collate_"):
        return "collation"
    if n.startswith("pg_") or (n.startswith("has_") and n.endswith("_privilege")):
        return "catalog"
    return _IMPURE.get(n)


def is_pure(name: str, version: str) -> bool:
    """Was `name` audited as a function of its arguments only — and is it a
    built-in on this DuckDB version (`version`, duckdb.__version__)?"""
    n = name.lower()
    if n not in _PURE:
        return False
    absent = _ABSENT.get(version)
    return not (absent is not None and n in absent)


def impure_overload(name: str, nargs: int) -> Optional[str]:
    """Why the overload of `name` taking `nargs` arguments may not stand in a
    lane although the name may."""
    return _IMPURE_ARITY.get(name.lower(), {}).get(nargs)


def impure_bound(name: str, nargs: int) -> Optional[str]:
    """The same judgement on a function in a BOUND plan, where the binder's
    own plumbing (`__cast`, `__between` on 2.0.1) appears beside what the
    statement and its macros named: that plumbing is not refused."""
    n = name.lower()
    if n.startswith("__"):
        return None
    return impure_reason(n) or impure_overload(n, nargs)


def unaudited(rows: Iterable[Tuple[str, str, Optional[str], bool]]) -> List[str]:
    """The names among duckdb_functions() rows (name, function_type, stability,
    internal) that a lane could use — a scalar function with a CONSISTENT
    overload, a built-in macro — and that the audit has not classified."""
    out = set()
    for name, ftype, stab, internal in rows:
        n = (name or "").lower()
        if not internal:
            continue
        if (ftype == "scalar" and stab == "CONSISTENT") or ftype == "macro":
            if n not in _PURE and impure_reason(n) is None:
                out.add(n)
    return sorted(out)
