#!/usr/bin/env python3
"""Convert data, log, JSON, and Python files into compact, lossless plain text."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

_MISSING = object()
_INT_RE = re.compile(r"^-?\d+$")
_FLOAT_RE = re.compile(r"^-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_PLAIN_KEY_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_:/+-]*\Z")
_KEY_PART_RE = re.compile(r'"(?:[^"\\]|\\.)*"|[^."]+')
_CONST_KEY_RE = re.compile(r'((?:"(?:[^"\\]|\\.)*"|[^"=])+)=')
_KEYVAL_WORD_RE = re.compile(r"^[A-Za-z0-9_./:-]+$")

_LOG_KEEP_RE = re.compile(
    r"error|fail|warning|traceback|assert|killed|limit|(?<![a-zA-Z])(?:nan|inf|infinity)(?![a-zA-Z])",
    re.IGNORECASE,
)
_HEX_PREFIX_RE = re.compile(r"0x[0-9a-fA-F]+")
_HEX_HASH_RE = re.compile(r"\b(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{8,}\b")
_ISO_TIME_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?")
_CLOCK_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?\b")
_NUM_RE = re.compile(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")

_TEXT_LOG_EXTS = {".log", ".txt", ".err", ".out"}
_MD_EXTS = {".md", ".markdown"}
_OTHER_RAW_EXTS = {
    ".yaml", ".yml", ".toml", ".ini", ".cfg", ".csv", ".tsv",
    ".sh", ".bash", ".rs", ".c", ".h", ".cpp", ".js", ".ts", ".html", ".xml", ".sql",
}


def is_refused_path(raw: str) -> bool:
    """Return True if raw or resolved path touches targets/h1, targets/h2, or any h1/h2 part."""
    for p in (Path(raw), Path(os.path.realpath(raw))):
        parts = [part.lower() for part in p.parts]
        if any(part in ("h1", "h2") for part in parts):
            return True
    return False


def _val_key(v):
    """Hashable, type-preserving key so bool/int/float/str/list/dict never collide."""
    if v is _MISSING:
        return ("missing", None)
    if v is None:
        return ("null", None)
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, int):
        return ("int", v)
    if isinstance(v, float):
        return ("float", repr(v))
    if isinstance(v, str):
        return ("str", v)
    return ("json", json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def _lines(text: str) -> list[str]:
    """Split at newlines only: str.splitlines also cuts at \\x85, \\u2028, ..., which may stand inside a JSON string."""
    lines = text.split("\n")
    return lines[:-1] if lines[-1] == "" else lines


def _flatten(obj: dict, prefix: str = "") -> dict:
    """Nested keys -> dotted column names; a key that is not a plain word is JSON-quoted, so no two keys collide."""
    out = {}
    for k, v in obj.items():
        k = k if _PLAIN_KEY_RE.match(k) else json.dumps(k)
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict) and v:
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def _set_nested(dst: dict, dotted: str, val) -> None:
    parts = [json.loads(k) if k[0] == '"' else k for k in _KEY_PART_RE.findall(dotted)]
    cur = dst
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = val


def _needs_json_quote_str(s: str, extra_chars: str = "") -> bool:
    if s == "" or s in ("null", "true", "false"):
        return True
    if s.lower() in ("nan", "inf", "-inf", "+inf", "infinity", "-infinity"):
        return True
    if s[0] in ('"', "[", "{", "#"):
        return True
    if any(ch in s for ch in "\t\n\r" + extra_chars):
        return True
    if _INT_RE.match(s) or _FLOAT_RE.match(s):
        return True
    return False


def _fmt_scalar(v, bool_as_int: bool = False, extra_quote_chars: str = "") -> str:
    if v is _MISSING:
        return ""
    if v is None:
        return "null"
    if isinstance(v, bool):
        if bool_as_int:
            return "1" if v else "0"
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        if _needs_json_quote_str(v, extra_quote_chars):
            return json.dumps(v, ensure_ascii=False)
        return v
    return json.dumps(v, separators=(",", ":"), ensure_ascii=False)


def _fmt_const_val(v) -> str:
    if isinstance(v, str):
        if v == "" or not _KEYVAL_WORD_RE.match(v) or _needs_json_quote_str(v, " ="):
            return json.dumps(v, ensure_ascii=False)
        return v
    return _fmt_scalar(v, bool_as_int=False)


def _parse_scalar_token(tok: str, is_bool_col: bool = False):
    if tok == "":
        return _MISSING
    if tok == "null":
        return None
    if tok == "true":
        return True
    if tok == "false":
        return False
    if is_bool_col and tok in ("0", "1"):
        return tok == "1"
    if tok[0] in ('"', "[", "{"):
        return json.loads(tok)
    if _INT_RE.match(tok):
        return int(tok)
    if _FLOAT_RE.match(tok):
        return float(tok)
    if tok.lower() in ("nan", "inf", "-inf", "+inf", "infinity", "-infinity"):
        return float(tok)
    return tok


def _parse_const_line(rest: str) -> dict:
    dec = json.JSONDecoder()
    out = {}
    i, n = 0, len(rest)
    while i < n:
        while i < n and rest[i] == " ":
            i += 1
        if i >= n:
            break
        m = _CONST_KEY_RE.match(rest, i)
        key, i = m.group(1), m.end()
        if i < n and rest[i] in ('"', "[", "{"):
            val, i = dec.raw_decode(rest, i)
        else:
            sp = rest.find(" ", i)
            end = n if sp < 0 else sp
            val = _parse_scalar_token(rest[i:end], is_bool_col=False)
            i = end
        out[key] = val
    return out


def _matches_where(row: dict, conds: list[tuple[str, str]]) -> bool:
    for key, target in conds:
        if key not in row:
            return False
        val = row[key]
        if val is None:
            if target.lower() not in ("null", "none"):
                return False
        elif isinstance(val, bool):
            t = target.lower()
            if val and t not in ("true", "1"):
                return False
            if not val and t not in ("false", "0"):
                return False
        elif isinstance(val, (int, float)):
            if str(val) != target:
                try:
                    if float(target) != float(val):
                        return False
                except ValueError:
                    return False
        elif isinstance(val, str):
            if val != target:
                return False
        else:
            if json.dumps(val, separators=(",", ":"), ensure_ascii=False) != target:
                return False
    return True


def _col_kind(vals: list) -> str:
    """Classify non-missing, non-null values of a column: bool, number, or other."""
    non_null = [v for v in vals if v is not None]
    if not non_null:
        return "other"
    if all(isinstance(v, bool) for v in non_null):
        return "bool"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return "number"
    return "other"


def _fmt_num(x) -> str:
    if isinstance(x, int) and not isinstance(x, bool):
        return str(x)
    return repr(x)


def _sort_key(v):
    if v is _MISSING:
        return (0, "")
    if v is None:
        return (1, "")
    if isinstance(v, bool):
        return (2, int(v))
    if isinstance(v, (int, float)):
        return (3, float(v))
    if isinstance(v, str):
        return (4, v)
    return (5, json.dumps(v, sort_keys=True, ensure_ascii=False))


def _format_rows(
    raw_rows: list[dict],
    cols_opt: list[str],
    where_opt: list[tuple[str, str]],
    by_opt: list[str],
    rows_mode: bool,
) -> list[str]:
    flat_all = [_flatten(r) for r in raw_rows]
    filtered = [r for r in flat_all if _matches_where(r, where_opt)] if where_opt else flat_all
    all_cols = sorted({k for r in filtered for k in r})
    if cols_opt:
        cols = [c for c in cols_opt if c in all_cols]
        omitted_cols = len(all_cols) - len(cols)
    else:
        cols = all_cols
        omitted_cols = 0

    lines: list[str] = []
    n_rows = len(filtered)
    if where_opt:
        lines.append(f"rows: {n_rows}/{len(flat_all)} (filtered; drop --where to see all)")
    else:
        lines.append(f"rows: {n_rows}")
    if omitted_cols > 0:
        lines.append(f"cols: {len(cols)}/{len(all_cols)} ({omitted_cols} omitted; drop --cols to see all)")

    if n_rows == 0:
        return lines

    if by_opt:
        missing_by = [c for c in by_opt if c not in all_cols]
        if missing_by:
            lines.append(f"unknown --by columns: {','.join(missing_by)}")
        group_keys = [c for c in by_opt if c in all_cols]
        val_cols = [c for c in cols if c not in group_keys]
        col_types = {c: _col_kind([r[c] for r in filtered if c in r]) for c in val_cols}
        bool_cols = [c for c in val_cols if col_types[c] == "bool"]
        num_cols = [c for c in val_cols if col_types[c] == "number"]
        skipped = [c for c in val_cols if col_types[c] == "other"]
        if bool_cols:
            lines.append("note: booleans as 1/0 (boolean columns show count of 1)")
        if skipped:
            lines.append(f"skipped non-numeric columns ({len(skipped)}): {','.join(skipped)} (use --rows to see)")

        groups: dict[tuple, list[dict]] = {}
        for r in filtered:
            gk = tuple(_val_key(r.get(k, _MISSING)) for k in group_keys)
            groups.setdefault(gk, []).append(r)

        header = group_keys + ["n"] + bool_cols + num_cols
        lines.append("\t".join(header))
        sorted_groups = sorted(
            groups.items(),
            key=lambda kv: tuple(_sort_key(kv[1][0].get(k, _MISSING)) for k in group_keys),
        )
        for _, grows in sorted_groups:
            row_cells = [_fmt_scalar(grows[0].get(k, _MISSING), bool_as_int=True) for k in group_keys]
            row_cells.append(str(len(grows)))
            for c in bool_cols:
                cnt = sum(1 for r in grows if r.get(c, _MISSING) is True)
                row_cells.append(str(cnt))
            for c in num_cols:
                nums = [
                    r[c] for r in grows
                    if c in r and isinstance(r[c], (int, float)) and not isinstance(r[c], bool)
                ]
                if not nums:
                    row_cells.append("-")
                else:
                    row_cells.append(f"{_fmt_num(min(nums))}/{_fmt_num(statistics.median(nums))}/{_fmt_num(max(nums))}")
            lines.append("\t".join(row_cells))
        return lines

    const_cols: list[tuple[str, object]] = []
    absent_cols: list[tuple[str, int]] = []
    var_cols: list[str] = []
    col_types: dict[str, str] = {}

    for c in cols:
        present_vals = [r[c] for r in filtered if c in r]
        missing_n = n_rows - len(present_vals)
        if missing_n > 0:
            absent_cols.append((c, missing_n))
        distinct_keys = {_val_key(v) for v in present_vals}
        if missing_n == 0 and len(distinct_keys) == 1:
            const_cols.append((c, present_vals[0]))
        else:
            var_cols.append(c)
            col_types[c] = _col_kind(present_vals)

    if const_cols:
        lines.append("const: " + " ".join(f"{k}={_fmt_const_val(v)}" for k, v in const_cols))

    if rows_mode:
        pure_bool_cols = [c for c in var_cols if col_types[c] == "bool" and '"' not in c]
        if pure_bool_cols:
            lines.append(f"note: booleans as 1/0 (bools: {','.join(pure_bool_cols)})")
        if var_cols:
            lines.append("\t".join(var_cols))
            prev_cells: list[str] | None = None
            for r in filtered:
                raw_cells: list[str] = []
                out_cells: list[str] = []
                for i, c in enumerate(var_cols):
                    v = r.get(c, _MISSING)
                    cell = _fmt_scalar(v, bool_as_int=(c in pure_bool_cols))
                    raw_cells.append(cell)
                    if prev_cells is not None and cell != "" and cell == prev_cells[i]:
                        out_cells.append('"')
                    else:
                        out_cells.append(cell)
                lines.append("\t".join(out_cells))
                prev_cells = raw_cells
        return lines

    # Default profile mode
    if absent_cols:
        lines.append("absent: " + " ".join(f"{c}={m}" for c, m in absent_cols))
    has_bool = any(col_types[c] == "bool" for c in var_cols) or any(isinstance(v, bool) for _, v in const_cols)
    if has_bool:
        lines.append("note: booleans as 1/0")

    for c in var_cols:
        present_vals = [r[c] for r in filtered if c in r]
        counts: Counter = Counter()
        rep_val = {}
        for v in present_vals:
            vk = _val_key(v)
            counts[vk] += 1
            if vk not in rep_val:
                rep_val[vk] = v
        n_distinct = len(counts)
        if n_distinct <= 8:
            items = sorted(counts.items(), key=lambda kv: (-kv[1], _sort_key(rep_val[kv[0]])))
            parts = [f"{_fmt_scalar(rep_val[vk], bool_as_int=True)}={cnt}" for vk, cnt in items]
            lines.append(f"{c}: " + " ".join(parts))
        elif col_types[c] == "number":
            nums = [v for v in present_vals if v is not None]
            lines.append(
                f"{c}: min={_fmt_num(min(nums))} med={_fmt_num(statistics.median(nums))} "
                f"max={_fmt_num(max(nums))} distinct={n_distinct}"
                + (f" null={len(present_vals) - len(nums)}" if len(nums) < len(present_vals) else "")
            )
        else:
            top = sorted(counts.items(), key=lambda kv: (-kv[1], _sort_key(rep_val[kv[0]])))[:3]
            parts = [f"{_fmt_scalar(rep_val[vk], bool_as_int=True)}={cnt}" for vk, cnt in top]
            rest_n = n_distinct - len(top)
            lines.append(
                f"{c}: distinct={n_distinct} top: {' '.join(parts)} (+{rest_n} more; use --rows --cols {c})"
            )
    return lines


def _restore_rows_lines(text: str) -> list[str]:
    in_lines = _lines(text)
    n_rows: int | None = None
    const_vals: dict = {}
    bool_cols: set[str] = set()
    header: list[str] | None = None
    data_lines: list[str] = []

    for line in in_lines:
        if header is None:
            if line.startswith("#"):
                continue
            if line.startswith("rows: "):
                n_rows = int(line[6:].split("/")[0].split()[0])
                continue
            if line.startswith("const: "):
                const_vals = _parse_const_line(line[7:])
                continue
            if line.startswith("note: "):
                m = re.search(r"\(bools:\s*([^)]+)\)", line)
                if m:
                    bool_cols = {c.strip() for c in m.group(1).split(",") if c.strip()}
                continue
            if line.startswith(("absent: ", "cols: ")):
                continue
            header = line.split("\t")
        else:
            if line.startswith("# ... "):
                raise SystemExit("refusing to restore a cut table: make it with --max-lines 0")
            data_lines.append(line)

    out: list[str] = []
    if header is None:
        count = n_rows or 0
        for _ in range(count):
            obj: dict = {}
            for k, v in const_vals.items():
                _set_nested(obj, k, v)
            out.append(json.dumps(obj, ensure_ascii=False))
        return out

    prev_vals = [_MISSING] * len(header)
    for line in data_lines:
        cells = line.split("\t")
        if len(cells) < len(header):
            cells.extend([""] * (len(header) - len(cells)))
        obj = {}
        for k, v in const_vals.items():
            _set_nested(obj, k, v)
        for i, col in enumerate(header):
            cell = cells[i]
            if cell == '"':
                val = prev_vals[i]
            else:
                val = _parse_scalar_token(cell, is_bool_col=(col in bool_cols))
            prev_vals[i] = val
            if val is not _MISSING:
                _set_nested(obj, col, val)
        out.append(json.dumps(obj, ensure_ascii=False))
    if len(out) != n_rows:
        raise SystemExit(f"refusing: {len(out)} rows in the table, {n_rows} announced")
    return out


def _is_scalar_or_simple(v) -> bool:
    return not isinstance(v, (dict, list)) or (isinstance(v, list) and all(not isinstance(x, (dict, list)) for x in v)) or v == {}


def _same_shaped_dict_table(d: dict) -> tuple[bool, str, list[str], list[list]] | None:
    """Detect a dict of >=2 dicts with shared keys (1 or 2 levels deep)."""
    if len(d) < 2 or not all(isinstance(v, dict) and len(v) > 0 for v in d.values()):
        return None
    vals = list(d.values())
    key_sets = [set(v.keys()) for v in vals]
    common = set.intersection(*key_sets)
    union = set.union(*key_sets)
    if not common or len(common) * 2 < len(union):
        return None

    ordered_keys = list(dict.fromkeys(k for v in vals for k in v))
    scalar_keys = [k for k in ordered_keys if all(_is_scalar_or_simple(v.get(k, _MISSING)) for v in vals)]
    dict_keys = [k for k in ordered_keys if k not in scalar_keys and all(isinstance(v.get(k), dict) for v in vals)]

    # Check if dict_keys are themselves uniform sub-dicts (e.g. presets -> fp32/bf16 -> metrics)
    if dict_keys and len(dict_keys) + len(scalar_keys) == len(ordered_keys):
        sub_dicts = [v[dk] for v in vals for dk in dict_keys]
        if sub_dicts and all(len(sd) > 0 and all(_is_scalar_or_simple(x) for x in sd.values()) for sd in sub_dicts):
            sub_sets = [set(sd.keys()) for sd in sub_dicts]
            sub_common = set.intersection(*sub_sets)
            sub_union = set.union(*sub_sets)
            if sub_common and len(sub_common) * 2 >= len(sub_union):
                return ("nested", scalar_keys, dict_keys, list(dict.fromkeys(k for sd in sub_dicts for k in sd)))

    if len(scalar_keys) == len(ordered_keys):
        return ("flat", ordered_keys, [], [])
    return None


def _same_shaped_list_table(lst: list) -> list[str] | None:
    if len(lst) < 2 or not all(isinstance(x, dict) and len(x) > 0 for x in lst):
        return None
    key_sets = [set(x.keys()) for x in lst]
    common = set.intersection(*key_sets)
    union = set.union(*key_sets)
    if not common or len(common) * 2 < len(union):
        return None
    return list(dict.fromkeys(k for x in lst for k in x))


def _format_object(data) -> list[str]:
    lines: list[str] = []
    used_bool_table = False

    def emit_table(indent: str, cols: list[str], rows: list[list]):
        nonlocal used_bool_table
        col_is_bool = []
        for ci in range(len(cols)):
            vals = [r[ci] for r in rows if r[ci] is not _MISSING and r[ci] is not None]
            is_b = bool(vals) and all(isinstance(v, bool) for v in vals)
            col_is_bool.append(is_b)
            if is_b:
                used_bool_table = True
        lines.append(indent + "\t".join(cols))
        for r in rows:
            cells = []
            for ci, v in enumerate(r):
                cells.append("-" if v is _MISSING else _fmt_scalar(v, bool_as_int=col_is_bool[ci]))
            lines.append(indent + "\t".join(cells))

    def walk(val, path: str, indent: str):
        if isinstance(val, dict):
            if not val:
                lines.append(f"{indent}{path}: {{}}" if path else f"{indent}{{}}")
                return
            tbl = _same_shaped_dict_table(val)
            if tbl is not None:
                kind, s_keys, d_keys, sub_keys = tbl
                if path:
                    lines.append(f"{indent}{path}:")
                    sub_indent = indent + "  "
                else:
                    sub_indent = indent
                if kind == "flat":
                    rows = [[sub.get(k, _MISSING) for k in s_keys] for sub in val.values()]
                    emit_table(sub_indent, ["key"] + s_keys, [[k] + r for k, r in zip(val.keys(), rows)])
                else:
                    if s_keys:
                        rows = [[k] + [sub.get(sk, _MISSING) for sk in s_keys] for k, sub in val.items()]
                        emit_table(sub_indent, ["key"] + s_keys, rows)
                    nested_rows = []
                    for k, sub in val.items():
                        for dk in d_keys:
                            sd = sub[dk]
                            nested_rows.append([k, dk] + [sd.get(sk, _MISSING) for sk in sub_keys])
                    emit_table(sub_indent, ["key", "sub"] + sub_keys, nested_rows)
                return

            if len(val) == 1 and path:
                k, v = next(iter(val.items()))
                walk(v, f"{path}.{k}", indent)
                return

            if path:
                lines.append(f"{indent}{path}:")
                child_indent = indent + "  "
            else:
                child_indent = indent
            for k, v in val.items():
                walk(v, k, child_indent)
        elif isinstance(val, list):
            if not val:
                lines.append(f"{indent}{path}: []" if path else f"{indent}[]")
                return
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
                joined = ", ".join(_fmt_num(x) for x in val)
                lines.append(f"{indent}{path}: [{joined}]" if path else f"{indent}[{joined}]")
                return
            lcols = _same_shaped_list_table(val)
            if lcols is not None:
                if path:
                    lines.append(f"{indent}{path}:")
                    sub_indent = indent + "  "
                else:
                    sub_indent = indent
                rows = [[item.get(c, _MISSING) for c in lcols] for item in val]
                emit_table(sub_indent, lcols, rows)
                return
            if all(_is_scalar_or_simple(x) for x in val):
                rendered = json.dumps(val, separators=(", ", ": "), ensure_ascii=False)
                lines.append(f"{indent}{path}: {rendered}" if path else f"{indent}{rendered}")
                return
            if path:
                lines.append(f"{indent}{path}:")
                sub_indent = indent + "  "
            else:
                sub_indent = indent
            for idx, item in enumerate(val):
                walk(item, f"[{idx}]", sub_indent)
        else:
            s = _fmt_scalar(val, bool_as_int=False)
            lines.append(f"{indent}{path}: {s}" if path else f"{indent}{s}")

    walk(data, "", "")
    if used_bool_table:
        lines.insert(0, "note: booleans as 1/0 in tables")
    return lines


def _normalize_log_line(line: str) -> str:
    s = _HEX_PREFIX_RE.sub("<HEX>", line)
    s = _HEX_HASH_RE.sub("<HEX>", s)
    s = _ISO_TIME_RE.sub("<TIME>", s)
    s = _CLOCK_RE.sub("<TIME>", s)
    s = _NUM_RE.sub("#", s)
    return s


def _format_log(text: str) -> list[str]:
    raw_lines = _lines(text)
    n = len(raw_lines)
    if n == 0:
        return []
    tail_start = max(0, n - 5)

    # Parse segments before tail_start into traceback blocks or single lines
    segments: list[tuple[str, int, list[str]]] = []
    i = 0
    while i < tail_start:
        line = raw_lines[i]
        if "Traceback (most recent call last):" in line:
            block = [line]
            j = i + 1
            while j < tail_start:
                nxt = raw_lines[j]
                if nxt.startswith((" ", "\t")) or nxt.lstrip().startswith('File "'):
                    block.append(nxt)
                    j += 1
                else:
                    if nxt.strip():
                        block.append(nxt)
                        j += 1
                    break
            segments.append(("tb", i, block))
            i = j
        else:
            segments.append(("line", i, [line]))
            i += 1

    # Count tracebacks and line templates
    tb_counts: Counter = Counter()
    tmpl_groups: dict[str, list[tuple[int, str]]] = {}
    for kind, idx, block in segments:
        if kind == "tb":
            key = "\n".join(b.rstrip() for b in block)
            tb_counts[key] += 1
        else:
            ln = block[0]
            if not _LOG_KEEP_RE.search(ln):
                tmpl = _normalize_log_line(ln)
                tmpl_groups.setdefault(tmpl, []).append((idx, ln))

    out: list[str] = []
    seen_tb: set[str] = set()
    seen_tmpl: set[str] = set()
    for kind, idx, block in segments:
        if kind == "tb":
            key = "\n".join(b.rstrip() for b in block)
            if key in seen_tb:
                continue
            seen_tb.add(key)
            cnt = tb_counts[key]
            if cnt > 1:
                out.append(f"{block[0]} [x{cnt}]")
                out.extend(block[1:])
            else:
                out.extend(block)
        else:
            ln = block[0]
            if _LOG_KEEP_RE.search(ln):
                out.append(ln)
            else:
                tmpl = _normalize_log_line(ln)
                occ = tmpl_groups[tmpl]
                if len(occ) == 1:
                    out.append(ln)
                elif tmpl not in seen_tmpl:
                    seen_tmpl.add(tmpl)
                    out.append(f"x{len(occ)} first: {occ[0][1]} | last: {occ[-1][1]}")

    out.extend(raw_lines[tail_start:])
    return out


def _first_doc(node) -> str:
    doc = ast.get_docstring(node)
    if not doc:
        return ""
    for ln in doc.splitlines():
        s = ln.strip()
        if s:
            return s
    return ""


def _fmt_func(node: ast.FunctionDef | ast.AsyncFunctionDef, indent: str) -> str:
    kw = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args = ast.unparse(node.args)
    ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    doc = _first_doc(node)
    suffix = f"  {doc}" if doc else ""
    return f"{indent}L{node.lineno}-{node.end_lineno} {kw} {node.name}({args}){ret}{suffix}"


def _fmt_class(node: ast.ClassDef, indent: str) -> list[str]:
    bases = f"({', '.join(ast.unparse(b) for b in node.bases)})" if node.bases else ""
    doc = _first_doc(node)
    suffix = f"  {doc}" if doc else ""
    lines = [f"{indent}L{node.lineno}-{node.end_lineno} class {node.name}{bases}{suffix}"]
    sub = indent + "  "
    for child in node.body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lines.append(_fmt_func(child, sub))
        elif isinstance(child, ast.ClassDef):
            lines.extend(_fmt_class(child, sub))
    return lines


def _format_python(text: str) -> list[str]:
    tree = ast.parse(text)
    lines: list[str] = []
    mod_doc = _first_doc(tree)
    if mod_doc:
        lines.append(f'"""{mod_doc}"""')
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                lines.append(f"L{node.lineno}-{node.end_lineno} {node.targets[0].id} = {ast.unparse(node.value)}")
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                val = f" = {ast.unparse(node.value)}" if node.value is not None else ""
                lines.append(f"L{node.lineno}-{node.end_lineno} {node.target.id}: {ast.unparse(node.annotation)}{val}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lines.append(_fmt_func(node, ""))
        elif isinstance(node, ast.ClassDef):
            lines.extend(_fmt_class(node, ""))
    return lines


def _tr_time(row: dict) -> str:
    """HH:MM:SS from an ISO timestamp, plus a space; empty when absent."""
    ts = row.get("timestamp")
    if isinstance(ts, str):
        m = re.search(r"(\d{2}):(\d{2}):(\d{2})", ts)
        if m:
            return f"{m.group(1)}:{m.group(2)}:{m.group(3)} "
    return ""


def _tr_text(content) -> str:
    """Text of a message content value: the string itself, or compact JSON for anything else."""
    if isinstance(content, str):
        return content
    return "" if content is None else json.dumps(content, ensure_ascii=False)


def _tr_content(content) -> tuple[str, list[str], int]:
    """Text of a tool_result content plus one marker per non-text part; returns (text, markers, chars left out)."""
    if not isinstance(content, list):
        return _tr_text(content), [], 0
    parts: list[str] = []
    markers: list[str] = []
    lost = 0
    for b in content:
        if isinstance(b, str):
            parts.append(b)
        elif isinstance(b, dict) and b.get("type") == "text":
            parts.append(str(b.get("text", "")))
        else:
            n = len(json.dumps(b, ensure_ascii=False, separators=(",", ":")))
            btype = b.get("type") if isinstance(b, dict) else "not a block"
            markers.append(f"[{btype}, {n} chars left out]")
            lost += n
    return "\n".join(parts), markers, lost


def _tr_cut(s: str, full: bool) -> tuple[str, int]:
    """A string input value as JSON; over 200 characters cut to the first 160; returns (shown, chars left out)."""
    if full or len(s) <= 200:
        return json.dumps(s, ensure_ascii=False), 0
    return json.dumps(s[:160], ensure_ascii=False) + f"...(+{len(s) - 160} chars)", len(s) - 160


def _tr_input(inp: dict, full: bool) -> tuple[str, int]:
    """Tool input as key=value pairs; command strings in full; returns (text, chars left out)."""
    parts: list[str] = []
    lost = 0
    for k, v in inp.items():
        if isinstance(v, str) and k == "command":
            parts.append(f"{k}={json.dumps(v, ensure_ascii=False)}")
        elif isinstance(v, str):
            shown, n = _tr_cut(v, full)
            lost += n
            parts.append(f"{k}={shown}")
        else:
            parts.append(f"{k}={json.dumps(v, ensure_ascii=False, separators=(',', ':'))}")
    return " ".join(parts), lost


def _tr_result(text: str, is_error: bool, full: bool) -> tuple[list[str], int]:
    """Body of a tool result: first 3 and last 3 lines, an ERROR in full up to 40 lines; returns (lines, chars left out)."""
    rl = _lines(text)
    n = len(rl)
    if full:
        return rl, 0
    if is_error:
        if n <= 40:
            return rl, 0
        dropped = sum(len(x) + 1 for x in rl[40:]) - (0 if text.endswith("\n") else 1)
        return rl[:40] + [f"... {n - 40} more lines"], dropped
    if n <= 6:
        return rl, 0
    return rl[:3] + [f"... {n - 6} lines ..."] + rl[-3:], sum(len(x) + 1 for x in rl[3:-3])


def _format_transcript(text: str, full_line: int, max_lines: int) -> list[str]:
    """One entry per content block, in file order; results printed right after their tool_use."""
    entries: list[dict] = []
    by_id: dict[str, list[dict]] = {}
    other: Counter = Counter()
    broken = 0
    lost = 0

    for idx, raw in enumerate(_lines(text), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            broken += 1
            entries.append({"line": idx, "time": "", "kind": "broken", "chars": len(raw)})
            lost += len(raw)
            continue
        if not isinstance(row, dict) or row.get("type") not in ("user", "assistant"):
            other[str(row.get("type")) if isinstance(row, dict) else "not an object"] += 1
            lost += len(raw)
            continue
        msg = row.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        blocks = content if isinstance(content, list) else [{"type": "text", "text": _tr_text(content)}]
        base = {"line": idx, "time": _tr_time(row)}
        for b in blocks:
            if isinstance(b, str):
                b = {"type": "text", "text": b}
            btype = b.get("type") if isinstance(b, dict) else None
            if btype == "text":
                entries.append({**base, "kind": "text", "role": row["type"], "text": str(b.get("text", ""))})
            elif btype == "thinking":
                entries.append({**base, "kind": "thinking", "text": str(b.get("thinking", ""))})
            elif btype == "tool_use":
                inp = b.get("input")
                entry = {
                    **base,
                    "kind": "tool_use",
                    "name": str(b.get("name", "")),
                    "input": inp if isinstance(inp, dict) else {},
                    "results": [],
                }
                entries.append(entry)
                if b.get("id") is not None:
                    by_id.setdefault(str(b["id"]), []).append(entry)
            elif btype == "tool_result":
                result = {**base, "kind": "tool_result", "is_error": bool(b.get("is_error")), "matched": True}
                result["text"], result["markers"], result["lost"] = _tr_content(b.get("content"))
                tid = b.get("tool_use_id")
                owners = by_id.get(str(tid)) if tid is not None else None
                if owners:
                    owners.pop(0)["results"].append(result)
                else:
                    result["matched"] = False
                    entries.append(result)
            else:
                n = len(json.dumps(b, ensure_ascii=False, separators=(",", ":")))
                label = str(btype) if isinstance(b, dict) else "not a block"
                entries.append({**base, "kind": "unknown", "type": label, "chars": n})

    out: list[str] = []
    if other:
        out.append("other rows: " + " ".join(f"{k}={v}" for k, v in other.items()))
    if broken:
        out.append(f"broken lines: {broken}")
    tools: Counter = Counter()
    errors = 0

    def render_result(r: dict) -> None:
        nonlocal lost, errors
        pre = f"#{r['line']} {r['time']}"
        if r["is_error"]:
            errors += 1
        status = "ERROR" if r["is_error"] else "ok"
        unmatched = "" if r["matched"] else "(unmatched) "
        out.append(f"{pre}tool_result {unmatched}{status} {len(r['text'].encode('utf-8'))} bytes")
        lost += r["lost"]
        out.extend(r["markers"])
        body, n = _tr_result(r["text"], r["is_error"], r["line"] == full_line)
        lost += n
        out.extend(body)

    for e in entries:
        pre = f"#{e['line']} {e['time']}"
        full = e["line"] == full_line
        if e["kind"] == "broken":
            out.append(f"{pre}(not JSON, {e['chars']} chars skipped)")
        elif e["kind"] == "text":
            out.append(f"{pre}{e['role']}: {e['text']}")
        elif e["kind"] == "thinking":
            if full:
                out.append(f"{pre}thinking: {e['text']}")
            else:
                out.append(f"{pre}thinking: {len(e['text'])} chars")
                lost += len(e["text"])
        elif e["kind"] == "tool_use":
            tools[e["name"]] += 1
            args, n = _tr_input(e["input"], full)
            lost += n
            out.append(f"{pre}tool_use {e['name']}" + (f": {args}" if args else ""))
            for r in e["results"]:
                render_result(r)
        elif e["kind"] == "tool_result":
            render_result(e)
        else:
            out.append(f"{pre}{e['type']}: [{e['chars']} chars left out]")
            lost += e["chars"]

    footer: list[str] = []
    if tools:
        footer.append("tools: " + " ".join(f"{k}={v}" for k, v in tools.items()))
    footer.append(f"errors: {errors}")
    footer.append(f"left out: {lost} chars")

    lines = [ln for chunk in out for ln in _lines(chunk)]
    if max_lines > 0:
        limit = max(0, max_lines - len(footer))
        if len(lines) > limit:
            omitted = len(lines) - limit
            lines = lines[:limit] + [f"# ... {omitted} more lines omitted (use --max-lines 0 to see all)"]
    return lines + footer


def _detect_and_convert(
    path: Path,
    raw_bytes: bytes,
    cols_opt: list[str],
    where_opt: list[tuple[str, str]],
    by_opt: list[str],
    rows_mode: bool,
    transcript: bool = False,
    full_line: int = 0,
    max_lines: int = 0,
) -> tuple[str, list[str], bool]:
    ext = path.suffix.lower()
    if b"\x00" in raw_bytes:
        return "other", ["[binary file unchanged]"], True
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "other", ["[non-utf8 file unchanged]"], True

    if transcript:
        return "transcript", _format_transcript(text, full_line, max_lines), False

    if ext == ".jsonl":
        rows = [json.loads(ln) for ln in _lines(text) if ln.strip()]
        return "rows", _format_rows(rows, cols_opt, where_opt, by_opt, rows_mode), False

    if ext == ".json":
        data = json.loads(text)
        if isinstance(data, list) and len(data) > 0 and all(isinstance(x, dict) for x in data):
            return "rows", _format_rows(data, cols_opt, where_opt, by_opt, rows_mode), False
        return "object", _format_object(data), False

    if ext == ".py":
        return "python", _format_python(text), False

    if ext in _MD_EXTS:
        return "markdown", _lines(text), True

    if ext in _TEXT_LOG_EXTS:
        return "log", _format_log(text), False

    if ext in _OTHER_RAW_EXTS:
        return "other", _lines(text), True

    # Content-based fallback for unknown/no extension
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            data = json.loads(text)
            if isinstance(data, list) and len(data) > 0 and all(isinstance(x, dict) for x in data):
                return "rows", _format_rows(data, cols_opt, where_opt, by_opt, rows_mode), False
            return "object", _format_object(data), False
        except json.JSONDecodeError:
            non_empty = [ln for ln in _lines(text) if ln.strip()]
            if non_empty:
                try:
                    rows = [json.loads(ln) for ln in non_empty]
                    if all(isinstance(r, dict) for r in rows):
                        return "rows", _format_rows(rows, cols_opt, where_opt, by_opt, rows_mode), False
                except json.JSONDecodeError:
                    pass
    return "log", _format_log(text), False


def _render_file(
    file_arg: str,
    cols_opt: list[str],
    where_opt: list[tuple[str, str]],
    by_opt: list[str],
    rows_mode: bool,
    max_lines: int,
    transcript: bool = False,
    full_line: int = 0,
) -> str:
    p = Path(file_arg)
    raw_bytes = p.read_bytes()
    in_bytes = len(raw_bytes)
    kind, body_lines, unchanged = _detect_and_convert(
        p, raw_bytes, cols_opt, where_opt, by_opt, rows_mode, transcript, full_line, max_lines
    )

    if not transcript and max_lines > 0 and len(body_lines) > max_lines:
        omitted = len(body_lines) - max_lines
        body_lines = body_lines[:max_lines] + [
            f"# ... {omitted} more lines omitted (use --max-lines 0 to see all)"
        ]

    body_text = "\n".join(body_lines) + ("\n" if body_lines else "")
    body_bytes = len(body_text.encode("utf-8"))
    unchanged_tag = " unchanged" if unchanged else ""

    out_bytes = body_bytes
    header = ""
    for _ in range(4):
        ratio = in_bytes / out_bytes if out_bytes > 0 else 0.0
        header = f"# {file_arg} kind={kind}{unchanged_tag} in={in_bytes} out={out_bytes} (x {ratio:.1f})\n"
        new_total = len(header.encode("utf-8")) + body_bytes
        if new_total == out_bytes:
            break
        out_bytes = new_total
    return header + body_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compact data, log, JSON, and Python files.")
    parser.add_argument("files", nargs="+", metavar="FILE")
    parser.add_argument("--rows", action="store_true", help="Print rows as a compact TSV table")
    parser.add_argument("--cols", action="append", default=[], help="Comma-separated columns to select")
    parser.add_argument("--where", action="append", default=[], help="Filter rows by key=value")
    parser.add_argument("--by", action="append", default=[], help="Group rows by comma-separated columns")
    parser.add_argument("--restore", action="store_true", help="Restore --rows output back to JSONL")
    parser.add_argument("--transcript", action="store_true", help="Convert a JSONL transcript into one entry per block")
    parser.add_argument("--full", type=int, default=0, metavar="N", help="With --transcript: print the entry of file line N uncut")
    parser.add_argument("--max-lines", type=int, default=200, help="Max body lines per file (0 = unlimited)")
    args = parser.parse_args(argv)

    if args.full and not args.transcript:
        parser.error("--full needs --transcript")

    for f in args.files:
        if is_refused_path(f):
            print(f"Refused held-out path: {f}", file=sys.stderr)
            return 2

    if args.restore:
        for f in args.files:
            restored = _restore_rows_lines(Path(f).read_text(encoding="utf-8"))
            if restored:
                sys.stdout.write("\n".join(restored) + "\n")
        return 0

    cols_opt = [c.strip() for item in args.cols for c in item.split(",") if c.strip()]
    by_opt = [c.strip() for item in args.by for c in item.split(",") if c.strip()]
    where_opt: list[tuple[str, str]] = []
    for w in args.where:
        if "=" not in w:
            print(f"Invalid --where (expected key=value): {w}", file=sys.stderr)
            return 2
        k, v = w.split("=", 1)
        where_opt.append((k, v))

    outputs = [
        _render_file(f, cols_opt, where_opt, by_opt, args.rows, args.max_lines, args.transcript, args.full)
        for f in args.files
    ]
    sys.stdout.write("\n".join(outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
