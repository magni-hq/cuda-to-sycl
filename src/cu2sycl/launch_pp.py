"""Preprocessor conditionals inside a kernel launch.

    k<<<grid, block
    #ifdef DYNAMIC_PARTITION
        , l_mem_size
    #endif
        >>>(n, out
    #ifdef DYNAMIC_PARTITION
        , worklist
    #endif
        );

The launch is one statement, so its translation (argument staging, the
nd_range, the kernel lambda) cannot keep directives in the middle.  Before
translation the statement is rewritten into one complete launch per
combination of its conditions, under the same directives:

    #ifdef DYNAMIC_PARTITION
    k<<<grid, block, l_mem_size>>>(n, out, worklist);
    #else
    k<<<grid, block>>>(n, out);
    #endif

Groups with the same condition share one choice.  Only simple groups are
handled (#if / #ifdef / #ifndef, an optional #else, no #elif or nesting, at
most three distinct conditions); anything else is left for the LAUNCH-PP
diagnostic.
"""
from __future__ import annotations

import re

_DIRECTIVE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")
_MAX_LINES = 60
_MAX_CONDS = 3


def _launch_region(lines: list[str], i: int) -> int | None:
    """lines[i] holds '<<<'.  Returns the index of the line that ends the launch
    statement (the ';' after the argument list), or None."""
    seen_open, depth, after = False, 0, False
    for j in range(i, min(len(lines), i + _MAX_LINES)):
        line = lines[j]
        if _DIRECTIVE.match(line):
            continue
        k = line.find(">>>") if (j == i or not after) else -1
        text = line
        if not after:
            if k < 0:
                continue
            after = True
            text = line[k + 3:]
        for c in re.sub(r'"(?:[^"\\]|\\.)*"|//.*', "", text):
            if c == "(":
                depth += 1
                seen_open = True
            elif c == ")":
                depth -= 1
            elif c == ";" and seen_open and depth == 0:
                return j
    return None


def _groups(region: list[str]) -> list[tuple[int, int | None, int, str]] | None:
    """[(if_line, else_line|None, endif_line, condition key)] or None when the
    region holds anything but simple, non-nested groups."""
    out, cur = [], None
    for n, line in enumerate(region):
        m = _DIRECTIVE.match(line)
        if not m:
            continue
        kw = m.group(1)
        if kw in ("if", "ifdef", "ifndef"):
            if cur is not None:
                return None
            cur = [n, None, f"{kw} {m.group(2).strip()}"]
        elif kw == "else":
            if cur is None or cur[1] is not None:
                return None
            cur[1] = n
        elif kw == "endif":
            if cur is None:
                return None
            out.append((cur[0], cur[1], n, cur[2]))
            cur = None
        else:                                   # #elif
            return None
    return None if cur is not None else out


def _variant(region: list[str], groups, choice: dict[str, bool]) -> list[str]:
    keep = [True] * len(region)
    for a, e, z, key in groups:
        on = choice[key]
        for n in range(a, z + 1):
            if n in (a, e, z):
                keep[n] = False
            elif e is None:
                keep[n] = on
            else:
                keep[n] = on if n < e else not on
    return [l for l, k in zip(region, keep) if k]


def _emit(region, groups, keys, lines_of, choice, out, depth=0):
    if depth == len(keys):
        out.extend(_variant(region, groups, choice))
        return
    key = keys[depth]
    out.append(lines_of[key])
    _emit(region, groups, keys, lines_of, {**choice, key: True}, out, depth + 1)
    out.append("#else")
    _emit(region, groups, keys, lines_of, {**choice, key: False}, out, depth + 1)
    out.append("#endif")


def expand_launch_conditionals(sources: dict[str, str]) -> dict[str, str]:
    out = {}
    for path, text in sources.items():
        if "<<<" not in text or "#" not in text:
            out[path] = text
            continue
        nl = "\r\n" if "\r\n" in text else "\n"
        lines = text.split(nl)
        res, i, changed = [], 0, False
        while i < len(lines):
            line = lines[i]
            end = _launch_region(lines, i) if "<<<" in line and not _DIRECTIVE.match(line) else None
            if end is not None and any(_DIRECTIVE.match(l) for l in lines[i:end + 1]):
                region = lines[i:end + 1]
                groups = _groups(region)
                keys = list(dict.fromkeys(g[3] for g in groups)) if groups else []
                if groups and len(keys) <= _MAX_CONDS:
                    lines_of = {g[3]: region[g[0]].strip() for g in reversed(groups)}
                    _emit(region, groups, keys, lines_of, {}, res)
                    i = end + 1
                    changed = True
                    continue
            res.append(line)
            i += 1
        out[path] = nl.join(res) if changed else text
    return out
