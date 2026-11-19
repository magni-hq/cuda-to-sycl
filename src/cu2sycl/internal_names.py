"""File-local functions with clashing names.

The analysis is project-wide and keyed by function name, so two ``static``
functions named ``reduce`` in different files (each its own translation unit
in CUDA) would share implicit parameters and SYCL_EXTERNAL decisions.  A
``static`` function's name means nothing outside its file, so such functions
are renamed (``reduce`` -> ``reduce__b`` in ``b.cu``) before translation.
"""
from __future__ import annotations

import re
from pathlib import Path

from .lexer import K, tokenize
from .parse import parse
from .source import SourceFile


def _is_static(fn) -> bool:
    f = fn.file
    return not fn.in_class and any(f.t(x) == "static" for x in range(fn.spec_start, fn.name_p))


def rename_internal(sources: dict[str, str]) -> dict[str, str]:
    defs: dict[str, list[tuple[str, bool]]] = {}
    for path, text in sources.items():
        if not re.search(r"\bstatic\b", text):
            # only definitions are needed for files without statics too (clash partners)
            pass
        u = parse(SourceFile(Path(path), text))
        # names this file also declares non-static (an overload set with an
        # external function, 'static int tri(int)' next to 'void tri(int *)'):
        # renaming would split the set, so the static keeps its name
        external = {fn.name for fn in u.functions if not fn.in_class and not _is_static(fn)} |             {n for n, _ in u.plain_protos}
        seen = set()
        for fn in u.functions:
            if fn.body is None or fn.in_class or "::" in fn.qualname or not fn.file.is_ident(fn.name_p):
                continue
            key = (fn.name, _is_static(fn) and fn.name not in external)
            if key in seen:
                continue
            seen.add(key)
            defs.setdefault(fn.name, []).append((path, key[1]))
    inc = _includes(sources)
    rename: dict[str, set[str]] = {}                       # path -> names to rename
    for name, places in defs.items():
        files = {p for p, _ in places}
        if len(files) < 2:
            continue
        external_in = {p for p, static in places if not static}
        for p, static in places:
            # a non-static function of that name visible in this file (through its
            # includes) makes the static one part of an overload set ('static
            # Normal3f FMA(Real, ...)' next to the included 'template <T> T FMA(T,
            # T, T)'): renaming would split the set, so the name stays
            if static and not (external_in & _closure(inc, p)):
                rename.setdefault(p, set()).add(name)
    if not rename:
        return sources
    # a static function defined in a header is the includers' own copy: their
    # calls follow the rename (unless they define a function of that name too)
    stems = {p: re.sub(r"\W", "_", Path(p).stem) for p in rename}
    defined = {}
    for name, places in defs.items():
        for p, _ in places:
            defined.setdefault(p, set()).add(name)
    extra: dict[str, dict[str, str]] = {}                  # includer -> {name: renamed}
    for hdr, names in rename.items():
        if Path(hdr).suffix.lower() not in (".h", ".hpp", ".hh", ".cuh", ".inl"):
            continue
        for p in sources:
            if p != hdr and hdr in _closure(inc, p):
                for name in names:
                    if name not in defined.get(p, set()):
                        extra.setdefault(p, {})[name] = f"{name}__{stems[hdr]}"
    out = dict(sources)
    for path in set(rename) | set(extra):
        names = rename.get(path, set())
        stem = stems.get(path, "")
        mapping = {n: f"{n}__{stem}" for n in names}
        for n, new in extra.get(path, {}).items():
            mapping.setdefault(n, new)
        toks = [t for t in tokenize(sources[path]) if t.kind is not K.EOF]
        parts, prev = [], ""
        for t in toks:
            txt = t.text
            if t.kind is K.IDENT and txt in mapping and prev not in (".", "->", "::"):
                txt = mapping[txt]
            parts.append(txt)
            if t.kind not in (K.WS, K.NEWLINE, K.COMMENT):
                prev = t.text
        out[path] = "".join(parts)
    return out


def _includes(sources: dict[str, str]) -> dict[str, set[str]]:
    """Quoted includes resolved to the given sources (relative to the includer)."""
    keys = {str(Path(p).resolve()).lower(): p for p in sources}
    posix = {p: Path(p).resolve().as_posix().lower() for p in sources}
    out = {}
    for p, text in sources.items():
        got = set()
        for m in re.finditer(r'^[ \t]*#[ \t]*include[ \t]*(?:"([^"]+)"|<([^>]+)>)', text, re.M):
            inc = m.group(1) or m.group(2)
            k = str((Path(p).parent / inc).resolve()).lower() if m.group(1) else None
            if k in keys:
                got.add(keys[k])
                continue
            # through an include directory ('#include "pbrt/util/math.h"' from
            # src/pbrt/euclidean_space/): the one project file ending in that path
            tail = "/" + inc.replace("\\", "/").lstrip("./").lower()
            hits = [q for q, pp in posix.items() if pp.endswith(tail)]
            if len(hits) == 1:
                got.add(hits[0])
        out[p] = got
    return out


def _closure(inc: dict[str, set[str]], p: str) -> set[str]:
    seen, todo = set(), list(inc.get(p, ()))
    while todo:
        q = todo.pop()
        if q not in seen:
            seen.add(q)
            todo.extend(inc.get(q, ()))
    return seen


# identifiers the translation itself introduces: a program's own variable of
# that name is renamed; '__grid_constant__' (a CUDA-only parameter attribute)
# is dropped
_RESERVED = {"dyn_smem": "dyn_smem_user", "dyn_smem_acc": "dyn_smem_acc_user"}


_GLOBAL_BUILTIN = None


def unqualify_builtins(sources: dict[str, str]) -> dict[str, str]:
    """'::atomicAdd(p, v)', '::__shfl_sync(...)': CUDA builtins called with the
    global-namespace qualifier get it dropped, so the translation maps them like
    unqualified calls (the SYCL spellings live in namespaces)."""
    global _GLOBAL_BUILTIN
    if _GLOBAL_BUILTIN is None:
        from .tables import ATOMICS, ATOMIC_SCOPES, INTRINSICS, SHUFFLES
        names = set(INTRINSICS) | set(SHUFFLES) | {a + s for a in ATOMICS for s in ATOMIC_SCOPES}
        _GLOBAL_BUILTIN = re.compile(r"(?<![\w>)\]])::\s*(" + "|".join(sorted(map(re.escape, names), key=len,
                                                                                   reverse=True)) + r")\s*(?=\()")
    out = {}
    for path, text in sources.items():
        out[path] = _GLOBAL_BUILTIN.sub(lambda m: m.group(1), text) if "::" in text else text
    return out


def reserve_names(sources: dict[str, str]) -> dict[str, str]:
    out = {}
    for path, text in sources.items():
        if not any(n in text for n in (*_RESERVED, "__grid_constant__")):
            out[path] = text
            continue
        text = re.sub(r"\b__grid_constant__\s*", "", text)
        for a, b in _RESERVED.items():
            text = re.sub(rf"\b{a}\b", b, text)
        out[path] = text
    return out
