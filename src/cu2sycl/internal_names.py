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
    rename: dict[str, set[str]] = {}                       # path -> names to rename
    for name, places in defs.items():
        files = {p for p, _ in places}
        if len(files) < 2:
            continue
        for p, static in places:
            if static:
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
    inc = _includes(sources)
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
    out = {}
    for p, text in sources.items():
        got = set()
        for m in re.finditer(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', text, re.M):
            k = str((Path(p).parent / m.group(1)).resolve()).lower()
            if k in keys:
                got.add(keys[k])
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


_ANON_SHARED = re.compile(r"__shared__(\s+(?:volatile\s+|static\s+)*)(union|struct)(\s*)\{")


def name_anonymous_shared(sources: dict[str, str]) -> dict[str, str]:
    """'__shared__ union { int a[32]; float b[32]; } u;': an unnamed type can
    not be named in the work-group memory allocation, so it is split into a
    named type and a declaration of it."""
    out = {}
    for path, text in sources.items():
        if "__shared__" not in text or not _ANON_SHARED.search(text):
            out[path] = text
            continue
        res, pos, n = [], 0, 0
        for m in _ANON_SHARED.finditer(text):
            if m.start() < pos:
                continue
            depth, i = 1, m.end()
            while i < len(text) and depth:
                depth += (text[i] == "{") - (text[i] == "}")
                i += 1
            body = text[m.end() - 1:i]                    # '{ ... }'
            tag = f"cu2sycl_shared_t{n}"
            n += 1
            res.append(text[pos:m.start()])
            res.append(f"{m.group(2)} {tag} {body}; __shared__{m.group(1)}{m.group(2)} {tag}")
            pos = i
        res.append(text[pos:])
        out[path] = "".join(res)
    return out
