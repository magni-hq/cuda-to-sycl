"""Namespace-scope ``__shared__`` variables.

CUDA allows ``__shared__`` (and ``extern __shared__``) variables at namespace
scope: one per thread block, visible to every device function.  SYCL has no
such storage class, while the translator already handles ``__shared__``
declared inside a function (hoisted into the kernel and passed down).  So
before translation such a declaration is copied into each device function
that names it:

* ``extern __shared__ T x[];`` -- dynamic shared memory: every declaration
  aliases the same work-group buffer, so any number of copies keeps CUDA's
  meaning;
* ``__shared__ T x[N];`` -- copied only when exactly one function uses it
  (several users would each get their own storage).

Functions that declare their own ``x`` (a parameter or local of that name)
are left alone.  A declaration that cannot be moved is kept, and the
translation reports it.
"""
from __future__ import annotations

from pathlib import Path

from .lexer import LexError
from .parse import parse
from .source import SourceFile


def _decls(f: SourceFile) -> list[tuple[int, int, str, bool]]:
    """[(first, last token, name, extern)] of namespace-scope __shared__ declarations."""
    out, depth = [], 0
    p, n = 0, len(f.sig)
    while p < n:
        t = f.t(p)
        if t == "{":
            depth += 1
        elif t == "}":
            depth -= 1
        elif t == "__shared__" and depth == 0:
            a = p
            while a > 0 and f.t(a - 1) in ("extern", "static", "volatile", "inline"):
                a -= 1
            e = p
            while e < n and f.t(e) not in (";", "{", "("):
                e += 1
            if f.t(e) != ";":
                p = e
                continue
            q = e - 1                       # the declarator name: before a '[...]' suffix
            while f.t(q) == "]" and q in f.match:
                q = f.match[q] - 1
            if f.is_ident(q):
                ext = any(f.t(x) == "extern" for x in range(a, e))
                out.append((a, e, f.t(q), ext))
            p = e
        p += 1
    return out


def lift_shared_globals(sources: dict[str, str]) -> dict[str, str]:
    if not any("__shared__" in t for t in sources.values()):
        return sources
    files = {}
    for path, text in sources.items():
        try:
            files[path] = SourceFile(Path(path), text)
        except LexError:
            continue
    decls = {path: _decls(f) for path, f in files.items() if "__shared__" in f.text}
    decls = {p: d for p, d in decls.items() if d}
    if not decls:
        return sources
    # every device function (any file) that names one of them, unshadowed
    want = {name for d in decls.values() for _, _, name, _ in d}
    users: dict[str, list[tuple[str, object]]] = {}
    units = {}
    for path, f in files.items():
        if not any(w in f.text for w in want):
            continue
        u = units[path] = parse(f)
        for fn in u.functions:
            if not fn.body or not fn.is_device_code:
                continue
            lb, rb = fn.body
            own = set(fn.param_names())
            for x in range(lb + 1, rb):
                if f.t(x) in want and f.is_ident(x - 1) and f.t(x + 1) in ("=", ";", ",", "[", "{", "(") \
                        and f.t(x - 1) not in ("return", "case", "else", "goto", "throw", "delete"):
                    own.add(f.t(x))                   # a local of the same name
            names = {f.t(x) for x in range(lb + 1, rb)
                     if f.t(x) in want and f.t(x - 1) not in (".", "->", "::")} - own
            for nm in names:
                users.setdefault(nm, []).append((path, fn))
    decl_text = {}
    movable = set()
    for path, d in decls.items():
        f = files[path]
        for a, e, name, ext in d:
            decl_text[name] = f.text[f.tok(a).start:f.tok(e).end]
            if users.get(name) and (ext or len(users[name]) == 1):
                movable.add(name)
    if not movable:
        return sources
    edits: dict[str, list[tuple[int, int, str]]] = {}
    for path, d in decls.items():
        f = files[path]
        for a, e, name, _ in d:
            if name in movable:
                edits.setdefault(path, []).append(
                    (f.tok(a).start, f.tok(e).end, f"/* cu2sycl: __shared__ '{name}' moved into its users */"))
    for name in movable:
        for path, fn in users[name]:
            f = files[path]
            pos = f.tok(fn.body[0]).end
            edits.setdefault(path, []).append((pos, pos, " " + decl_text[name]))
    out = dict(sources)
    for path, es in edits.items():
        text = sources[path]
        for s, e, rep in sorted(es, key=lambda x: (x[0], x[1]), reverse=True):
            text = text[:s] + rep + text[e:]
        out[path] = text
    return out
