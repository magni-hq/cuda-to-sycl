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
* ``__shared__ T x[N];`` -- copied when exactly one function uses it; with
  several users it is declared in each kernel that reaches them and passed to
  every device function on the way as a reference parameter (first, so that
  default arguments stay last), when that is clearly safe.

Functions that declare their own ``x`` (a parameter or local of that name)
are left alone.  A declaration that cannot be moved is kept, and the
translation reports it.
"""
from __future__ import annotations

from pathlib import Path

from .lexer import LexError
from .parse import parse
from .source import SourceFile


_QUALS = ("extern", "static", "volatile", "inline", "__device__", "__shared__")


def _decls(f: SourceFile) -> list[tuple[int, int, str, bool, int]]:
    """[(first, last token, name, extern, name token)] of namespace-scope __shared__ declarations."""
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
            while a > 0 and f.t(a - 1) in _QUALS:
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
                out.append((a, e, f.t(q), ext, q))
            p = e
        p += 1
    return out


def _local_decl(f: SourceFile, a: int, e: int) -> str:
    """The declaration as a block-scope one: no __device__ / static / inline."""
    toks = [x for x in range(a, e) if f.t(x) not in ("__device__", "static", "inline")]
    first = toks[0] if toks else a
    keep = f.text[f.tok(first).start:f.tok(e).end]
    for x in range(first, e):
        if f.t(x) in ("__device__", "static", "inline"):
            keep = keep.replace(f.t(x) + " ", "", 1)
    return keep


def _call_paren(f: SourceFile, x: int) -> int | None:
    """The '(' of a call starting at token x: 'name(' or 'name<args>('."""
    if f.t(x + 1) == "(":
        return x + 1
    if f.t(x + 1) != "<":
        return None
    depth, y = 0, x + 1
    while y < len(f.sig):
        t = f.t(y)
        if t == "<":
            depth += 1
        elif t == ">":
            depth -= 1
        elif t == ">>":
            depth -= 2
        elif t in (";", "{", "}"):
            return None
        elif t == "(" and y in f.match:
            y = f.match[y]
        if depth <= 0:
            return y + 1 if f.t(y + 1) == "(" else None
        y += 1
    return None


def _calls(f: SourceFile, fn, names: set[str]) -> list[int]:
    """For each call 'name(' / 'name<args>(' to the given functions in fn's body,
    the token index just before its '('."""
    lb, rb = fn.body
    out = []
    for x in range(lb + 1, rb):
        if f.t(x) in names and f.t(x - 1) not in (".", "->", "::"):
            q = _call_paren(f, x)
            if q is not None:
                out.append(q - 1)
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
    want = {d[2] for ds in decls.values() for d in ds}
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
    decl_text, decl_at = {}, {}
    movable, passed = set(), {}
    for path, d in decls.items():
        f = files[path]
        for a, e, name, ext, q in d:
            decl_text[name] = _local_decl(f, a, e)
            decl_at[name] = (path, a, e, q)
            if users.get(name) and (ext or len(users[name]) == 1):
                movable.add(name)
    # sized variables used by several device functions: declared in the kernels that
    # reach them and passed down by reference
    multi = [nm for nm in decl_at if nm not in movable and users.get(nm) and nm not in passed]
    plans = _plan_passing(files, units, users, decl_at, multi) if multi else {}
    if not movable and not plans:
        return sources
    edits: dict[str, list[tuple[int, int, str]]] = {}
    for name, (path, a, e, _) in decl_at.items():
        if name in movable or name in plans:
            f = files[path]
            edits.setdefault(path, []).append(
                (f.tok(a).start, f.tok(e).end, f"/* cu2sycl: __shared__ '{name}' moved into its users */"))
    for name in movable:
        for path, fn in users[name]:
            f = files[path]
            pos = f.tok(fn.body[0]).end
            edits.setdefault(path, []).append((pos, pos, " " + decl_text[name]))
    for name, plan in plans.items():
        for path, pos, text in plan:
            edits.setdefault(path, []).append((pos, pos, text))
    out = dict(sources)
    for path, es in edits.items():
        text = sources[path]
        for s, e, rep in sorted(es, key=lambda x: (x[0], x[1]), reverse=True):
            text = text[:s] + rep + text[e:]
        out[path] = text
    return out


def _plan_passing(files, units, users, decl_at, names):
    """For each variable: insertions that declare it in the kernels reaching its
    users and pass it to every device function on the way, or nothing when that
    is not clearly safe (overloads, calls from host code, a function used as a
    value, a variable used outside device functions)."""
    for path, f in files.items():           # every file: callers can be anywhere
        if path not in units:
            units[path] = parse(f)
    defs: dict[str, list[tuple[str, object]]] = {}
    protos: dict[str, list[tuple[str, object]]] = {}
    hostfns: dict[str, list[tuple[str, object]]] = {}
    for path, u in units.items():
        for fn in u.functions:
            if fn.body and fn.is_device_code:
                defs.setdefault(fn.name, []).append((path, fn))
            elif fn.body:
                hostfns.setdefault(fn.name, []).append((path, fn))
            else:
                protos.setdefault(fn.name, []).append((path, fn))
    plans = {}
    for name in names:
        path0, a, e, q = decl_at[name]
        f0 = files[path0]
        if any(f0.t(x) == "extern" for x in range(a, e)):
            continue
        type_toks = [x for x in range(a, q) if f0.t(x) not in _QUALS]
        if not type_toks:
            continue
        typ = f0.text_of(type_toks[0], type_toks[-1] + 1)
        dims = f0.text_of(q + 1, e)
        param = f"{typ} (&{name}){dims}" if dims.strip() else f"{typ} &{name}"
        need = {fn.name for _, fn in users[name] if not fn.is_kernel}
        kernels = {(p, fn.name) for p, fn in users[name] if fn.is_kernel}
        changed = True
        ok = True
        while changed and ok:
            changed = False
            for fname, lst in defs.items():
                for p, fn in lst:
                    if not _calls(files[p], fn, need):
                        continue
                    if fn.is_kernel:
                        if (p, fname) not in kernels:
                            kernels.add((p, fname))
                            changed = True
                    elif fname not in need:
                        need.add(fname)
                        changed = True
        # safety: one definition each, no template, never called from host code or used as a value
        for fname in need:
            if len(defs.get(fname, [])) != 1 or fname in hostfns:
                ok = False
        for p, u in units.items():
            f = files[p]
            for x in range(len(f.sig)):
                t = f.t(x)
                if t == name and f.t(x - 1) not in (".", "->", "::"):
                    if not any(fn.body and fn.body[0] < x < fn.body[1] and (fn.is_kernel or fn.name in need)
                               for fn in u.functions) and not (p == path0 and a <= x < e):
                        ok = False            # used outside the functions that will see it
                if t in need and _call_paren(f, x) is None:
                    ok = False                # a function used as a value
            for fn in u.functions:
                if fn.body and not (fn.is_kernel or fn.name in need) and _calls(f, fn, need):
                    ok = False                # a caller that would not have the variable
        if not ok or not kernels:
            continue
        ins = []
        for fname in need:
            for p, fn in defs[fname] + protos.get(fname, []):
                f = files[p]
                empty = fn.rparen == fn.lparen + 1 or (fn.rparen == fn.lparen + 2 and f.t(fn.lparen + 1) == "void")
                if empty and fn.rparen == fn.lparen + 2:
                    ins.append((p, f.tok(fn.lparen + 1).start, f"{param} /* cu2sycl: was "))
                    ins.append((p, f.tok(fn.lparen + 1).end, " */"))
                else:
                    ins.append((p, f.tok(fn.lparen).end, param + ("" if empty else ", ")))
        for p, fn in [x for lst in defs.values() for x in lst]:
            if not (fn.is_kernel and (p, fn.name) in kernels) and fn.name not in need:
                continue
            f = files[p]
            if fn.is_kernel:
                ins.append((p, f.tok(fn.body[0]).end, " __shared__ " + param.replace(f"(&{name})", name, 1)
                            .replace(f"&{name}", name, 1) + ";"))
            for x in _calls(f, fn, need):
                close = f.close_of(x + 1)
                ins.append((p, f.tok(x + 1).end, name + ("" if close == x + 2 else ", ")))
        plans[name] = ins
    return plans
