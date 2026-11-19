"""Inline kernel-launch wrappers at their call sites.

A *launch wrapper* is a host function whose parameter is used as the kernel
of a ``<<<...>>>`` launch, e.g.::

    template <typename Kernel, typename... Args>
    static void launch(Kernel kernel, const params & p, Args&&... args) {
        kernel<<<p.grid, p.block, p.smem, p.stream>>>(std::forward<Args>(args)...);
    }

Inside the wrapper the kernel is only a function pointer, so the launch cannot
be translated: SYCL needs to know which kernel runs to pass its ``nd_item`` /
local-memory arguments and to pick the ``nd_range``.  Each call site with a
known kernel (``launch(k<T, 4>, p, x, y)``, ``&k``, or a local variable
initialised from such an expression or a ``c ? k1 : k2`` chain) is therefore
replaced by a copy of the wrapper's body with the parameters bound to the call
arguments, which turns it into an ordinary direct launch.  Wrappers that pass
their kernel parameter on to another wrapper are wrappers too; inlining is
repeated until no call site changes.

A function template whose every call site was inlined keeps its signature but
gets a stub body, so its (untranslatable) launch is never instantiated.

Preprocessor conditionals in a copied body are kept, except blocks guarded by
a macro that the translated code never defines (all its definitions sit under
a CUDA version test that is false for cu2sycl's ``CUDART_VERSION``), and
blocks guarded by a version-dependent macro around a ``cudaLaunchKernelEx``
path (ggml's PDL launch): that call is lowered to the same launch as the
``<<<>>>`` fallback beside it, so the copy keeps only the fallback (see
``off_macros``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .diagnostics import Diagnostics
from .lexer import K, Token, tokenize
from .macros import macro_params
from .parse import TYPE_KEYWORDS, Function, Unit, parse
from .source import SourceFile

VERSION_GUARD = re.compile(r"\b(?:CUDART_VERSION|CUDA_VERSION|__CUDACC_VER_MAJOR__)\s*>=?\s*\d")
# what translated code sees in version tests (runtime.hpp defines CUDART_VERSION 12000)
VERSION_VALUES = {"CUDART_VERSION": 12000, "CUDA_VERSION": 12000, "__CUDACC_VER_MAJOR__": 12}
ASSIGN_OPS = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", "++", "--"}
NOT_DECL_PREV = {"return", "case", "goto", "new", "delete", "throw", "else", "do", "sizeof",
                 "co_return", "co_yield", "typename", "template", "operator"}
TEMPLATE_STD = {"static_cast", "reinterpret_cast", "const_cast", "dynamic_cast", "forward", "move",
                "numeric_limits", "vector", "array", "tuple", "pair", "is_same", "is_same_v",
                "enable_if_t", "conditional_t", "integral_constant", "declval"}
MAX_ROUNDS = 6


@dataclass
class Param:
    name: str
    type_text: str
    default: str | None
    pack: bool
    is_ref: bool
    is_const_value: bool


@dataclass
class TParam:
    name: str
    default: str | None
    pack: bool


@dataclass
class Wrapper:
    fn: Function
    params: list[Param]
    tparams: list[TParam]
    kparam: int


@dataclass
class Call:
    start: int                    # sig index of the first token of the call
    end: int                      # sig index of the ';'
    targs: list[str]
    args: list[tuple[int, int]]


@dataclass
class _Stats:
    inlined: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# small helpers on SourceFile


def _render(f: SourceFile, a: int, b: int) -> str:
    """Text of sig tokens [a, b) with inner trivia collapsed to one space and
    '>>' split (so 'k<a<b>><<<' still parses as a launch)."""
    out: list[str] = []
    for p in range(a, b):
        if p > a and f.tok(p - 1).end != f.tok(p).start:
            out.append(" ")
        t = f.t(p)
        out.append("> >" if t == ">>" else t)
    return "".join(out).strip()


def _split_args(f: SourceFile, a: int, b: int, tnames: set[str]) -> list[tuple[int, int]]:
    parts: list[tuple[int, int]] = []
    start = p = a
    while p < b:
        s = f.t(p)
        if s in ("(", "[", "{") and p in f.match:
            p = f.match[p] + 1
            continue
        if s == "<" and f.is_ident(p - 1) and f.t(p - 1) in tnames:
            p = min(f.skip_angles(p), b)
            continue
        if s == ",":
            parts.append((start, p))
            start = p + 1
        p += 1
    if start < b or parts:
        parts.append((start, b))
    return parts


def _top_level_find(f: SourceFile, a: int, b: int, what: str, tnames: set[str]) -> int | None:
    p = a
    while p < b:
        s = f.t(p)
        if s in ("(", "[", "{") and p in f.match:
            p = f.match[p] + 1
            continue
        if s == "<" and f.is_ident(p - 1) and f.t(p - 1) in tnames:
            p = f.skip_angles(p)
            continue
        if s == what:
            return p
        p += 1
    return None


def _is_simple(f: SourceFile, a: int, b: int) -> bool:
    if b - a != 1:
        return False
    return f.kind(a) in (K.NUMBER, K.CHAR, K.STRING) or f.is_ident(a)


def _idents(text: str) -> set[str]:
    return {t.text for t in tokenize(text) if t.kind is K.IDENT}


def _stmt_context(f: SourceFile, p: int) -> bool:
    prev = f.t(p - 1)
    if p == 0 or prev in (";", "{", "}", "else", "do", ":"):
        return True
    if prev == ")" and p - 1 in f.match:
        return f.t(f.match[p - 1] - 1) in ("if", "for", "while", "switch")
    return False


def _enclosing_block(f: SourceFile, x: int, lb: int, rb: int) -> tuple[int, int]:
    q = x - 1
    while q > lb:
        s = f.t(q)
        if s in (")", "]", "}") and q in f.match:
            q = f.match[q] - 1
            continue
        if s == "{":
            return q, f.close_of(q)
        q -= 1
    return lb, rb


def _stmt_bounds(f: SourceFile, x: int, floor: int, ceil: int) -> tuple[int, int] | None:
    """Declaration statement around name x: (first token of its type, ';')."""
    a = x
    while a - 1 > floor:
        t = f.t(a - 1)
        if f.is_ident(a - 1) or t in ("*", "&", "::"):
            a -= 1
        elif t == ">":
            depth, q = 0, a - 1
            while q > floor:
                depth += {">": 1, ">>": 2, "<": -1}.get(f.t(q), 0)
                if depth == 0:
                    break
                q -= 1
            if q <= floor:
                return None
            a = q
        else:
            break
    if f.t(a - 1) not in (";", "{", "}", ")", "]"):
        return None
    b = x
    while b < ceil and f.t(b) != ";":
        if f.t(b) in ("(", "[", "{") and b in f.match:
            b = f.match[b] + 1
            continue
        b += 1
    return (a, b) if b < ceil else None


# ---------------------------------------------------------------------------
# wrapper discovery


def _params(fn: Function) -> list[Param] | None:
    f = fn.file
    out: list[Param] = []
    for a, b in fn.param_ranges():
        eq = next((x for x in range(a, b) if f.t(x) == "=" and not f.in_brackets(x, a, b)), None)
        end = eq if eq is not None else b
        name_p = None
        for x in range(end - 1, a - 1, -1):
            if f.is_ident(x) and f.t(x) not in TYPE_KEYWORDS:
                name_p = x
                break
        if name_p is None or name_p == a or name_p != end - 1:
            return None
        ty = [f.t(x) for x in range(a, name_p)]
        if "(" in ty or "[" in ty:
            return None
        out.append(Param(
            name=f.t(name_p), type_text=f.text_of(a, name_p),
            default=f.text_of(eq + 1, b) if eq is not None else None,
            pack="..." in ty, is_ref="&" in ty or "&&" in ty,
            is_const_value="const" in ty and "*" not in ty))
    return out


def _tparams(fn: Function) -> list[TParam]:
    f = fn.file
    p = fn.decl_start
    out: list[TParam] = []
    while p < fn.spec_start and f.t(p) == "template" and f.t(p + 1) == "<":
        end = f.skip_angles(p + 1)
        out = []
        for x, y in f.split_commas(p + 2, end - 1):
            toks = [f.t(i) for i in range(x, y)]
            if not toks:
                continue
            eq = toks.index("=") if "=" in toks else None
            head = toks[:eq] if eq is not None else toks
            names = [t for t in head if t and (t[0].isalpha() or t[0] == "_") and t not in TYPE_KEYWORDS]
            if not names:
                continue
            out.append(TParam(names[-1], f.text_of(x + eq + 1, y) if eq is not None else None, "..." in head))
        p = end
    return out


def _void_return(fn: Function) -> bool:
    f = fn.file
    spec = {"static", "inline", "__inline__", "__forceinline__", "__host__", "extern", "constexpr",
            "__noinline__", "[[", "]]", "nodiscard", "maybe_unused"}
    toks = [f.t(x) for x in range(fn.spec_start, fn.name_p)]
    while toks and toks[-1] == "::":
        toks = toks[:-2]
    return [t for t in toks if t not in spec] == ["void"]


class _Index:
    """Project-wide facts the inliner needs, rebuilt each round."""

    def __init__(self, files: dict[str, SourceFile], units: dict[str, Unit],
                 kernels: set[str] = frozenset(), templates: set[str] = frozenset()):
        self.files = files
        self.units = units
        self.kernels: set[str] = set(kernels)
        self.templates: set[str] = set(templates)
        defs: dict[str, list[Function]] = {}
        for u in units.values():
            for fn in u.functions:
                if fn.is_kernel:
                    self.kernels.add(fn.name)
                if fn.is_template:
                    self.templates.add(fn.name)
                if fn.body:
                    defs.setdefault(fn.name, []).append(fn)
        self.defs = defs
        self.tnames = self.kernels | self.templates | TEMPLATE_STD
        self.wrappers: dict[str, Wrapper] = {}
        self._find_wrappers()

    def _find_wrappers(self) -> None:
        launches: dict[int, list] = {}
        for u in self.units.values():
            for ln in u.launches:
                if ln.func is not None:
                    launches.setdefault(id(ln.func), []).append(ln)
        cands = [fns[0] for n, fns in self.defs.items()
                 if len(fns) == 1 and not fns[0].is_device_code and not fns[0].in_class
                 and n not in self.kernels]
        info = {id(fn): _params(fn) for fn in cands}
        changed = True
        while changed:
            changed = False
            for fn in cands:
                if fn.name in self.wrappers or not info[id(fn)]:
                    continue
                params = info[id(fn)]
                names = [p.name for p in params]
                k = None
                for ln in launches.get(id(fn), []):
                    if ln.callee in names and ln.callee_range[1] - ln.callee_range[0] == 1 and ln.targs is None:
                        k = names.index(ln.callee)
                        break
                if k is None:
                    for call, w in self.calls_in(fn.file, fn.body[0] + 1, fn.body[1]):
                        if w.kparam < len(call.args):
                            a, b = call.args[w.kparam]
                            if b - a == 1 and fn.file.t(a) in names:
                                k = names.index(fn.file.t(a))
                                break
                if k is not None and not params[k].pack and _void_return(fn):
                    self.wrappers[fn.name] = Wrapper(fn, params, _tparams(fn), k)
                    changed = True

    def calls_in(self, f: SourceFile, a: int, b: int):
        """Statement calls of known wrappers in sig range [a, b)."""
        p = a
        while p < b:
            w = self.wrappers.get(f.t(p))
            if w is not None and f.is_ident(p):
                c = self.call_at(f, p, w)
                if c is not None:
                    yield c, w
                    p = c.end + 1
                    continue
            p += 1

    def call_at(self, f: SourceFile, p: int, w: Wrapper) -> Call | None:
        if f.t(p - 1) in (".", "->"):
            return None
        start = p
        while f.t(start - 1) == "::":
            start -= 1
            if f.is_ident(start - 1):
                start -= 1
        if f is w.fn.file and w.fn.decl_start <= p <= w.fn.rparen:
            return None
        q = p + 1
        targs: list[str] = []
        if f.t(q) == "<":
            e = f.skip_angles(q)
            if f.t(e - 1) != ">":
                return None
            targs = [f.text_of(x, y).strip() for x, y in _split_args(f, q + 1, e - 1, self.tnames)]
            q = e
        if f.t(q) != "(" or q not in f.match:
            return None
        rp = f.match[q]
        if f.t(rp + 1) != ";" or not _stmt_context(f, start):
            return None
        args = _split_args(f, q + 1, rp, self.tnames)
        if len(args) == 1 and args[0][0] == args[0][1]:
            args = []
        return Call(start, rp + 1, targs, args)

    def kernel_expr(self, f: SourceFile, a: int, b: int) -> str | None:
        x = a
        if f.t(x) == "&":
            x += 1
        start = x
        if f.t(x) == "::":
            x += 1
        while f.is_ident(x) and f.t(x + 1) == "::":
            x += 2
        if not f.is_ident(x) or f.t(x) not in self.kernels:
            return None
        x += 1
        if f.t(x) == "<":
            x = f.skip_angles(x)
        if x != b:
            return None
        return _render(f, start, b)


# ---------------------------------------------------------------------------
# preprocessor facts


def _pp_tokens(cond: str) -> list[str]:
    return re.findall(r"\d[\w.]*|[A-Za-z_]\w*|&&|\|\||[<>=!]=|[<>!()]", cond)


def version_test(cond: str) -> bool | None:
    """Value of an `#if` condition for translated code (VERSION_VALUES), in
    three-valued logic: other macros and defined() are unknown (None).  E.g.
    '!defined(HIP) && CUDART_VERSION >= 11080' is None, 'CUDART_VERSION >= 12080'
    is False."""
    toks = _pp_tokens(cond)
    pos = 0

    def peek() -> str:
        return toks[pos] if pos < len(toks) else ""

    def take() -> str:
        nonlocal pos
        pos += 1
        return toks[pos - 1] if pos <= len(toks) else ""

    def primary():
        t = take()
        if t == "!":
            v = primary()
            return None if v is None else (not v)
        if t == "(":
            v = disj()
            if peek() == ")":
                take()
            return v
        if t == "defined":
            if peek() == "(":
                take()
                take()
                if peek() == ")":
                    take()
            else:
                take()
            return None
        if t in VERSION_VALUES:
            return VERSION_VALUES[t]
        if t[:1].isdigit():
            try:
                return int(re.sub(r"[uUlL]+$", "", t), 0)
            except ValueError:
                return None
        return None

    def rel():
        v = primary()
        while peek() in ("<", ">", "<=", ">=", "==", "!="):
            op, w = take(), primary()
            if v is None or w is None:
                v = None
            else:
                v = {"<": v < w, ">": v > w, "<=": v <= w, ">=": v >= w, "==": v == w, "!=": v != w}[op]
        return v

    def conj():
        v = rel()
        while peek() == "&&":
            take()
            w = rel()
            v = False if (v is False or w is False) else (None if (v is None or w is None) else bool(v and w))
        return v

    def disj():
        v = conj()
        while peek() == "||":
            take()
            w = conj()
            v = True if (v is True or w is True) else (None if (v is None or w is None) else bool(v or w))
        return v

    v = disj()
    if pos != len(toks) or v is None:
        return None
    return bool(v)


def off_macros(sources: dict[str, str]) -> set[str]:
    """Macros a wrapper copy treats as undefined.

    * Macros whose every #define sits under a CUDA version test that is false
      for translated code (VERSION_VALUES, matching runtime.hpp): never defined.
    * Macros only ever defined under version tests that guard a
      cudaLaunchKernelEx call (ggml's GGML_CUDA_USE_PDL).  cu2sycl lowers that
      call to the same launch as the plain '<<<>>>' fallback beside it, so a
      copy keeps just the fallback: one kernel instance per call site, and
      programmatic dependent launch is a no-op on in-order queues anyway.
    """
    rec: dict[str, list[tuple[bool, bool]]] = {}     # name -> [(under a version test, disabled)]
    ext: set[str] = set()                              # macros guarding a cudaLaunchKernelEx call
    for text in sources.values():
        if "#" not in text:
            continue
        stack: list[str] = []
        guards: list[str | None] = []                  # macro tested by each open #if
        for line in re.sub(r"\\\r?\n", " ", text).splitlines():
            m = re.match(r"\s*#\s*(\w+)(.*)", line)
            if not m:
                if "cudaLaunchKernelEx" in line:
                    ext.update(g for g in guards if g)
                continue
            d, rest = m.group(1), m.group(2)
            if d in ("if", "ifdef", "ifndef"):
                stack.append(rest if d == "if" else "")
                g = None
                if d == "ifdef":
                    g = rest.strip()
                elif d == "if":
                    gm = re.fullmatch(r"\s*defined\s*\(?\s*([A-Za-z_]\w*)\s*\)?\s*", rest)
                    g = gm.group(1) if gm else None
                guards.append(g)
            elif d == "elif" and stack:
                stack[-1] = rest
                guards[-1] = None
            elif d == "else" and stack:
                stack[-1] = ""
                guards[-1] = None
            elif d == "endif" and stack:
                stack.pop()
                guards.pop()
            elif d == "define":
                nm = re.match(r"\s*([A-Za-z_]\w*)", rest)
                if nm:
                    vers = [c for c in stack if VERSION_GUARD.search(c)]
                    rec.setdefault(nm.group(1), []).append(
                        (bool(vers), any(version_test(c) is False for c in vers)))
    off = {n for n, g in rec.items() if all(dis for _, dis in g)}
    off |= {n for n in ext if n in rec and all(ver for ver, _ in rec[n])}
    return off


def _directive_value(words: list[str], off: set[str]) -> bool | None:
    if not words:
        return None
    d, rest = words[0], " ".join(words[1:])
    if d == "ifdef":
        return False if rest in off else None
    if d == "ifndef":
        return True if rest in off else None
    if d == "if":
        m = re.fullmatch(r"(!\s*)?defined\s*\(?\s*([A-Za-z_]\w*)\s*\)?", rest)
        if m and m.group(2) in off:
            return bool(m.group(1))
    return None


def _resolve_pp(toks: list[Token], off: set[str]) -> list[bool] | None:
    """Keep-mask over toks that drops #if blocks decided by `off` macros."""
    keep = [True] * len(toks)
    stack: list[list] = []        # [resolved?, branch_live]

    def dropping() -> bool:
        return any(s[0] and not s[1] for s in stack)

    i, n = 0, len(toks)
    while i < n:
        t = toks[i]
        if t.kind is not K.PP_BEGIN:
            keep[i] = not dropping()
            i += 1
            continue
        j = i
        words: list[str] = []
        while j < n and toks[j].kind is not K.PP_END:
            if not toks[j].trivia and toks[j].kind is not K.PP_BEGIN:
                words.append(toks[j].text)
            j += 1
        if j + 1 < n and toks[j + 1].kind is K.NEWLINE:
            j += 1
        d = words[0] if words else ""
        was_dropping = dropping()
        show = not was_dropping
        if d in ("if", "ifdef", "ifndef"):
            v = None if was_dropping else _directive_value(words, off)
            stack.append([v is not None, True if v is None else v])
            show = show and v is None
        elif d in ("elif", "else", "endif") and stack:
            top = stack[-1]
            if top[0]:
                if d == "elif":
                    return None
                show = False
                if d == "else":
                    top[1] = not top[1]
                else:
                    stack.pop()
            elif d == "endif":
                stack.pop()
        for x in range(i, min(j + 1, n)):
            keep[x] = show
        i = j + 1
    return keep


# ---------------------------------------------------------------------------
# instantiation of a wrapper body at one call site


class _Fail(Exception):
    pass


def _body_info(w: Wrapper):
    f = w.fn.file
    lb, rb = w.fn.body
    declared: set[str] = set()
    depth = 0
    for p in range(lb + 1, rb):
        s = f.t(p)
        if s in ("(", "["):
            depth += 1
        elif s in (")", "]"):
            depth -= 1
        if depth or not f.is_ident(p) or s in TYPE_KEYWORDS:
            continue
        prev = f.t(p - 1)
        if f.t(p + 1) in ("=", ";", ",", "(", "{", "[", ":") and (
                (f.is_ident(p - 1) and prev not in NOT_DECL_PREV) or prev in ("*", "&", ">", "&&")):
            declared.add(s)
    modified: set[str] = set()
    for p in range(lb + 1, rb):
        if not f.is_ident(p) or f.t(p - 1) in (".", "->", "::"):
            continue
        if f.t(p + 1) in ASSIGN_OPS or f.t(p - 1) in ("++", "--") or \
                (f.t(p - 1) == "&" and f.t(p - 2) in ("(", ",", "=", "return", "{")):
            modified.add(f.t(p))
    # parameters are substituted away; 'a * ncols2;' is not a declaration of them
    declared -= {p.name for p in w.params} | {t.name for t in w.tparams}
    return declared, modified


def instantiate(idx: _Index, w: Wrapper, f: SourceFile, call: Call, kexpr: str, indent: str,
                off: set[str], macro_params: set[str] | None, outer: frozenset = frozenset()) -> str:
    """Replacement text for `call` (a statement) with the wrapper body inlined.
    `outer`: template parameter names of the calling function, which no
    declaration in the copied body may reuse ('declaration shadows template
    parameter')."""
    wf = w.fn.file
    lb, rb = w.fn.body
    declared, modified = _body_info(w)
    args = [f.text_of(a, b).strip() for a, b in call.args]
    nonpack = [i for i, p in enumerate(w.params) if not p.pack]
    pack_i = next((i for i, p in enumerate(w.params) if p.pack), None)
    if pack_i is not None and pack_i != len(w.params) - 1:
        raise _Fail("parameter pack is not the last parameter")
    if pack_i is None and len(args) > len(w.params):
        raise _Fail("too many arguments")

    # template arguments
    tmap: dict[str, str] = {}
    pack_types: set[str] = set()
    kp = w.params[w.kparam]
    ktype = kp.type_text.replace("const", "").replace("&", "").strip()
    for i, tp in enumerate(w.tparams):
        if tp.pack:
            if i < len(call.targs):
                raise _Fail("explicit arguments for a template parameter pack")
            pack_types.add(tp.name)
            continue
        if i < len(call.targs):
            ta = call.targs[i]
            tmap[tp.name] = ta if re.fullmatch(r"[\w:]+", ta) else f"({ta})" if _is_value_tparam(w, tp) else ta
        elif tp.name == ktype:
            continue
        elif tp.default is not None:
            tmap[tp.name] = tp.default
        else:
            raise _Fail(f"template parameter '{tp.name}' is deduced")
    deduced = {tp.name for tp in w.tparams if tp.name not in tmap}

    # parameters -> substitutions / bindings
    subst: dict[str, str] = {kp.name: kexpr}
    bindings: list[tuple[str, str, str]] = []     # (type, name, init)
    call_texts = args + call.targs + [kexpr]
    call_idents = set().union(*(_idents(t) for t in call_texts)) if call_texts else set()
    body_idents = {wf.t(p) for p in range(lb + 1, rb) if wf.is_ident(p)}
    own_names = {p.name for p in w.params} | {t.name for t in w.tparams}
    for i in nonpack:
        if i == w.kparam:
            continue
        p = w.params[i]
        if i < len(call.args):
            a, b = call.args[i]
            init, simple = args[i], _is_simple(f, a, b)
        elif p.default is not None:
            init, simple = _subst_text(p.default, tmap), False
        else:
            raise _Fail(f"missing argument for '{p.name}'")
        ty = _subst_text(p.type_text, tmap)
        if _idents(ty) & deduced:
            raise _Fail(f"type of '{p.name}' depends on a deduced template parameter")
        if simple and p.name not in modified and init not in declared:
            subst[p.name] = init
            continue
        name = p.name
        if name in call_idents:
            while name in call_idents or name in body_idents:
                name += "_"
            subst[p.name] = name
        bindings.append((ty.strip(), name, init))
    pack_elems: list[str] = args[len(w.params) - 1:] if pack_i is not None else []
    if pack_i is not None:
        if pack_i == w.kparam:
            raise _Fail("kernel parameter is a pack")
    # Body declarations are private to the copy: rename those that would hide
    # a caller name used in substituted text (kernel expression, pack
    # elements, template arguments) or reuse a template parameter of the
    # calling function, which C++ forbids.
    caller_names = set(outer).union(*(_idents(t) for t in [kexpr] + pack_elems + list(tmap.values())))
    renamed: dict[str, str] = {}
    taken = body_idents | caller_names | set(subst.values())
    for n in sorted((_all_declared(w) - own_names) & caller_names):
        new = n + "_"
        while new in taken:
            new += "_"
        taken.add(new)
        renamed[n] = new
    if macro_params is not None:
        own = body_idents - set(subst) - set(tmap) - {p.name for p in w.params}
        if own & macro_params:
            raise _Fail("wrapper body uses a name that is a parameter of the enclosing macro")

    # body text, tokenized on its own
    text = wf.text[wf.tok(lb).end:wf.tok(rb).start]
    toks = [t for t in tokenize(text) if t.kind is not K.EOF]
    keep = _resolve_pp(toks, off)
    if keep is None:
        raise _Fail("unsupported #elif in the wrapper body")
    toks = [t for t, k in zip(toks, keep) if k]
    if macro_params is not None:
        if any(t.kind is K.PP_BEGIN for t in toks):
            raise _Fail("wrapper body has preprocessor directives and the call is inside a macro")
        toks = [t for t in toks if t.kind is not K.COMMENT]
    sig = [i for i, t in enumerate(toks) if not t.trivia and not t.in_pp]
    rep: dict[int, str] = {}          # token index -> replacement text ('' deletes)
    pack_name = w.params[pack_i].name if pack_i is not None else None
    returns = _returns(toks, sig)
    if returns is None:
        raise _Fail("'return' inside a loop or switch")
    for r in returns:
        rep[r] = "break"
    st = lambda k: toks[sig[k]].text if 0 <= k < len(sig) else ""  # noqa: E731
    k = 0
    while k < len(sig):
        t = toks[sig[k]]
        if t.kind is not K.IDENT:
            k += 1
            continue
        prev = st(k - 1)
        if pack_name is not None and (t.text in (pack_name, "std", "forward") or t.text in pack_types):
            span = _pack_expansion(st, k, pack_name, pack_types)
            if span is None:
                if t.text in ("std", "forward"):
                    k += 1
                    continue
                raise _Fail(f"unsupported use of parameter pack '{t.text}'")
            a, b, kind = span
            joined = str(len(pack_elems)) if kind == "sizeof" else ", ".join(pack_elems)
            rep[sig[a]] = joined
            for x in range(a + 1, b):
                rep[sig[x]] = ""
            for x in range(sig[a] + 1, sig[b - 1] + 1):
                if toks[x].trivia:
                    rep[x] = ""
            if not joined and st(a - 1) == ",":
                rep[sig[a - 1]] = ""
            k = b
            continue
        if prev in (".", "->", "::"):
            k += 1
            continue
        if t.text in subst:
            rep[sig[k]] = subst[t.text]
        elif t.text in tmap:
            rep[sig[k]] = tmap[t.text]
        elif t.text in renamed:
            rep[sig[k]] = renamed[t.text]
        elif t.text in deduced:
            raise _Fail(f"template parameter '{t.text}' is used in the body")
        k += 1
    body = "".join(rep.get(i, t.text) for i, t in enumerate(toks))

    # assemble
    inner = indent + "    "
    lines = [f"// cu2sycl: inlined launch wrapper '{w.fn.name}'"] if macro_params is None else []
    for ty, name, init in bindings:
        lines.append(f"{ty} {name}{init};" if init.startswith("{") else f"{ty} {name} = {init};")
    body_lines = _reindent(body, inner if not returns else inner + "    ")
    if returns:
        lines.append("do {")
        lines += body_lines
        lines.append("} while (0);")
    else:
        lines += body_lines
    out = ["{"]
    for ln in lines:
        if ln.startswith(inner) or ln.lstrip().startswith("#") or not ln.strip():
            out.append(ln)
        else:
            out.append(inner + ln)
    out.append(indent + "}")
    return "\n".join(out)


def _all_declared(w: Wrapper) -> set[str]:
    """Every name the wrapper body declares, including lambda parameters and
    loop variables (unlike _body_info, which skips parenthesised ones)."""
    f = w.fn.file
    lb, rb = w.fn.body
    out: set[str] = set()
    for p in range(lb + 1, rb):
        s = f.t(p)
        if not f.is_ident(p) or s in TYPE_KEYWORDS or f.t(p - 1) in (".", "->", "::"):
            continue
        prev = f.t(p - 1)
        if f.t(p + 1) in ("=", ";", ",", "(", "{", "[", ":", ")") and (
                (f.is_ident(p - 1) and prev not in NOT_DECL_PREV) or prev in ("*", "&", "&&")):
            out.add(s)
    return out


def _is_value_tparam(w: Wrapper, tp: TParam) -> bool:
    return any(t.name == tp.name and t.kind == "value" for t in w.fn.tparams)


def _subst_text(text: str, mapping: dict[str, str]) -> str:
    if not mapping:
        return text
    toks = [t for t in tokenize(text) if t.kind is not K.EOF]
    out = []
    prev = ""
    for t in toks:
        if t.kind is K.IDENT and t.text in mapping and prev not in (".", "->", "::"):
            out.append(mapping[t.text])
        else:
            out.append(t.text)
        if not t.trivia:
            prev = t.text
    return "".join(out)


def _pack_expansion(st, k: int, pack: str, pack_types: set[str]):
    """Recognise 'std::forward<T>(pack)...', 'forward<T>(pack)...', 'pack...'
    and 'sizeof...(pack)' starting at sig k -> (a, b, kind) sig span."""
    a = k
    if st(k) == "std" and st(k + 1) == "::":
        k += 2
    if st(k) == "forward" and st(k + 1) == "<" and st(k + 2) in pack_types and st(k + 3) == ">" \
            and st(k + 4) == "(" and st(k + 5) == pack and st(k + 6) == ")" and st(k + 7) == "...":
        return a, k + 8, "list"
    if st(a) == pack and st(a + 1) == "...":
        return a, a + 2, "list"
    return None


def _returns(toks: list[Token], sig: list[int]) -> list[int] | None:
    """Token indices of the body's own 'return' keywords (not those of nested
    lambdas).  None if one returns a value or sits inside a loop/switch."""
    kinds: list[str] = []
    out: list[int] = []
    st = lambda k: toks[sig[k]].text if 0 <= k < len(sig) else ""  # noqa: E731
    parens: list[int] = []
    open_of: dict[int, int] = {}
    for k in range(len(sig)):
        s = st(k)
        if s == "(":
            parens.append(k)
        elif s == ")" and parens:
            open_of[k] = parens.pop()
    for k in range(len(sig)):
        s = st(k)
        if s == "{":
            prev = st(k - 1)
            kind = "block"
            if prev == "]" or prev == "mutable":
                kind = "lambda"
            elif prev == ")" and k - 1 in open_of:
                head = st(open_of[k - 1] - 1)
                if head == "]":
                    kind = "lambda"
                elif head in ("for", "while", "switch"):
                    kind = "loop"
            elif prev == "do":
                kind = "loop"
            elif s == "{" and st(k - 2) == "->":
                kind = "lambda"
            kinds.append(kind)
        elif s == "}":
            if kinds:
                kinds.pop()
        elif s == "return" and "lambda" not in kinds:
            if st(k + 1) != ";" or "loop" in kinds:
                return None
            prev = st(k - 1)
            if prev == ")" and k - 1 in open_of and st(open_of[k - 1] - 1) in ("for", "while", "switch"):
                return None
            out.append(sig[k])
    return out


def _reindent(body: str, inner: str) -> list[str]:
    lines = body.split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    code = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    base = min((len(ln) - len(ln.lstrip()) for ln in code), default=0)
    out = []
    for ln in lines:
        ln = ln.rstrip()
        if not ln.strip():
            out.append("")
        elif ln.lstrip().startswith("#"):
            out.append(ln)
        else:
            cut = len(ln) - len(ln.lstrip())
            out.append(inner + ln[min(cut, base):])
    return out


# ---------------------------------------------------------------------------
# driver


def _resolve_kernel(idx: _Index, f: SourceFile, unit: Unit, call: Call, w: Wrapper, in_macro: bool):
    """-> (kernel selection tree, local variable declaration | None)"""
    a, b = call.args[w.kparam]
    ke = idx.kernel_expr(f, a, b)
    if ke is not None:
        return ke, None
    if in_macro or b - a != 1 or not f.is_ident(a):
        return None, None
    name = f.t(a)
    fn = _enclosing_fn(unit, call.start)
    if fn is None:
        return None, None
    lb, rb = fn.body
    decl = None
    bare = None
    for x in range(lb + 1, call.start):
        if f.t(x) != name or f.t(x - 1) in (".", "->", "::"):
            continue
        prev = f.t(x - 1)
        is_decl = (f.is_ident(x - 1) and prev not in NOT_DECL_PREV) or prev in ("*", ">", "&")
        if is_decl and f.t(x + 1) == "=":
            blk = _enclosing_block(f, x, lb, rb)
            if blk[0] < call.start < blk[1]:
                decl = x
        elif is_decl and f.t(x + 1) in (";", ","):
            decl = None
            blk = _enclosing_block(f, x, lb, rb)
            bare = x if f.t(x + 1) == ";" and blk[0] < call.start < blk[1] else None
    if decl is None and bare is not None:
        return _resolve_assigned(idx, f, fn, name, bare, call)
    if decl is None:
        return None, None
    blk = _enclosing_block(f, decl, lb, rb)
    stmt = _stmt_bounds(f, decl, blk[0], blk[1])
    if stmt is None:
        return None, None
    for x in range(blk[0] + 1, blk[1]):
        if x != decl and f.t(x) == name and f.t(x - 1) not in (".", "->", "::") and (
                f.t(x + 1) in ASSIGN_OPS or f.t(x - 1) == "&"):
            return None, None
    chain = _ternary_chain(idx, f, decl + 2, stmt[1])
    if chain is None:
        return None, None
    return chain, (name, decl, blk, stmt)


def _resolve_assigned(idx: _Index, f: SourceFile, fn: Function, name: str, bare: int, call: Call):
    """'T v; ... if (..) { constexpr bool c = ..; v = k<.., c>; } else { .. v = k2; } ... W(v, ..);'

    Each assignment becomes 'v_sel = i;' and the call is inlined once per
    assignment under 'if (v_sel == i)'.  Names declared constexpr in the
    assignment's own blocks are replaced by their initialisers, and enclosing
    'if constexpr' conditions are repeated at the call so kernels the original
    never instantiated stay uninstantiated.
    -> (('sel', var, [(guard | None, kernel expr)]), ('edits', [...]))"""
    lb, rb = fn.body
    dblk = _enclosing_block(f, bare, lb, rb)
    dstmt = _stmt_bounds(f, bare, dblk[0], dblk[1])
    if dstmt is None:
        return None, None
    idents = {f.t(p) for p in range(lb + 1, rb) if f.is_ident(p)}
    sel = name + "_sel"
    while sel in idents:
        sel += "_"
    branches: list[tuple[str | None, str]] = []
    edits: list[tuple[int, int, str]] = []
    for x in range(bare + 1, dblk[1]):
        if f.t(x) != name or f.t(x - 1) in (".", "->", "::"):
            continue
        if x >= call.start:
            if call.end < x and (f.t(x + 1) in ASSIGN_OPS or f.t(x - 1) == "&"):
                return None, None  # reassigned after the call
            continue
        if f.t(x + 1) not in ASSIGN_OPS and f.t(x - 1) != "&":
            continue                     # a read (e.g. a no-op cudaFuncSetAttribute)
        if f.t(x + 1) != "=" or f.t(x - 1) not in (";", "{", "}", ")", ":", "else"):
            return None, None
        end = x + 2
        while end < rb and f.t(end) != ";":
            if f.t(end) in ("(", "[", "{") and end in f.match:
                end = f.match[end]
            end += 1
        if idx.kernel_expr(f, x + 2, end) is None:
            return None, None
        consts, guards = _branch_context(f, x, lb, rb, call.start)
        if consts is None:
            return None, None
        ke = _resolve_names(_render(f, x + 2, end), consts)
        gs = [_resolve_names(g, consts) for g in guards]
        guard = " && ".join(f"({g})" for g in gs) if gs else None
        edits.append((f.tok(x).start, f.tok(end).end, f"{sel} = {len(branches)};"))
        branches.append((guard, ke))
    if not branches:
        return None, None
    # 'T v;' -> 'T v{}; int v_sel = -1;' (v itself is only read by no-op calls)
    a = f.tok(bare).end
    edits.append((a, f.tok(dstmt[1]).end, f"{{}}; int {sel} = -1;"))
    return ("sel", sel, branches), ("edits", edits)


def _branch_context(f: SourceFile, x: int, lb: int, rb: int, call_p: int):
    """constexpr names declared in the blocks around x that do not also hold
    the call, and the 'if constexpr' conditions selecting those blocks."""
    consts: dict[str, str] = {}
    guards: list[str] = []
    blk = _enclosing_block(f, x, lb, rb)
    while blk[0] > lb and not (blk[0] < call_p < blk[1]):
        p = blk[0] + 1
        while p < min(x, blk[1]):
            if f.t(p) in ("(", "[", "{") and p in f.match and f.t(p) != "(":
                p = f.match[p] + 1
                continue
            if f.t(p) == "constexpr" and f.t(p - 1) != "if":
                q = p
                while q < blk[1] and f.t(q) not in ("=", ";", "{"):
                    q += 1
                if f.t(q) == "=" and f.is_ident(q - 1):
                    e = q + 1
                    while e < blk[1] and f.t(e) != ";":
                        if f.t(e) in ("(", "[", "{") and e in f.match:
                            e = f.match[e]
                        e += 1
                    consts.setdefault(f.t(q - 1), _render(f, q + 1, e))
                    p = e
            p += 1
        o = blk[0]
        if f.t(o - 1) == ")" and o - 1 in f.match and f.t(f.match[o - 1] - 1) == "constexpr" \
                and f.t(f.match[o - 1] - 2) == "if":
            guards.append(_render(f, f.match[o - 1] + 1, o - 1))
        elif f.t(o - 1) == "else" and f.t(o - 2) == "}" and o - 2 in f.match:
            t0 = f.match[o - 2]
            if f.t(t0 - 1) == ")" and t0 - 1 in f.match and f.t(f.match[t0 - 1] - 1) == "constexpr" \
                    and f.t(f.match[t0 - 1] - 2) == "if":
                guards.append("!(" + _render(f, f.match[t0 - 1] + 1, t0 - 1) + ")")
        blk = _enclosing_block(f, blk[0], lb, rb)
    return consts, guards


def _resolve_names(text: str, consts: dict[str, str]) -> str:
    for _ in range(4):
        new = _subst_text(text, {k: f"({v})" if not re.fullmatch(r"[\w:]+", v) else v
                                 for k, v in consts.items()})
        if new == text:
            break
        text = new
    return text


def _ternary_chain(idx: _Index, f: SourceFile, a: int, b: int):
    """Kernel selection 'c ? k1 : (d ? k2 : k3)' -> tree: a kernel expression
    (str) or (condition, then_tree, else_tree)."""
    while f.t(a) == "(" and f.match.get(a) == b - 1:
        a, b = a + 1, b - 1
    q = _top_level_find(f, a, b, "?", idx.tnames)
    if q is None:
        return idx.kernel_expr(f, a, b)
    depth = 0
    p = q + 1
    colon = None
    while p < b:
        s = f.t(p)
        if s in ("(", "[", "{") and p in f.match:
            p = f.match[p] + 1
            continue
        if s == "<" and f.is_ident(p - 1) and f.t(p - 1) in idx.tnames:
            p = f.skip_angles(p)
            continue
        if s == "?":
            depth += 1
        elif s == ":":
            if depth == 0:
                colon = p
                break
            depth -= 1
        p += 1
    if colon is None:
        return None
    then = _ternary_chain(idx, f, q + 1, colon)
    other = _ternary_chain(idx, f, colon + 1, b)
    if then is None or other is None:
        return None
    return (_render(f, a, q), then, other)


def _enclosing_fn(unit: Unit, p: int) -> Function | None:
    best = None
    for fn in unit.functions:
        if fn.body and fn.body[0] < p < fn.body[1]:
            if best is None or fn.body[0] > best.body[0]:
                best = fn
    return best


_LINE = r"(?:[^\n\\]|\\(?!\r?\n))*"
_DEFINE_FULL = re.compile(rf"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)(\([^)]*\))?({_LINE}(?:\\\r?\n{_LINE})*)", re.M)


def _rewrite_file(idx: _Index, path: str, off: set[str], diags: Diagnostics, stats: _Stats) -> str | None:
    f = idx.files[path]
    unit = idx.units[path]
    names = set(idx.wrappers)
    if not any(n in f.text for n in names):
        return None
    edits: list[tuple[int, int, str]] = []
    decl_uses: dict[tuple, list] = {}
    # 1. ordinary code
    for call, w in idx.calls_in(f, 0, len(f.sig)):
        r = _inline_one(idx, f, unit, call, w, off, None, diags, decl_uses)
        if r is not None:
            edits.append((f.tok(call.start).start, f.tok(call.end).end, r))
            stats.inlined[w.fn.name] = stats.inlined.get(w.fn.name, 0) + 1
    edits += sorted(decl_uses.pop("edits", ()))
    # local kernel variables that are no longer used
    for (name, decl, blk, stmt), n_inlined in decl_uses.items():
        uses = sum(1 for x in range(blk[0] + 1, blk[1])
                   if f.t(x) == name and f.t(x - 1) not in (".", "->", "::")) - 1
        if uses == n_inlined[0] and n_inlined[1] == n_inlined[0]:
            a, b = f.tok(stmt[0]).start, f.tok(stmt[1]).end
            edits.append((a, b, f"/* cu2sycl: '{name}' resolved at its launch */"))
    # 2. macro bodies
    for m in _DEFINE_FULL.finditer(f.text):
        body = m.group(3)
        if not any(n in body for n in names):
            continue
        params = set()
        if m.group(2):
            params = {x.rstrip(".").strip() for x in macro_params(m.group(2))}
            params.add("__VA_ARGS__")
        off0 = m.start(3)
        flat = re.sub(r"\\(\r?\n)", lambda mm: " " + mm.group(1), body)
        mf = SourceFile(f.path, flat)
        for call, w in idx.calls_in(mf, 0, len(mf.sig)):
            r = _inline_one(idx, mf, None, call, w, off, params, diags, None)
            if r is not None:
                r = r.replace("\n", " \\\n")
                edits.append((off0 + mf.tok(call.start).start, off0 + mf.tok(call.end).end, r))
                stats.inlined[w.fn.name] = stats.inlined.get(w.fn.name, 0) + 1
    if not edits:
        return None
    edits.sort()
    text = f.text
    out, pos = [], 0
    for a, b, r in edits:
        if a < pos:
            continue
        out.append(text[pos:a])
        out.append(r)
        pos = b
    out.append(text[pos:])
    return "".join(out)


def _inline_one(idx, f, unit, call, w, off, macro_params, diags, decl_uses):
    if w.kparam >= len(call.args):
        return None
    chain, decl = _resolve_kernel(idx, f, unit, call, w, macro_params is not None)
    if chain is None:
        a, b = call.args[w.kparam]
        # inside another wrapper the kernel is its parameter: that wrapper's
        # own call sites get inlined instead
        if not (b - a == 1 and _enclosing_fn_param(idx, unit, call.start, f.t(a))):
            diags.warn(f, call.start if macro_params is None else -1, "LAUNCH-WRAPPER",
                       f"call of launch wrapper '{w.fn.name}' not inlined: kernel "
                       f"'{f.text_of(a, b).strip()}' is not a known __global__ function")
        return None
    indent = f.line_indent(call.start) if macro_params is None else "    "
    fn = _enclosing_fn(unit, call.start) if unit is not None else None
    outer = frozenset(tp.name for tp in fn.tparams) if fn is not None else frozenset()
    try:
        r = _render_tree(chain, lambda ke, ind: instantiate(idx, w, f, call, ke, ind, off, macro_params, outer),
                         indent)
    except _Fail as e:
        if macro_params is None:
            diags.warn(f, call.start, "LAUNCH-WRAPPER", f"call of launch wrapper '{w.fn.name}' not inlined: {e}")
        return None
    if decl is not None and decl[0] == "edits":
        if decl_uses is not None:
            decl_uses.setdefault("edits", set()).update(decl[1])
    elif decl is not None and decl_uses is not None:
        ent = decl_uses.setdefault(decl, [0, 0])
        ent[0] += 1
        ent[1] += 1
    return r


def _render_tree(tree, inst, indent: str) -> str:
    if isinstance(tree, str):
        return inst(tree, indent)
    if tree[0] == "sel":
        _, var, branches = tree
        parts = []
        for i, (guard, ke) in enumerate(branches):
            if guard is None:
                body = inst(ke, indent)
            else:
                ind = indent + "    "
                body = "{\n" + ind + f"if constexpr ({guard}) " + inst(ke, ind) + "\n" + indent + "}"
            parts.append(f"if ({var} == {i}) {body}")
        return " else ".join(parts)
    cond, then, other = tree
    if isinstance(then, str):
        t = inst(then, indent)
    else:
        t = "{\n" + indent + "    " + _render_tree(then, inst, indent + "    ") + "\n" + indent + "}"
    return f"if ({cond}) {t} else {_render_tree(other, inst, indent)}"


def _enclosing_fn_param(idx: _Index, unit, p: int, name: str) -> bool:
    if unit is None:
        return False
    fn = _enclosing_fn(unit, p)
    w = idx.wrappers.get(fn.name) if fn is not None else None
    return w is not None and w.fn is fn and w.params[w.kparam].name == name


def _stub_unused(sources: dict[str, str], idx: _Index, diags: Diagnostics) -> dict[str, str]:
    """Stub the bodies of wrapper templates that nothing references any more
    (references from the bodies of other stubbed wrappers do not count)."""
    refs: dict[str, list[tuple[str, int]]] = {}
    for name, w in idx.wrappers.items():
        lst = refs.setdefault(name, [])
        for path, f in idx.files.items():
            if name not in f.text:
                continue
            for t in f.toks:
                if t.kind is K.IDENT and t.text == name:
                    if f is w.fn.file and f.tok(w.fn.decl_start).start <= t.start <= f.tok(w.fn.rparen).end:
                        continue
                    if _is_prototype(idx.units[path], f, t.start, name):
                        continue
                    lst.append((path, t.start))

    def inside(path: str, pos: int, w: Wrapper) -> bool:
        f = w.fn.file
        return str(f.path) == path and f.tok(w.fn.body[0]).start <= pos <= f.tok(w.fn.body[1]).end

    stubbed: set[str] = set()
    changed = True
    while changed:
        changed = False
        for name, w in idx.wrappers.items():
            if name in stubbed or not w.fn.is_template:
                continue
            live = [r for r in refs[name]
                    if not any(inside(r[0], r[1], idx.wrappers[s]) for s in stubbed)
                    and not inside(r[0], r[1], w)]
            if not live:
                stubbed.add(name)
                changed = True
    out = dict(sources)
    for name in sorted(stubbed, key=lambda n: -idx.wrappers[n].fn.file.tok(idx.wrappers[n].fn.body[0]).start):
        w = idx.wrappers[name]
        f = w.fn.file
        lb, rb = w.fn.body
        tps = [tp for tp in w.tparams if not tp.pack and any(
            t.name == tp.name and t.kind == "type" for t in w.fn.tparams)]
        ind = f.line_indent(lb) + "    "
        body = f"\n{ind}// cu2sycl: launch wrapper inlined at its call sites (a SYCL launch needs the kernel)\n"
        if tps:
            body += (f"{ind}static_assert(sizeof({tps[0].name}) == 0, "
                     f"\"cu2sycl: call of launch wrapper '{name}' was not inlined\");\n")
        body += f.line_indent(lb)
        path = str(f.path)
        text = out[path]
        a, b = f.tok(lb).end, f.tok(rb).start
        out[path] = text[:a] + body + text[b:]
        diags.note(f, w.fn.name_p, "LAUNCH-WRAPPER",
                   f"launch wrapper '{name}' was inlined at all its call sites; its body is stubbed")
    return out


def _is_prototype(unit: Unit, f: SourceFile, start: int, name: str) -> bool:
    for fn in unit.functions:
        if fn.name == name and fn.body is None and f.tok(fn.decl_start).start <= start <= f.tok(fn.rparen).end:
            return True
    return False


_KERNEL_RE = re.compile(r"\b__global__\b(?:[^;{}()]|\((?:[^()]|\([^()]*\))*\))*?\b(?!__launch_bounds__|__attribute__|__maxnreg__|__cluster_dims__|alignas)([A-Za-z_]\w*)\s*\(")
_TEMPLATE_RE = re.compile(r"\btemplate\s*<[^;{}]*?>\s*(?:[^;{}()<>]|<[^;{}()]*>)*?\b([A-Za-z_]\w*)\s*\(")


_LAUNCH_CALLEE = re.compile(r"\b([A-Za-z_]\w*)\s*<<<")
_TEMPLATE_KW = re.compile(r"\btemplate\s*<")
_IDENT_END = re.compile(r"([A-Za-z_]\w*)\s*$")


def _template_names(t: str) -> set[str]:
    """Names of function templates: after 'template <...>' (brackets matched,
    parentheses in default arguments skipped), the identifier before the first
    '(' outside angle brackets, if no ';', '{' or '}' comes first.  A linear
    scan: a backtracking regex for this took minutes on large header-only
    template libraries."""
    out: set[str] = set()
    n = len(t)
    for m in _TEMPLATE_KW.finditer(t):
        j, angle, paren = m.end(), 1, 0
        while j < n and angle:
            c = t[j]
            if c in ";{}":
                break
            if c == "(":
                paren += 1
            elif c == ")":
                paren = max(0, paren - 1)
            elif paren == 0:
                if c == "<":
                    angle += 1
                elif c == ">":
                    angle -= 1
            j += 1
        if angle:
            continue
        k, angle = j, 0
        while k < n:
            c = t[k]
            if c in ";{}":
                break
            if c == "<":
                angle += 1
            elif c == ">":
                angle = max(0, angle - 1)
            elif c == "(" and angle == 0:
                mm = _IDENT_END.search(t, max(j, k - 200), k)
                if mm:
                    out.add(mm.group(1))
                break
            k += 1
    return out


def _scan_names(sources: dict[str, str]) -> tuple[set[str], set[str]]:
    """Kernel and function-template names of the whole project (cheap regex
    scan, so only files that can matter need to be parsed)."""
    kernels: set[str] = set()
    templates: set[str] = set()
    for t in sources.values():
        if "__global__" in t:
            kernels.update(m.group(1) for m in _KERNEL_RE.finditer(t))
        if "template" in t:
            templates |= _template_names(t)
    kernels -= TYPE_KEYWORDS | {"__launch_bounds__", "__attribute__"}
    return kernels, templates


def _index(sources: dict[str, str], cache: dict, paths: set[str], names) -> _Index:
    """Index over `paths`, widened to every file that mentions a wrapper."""
    while True:
        files, units = {}, {}
        for path in paths:
            text = sources[path]
            c = cache.get(path)
            if c is None or c[0] is not text:
                f = SourceFile(path, text)
                c = (text, f, parse(f))
                cache[path] = c
            files[path], units[path] = c[1], c[2]
        idx = _Index(files, units, *names)
        more = {p for p, t in sources.items() if p not in paths and any(n in t for n in idx.wrappers)}
        if not more:
            return idx
        paths |= more


def inline_launch_wrappers(sources: dict[str, str], diags: Diagnostics) -> dict[str, str]:
    if not any("<<<" in t for t in sources.values()):
        return sources
    off = off_macros(sources)
    names = _scan_names(sources)
    # only files launching something that is not a kernel name can define a
    # wrapper; files that mention a wrapper are added by _index
    paths = {p for p, t in sources.items() if "<<<" in t and any(
        m.group(1) not in names[0] for m in _LAUNCH_CALLEE.finditer(t))}
    cache: dict = {}
    stats = _Stats()
    round_diags = Diagnostics()
    for _ in range(MAX_ROUNDS):
        idx = _index(sources, cache, paths, names)
        if not idx.wrappers:
            return sources
        round_diags = Diagnostics()
        new = dict(sources)
        for path in idx.files:
            r = _rewrite_file(idx, path, off, round_diags, stats)
            if r is not None and r != sources[path]:
                new[path] = r
        if new == sources:
            break
        sources = new
    diags.items.extend(round_diags.items)    # warnings about the calls left as they are
    idx = _index(sources, cache, paths, names)
    for name, n in stats.inlined.items():
        w = idx.wrappers.get(name)
        if w is not None:
            diags.note(w.fn.file, w.fn.name_p, "LAUNCH-WRAPPER", f"launch wrapper '{name}' inlined at {n} call site(s)")
    return _stub_unused(sources, idx, diags)
