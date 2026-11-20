"""Device function pointers.

CUDA code often selects device functions at compile time through function
pointers: a non-type template parameter (``template <dequantize_t dq>``), or a
``constexpr`` table/getter (``constexpr vec_dot_t f = get_vec_dot<type>();``).
In SYCL such pointed-to functions may need implicit parameters (the nd_item,
hoisted local memory, device symbols) that calls through the pointer do not
pass, and SYCL device code may only call through a pointer that is a constant
expression (DPC++ resolves those to direct calls).

This pass treats every function-pointer *type* used in device code as a node
of the device call graph (``fnptr:<name>``):

* each device function whose address is taken and whose signature matches the
  type is linked to the node in both directions, so all pointees of a type and
  the type itself end up with the same implicit parameters;
* a device function calling through a variable of that type calls the node,
  so it gets those implicit parameters too and passes them at the call;
* the declarator's parameter list (``typedef R (*T)(...)``) is extended with
  the implicit parameters by the translator.

Calls through pointers that are not compile-time constants (function
parameters, non-constexpr variables, ``__device__`` pointer variables) cannot
work in SYCL device code; they are reported as FNPTR-RUNTIME.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from .parse import TYPE_KEYWORDS, Function
from .source import SourceFile

CV = {"const", "volatile", "__restrict__", "__restrict", "restrict", "struct", "class", "typename", "enum"}
SPECS = {"static", "inline", "__device__", "__host__", "__forceinline__", "__inline__", "__noinline__",
         "constexpr", "extern", "virtual", "explicit", "friend", "__global__"} | CV
VALUE_END = {",", ")", ";", ">", ">>", "}", ":", "?"}


@dataclass(eq=False)
class FnPtrType:
    node: str
    name: str                  # typedef name, or the variable name of an anonymous declarator
    file: SourceFile
    lparen: int                # parameter list of the pointed-to function type
    rparen: int
    ret: str
    params: list[str]
    is_alias: bool             # typedef / using (else: anonymous declarator of variable `name`)
    kind: str = "const"        # for anonymous declarators: 'const' | 'runtime' | 'member'
    pointees: set[str] = field(default_factory=set)
    kernel: bool = False


@dataclass
class CallThrough:
    node: str
    rparen: int                # ')' of the call's argument list
    empty: bool                # no explicit arguments


# ---------------------------------------------------------------------------
# signatures
# ---------------------------------------------------------------------------
def _norm_param(f: SourceFile, a: int, b: int) -> str:
    toks = [f.t(x) for x in range(a, b)]
    if "=" in toks:
        toks = toks[: toks.index("=")]
    # drop the parameter name: a trailing identifier preceded by a real type token
    if toks and f.is_ident(a + len(toks) - 1) and toks[-1] not in TYPE_KEYWORDS and \
            any(t not in CV for t in toks[:-1]):
        toks = toks[:-1]
    return _canon(t for t in toks if t not in CV)


# fixed-width aliases that name the same type as a builtin on every CUDA target
SAME_TYPE = {"int32_t": "int", "uint32_t": "unsigned int", "int16_t": "short", "uint16_t": "unsigned short",
             "int8_t": "signed char", "uint8_t": "unsigned char", "signed": "int", "unsigned": "unsigned int"}


def _canon(toks) -> str:
    out = " ".join(SAME_TYPE.get(t, t) for t in toks)
    return out.replace("unsigned int int", "unsigned int").replace("unsigned int char", "unsigned char") \
              .replace("unsigned int short", "unsigned short").replace("int char", "signed char")


def _norm_ret(toks: list[str]) -> str:
    return _canon(t for t in toks if t not in SPECS)


def _fn_sig(fn: Function) -> tuple[str, list[str]]:
    """Normalized (return type, parameter types); template parameters of the
    function are spelled '?' (they match any type)."""
    f = fn.file
    tps = {tp.name for tp in fn.tparams}
    ret = _norm_ret([f.t(x) for x in range(fn.spec_start, fn.name_p)
                     if f.t(x) not in fn.qual_names and f.t(x) != "::"])
    ps = [_norm_param(f, a, b) for a, b in fn.param_ranges()]
    if tps:
        sub = lambda s: " ".join("?" if w in tps else w for w in s.split(" "))  # noqa: E731
        ret, ps = sub(ret), [sub(p) for p in ps]
    return ret, ps


def _same(pattern: str, text: str) -> bool:
    if "?" not in pattern:
        return pattern == text
    rx = r"\s*".join(r"\S+(?: \S+)*?" if w == "?" else re.escape(w) for w in pattern.split(" "))
    return re.fullmatch(rx, text) is not None


def _param_list(f: SourceFile, lp: int, rp: int) -> list[str]:
    parts = f.split_commas(lp + 1, rp)
    if len(parts) == 1 and (parts[0][0] == parts[0][1] or f.compact(*parts[0]) == "void"):
        return []
    return [_norm_param(f, a, b) for a, b in parts]


# ---------------------------------------------------------------------------
# scopes
# ---------------------------------------------------------------------------
def _context(f: SourceFile, p: int) -> tuple[str, int]:
    """Where the declaration containing token p sits: ('template', '<' index),
    ('paren', '(' index) or ('stmt', index of the token starting it)."""
    q = p - 1
    while q >= 0:
        s = f.t(q)
        if s in (")", "]", "}") and q in f.match and s != "}":
            q = f.match[q] - 1
            continue
        if s in (";", "{", "}"):
            return "stmt", q + 1
        if s == "(" or s == "[":
            return "paren", q
        if s == "<" and f.t(q - 1) == "template":
            return "template", q
        q -= 1
    return "stmt", 0


def _template_scope(f: SourceFile, lt: int) -> tuple[int, int]:
    """Token range governed by the template header whose '<' is at lt."""
    q = f.skip_angles(lt)
    n = len(f.sig)
    while q < n and f.t(q) not in (";", "{"):
        if f.t(q) in ("(", "[") and q in f.match:
            q = f.match[q]
        q += 1
    end = f.close_of(q) if f.t(q) == "{" else q
    return lt, end


def _in_body(bodies: list[tuple[int, int]], p: int) -> tuple[int, int] | None:
    for a, b in bodies:
        if a < p < b:
            return a, b
    return None


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
def link(proj) -> None:
    """Collect function-pointer types, pointees and calls through pointers;
    add the type nodes to the device call graph (called after facts)."""
    from .analysis import FnFacts

    types: list[FnPtrType] = []
    aliases: dict[str, FnPtrType] = {}
    calls: dict[tuple[SourceFile, int], CallThrough] = {}
    proj.fnptr_types = types
    proj.fnptr_calls = calls
    proj.fnptr_untyped: dict[str, tuple[SourceFile, int]] = {}

    name_pos: set[tuple[int, int]] = set()
    for fns in proj.funcs.values():
        for fn in fns:
            name_pos.add((id(fn.file), fn.name_p))

    # 1. declarators 'R (*NAME)(params)' and 'using NAME = R (*)(params)'
    for u in proj.units:
        f = u.file
        n = len(f.sig)
        for p in range(n - 4):
            if f.t(p) != "(" or f.t(p + 1) != "*":
                continue
            if f.is_ident(p + 2) and f.t(p + 3) == ")" and f.t(p + 4) == "(":
                nm, lp = f.t(p + 2), p + 4
                prev = f.t(p - 1)
                if not (f.is_ident(p - 1) and prev not in ("return", "case", "else", "do")
                        or prev in (">", "*", "&", ">>")):
                    continue          # '(*fp)(x)' is a call, not a declarator
            elif f.t(p + 2) == ")" and f.t(p + 3) == "(":
                nm, lp = None, p + 3
            else:
                continue
            rp = f.close_of(lp)
            ctx, start = _context(f, p)
            head = [f.t(x) for x in range(start, p)] if ctx == "stmt" else []
            if nm is None:                                    # 'using NAME = R (*)(...)'
                if len(head) >= 3 and head[0] == "using" and head[2] == "=":
                    nm, alias, ret = head[1], True, head[3:]
                else:
                    continue
            elif "typedef" in head:
                alias, ret = True, head[head.index("typedef") + 1:]
            else:
                alias = False
                q = p - 1
                while q >= 0 and f.t(q) not in (";", "{", "}", ",", "(", "<"):
                    q -= 1
                ret = [f.t(x) for x in range(q + 1, p)]
            t = FnPtrType("", nm, f, lp, rp, _norm_ret(ret), _param_list(f, lp, rp), alias)
            if alias:
                t.node = f"fnptr:{nm}"
                if nm in aliases:
                    # the same typedef in another header (or a copy of it): one type node,
                    # but every declarator is rewritten
                    if aliases[nm].file is f and aliases[nm].lparen == lp:
                        continue
                    t.dup = True
                else:
                    aliases[nm] = t
            else:
                t.node = f"fnptr:{nm}@{f.path.name}:{f.line_of(p)}"
                t.kind = _decl_kind(f, p, ctx, start)
            types.append(t)
    if not types:
        return

    # 2. pointees: device functions used as values
    sigs: dict[str, list[tuple[str, list[str]]]] = {}
    for name, fns in proj.funcs.items():
        sigs[name] = [_fn_sig(fn) for fn in fns if fn.is_device_code and not fn.in_class]
    for u in proj.units:
        f = u.file
        for p in range(len(f.sig)):
            s = f.t(p)
            if not sigs.get(s) or not f.is_ident(p) or (id(f), p) in name_pos or f.t(p - 2) == "sizeof":
                continue
            if f.t(p - 1) in (".", "->"):
                continue
            q = p + 1
            if f.t(q) == "<":
                q = f.skip_angles(q)
            if f.t(q) not in VALUE_END:
                continue
            if f.t(p - 1) in ("::",) and f.t(p - 2) == "~":
                continue
            explicit = f.t(p - 1) == "&" or f.t(p + 1) == "<"
            if not explicit and f.t(p - 1) not in ("(", ",", "=", "return", "?", ":", "{", "<"):
                continue
            matched = _match(types, sigs.get(s, []))
            is_kernel = s in proj.kernel_names
            for t in matched:
                if is_kernel:
                    t.kernel = True
                else:
                    t.pointees.add(s)
            if not matched and not is_kernel and explicit:
                proj.fnptr_untyped.setdefault(s, (f, p))

    # 3. names declared with a function-pointer type
    file_names: dict[int, list[tuple[str, FnPtrType, str, tuple[int, int] | None]]] = {}
    members: dict[str, FnPtrType] = {}
    getters: dict[str, FnPtrType] = {}
    bodies_of: dict[int, list[tuple[int, int]]] = {}
    for u in proj.units:
        bodies_of[id(u.file)] = sorted(fn.body for fn in u.functions if fn.body)
    for u in proj.units:
        f = u.file
        for t in types:
            if t.file is f and not t.is_alias:
                ctx, start = _context(f, t.lparen - 4)
                file_names.setdefault(id(f), []).append(
                    (t.name, t, t.kind, _scope(u, bodies_of[id(f)], t.lparen - 4, ctx, start)))
                if t.kind == "member":
                    members[t.name] = t
        for p in range(len(f.sig) - 1):
            t = aliases.get(f.t(p))
            if t is None or f.t(p - 1) in ("typedef", "using", "::"):
                continue
            q = p + 1
            while f.t(q) in ("const", "volatile", "__restrict__"):
                q += 1
            if not f.is_ident(q):
                continue
            nm = f.t(q)
            if (id(f), q) in name_pos:
                getters[nm] = t                        # function returning the pointer type
                continue
            if f.t(q + 1) not in ("=", ";", ",", ")", ">", "{", "(", "[", ">>"):
                continue
            ctx, start = _context(f, p)
            kind = _decl_kind(f, p, ctx, start)
            scope = _scope(u, bodies_of[id(f)], p, ctx, start)
            file_names.setdefault(id(f), []).append((nm, t, kind, scope))
            if kind == "member":
                members[nm] = t
            if kind == "global":
                proj.diags.error(f, q, "FNPTR-RUNTIME",
                                 f"device function pointer variable '{nm}' holds a runtime value; SYCL device "
                                 "code cannot call through it (use a template parameter, a constexpr "
                                 "table or a switch)")

    def lookup(f: SourceFile, p: int, nm: str):
        best = None
        for name, t, kind, scope in file_names.get(id(f), ()):
            if name != nm:
                continue
            if scope is None or scope[0] <= p <= scope[1]:
                if best is None or (scope is not None and (best[2] is None or scope[0] >= best[2][0])):
                    best = (t, kind, scope)
        return best

    # 'auto v = getter<...>()' / 'constexpr auto v = ...'
    for u in proj.units:
        f = u.file
        for p in range(len(f.sig) - 3):
            if f.t(p) == "auto" and f.is_ident(p + 1) and f.t(p + 2) == "=" and f.t(p + 3) in getters:
                t = getters[f.t(p + 3)]
                ctx, start = _context(f, p)
                kind = _decl_kind(f, p, ctx, start)
                file_names.setdefault(id(f), []).append((f.t(p + 1), t, kind, _in_body(bodies_of[id(f)], p)))

    # 4. calls through pointers in device code
    for name, fns in proj.funcs.items():
        for fn in fns:
            if not (fn.body and fn.is_device_code):
                continue
            f = fn.file
            ff = proj.facts.get(fn.name)
            if ff is None:
                continue
            lb, rb = fn.body
            for p in range(lb + 1, rb):
                if not f.is_ident(p):
                    continue
                nm = f.t(p)
                if f.t(p + 1) == "(":
                    lp = p + 1
                elif f.t(p - 1) == "*" and f.t(p - 2) == "(" and f.t(p + 1) == ")" and f.t(p + 2) == "(":
                    lp = p + 2                                     # '(*fp)(args)'
                else:
                    continue
                if f.t(p - 1) in (".", "->"):
                    t = members.get(nm)
                    kind = "member"
                    # a member function of that name: 'mipmap->filter(...)' calls MIPMap::filter, not
                    # another struct's function-pointer member 'filter' (a vendored GUI library's)
                    if t is None or any(d.in_class for d in proj.funcs.get(nm, [])):
                        continue
                elif f.t(p - 1) == "::":
                    continue
                else:
                    hit = lookup(f, p, nm)
                    if hit is None or hit[1] == "member" and nm in proj.device_names:
                        continue
                    t, kind, _ = hit
                if t.kernel:
                    continue
                rp = f.close_of(lp)
                calls[(f, p)] = CallThrough(t.node, rp, rp == lp + 1)
                ff.calls.add(t.node)
                if kind in ("runtime", "global"):
                    proj.diags.warn(f, p, "FNPTR-RUNTIME",
                                    f"call through function pointer '{nm}', which is not a compile-time "
                                    "constant: SYCL device code cannot call through function pointers (make it "
                                    "a template parameter or a constexpr variable)")

    # 5. graph nodes
    by_node: dict[str, list[FnPtrType]] = {}
    for t in types:
        if not t.kernel:
            by_node.setdefault(t.node, []).append(t)
    for node, ts in by_node.items():
        nf = proj.facts.get(node) or FnFacts(None)
        proj.facts[node] = nf
        for t in ts:
            for s in t.pointees:
                if s in proj.facts:
                    nf.calls.add(s)
                    proj.facts[s].calls.add(node)


def _scope(u, bodies: list[tuple[int, int]], p: int, ctx: str, start: int) -> tuple[int, int] | None:
    """Token range where a name declared at p is visible (None: whole file)."""
    body = _in_body(bodies, p)
    if body is not None:
        return body
    if ctx == "template":
        return _template_scope(u.file, start)
    if ctx == "paren":                       # function parameter: that function
        for fn in u.functions:
            if fn.lparen == start and fn.body:
                return fn.lparen, fn.body[1]
        return start, u.file.close_of(start)
    return None


def _decl_kind(f: SourceFile, p: int, ctx: str, start: int) -> str:
    if ctx == "template":
        return "const"
    if ctx == "paren":
        return "runtime"
    head = {f.t(x) for x in range(start, p)}
    if "constexpr" in head:
        return "const"
    if head & {"__device__", "__constant__", "__managed__"}:
        return "global"
    if _enclosing_class(f, start):
        return "member"                      # struct field: constant only if the object is constexpr
    return "runtime"


def _enclosing_class(f: SourceFile, p: int) -> bool:
    """Is position p directly inside a struct/class body?"""
    q = p - 1
    while q >= 0:
        s = f.t(q)
        if s == "}" and q in f.match:
            q = f.match[q] - 1
            continue
        if s in (")", "]") and q in f.match:
            q = f.match[q] - 1
            continue
        if s == "{":
            r = q - 1
            while r >= 0 and f.t(r) not in (";", "{", "}", ")"):
                if f.t(r) in ("struct", "class", "union"):
                    return True
                r -= 1
            return False
        q -= 1
    return False


def _match(types: list[FnPtrType], fsigs: list[tuple[str, list[str]]]) -> list[FnPtrType]:
    out = [t for t in types for ret, ps in fsigs
           if len(t.params) == len(ps) and _same(ret, t.ret) and all(map(_same, ps, t.params))]
    return list(dict.fromkeys(out))


def check(proj) -> None:
    """After propagation: address-taken functions with implicit parameters
    whose pointer type is unknown cannot be called through a pointer."""
    for name, (f, p) in getattr(proj, "fnptr_untyped", {}).items():
        if proj.implicit_of(name):
            proj.diags.warn(f, p, "FNPTR-UNTYPED",
                            f"address of device function '{name}' is taken but its function-pointer type is "
                            "not a known typedef/declarator; calls through it will not pass its implicit "
                            "parameters (nd_item / local memory)")
