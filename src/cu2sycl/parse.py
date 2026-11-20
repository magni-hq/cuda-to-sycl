"""Structural parser for CUDA translation units.

This is not a full C++ parser.  It recovers exactly the structure the
translator needs, robustly, from the token stream:

* scopes (namespaces, ``extern "C"`` blocks, classes)
* function definitions and prototypes with their CUDA execution-space
  qualifiers, template headers, parameter lists and bodies
* ``__constant__`` / ``__device__`` / ``__managed__`` global variables
* inside function bodies: kernel launches (``k<<<g, b, s, q>>>(args)``),
  ``__shared__`` declarations, calls, and identifier uses
"""
from __future__ import annotations

import re

from dataclasses import dataclass, field

from .lexer import K
from .source import SourceFile

CUDA_QUALS = {"__global__", "__device__", "__host__", "__forceinline__", "__noinline__",
              "__inline__", "__launch_bounds__", "__cluster_dims__", "__maxnreg__"}
NOT_A_CALLEE = {"if", "for", "while", "switch", "return", "sizeof", "alignof", "decltype",
                "__launch_bounds__", "__attribute__", "alignas", "noexcept", "throw",
                "__declspec", "static_assert", "requires", "catch", "__align__",
                "__cluster_dims__", "__maxnreg__", "defined", "typeid", "new", "delete"}
TYPE_KEYWORDS = {"void", "bool", "char", "short", "int", "long", "float", "double",
                 "signed", "unsigned", "auto", "const", "volatile", "struct", "class",
                 "union", "enum", "typename", "static", "extern", "inline", "constexpr",
                 "__restrict__", "__restrict", "restrict", "mutable", "thread_local",
                 "size_t", "wchar_t", "char16_t", "char32_t"}


@dataclass
class TemplateParam:
    name: str
    kind: str  # 'type' | 'value'


@dataclass
class Function:
    file: SourceFile
    name: str
    qualname: str
    decl_start: int          # first sig token of the declaration (incl. template)
    spec_start: int          # first token after the template header
    name_p: int              # sig index of the name token
    lparen: int
    rparen: int
    body: tuple[int, int] | None  # ('{' index, '}' index) or None for prototypes
    quals: list[int]         # sig indices of CUDA qualifier tokens (start of each)
    qual_names: set[str]
    tparams: list[TemplateParam] = field(default_factory=list)
    in_class: bool = False
    in_unnamed_ns: bool = False   # defined in 'namespace { ... }' (internal linkage)

    @property
    def is_kernel(self) -> bool:
        return "__global__" in self.qual_names

    @property
    def is_device(self) -> bool:
        return "__device__" in self.qual_names or self.is_kernel

    @property
    def is_host_device(self) -> bool:
        return "__device__" in self.qual_names and "__host__" in self.qual_names

    @property
    def is_device_code(self) -> bool:
        return self.is_kernel or "__device__" in self.qual_names

    @property
    def is_template(self) -> bool:
        return bool(self.tparams)

    def param_ranges(self) -> list[tuple[int, int]]:
        key = (self.file, self.lparen, self.rparen)
        c = self.__dict__.get("_param_ranges")
        if c is None or c[0] != key:
            c = (key, self._param_ranges())
            self.__dict__["_param_ranges"] = c
        return list(c[1])

    def _param_ranges(self) -> list[tuple[int, int]]:
        f = self.file
        parts = _split_params(f, self.lparen + 1, self.rparen)
        if len(parts) == 1 and parts[0][0] == parts[0][1]:
            return []
        if len(parts) == 1 and f.compact(*parts[0]) == "void":
            return []
        return parts

    def init_list(self) -> tuple[int, int] | None:
        """Sig range of a constructor's ': member(init), ...' list, if any."""
        if not self.body:
            return None
        f = self.file
        q = self.rparen + 1
        while q < self.body[0] and f.t(q) != ":":
            q += 1
        return (q + 1, self.body[0]) if q < self.body[0] else None

    def param_names(self) -> list[str]:
        key = (self.file, self.lparen, self.rparen)
        c = self.__dict__.get("_param_names")
        if c is None or c[0] != key:
            c = (key, self._param_names())
            self.__dict__["_param_names"] = c
        return list(c[1])

    def _param_names(self) -> list[str]:
        out = []
        f = self.file
        for a, b in self.param_ranges():
            # name: last identifier before '=' / '[' at top level
            end = b
            for p in range(a, b):
                if f.t(p) in ("=",):
                    end = p
                    break
            for p in range(end - 1, a - 1, -1):
                if f.t(p) == "]" and p in f.match:
                    continue
                if f.is_ident(p) and f.t(p) not in TYPE_KEYWORDS:
                    out.append(f.t(p))
                    break
        return out

    def loc(self) -> str:
        return f"{self.file.path.name}:{self.file.line_of(self.name_p)}"


@dataclass
class GlobalVar:
    file: SourceFile
    name: str
    space: str               # 'constant' | 'device' | 'managed'
    decl: tuple[int, int]    # sig range [a, b) excluding ';'
    type_text: str           # element/base type (CUDA qualifiers removed)
    dims: list[str]
    init: str | None
    is_extern: bool
    is_static: bool
    # variable template ('template <typename T> __constant__ T c[N];'):
    # parameters of the template header and the first token after it
    tparams: list[TemplateParam] = field(default_factory=list)
    spec_start: int | None = None
    qual: str = ""           # enclosing namespaces ('ns::')
    in_unnamed_ns: bool = False   # declared in 'namespace { ... }' (internal linkage)

    @property
    def internal(self) -> bool:
        """File-local (internal linkage): 'static' or in an unnamed namespace."""
        return self.is_static or self.in_unnamed_ns

    def loc(self) -> str:
        return f"{self.file.path.name}:{self.file.line_of(self.decl[0])}"

    @property
    def is_const_value(self) -> bool:
        """'__constant__ const T x = init;' (or '__device__ const'): a read-only
        value, not a symbol (no cudaMemcpyToSymbol can change it); SYCL device
        code may read a const, constant-initialized global directly."""
        return (self.space in ("constant", "device") and self.init is not None and not self.is_extern and not self.tparams
                and any(w in ("const", "__const__") for w in re.findall(r"\w+", self.type_text)))


@dataclass
class SharedDecl:
    owner: Function
    name: str
    type_text: str
    dims: list[str]           # [] for scalars; ['' ] for extern unsized
    dims_toks: list[tuple[int, int]]
    stmt: tuple[int, int]     # sig range including the ';'
    is_extern: bool
    is_volatile: bool
    multi: bool = False       # part of a multi-declarator statement
    # '__shared__ union [Tag] { ... } name;': the class-key token, its body's
    # braces, and whether the tag was synthesized (type_text is the tag)
    class_def: tuple[int, int, int] | None = None
    anon_tag: bool = False
    align: str | None = None  # alignas(..) / __align__(..) expression

    @property
    def key(self) -> str:
        return f"{self.owner.qualname}::{self.name}"


@dataclass
class Launch:
    file: SourceFile
    func: Function | None     # enclosing function
    callee: str
    callee_range: tuple[int, int]
    targs: list[str] | None   # explicit template args (text) or None
    cfg: list[tuple[int, int]]
    args: list[tuple[int, int]]
    stmt: tuple[int, int]     # sig range of the whole launch expression
    is_stmt: bool             # launch is a full expression statement

    def loc(self) -> str:
        return f"{self.file.path.name}:{self.file.line_of(self.stmt[0])}"


@dataclass
class Unit:
    file: SourceFile
    functions: list[Function] = field(default_factory=list)
    globals: list[GlobalVar] = field(default_factory=list)
    launches: list[Launch] = field(default_factory=list)
    shared: list[SharedDecl] = field(default_factory=list)
    plain_protos: list[tuple[str, int]] = field(default_factory=list)   # (name, spec_start)


# ---------------------------------------------------------------------------


def parse(f: SourceFile) -> Unit:
    u = Unit(f)
    _scan_scope(f, u, 0, len(f.sig), in_class=False, qual="")
    for fn in u.functions:
        if fn.body:
            _scan_body(f, u, fn)
    _scan_global_launches(f, u)
    return u


class _FileScope:
    """Stand-in 'function' for code outside any function body (e.g. a lambda
    in a namespace-scope initializer)."""
    is_device_code = False

    def __init__(self, f: SourceFile):
        self.body = (-1, len(f.sig))


def _scan_global_launches(f: SourceFile, u: Unit) -> None:
    bodies = sorted(fn.body for fn in u.functions if fn.body)
    scope = _FileScope(f)
    bi = 0
    p = 0
    while p < len(f.sig) - 1:
        while bi < len(bodies) and bodies[bi][1] < p:
            bi += 1
        if bi < len(bodies) and bodies[bi][0] <= p <= bodies[bi][1]:
            p = bodies[bi][1] + 1
            continue
        if f.t(p) == "<<" and f.t(p + 1) == "<" and f.adjacent(p, p + 1):
            ln = _launch(f, scope, p)
            if ln is not None:
                ln.func = None
                u.launches.append(ln)
                p = ln.stmt[1]
                continue
        p += 1


_UNNAMED_NS = [0]   # depth of 'namespace { ... }' scopes around the declaration being scanned


def _scan_scope(f: SourceFile, u: Unit, a: int, b: int, in_class: bool, qual: str) -> None:
    p = a
    decl_start = a
    class_span = None
    while p < b:
        s = f.t(p)
        if s == ";":
            if class_span is None or class_span[0] < decl_start:
                _decl(f, u, decl_start, p, None, in_class, qual)
            elif {"__device__", "__constant__", "__managed__"} & (
                    _names(f, decl_start, class_span[0]) | _names(f, class_span[1], p)):
                # 'struct {...} __device__ x;' – qualifiers outside the class body
                _decl(f, u, decl_start, p, None, in_class, qual)
            class_span = None
            p += 1
            decl_start = p
            continue
        if s in ("public", "private", "protected") and f.t(p + 1) == ":" and in_class:
            p += 2
            decl_start = p
            continue
        if s == "(" and p == decl_start + 1 and f.t(decl_start) in DECL_MACROS:
            # 'DEFINE_OP(min, fminf)' with no ';': the next declaration starts after it
            p = f.close_of(p) + 1
            decl_start = p
            continue
        if s in ("(", "["):
            p = f.close_of(p) + 1
            continue
        if s == "template" and f.t(p + 1) == "<":
            p = f.skip_angles(p + 1)
            continue
        if s == "{":
            close = f.close_of(p)
            head = [f.t(i) for i in range(decl_start, p)]
            if head[:1] == ["namespace"] or head[:2] == ["inline", "namespace"] or \
               (head[:1] == ["extern"] and len(head) == 2 and f.kind(decl_start + 1) is K.STRING):
                name = head[-1] if len(head) > 1 and head[-1] != "namespace" else ""
                unnamed = head[-1] == "namespace"
                _UNNAMED_NS[0] += unnamed
                try:
                    _scan_scope(f, u, p + 1, close, False, qual + (name + "::" if name else ""))
                finally:
                    _UNNAMED_NS[0] -= unnamed
                p = close + 1
                decl_start = p
                continue
            # 'struct S table[] = { ... }' is an aggregate initializer, not a class body
            kind = None if _has_init_eq(head) else _class_head(head)
            if kind and f.t(p - 1) == ")" and (p - 1) in f.match:
                # '__device__ struct pair_r compute(float x) {': an elaborated return
                # type, not a class body
                lp0 = f.match[p - 1]
                if f.is_ident(lp0 - 1) and f.t(lp0 - 1) not in ("alignas", "__align__", "__attribute__",
                                                                 "__declspec", "decltype"):
                    kind = None
            if kind:
                cname = _class_name(f, decl_start, p)
                _scan_scope(f, u, p + 1, close, True, qual + (cname + "::" if cname else ""))
                class_span = (p, close + 1)
                p = close + 1
                # declarators may follow: '} x;' — continue to ';'
                continue
            if _has_init_eq(head):
                p = close + 1
                continue
            fd = _function_declarator(f, decl_start, p)
            if fd is not None:
                _decl(f, u, decl_start, p, (p, close), in_class, qual, fd)
                p = close + 1
                # a function definition may be followed by ';' (harmless)
                decl_start = p
                continue
            p = close + 1
            continue
        if s == "}":
            p += 1
            decl_start = p
            continue
        p += 1


def _split_params(f: SourceFile, a: int, b: int) -> list[tuple[int, int]]:
    """Split a parameter list at top-level commas, treating 'Name<...>' as a
    template argument list (commas inside it do not separate parameters)."""
    out = []
    start = p = a
    seen_eq = False
    while p < b:
        t = f.t(p)
        if t in ("(", "[", "{") and p in f.match:
            p = f.match[p] + 1
            continue
        if t == "=":
            seen_eq = True                 # default argument: '<' may be a comparison
        if t == "<" and not seen_eq and p > a and (f.is_ident(p - 1) or f.t(p - 1) == "::"):
            q = f.skip_angles(p)
            if q <= b:
                p = q
                continue
        if t == ",":
            out.append((start, p))
            start = p + 1
            seen_eq = False
        p += 1
    out.append((start, b))
    return out


def _has_init_eq(head: list[str]) -> bool:
    """A top-level '=' that starts an initializer (not 'operator=')."""
    tl = _top_level(head)
    return any(t == "=" and (i == 0 or tl[i - 1] != "operator") for i, t in enumerate(tl))


def _top_level(head: list[str]) -> list[str]:
    out = []
    depth = 0
    for s in head:
        if s in ("(", "[", "{", "<"):
            depth += 1
        elif s in (")", "]", "}", ">"):
            depth -= 1
        elif s == ">>":                    # 'template <class U = std::vector<int>> struct X {'
            depth = max(0, depth - 2)
        elif depth == 0:
            out.append(s)
    return out


def _class_head(head: list[str]) -> str | None:
    tl = _top_level(head)
    if "(" in head and not any(k in tl for k in ("struct", "class", "union")):
        return None
    for k in ("struct", "class", "union", "enum"):
        if k in tl:
            # 'enum class X {', 'struct X : Base {', 'template<...> struct X {'
            return k
    return None


def _class_name(f: SourceFile, a: int, b: int) -> str:
    for p in range(a, b):
        if f.t(p) in ("struct", "class", "union", "enum"):
            q = p + 1
            while q < b and (f.t(q) in ("class", "struct", "alignas", "__align__") or f.t(q).startswith("__")):
                if f.t(q + 1) == "(":
                    q = f.close_of(q + 1) + 1
                else:
                    q += 1
            if q < b and f.is_ident(q):
                return f.t(q)
    return ""


def _template_header(f: SourceFile, a: int, b: int) -> tuple[int, list[TemplateParam]]:
    """If [a, b) starts with template<...> headers, return (first token after
    them, params of the innermost header)."""
    p = a
    params: list[TemplateParam] = []
    while p < b and f.t(p) == "template" and f.t(p + 1) == "<":
        end = f.skip_angles(p + 1)
        params = []
        for x, y in f.split_commas(p + 2, end - 1):
            toks = [f.t(i) for i in range(x, y)]
            if not toks:
                continue
            if "=" in toks:
                toks = toks[: toks.index("=")]
            kind = "type" if toks[0] in ("typename", "class") or toks[0] == "template" else "value"
            names = [t for t in toks if t and (t[0].isalpha() or t[0] == "_") and t not in TYPE_KEYWORDS]
            if names:
                params.append(TemplateParam(names[-1], kind))
        p = end
    return p, params


def _function_declarator(f: SourceFile, a: int, b: int):
    """Find the parameter list of a function declaration in sig range [a, b).
    Returns (name_p, lparen, rparen) or None."""
    start, _ = _template_header(f, a, b)
    p = start
    while p < b:
        s = f.t(p)
        if s == "(":
            close = f.close_of(p)
            prev = p - 1
            if f.t(prev) == "operator" and close == p + 1 and f.t(close + 1) == "(":
                return prev, close + 1, f.close_of(close + 1)          # operator()(...)
            if prev >= start and (f.is_ident(prev) or f.t(prev) in (">",)) and f.t(prev) not in NOT_A_CALLEE:
                name_p = prev
                if f.t(prev) == ">":
                    # templated name / operator<: walk back over <...>
                    depth = 0
                    q = prev
                    while q >= start:
                        if f.t(q) == ">":
                            depth += 1
                        elif f.t(q) == "<":
                            depth -= 1
                            if depth == 0:
                                break
                        q -= 1
                    name_p = q - 1
                    if not f.is_ident(name_p):
                        p = close + 1
                        continue
                if f.t(name_p - 1) == "operator":
                    name_p -= 1
                return name_p, p, close
            if f.t(prev) == "]" and f.t(prev - 1) == "[" and f.t(prev - 2) == "operator":
                return prev - 2, p, close                                # operator[](...)
            if f.t(prev) == "operator" or (f.kind(prev) is K.PUNCT and f.t(prev - 1) == "operator"):
                return (prev if f.t(prev) == "operator" else prev - 1), p, close
            p = close + 1
            continue
        if s in ("[", "{"):
            p = f.close_of(p) + 1
            continue
        if s == "<" and p > start and f.is_ident(p - 1) and f.t(p-1) not in ("operator",):
            p = f.skip_angles(p)
            continue
        p += 1
    return None


# Object-like macros that stand for function qualifiers ('#define CUTLASS_DEVICE
# __forceinline__ __device__'): name -> the CUDA qualifiers they expand to.
# Set per translation by set_qualifier_macros().
QUALIFIER_MACROS: dict[str, frozenset[str]] = {}
# Function-like macros whose expansion is complete declarations (the body ends
# with '}' or ';': '#define DEFINE_OP(op, f) inline T op(T a, T b) { ... }').
# An invocation needs no ';' of its own, so it ends the declaration before it.
DECL_MACROS: set[str] = set()
DECL_MACRO_RE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)\(((?:[^\n\\]|\\\r?\n)*)$", re.M)
_QUAL_FILLER = {"inline", "static", "constexpr", "__inline", "extern", "__attribute__", "(", ")", "always_inline",
                "noinline", "__noinline__", "__forceinline", "__attribute", "used", ","}


def set_qualifier_macros(sources: dict[str, str]) -> None:
    """Collect qualifier macros.  A header may define one per compiler
    ('#if defined(__CUDACC__) ... __device__ #else inline #endif'): the CUDA
    definition is the one nvcc sees, so the CUDA qualifiers of all definitions
    are united."""
    import re
    from .lexer import LexError, tokenize
    QUALIFIER_MACROS.clear()
    DECL_MACROS.clear()
    for text in sources.values():
        if "define" not in text:
            continue
        for m in DECL_MACRO_RE.finditer(text):
            body = re.sub(r"\\\r?\n", " ", m.group(2))
            body = re.sub(r"/\*.*?\*/|//.*$", "", body).rstrip()
            if body.endswith(("}", ";")) and ")" in body:
                DECL_MACROS.add(m.group(1))
    rx = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)[ \t]+((?:[^\n\\]|\\\r?\n)*)$", re.M)
    for text in sources.values():
        if "define" not in text:
            continue
        for m in rx.finditer(text):
            try:
                body = [tk.text for tk in tokenize(re.sub(r"\\\r?\n", " ", m.group(2))) if tk.text.strip()]
            except LexError:             # a comment that runs past the definition's line
                continue
            if not body or not all(x in CUDA_QUALS or x in _QUAL_FILLER for x in body):
                continue
            quals = frozenset(x for x in body if x in CUDA_QUALS)
            if quals & {"__device__", "__global__", "__host__"}:
                QUALIFIER_MACROS[m.group(1)] = QUALIFIER_MACROS.get(m.group(1), frozenset()) | quals


def _quals(f: SourceFile, a: int, b: int) -> tuple[list[int], set[str]]:
    qs, names = [], set()
    for p in range(a, b):
        if f.t(p) in CUDA_QUALS:
            qs.append(p)
            names.add(f.t(p))
        elif f.t(p) in QUALIFIER_MACROS:
            names |= QUALIFIER_MACROS[f.t(p)]   # the macro token stays (its #define is translated)
    return qs, names


def _decl(f: SourceFile, u: Unit, a: int, end: int, body, in_class: bool, qual: str, fd=None) -> None:
    if a >= end:
        return
    if fd is None:
        if f.t(a) in ("typedef", "using", "static_assert", "friend") :
            return
        fd = _function_declarator(f, a, end)
    spec_start, tparams = _template_header(f, a, end)
    qs, qnames = _quals(f, spec_start, end)
    if fd is not None:
        name_p, lp, rp = fd
        # variable with constructor args (e.g. 'dim3 grid(…)') is not a function:
        # functions have types/specifiers before the name.
        if name_p == spec_start and body is None:
            return
        # a global with ctor syntax: '__device__ int x(3);' – treat as var if
        # the parenthesised list contains no types; we keep it simple: only
        # treat as function if quals present or a body exists or it's a
        # declaration-looking param list.
        if body is None and not qnames:
            if not tparams and f.t(name_p) != "operator" and not in_class:
                u.plain_protos.append((f.t(name_p), spec_start))
            return
        if body is None and ("__constant__" in _names(f, spec_start, name_p) or "__shared__" in _names(f, spec_start, name_p)):
            return
        name = f.t(name_p) if f.t(name_p) != "operator" else f.compact(name_p, lp)
        qualname = qual + name
        # qualified definitions 'A::f(...)'
        q = name_p
        while f.t(q - 1) == "::" and f.is_ident(q - 2):
            qualname = f.t(q - 2) + "::" + qualname
            q -= 2
        u.functions.append(Function(f, name, qualname, a, spec_start, name_p, lp, rp, body,
                                    qs, qnames, tparams, in_class, _UNNAMED_NS[0] > 0))
        return
    names = _names(f, spec_start, end)
    if "{" in names:
        # 'constexpr struct T { __device__ ... } __device__ x;': qualifiers inside a
        # class body do not apply to the declarator
        outer, depth = set(), 0
        for p in range(spec_start, end):
            t = f.t(p)
            depth += (t == "{") - (t == "}")
            if depth == 0 and t != "}":
                outer.add(t)
        if "constexpr" in outer and "__device__" in outer and "extern" not in outer:
            return    # a constexpr object is constant-initialised: device code reads it directly
        names = outer
    space = None
    if "__constant__" in names:
        space = "constant"
    elif "__managed__" in names:
        space = "managed"
    elif "__device__" in names:
        space = "device"
    if space is None or in_class:
        return
    if space == "device" and names & {"const", "constexpr"} and "extern" not in names and \
            "=" in names | {f.t(p) for p in range(spec_start, end + 1)}:
        # '__device__ const float a = -0.75f;' is a constant-initialised const
        # global, which SYCL device code may read directly: no device symbol
        return
    for x, y in _split_declarators(f, spec_start, end):
        gv = _parse_var(f, x, y, spec_start)
        if gv is None:
            continue
        name, type_text, dims, init, _dt = gv
        if f.t(spec_start - 1) == ">" and tparams == [] and spec_start > a:
            continue                       # explicit specialization 'template <> T v<int>'
        if dims and not dims[0].strip() and init and init.strip().startswith("{"):
            # '__constant__ T a[] = {..}': the size comes from the initializer
            body, depth, n, cur = init.strip()[1:-1], 0, 0, ""
            for ch in body + ",":
                depth += (ch in "({[") - (ch in ")}]")
                if ch == "," and depth == 0:
                    n += bool(cur.strip())
                    cur = ""
                else:
                    cur += ch
            dims = [str(n)] + list(dims[1:])
        u.globals.append(GlobalVar(f, name, space, (a, end), type_text, dims, init,
                                   "extern" in names, "static" in names,
                                   tparams, spec_start if tparams else None, qual, _UNNAMED_NS[0] > 0))


def _names(f: SourceFile, a: int, b: int) -> set[str]:
    return {f.t(p) for p in range(a, b)}


_SPEC_SKIP = {"__constant__", "__device__", "__managed__", "__shared__", "extern", "static",
              "volatile", "__host__", "inline", "constexpr",
              # a function qualifier macro used on a variable ('CUTLASS_DEVICE uint32_t* buf;'
              # with CUTLASS_DEVICE = __forceinline__ __device__): not part of its type
              "__forceinline__", "__noinline__", "__inline__"}


def _split_declarators(f: SourceFile, a: int, b: int) -> list[tuple[int, int]]:
    """'float a[3], b;' -> declarator ranges; first range includes the type."""
    parts = f.split_commas(a, b)
    return parts


def _is_attr(f: SourceFile, p: int) -> bool:
    """Is sig token p the '[' opening a '[[ attribute ]]' group?"""
    return f.t(p) == "[" and f.t(p + 1) == "[" and p in f.match and f.t(f.match[p] - 1) == "]"


def _parse_var(f: SourceFile, a: int, b: int, type_start: int):
    """Parse '[specs] type name [dims] [= init]' in [a, b). For non-first
    declarators of a multi-declarator, the type comes from type_start."""
    eq = None
    p = a
    while p < b:
        s = f.t(p)
        if s in ("(", "[", "{") and p in f.match:
            if s == "[":
                p = f.match[p] + 1
                continue
            if s == "{" and eq is None:
                eq = p  # brace-init without '='
                break
            p = f.match[p] + 1
            continue
        if s == "=":
            eq = p
            break
        p += 1
    decl_end = eq if eq is not None else b
    # name: identifier before the first '[' (or the last identifier)
    name_p = None
    p = a
    while p < decl_end:
        if _is_attr(f, p):                 # [[maybe_unused]] etc.
            p = f.match[p] + 1
            continue
        if f.t(p) == "[":
            break
        if f.is_ident(p) and f.t(p) not in _SPEC_SKIP and f.t(p) not in TYPE_KEYWORDS:
            name_p = p
        if f.t(p) in ("(", "{") and p in f.match:
            p = f.match[p] + 1
            continue
        p += 1
    if name_p is None:
        return None
    dims, dims_toks = [], []
    p = name_p + 1
    while p < decl_end and f.t(p) == "[":
        c = f.close_of(p)
        dims.append(f.text_of(p + 1, c))
        dims_toks.append((p + 1, c))
        p = c + 1
    # type text
    if a == type_start or True:
        ta = type_start if a != type_start else a
        tb = name_p if a == type_start else None
        if tb is None:
            # take the type from the first declarator: tokens up to its name
            tb = _first_decl_name(f, type_start)
        in_attr = set()
        for q in range(ta, tb):
            if _is_attr(f, q):
                in_attr.update(range(q, f.match[q] + 1))
        type_toks = [p for p in range(ta, tb) if f.t(p) not in _SPEC_SKIP and p not in in_attr]
        # pointer declarators on non-first declarators: '*' before name
        extra = ""
        if a != type_start:
            # 'T *s, *sn': the first declarator's '*' is not part of the shared type
            while type_toks and f.t(type_toks[-1]) in ("*", "&"):
                type_toks.pop()
            extra = "".join(f.t(p) for p in range(a, name_p) if f.t(p) in ("*", "&"))
        type_text = " ".join(f.t(p) for p in type_toks)
        type_text = _tidy_type(type_text) + extra
    init = None
    if eq is not None:
        init = f.text_of(eq + (1 if f.t(eq) == "=" else 0), b)
    return f.t(name_p), type_text, dims, init, dims_toks


def _first_decl_name(f: SourceFile, a: int) -> int:
    p = a
    last = None
    while True:
        s = f.t(p)
        if s in ("[", "=", ",", ";", "{", ""):
            break
        if f.is_ident(p) and s not in _SPEC_SKIP and s not in TYPE_KEYWORDS:
            last = p
        p += 1
    return last if last is not None else p


def _tidy_type(s: str) -> str:
    return (s.replace(" :: ", "::").replace(" <", "<").replace("< ", "<").replace(" >", ">")
             .replace(" *", "*").replace(" &", "&").replace(" ,", ","))


# ---------------------------------------------------------------------------
# function bodies
# ---------------------------------------------------------------------------


def _scan_body(f: SourceFile, u: Unit, fn: Function) -> None:
    lb, rb = fn.body
    p = lb + 1
    while p < rb:
        s = f.t(p)
        if s == "<<" and f.t(p + 1) == "<" and f.adjacent(p, p + 1):
            ln = _launch(f, fn, p)
            if ln is not None:
                u.launches.append(ln)
                p = ln.stmt[1]
                continue
        if s == "__shared__" and fn.is_device_code:
            u.shared.extend(_shared_decl(f, fn, p))
        p += 1


def _stmt_start(f: SourceFile, p: int, floor: int) -> int:
    q = p - 1
    while q > floor:
        s = f.t(q)
        if s in (";", "{", "}"):
            return q + 1
        if s == ")" and q in f.match:
            # could be 'for (...)' / 'if (...)' header: stop there
            o = f.match[q]
            if f.t(o - 1) in ("if", "for", "while", "switch"):
                return q + 1
            q = o - 1
            continue
        if s == ":" and f.t(q - 1) in ("public", "private", "protected", "default"):
            return q + 1
        if s in ("else", "do"):
            return q + 1
        q -= 1
    return floor + 1


def _shared_decl(f: SourceFile, fn: Function, p: int) -> list[SharedDecl]:
    a = _stmt_start(f, p, fn.body[0])
    b = p
    while b < fn.body[1] and f.t(b) != ";":
        if f.t(b) in ("(", "[", "{") and b in f.match:
            b = f.match[b] + 1
            continue
        b += 1
    names = _names(f, a, b)
    is_extern = "extern" in names
    is_volatile = "volatile" in names
    out = []
    cd = _shared_class_def(f, a, b)
    if cd is not None:
        # '__shared__ union [Tag] { members } x, y[2];' -> the declarators after the body
        key_p, lb, rb = cd
        tag_p = key_p + 1 if f.is_ident(key_p + 1) and key_p + 2 == lb else None
        decls = f.split_commas(rb + 1, b)
        for x, y in decls:
            if x >= y or not f.is_ident(x):
                continue
            dims, dims_toks = [], []
            q = x + 1
            while q < y and f.t(q) == "[":
                c = f.close_of(q)
                dims.append(f.text_of(q + 1, c))
                dims_toks.append((q + 1, c))
                q = c + 1
            tag = f.t(tag_p) if tag_p is not None else f"cu2sycl_shared_{fn.name}_{f.t(x)}"
            out.append(SharedDecl(fn, f.t(x), tag, dims, dims_toks, (a, b + 1), is_extern, is_volatile,
                                  multi=len(decls) > 1, class_def=cd, anon_tag=tag_p is None))
        if out and out[0].anon_tag:          # one synthesized tag per statement
            for sd in out:
                sd.type_text = out[0].type_text
        return out
    parts = _decl_commas(f, a, b)
    for i, (x, y) in enumerate(parts):
        r = _parse_var(f, x, y, a)
        if r is None:
            continue
        name, type_text, dims, _init, dims_toks = r
        vol = is_volatile
        type_text = type_text.replace("volatile ", "").replace("volatile", "").strip()
        if "*" in type_text and is_volatile:
            # 'volatile T *p' (the pointee is volatile: the flag) vs 'T *volatile p'
            # (the pointer itself: part of the pointer type, kept after the '*')
            raw = f.text_of(x, y)
            before = raw.split(name, 1)[0]
            if re.search(r"\*\s*volatile\s*$", before):
                type_text = f"{type_text} volatile"
                vol = re.search(r"\bvolatile\b[^*]*\*", f.text_of(a, x) + before) is not None
            else:
                vol = True
        align = _align_expr(f.text_of(a, b))
        type_text = _strip_align(type_text)
        out.append(SharedDecl(fn, name, type_text, dims, dims_toks, (a, b + 1), is_extern,
                              vol, multi=len(parts) > 1, align=align))
    return out


def _shared_class_def(f: SourceFile, a: int, b: int) -> tuple[int, int, int] | None:
    """(class-key, '{', '}') of a class defined in the declaration [a, b)."""
    for p in range(a, b):
        if f.t(p) in ("struct", "union", "class"):
            q = p + 1
            if f.is_ident(q):
                q += 1
            if f.t(q) == "{" and q in f.match and f.match[q] < b:
                return p, q, f.match[q]
            return None
        if f.t(p) in ("{", "=", "["):
            return None
    return None


def _decl_commas(f: SourceFile, a: int, b: int) -> list[tuple[int, int]]:
    """Declarators of a declaration without initializers: every '<' after a
    name opens template arguments ('std::aligned_storage<sizeof(W), 8>::type ws[32]')."""
    parts, start, angle, p = [], a, 0, a
    while p < b:
        s = f.t(p)
        if s in ("(", "[", "{") and p in f.match:
            p = f.match[p] + 1
            continue
        if s == "<" and (f.is_ident(p - 1) or f.t(p - 1) == ">"):
            angle += 1
        elif s == ">" and angle:
            angle -= 1
        elif s == ">>" and angle:
            angle = max(0, angle - 2)
        elif s == "," and angle == 0:
            parts.append((start, p))
            start = p + 1
        p += 1
    parts.append((start, b))
    return parts


def _align_span(t: str):
    import re
    m = re.search(r"\b(__align__|alignas)\s*\(", t)
    if not m:
        return None
    depth, i = 1, m.end()
    while i < len(t) and depth:
        depth += (t[i] == "(") - (t[i] == ")")
        i += 1
    return m.start(), m.end(), i


def _align_expr(t: str) -> str | None:
    sp = _align_span(t)
    return t[sp[1]:sp[2] - 1].strip() if sp else None


def _strip_align(t: str) -> str:
    sp = _align_span(t)
    while sp:
        t = (t[:sp[0]] + t[sp[2]:]).strip()
        sp = _align_span(t)
    return t.strip()


def _launch(f: SourceFile, fn: Function, p: int) -> Launch | None:
    # callee: walk back from p
    q = p - 1
    targs = None
    if f.t(q) in (">", ">>"):
        # 'k<64, F<64>><<<g, b>>>': the last template argument's '>' and the
        # list's own can come as one '>>' token
        depth = 0
        r = q
        while r > fn.body[0]:
            if f.t(r) == ")" and r in f.match and f.match[r] > fn.body[0]:
                r = f.match[r] - 1        # '(3 > 2)' inside the arguments
                continue
            if f.t(r) == ">":
                depth += 1
            elif f.t(r) == ">>":
                depth += 2
            elif f.t(r) == "<":
                depth -= 1
                if depth == 0:
                    break
            elif f.t(r) in (";", "{", "}"):
                return None
            r -= 1
        if depth != 0:
            return None
        targs = [f.text_of(x, y) for x, y in f.split_commas(r + 1, q)]
        if f.t(q) == ">>" and targs:
            targs[-1] += ">"
        q = r - 1
    complex_ = False
    end_q = q
    paren_start = None
    if targs is None:
        # 'table[i]<<<...>>>' / 'ops.k<<<...>>>': a kernel pointer in an array or member;
        # 'pick(m)<<<...>>>': one returned by a call; '(*fp)<<<...>>>': a parenthesized one
        while f.t(q) in ("]", ")") and q in f.match and f.match[q] > fn.body[0]:
            opener = f.match[q]
            complex_ = True
            if f.t(q) == ")" and not f.is_ident(opener - 1):
                paren_start = opener
                break
            q = opener - 1
    if paren_start is not None:
        cs = paren_start
        callee = f.compact(cs, end_q + 1)
        q = end_q
    elif not f.is_ident(q):
        return None
    else:
        cs = q
        while True:
            if f.t(cs - 1) == "::" and f.is_ident(cs - 2):
                cs -= 2
            elif f.t(cs - 1) in (".", "->") and f.is_ident(cs - 2):
                cs -= 2
                complex_ = True
            else:
                break
        callee = f.compact(cs, end_q + 1) if complex_ else f.t(q)
        q = end_q
    # config: find adjacent '>>' '>'
    r = p + 2
    end = None
    while r < fn.body[1]:
        s = f.t(r)
        if s in ("(", "[", "{") and r in f.match:
            r = f.match[r] + 1
            continue
        if s == ">>" and f.t(r + 1) == ">" and f.adjacent(r, r + 1):
            end = r
            break
        if s == ";":
            return None
        r += 1
    if end is None:
        return None
    cfg = f.split_commas(p + 2, end)
    lp = end + 2
    if f.t(lp) != "(":
        return None
    rp = f.close_of(lp)
    args = f.split_commas(lp + 1, rp)
    if len(args) == 1 and args[0][0] == args[0][1]:
        args = []
    stmt_a = cs
    is_stmt = f.t(rp + 1) == ";" and f.t(stmt_a - 1) in (";", "{", "}", ")", "else", ":", "do")
    if f.t(stmt_a - 1) == ")" and stmt_a - 1 in f.match:
        o = f.match[stmt_a - 1]
        if f.t(o - 1) not in ("if", "for", "while") and f.compact(o, stmt_a) != "(void)":
            is_stmt = False
    return Launch(f, fn, callee, (cs, q + 1), targs, cfg, args, (cs, rp + 1), is_stmt)
