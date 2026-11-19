"""Selective macro expansion.

Macros whose bodies contain kernel launches (``<<<…>>>``) or thread-index
builtins cannot be translated in isolation: the right rewrite depends on the
function they are used in (its nd_item dimensionality, which kernel is
launched, which shared arrays it hoists).  Such macros, and macros that use
them, are expanded at their use sites before translation; every other macro is
left alone, so the output stays readable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .lexer import K, LexError, tokenize

TRIGGER = re.compile(r"<<<")
KERNEL_DECL = re.compile(r"\b__global__\b")
_LINE = r"(?:[^\n\\]|\\(?!\r?\n))*"
DEFINE = re.compile(rf"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)(\([^)]*\))?({_LINE}(?:\\\r?\n{_LINE})*)", re.M)


def macro_params(ps: str) -> list[str]:
    """Parameter names of a function-like macro from its '(...)' text; a
    backslash-newline may sit anywhere in the list."""
    return [x.strip() for x in re.sub(r"\\\r?\n", " ", ps[1:-1]).split(",") if x.strip()]


@dataclass
class Macro:
    name: str
    params: list[str] | None      # None: object-like
    body: str
    variadic: bool = False


def collect(sources: dict[str, str]) -> dict[str, Macro]:
    out: dict[str, Macro] = {}
    for text in sources.values():
        for m in DEFINE.finditer(text):
            name, ps, body = m.group(1), m.group(2), m.group(3)
            body = re.sub(r"\\\r?\n", "\n", body).strip()
            params = None
            variadic = False
            if ps is not None:
                params = macro_params(ps)
                if params and params[-1].endswith("..."):
                    variadic = True
                    params[-1] = params[-1][:-3].strip() or "__VA_ARGS__"
            out[name] = Macro(name, params, body, variadic)
    return out


def defined_names(sources: dict[str, str]) -> set[str]:
    return {m.group(1) for t in sources.values() for m in DEFINE.finditer(t)}


_COMPONENT = re.compile(r"\b(?:threadIdx|blockIdx|blockDim|gridDim)\s*\.\s*([A-Za-z_]\w*)")


_ATTR_CALLS = {"__launch_bounds__", "__attribute__", "__declspec", "__align__", "alignas", "__cluster_dims__"}


def kernel_names(sources: dict[str, str]) -> set[str]:
    """Names of the __global__ functions declared in the sources (approximate)."""
    out: set[str] = set()
    for text in sources.values():
        if not KERNEL_DECL.search(text):
            continue
        try:
            all_toks = [t for t in tokenize(text) if t.kind not in (K.WS, K.NEWLINE, K.COMMENT, K.EOF)]
        except Exception:
            continue
        for g in (x for x, t in enumerate(all_toks) if t.kind is K.IDENT and t.text == "__global__"):
            toks = all_toks[g + 1:g + 200]
            depth = 0
            i = 0
            while i < len(toks):
                t = toks[i]
                if t.text in ("<",):
                    depth += 1
                elif t.text in (">",) and depth:
                    depth -= 1
                elif t.text == ">>" and depth:
                    depth = max(0, depth - 2)
                elif t.text in (";", "{", "}"):
                    break
                elif t.text == "(" and depth == 0:
                    prev = toks[i - 1] if i else None
                    if prev is not None and prev.kind is K.IDENT and prev.text in _ATTR_CALLS:
                        # skip the attribute's argument list
                        lvl = 0
                        while i < len(toks):
                            if toks[i].text == "(":
                                lvl += 1
                            elif toks[i].text == ")":
                                lvl -= 1
                                if lvl == 0:
                                    break
                            i += 1
                    else:
                        if prev is not None and prev.kind is K.IDENT:
                            out.add(prev.text)
                        break
                i += 1
    return out


def _uses_kernel_as_value(body: str, kernels: set[str]) -> bool:
    """A kernel name in a macro body that is not called/launched: its address
    is taken ('return k<4>;'), so the use must be seen in context (kernel_ptrs)."""
    if not any(k in body for k in kernels):
        return False
    toks = [t for t in tokenize(body) if t.kind not in (K.WS, K.NEWLINE, K.COMMENT, K.EOF)]
    for i, t in enumerate(toks):
        if t.kind is not K.IDENT or t.text not in kernels:
            continue
        if i and toks[i - 1].text in (".", "->", "::", "void", "#", "##"):
            continue
        j = i + 1
        if j < len(toks) and toks[j].text == "<":
            depth = 0
            while j < len(toks):
                if toks[j].text == "<":
                    depth += 1
                elif toks[j].text == ">":
                    depth -= 1
                elif toks[j].text == ">>":
                    depth -= 2
                elif toks[j].text in (";", "{", "}"):
                    break
                j += 1
                if depth <= 0:
                    break
        nxt = toks[j].text if j < len(toks) else ""
        if nxt in ("(", "<<", "<<<", "##", "::"):
            continue
        return True
    return False




# identifiers that only mean something to the CUDA toolchain: an object-like
# macro made of nothing else ('#define gpuMalloc cudaMalloc',
# '#define DEVICE __host__ __device__') is an alias, expanded at its uses so
# the translator sees the CUDA spelling
_QUALS = {"__device__", "__global__", "__host__", "__forceinline__", "__noinline__", "__managed__",
          "__shared__", "__constant__", "__restrict__", "__inline__", "__grid_constant__"}


def _cuda_ident(t: str) -> bool:
    from .tables import INTRINSICS
    return t in _QUALS or t in INTRINSICS or (t.startswith("cuda") and len(t) > 4 and t[4].isupper())


_ATTR = re.compile(r"\b__attribute__\s*\(\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)\)")
_STORAGE = {"static", "inline", "extern", "constexpr", "__inline__"}


def _alias_body(body: str) -> bool:
    """CUDA identifiers only ('cudaMalloc', '__host__ __device__'), or CUDA
    qualifiers with storage keywords and attributes ('inline __host__ __device__
    __attribute__((always_inline))'): the declaration needs the CUDA spelling."""
    words = body.split()
    if words and all(re.fullmatch(r"[A-Za-z_]\w*", w) and _cuda_ident(w) for w in words):
        return True
    rest = _ATTR.sub(" ", body).split()
    return any(w in _QUALS for w in rest) and all(w in _QUALS or w in _STORAGE for w in rest)


# the CUDA version the runtime declares (cu2sycl/runtime.hpp CUDART_VERSION)
_VERSION_MACROS = {"CUDART_VERSION": "12000", "CUDA_VERSION": "12000",
                   "__CUDACC_VER_MAJOR__": "12", "__CUDACC_VER_MINOR__": "0"}
_VERSION_RE = re.compile(r"\b(" + "|".join(_VERSION_MACROS) + r")\b")


def _api_name(name: str) -> bool:
    """A CUDA runtime / driver / library API identifier (cudaMalloc,
    cublasComputeType_t, CUBLAS_COMPUTE_32F, cuMemCreate, CUdevice, ...)."""
    return _cuda_ident(name) or bool(re.match(
        r"(cublas|cusparse|cufft|curand|cusolver|cudnn|nccl)\w|(CUBLAS|CUSPARSE|CUFFT|CURAND|CUDA|CU)_\w"
        r"|cu[A-Z]\w|CU[a-z]\w", name))


def _version_cond(cond: str) -> bool | None:
    """Value of an #if condition that tests the CUDA version, at the version
    the runtime declares; None when it does not test it or is not that simple."""
    if not _VERSION_RE.search(cond):
        return None
    e = _VERSION_RE.sub(lambda m: _VERSION_MACROS[m.group(1)], cond)
    e = re.sub(r"//.*|/\*.*?\*/", "", e).replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    if re.search(r"[A-Za-z_]", re.sub(r"\b(and|or|not)\b", "", e)):
        return None            # other macros involved: unknown
    try:
        return bool(eval(e, {"__builtins__": {}}))  # digits, comparisons, and/or/not only
    except Exception:
        return None


def _dead_version_lines(text: str) -> set[int]:
    """Line numbers inside #if/#elif/#else branches that are dead at the CUDA
    version the runtime declares ('#if CUDART_VERSION < 11020')."""
    dead: set[int] = set()
    stack: list[bool] = []        # per #if: the current branch is dead
    taken: list[bool] = []        # per #if: an earlier branch is known to be live
    for i, ln in enumerate(text.splitlines(), 1):
        m = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", ln)
        if m:
            kw, cond = m.group(1), m.group(2)
            if kw in ("if", "ifdef", "ifndef"):
                v = _version_cond(cond) if kw == "if" else None
                stack.append(v is False)
                taken.append(v is True)
            elif kw == "elif" and stack:
                v = _version_cond(cond)
                stack[-1] = taken[-1] or v is False
                taken[-1] = taken[-1] or v is True
            elif kw == "else" and stack:
                stack[-1] = taken[-1]
            elif kw == "endif" and stack:
                stack.pop()
                taken.pop()
            continue
        if any(stack):
            dead.add(i)
    return dead


def aliases(sources: dict[str, str]) -> dict[str, Macro]:
    """Object-like CUDA alias macros.  A name defined differently in other
    #if branches (a HIP build) takes its CUDA definition; one defined only for
    older CUDA versions (ggml: '#if CUDART_VERSION < 11020' / '#define
    cublasComputeType_t cudaDataType_t') is not an alias at all."""
    out: dict[str, Macro] = {}
    pending: dict[str, str] = {}     # object-like macros that may alias an alias
    for text in sources.values():
        dead = _dead_version_lines(text) if _VERSION_RE.search(text) else set()
        for m in DEFINE.finditer(text):
            if dead and text.count("\n", 0, m.start()) + 1 in dead:
                continue
            if _api_name(m.group(1)):
                # a vendor compat shim that renames a real CUDA API name
                # (ggml vendors/musa.h: '#define cublasComputeType_t cudaDataType_t')
                continue
            if m.group(2) is None:
                body = re.sub(r"/\*.*?\*/|//.*", "", re.sub(r"\\\r?\n", " ", m.group(3))).strip()
                if _alias_body(body):
                    out[m.group(1)] = Macro(m.group(1), None, body)
                elif body:
                    pending.setdefault(m.group(1), body)
    # an alias of an alias ('#define MAYBE_HD C10_HOST_DEVICE'): the inner
    # alias's definitions are removed, so the outer one is expanded too, with
    # the inner names replaced by their CUDA spelling
    changed = True
    while changed:
        changed = False
        for name, body in list(pending.items()):
            words = body.split()
            if name in out or not any(w in out for w in words) or not all(
                    re.fullmatch(r"[A-Za-z_]\w*", w) and (_cuda_ident(w) or w in out) for w in words):
                continue
            out[name] = Macro(name, None, " ".join(out[w].body if w in out else w for w in words))
            del pending[name]
            changed = True
    return out


def _uses_intrinsics(body: str) -> bool:
    """An expression macro around a device intrinsic ('#define LDG(a, n) __ldg(a + n)')
    or CUDA-only math ('rsqrtf(x)': the C library has no such function);
    macros with statements or definitions are translated in place instead."""
    from .tables import INTRINSICS
    from .translate import HOST_CUDA_MATH
    if "{" in body or ";" in body:
        return False
    return any(w in INTRINSICS for w in re.findall(r"\b__\w+", body)) \
        or any(w in HOST_CUDA_MATH for w in re.findall(r"\b([A-Za-z_]\w*)\s*\(", body))


_ALL_DEFS: dict[str, list[tuple[bool, str]]] = {}
_DECL_USES: set[str] = set()       # macros used as 'NAME(..) name(' (inside a declarator)


_BOUNDS = re.compile(r"\b(?:__launch_bounds__|__maxnreg__|__cluster_dims__)\s*\((?:[^()]|\([^()]*\))*\)")


def _qualifier_body(body: str) -> bool:
    """Empty, or only declaration qualifiers and launch bounds
    ('__global__ __launch_bounds__(n)', 'static __device__ __forceinline__')."""
    rest = _BOUNDS.sub(" ", re.sub(r"/\*.*?\*/|//[^\n]*", " ", body, flags=re.S)).split()
    return all(w in _QUALS or w in ("static", "inline", "extern", "constexpr") for w in rest)


def bounds_macros(macros: dict[str, Macro]) -> set[str]:
    """'void LAUNCH_BOUNDS(128, 1) k(..)': function-like macros that are empty or
    a __launch_bounds__ in every definition (a debug PRINT(..) that is printf
    in another #if branch is not one)."""
    out = set()
    for n, m in macros.items():
        defs = _ALL_DEFS.get(n, [(m.params is not None, m.body)])
        if all(fl and _qualifier_body(b) for fl, b in defs) and n in _DECL_USES:
            out.add(n)
    return out


def to_expand(macros: dict[str, Macro], kernels: set[str] | None = None) -> set[str]:
    sel = {n for n, m in macros.items() if TRIGGER.search(m.body)}
    # macros that take a kernel's address ('#define SEL(M) if (m == M) return k<M>;'):
    # the kernel name must be renamed to its host launch stub where it is used
    if kernels:
        sel |= {n for n, m in macros.items() if _uses_kernel_as_value(m.body, kernels)}
    # function-like macros that declare a kernel ('#define DEFINE_KERNEL(name, ...)
    # template <...> __global__ void name(...)'): the parser must see the kernel
    sel |= {n for n, m in macros.items() if m.params is not None and KERNEL_DECL.search(m.body)}
    # function-like macros around device intrinsics ('#define LDG(a, n) __ldg(a + n)'):
    # the intrinsic's translation depends on the use site
    sel |= {n for n, m in macros.items() if m.params is not None and _uses_intrinsics(m.body)}
    sel |= bounds_macros(macros)
    # 'blockIdx.c' where c is a macro parameter: the component is only known at the use
    sel |= {n for n, m in macros.items()
            if m.params and any(c in m.params for c in _COMPONENT.findall(m.body))}
    changed = True
    while changed:
        changed = False
        for n, m in macros.items():
            if n not in sel and any(re.search(rf"\b{re.escape(x)}\b", m.body) for x in sel):
                sel.add(n)
                changed = True
    return sel


def _args(toks, i):
    """toks[i] is '(' -> (list of arg strings, index after ')') or None."""
    depth = 0
    args, cur = [], []
    j = i
    while j < len(toks):
        t = toks[j]
        if t.kind is K.PUNCT and t.text == "(":
            depth += 1
            if depth > 1:
                cur.append(t.text)
        elif t.kind is K.PUNCT and t.text == ")":
            depth -= 1
            if depth == 0:
                args.append("".join(cur).strip())
                return args, j + 1
            cur.append(t.text)
        elif t.kind is K.PUNCT and t.text == "," and depth == 1:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(t.text)
        j += 1
    return None


def _substitute(m: Macro, args: list[str]) -> str:
    if m.params is None:
        return m.body
    names = list(m.params)
    vals = dict(zip(names, args + [""] * (len(names) - len(args))))
    if m.variadic:
        vals[names[-1]] = ", ".join(args[len(names) - 1:])
    toks = [t for t in tokenize(m.body) if t.kind is not K.EOF]
    out: list[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.kind is K.PUNCT and t.text == "#" and i + 1 < len(toks):
            j = i + 1
            while j < len(toks) and toks[j].kind is K.WS:
                j += 1
            if j < len(toks) and toks[j].text in vals:
                out.append('"' + vals[toks[j].text].replace("\\", "\\\\").replace('"', '\\"') + '"')
                i = j + 1
                continue
        if t.kind is K.PUNCT and t.text == "##":
            while out and out[-1].isspace():
                out.pop()
            i += 1
            while i < len(toks) and toks[i].kind is K.WS:
                i += 1
            continue
        if t.kind is K.IDENT and t.text in vals:
            out.append(vals[t.text])
        else:
            out.append(t.text)
        i += 1
    return "".join(out)


def expand_text(text: str, macros: dict[str, Macro], sel: set[str], depth: int = 0,
                active: frozenset = frozenset(), in_defines: frozenset = frozenset()) -> str:
    """in_defines: object-like aliases also expanded inside other #define bodies
    ('#define CHECK(x) if ((x) != gpuSuccess) ...')."""
    if depth > 32 or not any(n in text for n in sel):
        return text
    toks = [t for t in tokenize(text) if t.kind is not K.EOF]
    out: list[str] = []
    i = 0
    changed = False
    directive, seen = None, 0          # current directive and identifiers seen on its line
    while i < len(toks):
        t = toks[i]
        if not t.in_pp:
            directive, seen = None, 0
        elif t.kind is K.IDENT:
            if directive is None:
                directive = t.text
            else:
                seen += 1
        body_of_define = t.in_pp and directive == "define" and seen > 1 and t.text in in_defines
        if t.kind is K.IDENT and t.text in sel and t.text not in active and (not t.in_pp or body_of_define):
            m = macros[t.text]
            if m.params is None:
                body = _substitute(m, [])
                out.append(expand_text(body, macros, sel, depth + 1, active | {t.text}))
                i += 1
                changed = True
                continue
            j = i + 1
            while j < len(toks) and toks[j].kind in (K.WS, K.NEWLINE, K.COMMENT):
                j += 1
            if j < len(toks) and toks[j].text == "(":
                r = _args(toks, j)
                if r is not None:
                    args, k = r
                    args = [expand_text(a, macros, sel, depth + 1, active) for a in args]
                    body = _substitute(m, args)
                    out.append(expand_text(body, macros, sel, depth + 1, active | {t.text}))
                    i = k
                    changed = True
                    continue
        out.append(t.text)
        i += 1
    return "".join(out) if changed else text


_QUAL_WORDS = {"inline", "static", "constexpr", "extern", "__forceinline__", "__inline__", "__noinline__",
               "__device__", "__host__", "__global__", "__attribute__", "__inline", "__launch_bounds__",
               "__maxnreg__", "__cluster_dims__"}


def _qualifier_only(body: str) -> bool:
    """Body made of declaration specifiers / attributes only."""
    try:
        toks = [t for t in tokenize(body) if t.kind not in (K.WS, K.NEWLINE, K.COMMENT, K.EOF)]
    except LexError:                     # '#define X /* ...' whose comment runs on
        return False
    depth = 0
    for t in toks:
        if t.text == "(":
            depth += 1
        elif t.text == ")":
            depth -= 1
        elif depth == 0 and not (t.kind is K.IDENT and t.text in _QUAL_WORDS):
            return False
    return depth == 0


def qualifier_macros(sources: dict[str, str]) -> dict[str, Macro]:
    """Function-like macros that spell CUDA declaration qualifiers
    ('#define LB(n) __launch_bounds__(n)', between '__global__' and the return
    type).
    Functions declared with them are device code / kernels, which the parser
    can only see once they are expanded.  When the macro has several
    (conditional) definitions, all must be qualifier-only with the same
    parameters; the one naming the CUDA qualifiers is the definition nvcc uses."""
    defs: dict[str, list[tuple[str | None, str]]] = {}
    for text in sources.values():
        for m in DEFINE.finditer(text):
            body = re.sub(r"\\\r?\n", "\n", m.group(3)).strip()
            defs.setdefault(m.group(1), []).append((m.group(2), body))
    out: dict[str, Macro] = {}
    for name, ds in defs.items():
        if len({ps for ps, _ in ds}) != 1 or not all(_qualifier_only(b) for _, b in ds):
            continue
        if ds[0][0] is None:
            continue    # object-like ones stay: parse.set_qualifier_macros reads them
        cuda = [b for _, b in ds if re.search(r"\b(__device__|__global__|__host__|__launch_bounds__)\b", b)]
        if not cuda or len(set(cuda)) != 1:
            continue
        ps = ds[0][0]
        params = None
        if ps is not None:
            params = macro_params(ps)
            if any(x.endswith("...") for x in params):
                continue
        out[name] = Macro(name, params, cuda[0])
    return out


def expand_project(sources: dict[str, str]) -> tuple[dict[str, str], set[str]]:
    """Expand launch/builtin macros at their use sites; drop their #defines.
    Returns (new sources, expanded macro names)."""
    macros = collect(sources)
    _ALL_DEFS.clear()
    for text in sources.values():
        for m in DEFINE.finditer(text):
            _ALL_DEFS.setdefault(m.group(1), []).append((m.group(2) is not None, re.sub(r"\\\r?\n", " ", m.group(3))))
    _DECL_USES.clear()
    for text in sources.values():
        # 'void BOUNDS(128) k(' and 'KERNEL(128) void k(' / 'KERNEL(128) static T *k('
        _DECL_USES.update(re.findall(
            r"\b([A-Za-z_]\w*)\s*\([^()]*\)\s*(?:[A-Za-z_]\w*(?:\s*<[^<>;{}()]*>)?[\s*&]+)*[A-Za-z_]\w*\s*\(", text))
    al = aliases(sources)
    macros.update(al)
    sel = to_expand(macros, kernel_names(sources)) | set(al)
    quals = qualifier_macros(sources)
    macros.update(quals)
    sel |= set(quals)
    if not sel:
        return sources, set()
    sel |= _wrappers(sources, macros, sel)
    # object-like expanded macros may also appear in the bodies of macros that
    # stay ('#define CUTE_BINARY_OP(OP) template <..> CUTE_HOST_DEVICE ...');
    # their definitions are removed, so they are spelled out there as well
    inner = {n: macros[n].body for n in sel if n in macros and macros[n].params is None}
    inner_re = re.compile(r"\b(" + "|".join(map(re.escape, sorted(inner, key=len, reverse=True))) + r")\b") \
        if inner else None
    visible = _visible_macros(sources, macros)
    out = {}
    for path, text in sources.items():
        def drop(m: re.Match) -> str:
            if m.group(1) in sel:
                n = m.group(0).count("\n")
                return f"// cu2sycl: macro {m.group(1)} expanded at its uses" + "\n" * n
            if inner_re is not None and inner_re.search(m.group(3) or ""):
                head = m.group(0)[: m.start(3) - m.start(0)]
                return head + inner_re.sub(lambda w: inner[w.group(1)], m.group(3))
            return m.group(0)
        t = DEFINE.sub(drop, text)
        out[path] = expand_text(t, visible.get(path, macros), sel, in_defines=frozenset(al))
    return out, sel


def _wrappers(sources: dict[str, str], macros: dict[str, Macro], sel: set[str]) -> set[str]:
    """Function-like macros of the program invoked around an expanded one
    ('EXPAND(PF_CASE(...))' with '#define EXPAND(x) x'): the preprocessor
    fixes the outer macro's arguments before expanding inside them, so once the
    inner one is spelled out (template arguments with commas) the outer one
    must be expanded too, or its argument list would split."""
    out: set[str] = set()
    texts = list(sources.values()) + [m.body for m in macros.values()]
    while True:
        inner = sel | out
        rx = re.compile(r"\b([A-Za-z_]\w*)\s*\(\s*(?:" + "|".join(map(re.escape, sorted(inner))) + r")\s*\(")
        found = {m.group(1) for t in texts for m in rx.finditer(t)}
        new = {n for n in found if n in macros and macros[n].params is not None and n not in inner}
        if not new:
            return out
        out |= new


_QUOTED_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', re.M)


def _visible_macros(sources: dict[str, str], macros: dict[str, Macro]) -> dict[str, dict[str, Macro]]:
    """Per file, the macro definitions it sees when a name is defined differently
    in different files ('#define RETURN_KERNEL_SWITCH ...' in two .cu files, each
    naming its own kernel): the file's own definition, else one from a file it
    includes (transitively), else the project-wide one.  Files whose names are
    all defined once share the project-wide table."""
    own = {p: collect({p: t}) for p, t in sources.items()}
    bodies: dict[str, set] = {}
    for defs in own.values():
        for n, m in defs.items():
            bodies.setdefault(n, set()).add((None if m.params is None else tuple(m.params), m.body))
    clash = {n for n, b in bodies.items() if len(b) > 1}
    if not clash:
        return {}
    import os
    norm = {os.path.normcase(os.path.abspath(p)): p for p in sources}

    def includes(p: str) -> list[str]:
        seen, todo, order = {p}, [p], []
        while todo:
            cur = todo.pop()
            for inc in _QUOTED_INCLUDE.findall(sources[cur]):
                q = norm.get(os.path.normcase(os.path.abspath(os.path.join(os.path.dirname(cur), inc))))
                if q is not None and q not in seen:
                    seen.add(q)
                    order.append(q)
                    todo.append(q)
        return order

    out: dict[str, dict[str, Macro]] = {}
    for p in sources:
        local = None
        for q in reversed(includes(p)):
            for n in clash & own[q].keys():
                local = local if local is not None else dict(macros)
                local[n] = own[q][n]
        for n in clash & own[p].keys():
            local = local if local is not None else dict(macros)
            local[n] = own[p][n]
        if local is not None:
            out[p] = local
    return out
