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

from .lexer import K, tokenize

TRIGGER = re.compile(r"<<<")
KERNEL_DECL = re.compile(r"\b__global__\b")
_LINE = r"(?:[^\n\\]|\\(?!\r?\n))*"
DEFINE = re.compile(rf"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)(\([^)]*\))?({_LINE}(?:\\\r?\n{_LINE})*)", re.M)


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
                params = [x.strip() for x in ps[1:-1].split(",") if x.strip()]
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


def to_expand(macros: dict[str, Macro], kernels: set[str] | None = None) -> set[str]:
    sel = {n for n, m in macros.items() if TRIGGER.search(m.body)}
    # macros that take a kernel's address ('#define SEL(M) if (m == M) return k<M>;'):
    # the kernel name must be renamed to its host launch stub where it is used
    if kernels:
        sel |= {n for n, m in macros.items() if _uses_kernel_as_value(m.body, kernels)}
    # function-like macros that declare a kernel ('#define DEFINE_KERNEL(name, ...)
    # template <...> __global__ void name(...)'): the parser must see the kernel
    sel |= {n for n, m in macros.items() if m.params is not None and KERNEL_DECL.search(m.body)}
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
                active: frozenset = frozenset()) -> str:
    if depth > 32 or not any(n in text for n in sel):
        return text
    toks = [t for t in tokenize(text) if t.kind is not K.EOF]
    out: list[str] = []
    i = 0
    changed = False
    while i < len(toks):
        t = toks[i]
        if t.kind is K.IDENT and t.text in sel and t.text not in active and not t.in_pp:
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
    toks = [t for t in tokenize(body) if t.kind not in (K.WS, K.NEWLINE, K.COMMENT, K.EOF)]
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
            params = [x.strip() for x in ps[1:-1].split(",") if x.strip()]
            if any(x.endswith("...") for x in params):
                continue
        out[name] = Macro(name, params, cuda[0])
    return out


def expand_project(sources: dict[str, str]) -> tuple[dict[str, str], set[str]]:
    """Expand launch/builtin macros at their use sites; drop their #defines.
    Returns (new sources, expanded macro names)."""
    macros = collect(sources)
    sel = to_expand(macros, kernel_names(sources))
    quals = qualifier_macros(sources)
    macros.update(quals)
    sel |= set(quals)
    if not sel:
        return sources, set()
    out = {}
    for path, text in sources.items():
        def drop(m: re.Match) -> str:
            if m.group(1) in sel:
                n = m.group(0).count("\n")
                return f"// cu2sycl: macro {m.group(1)} expanded at its uses" + "\n" * n
            return m.group(0)
        t = DEFINE.sub(drop, text)
        out[path] = expand_text(t, macros, sel)
    return out, sel
