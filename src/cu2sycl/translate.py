"""Code generation: CUDA translation units -> SYCL 2020 source."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from .analysis import CG_FUNCS, GROUP_FUNCS, WARP_FUNCS, Implicit, Options, Project, global_scope, ns_symbol, qualifier, resolved
from .diagnostics import Diag, Diagnostics
from .lexer import K, LexError, tokenize
from .macros import DEFINE, defined_names, expand_project
from .parse import Function, GlobalVar, Launch, SharedDecl, TYPE_KEYWORDS, Unit, parse, set_qualifier_macros
from .parse import _stmt_start as parse_stmt_start
from .source import CUDACC_UNDEF, CUDACC_VALUES, Rewriter, SourceFile, own_sycl_port_toks
from . import inline_asm
from .inline_asm import ASM_KEYWORDS
from .launch_ex import lower_launch_ex
from .kernel_ptrs import SUFFIX as STUB_SUFFIX, lower_kernel_ptrs
from .launch_pp import expand_launch_conditionals
from .shared_globals import lift_shared_globals
from .wrappers import inline_launch_wrappers
from .typeinfer import MATH_D, MATH_F, VEC_RE, Ty, TypeEnv, _norm_base, float_literal
from .nvmath_table import NVMATH as _NVMATH  # noqa: E402
from .tables import DEVICE_FUNCS  # noqa: E402
NVMATH = {**_NVMATH, **DEVICE_FUNCS}
# CUDA math that host code may call under nvcc but the C library lacks
_LIBM_TOO = {"j0", "j0f", "j1", "j1f", "jn", "jnf", "y0", "y0f", "y1", "y1f", "yn", "ynf", "norm", "normf",
             "rnorm", "rnormf"}
HOST_CUDA_MATH = {"rsqrtf", "rsqrt"} | {k for k in _NVMATH if not k.startswith("__") and k not in _LIBM_TOO}
from .tables import unsupported_lib  # noqa: E402
from .tables import RUNTIME_NAMED_APIS  # noqa: E402
from .internal_names import rename_internal, reserve_names, unqualify_builtins  # noqa: E402
from .tables import (ATOMIC_SCOPES, ATOMICS, COMPONENT, CUDA_INCLUDES, DEFAULT_STREAMS, FENCES,
                     FAST_MATH, INDEX_BUILTINS, INTRINSICS, LEGACY_SHUFFLES, NOOP_APIS, NV_ATOMICS, SHUFFLES, STATUS_APIS,
                     PDL_DEVICE_NOOPS, TYPE_MAP, shim_header)

# APIs with no SYCL counterpart that are only reached on paths ggml-style code
# guards at run time: they return CUDA's own "not supported" status
UNSUPPORTED_STATUS = {
    "cudaLaunchCooperativeKernel": 801,                     # cudaErrorNotSupported
    "cudaLaunchCooperativeKernelMultiDevice": 801,
    "cudaStreamBeginCapture": 900,                           # cudaErrorStreamCaptureUnsupported
    "cudaStreamEndCapture": 900,
    "cudaGraphInstantiate": 801,
    "cudaGraphLaunch": 801,
    "cudaGraphExecUpdate": 801,
    "cudaGraphExecDestroy": 801,
    "cudaGraphDestroy": 801,
    "cudaGraphGetNodes": 801,
    "cudaGraphNodeGetType": 801,
    "cudaGraphKernelNodeGetAttribute": 801,
}

# stream-capture graphs are supported (sycl_ext_oneapi_graph) when a program uses
# nothing beyond them; one that also edits or inspects graph nodes (ggml) keeps
# the whole family unsupported, so its fallback path stays consistent
CAPTURE_GRAPH_APIS = {"cudaStreamBeginCapture", "cudaStreamEndCapture", "cudaGraphInstantiate",
                      "cudaGraphLaunch", "cudaGraphExecDestroy", "cudaGraphDestroy"}
# runtime shims that include <complex> (directly or through cuda_std/cccl/cublas)
_COMPLEX_SHIMS = re.compile(r'#\s*include\s*"cu2sycl/(thrust|cuda_std|cccl|cufft|cublas|cublas_legacy|cusolver|'
                            r'cusparse|cub)\.hpp"')
# the explicit graph API cu2sycl supports (kernel nodes and edges, replayed in
# dependency order): a program using only these and the capture APIs gets graphs
EXPLICIT_GRAPH_APIS = {"cudaGraphAddKernelNode", "cudaGraphAddDependencies", "cudaGraphNode_t"}
_GRAPH_NODE_API = re.compile(r"\bcuda(Graph(ExecUpdate|GetNodes|NodeGetType|KernelNode\w*|Add\w*|Clone|"
                             r"Exec\w*NodeSetParams|Node\w*|Upload|DebugDotPrint)|StreamGetCaptureInfo\w*)\b")

# literal full warp masks; any other mask expression (a variable named 'mask' is
# often a per-group mask) takes the masked forms, which are the same operation
# when the value is in fact the full mask
FULL_MASKS = {"0xffffffff", "0xFFFFFFFF", "0xffffffffu", "0xFFFFFFFFu", "0xffffffffU",
              "0xFFFFFFFFU", "~0", "~0u", "~0U", "-1", "0xffffffffUL", "__activemask()"}
EXT_LOCAL = "sycl::ext::oneapi::group_local_memory_for_overwrite"
# CUDA vector types (cu2sycl/runtime.hpp, 16- / 8-byte aligned) read with one vector load
VLOAD_TYPES = {"int4", "uint4", "float4", "double2", "longlong2", "ulonglong2",
               "int2", "uint2", "float2"}
LOCAL_AS = "sycl::access::address_space::local_space"
GENERIC_AS = "sycl::access::address_space::generic_space"


# sources whose plain output name is taken by another input ('kernel.cu' next to
# a CPU 'kernel.cpp', Chai's layout): their translation keeps the old suffix,
# 'kernel.cu.cpp'
_KEEP_SUFFIX: set[str] = set()


def _out_key(path: Path) -> str:
    return str(path).replace("\\", "/").lower()


def out_name(path: Path) -> Path:
    suf = path.suffix.lower()
    new = {".cu": ".cpp", ".cuh": ".hpp", ".c": ".cpp"}.get(suf)
    if new is None:
        return path
    if _out_key(path) in _KEEP_SUFFIX:
        return path.with_name(path.name + new)
    return path.with_suffix(new)


def plan_out_names(paths) -> None:
    """Record the sources whose translated name would collide with another input."""
    _KEEP_SUFFIX.clear()
    keys = {_out_key(Path(p)) for p in paths}
    for p in paths:
        p = Path(p)
        new = {".cu": ".cpp", ".cuh": ".hpp", ".c": ".cpp"}.get(p.suffix.lower())
        if new and _out_key(p.with_suffix(new)) in keys:
            _KEEP_SUFFIX.add(_out_key(p))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def call_parts(f: SourceFile, p: int):
    """p: identifier of a call.  Returns (lparen, rparen, [arg ranges]) or None."""
    lp = p + 1
    if f.t(lp) == "<":
        lp = f.skip_angles(lp)
    if f.t(lp) != "(":
        return None
    rp = f.close_of(lp)
    args = f.split_commas(lp + 1, rp)
    if len(args) == 1 and args[0][0] == args[0][1]:
        args = []
    return lp, rp, args


def is_statement_call(f: SourceFile, a: int, rp: int) -> bool:
    if f.t(rp + 1) != ";":
        return False
    prev = f.t(a - 1)
    if prev in (";", "{", "}", "else", "do", ":"):
        return True
    if prev == ")" and (a - 1) in f.match:
        o = f.match[a - 1]
        if f.t(o - 1) in ("if", "for", "while"):
            return True
        if f.compact(o, a) == "(void)":
            return True
    return False


_POW_CALL = re.compile(r"\b(powf?)\s*\(\s*([0-9][0-9.]*(?:[eE][-+]?\d+)?[fF]?)\s*,\s*"
                       r"([-+]?[0-9][0-9.]*(?:[eE][-+]?\d+)?[fF]?)\s*\)")


def fold_pow(base: str, exp: str, single: bool) -> str | None:
    """pow(literal, integral literal) whose exact value is representable:
    nvcc folds these at compile time, but on SYCL targets pow is an opaque
    library call.  Returns a hex floating literal, or None."""
    from fractions import Fraction
    try:
        b = Fraction(base.rstrip("fF"))
        e = Fraction(exp.rstrip("fF"))
    except (ValueError, ZeroDivisionError):
        return None
    if e.denominator != 1 or abs(e.numerator) > 1100 or b <= 0:
        return None
    v = b ** e.numerator
    fv = float(v)
    if Fraction(fv) != v:
        return None
    if single:
        import struct
        if Fraction(struct.unpack("f", struct.pack("f", fv))[0]) != v:
            return None
    lit = fv.hex()
    return f"({lit}f)" if single else f"({lit})"


def fold_pow_text(text: str) -> str:
    def rep(m):
        r = fold_pow(m.group(2), m.group(3), m.group(1) == "powf")
        return r if r is not None else m.group(0)
    return _POW_CALL.sub(rep, text)


def paren(s: str) -> str:
    s = s.strip()
    if re.fullmatch(r"[\w.:\->\[\]]+", s) or re.fullmatch(r"[\w:]+\([^()]*\)", s):
        return s
    if s.startswith("(") and _balanced_outer(s):
        return s
    return f"({s})"


def _balanced_outer(s: str) -> bool:
    depth = 0
    for i, c in enumerate(s):
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0 and i != len(s) - 1:
                return False
    return depth == 0


VT_SUFFIX = "__cu2sycl_vt"


_SYCL_GUARD = re.compile(r"\b(SYCL_LANGUAGE_VERSION|CL_SYCL_LANGUAGE_VERSION|__SYCL_DEVICE_ONLY__|SYCL_EXTERNAL)\b")


_PORTABLE_GUARD = re.compile(r"^[ \t]*#[ \t]*(?:if|ifdef|ifndef|elif)\b[^\n]*\b(?:__CUDACC__|__HIPCC__)\b", re.M)


def _dead_sycl_guard(line: str) -> str:
    """'#if defined(SYCL_LANGUAGE_VERSION)' in a CUDA source: false under nvcc."""
    m = re.match(r"(\s*#\s*)(ifdef|ifndef)(\s+)(\w+)(.*)", line, re.S)
    if m and _SYCL_GUARD.fullmatch(m.group(4)):
        val = "0" if m.group(2) == "ifdef" else "1"
        return f"{m.group(1)}if{m.group(3)}{val} /* cu2sycl: {m.group(2)} {m.group(4)} (undefined in the CUDA build) */{m.group(5)}"
    line = re.sub(r"defined\s*\(\s*(SYCL_LANGUAGE_VERSION|CL_SYCL_LANGUAGE_VERSION|__SYCL_DEVICE_ONLY__|SYCL_EXTERNAL)\s*\)",
                  "0", line)
    line = re.sub(r"defined\s+(SYCL_LANGUAGE_VERSION|CL_SYCL_LANGUAGE_VERSION|__SYCL_DEVICE_ONLY__|SYCL_EXTERNAL)\b",
                  "0", line)
    return _SYCL_GUARD.sub("0", line)


_CUDACC_VALUES, _CUDACC_UNDEF = CUDACC_VALUES, CUDACC_UNDEF
_CUDACC_GUARD = re.compile(r"\b(" + "|".join(sorted(_CUDACC_VALUES) + sorted(_CUDACC_UNDEF)) + r")\b")


_SCALAR_WORDS = {"int", "unsigned", "signed", "long", "short", "char", "float", "double", "bool", "const",
                 "size_t", "int32_t", "uint32_t", "int64_t", "uint64_t", "register"}


def _scalar_params(fn) -> bool:
    """Every parameter of fn has a built-in arithmetic type."""
    f = fn.file
    words = [f.t(x) for x in range(fn.lparen + 1, fn.rparen)]
    if not words:
        return False
    params, cur = [], []
    for w in words + [","]:
        if w == ",":
            params.append(cur)
            cur = []
        else:
            cur.append(w)
    for q in params:
        if len(q) > 1 and q[-1] not in _SCALAR_WORDS:
            q = q[:-1]                      # the parameter's name
        if not q or any(w not in _SCALAR_WORDS for w in q):
            return False
    return True


def _cudacc_guard(line: str) -> str:
    m = re.match(r"(\s*#\s*)(ifdef|ifndef)(\s+)(\w+)(.*)", line, re.S)
    if m and _CUDACC_GUARD.fullmatch(m.group(4)):
        defined = m.group(4) in _CUDACC_VALUES
        val = "1" if defined == (m.group(2) == "ifdef") else "0"
        state = "defined" if defined else "undefined"
        return f"{m.group(1)}if{m.group(3)}{val} /* cu2sycl: {m.group(2)} {m.group(4)} ({state} under nvcc) */{m.group(5)}"
    names = "|".join(sorted(_CUDACC_VALUES) + sorted(_CUDACC_UNDEF))
    line = re.sub(rf"defined\s*\(\s*({names})\s*\)", lambda x: "1" if x.group(1) in _CUDACC_VALUES else "0", line)
    line = re.sub(rf"defined\s+({names})\b", lambda x: "1" if x.group(1) in _CUDACC_VALUES else "0", line)
    return _CUDACC_GUARD.sub(lambda x: _CUDACC_VALUES.get(x.group(1), "0"), line)


_SPACED_LAUNCH = re.compile(r"<<\s+<(?!<)([^;<>]*?)>>\s+>(\s*\()")


def normalize_launch_chevrons(sources: dict[str, str]) -> dict[str, str]:
    """'k << < grid, block >> > (args)' (accepted by nvcc) -> 'k<<<grid, block>>>(args)'."""
    out = {}
    for path, text in sources.items():
        out[path] = _SPACED_LAUNCH.sub(lambda m: f"<<<{m.group(1)}>>>{m.group(2)}", text) if "<< <" in text else text
    return out


def _top_level_split(text: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in text:
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def subst_words(text: str, mapping: dict[str, str]) -> str:
    if not mapping:
        return text
    pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in mapping) + r")\b")
    return pat.sub(lambda m: mapping[m.group(1)], text)


def strip_addr(s: str) -> str | None:
    """'&x' / '(void**)&x' / 'reinterpret_cast<void**>(&x)' -> 'x'."""
    s = s.strip()
    m = re.fullmatch(r"\(\s*void\s*\*\s*\*\s*\)\s*(.*)", s, re.S)
    if m:
        s = m.group(1).strip()
    m = re.fullmatch(r"(?:reinterpret_cast|static_cast)\s*<\s*void\s*\*\s*\*\s*>\s*\((.*)\)", s, re.S)
    if m:
        s = m.group(1).strip()
    while s.startswith("(") and _balanced_outer(s):
        s = s[1:-1].strip()
    if s.startswith("&") and not s.startswith("&&"):
        return s[1:].strip()
    return None


# ---------------------------------------------------------------------------


@dataclass
class Ctx:
    """Per-function rewriting context."""
    fn: Function | None
    device: bool
    dims: int = 3
    item: str = "item"
    shared_names: set[str] = field(default_factory=set)
    queue: str = "cu2sycl::default_queue()"
    uses_queue: bool = False
    env: TypeEnv | None = None
    ldg_params: set[str] = field(default_factory=set)   # kernel 'const T* __restrict__' params
    ldg_derived: set[str] = field(default_factory=set)  # local 'const U*' walks over those params
    ldg_reads: dict = field(default_factory=dict)       # their read sites: token -> 'deref' | 'index'


_LDG_TYPES = {"float", "double", "int", "unsigned", "char", "short", "long", "signed",
              "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t",
              "size_t", "uint"}


class FileTranslator:
    def __init__(self, proj: Project, unit: Unit):
        self.proj = proj
        self.unit = unit
        self.f = unit.file
        self.opts: Options = proj.opts
        self.diags: Diagnostics = proj.diags
        self.rw = Rewriter(self.f)
        self.covered_bodies: list[tuple[int, int]] = []

    # ------------------------------------------------------------------
    def run(self) -> str:
        f = self.f
        cxx20 = False
        for p in range(2, len(f.sig)):
            s = f.t(p)
            if not cxx20 and (s == "concept" and f.is_ident(p + 1) and f.t(p + 2) == "="
                              or s == "requires" and f.t(p - 1) in (">", ")")):
                cxx20 = True
                self.diags.note(f, p, "CXX20", f"C++20 '{s}': the translation is C++20 as well; "
                                "build it with -std=c++20")
            if f.t(p - 1) == "::" and f.t(p - 2) == "cub" and (
                    s in CUB_DEVICE_MISSING or s == "DeviceSelect" and f.t(p + 1) == "::"
                    and f.t(p + 2) not in ("Flagged", "If")):
                what = f"cub::{s}" + (f"::{f.t(p + 2)}" if f.t(p + 1) == "::" else "")
                self.diags.error(f, p, "UNSUPPORTED-LIB", f"{what} is not provided by cu2sycl's cub.hpp; "
                                 "port this call by hand (oneDPL has equivalents)")
        for fn in self.unit.functions:
            self._signature(fn)
            self._launch_bounds_helper(fn)
            if fn.body:
                self.covered_bodies.append(fn.body)
                self._dependent_template_kw(fn)
                if fn.is_device_code:
                    self._device_body(fn)
                else:
                    self._host_body(fn)
        for g in self.unit.globals:
            self._global_var(g)
        self._fnptr_decls()
        # tokens outside any function body: type renames + API calls in
        # initializers
        inside = sorted(self.covered_bodies)
        p = 0
        bi = 0
        n = len(f.sig)
        ctx = Ctx(None, device=False)
        glaunch = {ln.stmt[0]: ln for ln in self.unit.launches if ln.func is None}
        self._locals = set()
        while p < n:
            while bi < len(inside) and inside[bi][1] < p:
                bi += 1
            if bi < len(inside) and inside[bi][0] <= p <= inside[bi][1]:
                p = inside[bi][1] + 1
                continue
            if p in glaunch:
                self._launch(ctx, glaunch[p])
                p = glaunch[p].stmt[1]
                continue
            p = self._host_token(ctx, p)
        if self.proj.device_copyable:
            self._device_copyable_specializations()
        for name, sp in self.unit.plain_protos:
            if name in getattr(self.proj, "externals", ()):
                self._sycl_external(sp)
        self._stray_qualifiers()
        text = self.rw.render_file()
        text = self._pp_pass(text)
        accs = self._sym_accessor_defs()
        if accs:
            text = text.rstrip("\n") + "\n" + accs
        return text

    # ------------------------------------------------------------------
    # __launch_bounds__
    # ------------------------------------------------------------------
    def _bounds_decl(self, kname: str):
        """(declaration, [maxThreads, minBlocks?] texts, end token) of the one
        declaration of kernel 'kname' that carries __launch_bounds__, or None
        (no bounds, overloads, a member kernel, ...).  The helper
        '<kname>_lb_()' is emitted after that declaration's end token."""
        cache = self.proj.__dict__.setdefault("_bounds_cache", {})
        if kname in cache:
            return cache[kname]
        res = None
        seen, decls = set(), []
        for d in self.proj.funcs.get(kname, []):
            key = (str(d.file.path), d.name_p)
            if d.is_kernel and key not in seen:
                seen.add(key)
                decls.append(d)
        bounded = [d for d in decls if "__launch_bounds__" in d.qual_names]
        defs = [d for d in decls if d.body]
        if bounded and len(defs) <= 1 and not any(d.in_class for d in decls):
            d = next((x for x in bounded if x.body), None) or (bounded[0] if len(bounded) == 1 else None)
            if d is not None:
                g = d.file
                q = next((q for q in d.quals if g.t(q) == "__launch_bounds__" and g.t(q + 1) == "("), None)
                if q is not None:
                    parts = [g.text_of(a, b).strip() for a, b in g.split_commas(q + 2, g.close_of(q + 1))]
                    if d.body:
                        end = d.body[1]
                    else:
                        end = d.rparen
                        while end < len(g.sig) and g.t(end) != ";":
                            end += 1
                    if parts and parts[0] and end < len(g.sig):
                        res = (d, parts[:2], end)
        cache[kname] = res
        return res

    def _launch_bounds_helper(self, fn: Function) -> None:
        """After the declaration of a kernel with __launch_bounds__(T, B):
        'constexpr cu2sycl::launch_bounds_t <kernel>_lb_() { return {T, B}; }'
        (with the kernel's template header), evaluated in the kernel's own
        scope; launches read it to give the SYCL kernel the same bounds."""
        if not fn.is_kernel:
            return
        b = self._bounds_decl(fn.name)
        if b is None or b[0] is not fn:
            return
        d, parts, end = b
        f = self.f
        hdr = f.text_of(fn.decl_start, fn.spec_start).strip()
        static = "static " if "static" in {f.t(x) for x in range(fn.spec_start, fn.name_p)} else ""
        mb = parts[1] if len(parts) > 1 else "1"
        self.rw.insert_after(end, f"\n{hdr + chr(10) if hdr else ''}{static}constexpr cu2sycl::launch_bounds_t "
                                  f"{fn.name}_lb_() {{ return {{CU2SYCL_DEVICE_VALUE((int)({parts[0]}), 1024), "
                                  f"CU2SYCL_DEVICE_VALUE((int)({mb}), 1)}}; }}")

    @staticmethod
    def _targs_complete(d: Function, n: int) -> bool:
        """Do n explicit template arguments determine every template parameter
        of declaration d (the rest have defaults, or a pack takes them)?"""
        g = d.file
        lt = next((x for x in range(d.decl_start, d.spec_start) if g.t(x) == "<"), None)
        if lt is None:
            return False
        gt, depth, x = None, 0, lt
        while x < d.spec_start:
            t = g.t(x)
            if t in ("(", "[", "{"):
                x = g.close_of(x)
            elif t == "<":
                depth += 1
            elif t in (">", ">>"):
                depth -= len(t)
                if depth <= 0:
                    gt = x
                    break
            x += 1
        if gt is None:
            return False
        parts = g.split_commas(lt + 1, gt)
        for i, (a, b) in enumerate(parts):
            toks = [g.t(x) for x in range(a, b)]
            if "..." in toks:
                return True
            if i >= n and "=" not in toks:
                return False
        return n <= len(parts)

    def _launch_bounds_ref(self, ln: Launch, kname: str, callee: str):
        """Text of the '<kernel>_lb_<targs>()' call for this launch, or None
        when the kernel has no bounds or the helper is not visible here."""
        b = self._bounds_decl(kname)
        if b is None:
            return None
        d, _, end = b
        if d.tparams and ln.targs is None:
            return None                       # deduced template arguments
        if d.tparams and not self._targs_complete(d, len(ln.targs)):
            return None                       # trailing ones deduced: moeTopK<TPB>(..., IndType*)
        if d.file is self.f or d.file.path == self.f.path:
            if end >= ln.stmt[0]:
                return None                   # declared after this launch
        elif d.file.path.suffix.lower() in (".cu", ".cpp", ".cc", ".cxx", ".c") and \
                d.file not in self.proj.includes_of(self.f):
            return None                       # another translation unit (not #included here)
        base = callee.split("<", 1)[0].strip() if ln.targs is not None else callee
        targs = "<" + ", ".join(t.strip() for t in ln.targs) + ">" if ln.targs is not None else ""
        return f"{base}_lb_{targs}()"

    def _device_copyable_specializations(self) -> None:
        f = self.f
        depth = 0
        for p in range(len(f.sig)):
            t = f.t(p)
            if t == "{":
                depth += 1
            elif t == "}":
                depth -= 1
            elif t in ("struct", "class") and depth == 0 and f.t(p + 1) in self.proj.device_copyable \
                    and f.t(p - 1) != "template":
                tparams = None
                if f.t(p - 1) == ">":                      # 'template <int N> class SquareMatrix {'
                    tparams = _template_head(f, p - 1)
                    if tparams is None:
                        continue
                q = p + 2
                while q < len(f.sig) and f.t(q) not in ("{", ";"):
                    q += 1
                if q < len(f.sig) and f.t(q) == "{":
                    close = f.close_of(q)
                    if f.t(close + 1) == ";":
                        name = f.t(p + 1)
                        if tparams is None:
                            spec = f"template <> struct sycl::is_device_copyable<{name}> : std::true_type {{}};"
                        else:
                            params, args = tparams
                            spec = (f"template <{params}> struct sycl::is_device_copyable<{name}<{args}>> "
                                    ": std::true_type {};")
                        self.rw.insert_after(close + 1, "\n// CUDA copies kernel arguments bytewise; so does SYCL for "
                                                        "this type\n" + spec)

    def _sycl_external(self, p: int) -> None:
        self._decl_prefix(p, "SYCL_EXTERNAL")

    def _decl_prefix(self, p: int, text: str) -> None:
        f = self.f
        if f.t(p) == "extern" and f.kind(p + 1) is K.STRING:      # extern "C" <here> T f(...)
            self.rw.insert_after(p + 1, " " + text)
        else:
            self.rw.insert_before(p, text + " ")

    def _stray_qualifiers(self) -> None:
        """CUDA execution-space qualifiers the structural passes did not see
        (lambdas, operators in class templates, typedef'd structs, ...)."""
        f, rw = self.f, self.rw
        for p in range(len(f.sig)):
            s = f.t(p)
            if s not in STRAY_QUALS or f.t(p - 1) in (".", "->", "::") or rw.covered(p):
                continue
            if s in ("__align__", "__launch_bounds__", "__cluster_dims__", "__maxnreg__"):
                if f.t(p + 1) != "(":
                    continue
                c = f.close_of(p + 1)
                if s == "__align__":         # valid on structs *and* typedefs, unlike alignas
                    rw.replace(p, c + 1, lambda r, p=p, c=c: f"__attribute__((aligned({r(p + 2, c)})))")
                else:
                    rw.replace(p, c + 1, "")
                    self._eat_space_after(c)
            elif s == "__forceinline__":
                rw.replace(p, p + 1, f"{ALWAYS_INLINE} inline")
            elif s == "__inline__":
                rw.replace(p, p + 1, "inline")
            else:
                rw.replace(p, p + 1, "")
                self._eat_space_after(p)

    # ------------------------------------------------------------------
    # signatures
    # ------------------------------------------------------------------
    def _inline_device(self, fn: Function) -> bool:
        """nvcc inlines __device__ functions almost always (and __forceinline__
        ones always); LLVM's inliner keeps large ones out of line, as calls with
        stack-passed arguments.  Force it for device functions that can be:
        not recursive, not __noinline__, not SYCL_EXTERNAL across files."""
        if fn.is_kernel or "__device__" not in fn.qual_names or "__noinline__" in fn.qual_names:
            return False
        # operator() included: ggml_cuda_unroll<N>{}(lambda) out of line keeps
        # the lambda's by-reference captures (tile arrays, the item) in memory
        if fn.name in getattr(self.proj, "externals", ()) or not (
                self.f.is_ident(fn.name_p) or self.f.t(fn.name_p) == "operator"):
            return False
        # by name, unroll<n>::operator() calling unroll<n - 1>{}(...) looks
        # recursive; it is a different instantiation (and LLVM leaves a truly
        # recursive call alone), so templates and members are not vetoed
        return not self._recursive(fn) or bool(fn.tparams) or fn.in_class

    def _calls_itself(self, fn: Function) -> bool:
        """A direct call to itself: its name with its own argument count, and no
        other overload of that arity ('make_float2(float3 a)' calling
        'make_float2(a.x, a.y)' is not recursion)."""
        f = self.f
        if fn.name in MATH_F or fn.name in MATH_D or fn.name in INTRINSICS:
            return False                            # an overload calling the library function
        n = len(fn.param_ranges())
        if sum(len(g.param_ranges()) == n for g in self.proj.funcs.get(fn.name, []) if g.body) > 1:
            return False
        lb, rb = fn.body
        for x in range(lb + 1, rb):
            if f.t(x) != fn.name or f.t(x + 1) != "(" or f.t(x - 1) in (".", "->", "::"):
                continue
            c = f.close_of(x + 1)
            if c == x + 2:
                k = 0
            else:
                k = 1 + sum(1 for y in range(x + 2, c) if f.t(y) == "," and not f.in_brackets(y, x + 2, c))
            if k == n:
                return True
        return False

    def _recursive(self, fn: Function) -> bool:
        cache = self.proj.__dict__.setdefault("_recursive", {})
        if fn.name not in cache:
            facts = self.proj.facts
            seen, stack, rec = set(), list(getattr(facts.get(fn.name), "calls", ())), False
            while stack:
                n = stack.pop()
                if n == fn.name:
                    rec = True
                    break
                if n in seen:
                    continue
                seen.add(n)
                stack.extend(getattr(facts.get(n), "calls", ()))
            cache[fn.name] = rec
        return cache[fn.name]

    def _signature(self, fn: Function) -> None:
        f, rw = self.f, self.rw
        if fn.is_device_code and fn.in_class and not fn.is_host_device and (
                "virtual" in {f.t(x) for x in range(fn.spec_start, fn.name_p)}
                or f.t(fn.rparen + 1) in ("override", "final") or f.t(fn.rparen + 2) in ("override", "final")):
            self.diags.error(f, fn.name_p, "DEVICE-VIRTUAL", f"virtual device function '{fn.qualname}': SYCL "
                             "device code has no virtual dispatch; calls through a base pointer do not work")
        # (templates and overload sets that call a different specialization or
        # overload are not recursion: a warning, not an error)
        if "__device__" in fn.qual_names and fn.body and not fn.tparams and self.f.is_ident(fn.name_p)                 and self._calls_itself(fn):
            self.diags.warn(self.f, fn.name_p, "DEVICE-RECURSION", f"recursive device function '{fn.qualname}': "
                             "SYCL device code cannot recurse; rewrite it with an explicit stack or loop")
        # (templates too: 'template __global__ void k<int>(int*);' in the defining
        # file is then emitted for the device, for launches in other files; an
        # explicit instantiation itself takes no attribute)
        # ('static' at namespace scope is file-local; a static member function is not. Device code
        # only: a host function sharing the name, 'Prefilter::filter', stays host code; nor a
        # function in an unnamed namespace, which has internal linkage)
        if fn.name in getattr(self.proj, "externals", ()) and fn.is_device_code and not fn.in_unnamed_ns and \
                (fn.in_class or "static" not in {self.f.t(x) for x in range(fn.spec_start, fn.name_p)}) and \
                not (self.f.t(fn.decl_start) == "template" and self.f.t(fn.decl_start + 1) != "<"):
            self._sycl_external(fn.spec_start)      # (not a file-local overload of the name)
        force = self.opts.inline and self._inline_device(fn)
        for q in fn.quals:
            s = f.t(q)
            if s in ("__launch_bounds__", "__cluster_dims__", "__maxnreg__") and f.t(q + 1) == "(":
                rw.replace(q, f.close_of(q + 1) + 1, "")
                self._eat_space_after(f.close_of(q + 1))
            elif s == "__device__" and force:
                rw.replace(q, q + 1, "__attribute__((always_inline))")
                force = False                          # once per declaration
            elif s == "__noinline__":
                rw.replace(q, q + 1, "__attribute__((noinline))")
            elif s in ("__forceinline__", "__inline__"):
                has_inline = "inline" in {f.t(x) for x in range(fn.spec_start, fn.name_p)}
                rw.replace(q, q + 1, "" if has_inline else "inline")
                if has_inline:
                    self._eat_space_after(q)
            elif s == "__global__":
                # a CUDA kernel is its own entry point; here it is called from the
                # SYCL kernel lambda, and an outlined call would cost a call frame,
                # stack copies of by-reference arguments and lost alias facts
                rw.replace(q, q + 1, "__attribute__((always_inline))")
            else:
                rw.replace(q, q + 1, "")
                self._eat_space_after(q)
        if fn.is_kernel and fn.name in self.proj.ref_params:
            params = fn.param_ranges()
            for i in self.proj.ref_params[fn.name]:
                if i >= len(params):
                    continue
                a, b = params[i]
                name_p = _param_name_pos(f, a, b)
                if name_p is None:
                    continue
                tnames = {tp.name for tp in fn.tparams}
                ty = [f.t(x) for x in range(a, name_p) if f.t(x) not in ("const", "struct", "class", "typename")]
                if len(ty) == 1 and ty[0] in tnames:
                    rw.insert_before(name_p, "&")          # deduced template type: T&
                else:
                    # by value when small, by reference to the staged copy when large
                    at = "plain_arg_t" if (fn.name, i) in self.proj.ref_plain else "arg_t"
                    rw.replace(a, name_p, lambda r, a=a, name_p=name_p, at=at: f"cu2sycl::{at}<{r(a, name_p).strip()}>")
        if not fn.is_device_code:
            return
        self._builtin_default_args(fn)
        for x in range(fn.lparen + 1, fn.rparen):
            if f.t(x) == "warpSize" and f.t(x - 1) == "=":
                rw.replace(x, x + 1, str(self.opts.sg_size))     # 'int width = warpSize'
        # 'const cg::thread_block &cta' parameters: the runtime's thread_block is
        # a template over the item's dimensionality
        for x in range(fn.lparen + 1, fn.rparen):
            if f.t(x) == "thread_block" and f.t(x - 1) == "::" and f.t(x + 1) != "<":
                d = self.proj.dims.get(fn.name, 3)
                lin = fn.name in self.proj.linear
                rw.replace(x, x + 1, f"thread_block<{d}, cu2sycl::warp_item<{d}>>" if lin else f"thread_block<{d}>")
        imps = self.proj.implicit_of(fn.name)
        if not imps:
            return
        vts = [i for i in imps if i.kind == "sym" and i.targs is not None and self._vt_dependent(i)]
        if fn.is_kernel and fn.body and fn.tparams and vts:
            self._vt_mirror(fn, vts)
        decls = [self._param_decl(fn, i) for i in imps]
        params = fn.param_ranges()
        if not params and f.compact(fn.lparen + 1, fn.rparen) == "void":
            rw.replace(fn.lparen + 1, fn.rparen, ", ".join(decls))
        elif not params:
            rw.insert_before(fn.rparen, ", ".join(decls))
        else:
            k = self._first_default(fn.name)
            if k is not None and k < len(params):
                # implicit parameters go before the first defaulted one so that
                # calls relying on the defaults keep working
                rw.insert_before(params[k][0], ", ".join(decls) + ", ")
            else:
                rw.insert_before(fn.rparen, ", " + ", ".join(decls))

    def _trailing_return_type(self, p: int) -> bool:
        """p follows the '->' of a trailing return type ('[&](...) -> T {',
        'auto f(...) -> T'), not a member access."""
        f = self.f
        return f.t(p - 1) == "->" and f.t(p - 2) in (")", "mutable", "noexcept", "const") \
            and f.t(p) in TYPE_MAP

    def _dependent_template_kw(self, fn: Function) -> None:
        """'C<T>::f<N>(x)' in a template, C<T> dependent on its parameters:
        nvcc's front end accepts the member template call without the
        'template' keyword that C++ requires ('C<T>::template f<N>(x)'), clang
        (DPC++) rejects it.  The keyword is inserted."""
        if not fn.tparams:
            return
        f = self.f
        tnames = {tp.name for tp in fn.tparams}
        lb, rb = fn.body
        # local aliases of dependent types ('using DTypeO = typename KTraits::DTypeO;')
        for p in range(lb + 1, rb):
            if f.t(p) == "using" and f.is_ident(p + 1) and f.t(p + 2) == "=":
                q = p + 3
                while q < rb and f.t(q) != ";":
                    if f.t(q) in tnames:
                        tnames.add(f.t(p + 1))
                        break
                    q += 1
        for p in range(lb + 1, rb):
            if f.t(p) != "::" or f.t(p - 1) != ">" or not f.is_ident(p + 1) or f.t(p + 2) != "<":
                continue
            if f.t(p + 1) == "template":
                continue
            # the qualifier's template argument list: back to its '<'
            depth, q = 0, p - 1
            while q > lb:
                s = f.t(q)
                if s in (")", "]") and q in f.match:
                    q = f.match[q] - 1
                    continue
                if s == ">":
                    depth += 1
                elif s == ">>":
                    depth += 2
                elif s == "<":
                    depth -= 1
                    if depth == 0:
                        break
                elif s in (";", "{", "}"):
                    q = lb
                    break
                q -= 1
            if q <= lb or not f.is_ident(q - 1):
                continue
            if not any(f.t(x) in tnames for x in range(q + 1, p - 1)):
                continue
            end = f.skip_angles(p + 2)
            if f.t(end - 1) in (">", ">>") and f.t(end) == "(":
                self.rw.insert_before(p + 1, "template ")

    def _builtin_defaults(self, name: str) -> tuple[int, list[str]] | None:
        """Functions with a default argument that reads an index builtin
        ('const uint32_t tx = threadIdx.x'): (index of the last such parameter,
        default texts by parameter index, '' where none), else None."""
        cache = self.proj.__dict__.setdefault("_builtin_defaults", {})
        if name not in cache:
            res = None
            for d in self.proj.funcs.get(name, []):
                f = d.file
                texts, last = [], -1
                for i, (a, b) in enumerate(d.param_ranges()):
                    eq = next((x for x in range(a, b) if f.t(x) == "=" and not f.in_brackets(x, a, b)), None)
                    texts.append("" if eq is None else f.text_of(eq + 1, b).strip())
                    if eq is not None and any(f.t(x) in INDEX_BUILTINS and f.t(x - 1) not in (".", "->", "::")
                                              for x in range(eq + 1, b)):
                        last = i
                if last >= 0:
                    res = (last, texts)
                    break
            cache[name] = res
        return cache[name]

    def _builtin_default_args(self, fn: Function) -> None:
        """'const uint32_t tx = threadIdx.x' in a device function's parameter
        list: a default argument cannot name the function's nd_item parameter
        (and the item may be a linearised warp_item), so the defaults up to the
        last such parameter are removed and every call that omits them passes
        the expressions, evaluated with the caller's item -- the CUDA meaning,
        since a default argument is evaluated at the call site."""
        bd = self._builtin_defaults(fn.name)
        if bd is None:
            return
        f = self.f
        for i, (a, b) in enumerate(fn.param_ranges()):
            if i > bd[0]:
                break
            eq = next((x for x in range(a, b) if f.t(x) == "=" and not f.in_brackets(x, a, b)), None)
            if eq is not None:
                self.rw.replace(eq, b, "")
                self._drop_gaps.add(eq - 1)

    def _omitted_builtin_defaults(self, ctx: Ctx, name: str, nargs: int) -> str:
        """', <defaults>' for the builtin-reading defaults a call omits."""
        bd = self._builtin_defaults(name)
        if bd is None or nargs > bd[0]:
            return ""
        out = []
        for t in bd[1][nargs:bd[0] + 1]:
            t = re.sub(r"\b(threadIdx|blockIdx|blockDim|gridDim)\s*\.\s*([xyz])\b",
                       lambda m: self._index(ctx, m.group(1), m.group(2)), t)
            t = re.sub(r"(?<![\w.>:])\b(threadIdx|blockIdx|blockDim|gridDim)\b(?!\s*\.)",
                       lambda m: self._index3(ctx, m.group(1)), t)
            out.append(t)
        return "".join(", " + t for t in out)

    def _fnptr_decls(self) -> None:
        """Function-pointer declarators in this file whose pointees take
        implicit parameters: 'typedef R (*T)(A)' -> 'typedef R (*T)(A, item)'."""
        f = self.f
        for t in getattr(self.proj, "fnptr_types", ()):
            imps = self.proj.implicit_of(t.node)
            if t.file is not f or t.kernel or not imps:
                continue
            node = SimpleNamespace(name=t.node, qualname=t.node)
            decls = ", ".join(self._param_decl(node, i) for i in imps)
            if not t.params:
                self.rw.replace(t.lparen + 1, t.rparen, decls)
            else:
                self.rw.insert_before(t.rparen, ", " + decls)

    def _first_default(self, name: str) -> int | None:
        """Index of the first defaulted parameter over all declarations of `name`."""
        cache = self.proj.__dict__.setdefault("_first_default", {})
        if name not in cache:
            ks = []
            for d in self.proj.funcs.get(name, []):
                for i, (a, b) in enumerate(d.param_ranges()):
                    # defaulted parameters and parameter packs must stay last
                    if any(d.file.t(x) in ("=", "...") and not d.file.in_brackets(x, a, b) for x in range(a, b)):
                        ks.append(i)
                        break
            cache[name] = min(ks) if ks else None
        return cache[name]

    def _eat_space_after(self, p: int) -> None:
        # remove one run of spaces following token p (keeps newlines)
        f = self.f
        tk = f.tok(p)
        nxt = f.tok(p + 1)
        gap = f.text[tk.end:nxt.start]
        if gap and gap.strip(" \t") == "" and p + 1 < len(f.sig):
            # implemented by replacing the *next* token with itself and
            # dropping the gap: simplest is to mark via a zero-width trick.
            self._drop_gaps.add(p)

    @property
    def _drop_gaps(self) -> set[int]:
        if not hasattr(self, "_dg"):
            self._dg: set[int] = set()
            self.rw.drop_gap_after = self._dg  # type: ignore[attr-defined]
        return self._dg

    def item_type(self, name: str) -> str:
        d = self.proj.dims.get(name, 3)
        if name in self.proj.linear:
            return f"cu2sycl::warp_item<{d}>"
        return f"sycl::nd_item<{d}>"

    def item_name(self, name: str) -> str:
        return self.proj.item_names.get(name, "item")

    def _param_decl(self, fn: Function, imp: Implicit) -> str:
        if imp.kind == "item":
            return f"const {self.item_type(fn.name)}& {self.item_name(fn.name)}"
        if imp.kind == "dyn":
            return "cu2sycl::smem_chunk* dyn_smem"
        if imp.kind == "smem":
            sd = imp.shared
            name = imp.param_name(fn.qualname)
            vol = "volatile " if sd.is_volatile else ""
            if sd.dims:
                if self._ends_in_fn_macro(sd.type_text):
                    return f"cu2sycl::lref<{vol}{sd.type_text}{''.join('[' + d + ']' for d in sd.dims)}> {name}"
                return f"{vol}{sd.type_text} (&{name}){''.join('[' + d + ']' for d in sd.dims)}"
            return f"{vol}{sd.type_text}& {name}"
        g = imp.sym
        # __constant__ is read-only, unless the program takes a non-const pointer
        # into it (CUDA allows 'unsigned *base = &c_Table[i][0];')
        # CUDA's __constant__ arrays are not const-qualified objects: they decay to
        # 'float *' ('cond ? c_table : ptr', 'unsigned *base = &c_Table[i][0]')
        const = ""
        name = imp.param_name(fn.qualname)
        ty, dims = g.type_text, g.dims
        if imp.targs is not None:                     # variable template: substitute its arguments
            m = {tp.name: a for tp, a in zip(g.tparams, imp.targs)}
            ty, dims = subst_words(ty, m), [subst_words(d, m) for d in dims]
        elif not g.tparams and not g.is_const_value and self._symbol_type_needs_decltype(g):
            # the symbol's own type: its declared type and bounds resolve where it
            # is declared ('float c[numGaussPointsPerDim]' under 'using namespace
            # Hex8'), and the name is this unit's variable even when another
            # translation unit of the project declares one of the same name with
            # another type ('double ff_variable[NVAR]' next to 'float ...')
            return f"decltype(::{g.qual}{g.name})::type& {name}"
        if dims:
            if self._ends_in_fn_macro(ty):
                # 'float4 (&p)[N]' would invoke a project macro 'float4(a,b,c,d)'
                return f"cu2sycl::lref<{const}{ty}{''.join('[' + d + ']' for d in dims)}> {name}"
            return f"{const}{ty} (&{name}){''.join('[' + d + ']' for d in dims)}"
        return f"{const}{ty}& {name}"

    def _ends_in_fn_macro(self, ty: str) -> bool:
        """Does the type end in the name of one of the project's function-like
        macros ('#define float4(a,b,c,d) make_float4(a,b,c,d)')?"""
        m = re.search(r"([A-Za-z_]\w*)\s*$", ty)
        if not m:
            return False
        fm = self.proj.__dict__.get("_fn_macros")
        if fm is None:
            fm = set()
            for u in self.proj.units:
                fm.update(re.findall(r"^[ 	]*#[ 	]*define[ 	]+([A-Za-z_]\w*)\(", u.file.text, re.M))
            self.proj.__dict__["_fn_macros"] = fm
        return m.group(1) in fm

    def _symbol_type_needs_decltype(self, g) -> bool:
        """A symbol parameter spelled from the declaration ('float (&c)[N]') reads
        best and needs no earlier declaration of the symbol (a header's kernel
        prototype may come first).  decltype of the symbol itself is for bounds
        naming something other than a macro (an enumerator or constant that
        may not resolve at the function: 'c[numGaussPointsPerDim]' under a
        'using namespace Hex8;') and for a same-named global of another type in
        the project ('double ff_variable[NVAR]' next to 'float ...')."""
        macros = self.proj.user_macros
        for d in g.dims:
            if any(w not in macros and w != "sizeof" for w in re.findall(r"\b[A-Za-z_]\w*\b", d)
                   if not re.fullmatch(r"\d+[uUlL]*", w)):
                return True
        return any(o.name == g.name and o.qual == g.qual and (o.type_text, o.dims) != (g.type_text, g.dims)
                   for u in self.proj.units for o in u.globals)

    def _sym_condition(self, g) -> str | None:
        """The '#if' condition a device symbol is declared under (None when
        unconditional, or when the condition depends on the compilation pass:
        __CUDA_ARCH__ / SYCL tests are not evaluated the same at a host launch)."""
        try:
            cond = g.file.pp_condition(g.decl[0])
        except (IndexError, AttributeError):
            return None
        if not cond or re.search(r"__CUDA_ARCH__|SYCL|__CUDACC_RTC__", cond):
            return None
        return _nvcc_directive("#if " + cond)[4:]

    def _sym_ref(self, g, ctx: Ctx) -> str:
        """A symbol as named at a launch: qualified unless the launching function
        is in the same namespace ('ns::coef' from main, 'coef' inside ns)."""
        q = getattr(g, "qual", "")
        if not q:
            return g.name
        fq = getattr(ctx.fn, "qualname", "") or ""
        return g.name if fq.startswith(q) else f"{q}{g.name}"

    def _tu_local_syms(self) -> set[str]:
        """Symbols defined under the same name in several source files and never
        declared 'extern': without -rdc each translation unit has its own (Chai
        CEDD: 'gaus' in two kernel files), so they must not clash at link time."""
        cache = getattr(self.proj, "_tu_local_syms_cache", None)
        if cache is None:
            defs: dict[str, set] = {}
            ext: set[str] = set()
            for un in self.proj.units:
                header = un.file.path.suffix.lower() in _HEADER_SUFFIXES
                for x in un.globals:
                    if x.is_extern:
                        ext.add(x.name)
                    elif not header and not x.is_static and not x.tparams:
                        defs.setdefault(x.name, set()).add(un.file)
            # read by a launch in a file that does not define it (alternative kernel
            # files, one of which is linked: ISPASS CP): it must stay external
            cross: set[str] = set()
            for ln in self.proj.launches:
                seen = self.proj.includes_of(ln.file) | {ln.file}
                for imp in self.proj.implicit_of(ln.callee):
                    if imp.kind == "sym" and imp.sym.name in defs and not defs[imp.sym.name] & seen:
                        cross.add(imp.sym.name)
            # also when a plain host variable elsewhere has the name (Chai CEDD: the
            # CPU path's 'float gaus[3][3]' next to the kernel file's '__constant__ gaus')
            hostg = _host_globals(self.proj)
            cache = {n for n, fs in defs.items() if (len(fs) > 1 or n in hostg) and n not in ext and n not in cross}
            self.proj._tu_local_syms_cache = cache
        return cache

    def _launch_sym(self, kname: str, imp: Implicit, launch_file) -> tuple[str, str] | None:
        """How a launch in `launch_file` reaches implicit symbol `imp` of kernel
        `kname`: None = by its name (visible there, or declared 'extern'), else
        (accessor, owner file path) when the symbol the kernel sees is file-local
        to another translation unit ('static __constant__ c[4];' or one in an
        unnamed namespace, next to the kernel definition, and the kernel launched
        through a header declaration from main.cu).  CUDA launches the kernel's
        own TU's symbol; the owner TU defines 'void* <accessor>()' returning it."""
        return _launch_sym_plan(self.proj, kname, imp, launch_file)

    def _sym_ptr(self, kname: str, imp: Implicit, ctx: Ctx) -> str:
        """The device pointer of implicit symbol `imp` at a launch of `kname`."""
        plan = self._launch_sym(kname, imp, self.unit.file)
        if plan is None:
            return f"{self._sym_ref(imp.sym, ctx)}.ptr()"
        return f"static_cast<std::add_pointer_t<{plan[1]}>>({plan[0]}())"

    def _sym_accessor_defs(self) -> str:
        """Definitions of the accessors other files' launches use to reach this
        file's file-local symbols (see _launch_sym)."""
        accs = getattr(self.proj, "_sym_accessors", {}).get(id(self.unit.file), {})
        if not accs:
            return ""
        return ("\n// cu2sycl: launches in other files reach this file's file-local device symbols through these\n"
                + "".join(f"void* {a}() {{ return {e}.ptr(); }}\n" for a, e in sorted(accs.items())))

    def _declare_symbol(self, g, ctx: Ctx) -> None:
        """A launch reads a symbol defined in another translation unit (the
        kernel's file, '-rdc=true'): declare it 'extern' ahead of the launching
        function, as the kernel's own declaration is."""
        u = self.unit.file
        seen = self.proj.includes_of(u) | {u}
        if g.file in seen or _per_tu_symbol(g) or g.tparams or getattr(g, "qual", "") or g.name in self._tu_local_syms():
            return
        if any(x.name == g.name for un in self.proj.units if un.file in seen for x in un.globals):
            return
        fn = ctx.fn
        if fn is None or fn.in_class or "::" in (fn.qualname or ""):
            return
        done = self.__dict__.setdefault("_declared_syms", set())
        if g.name in done:
            return
        done.add(g.name)
        dims = list(g.dims)
        if dims and dims[0].strip() == "" and g.init is not None:
            iv = g.init.strip()
            if iv.startswith("{") and iv.endswith("}"):
                dims[0] = str(len([e for e in _top_level_split(iv[1:-1]) if e.strip()]))
        t = g.type_text + "".join(f"[{d}]" for d in dims)
        managed = ", true" if g.space == "managed" else ""
        self.rw.insert_before(fn.decl_start, f"extern cu2sycl::symbol<{t}{managed}> {g.name};  "
                                             f"// cu2sycl: defined in {g.file.path.name}\n")

    def _param_type(self, fn, i: int) -> str | None:
        """The type of parameter i when it is a single name ('T v' -> 'T')."""
        params = fn.param_ranges()
        if i >= len(params):
            return None
        f = fn.file
        a, b = params[i]
        toks = [f.t(x) for x in range(a, b) if f.t(x) not in ("const", "volatile", "&")]
        return toks[0] if len(toks) == 2 and f.is_ident(a) else None

    def _nonconst_syms(self) -> set[str]:
        cache = getattr(self.proj, "_nonconst_syms_cache", None)
        if cache is None:
            cache = set()
            consts = {n for n, g in self.proj.globals.items() if g.space == "constant"}
            for u in self.proj.units:
                f = u.file
                for p in range(1, len(f.sig)):
                    if f.t(p) not in consts or f.t(p - 1) not in ("&", "=") or f.t(p - 2) in (".", "->"):
                        continue
                    q = p - 1 if f.t(p - 1) == "=" else p - 2
                    if f.t(q) != "=":
                        continue
                    r = q - 1
                    while r > 0 and f.t(r) not in (";", "{", "}", "(", ","):
                        r -= 1
                    head = [f.t(x) for x in range(r + 1, q)]
                    if "*" in head and "const" not in head[:head.index("*")]:
                        cache.add(f.t(p))
            self.proj._nonconst_syms_cache = cache
        return cache

    def _vt_dependent(self, imp: Implicit) -> bool:
        """Do the arguments of a variable-template symbol use template
        parameters of the function that names it?"""
        owner = next(iter(self.proj.funcs.get(imp.owner or "", [])), None)
        names = {tp.name for tp in owner.tparams} if owner else set()
        return any(set(re.findall(r"\w+", a)) & names for a in imp.targs or [])

    def _vt_mirror(self, fn: Function, vts: list[Implicit]) -> None:
        """'template <class T> __global__ void k(const T* p)' naming 'v<T>':
        emit a declaration-only mirror of k whose return type exposes the
        symbol instantiations, so a launch 'k<<<..>>>(p)' can find 'v<T>'
        with the same template-argument deduction as the kernel call."""
        f = self.f
        a = fn.decl_start
        close = f.skip_angles(a + 1)
        header = f.text_of(a, close)
        names = []
        for x, y in f.split_commas(a + 2, close - 1):
            toks = [f.t(i) for i in range(x, y)]
            if "=" in toks:
                toks = toks[:toks.index("=")]
            ids = [t for i, t in zip(range(x, x + len(toks)), toks) if f.is_ident(i)
                   and t not in ("typename", "class", "template", "int", "unsigned", "bool", "size_t", "auto")]
            if ids:
                names.append(ids[-1] + ("..." if "..." in toks else ""))
        st = f"{fn.name}{VT_SUFFIX}_t"
        members = "".join(f"  static auto* {i.param_name(fn.qualname)}_ptr() "
                          f"{{ return {i.sym.name}<{', '.join(i.targs)}>.ptr(); }}\n" for i in vts)
        orig = f.text_of(fn.lparen + 1, fn.rparen)
        self.rw.insert_after(fn.body[1],
                             f"\n// symbol lookup for launches of '{fn.name}' (deduces its template arguments)\n"
                             f"{header} struct {st} {{\n{members}}};\n"
                             f"{header} {st}<{', '.join(names)}> {fn.name}{VT_SUFFIX}({orig});")

    def _imp_arg(self, caller: Function, imp: Implicit) -> str:
        if imp.kind == "item":
            return self._item_expr.get(id(caller), self.item_name(caller.name))
        if imp.kind == "smem":
            return imp.param_name(caller.qualname)
        if imp.kind == "dyn":
            return "dyn_smem"
        return imp.param_name(caller.qualname)

    # ------------------------------------------------------------------
    # globals (__constant__ / __device__ variables)
    # ------------------------------------------------------------------
    def _global_var(self, g: GlobalVar) -> None:
        f = self.f
        a, b = g.decl
        same = [x for x in self.unit.globals if x.decl == g.decl]
        if same[0] is not g:
            return
        parts = []
        for x in same:
            dims = list(x.dims)
            if dims and dims[0].strip() == "" and x.init is not None:
                # '__constant__ T a[] = {..}': the size comes from the initializer
                iv = x.init.strip()
                if iv.startswith("{") and iv.endswith("}"):
                    n = len([e for e in _top_level_split(iv[1:-1]) if e.strip()])
                    dims[0] = str(n)
            t = x.type_text + "".join(f"[{d}]" for d in dims)
            if x.space == "managed":
                self.diags.note(f, a, "MANAGED-GLOBAL",
                                f"__managed__ variable '{x.name}' is a shared-USM symbol; host code uses it through *{x.name}.ptr()")
            spec = ("extern " if x.is_extern else "") + ("static " if x.is_static else "")
            if not spec and x.name in self._tu_local_syms():
                spec = "static "    # whole-program nvcc: each .cu has its own copy
            if not spec and _is_header(f):
                # whole-program nvcc: each includer of the header has its own copy
                # (a variable template stays one C++17 inline variable)
                spec = "inline " if x.tparams else "static "
            init = ""
            if x.init is not None and not x.is_extern:
                iv = x.init.strip()
                init = "{" + iv + "}" if iv.startswith("{") else "{" + iv + "}"
            # variable template: keep its header ('template <typename T> cu2sycl::symbol<T[N]> v;')
            tmpl = f.text_of(a, x.spec_start) + " " if x.tparams and x.spec_start is not None else ""
            if x.is_const_value:
                base = " ".join("const" if w == "__const__" else w for w in x.type_text.split())
                parts.append(f"{spec}{base} {x.name}{''.join(f'[{d}]' for d in dims)} = {x.init.strip()}")
                continue
            managed = ", true" if x.space == "managed" else ""
            parts.append(f"{tmpl}{spec}cu2sycl::symbol<{t}{managed}> {x.name}{init}")
        # directives inside the declaration ('__constant__\n#endif\n#pragma ..\nstatic T x[]')
        # stay, ahead of it, so that conditionals keep balanced
        pp = "".join(m.group(0).rstrip() + "\n"
                     for m in re.finditer(r"(?m)^[ \t]*#(?:[^\n]*\\\n)*[^\n]*", f.text_of(a, b)))
        self.rw.replace(a, b, ("\n" + pp if pp else "") + ";\n".join(parts))

    # ------------------------------------------------------------------
    # device code
    # ------------------------------------------------------------------
    def _device_body(self, fn: Function) -> None:
        f = self.f
        proj = self.proj
        lb, rb = fn.body
        ctx = Ctx(fn, device=True, dims=proj.dims.get(fn.name, 3), item=self.item_name(fn.name))
        ctx.env = TypeEnv(f, fn.lparen, rb, self._ret_types())
        if fn.is_kernel and self.opts.ldg:
            ctx.ldg_params = self._ldg_params(fn)
            ctx.ldg_derived, ctx.ldg_reads, unsafe = self._ldg_derived(fn, ctx.ldg_params)
            ctx.ldg_params -= unsafe   # cast to a writable pointer: maybe written
        # shared declarations owned by this function
        own = [sd for sd in self.unit.shared if sd.owner is fn]
        ctx.shared_names = {sd.name for sd in own}
        for imp in proj.implicit_of(fn.name):
            if imp.kind == "smem":
                ctx.shared_names.add(imp.param_name(fn.qualname))
        stmts: dict[tuple[int, int], list[SharedDecl]] = {}
        for sd in own:
            stmts.setdefault(sd.stmt, []).append(sd)
        skip: list[tuple[int, int]] = []
        for (a, b), sds in stmts.items():
            if sds[0].class_def is not None:
                # '__shared__ union [Tag] { ... } x;' -> 'union Tag { ... }; Tag& x = ...;'
                # (the members are translated as usual)
                key_p, _cl, cr = sds[0].class_def
                self.rw.replace(a, key_p, "")
                if sds[0].anon_tag:
                    self.rw.insert_after(key_p, " " + sds[0].type_text)
                self._shared_stmt(ctx, cr + 1, b, sds, lead=";\n" + self.f.line_indent(a))
                skip.extend([(a, key_p), (cr + 1, b)])
                continue
            self._shared_stmt(ctx, a, b, sds)
            skip.append((a, b))
        if self.opts.unroll:
            self._unroll_register_loops(fn)
            self._unroll_runtime_loops(fn)
        p = lb + 1
        if fn.name in proj.op_item:
            # see Project.op_item: the function obtains what it needs itself
            # (the whole nd_item from the free query, whose dimensionality the
            # analysis made that of every kernel reaching it, or its sub-group)
            # A constexpr function cannot define a variable of non-literal type
            # (before C++23): it spells the query at each use instead.
            if self._needs_nd_item(fn):
                D = proj.dims.get(fn.name, 3)
                if self._is_constexpr(fn):
                    ctx.item = self._item_expr[id(fn)] = f"cu2sycl::this_nd_item<{D}>()"
                else:
                    self.rw.insert_after(lb, f" const sycl::nd_item<{D}> {ctx.item} = cu2sycl::this_nd_item<{D}>();")
            elif self._uses_device_state(lb, rb):
                if self._is_constexpr(fn):
                    ctx.item = self._item_expr[id(fn)] = "cu2sycl::sg_item{}"
                else:
                    self.rw.insert_after(lb, f" const cu2sycl::sg_item {ctx.item}{{}};")
        init = fn.init_list()
        if init:                                     # constructor member-initializer list
            q = init[0]
            while q < init[1]:
                q = self._device_token(ctx, q)
        while p < rb:
            jumped = False
            for a, b in skip:
                if a <= p < b:
                    p = b
                    jumped = True
                    break
            if jumped:
                continue
            p = self._device_token(ctx, p)

    @property
    def _item_expr(self) -> dict[int, str]:
        """Functions (by id) whose item is the free-query expression itself."""
        if not hasattr(self, "_item_exprs"):
            self._item_exprs: dict[int, str] = {}
        return self._item_exprs

    def _is_constexpr(self, fn: Function) -> bool:
        f = self.f
        return any(f.t(x) in ("constexpr", "consteval") for x in range(fn.spec_start, fn.name_p))

    def _needs_nd_item(self, fn: Function) -> bool:
        """Does this definition of a function that queries its item itself
        (Project.op_item) need the whole nd_item: thread indices, barriers,
        cooperative groups, CUB collectives, work-group local memory, macros
        using those, or a call to a function taking the item as a parameter?
        (Only such bodies get the query: a constexpr function must not.)"""
        proj, f = self.proj, self.f
        if fn.name not in proj.self_nd:
            return False
        lb, rb = fn.body
        if any(sd.owner is fn for sd in self.unit.shared):
            return True

        def takes_item(n: str | None) -> bool:
            return n is not None and any(i.kind == "item" for i in proj.implicit_of(n))

        params = set(fn.param_names())
        macros = getattr(proj, "builtin_macros", set())
        for x in range(lb + 1, rb):
            s = f.t(x)
            if not f.is_ident(x):
                continue
            if s in INDEX_BUILTINS or s in GROUP_FUNCS or s in CG_FUNCS or s in macros:
                return True
            if proj.is_cub_block(f, x):
                return True
            if s != fn.name and (takes_item(s) or takes_item(proj.type_alias.get(s))):
                return True
            if s in params and f.t(x + 1) == "(" and takes_item("operator()"):
                return True
        return False

    def _uses_device_state(self, a: int, b: int, index_only: bool = False) -> bool:
        """Does the token range use thread-index / group (/ warp) builtins?"""
        f = self.f
        if index_only:
            return any(f.t(x) in INDEX_BUILTINS or f.t(x) in GROUP_FUNCS for x in range(a, b))
        return any(f.t(x) in INDEX_BUILTINS or f.t(x) in GROUP_FUNCS or f.t(x) in WARP_FUNCS
                   or f.t(x) in ("warpSize", "__syncthreads", "__syncwarp") for x in range(a, b))

    def _shadowed(self, ctx: Ctx, name: str) -> bool:
        """Does the function declare its own variable called `name`
        ('int warpSize = 32;')?"""
        fn = ctx.fn
        if fn is None or not fn.body:
            return False
        cache = self.__dict__.setdefault("_shadow_cache", {})
        key = (id(fn), name)
        if key not in cache:
            f = self.f
            lb, rb = fn.body
            cache[key] = any(f.t(x) == name and f.t(x + 1) in ("=", ";", "{", "(") and f.is_ident(x - 1)
                             and f.t(x - 1) not in ("return", "case", "else") for x in range(lb + 1, rb))
        return cache[key]

    def _lvalue_context(self, p: int) -> bool:
        """Is the expression starting at token p the operand of '&', 'sizeof',
        'decltype' or 'alignof', possibly through parentheses ('&(a[i])')?"""
        f = self.f
        q = p - 1
        while f.t(q) == "(":
            if f.t(q - 1) in ("sizeof", "decltype", "alignof"):
                return True
            q -= 1
        return f.t(q) == "&" and q < p - 1 or f.t(q) in ("sizeof", "alignof")

    def _ldg_params(self, fn: Function) -> set[str]:
        """Kernel parameters 'const T *__restrict__ p' (T arithmetic): nvcc reads
        them through the read-only data cache (ld.global.nc).  DPC++ cannot: the
        SYCL kernel's arguments are lambda captures, never noalias + readonly."""
        f = self.f
        out = set()
        for a, b in fn.param_ranges():
            toks = [f.t(x) for x in range(a, b)]
            if "=" in toks:
                toks = toks[:toks.index("=")]
            if toks.count("*") != 1 or "&" in toks or "[" in toks or "(" in toks:
                continue
            star = toks.index("*")
            after = toks[star + 1:]
            if len(after) != 2 or after[0] not in ("__restrict__", "__restrict"):
                continue
            base = [t for t in toks[:star] if t not in ("const", "volatile")]
            if "const" not in toks[:star] or "volatile" in toks or not base or \
                    any(t not in _LDG_TYPES for t in base):
                continue
            out.add(after[1])
        # the name must stay the parameter: no local redeclaration in the body
        lb, rb = fn.body
        for x in range(lb + 1, rb):
            if f.t(x) not in out or f.t(x + 1) not in ("=", ";", ",", "[", "{", "(", ")"):
                continue
            q, idents = x - 1, 0                  # 'T *p = ...' / 'for (const T* p : ...)'
            while f.t(q) in ("*", "&", "const", "::", "volatile") or \
                    (f.is_ident(q) and f.t(q) not in ("return", "case", "else", "sizeof", "delete")):
                idents += f.is_ident(q)
                q -= 1
            if idents and f.t(q) in (";", "{", "}", "(", ","):
                out.discard(f.t(x))
        return out

    def _ldg_derived(self, fn: Function, params: set[str]) -> tuple[set[str], dict[int, str], set[str]]:
        """Local pointer variables of kernel `fn` that only ever point into the
        read-only data of `params` ('const T* __restrict__' kernel parameters):

            const uint32_t* b_ptr = b_q_weight + qk * size_n + n;   // a walk
            ...  const int4* b_ptr4 = (int4*) b_ptr;  int4 w = *b_ptr4;  b_ptr += size_n;

        nvcc reads them with ld.global.nc (the kernel argument is noalias and
        readonly, and so is every pointer based on it); the SYCL kernel's
        arguments never are, so such reads are translated to cu2sycl::ldg too.
        A variable qualifies when it is declared once as a pointer to const,
        initialised and assigned only with '[cast] base [+|- int]...' where base
        is such a parameter or another qualifying variable, moved only with
        +=, -=, ++, --, and otherwise only read ('*v', 'v[i]', '*(v + i)') or
        compared.  Any other use (address taken, passed to a function, a cast
        whose result is not such a variable, ...) disqualifies it, and a
        parameter cast to a pointer that is not such a variable is not a base."""
        f = self.f
        if not params:
            return set(), {}, set()
        lb, rb = fn.body
        if any(f.t(x) == "const_cast" for x in range(lb + 1, rb)):
            return set(), {}, set(params)
        stop = {"return", "case", "else", "sizeof", "delete", "new", "goto", "throw"}
        bad_tail = {"?", ":", ",", "=", "<", ">", "<=", ">=", "==", "!=", "<<", ">>", "&", "|", "^",
                    "&&", "||", "!", "~", ";", "{", "}"} | _ASSIGN

        def type_paren(o: int) -> bool:
            # '(T)' / '(const U *)': a C-style cast, not a call or a grouping
            inner = [f.t(x) for x in range(o + 1, f.close_of(o))]
            return bool(inner) and all(t in ("*", "const", "::", "<", ">") or t.isidentifier() for t in inner) \
                and not (f.is_ident(o - 1) and f.t(o - 1) not in stop) and f.t(o - 1) not in (")", "]")

        def unary_star(p: int) -> bool:
            q = f.t(p - 1)
            if f.t(p) != "*":
                return False
            if q == ")" and (p - 1) in f.match:
                return type_paren(f.match[p - 1])        # '(float)*p'
            return not (f.is_ident(p - 1) and q not in stop) and f.kind(p - 1) is not K.NUMBER and q != "]"

        def expr_end(a: int) -> int:
            # end of an initializer / assignment right-hand side starting at a
            depth, x = 0, a
            while x < rb:
                s = f.t(x)
                if s in ("(", "[", "{"):
                    x = f.close_of(x) + 1
                    continue
                if s in (")", "]", "}") or (s in (";", ",") and depth == 0):
                    return x
                x += 1
            return x

        def derived(a: int, b: int, known: set[str]) -> int | None:
            """Token index of the base pointer when [a, b) is '[cast] base [+|- term]...'."""
            i = a
            while i < b:
                if f.t(i) == "(" and f.close_of(i) < b - 1:
                    inner = [f.t(x) for x in range(i + 1, f.close_of(i))]
                    if inner and "*" in inner and all(t in ("*", "const", "::", "<", ">") or t.isidentifier()
                                                      for t in inner):
                        i = f.close_of(i) + 1      # C-style cast to a pointer type
                        continue
                if f.t(i) in ("reinterpret_cast", "static_cast") and f.t(i + 1) == "<":
                    j = f.skip_angles(i + 1)
                    if f.t(j) == "(" and f.close_of(j) < b:
                        base = derived(j + 1, f.close_of(j), known)
                        if base is None:
                            return None
                        i = f.close_of(j) + 1
                        break
                    return None
                if f.t(i) == "(" and f.close_of(i) < b:
                    base = derived(i + 1, f.close_of(i), known)
                    if base is None:
                        return None
                    i = f.close_of(i) + 1
                    break
                if f.t(i) in known and f.t(i + 1) not in ("[", "(", ".", "->", "::"):
                    base, i = i, i + 1
                    break
                return None
            else:
                return None
            if i < b and f.t(i) not in ("+", "-"):
                return None
            x = i
            while x < b:
                s = f.t(x)
                if s in ("(", "["):
                    x = f.close_of(x) + 1
                    continue
                if s in bad_tail or s in known:
                    return None
                x += 1
            return base

        # every declaration of each name in the body; candidate 'const U *v = init;'
        ndecl: dict[str, int] = {}
        cands: dict[str, tuple[int, int, int]] = {}
        for x in range(lb + 1, rb):
            if not f.is_ident(x) or f.t(x + 1) not in ("=", ";", ",", "[", "{", "(", ")", ":"):
                continue
            q, toks = x - 1, []
            while f.t(q) in ("*", "&", "const", "::", "volatile") or (f.is_ident(q) and f.t(q) not in stop):
                toks.append(f.t(q))
                q -= 1
            if not any(t.isidentifier() and t not in ("const", "volatile") for t in toks) or \
                    f.t(q) not in (";", "{", "}", "(", ","):
                continue
            ndecl[f.t(x)] = ndecl.get(f.t(x), 0) + 1
            toks.reverse()
            if f.t(x + 1) == "=" and toks[-1] == "*" and toks.count("*") == 1 and "&" not in toks and \
                    "volatile" not in toks and "const" in toks[:-1] and f.t(q) != ",":
                end = expr_end(x + 2)
                if f.t(end) == ";":
                    cands[f.t(x)] = (x, x + 2, end)
        cands = {v: c for v, c in cands.items() if ndecl.get(v) == 1 and v not in params}
        seeds = set(params)
        known: set[str] = set()
        while True:
            # grow: variables whose initialiser is derived from the current set
            prev_known = None
            known = set(seeds)
            while prev_known != known:
                prev_known = set(known)
                for v, (_, a, b) in cands.items():
                    if v not in known and derived(a, b, known) is not None:
                        known.add(v)
            # validate every use against the current set; drop offenders and redo
            consumed: set[int] = set()
            reads: dict[int, str] = {}   # '*' / 'v' token -> 'deref' | 'index'
            for v, (_, a, b) in cands.items():
                if v in known:
                    base = derived(a, b, known)
                    if base is not None:
                        consumed.add(base)
            drop: set[str] = set()
            for x in range(lb + 1, rb):          # 'v = base + i': the base is a sanctioned use
                s = f.t(x)
                if s in known and s not in params and f.t(x + 1) == "=" and cands[s][0] != x and \
                        f.t(x - 1) not in (".", "->", "::"):
                    base = derived(x + 2, expr_end(x + 2), known)
                    if base is None:
                        drop.add(s)
                    else:
                        consumed.add(base)
            for x in range(lb + 1, rb):
                s = f.t(x)
                if s not in known or f.t(x - 1) in (".", "->", "::"):
                    continue
                if s in cands and cands[s][0] == x:
                    continue
                if s in params:
                    # a cast of the parameter must be consumed by a qualifying variable
                    if x not in consumed and (f.t(x - 1) == ")" or (f.t(x - 1) == "(" and f.t(x - 2) == ">")):
                        drop.add(s)
                    continue
                nxt, prv = f.t(x + 1), f.t(x - 1)
                if nxt == "=":
                    continue                     # checked above
                if nxt in ("+=", "-=", "++", "--") or prv in ("++", "--"):
                    continue
                if x in consumed:
                    continue
                if prv == "*" and unary_star(x - 1) and nxt not in ("[", "(", ".", "->") and \
                        nxt not in _ASSIGN and not self._lvalue_context(x - 1):
                    reads[x - 1] = "deref"
                    continue                     # '*v'
                if nxt == "[" and f.t(f.close_of(x + 1) + 1) not in _ASSIGN and prv != "&" and \
                        f.t(f.close_of(x + 1) + 1) not in ("[", ".", "->", "("):
                    reads[x] = "index"
                    continue                     # 'v[i]'
                if prv == "(" and unary_star(x - 2) and derived(x, f.close_of(x - 1), known) is not None and \
                        f.t(f.close_of(x - 1) + 1) not in _ASSIGN:
                    reads[x - 2] = "deref"
                    continue                     # '*(v + i)'
                if nxt in ("<", ">", "<=", ">=", "==", "!=") or prv in ("<", ">", "<=", ">=", "==", "!="):
                    continue                     # 'v < end'
                drop.add(s)
            if not drop:
                break
            seeds -= drop
            cands = {v: c for v, c in cands.items() if v not in drop}
        return known - params, reads, params - seeds

    def _unroll_register_loops(self, fn: Function) -> None:
        """nvcc fully unrolls small constant-trip loops, which keeps per-thread
        arrays indexed by the loop variable in registers.  DPC++ is less eager
        and spills such arrays to local memory, so those loops get an explicit
        '#pragma unroll' (the only loops touched: constant bounds and a local
        array subscripted by the induction variable)."""
        f = self.f
        lb, rb = fn.body
        consts = {tp.name for tp in fn.tparams}
        arrays: set[str] = set()
        for p in range(lb + 1, rb):
            t = f.t(p)
            if t == "constexpr" or (t == "const" and f.t(p + 1) in ("int", "unsigned", "size_t", "long")):
                q = p + 1
                while q < rb and f.t(q) not in ("=", ";"):
                    q += 1
                if f.t(q) == "=" and f.is_ident(q - 1):
                    consts.add(f.t(q - 1))
            # 'T name[N]' / 'T name[N][M]' declared in the body (not shared)
            if f.is_ident(p) and f.t(p + 1) == "[" and (f.is_ident(p - 1) or f.t(p - 1) == ">") \
                    and f.t(p - 1) not in ("return", "else", "case") and "__shared__" not in \
                    {f.t(x) for x in range(max(lb, p - 4), p)}:
                close = f.close_of(p + 1)
                while f.t(close + 1) == "[":
                    close = f.close_of(close + 1)
                if f.t(close + 1) in (";", ",", "=", ")"):
                    arrays.add(f.t(p))
        self._loop_consts = consts
        self._unrolled: set[int] = set()
        if not arrays:
            return

        def const_expr(a: int, b: int) -> bool:
            for x in range(a, b):
                t = f.t(x)
                if f.kind(x) is K.NUMBER or t in ("+", "-", "*", "/", "(", ")", "sizeof", "<<", ">>"):
                    continue
                if f.is_ident(x) and (t in consts or t.isupper() or f.t(x - 1) == "sizeof"
                                      or f.t(x - 1) == "(" and f.t(x - 2) == "sizeof"):
                    continue
                return False
            return True

        # locals bounded by a constant: 'int m_min = min(size_m - off, M);' --
        # a loop to such a bound has a constant maximum trip count, which nvcc
        # unrolls (guarding each copy) and LLVM unrolls under the pragma
        bounded: set[str] = set()
        for p in range(lb + 1, rb):
            if not (f.is_ident(p) and f.t(p + 1) == "=" and (f.is_ident(p - 1) or f.t(p - 1) == ",")):
                continue
            q = p + 2
            while f.t(q) in ("::", "std", "cu2sycl", "sycl") or (f.t(q + 1) == "::" and f.is_ident(q)):
                q += 1
            if f.t(q) not in ("min", "umin", "fminf") or f.t(q + 1) != "(":
                continue
            close = f.close_of(q + 1)
            if f.t(close + 1) != ";":
                continue
            args = f.split_commas(q + 2, close)
            if len(args) == 2 and any(const_expr(a, b) for a, b in args):
                bounded.add(f.t(p))

        for p in range(lb + 1, rb):
            if f.t(p) != "for" or f.t(p + 1) != "(":
                continue
            gap = f.text[f.tok(p - 1).end:f.tok(p).start]
            # (a commented-out '//#pragma unroll' is not an annotation)
            if "\n" not in gap or re.search(r"^[ \t]*#[ \t]*pragma", gap, re.M) or \
                    f.t(p - 1) in self._pragma_macros():
                continue                          # not first on its line, or annotated
            lp, rp = p + 1, f.close_of(p + 1)
            semis = [x for x in range(lp + 1, rp) if f.t(x) == ";" and not f.in_brackets(x, lp + 1, rp)]
            if len(semis) != 2:
                continue
            init, cond = (lp + 1, semis[0]), (semis[0] + 1, semis[1])
            eq = next((x for x in range(*init) if f.t(x) == "="), None)
            if eq is None or not f.is_ident(eq - 1) or not const_expr(eq + 1, init[1]):
                continue
            var = f.t(eq - 1)
            if f.t(cond[0]) != var or f.t(cond[0] + 1) not in ("<", "<="):
                continue
            if not const_expr(cond[0] + 2, cond[1]) and not (
                    cond[1] - cond[0] == 3 and f.t(cond[0] + 2) in bounded):
                continue
            # loop body: a statement or a block
            body_a = rp + 1
            body_b = f.close_of(body_a) + 1 if f.t(body_a) == "{" else next(
                (x + 1 for x in range(body_a, rb) if f.t(x) == ";"), rb)
            # like nvcc, only small loops: few iterations when the bound is a
            # literal, a short body, and no calls into user device functions.
            # The body budget is per loop, so a loop of 2-5 iterations may
            # have a longer body (nvcc fully unrolls those too).
            n = None
            if cond[1] - cond[0] == 3:
                bound = f.t(cond[0] + 2)
                n = None
                if f.kind(cond[0] + 2) is K.NUMBER:
                    try:
                        n = int(bound.rstrip("uUlL"), 0)
                    except ValueError:
                        n = None
                else:
                    n = self.proj.int_consts.get(bound)       # #define N 45 / const int N = 45
                if n is not None and n > 32:
                    continue
            def big_call(x):
                if f.t(x) not in self.proj.device_names or f.t(x + 1) != "(":
                    return False
                return any(d.body and d.body[1] - d.body[0] > 200 for d in self.proj.funcs.get(f.t(x), []))
            trips = None
            if n is not None:
                lo = f.t(eq + 1) if init[1] - eq == 2 and f.kind(eq + 1) is K.NUMBER else None
                try:
                    trips = n - int(lo.rstrip("uUlL"), 0) + (f.t(cond[0] + 1) == "<=") if lo else None
                except ValueError:
                    trips = None
            budget = max(400, 2400 // trips) if trips and trips > 0 else 400
            if body_b - body_a > budget or any(big_call(x) for x in range(body_a, body_b)):
                continue
            uses = any(f.t(x) in arrays and f.t(x + 1) == "[" and
                       var in {f.t(y) for y in range(x + 2, f.close_of(x + 1))}
                       for x in range(body_a, body_b))
            if uses:
                indent = gap[gap.rfind("\n") + 1:]
                self.rw.insert_before(p, "#pragma unroll\n" + indent)
                self._unrolled.add(p)

    def _pragma_before(self, p: int) -> bool:
        """A '#pragma' applies to the loop at sig index p: directly before it, or
        before the '#if' whose #else/#elif branch it starts (ggml:
        '#pragma unroll / #ifdef GGML_USE_HIP / for .. / #else / for ..')."""
        f = self.f
        start = f.tok(p).start
        gap = f.text[f.tok(p - 1).end:start]
        if re.search(r"^[ \t]*#[ \t]*pragma", gap, re.M):
            return True
        if not re.search(r"^[ \t]*#[ \t]*(else|elif)\b", gap, re.M):
            return False
        # the opening #if of this conditional: scan back keeping the nesting depth
        lines = f.text[:start].splitlines()
        depth = 0
        for i in range(len(lines) - 1, -1, -1):
            m = re.match(r"[ \t]*#[ \t]*(if|ifdef|ifndef|endif)\b", lines[i])
            if not m:
                continue
            if m.group(1) == "endif":
                depth += 1
            elif depth:
                depth -= 1
            else:
                j = i - 1
                while j >= 0 and not lines[j].strip():
                    j -= 1
                return j >= 0 and re.match(r"[ \t]*#[ \t]*pragma", lines[j]) is not None
        return False

    _RUNTIME_UNROLL = 4
    def _unroll_runtime_loops(self, fn: Function) -> None:
        """nvcc runtime-unrolls small innermost counted loops with a run-time trip
        count by 4 (and a remainder loop); LLVM's NVPTX heuristics stop at 2 or 1.
        Such loops ('for (j = 0; j < n; j++)' over particles) get
        '#pragma unroll 4'.  Only innermost loops stepping by 1 with no annotation,
        no early exits and a short body are touched."""
        f = self.f
        lb, rb = fn.body
        consts = getattr(self, "_loop_consts", set())     # template / const / constexpr names
        for p in range(lb + 1, rb):
            if f.t(p) != "for" or f.t(p + 1) != "(" or p in getattr(self, "_unrolled", ()):
                continue
            gap = f.text[f.tok(p - 1).end:f.tok(p).start]
            if "\n" not in gap or self._pragma_before(p) or f.t(p - 1) in self._pragma_macros():
                continue                          # annotated (also through a pragma macro)
            lp, rp = p + 1, f.close_of(p + 1)
            semis = [x for x in range(lp + 1, rp) if f.t(x) == ";" and not f.in_brackets(x, lp + 1, rp)]
            if len(semis) != 2:
                continue
            init, cond, step = (lp + 1, semis[0]), (semis[0] + 1, semis[1]), (semis[1] + 1, rp)
            eq = next((x for x in range(*init) if f.t(x) == "="), None)
            if eq is None or not f.is_ident(eq - 1):
                continue
            var = f.t(eq - 1)
            if f.t(cond[0]) != var or f.t(cond[0] + 1) not in ("<", "<=", "!="):
                continue
            # the bound must be a run-time value (constant trips are LLVM's to unroll)
            if all(f.kind(x) is K.NUMBER or f.t(x) in ("+", "-", "*", "/", "(", ")") or
                   (f.is_ident(x) and (f.t(x).isupper() or f.t(x) in self.proj.int_consts or f.t(x) in consts))
                   or f.t(x) == "sizeof" or f.t(x - 1) == "sizeof"
                   for x in range(cond[0] + 2, cond[1])):
                continue
            st = [f.t(x) for x in range(*step)]
            if st not in ([var, "++"], ["++", var], [var, "+=", "1"]):
                continue
            body_a = rp + 1
            if f.t(body_a) != "{":
                continue
            body_b = f.close_of(body_a) + 1
            if body_b - body_a > 300:
                continue
            body = {f.t(x) for x in range(body_a, body_b)}
            if body & {"for", "while", "do", "break", "return", "goto", "continue", "__syncthreads",
                       "__syncwarp", "asm", "switch"}:
                continue
            if any(f.t(x) in self.proj.device_names and f.t(x + 1) == "(" for x in range(body_a, body_b)):
                continue                          # calls into user device code: size unknown
            if any(f.t(x) == var and f.t(x + 1) in ("=", "+=", "-=", "++", "--") or
                   f.t(x) in ("++", "--") and f.t(x + 1) == var for x in range(body_a, body_b)):
                continue                          # the body changes the induction variable
            indent = gap[gap.rfind("\n") + 1:]
            self.rw.insert_before(p, f"#pragma unroll {self._RUNTIME_UNROLL}\n" + indent)

    def _pragma_macros(self) -> set[str]:
        """Project macros expanding to a pragma ('#define UNROLL #pragma unroll',
        '_Pragma("unroll")'): a loop they annotate gets no second '#pragma unroll'
        (clang rejects duplicate loop directives)."""
        s = getattr(self.proj, "_pragma_macro_names", None)
        if s is None:
            s = set()
            for u in self.proj.units:
                for m in re.finditer(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)[ \t]+(?:#[ \t]*pragma|_Pragma)\b",
                                     u.file.text, re.M):
                    s.add(m.group(1))
            self.proj._pragma_macro_names = s
        return s

    def _shared_stmt(self, ctx: Ctx, a: int, b: int, sds: list[SharedDecl], lead: str = "") -> None:
        out = []
        for sd in sds:
            if sd.is_extern:
                vol = "volatile " if sd.is_volatile else ""
                # an array (of unknown bound), as in CUDA: 'reinterpret_cast<T&>(smem)'
                # must alias the shared memory, not a local pointer variable
                dims = "".join(f"[{d}]" for d in sd.dims) if sd.dims else "[]"
                out.append(f"{vol}{sd.type_text} (&{sd.name}){dims} = "
                           f"*reinterpret_cast<{vol}{sd.type_text} (*){dims}>(cu2sycl::smem_base(dyn_smem));")
            elif sd.key in self.proj.hoisted:
                continue
            else:
                vol = "volatile " if sd.is_volatile else ""
                dims = "".join(f"[{d}]" for d in sd.dims)
                if sd.align:
                    # 'alignas(16) float s[..]': the alignment rides on a wrapper type
                    st = f"cu2sycl_aligned_{sd.name}"
                    out.append(f"struct alignas({sd.align}) {st} {{ {sd.type_text} v{dims}; }};")
                    ref = f"(&{sd.name}){dims}" if dims else f"&{sd.name}"
                    out.append(f"{vol}{sd.type_text} {ref} = "
                               f"{EXT_LOCAL}<{st}>({ctx.item}.get_group())->v;")
                else:
                    # 'volatile T *p[8]': volatile qualifies the pointee, so the
                    # allocation's element type carries it too (a reference to an
                    # array of pointers to volatile T cannot bind to T *[8])
                    avol = vol if "*" in sd.type_text else ""
                    if dims:
                        out.append(f"{vol}{sd.type_text} (&{sd.name}){dims} = "
                                   f"*{EXT_LOCAL}<{avol}{sd.type_text}{dims}>({ctx.item}.get_group());")
                    else:
                        out.append(f"{vol}{sd.type_text}& {sd.name} = "
                                   f"*{EXT_LOCAL}<{avol}{sd.type_text}>({ctx.item}.get_group());")
        indent = self.f.line_indent(a)
        text = ("\n" + indent).join(out)
        self.rw.replace(a, b, lead + text if out else ";" if lead else text)
        if not out and not lead:
            self._remove_line_if_empty(a, b)

    def _remove_line_if_empty(self, a: int, b: int) -> None:
        """If [a, b) occupies whole lines, also drop the line break."""
        f = self.f
        start = f.tok(a).start
        end = f.tok(b - 1).end
        ls = f.text.rfind("\n", 0, start) + 1
        le = f.text.find("\n", end)
        if f.text[ls:start].strip() == "" and (le == -1 or f.text[end:le].strip() == ""):
            if not hasattr(self.rw, "drop_line_after"):
                self.rw.drop_line_after = set()
                self.rw.drop_line_before = set()
            self.rw.drop_line_after.add(b - 1)
            self.rw.drop_line_before.add(a)

    def _function_value_arg(self, ctx: Ctx, p: int) -> bool:
        """A device function passed by qualified name as a call argument
        ('explode(Op::fma, a, b)', 'apply(ns::helper, x)'): the callee calls it
        through a function-pointer parameter, which SYCL device code rejects
        even when inlining would resolve it.  The name becomes a forwarding
        generic lambda (a distinct type per function, so the call is direct;
        a captureless one still converts to a function pointer), which also
        passes the function's implicit arguments."""
        f, proj, fn = self.f, self.proj, ctx.fn
        s = f.t(p)
        if s not in proj.device_names or f.t(p + 1) not in (",", ")") or s in proj.ctor_names \
                or any(d.is_kernel or not d.is_device_code for d in proj.funcs.get(s, [])):
            return False
        if any(s in t.pointees for t in getattr(proj, "fnptr_types", [])):
            return False                       # a typed function pointer's target (see fnptr)
        q = p
        while f.t(q - 1) == "::" and f.is_ident(q - 2):
            q -= 2
        if f.t(q - 1) == "::" or q == p:
            # '::f' / 'C<T>::f' are left alone, and so are unqualified names: a
            # name like 'x' or 'shape' passed as an argument is far more often a
            # same-named local (lambda parameters included) than a function
            return False
        if f.t(q - 1) not in ("(", ","):
            return False
        # the enclosing parenthesis must be a call's argument list
        lo = fn.body[0] if fn.body else fn.lparen
        open_p = q - 1
        while open_p > lo and not (f.t(open_p) == "(" and f.close_of(open_p) > p):
            open_p -= 1
        before = f.t(open_p - 1)
        if f.t(open_p) != "(" or not (f.is_ident(open_p - 1) or before == ">") or before in (
                "if", "while", "for", "switch", "return", "sizeof", "decltype", "alignof", "noexcept",
                "static_assert", "catch", "__attribute__"):
            return False
        imps = proj.implicit_of(s)
        extra = "".join(", " + self._imp_arg(fn, i) for i in imps)
        self.rw.insert_before(q, f"[{'&' if imps else ''}](auto&&... cu2sycl_fa) -> decltype(auto) {{ return ")
        self.rw.insert_after(p, f"(static_cast<decltype(cu2sycl_fa)&&>(cu2sycl_fa)...{extra}); }}")
        return True

    def _locals_or_empty(self) -> set[str]:
        return getattr(self, "_locals", None) or set()

    def _index3(self, ctx: Ctx, builtin: str) -> str:
        """threadIdx / blockIdx / blockDim / gridDim as a dim3 value."""
        return "dim3(" + ", ".join(self._index(ctx, builtin, c) for c in ("x", "y", "z")) + ")"

    def _index(self, ctx: Ctx, builtin: str, comp: str) -> str:
        c = COMPONENT[comp]
        d = ctx.dims
        if c >= d:
            return "0u" if builtin in ("threadIdx", "blockIdx") else "1u"
        dim = d - 1 - c
        e = f"{ctx.item}.{INDEX_BUILTINS[builtin]}({dim})"
        return f"unsigned({e})" if self.opts.index_type == "faithful" else e

    def _try_peephole(self, ctx: Ctx, p: int) -> tuple[int, str] | None:
        """Recognise blockIdx.c*blockDim.c+threadIdx.c (any operand order,
        optional parentheses) and gridDim.c*blockDim.c."""
        if not self.opts.peephole:
            return None
        f = self.f
        toks = []
        q = p
        while q < len(f.sig) and len(toks) < 15:
            toks.append(f.t(q))
            q += 1
        s = " ".join(toks)
        bi = r"(blockIdx|blockDim) \. ([xyz])"
        for pat, kind in (
            (r"^\(? ?(blockIdx|blockDim) \. ([xyz]) \* (blockIdx|blockDim) \. \2 \)? ?\+ threadIdx \. \2", "gid"),
            (r"^threadIdx \. ([xyz]) \+ \(? ?(blockIdx|blockDim) \. \1 \* (blockIdx|blockDim) \. \1 \)?", "gid2"),
            (r"^(gridDim|blockDim) \. ([xyz]) \* (gridDim|blockDim) \. \2", "grange"),
        ):
            m = re.match(pat, s)
            if not m:
                continue
            g = m.groups()
            if kind == "gid":
                if {g[0], g[2]} != {"blockIdx", "blockDim"}:
                    continue
                comp = g[1]
                if m.group(0).startswith("(") != m.group(0).replace(" ", "").split("+")[0].endswith(")"):
                    continue
            elif kind == "gid2":
                if {g[1], g[2]} != {"blockIdx", "blockDim"}:
                    continue
                comp = g[0]
                txt = m.group(0)
                if txt.count("(") != txt.count(")"):
                    continue
            else:
                if {g[0], g[2]} != {"gridDim", "blockDim"}:
                    continue
                comp = g[1]
            ntok = len(m.group(0).split())
            end = p + ntok
            prev = f.t(p - 1)
            nxt = f.t(end)
            wide = False
            if prev == ")" and (p - 1) in f.match:
                inner = f.compact(f.match[p - 1] + 1, p - 1)
                if inner in ("size_t", "long", "long long", "unsigned long", "unsigned long long",
                             "int64_t", "uint64_t", "ptrdiff_t", "std::size_t", "long int"):
                    # '(size_t)blockIdx.x * blockDim.x + ...' is computed in 64 bits,
                    # which is exactly the native size_t global id.
                    wide = True
                    prev = f.t(f.match[p - 1] - 1)
            if prev in ("*", "/", "%", "-", ".", "->", "~", "!", ")", "&", "<<", ">>") or \
               nxt in ("*", "/", "%", "[", "(", ".", "->", "++", "--"):
                continue
            if kind == "grange" and prev == "+":
                pass
            c = COMPONENT[comp]
            if c >= ctx.dims:
                continue
            dim = ctx.dims - 1 - c
            meth = "get_global_range" if kind == "grange" else "get_global_id"
            e = f"{ctx.item}.{meth}({dim})"
            return end, (f"unsigned({e})" if self.opts.index_type == "faithful" and not wide else e)
        return None

    def _device_token(self, ctx: Ctx, p: int) -> int:
        f, rw, proj = self.f, self.rw, self.proj
        s = f.t(p)
        if s in ("blockIdx", "blockDim", "threadIdx", "gridDim", "(") and f.t(p - 1) not in (".", "->", "::"):
            r = self._try_peephole(ctx, p)
            if r is not None:
                end, text = r
                rw.replace(p, end, text)
                return end
        if s == "<<" and f.t(p + 1) == "<" and f.adjacent(p, p + 1):
            self.diags.error(f, p, "DYN-PARALLELISM", "kernel launch from device code (dynamic parallelism) is not supported in SYCL")
            return p + 1
        if ctx.ldg_reads.get(p) == "deref":
            # '*v' / '*(v + i)' with v a walk over a read-only parameter: ld.global.nc, as nvcc
            a, b = (p + 2, f.close_of(p + 1)) if f.t(p + 1) == "(" else (p + 1, p + 2)
            end = b + 1 if f.t(p + 1) == "(" else b
            rw.replace(p, end, lambda r, a=a, b=b: f"cu2sycl::ldg({r(a, b)})")
            return p + 1
        if ctx.ldg_reads.get(p) == "index":
            close = f.close_of(p + 1)
            rw.replace(p, close + 1, lambda r, p=p, close=close: f"cu2sycl::ldg(&{r(p, close + 1)})")
            return p + 1
        if not f.is_ident(p):
            return p + 1
        if f.t(p + 1) == "::" and ctx.fn is not None and f.t(p - 1) not in ("::", ".", "->"):
            e = p
            while f.t(e + 1) == "::" and f.is_ident(e + 2):
                e += 2
            if e > p and ns_symbol(proj.globals, f, e) is not None and \
                    any(i.key == f"sym:{f.t(e)}" for i in proj.implicit_of(ctx.fn.name)):
                # 'cfg::c_n' in device code: the implicit parameter carrying the symbol
                rw.replace(p, e + 1, f.t(e))
                return e + 1
        if s == "reinterpret_cast" and f.t(p + 1) == "<":
            self._vector_load(p)
            return p + 1
        if s in ASM_KEYWORDS and f.t(p - 1) not in (".", "->", "::"):
            q = inline_asm.asm_paren(f, p)
            if q is not None:
                inline_asm.guard(rw, f, p, q)
                if not getattr(self, "_asm_noted", False):
                    self._asm_noted = True
                    self.diags.warn(f, p, "INLINE-PTX",
                                    "inline PTX is kept verbatim (CU2SYCL_DEVICE_ASM): it is compiled only for "
                                    "NVIDIA GPUs (DPC++ CUDA backend); on other SYCL devices the statement traps")
                return q + 1                         # operand expressions are translated as usual
        if s in ctx.ldg_params and f.t(p + 1) == "[" and f.t(p - 1) not in (".", "->", "::", "&") \
                and not self._lvalue_context(p):
            close = f.close_of(p + 1)
            if f.t(close + 1) not in ("[", ".", "->", "(") and f.t(close + 1) not in _ASSIGN:
                # a read (the pointee is const): through the read-only data cache, as nvcc does
                rw.replace(p, close + 1, lambda r, p=p, close=close: f"cu2sycl::ldg(&{r(p, close + 1)})")
                return p + 1
        if f.t(p + 1) == "<" and ctx.fn is not None and f.t(p - 1) not in (".", "->", "::"):
            g = proj.globals.get(s)
            if g is not None and g.tparams:
                # 'v<T>[i]' -> the implicit parameter carrying that instantiation
                end = f.skip_angles(p + 1)
                key = f"sym:{s}<{f.compact(p + 2, end - 1)}>"
                imp = next((i for i in proj.implicit_of(ctx.fn.name) if i.key == key), None)
                if imp is not None:
                    rw.replace(p, end, imp.param_name(ctx.fn.qualname))
                    return end
        if ctx.fn is not None and self._function_value_arg(ctx, p):
            return p + 1
        ct = getattr(proj, "fnptr_calls", {}).get((f, p)) if ctx.fn is not None else None
        if ct is not None and proj.implicit_of(ct.node):     # call through a device function pointer
            extra = ", ".join(self._imp_arg(ctx.fn, i) for i in proj.implicit_of(ct.node))
            rw.insert_before(ct.rparen, extra if ct.empty else ", " + extra)
            return p + 1
        if s == "cooperative_groups":
            rw.replace(p, p + 1, "cu2sycl::cg")
            return p + 1
        if s in ("reduce", "inclusive_scan", "exclusive_scan") and f.t(p - 1) == "::" and \
                f.t(p - 2) in ("cg", "cooperative_groups") and f.t(p + 1) == "(":
            cp = call_parts(f, p)
            if cp and len(cp[2]) >= 3:
                a3, b3 = cp[2][-1]
                if b3 - a3 == 1 and f.t(a3) in proj.device_names:
                    # a plain device function as the operator would be called through a
                    # function pointer, which SYCL device code cannot do
                    rw.replace(a3, b3, f"[](auto a_, auto b_) {{ return {f.t(a3)}(a_, b_); }}")
        if s == "thread_block" and f.t(p + 1) != "<" and f.t(p - 1) == "::":
            lin = ctx.fn is not None and ctx.fn.name in self.proj.linear
            rw.replace(p, p + 1, f"thread_block<{ctx.dims}, cu2sycl::warp_item<{ctx.dims}>>" if lin
                       else f"thread_block<{ctx.dims}>")
            return p + 1
        if s == "this_thread_block" and f.t(p + 1) == "(" and f.t(p + 2) == ")":
            rw.insert_before(p + 2, ctx.item)
            return p + 3
        if s in ("this_grid", "grid_group") and f.t(p - 1) == "::":
            self.diags.warn(f, p, "COOP-GRID", f"cooperative_groups::{s}: thread_rank()/size() work, but "
                            "grid-wide sync() has no SYCL 2020 equivalent and traps at run time")
            if s == "this_grid" and f.t(p + 1) == "(" and f.t(p + 2) == ")":
                rw.insert_before(p + 2, ctx.item)
                return p + 3
            return p + 1
        member_targs = f.t(p + 1) == "<" and f.t(p - 1) in (".", "->") and f.t(f.skip_angles(p + 1)) == "("
        if (f.t(p + 1) == "(" or member_targs or
                f.t(p + 1) == "<" and f.t(p - 1) == "::" and call_parts(f, p)) and s in proj.implicits and (
                (f.t(p - 1) == "::" and qualifier(f, p) and
                 any(d.qualname.endswith(f"{qualifier(f, p)}::{s}") for d in proj.funcs.get(s, [])))
                or (global_scope(f, p) and s in proj.device_names)
                or (f.t(p - 1) in (".", "->", "::") and proj.member_call(s, f.t(p - 1)))):
            # 'ns::helper(...)', '::helper(...)', 'obj.member(...)', 'Alias::member(...)'
            cp = call_parts(f, p)
            if cp and ctx.fn is not None and proj.implicit_of(s):
                lp, rp, args = cp
                extra = ", ".join(self._imp_arg(ctx.fn, i) for i in proj.implicit_of(s))
                k = self._first_default(s)
                omitted = self._omitted_builtin_defaults(ctx, s, len(args))
                if k is not None and k < len(args):
                    rw.insert_before(args[k][0], extra + ", ")
                    if omitted:
                        rw.insert_before(rp, omitted)
                else:
                    rw.insert_before(rp, (", " if args else "") + extra + omitted)
            return p + 1
        if proj.is_cub_block(f, p):
            self._cub_ctor(ctx, p)
            return p + 1
        if s in TYPE_MAP and f.t(p + 1) == "::" and f.t(p + 2) in TYPE_MAP and f.t(p - 1) != "::":
            rw.replace(p, p + 2, "")
            return p + 2
        if self._trailing_return_type(p) and s in TYPE_MAP:
            rw.replace(p, p + 1, self._type_text(p, s))
            return p + 1
        if f.t(p - 1) in (".", "->") or (f.t(p - 1) == "::" and f.t(p - 2) not in ("",)) and \
                not ((s in ("abs", "fabs") or s in MATH_F and s.endswith("f")) and f.t(p - 2) == "std"
                     and f.t(p - 3) != "::" and f.t(p + 1) == "("):
            return p + 1
        if s in INDEX_BUILTINS and f.t(p + 1) == "." and f.t(p + 2) in COMPONENT:
            rw.replace(p, p + 3, self._index(ctx, s, f.t(p + 2)))
            return p + 3
        if s in INDEX_BUILTINS and f.t(p + 1) != "." and s not in self._locals_or_empty():
            # the whole builtin as a value ('const dim3 tid = threadIdx')
            rw.replace(p, p + 1, self._index3(ctx, s))
            return p + 1
        if s == "warpSize" and not self._shadowed(ctx, s):
            rw.replace(p, p + 1, str(self.opts.sg_size))
            return p + 1
        if s in TYPE_MAP:
            rw.replace(p, p + 1, self._type_text(p, s))
            return p + 1
        alias_cls = proj.type_alias.get(s)
        if alias_cls in proj.ctor_names and proj.implicit_of(alias_cls) and ctx.fn is not None and \
                f.t(p - 1) not in (".", "->", "::"):
            extra = ", ".join(self._imp_arg(ctx.fn, i) for i in proj.implicit_of(alias_cls))
            if f.t(p + 1) == "(":                                       # 'Alias(args)'
                close = f.close_of(p + 1)
                rw.insert_before(close, (", " if close > p + 2 else "") + extra)
                return p + 1
            if f.is_ident(p + 1) and f.t(p + 2) in ("(", "{"):
                close = f.close_of(p + 2)
                rw.insert_before(close, (", " if close > p + 3 else "") + extra)
                return p + 1
            if f.is_ident(p + 1) and f.t(p + 2) == ";":
                rw.insert_after(p + 1, f"({extra})")
                return p + 1
        if s in proj.ctor_names and f.is_ident(p + 1) and f.t(p + 2) == ";" and ctx.fn is not None \
                and proj.implicit_of(s) and f.t(p - 1) not in (".", "->", "::"):
            extra = ", ".join(self._imp_arg(ctx.fn, i) for i in proj.implicit_of(s))
            rw.insert_after(p + 1, f"({extra})")                       # 'B b;' -> 'B b(item);'
            return p + 1
        if s in proj.ctor_names and f.is_ident(p + 1) and f.t(p + 2) in ("(", "{") and ctx.fn is not None \
                and proj.implicit_of(s):
            close = f.close_of(p + 2)                                   # 'Local l(p);'
            extra = ", ".join(self._imp_arg(ctx.fn, i) for i in proj.implicit_of(s))
            rw.insert_before(close, (", " if close > p + 3 else "") + extra)
            return p + 1
        if s in proj.ctor_names and f.t(p + 1) == "<" and ctx.fn is not None and proj.implicit_of(s) \
                and f.t(p - 1) not in (".", "->", "::"):
            q = f.skip_angles(p + 1)                                    # class template: 'L<T> l(p);'
            if f.t(q - 1) in (">", ">>"):
                extra = ", ".join(self._imp_arg(ctx.fn, i) for i in proj.implicit_of(s))
                if f.is_ident(q) and f.t(q + 1) in ("(", "{"):
                    close = f.close_of(q + 1)
                    rw.insert_before(close, (", " if close > q + 2 else "") + extra)
                elif f.is_ident(q) and f.t(q + 1) == ";":
                    rw.insert_after(q, f"({extra})")
                elif f.t(q) == "(":                                     # temporary 'L<T>(p)'
                    close = f.close_of(q)
                    rw.insert_before(close, (", " if close > q + 1 else "") + extra)
            return p + 1
        if f.t(p + 1) == "(" and ctx.fn is not None and s in ctx.fn.param_names() \
                and "operator()" in proj.device_names and proj.implicit_of("operator()"):
            close = f.close_of(p + 1)                                   # functor parameter call
            extra = ", ".join(self._imp_arg(ctx.fn, i) for i in proj.implicit_of("operator()"))
            rw.insert_before(close, (", " if close > p + 2 else "") + extra)
            return p + 1
        cp = call_parts(f, p) if f.t(p + 1) in ("(", "<") else None
        if cp is None:
            return p + 1
        lp, rp, args = cp
        A = lambda i: (lambda r: r(*args[i]))  # noqa: E731
        item = ctx.item
        if s in GROUP_FUNCS:
            g = f"{item}.get_group()"
            if s in ("__syncthreads", "__barrier_sync"):
                rw.replace(p, rp + 1, f"sycl::group_barrier({g})")
            elif s == "__syncthreads_count":
                rw.replace(p, rp + 1, lambda r: f"sycl::reduce_over_group({g}, ({r(*args[0])}) ? 1 : 0, sycl::plus<int>())")
            elif s == "__syncthreads_and":
                rw.replace(p, rp + 1, lambda r: f"sycl::all_of_group({g}, {r(*args[0])})")
            elif s == "__syncthreads_or":
                rw.replace(p, rp + 1, lambda r: f"sycl::any_of_group({g}, {r(*args[0])})")
            return lp
        if s in WARP_FUNCS:
            self._warp(ctx, p, s, lp, rp, args)
            return lp
        base = s
        scope = None
        for suf, sc in ATOMIC_SCOPES.items():
            if suf and s.endswith(suf) and s[: -len(suf)] in ATOMICS:
                base, scope = s[: -len(suf)], sc
        if base in ATOMICS and len(args) >= 2:
            addr = f.text_of(*args[0])
            root = re.match(r"\s*&?\s*\(?\s*([A-Za-z_]\w*)", addr)
            local = bool(root and root.group(1) in ctx.shared_names)
            tmpl = ""
            if local and not scope:
                scope = "sycl::memory_scope::work_group"     # shared memory is block-visible only
            if local or scope:
                tmpl = f"<{LOCAL_AS if local else GENERIC_AS}" + (f", {scope}" if scope else "") + ">"
            name = ATOMICS[base]
            rw.replace(p, lp, f"cu2sycl::{name}{tmpl}")
            return lp
        if s.startswith("__nv_atomic_"):
            # CUDA 12 scoped/ordered atomic builtins -> cu2sycl::nv_atomic_* (sycl::atomic_ref)
            if s[len("__nv_atomic_"):] in NV_ATOMICS:
                rw.replace(p, p + 1, f"cu2sycl::nv_atomic_{s[len('__nv_atomic_'):]}")
            else:
                self.diags.warn(f, p, "UNSUPPORTED-API", f"CUDA atomic builtin '{s}' is not translated")
            return lp
        if s in FENCES:
            rw.replace(p, rp + 1, FENCES[s])
            return rp + 1
        if self.opts.fast_math and s + "f" in FAST_MATH and ctx.device and ctx.env is not None and args \
                and f.t(p - 1) not in (".", "->") and (f.t(p - 1) != "::" or f.t(p - 2) == "std") \
                and s not in proj.device_names and s not in proj.user_macros \
                and all((lambda t: t is not None and not t.ptr and t.scalar_kind == "float")(ctx.env.infer(a, b))
                        for a, b in args):
            # nvcc -use_fast_math also turns the float overloads 'sin(x)', 'exp(x)'
            # (CUDA's math_functions.hpp forwards them to sinf, expf) into intrinsics
            s = s + "f"
        if self.opts.fast_math and s in FAST_MATH and f.t(p - 1) not in (".", "->") and \
                (f.t(p - 1) != "::" or f.t(p - 2) == "std"):
            # nvcc -use_fast_math: these become their intrinsic versions
            if f.t(p - 1) == "::":
                rw.replace(p - 2, p, "")
            s = FAST_MATH[s]
        if s in NVMATH and not s.startswith("__") and (s in proj.device_names or s in proj.user_macros):
            pass                                  # the program's own 'j0' / 'normcdf'
        elif s in NVMATH and f.t(p - 1) != "::" and len(args) == NVMATH[s].count("{") - NVMATH[s].count("{{"):
            rw.replace(p, rp + 1, lambda r, tmpl=NVMATH[s]: tmpl.format(*[r(a, b) for a, b in args]))
            return lp
        if s in INTRINSICS:
            tmpl = INTRINSICS[s]
            nargs = len(set(re.findall(r"\{(\d)\}", tmpl)))
            if len(args) < nargs:
                return lp
            if s.startswith("__ld") and s != "__ldg":
                arg = f.text_of(*args[0]).strip()
                a0, b0 = args[0]
                if f.t(a0) == "&" and all(f.t(x) not in ("+", "-", "*", "/", "?", "<<", ">>")
                                          or self._inside_brackets(x, a0, b0) for x in range(a0 + 1, b0)):
                    rw.replace(p, rp + 1, lambda r, a0=a0, b0=b0: r(a0 + 1, b0))
                    return lp
            if s == "rsqrtf" and len(args) == 1 and ctx.env is not None:
                t = ctx.env.infer(*args[0])
                if t is None or t.ptr or t.scalar_kind != "float":
                    # an integer (or double) argument: sycl::rsqrt has no such overload;
                    # rsqrtf converts it to float
                    tmpl = "sycl::rsqrt(static_cast<float>({0}))"
            rw.replace(p, rp + 1, lambda r, tmpl=tmpl: tmpl.format(*[r(a, b) for a, b in args]))
            return lp
        if s in ("min", "max") and f.t(p - 1) != "::" and len(args) == 2 and not _macro_visible(proj, f, s)                 and not _free_function(proj, s, ctx.fn):
            rw.replace(p, p + 1, f"cu2sycl::{s}")
            return lp
        if s in ("pow", "powf") and len(args) == 2 and all(b - a == 1 and f.kind(a) is K.NUMBER for a, b in args):
            folded = fold_pow(f.t(args[0][0]), f.t(args[1][0]), s == "powf")
            if folded is not None:
                rw.replace(p, rp + 1, folded)
                return rp + 1
        if s in ("abs", "fabs") and len(args) == 1 and ctx.device and ctx.env is not None \
                and s not in proj.device_names and s not in proj.user_macros \
                and (f.t(p - 1) != "::" or (f.t(p - 2) == "std" and f.t(p - 3) != "::")):
            # DPC++ lowers C/C++ library fabs and floating-point abs in device code
            # to compare, negate and select (wrong for -0.0); sycl::fabs is abs.f32
            t = ctx.env.infer(*args[0])
            kind = t.scalar_kind if t is not None else None
            a0 = p - 2 if f.t(p - 1) == "::" else p
            if kind in ("float", "double"):
                rw.replace(a0, rp + 1, lambda r: f"sycl::fabs({r(*args[0])})")
            elif t is None or (not t.ptr and kind is None and not VEC_RE.match(t.base or "")):
                rw.replace(a0, rp + 1, lambda r, s=s: f"cu2sycl::{s}_any({r(*args[0])})")
            elif s == "fabs" and a0 == p:
                return p + 1                        # integer argument: (double) overload, leave it
            return lp
        if s in MATH_F and s.endswith("f") and f.t(p - 1) == "::" and f.t(p - 2) == "std" \
                and f.t(p - 3) != "::" and s not in proj.device_names and s not in proj.user_macros:
            # 'std::log10f': the C name, which only CUDA's math headers put in std
            rw.replace(p - 2, p, "")
            if ctx.env is not None and args:
                self._math(ctx, p, s, lp, rp, args)
                return lp
            return p + 1
        if (s in MATH_F or s in MATH_D) and f.t(p - 1) != "::" and ctx.env is not None \
                and s not in proj.device_names and s not in proj.user_macros and args:
            self._math(ctx, p, s, lp, rp, args)
            return lp
        if s == "printf" and f.t(p - 1) != "::":
            rw.replace(p, p + 1, "sycl::ext::oneapi::experimental::printf")
            return lp
        if s in proj.device_names and s in proj.implicits and f.t(p - 1) != "::" and \
                (ctx.fn is None or s not in proj.local_callables(ctx.fn)):
            callee_imps = proj.implicit_of(s)
            if callee_imps and ctx.fn is not None:
                extra = ", ".join(self._imp_arg(ctx.fn, i) for i in callee_imps)
                k = self._first_default(s)
                omitted = self._omitted_builtin_defaults(ctx, s, len(args))
                if k is not None and k < len(args):
                    rw.insert_before(args[k][0], extra + ", ")
                    if omitted:
                        rw.insert_before(rp, omitted)
                else:
                    rw.insert_before(rp, (", " if args else "") + extra + omitted)
            return lp
        if s in PDL_DEVICE_NOOPS and not args and f.t(p - 1) not in (".", "->", "::"):
            # programmatic dependent launch: kernels on a SYCL in-order queue
            # already run after their predecessor, so both are no-ops
            rw.replace(p, rp + 1, "((void)0)")
            return rp + 1
        if s.startswith("cuda") and s not in TYPE_MAP:
            self.diags.warn(f, p, "DEVICE-API", f"CUDA runtime call '{s}' in device code is not supported")
        return lp

    def _ret_types(self) -> dict[str, Ty]:
        if not hasattr(self.proj, "ret_types"):
            rt: dict[str, Ty] = {}
            for name, fns in self.proj.funcs.items():
                for fn in fns:
                    ff = fn.file
                    toks = [ff.t(x) for x in range(fn.spec_start, fn.name_p)
                            if ff.t(x) not in ("inline", "static", "__forceinline__", "__device__",
                                               "__host__", "__global__", "__inline__", "constexpr")]
                    ptr = toks.count("*")
                    base = _norm_base([t for t in toks if t != "*"])
                    if base:
                        rt[name] = Ty(base, ptr)
            self.proj.ret_types = rt
        return self.proj.ret_types

    def _math(self, ctx: Ctx, p: int, s: str, lp: int, rp: int, args) -> None:
        """expf(x) -> sycl::exp(x) when all argument types are provably right."""
        f = self.f
        if s in ("ldexp", "ldexpf"):
            return
        want = "float" if s in MATH_F else None
        base = MATH_F.get(s) or MATH_D[s]
        kinds = []
        lits = {}
        cast: set[int] = set()   # f-suffixed calls: arguments converted to float as C does
        for i, (a, b) in enumerate(args):
            if b - a == 1 and f.kind(a) is K.NUMBER and re.fullmatch(r"\d+", f.t(a)):
                lits[i] = f.t(a)
                continue
            t = ctx.env.infer(a, b)
            if want == "float" and not (t is not None and (t.ptr or VEC_RE.match(t.base or ""))) and \
                    (t is None or t.scalar_kind != "float"):
                # 'sqrtf' takes a float: whatever the argument (unknown type from a
                # template parameter or macro, an int, a double) 'sqrtf(x)' is exactly
                # 'sycl::sqrt(static_cast<float>(x))'.  A C math call left as is
                # compiles to slower device-library code (fabsf: compare and select)
                cast.add(i)
                continue
            if t is None or t.scalar_kind not in ("float", "double"):
                return
            kinds.append(t.scalar_kind)
        if want is None:
            if len(set(kinds)) != 1:
                return
            want = kinds[0]
        elif any(k != "float" for k in kinds):
            return

        def gen(r):
            parts = []
            for i, (a, b) in enumerate(args):
                if i in lits:
                    parts.append(float_literal(lits[i], want))
                elif i in cast:
                    parts.append(f"static_cast<float>({r(a, b)})")
                else:
                    parts.append(r(a, b))
            if base == "sqrt" and want == "float":
                # CUDA's single-precision sqrt is correctly rounded; sycl::sqrt is
                # sqrt.approx.f32 on NVIDIA
                return f"cu2sycl::sqrt_rn({', '.join(parts)})"
            return f"sycl::{base}({', '.join(parts)})"
        self.rw.replace(p, rp + 1, gen)

    def _type_text(self, p: int, s: str) -> str:
        """TYPE_MAP spelling; pointer-valued types use a typedef when the
        declaration has several declarators ('cudaStream_t a, b;')."""
        t = TYPE_MAP[s]
        if not t.endswith("*"):
            return t
        f = self.f
        if f.t(p - 1) in ("(", ",", "<"):
            return t
        q = p + 1
        while q < len(f.sig) and f.t(q) not in (";", "{", "}", ")"):
            if f.t(q) in ("(", "[") and q in f.match:
                q = f.match[q] + 1
                continue
            if f.t(q) == ",":
                return "cu2sycl::stream_t"
            q += 1
        return t

    def _capture_graphs(self) -> bool:
        v = self.__dict__.get("_capture_graphs_ok")
        if v is None:
            v = all(m.group(0) in EXPLICIT_GRAPH_APIS
                    for u in self.proj.units for m in _GRAPH_NODE_API.finditer(u.file.text))
            self._capture_graphs_ok = v
        return v

    def _const_block_threads(self, ctx: Ctx, ln) -> int | None:
        """Threads per block of a launch when its block argument is a constant: a
        literal, 'dim3(32, 32)', or a local 'dim3 b(32, 32, 1);' / 'const int b = 256;'
        declared earlier in the launching function (and not reassigned)."""
        f = self.f
        a, b = ln.cfg[1]
        text = f.compact(a, b).replace(" ", "")
        def prod(args: str) -> int | None:
            vals = [x for x in args.split(",") if x]
            if not vals or not all(re.fullmatch(r"\d+[uUlL]*", v) for v in vals):
                return None
            n = 1
            for v in vals:
                n *= int(re.match(r"\d+", v).group(0))
            return n
        if re.fullmatch(r"\d+[uUlL]*", text):
            return int(re.match(r"\d+", text).group(0))
        m = re.fullmatch(r"dim3\((.*)\)", text)
        if m:
            return prod(m.group(1))
        if not re.fullmatch(r"[A-Za-z_]\w*", text) or ctx.fn is None or not ctx.fn.body:
            return None
        lb = ctx.fn.body[0]
        body = f.compact(lb + 1, ln.stmt[0]).replace(" ", "")
        if re.search(rf"(?<![\w.]){text}(=|\.[xyz]=|\+=|\*=)", body):
            if not re.search(rf"dim3{text}=dim3\(|(int|unsigned|size_t){text}=", body):
                return None                  # assigned after its declaration
        hits = re.findall(rf"dim3{text}(?:\((.*?)\)|=dim3\((.*?)\)|\{{(.*?)\}});", body)
        if len(hits) == 1:
            return prod(next(x for x in hits[0] if x))
        hits = re.findall(rf"(?:const|constexpr)(?:int|unsigned|size_t){text}=(\d+)[uUlL]*;", body)
        if len(hits) == 1:
            return int(hits[0])
        return None

    def _in_call_parens(self, p: int, lb: int) -> bool:
        """Is token p inside an unclosed '(' of its statement (a call argument)?"""
        f = self.f
        depth = 0
        q = p - 1
        while q > lb:
            t = f.t(q)
            if t in (")", "]"):
                depth += 1
            elif t in ("(", "["):
                if depth == 0:
                    return t == "(" and f.t(q - 1) != "for"
                depth -= 1
            elif t in (";", "{", "}") and depth == 0:
                return False
            q -= 1
        return False

    def _inside_brackets(self, x: int, a: int, b: int) -> bool:
        f = self.f
        depth = 0
        for q in range(a, x):
            if f.t(q) in ("[", "("):
                depth += 1
            elif f.t(q) in ("]", ")"):
                depth -= 1
        return depth > 0

    def _warp(self, ctx: Ctx, p: int, s: str, lp: int, rp: int, args) -> None:
        f, rw = self.f, self.rw
        sg = f"{ctx.item}.get_sub_group()"
        legacy = s in LEGACY_SHUFFLES or s in ("__ballot", "__any", "__all")
        if s in LEGACY_SHUFFLES:
            s = LEGACY_SHUFFLES[s]
            margs = [None] + list(args)
            self.diags.note(f, p, "LEGACY-SHFL", "deprecated non-_sync warp shuffle")
        elif legacy:
            margs = [None] + list(args)
            s = s + "_sync"
        else:
            margs = list(args)
        partial = False
        if s != "__activemask" and margs and margs[0] is not None:
            mask = f.compact(*margs[0])
            partial = mask not in FULL_MASKS
            if partial and not (s in SHUFFLES or s in ("__ballot_sync", "__any_sync", "__all_sync", "__syncwarp")):
                self.diags.warn(f, p, "PARTIAL-MASK",
                                f"warp mask '{mask}' is treated as a full sub-group; verify convergence assumptions")

        def R(r, i):
            return r(*margs[i])

        if partial:
            # the program's member mask: NVIDIA executes the operation with it (lanes of
            # other groups may be elsewhere in the code); other devices use the sub-group
            if s in SHUFFLES:
                width = margs[3] if len(margs) > 3 else None
                fn_ = SHUFFLES[s][1] + "_m"
                rw.replace(p, rp + 1, lambda r: f"{fn_}({sg}, {R(r, 0)}, {R(r, 1)}, {R(r, 2)}"
                           + (f", {r(*width)}" if width else "") + ")")
                return
            masked = {"__ballot_sync": "ballot_m", "__any_sync": "any_m", "__all_sync": "all_m"}
            if s in masked:
                rw.replace(p, rp + 1, lambda r, n=masked[s]: f"cu2sycl::{n}({sg}, {R(r, 0)}, {R(r, 1)})")
                return
            if s == "__syncwarp":
                rw.replace(p, rp + 1, lambda r: f"cu2sycl::syncwarp_m({sg}, {R(r, 0)})")
                return

        if s in SHUFFLES:
            fast, faithful = SHUFFLES[s]
            width = margs[3] if len(margs) > 3 else None
            width_txt = f.compact(*width) if width else None
            full_width = width_txt in (None, "32", "warpSize")
            if self.opts.warp == "fast" and full_width:
                rw.replace(p, rp + 1, lambda r: f"{fast}({sg}, {R(r, 1)}, {R(r, 2)})")
            elif s == "__shfl_xor_sync" and full_width:
                rw.replace(p, rp + 1, lambda r: f"{fast}({sg}, {R(r, 1)}, {R(r, 2)})")
            else:
                rw.replace(p, rp + 1, lambda r: f"{faithful}({sg}, {R(r, 1)}, {R(r, 2)}"
                           + ("" if full_width else f", {r(*width)}") + ")")
            return
        if s == "__ballot_sync":
            rw.replace(p, rp + 1, lambda r: f"cu2sycl::ballot({sg}, {R(r, 1)})")
        elif s == "__any_sync":
            rw.replace(p, rp + 1, lambda r: f"sycl::any_of_group({sg}, {R(r, 1)})")
        elif s == "__all_sync":
            rw.replace(p, rp + 1, lambda r: f"sycl::all_of_group({sg}, {R(r, 1)})")
        elif s == "__match_any_sync":
            rw.replace(p, rp + 1, lambda r: f"cu2sycl::match_any({sg}, {R(r, 1)})")
        elif s == "__match_all_sync":
            rw.replace(p, rp + 1, lambda r: f"cu2sycl::match_all({sg}, {R(r, 1)}, {R(r, 2) if len(margs) > 2 else 'nullptr'})")
        elif s == "__syncwarp":
            rw.replace(p, rp + 1, f"sycl::group_barrier({sg})")
        elif s == "__activemask":
            # NVIDIA: the hardware mask (activemask.b32); other devices: a full warp
            rw.replace(p, rp + 1, "cu2sycl::activemask()")
        elif s.startswith("__reduce_") and s.endswith("_sync"):
            op = s[len("__reduce_"):-len("_sync")]
            fo = {"add": "sycl::plus<>()", "min": "sycl::minimum<>()", "max": "sycl::maximum<>()",
                  "and": "sycl::bit_and<>()", "or": "sycl::bit_or<>()", "xor": "sycl::bit_xor<>()"}[op]
            rw.replace(p, rp + 1, lambda r: f"sycl::reduce_over_group({sg}, {R(r, 1)}, {fo})")
        else:
            self.diags.warn(f, p, "UNSUPPORTED-WARP", f"'{s}' has no SYCL equivalent")

    # ------------------------------------------------------------------
    # host code
    # ------------------------------------------------------------------
    def _host_body(self, fn: Function) -> None:
        f = self.f
        lb, rb = fn.body
        self._cur_fn_body = fn.body
        qname = "q"
        idents = {f.t(x) for x in range(fn.lparen, rb) if f.is_ident(x)}
        n = 0
        while qname in idents:
            n += 1
            qname = f"q{n}" if n > 1 else "q_"
        ctx = Ctx(fn, device=False, queue=qname)
        if any(f.is_ident(x) and f.t(x + 1) == "(" and f.t(x) in self.proj.device_setters
               for x in range(lb + 1, rb)):
            # the body switches devices (cudaSetDevice, directly or through a
            # call): the default queue must be looked up where it is used
            ctx.queue = "cu2sycl::default_queue()"
        self._locals = self._local_names(fn)
        launches = {ln.stmt[0]: ln for ln in self.unit.launches if ln.func is fn}
        p = lb + 1
        while p < rb:
            if p in launches:
                ln = launches[p]
                self._launch(ctx, ln)
                p = ln.stmt[1]
                continue
            p = self._host_token(ctx, p)
        if ctx.uses_queue and ctx.queue == qname:
            indent = self._body_indent(fn)
            self.rw.insert_after(lb, f"\n{indent}sycl::queue& {qname} = cu2sycl::default_queue();")

    def _body_indent(self, fn: Function) -> str:
        f = self.f
        lb, rb = fn.body
        if lb + 1 < rb and f.line_of(lb + 1) != f.line_of(lb):
            return f.line_indent(lb + 1)
        return f.line_indent(lb) + "    "

    def _local_names(self, fn: Function) -> set[str]:
        f = self.f
        names = set(fn.param_names())
        lb, rb = fn.body
        for p in range(lb + 1, rb):
            if not f.is_ident(p) or f.t(p) in TYPE_KEYWORDS:
                continue
            prev = f.t(p - 1)
            nxt = f.t(p + 1)
            if nxt in ("=", ";", ",", "[", "(", "{", ":", ")") and (
                    (f.is_ident(p - 1) and prev not in ("return", "case", "goto", "new", "delete", "throw", "else", "do"))
                    or prev in ("*", "&", ">", "&&")):
                if prev in ("*", "&") and f.t(p - 2) == "," and nxt in (",", ";", "=", "[") \
                        and not self._in_call_parens(p, lb):
                    names.add(f.t(p))  # 'float *a, *b;' (not 'f(x, &a[i])')
                    continue
                if prev in ("*", "&") and (f.t(p - 2) == f.t(p) or f.t(p - 2) in names):
                    continue  # 'rc * rc', 'n * w': a product of known names, not 'T *x'
                if prev in ("*", "&") and (f.t(p - 2) in ("=", "(", ",", "return", "+", "-", ")", "]")
                                           or f.kind(p - 2) is K.NUMBER or nxt == ")"
                                           or not (f.is_ident(p - 3) or f.t(p - 3) in (
                                               ";", "{", "}", ",", "(", ")", ">", "::", "*", "&"))):
                    continue  # dereference / address-of / multiplication expression
                if self._static_decl(p, lb):
                    continue  # a static local is not captured by a kernel lambda: not a local here
                names.add(f.t(p))
        return names

    def _static_decl(self, p: int, lb: int) -> bool:
        """Is the declarator at p part of a 'static ...' declaration statement?"""
        f = self.f
        q = p - 1
        depth = 0
        while q > lb:
            t = f.t(q)
            if t in (")", "]"):
                depth += 1
            elif t in ("(", "["):
                if depth == 0:
                    return False      # inside a parameter list / condition
                depth -= 1
            elif depth == 0 and t in (";", "{", "}"):
                return False
            elif depth == 0 and t == "static":
                return True
            q -= 1
        return False

    def _host_token(self, ctx: Ctx, p: int) -> int:
        f, rw = self.f, self.rw
        s = f.t(p)
        if not f.is_ident(p):
            return p + 1
        if f.t(p - 1) in (".", "->") and not self._trailing_return_type(p):
            return p + 1
        if s in TYPE_MAP and f.t(p + 1) == "::" and f.t(p + 2) in TYPE_MAP:
            # 'cudaStreamCaptureStatus::cudaStreamCaptureStatusActive': the
            # enumerator's own mapping is the value; the enum type is not a scope
            rw.replace(p, p + 2, "")
            return p + 2
        if self._managed_ref(ctx, p):
            return p + 1
        if s in TYPE_MAP:
            rw.replace(p, p + 1, self._type_text(p, s))
            return p + 1
        if s == "cooperative_groups":
            rw.replace(p, p + 1, "cu2sycl::cg")
            return p + 1
        if f.t(p + 1) == "(" and f.t(p - 1) != "::" and s in HOST_CUDA_MATH \
                and s not in self.proj.funcs and s not in self.proj.user_macros:
            # CUDA-only math (rsqrtf, erfinvf, normcdff, ...) is host-callable under
            # nvcc; the C library has none of it
            if s in ("rsqrtf", "rsqrt"):
                cp = call_parts(f, p)
                if s == "rsqrtf" and cp and len(cp[2]) == 1:
                    # 'rsqrtf(n)' with an integer n: sycl::rsqrt has no integer overload
                    lp, rp, ((a0, a1),) = cp
                    rw.replace(p, rp + 1, lambda r, a0=a0, a1=a1: f"sycl::rsqrt(static_cast<float>({r(a0, a1)}))")
                    return lp
                rw.replace(p, p + 1, "sycl::rsqrt")
                return p + 1
            cp = call_parts(f, p)
            tmpl = _NVMATH[s]
            if cp and len(cp[2]) == tmpl.count("{") - tmpl.count("{{"):
                lp, rp, args = cp
                rw.replace(p, rp + 1, lambda r, tmpl=tmpl: tmpl.format(*[r(a, b) for a, b in args]))
                return lp
            return p + 1
        if s in ("min", "max") and f.t(p - 1) != "::" and f.t(p + 1) == "(" and not _macro_visible(self.proj, f, s)                and not _free_function(self.proj, s, ctx.fn):
            cp = call_parts(f, p)
            if cp and len(cp[2]) == 2:
                rw.replace(p, p + 1, f"cu2sycl::{s}")
            return p + 1
        if s in ("cuGetErrorString", "cuGetErrorName") and f.t(p + 1) == "(" and f.t(p - 1) != "::":
            cp = call_parts(f, p)
            if cp and len(cp[2]) == 2:
                lp, rp, (a0, a1) = cp
                fn = "error_name" if s == "cuGetErrorName" else "error_string"
                rw.replace(p, rp + 1, lambda r, fn=fn: f"(*({r(*a1)}) = cu2sycl::{fn}({r(*a0)}), 0)")
                return lp
        if s in ("cudaGetErrorString", "cudaGetErrorName") and f.t(p + 1) != "(" and f.t(p - 1) != "::":
            # passed by name, e.g. CUDA_CHECK_GEN(err, cudaSuccess, cudaGetErrorString)
            rw.replace(p, p + 1, "cu2sycl::error_name" if s == "cudaGetErrorName" else "cu2sycl::error_string")
            return p + 1
        if s.startswith("cuda") and f.t(p + 1) == "(":
            cp = call_parts(f, p)
            if cp is None:
                return p + 1
            lp, rp, args = cp
            if args:
                # keep template-ids whole: cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,
                # k<A, B>, threads, smem) has four arguments, not five
                args = f.split_args(lp + 1, rp)
            self._api_p = p
            res = self._api(ctx, p, s, args)
            if res is None:
                return p + 1
            text_fn, status = res
            stmt = is_statement_call(f, p, rp)
            if status and not stmt:
                rw.replace(p, rp + 1, lambda r: f"({text_fn(r)}, 0)")
            elif stmt and f.t(p - 1) == ")" and (p - 1) in f.match and f.compact(f.match[p - 1], p) == "(void)":
                # '(void)cudaGetDevice(&id);' -> '(void)(id = ...);' : a cast
                # must not swallow the left-hand side of an assignment
                rw.replace(p, rp + 1, lambda r: f"({text_fn(r)})")
            else:
                rw.replace(p, rp + 1, text_fn)
            return lp
        return p + 1

    def _vector_load(self, p: int) -> None:
        """Read of a CUDA vector type through a cast pointer in device code,
        'reinterpret_cast<int4 *>(ptr)[i]' / '*reinterpret_cast<const float4 *>(ptr)':
        -> 'cu2sycl::vload(reinterpret_cast<int4 *>(ptr) + (i))', one 128/64-bit load
        as nvcc emits (clang may split the struct copy into byte loads).  Stores,
        member accesses and address-of are left alone."""
        f, rw = self.f, self.rw
        q = f.skip_angles(p + 1)                         # just past '>'
        ty = [f.t(x) for x in range(p + 2, q - 1)]
        if not ty or ty[-1] != "*" or "volatile" in ty:
            return
        names = [t for t in ty[:-1] if t != "const"]
        if len(names) != 1 or names[0] not in VLOAD_TYPES or f.t(q) != "(":
            return
        c = f.close_of(q)
        if f.t(c + 1) == "[":
            e = f.close_of(c + 1)
            start, end = p, e + 1
        elif f.t(p - 1) == "*" and f.t(p - 2) in ("=", "(", ",", "return", "{", ";", "?", ":"):
            start, end, e = p - 1, c + 1, None
        else:
            return
        nxt = f.t(end)
        if nxt in ("=", ".", "->", "[", "++", "--") or (nxt.endswith("=") and nxt not in ("==", "!=", "<=", ">=")):
            return                                       # written, or a member / element of it
        if f.t(start - 1) in ("&", "++", "--"):
            return
        if f.t(start - 1) == "=" and f.t(end) == ";":
            # 'lhs = <read>;' -> 'cu2sycl::vassign(lhs, ptr + (i));': the value lands
            # through memcpy, so lhs may be a punned local array ('reinterpret_cast<
            # int4 (&)[1]>(bytes)[0] = ...', read back as bytes) as nvcc tolerates
            a = parse_stmt_start(f, start - 1, 0)
            lhs = list(range(a, start - 1))
            decl = any((f.is_ident(x) or f.t(x) in (">", "*", "&")) and f.is_ident(x + 1) and
                       f.t(x) not in ("return", "else") for x in lhs[:-1]) or \
                (lhs and f.t(lhs[0]) in TYPE_KEYWORDS)
            if lhs and not decl:
                rw.insert_before(a, "cu2sycl::vassign(")
                rw.replace(start - 1, start, ",")
                if e is not None:
                    rw.replace(c + 1, c + 2, " + (")
                    rw.replace(e, e + 1, "))")
                else:
                    rw.replace(p - 1, p, "")
                    rw.insert_after(c, ")")
                return
        if e is not None:
            rw.insert_before(p, "cu2sycl::vload(")
            rw.replace(c + 1, c + 2, " + (")
            rw.replace(e, e + 1, "))")
        else:
            rw.replace(p - 1, p, "cu2sycl::vload(")
            rw.insert_after(c, ")")
    def _managed_ref(self, ctx: Ctx, p: int) -> bool:
        """Host access of a __managed__ variable: through its shared-USM storage.
        A __device__ / __constant__ array used as a pointer in host code (decayed,
        not indexed: 'return d_centers;', 'cudaMemset(d_err, 0, n)') names its
        device storage likewise."""
        f = self.f
        s = f.t(p)
        g = self.proj.globals.get(s) if f.is_ident(p) else None
        if g is None or g.tparams or f.t(p - 1) in (".", "->", "::")                 or self._symbol_api_arg(p) or self._shadowed_host(ctx, s):
            return False
        if g.space != "managed":
            if g.space not in ("device", "constant") or not g.dims or g.is_const_value                     or f.t(p + 1) in ("[", ".", "->", "=") or f.t(p - 1) == "sizeof":
                return False
        if f.is_ident(p - 1) and f.t(p - 1) not in ("return", "case", "else", "throw", "sizeof", "delete")                 and f.t(p + 1) in ("=", ";", ",", ")", "[", "{", "("):
            return False                             # a declaration of that name ('int f(int m)')
        self.rw.replace(p, p + 1, f"(*{s}.ptr())")
        return True

    def _shadowed_host(self, ctx: Ctx, name: str) -> bool:
        """Does the host function declare a parameter or local called `name`?"""
        fn = ctx.fn
        if fn is None or not fn.body:
            return False
        cache = self.__dict__.setdefault("_host_shadow", {})
        key = (id(fn), name)
        if key not in cache:
            f = self.f
            lb, rb = fn.body
            cache[key] = name in fn.param_names() or any(
                f.t(x) == name and f.is_ident(x - 1) and f.t(x + 1) in ("=", ";", ",", "[", "{", "(", ")")
                and f.t(x - 1) not in ("return", "case", "else", "goto", "throw", "delete", "sizeof", "co_return")
                for x in range(lb + 1, rb))
        return cache[key]

    def _symbol_api_arg(self, p: int) -> bool:
        """Is token p an argument of a cuda*Symbol* call ('cudaMemcpyToSymbol(x, ..)')?"""
        f = self.f
        if f.t(p - 1) not in ("(", ",") or f.t(p + 1) not in (",", ")"):
            return False                             # the symbol is a whole argument
        q, depth = p - 1, 0
        while q > 0:
            t = f.t(q)
            if t in (")", "]", "}"):
                depth += 1
            elif t in ("(", "[", "{"):
                if depth == 0:
                    return t == "(" and f.is_ident(q - 1) and f.t(q - 1).startswith("cuda") and "Symbol" in f.t(q - 1)
                depth -= 1
            elif t == ";" and depth == 0:
                return False
            q -= 1
        return False

    def _cub_ctor(self, ctx: Ctx, p: int) -> None:
        """Construction of a CUB block collective: pass the item as an extra
        trailing argument ('BlockScanT(ts)' -> 'BlockScanT(ts, item)',
        'cub::BlockReduce<T, 128> r;' -> '... r(item);').  Other uses of the
        name (types, 'X::TempStorage', alias declarations) are left alone."""
        f, rw = self.f, self.rw
        q = p - 1
        while q >= 0 and f.t(q) not in (";", "{", "}", ")"):
            if f.t(q) == "typedef":                                    # 'typedef cub::BlockScan<..> S;'
                return
            q -= 1
        a = p + 1
        if f.t(a) == "<":
            a = f.skip_angles(a)
        if f.t(a) == "(":
            close = f.close_of(a)
            rw.insert_before(close, (", " if close > a + 1 else "") + ctx.item)
        elif f.is_ident(a) and f.t(a + 1) in ("(", "{"):
            close = f.close_of(a + 1)
            rw.insert_before(close, (", " if close > a + 2 else "") + ctx.item)
        elif f.is_ident(a) and f.t(a + 1) == ";":
            rw.insert_after(a, f"({ctx.item})")

    def _stream(self, ctx: Ctx, f: SourceFile, rng) -> tuple[str, bool]:
        """Return (queue expression, is_default) for a stream argument."""
        if rng is None:
            return self._q(ctx), True
        txt = f.compact(*rng)
        if txt in DEFAULT_STREAMS or re.fullmatch(r"\(\s*cudaStream_t\s*\)\s*(0x)?[012]", txt):
            # (cudaStream_t)1 / 2 are cudaStreamLegacy / cudaStreamPerThread
            return self._q(ctx), True
        return f"cu2sycl::stream({f.text_of(*rng)})", False

    def _in_capture_less_lambda(self, p: int) -> bool:
        """Is token p inside a lambda body with no default capture ('[]', '[x]'),
        where the function's own 'q' is not visible?"""
        f = self.f
        q, depth = p - 1, 0
        lo = self._cur_fn_body[0] if getattr(self, "_cur_fn_body", None) else 0
        while q > lo:
            t = f.t(q)
            if t == "}" and q in f.match:
                q = f.match[q] - 1
                continue
            if t == "{":
                r = q - 1
                while f.is_ident(r) and f.t(r) in ("mutable", "noexcept", "constexpr"):
                    r -= 1
                if f.t(r) == ")" and r in f.match and f.t(f.match[r] - 1) == "]" and (f.match[r] - 1) in f.match:
                    c = f.match[f.match[r] - 1]
                    caps = [f.t(x) for x in range(c + 1, f.match[r] - 1)]
                    return not caps or caps[0] not in ("&", "=")
            q -= 1
        return False

    def _q(self, ctx: Ctx) -> str:
        if ctx.fn is not None and not ctx.device and self._in_capture_less_lambda(getattr(self, "_api_p", -1)):
            q = "cu2sycl::default_queue()"          # inside '[](size_t n) { cudaMalloc(..); }'
            return f"cu2sycl::legacy({q})" if self.proj.uses_streams else q
        if ctx.fn is not None and not ctx.device:
            ctx.uses_queue = True
            q = ctx.queue
        else:
            q = "cu2sycl::default_queue()"
        # with streams, the default stream is CUDA's legacy stream: ordered
        # against the program's blocking streams
        return f"cu2sycl::legacy({q})" if self.proj.uses_streams else q

    def _api(self, ctx: Ctx, p: int, name: str, args):
        """Return (render-fn, returns_status) or None if not a known API."""
        f = self.f
        n = len(args)
        A = lambda r, i: r(*args[i])  # noqa: E731

        def stream_arg(i):
            return args[i] if n > i else None

        if name in NOOP_APIS:
            self.diags.note(f, p, "NOOP", f"'{name}' has no SYCL equivalent and was removed")
            return (lambda r: "0"), False
        if name in STATUS_APIS:
            return (lambda r: STATUS_APIS[name]), False
        if name in UNSUPPORTED_STATUS and not (name in CAPTURE_GRAPH_APIS and self._capture_graphs()):
            # compiles, fails at run time like CUDA
            code = UNSUPPORTED_STATUS[name]
            self.diags.warn(f, p, "UNSUPPORTED-API", f"'{name}' is not supported; it returns error {code}")
            return (lambda r: f"cu2sycl::unsupported_api({code})"), False
        if name == "cudaStreamIsCapturing" and n >= 2:   # graphs are not translated
            return (lambda r: f"{_deref(A(r, 1))} = 0"), True
        if name in ("cudaOccupancyMaxActiveBlocksPerMultiprocessor",
                    "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags") and n >= 4:
            # the kernel argument is its host launch stub (kernel_ptrs.py): the
            # runtime queries the compiled kernel through it (registers, static
            # shared memory), else estimates from block size and shared memory
            return (lambda r: f"cu2sycl::occupancy_max_active_blocks({A(r, 0)}, {A(r, 1)}, {A(r, 2)}, {A(r, 3)})"), True
        if name == "cudaOccupancyMaxPotentialClusterSize" and n >= 3:
            # thread-block clusters are not translated: every launch has clusters
            # of one block (the size the CUDA API reports for a non-cluster launch)
            return (lambda r: f"cu2sycl::occupancy_max_potential_cluster_size({A(r, 0)}, {A(r, 1)}, {A(r, 2)})"), True
        if name == "cudaLaunchKernel" and n >= 4:
            # 'func' is a kernel's host launch stub (kernel_ptrs.py), found by its address
            return (lambda r: f"cu2sycl::launch_kernel({A(r, 0)}, {A(r, 1)}, {A(r, 2)}, {A(r, 3)}, "
                              f"{A(r, 4) if n > 4 else '0'}, {A(r, 5) if n > 5 else 'nullptr'})"), False
        if name == "cudaFuncSetAttribute" and n >= 3:
            if f.compact(*args[1]) in ("cudaFuncAttributeMaxDynamicSharedMemorySize", "8"):
                # the backend opts kernels in by itself; fail like CUDA past the device limit
                return (lambda r: f"cu2sycl::func_set_max_dynamic_smem({A(r, 2)})"), False
            return (lambda r: "0"), False
        if name == "cudaGetErrorString" or name == "cudaGetErrorName":
            fn = "error_name" if name == "cudaGetErrorName" else "error_string"
            return (lambda r, fn=fn: f"cu2sycl::{fn}({A(r, 0)})"), False
        if name in ("cudaMalloc", "cudaMallocManaged", "cudaMallocHost", "cudaHostAlloc", "cudaMallocAsync") and n >= 2:
            # cu2sycl::malloc_*(T**, bytes, queue) returns cudaErrorMemoryAllocation
            # (2) when the allocation fails, like CUDA
            kind = {"cudaMalloc": "device", "cudaMallocManaged": "shared", "cudaMallocHost": "host",
                    "cudaHostAlloc": "host", "cudaMallocAsync": "device"}[name]
            q = self._stream(ctx, f, args[2])[0] if name == "cudaMallocAsync" and n > 2 else self._q(ctx)
            return (lambda r, kind=kind, q=q: f"cu2sycl::malloc_{kind}({A(r, 0)}, {A(r, 1)}, {q})"), False
        if name in ("cudaFree", "cudaFreeHost", "cudaFreeAsync") and n >= 1:
            q = self._q(ctx)
            return (lambda r: f"cu2sycl::usm_free({A(r, 0)}, {q})"), False
        if name == "cudaHostGetDevicePointer" and n >= 2:
            self.diags.warn(f, p, "HOST-MAPPED", "cudaHostGetDevicePointer: pageable host memory is device "
                            "accessible only where the device supports system USM; elsewhere the call fails "
                            "(check its status) - allocate with cudaHostAlloc/cudaMallocHost instead")
            return (lambda r: f"cu2sycl::host_get_device_pointer(reinterpret_cast<void**>({A(r, 0)}), "
                              f"{A(r, 1)}, {A(r, 2) if n > 2 else '0'})"), False
        if name == "cudaHostRegister" and n >= 2:
            return (lambda r: f"cu2sycl::host_register({A(r, 0)}, {A(r, 1)}, {A(r, 2) if n > 2 else '0'})"), False
        if name == "cudaHostUnregister" and n >= 1:
            return (lambda r: f"cu2sycl::host_unregister({A(r, 0)})"), False
        if name == "cudaDeviceCanAccessPeer" and n >= 3:
            return (lambda r: f"cu2sycl::device_can_access_peer({A(r, 0)}, {A(r, 1)}, {A(r, 2)})"), False
        if name == "cudaDeviceEnablePeerAccess" and n >= 1:
            return (lambda r: f"cu2sycl::device_enable_peer_access({A(r, 0)}, {A(r, 1) if n > 1 else '0'})"), False
        if name == "cudaDeviceDisablePeerAccess" and n >= 1:
            return (lambda r: f"cu2sycl::device_disable_peer_access({A(r, 0)})"), False
        if name in ("cudaMemcpyPeer", "cudaMemcpyPeerAsync") and n >= 5:
            if name == "cudaMemcpyPeer":
                q, sync = self._q(ctx), "true"
            else:
                q, sync = self._stream(ctx, f, stream_arg(5))[0], "false"
            return (lambda r: f"cu2sycl::memcpy_peer({q}, {', '.join(A(r, i) for i in range(5))}, {sync})"), False
        if name in ("cudaRuntimeGetVersion", "cudaDriverGetVersion") and n >= 1:
            return (lambda r: f"cu2sycl::runtime_version({A(r, 0)})"), False
        if name == "cudaFuncGetAttributes" and n >= 1:
            # the kernel argument is not inspected (and need not be a host expression)
            # 'func' is the kernel's host launch stub (kernel_ptrs.py): the runtime
            # queries the compiled kernel through it
            if n >= 2:
                nt = self._kernel_thread_bound(f.compact(*args[1]))
                tail = f", {nt}" if nt else ""
                return (lambda r: f"cu2sycl::func_get_attributes({A(r, 0)}, {A(r, 1)}{tail})"), False
            return (lambda r: f"cu2sycl::func_get_attributes({A(r, 0)})"), False
        if name == "cudaDeviceGetPCIBusId" and n >= 3:
            return (lambda r: f"cu2sycl::device_pci_bus_id({A(r, 0)}, {A(r, 1)}, {A(r, 2)})"), False
        if name in ("cudaMemcpy", "cudaMemcpyAsync") and n >= 3:
            if name == "cudaMemcpy":
                q = self._q(ctx)
                kind = f.compact(*args[3]) if n > 3 else ""
                d2d = kind == "cudaMemcpyDeviceToDevice" or (
                    kind == "cudaMemcpyDefault" and self._is_device_ptr(args[0]) and self._is_device_ptr(args[1]))
                # CUDA: device-to-device copies do not block the host
                wait = "" if d2d and self._no_streams() else ".wait()"
                if not wait:
                    return (lambda r: self._async_op("memcpy", q, A(r, 0), A(r, 1), A(r, 2))), True
                if kind == "cudaMemcpyDefault" and self._no_streams() and self.opts.eventless:
                    # direction unknown statically: decided from the pointers at run time
                    return (lambda r: f"cu2sycl::memcpy_auto({q}, {A(r, 0)}, {A(r, 1)}, {A(r, 2)})"), True
                return (lambda r: f"{q}.memcpy({A(r, 0)}, {A(r, 1)}, {A(r, 2)}){wait}"), True
            q, _ = self._stream(ctx, f, stream_arg(4))
            return (lambda r: self._async_op("memcpy", q, A(r, 0), A(r, 1), A(r, 2))), True
        if name in ("cudaMemset", "cudaMemsetAsync") and n >= 3:
            if name == "cudaMemset":
                q = self._q(ctx)
                # CUDA: memset of device memory does not block the host
                wait = "" if self._is_device_ptr(args[0]) and self._no_streams() else ".wait()"
                if not wait:
                    return (lambda r: self._async_op("memset", q, A(r, 0), A(r, 1), A(r, 2))), True
                return (lambda r: f"{q}.memset({A(r, 0)}, {A(r, 1)}, {A(r, 2)}){wait}"), True
            q, _ = self._stream(ctx, f, stream_arg(3))
            return (lambda r: self._async_op("memset", q, A(r, 0), A(r, 1), A(r, 2))), True
        if name == "cudaMallocPitch" and n >= 4:
            q = self._q(ctx)
            return (lambda r: f"cu2sycl::malloc_pitch({A(r, 0)}, {A(r, 1)}, {A(r, 2)}, {A(r, 3)}, {q})"), False
        if name == "cudaMalloc3D" and n >= 2:
            q = self._q(ctx)
            return (lambda r: f"cu2sycl::malloc_3d({A(r, 0)}, {A(r, 1)}, {q})"), False
        if name in ("cudaMemset2D", "cudaMemset2DAsync") and n >= 5:
            if name == "cudaMemset2D":
                q = self._q(ctx)
                return (lambda r: f"cu2sycl::memset_2d({q}, {', '.join(A(r, i) for i in range(5))}).wait()"), True
            q, _ = self._stream(ctx, f, stream_arg(5))
            return (lambda r: f"cu2sycl::memset_2d({q}, {', '.join(A(r, i) for i in range(5))})"), True
        if name in ("cudaMemcpy3D", "cudaMemcpy3DAsync") and n >= 1:
            if name == "cudaMemcpy3D":
                q = self._q(ctx)
                return (lambda r: f"cu2sycl::memcpy_3d({q}, {A(r, 0)}).wait()"), True
            q, _ = self._stream(ctx, f, stream_arg(1))
            return (lambda r: f"cu2sycl::memcpy_3d({q}, {A(r, 0)})"), True
        if name == "cudaGetSymbolSize" and n >= 2:
            return (lambda r: f"cu2sycl::get_symbol_size({A(r, 0)}, {A(r, 1)})"), False
        if name == "cudaLaunchHostFunc" and n >= 3:
            q, _ = self._stream(ctx, f, stream_arg(0))
            return (lambda r: f"cu2sycl::launch_host_func({q}, {A(r, 1)}, {A(r, 2)})"), False
        if name == "cudaOccupancyMaxPotentialBlockSize" and n >= 3:
            lim = (lambda r: A(r, 4)) if n >= 5 else (lambda r: "0")
            dyn = (lambda r: A(r, 3)) if n >= 4 else (lambda r: "0")
            nt = self._kernel_thread_bound(f.compact(*args[2]))
            tail = f", {nt}" if nt else ""
            return (lambda r: f"cu2sycl::occupancy_max_potential_block_size({A(r, 0)}, {A(r, 1)}, {A(r, 2)}, "
                              f"{dyn(r)}, {lim(r)}{tail})"), False
        if name == "cudaDeviceGetDefaultMemPool" and n >= 2:
            return (lambda r: f"cu2sycl::device_get_default_mem_pool({A(r, 0)}, {A(r, 1)})"), False
        if name in ("cudaMemPoolSetAttribute", "cudaMemPoolGetAttribute") and n >= 3:
            fn_ = "mem_pool_set_attribute" if "Set" in name else "mem_pool_get_attribute"
            return (lambda r, fn_=fn_: f"cu2sycl::{fn_}({A(r, 0)}, {A(r, 1)}, {A(r, 2)})"), False
        if name in ("cudaMemcpy2D", "cudaMemcpy2DAsync") and n >= 6:
            if name == "cudaMemcpy2D":
                q = self._q(ctx)
                return (lambda r: f"cu2sycl::memcpy_2d({q}, {', '.join(A(r, i) for i in range(6))}).wait()"), True
            q, _ = self._stream(ctx, f, stream_arg(7))
            return (lambda r: f"cu2sycl::memcpy_2d({q}, {', '.join(A(r, i) for i in range(6))})"), True
        if name in ("cudaMemcpyToSymbol", "cudaMemcpyToSymbolAsync", "cudaMemcpyFromSymbol",
                    "cudaMemcpyFromSymbolAsync") and n >= 3:
            to = "To" in name
            is_async = name.endswith("Async")
            off = (lambda r: A(r, 3)) if n > 3 else (lambda r: "0")
            qarg = stream_arg(5)
            qtxt = "nullptr"
            if is_async and qarg is not None and f.compact(*qarg) not in DEFAULT_STREAMS:
                qtxt = f.text_of(*qarg)

            def gen(r, to=to, is_async=is_async, off=off, qtxt=qtxt):
                tail = f", {off(r)}" + (f", {qtxt}, false" if is_async else "")
                tail = "" if tail == ", 0" else tail
                if to:
                    return f"cu2sycl::memcpy_to_symbol({A(r, 0)}, {A(r, 1)}, {A(r, 2)}{tail})"
                return f"cu2sycl::memcpy_from_symbol({A(r, 0)}, {A(r, 1)}, {A(r, 2)}{tail})"
            return gen, True
        if name == "cudaGetSymbolAddress" and n >= 2:
            return (lambda r: f"cu2sycl::get_symbol_address({A(r, 0)}, {A(r, 1)})"), True
        if name == "cudaMemPrefetchAsync" and n >= 2:
            # CUDA 12.2+: (ptr, size, cudaMemLocation, flags, stream); older: (ptr, size, device, stream)
            q, _ = self._stream(ctx, f, stream_arg(4) if n >= 5 else stream_arg(3))
            return (lambda r: f"{q}.prefetch({A(r, 0)}, {A(r, 1)})"), True
        if name in ("cudaDeviceSynchronize", "cudaThreadSynchronize"):
            return (lambda r: "cu2sycl::device_synchronize()"), True
        if name == "cudaStreamSynchronize" and n >= 1:
            q, _ = self._stream(ctx, f, args[0])
            return (lambda r: f"{q}.wait()"), True
        if name in ("cudaStreamCreate", "cudaStreamCreateWithFlags", "cudaStreamCreateWithPriority") and n >= 1:
            fl = (lambda r: A(r, 1)) if name != "cudaStreamCreate" and n >= 2 else (lambda r: "")
            return (lambda r: f"*({A(r, 0)}) = cu2sycl::stream_create({fl(r)})" if strip_addr(A(r, 0)) is None
                    else f"{strip_addr(A(r, 0))} = cu2sycl::stream_create({fl(r)})"), True
        if name == "cudaStreamDestroy" and n >= 1:
            return (lambda r: f"cu2sycl::stream_destroy({A(r, 0)})"), True
        if name == "cudaStreamWaitEvent" and n >= 2:
            return (lambda r: f"cu2sycl::stream_wait_event({A(r, 0)}, {A(r, 1)})"), True
        if name == "cudaStreamBeginCapture" and n >= 1:
            return (lambda r: f"cu2sycl::stream_begin_capture({A(r, 0)})"), True
        if name == "cudaStreamEndCapture" and n >= 2:
            return (lambda r: f"cu2sycl::stream_end_capture({A(r, 0)}, {A(r, 1)})"), True
        if name == "cudaStreamIsCapturing" and n >= 2:
            return (lambda r: f"cu2sycl::stream_is_capturing({A(r, 0)}, reinterpret_cast<int *>({A(r, 1)}))"), True
        if name in ("cudaGraphInstantiate", "cudaGraphInstantiateWithFlags") and n >= 2:
            return (lambda r: f"cu2sycl::graph_instantiate({A(r, 0)}, {A(r, 1)})"), True
        if name == "cudaGraphLaunch" and n >= 1:
            return (lambda r: f"cu2sycl::graph_launch({A(r, 0)}, {A(r, 1) if n > 1 else 'nullptr'})"), True
        if name == "cudaGraphCreate" and n >= 1:
            return (lambda r: f"cu2sycl::graph_create({A(r, 0)}{', ' + A(r, 1) if n > 1 else ''})"), True
        if name == "cudaGraphAddKernelNode" and n >= 5 and self._capture_graphs():
            return (lambda r: f"cu2sycl::graph_add_kernel_node({A(r, 0)}, {A(r, 1)}, {A(r, 2)}, {A(r, 3)}, {A(r, 4)})"), True
        if name == "cudaGraphAddDependencies" and n >= 4 and self._capture_graphs():
            return (lambda r: f"cu2sycl::graph_add_dependencies({A(r, 0)}, {A(r, 1)}, {A(r, 2)}, {A(r, n - 1)})"), True
        if name == "cudaGraphDestroy" and n >= 1:
            return (lambda r: f"cu2sycl::graph_destroy({A(r, 0)})"), True
        if name == "cudaGraphExecDestroy" and n >= 1:
            return (lambda r: f"cu2sycl::graph_exec_destroy({A(r, 0)})"), True
        if name == "cudaStreamQuery" and n >= 1:
            return (lambda r: "0"), False
        if name in ("cudaEventCreate", "cudaEventCreateWithFlags") and n >= 1:
            return (lambda r: f"{strip_addr(A(r, 0))} = cu2sycl::event_create()" if strip_addr(A(r, 0))
                    else f"*({A(r, 0)}) = cu2sycl::event_create()"), True
        if name == "cudaEventDestroy" and n >= 1:
            return (lambda r: f"cu2sycl::event_destroy({A(r, 0)})"), True
        if name == "cudaEventRecord" and n >= 1:
            def gen(r):
                if n > 1 and f.compact(*args[1]) not in DEFAULT_STREAMS:
                    return f"cu2sycl::event_record({A(r, 0)}, {A(r, 1)})"
                return f"cu2sycl::event_record({A(r, 0)})"
            return gen, True
        if name == "cudaEventSynchronize" and n >= 1:
            return (lambda r: f"cu2sycl::event_synchronize({A(r, 0)})"), True
        if name == "cudaEventQuery" and n >= 1:
            return (lambda r: f"(cu2sycl::event_query({A(r, 0)}) ? 0 : 600)"), False
        if name == "cudaEventElapsedTime" and n >= 3:
            def gen(r):
                t = strip_addr(A(r, 0))
                lhs = t if t else f"*({A(r, 0)})"
                return f"{lhs} = cu2sycl::event_elapsed_ms({A(r, 1)}, {A(r, 2)})"
            return gen, True
        if name == "cudaGetDeviceCount" and n >= 1:
            return (lambda r: f"{_deref(A(r, 0))} = cu2sycl::device_count()"), True
        if name in ("cudaGetDriverEntryPoint", "cudaGetDriverEntryPointByVersion") and n >= 2:
            # there is no CUDA driver: every symbol is reported missing
            st = n - 1 if n >= (5 if name.endswith("ByVersion") else 4) else None
            return (lambda r: f"cu2sycl::get_driver_entry_point({A(r, 0)}, {A(r, 1)}, "
                              f"{A(r, st) if st is not None else 'nullptr'})"), False
        if name == "cudaGetDevice" and n >= 1:
            return (lambda r: f"{_deref(A(r, 0))} = cu2sycl::get_device()"), True
        if name == "cudaSetDevice" and n >= 1:
            return (lambda r: f"cu2sycl::set_device({A(r, 0)})"), False
        if name == "cudaGetDeviceProperties" and n >= 2:
            return (lambda r: f"{_deref(A(r, 0))} = cu2sycl::device_properties({A(r, 1)})"), True
        if name == "cudaDeviceGetLimit" and n >= 2:
            return (lambda r: f"cu2sycl::device_get_limit({A(r, 0)}, {A(r, 1)})"), False
        if name == "cudaMemGetInfo" and n >= 2:
            return (lambda r: f"cu2sycl::mem_get_info({A(r, 0)}, {A(r, 1)})"), False
        if name == "cudaDeviceGetStreamPriorityRange" and n >= 2:
            # SYCL queues have no priorities here: a single level 0
            return (lambda r: f"cu2sycl::stream_priority_range({A(r, 0)}, {A(r, 1)})"), True
        if name == "cudaStreamGetPriority" and n >= 2:
            return (lambda r: f"(*({A(r, 1)}) = 0, 0)"), True
        if name == "cudaDeviceGetAttribute" and n >= 3:
            a1 = f.compact(*args[1])
            if a1.startswith("cudaDevAttr") and a1[len("cudaDevAttr"):] in DEV_ATTRS:
                field_ = DEV_ATTRS[a1[len("cudaDevAttr"):]]
                return (lambda r: f"cu2sycl::device_attribute({A(r, 0)}, {A(r, 2)}, "
                                  f"[](const cu2sycl::device_prop &p_) {{ return (int)(p_.{field_}); }})"), False
            if not a1.startswith("cudaDevAttr"):
                # an attribute held in a variable: looked up at run time
                return (lambda r: f"cu2sycl::device_attribute_by_id({A(r, 0)}, (int)({A(r, 1)}), {A(r, 2)})"), False
            self.diags.warn(f, p, "DEVICE-ATTR", f"device attribute '{a1}' has no SYCL equivalent; reported as 0")
            return (lambda r: f"cu2sycl::device_attribute({A(r, 0)}, {A(r, 2)}, "
                              f"[](const cu2sycl::device_prop &) {{ return 0; }})"), False
        if name in self.proj.funcs or name in self.proj.user_macros or name in RUNTIME_NAMED_APIS:
            return None                           # the program's own 'cudaCheck' etc.; texture.hpp's
        self.diags.warn(f, p, "UNSUPPORTED-API", f"CUDA runtime API '{name}' is not translated")
        return None

    def _kernel_thread_bound(self, name: str) -> str | None:
        """The maxThreads of __launch_bounds__ on the (non-template) kernel 'name',
        as a host expression ('(int)(128)'): the attribute and block-size queries
        report it (the bound reaches only the device compile)."""
        name = name.lstrip("&").strip()
        if not re.fullmatch(r"[A-Za-z_]\w*", name):
            return None
        if name.endswith("_ptr_") and name[:-len("_ptr_")] in self.proj.funcs:
            name = name[:-len("_ptr_")]   # the kernel's host launch stub (kernel_ptrs.py)
        kdef = next((d for d in self.proj.funcs.get(name, []) if d.body), None)
        if kdef is None or kdef.tparams:
            return None
        lb = _launch_bounds(kdef, {})
        return f"(int)({lb[0]})" if lb else None

    def _async_op(self, op: str, q: str, a: str, b: str, n: str) -> str:
        """Asynchronous memcpy/memset; event-free when the backend allows it."""
        if self.opts.eventless:
            return f"cu2sycl::{op}({q}, {a}, {b}, {n})"
        return f"{q}.{op}({a}, {b}, {n})"

    def _is_device_ptr(self, rng) -> bool:
        """Is the pointer argument rooted at a variable allocated with cudaMalloc?"""
        f = self.f
        a, b = rng
        while a < b and f.t(a) in ("(", "&"):
            a += 1
        while a < b and f.t(a) == "(" or (a < b and f.t(a) in ("void", "char", "*", ")")):
            a += 1
        return a < b and f.is_ident(a) and f.t(a) in self.proj.device_allocs

    def _no_streams(self) -> bool:
        """Without explicit streams every operation is on the one in-order
        queue, so dropping a host wait cannot reorder anything."""
        return not self.proj.uses_streams

    def _launch(self, ctx: Ctx, ln: Launch) -> None:
        f, rw, proj = self.f, self.rw, self.proj
        for a, b in list(ln.cfg) + list(ln.args):     # managed variables in the launch's host expressions
            for x in range(a, b):
                self._managed_ref(ctx, x)
        alias = self._kernel_alias(ln) if ln.callee not in proj.funcs else None
        if not alias and ln.callee not in proj.funcs and self._is_ptr_var(ln):
            # launch through a kernel pointer: it holds a kernel's host launch
            # stub (kernel_ptrs.py), which receives the configuration this way
            cfg = ln.cfg
            has_semi = f.t(ln.stmt[1]) == ";"

            def gen(r):
                c = [r(*x) for x in cfg] + ["1", "1", "0", "nullptr"][len(cfg):]
                callee = r(*ln.callee_range)
                if ln.targs is not None:
                    callee += "<" + ", ".join(t.strip() for t in ln.targs) + ">"
                args = "".join(", " + r(*a) for a in ln.args)
                return f"cu2sycl::launch_ptr({callee}, {c[0]}, {c[1]}, {c[2]}, {c[3]}{args})" + (";" if has_semi else "")
            rw.replace(ln.stmt[0], ln.stmt[1] + 1 if has_semi else ln.stmt[1], gen)
            if len(ln.cfg) < 2:
                self.diags.error(f, ln.stmt[0], "LAUNCH-CONFIG", "kernel launch without grid/block configuration")
            return
        kname = ln.callee
        if alias:
            # 'auto kern = fill<int>; kern<<<..>>>(..)': launch the kernel itself
            kname, targs = alias
            ln = Launch(ln.file, ln.func, ln.callee, ln.callee_range, targs if ln.targs is None else ln.targs,
                        ln.cfg, ln.args, ln.stmt, ln.is_stmt)
        for imp in proj.implicit_of(kname):
            if imp.kind == "sym" and imp.targs is None:
                plan = self._launch_sym(kname, imp, self.unit.file)
                if plan is None:
                    self._declare_symbol(imp.sym, ctx)
                elif plan[0] not in self.__dict__.setdefault("_declared_accessors", set()):
                    self._declared_accessors.add(plan[0])
                    self.rw.insert_before(0, f"void* {plan[0]}();  // cu2sycl: a file-local device symbol "
                                             "of another translation unit\n")
        gen = self._launch_gen(ctx, ln, kname)
        end = ln.stmt[1] + 1 if f.t(ln.stmt[1]) == ";" else ln.stmt[1]
        rw.replace(ln.stmt[0], end, gen)
        if not ln.cfg or len(ln.cfg) < 2:
            self.diags.error(f, ln.stmt[0], "LAUNCH-CONFIG", "kernel launch without grid/block configuration")

    def _is_ptr_var(self, ln: Launch) -> bool:
        """Is the launch callee a variable (a kernel pointer): a parameter,
        local or template parameter of the launching function, or a variable
        declared at file scope?"""
        f, fn, name = self.f, ln.func, ln.callee
        if not name.isidentifier():
            return True                      # 'table[i]', 'ops.kernel'
        if fn is not None:
            if name in {tp.name for tp in fn.tparams} or name in self._local_names(fn):
                return True
            lb = fn.body[0] if fn.body else ln.stmt[0]
            for p in range(lb, ln.stmt[0]):       # 'void (*name)(...) = ...' declarator
                if f.t(p) == name and f.t(p - 1) in ("*", "const") and f.t(p + 1) == ")" and f.t(p + 2) == "(":
                    return True
        for p in range(len(f.sig) - 1):
            if f.t(p) == name and f.t(p + 1) in ("=", ";", ",", "{") and f.t(p - 1) not in (".", "->", "::") and \
                    (f.is_ident(p - 1) or f.t(p - 1) in ("*", ">", ")")) and f.t(p - 1) not in ("return", "case"):
                return True
        return False

    def _kernel_alias(self, ln: Launch):
        """'auto kern = fill<int>;' (or '= &fill;') before 'kern<<<..>>>' in the
        launching function: (kernel name, template argument texts or None)."""
        f, fn = self.f, ln.func
        if fn is None or not getattr(fn, "body", None):
            return None
        found = None
        for q in range(fn.body[0] + 1, ln.stmt[0]):
            if f.t(q) == ln.callee and f.t(q - 1) == "auto" and f.t(q + 1) == "=":
                r = q + 2 + (f.t(q + 2) == "&")
                k = f.t(r)
                if k.endswith(STUB_SUFFIX) and k[:-len(STUB_SUFFIX)] in self.proj.kernel_names:
                    k = k[:-len(STUB_SUFFIX)]        # the kernel's host launch stub (kernel_ptrs.py)
                if k in self.proj.kernel_names:
                    if f.t(r + 1) == "<":
                        e = f.skip_angles(r + 1)
                        targs = [f.text_of(x, y).strip() for x, y in f.split_commas(r + 2, e - 1)]
                        found = (k, targs) if f.t(e) == ";" else None
                    else:
                        found = (k, None) if f.t(r + 1) == ";" else None
                else:
                    found = None
            elif f.t(q) == ln.callee and f.t(q + 1) == "=" and f.t(q - 1) not in ("auto",):
                found = None                     # reassigned: a real kernel pointer
        return found

    _WIDE_TYPES = {"size_t", "long", "int64_t", "uint64_t", "ssize_t", "ptrdiff_t", "intptr_t", "uintptr_t",
                   "longlong", "ulonglong"}
    _ID_RANGE_HINT = ("DPC++ assumes by default that global ids fit in an int and aborts such a launch at run "
                      "time; build with -fno-sycl-id-queries-fit-in-int if it can")

    def _check_id_range(self, ln: Launch, kname: str) -> None:
        """Warn (ID-RANGE-INT) when a launch's global range can exceed INT_MAX:
        the work-item count is a constant above INT_MAX, or the grid size is
        computed from a 64-bit value (a 64-bit variable or a cast to one)."""
        f, proj = self.f, self.proj
        if len(ln.cfg) < 2:
            return
        texts = [f.compact(*ln.cfg[i]) for i in (0, 1)]
        consts = dict(proj.int_consts)

        def value(t: str):
            m = re.fullmatch(r"\s*dim3\s*[({](.*)[)}]\s*", t)
            parts = [x for x in (m.group(1).split(",") if m else [t])]
            total = 1
            for x in parts:
                x = re.sub(r"\b([A-Za-z_]\w*)\b", lambda mm: str(consts[mm.group(1)]) if mm.group(1) in consts else mm.group(0), x)
                x = re.sub(r"(?<=\d)[uUlL]+\b", "", x)
                if not re.fullmatch(r"[\d\s+\-*/%()]+", x):
                    return None
                try:
                    total *= int(eval(x.replace("/", "//"), {"__builtins__": {}}))
                except Exception:  # noqa: BLE001
                    return None
            return total

        g, b = value(texts[0]), value(texts[1])
        if g is not None and b is not None and g * b > 2**31 - 1:
            self.diags.warn(f, ln.stmt[0], "ID-RANGE-INT",
                            f"launch of '{kname}' has {g * b} work-items (> INT_MAX). {self._ID_RANGE_HINT}")
            return
        a0, b0 = ln.cfg[0]
        toks = [f.t(x) for x in range(a0, b0)]
        wide = any(t in self._WIDE_TYPES for t in toks)          # casts such as (size_t)n
        if not wide and ln.func is not None:
            lo = ln.func.lparen if getattr(ln.func, "lparen", None) is not None else 0
            names = {t for x, t in zip(range(a0, b0), toks) if f.is_ident(x) and f.t(x - 1) not in (".", "->")}
            for x in range(lo, ln.stmt[0]):
                if f.t(x) in names and f.t(x + 1) in ("=", ";", ",", ")", "(", "{", "["):
                    q = x - 1
                    while f.t(q) in ("const", "*", "&", "unsigned", "signed", "volatile"):
                        if f.t(q) == "*":
                            break
                        q -= 1
                    if f.t(q) in self._WIDE_TYPES or (f.t(q) == "long" and f.t(q - 1) == "long"):
                        wide = True
                        break
        if wide:
            self.diags.warn(f, ln.stmt[0], "ID-RANGE-INT",
                            f"the grid of '{kname}' is computed from a 64-bit value, so the launch may have more "
                            f"than INT_MAX work-items. {self._ID_RANGE_HINT}")

    def _launch_gen(self, ctx: Ctx, ln: Launch, kname: str):
        f, rw, proj = self.f, self.rw, self.proj
        self._check_id_range(ln, kname)
        if re.search(r"^[ \t]*#", f.text_of(*ln.stmt), re.M):
            self.diags.warn(f, ln.stmt[0], "LAUNCH-PP", f"preprocessor directives inside the launch of '{kname}': "
                            "the translation keeps every argument as written; check the inactive branch "
                            "did not shift the arguments")
        D = proj.dims.get(kname, 3)
        imps = proj.implicit_of(kname)
        kdef = next((d for d in proj.funcs.get(kname, []) if d.body), None)
        if kdef is None:
            kdef = next(iter(proj.funcs.get(kname, [])), None)
        if kdef is None:
            self.diags.warn(f, ln.stmt[0], "UNKNOWN-KERNEL",
                            f"definition of kernel '{kname}' not found; assuming no implicit parameters")
        pnames = kdef.param_names() if kdef else []
        indent = f.line_indent(ln.stmt[0])
        stmt_end = ln.stmt[1]
        has_semi = f.t(stmt_end) == ";"
        if not ln.is_stmt:
            self.diags.warn(f, ln.stmt[0], "LAUNCH-EXPR", "kernel launch used inside an expression")
        sg = None
        if proj.sg_required.get(kname):
            sg = self.opts.narrow_width if kname in self.opts.narrow_kernels else self.opts.sg_size
        linear = kname in proj.linear
        locals_ = self._locals  # bind now: gen() runs at render time
        # resolve the queue eagerly (marks the host function as needing it)
        q_eager, _ = self._stream(ctx, f, ln.cfg[3] if len(ln.cfg) > 3 else None)
        for imp in imps:
            if imp.kind == "sym" and imp.targs is not None and imp.owner != kname and self._vt_dependent(imp):
                self.diags.warn(f, ln.stmt[0], "VAR-TEMPLATE-SYMBOL",
                                f"'{imp.sym.name}<{', '.join(imp.targs)}>' is named in '{imp.owner}' with its "
                                f"template parameters; the launch of '{kname}' assumes the kernel's parameters "
                                "have the same names")
        tmap: dict[str, str] = {}
        if kdef and kdef.tparams and ln.targs:
            for tp, ta in zip(kdef.tparams, ln.targs):
                tmap[tp.name] = ta.strip()

        def gen(r):
            hoist: list[str] = []
            cg: list[str] = []
            uses_item_name = any(re.search(r"\bitem\b", f.text_of(a, b)) for a, b in ln.args + ln.cfg)
            lam_item = "it" if uses_item_name else "item"

            # --- launch configuration ---------------------------------
            def cfg_txt(i):
                return r(*ln.cfg[i]) if i < len(ln.cfg) else "1"

            def has_call(i):
                if i >= len(ln.cfg):
                    return False
                a, b = ln.cfg[i]
                return any(f.t(x) == "(" and f.is_ident(x - 1) and f.t(x - 1) not in ("dim3",) for x in range(a, b))

            def comps(i, var):
                """components (x, y, z) texts for cfg i"""
                if i >= len(ln.cfg):
                    return ["1", "1", "1"]
                a, b = ln.cfg[i]
                cls = proj.launch_dims(ln, i)
                toks = [f.t(x) for x in range(a, b)]
                if toks and toks[0] == "dim3" and f.t(a + 1) in ("(", "{") and f.close_of(a + 1) == b - 1 \
                        and len(f.split_commas(a + 2, b - 1)) == 1 and (
                            cls != 1 or (b - a == 4 and proj.dim3_at(ln, f.t(a + 2)))):
                    # 'dim3(grid)' around a dim3 value: the value itself
                    hoist.append(f"const dim3 {var} = {r(a + 2, b - 1)};")
                    return [f"{var}.x", f"{var}.y", f"{var}.z"]
                if toks and toks[0] == "dim3" and f.t(a + 1) in ("(", "{") and f.close_of(a + 1) == b - 1:
                    parts = [r(x, y) for x, y in f.split_commas(a + 2, b - 1)]
                    if any(f.t(x) == "(" and f.is_ident(x - 1) for x in range(a + 2, b - 1)) and D > 1:
                        hoist.append(f"const dim3 {var}{r(a + 1, b)};" if f.t(a + 1) == "(" else f"const dim3 {var}{r(a + 1, b)};")
                        return [f"{var}.x", f"{var}.y", f"{var}.z"]
                    parts += ["1"] * (3 - len(parts))
                    return parts[:3]
                txt = r(a, b)
                if cls == 1 and not ("dim3" in toks) and not (len(toks) == 1 and proj.dim3_at(ln, toks[0])):
                    if has_call(i) and D > 1:
                        hoist.append(f"const size_t {var} = {txt};")
                        return [var, "1", "1"]
                    # 'cfg.n' / 'p->grid': a member whose type is not visible here
                    # may be a dim3; cu2sycl::dim_x accepts an integer or a dim3
                    if any(t in (".", "->") for t in toks) and \
                            all(t in (".", "->", "::") or f.is_ident(a + k) for k, t in enumerate(toks)) and \
                            toks[-1] not in COMPONENT:
                        return [f"cu2sycl::dim_x({txt})", "1", "1"]
                    return [txt, "1", "1"]
                if len(toks) == 1:
                    return [f"{txt}.x", f"{txt}.y", f"{txt}.z"]
                hoist.append(f"const dim3 {var} = {txt};")
                return [f"{var}.x", f"{var}.y", f"{var}.z"]

            g = comps(0, "grid_")
            b = comps(1, "block_")
            if D == 1:
                if has_call(1):
                    hoist.append(f"const size_t block_ = {b[0]};")
                    b = ["block_", "1", "1"]
                gx, bx = g[0], b[0]
                nd = f"sycl::nd_range<1>(sycl::range<1>({gx}) * {paren(bx)}, sycl::range<1>({bx}))"
            else:
                order = [2, 1, 0][3 - D:]
                gl = ", ".join(g[2 - i] if False else g[[0, 1, 2][2 - i]] for i in [D - 1 - k for k in range(D)])
                # build (slowest .. fastest) = (z, y, x) truncated to D
                gs = [g[c] for c in reversed(range(D))]
                bs = [b[c] for c in reversed(range(D))]
                if len(ln.cfg) >= 2 and len(f.split_commas(*ln.cfg[0])) == 1 and D == 3 and \
                        all(len([f.t(x) for x in range(*ln.cfg[i])]) == 1 for i in (0, 1)) and \
                        all(proj.dim3_at(ln, f.t(ln.cfg[i][0])) for i in (0, 1)):
                    G, B = r(*ln.cfg[0]), r(*ln.cfg[1])
                    rg, rb_ = f"sycl::range<3>({G})", f"sycl::range<3>({B})"
                else:
                    rg = f"sycl::range<{D}>({', '.join(gs)})"
                    rb_ = f"sycl::range<{D}>({', '.join(bs)})"
                if linear:
                    hoist.append(f"const sycl::range<{D}> groups_ = {rg};")
                    hoist.append(f"const sycl::range<{D}> wg_ = {rb_};")
                    hoist.append(f"const cu2sycl::warp_layout<{D}> wl_(wg_, groups_);")
                    nd = "cu2sycl::warp_nd_range(groups_, wg_)"
                else:
                    nd = f"sycl::nd_range<{D}>({rg} * {rb_}, {rb_})"
            # --- shared memory ------------------------------------------
            smem_bytes = cfg_txt(2) if len(ln.cfg) > 2 else None
            q, is_default = self._stream(ctx, f, ln.cfg[3] if len(ln.cfg) > 3 else None)
            kargs: list[str] = []
            n_user = len(ln.args)
            staged_ix = self.proj.ref_params.get(kname, set())
            used_names: set[str] = set()

            def arg_name(i: int) -> str:
                # unique even when the kernel's parameter names repeat or are
                # missing (names taken from an unnamed prototype's types)
                nm = f"{pnames[i]}_arg" if i < len(pnames) else f"arg{i}_"
                if nm in used_names:
                    nm = f"arg{i}_"
                used_names.add(nm)
                return nm

            packs: list[str] = []          # hoisted pack expansions, in order
            user_args = [r(a, b2) for a, b2 in ln.args]
            for i, (a, b2) in enumerate(ln.args):
                txt = r(a, b2)
                if f.t(b2 - 1) == "..." and self._pack_needs_hoist(a, b2 - 1, locals_):
                    # 'expr(p)...' evaluated on the host like every CUDA kernel
                    # argument: pack the values into a tuple, unpack in the kernel
                    j = len(packs)
                    hoist.append(f"auto pk{j}_ = std::make_tuple({txt});")
                    packs.append(f"pk{j}_")
                    kargs.append(f"p{j}_...")
                elif i in staged_ix and i < len(pnames):
                    # large by-value structs are slow kernel arguments in DPC++: pass a
                    # device copy instead (small ones pass through unchanged)
                    nm = arg_name(i)
                    ptype = self._param_type(kdef, i) if kdef else None
                    if ptype in tmap:
                        # 'scale<float><<<..>>>(d, n, 1.5)': the parameter is a float
                        txt = f"static_cast<{tmap[ptype]}>({txt})"
                    st = "stage_plain" if (kname, i) in self.proj.ref_plain else "stage"
                    hoist.append(f"auto {nm} = cu2sycl::{st}({q}, {txt});")
                    kargs.append(f"cu2sycl::unstage({nm})")
                elif self._needs_hoist(a, b2, locals_):
                    nm = arg_name(i)
                    hoist.append(f"auto {nm} = {txt};")
                    kargs.append(nm)
                else:
                    kargs.append(txt)
            for imp in imps:
                if imp.kind == "item":
                    kargs.append(lam_item)
                elif imp.kind == "smem":
                    sd = imp.shared
                    pn = imp.param_name(kdef.qualname if kdef else kname)
                    acc = f"{pn}_acc"
                    ty = subst_words(sd.type_text, tmap)
                    dims = [subst_words(d, tmap) for d in sd.dims]
                    count = " * ".join(paren(d) if len(dims) > 1 else d for d in dims) if dims else "1"
                    cg.append(f"sycl::local_accessor<{ty}, 1> {acc}(sycl::range<1>({count}), cgh);")
                    vol = "volatile " if sd.is_volatile else ""
                    if dims:
                        kargs.append(f"*reinterpret_cast<{vol}{ty}(*){''.join('[' + d + ']' for d in dims)}>(&{acc}[0])")
                    else:
                        kargs.append(f"{acc}[0]")
                elif imp.kind == "dyn":
                    if smem_bytes is None:
                        self.diags.warn(f, ln.stmt[0], "DYN-SMEM-SIZE",
                                        f"kernel '{kname}' uses extern __shared__ memory but the launch passes no size")
                        cnt = "1"
                    else:
                        cnt = f"({paren(smem_bytes)} + 15) / 16"
                    cg.append(f"cu2sycl::dynamic_smem dyn_smem_acc(sycl::range<1>({cnt}), cgh);")
                    kargs.append("&dyn_smem_acc[0]")
                elif imp.kind == "sym":
                    pn = imp.param_name(kname)
                    nm = f"{pn}_ptr"
                    if imp.targs is None:
                        cond = self._sym_condition(imp.sym)
                        if cond:
                            # declared only under '#if C' (CUTLASS's synclog_buf under
                            # CUTLASS_ENABLE_SYNCLOG): the kernel's uses sit under the same
                            # condition, so without it there is no symbol and nothing to pass
                            t = imp.sym.type_text + "".join(f"[{d}]" for d in imp.sym.dims)
                            hoist.append(f"\n#if {cond}")
                            hoist.append(f"auto* {nm} = {self._sym_ptr(kname, imp, ctx)};")
                            hoist.append(f"\n#else")
                            hoist.append(f"std::add_pointer_t<{t}> {nm} = nullptr;")
                            hoist.append(f"\n#endif")
                        else:
                            hoist.append(f"auto* {nm} = {self._sym_ptr(kname, imp, ctx)};")
                    elif not self._vt_dependent(imp):
                        hoist.append(f"auto* {nm} = {imp.sym.name}<{', '.join(imp.targs)}>.ptr();")
                    else:
                        # 'v<T>' with T a template parameter of the kernel: resolve T the way
                        # the kernel call deduces it, through an unevaluated mirror declaration
                        targs = "<" + ", ".join(t.strip() for t in ln.targs) + ">" if ln.targs else ""
                        hoist.append(f"auto* {nm} = decltype({kname}{VT_SUFFIX}{targs}"
                                     f"({', '.join(user_args)}))::{pn}_ptr();")
                    kargs.append(f"*{nm}")
            kfd = self._first_default(kname)
            if kfd is not None and kfd < n_user:
                kargs = kargs[:kfd] + kargs[n_user:] + kargs[kfd:n_user]
            callee = r(*ln.callee_range) if kname == ln.callee else kname
            lb_ref = self._launch_bounds_ref(ln, kname, callee)
            if ln.targs is not None:
                callee += "<" + ", ".join(t.strip() for t in ln.targs) + ">"
            attr = f" [[sycl::reqd_sub_group_size({sg})]]" if sg else ""
            if kdef is not None and _all_pointer_params_restrict(kdef):
                # CUDA promises the pointers do not alias; captured into the
                # lambda they lose __restrict__, and with it read-only
                # (ld.global.nc) loads and free scheduling around stores
                attr += " [[intel::kernel_args_restrict]]"
            # the kernel body is inlined into the SYCL kernel: as a separate
            # function its pointer parameters (dynamic shared memory included)
            # are generic, and LLVM can no longer prove which accesses are to
            # shared memory (generic ld/st, 64-bit addresses, more registers)
            call = f"{ALWAYS_INLINE_CALL}{callee}({', '.join(kargs)});"
            for j in reversed(range(len(packs))):
                call = f"std::apply([&](auto... p{j}_) {{ {call} }}, pk{j}_);"
            ind2 = indent + "    "
            lbs = _launch_bounds(kdef, tmap) if kdef is not None else None
            if lb_ref is not None:
                # evaluated in the kernel's own scope (names of its namespace,
                # its class's members): the helper next to its declaration
                lbs = (f"{lb_ref}.nt", f"{lb_ref}.mb")
            if lbs is None and len(ln.cfg) > 1:
                # a large constant block without __launch_bounds__: nvcc's code fits it
                # (registers), the SYCL compiler does not know it -- give it the bound
                nb = self._const_block_threads(ctx, ln)
                if nb is not None and nb > 512:
                    lbs = (str(nb), "1")
                elif nb is None and ctx.fn is not None:
                    # 'k<BT><<<g, BT>>>' in a function template: the block is a
                    # compile-time value of each instantiation (cub's tests launch
                    # 1024 threads that way); bound the kernel by it
                    bt = f.compact(*ln.cfg[1]).replace(" ", "")
                    if any(tp.kind == "value" and tp.name == bt for tp in ctx.fn.tparams):
                        lbs = (bt, "1")
            props = pre = ""
            if lbs is not None:
                # __launch_bounds__ -> .maxntid (the bounds<Tag>() kernel property
                # passed with the launch) / .minnctapersm (CU2SYCL_MIN_BLOCKS on
                # the lambda); the kernel stays a plain lambda, whose captures
                # DPC++ passes as separate parameters
                k = self.__dict__.setdefault("_lb_count", [0])
                tag = f"c2s_lb{k[0]}_"
                k[0] += 1
                if lb_ref is not None:
                    # the helper is called in the launch's scope (its template
                    # arguments may name the enclosing lambda's parameters, e.g.
                    # ggml's [&](auto dim) launchers, which a local class cannot
                    # use); the tag reads the constexpr result.  The helper itself
                    # gives the host pass placeholders.
                    hoist.append(f"constexpr cu2sycl::launch_bounds_t {tag}v_ = {lb_ref};")
                    hoist.append(f"struct {tag} {{ "
                                 f"static constexpr int c2s_threads() {{ return {tag}v_.nt; }} "
                                 f"static constexpr int c2s_blocks() {{ return {tag}v_.mb; }} }};")
                else:
                    # the bounds are evaluated in the device pass only (host: placeholders)
                    hoist.append(f"struct {tag} {{ "
                                 f"static constexpr int c2s_threads() {{ return CU2SYCL_DEVICE_VALUE(({lbs[0]}), 1024); }} "
                                 f"static constexpr int c2s_blocks() {{ return CU2SYCL_DEVICE_VALUE(({lbs[1]}), 1); }} }};")
                props = f"cu2sycl::bounds<{tag}>(), "
                # before the parameter list: it appertains to the call operator
                # (DPC++ rejects it after the parameters, on the lambda's type)
                pre = f" CU2SYCL_MIN_BLOCKS({tag}::c2s_blocks()) "
                attr = " __attribute__((always_inline))" + attr
            if cg:
                inner = ind2 + "    "
                if self.opts.eventless:
                    lines = [f"cu2sycl::submit({q}, [&](sycl::handler& cgh) {{"]
                    lines += [f"{ind2}{c}" for c in cg]
                    lines.append(f"{ind2}cu2sycl::launch(cgh,")
                else:
                    lines = [f"{q}.submit([&](sycl::handler& cgh) {{"]
                    lines += [f"{ind2}{c}" for c in cg]
                    # cu2sycl::launch passes the dynamic shared memory size
                    # (cu2sycl::dynamic_smem) as a launch property
                    lines.append(f"{ind2}cu2sycl::launch(cgh,")
                lines.append(f"{inner}{nd},")
                if linear:
                    lines.append(f"{inner}{props}[=]{pre}(sycl::nd_item<{D}> it_){attr} {{")
                    lines.append(f"{inner}    const cu2sycl::warp_item<{D}> {lam_item}(it_, wl_);")
                else:
                    lines.append(f"{inner}{props}[=]{pre}(sycl::nd_item<{D}> {lam_item}){attr} {{")
                lines.append(f"{inner}    {call}")
                lines.append(f"{inner}}});")
                lines.append(f"{indent}}})")
            else:
                lines = [f"cu2sycl::launch({q}," if self.opts.eventless else
                         f"cu2sycl::parallel_for({q}," if props else f"{q}.parallel_for("]
                lines.append(f"{ind2}{nd},")
                if linear:
                    lines.append(f"{ind2}{props}[=]{pre}(sycl::nd_item<{D}> it_){attr} {{")
                    lines.append(f"{ind2}    const cu2sycl::warp_item<{D}> {lam_item}(it_, wl_);")
                else:
                    lines.append(f"{ind2}{props}[=]{pre}(sycl::nd_item<{D}> {lam_item}){attr} {{")
                lines.append(f"{ind2}    {call}")
                lines.append(f"{ind2}}})")
            body = ("\n" + indent).join([lines[0]]) + "\n" + "\n".join(lines[1:])
            if hoist:
                hs = "".join(f"\n{ind2}{h}" for h in hoist)
                body2 = body.replace("\n", "\n    ")
                # a statement inside the block even when the launch had no ';' (a macro argument)
                return "{" + hs + f"\n{ind2}" + body2 + ";" + f"\n{indent}}}"
            return body + (";" if has_semi else "")

        return gen

    def _pack_needs_hoist(self, a: int, b: int, locals_: set[str]) -> bool:
        """Pattern [a, b) of a pack expansion 'pattern...': a bare parameter
        pack ('args...') is captured by value as is; anything else that reads
        memory or calls a function must run on the host."""
        f = self.f
        if b - a == 1 and f.is_ident(a):
            return False
        return any(f.t(x) in ("->", "[", "(", ".", "*", "&") for x in range(a, b))

    def _needs_hoist(self, a: int, b: int, locals_: set[str]) -> bool:
        f = self.f
        if b - a == 1:
            k = f.kind(a)
            if k in (K.NUMBER, K.STRING, K.CHAR):
                return False
            if f.is_ident(a):
                g = self.proj.globals.get(f.t(a))
                if g is not None and g.space == "managed":
                    return True                      # read on the host: '(*m.ptr())'
                # an object-like macro for a constant ('#define M 17') stays in the
                # kernel call, where DPC++ can fold it as nvcc folds a literal argument
                return f.t(a) not in locals_ and f.t(a) not in ("true", "false", "nullptr", "NULL") \
                    and f.t(a) not in self.proj.const_macros
        if f.t(b - 1) == "...":
            return False  # pack expansion: cannot be bound to one variable
        for x in range(a, b):
            # 'obj.member': '[=]' would capture all of 'obj' (maybe not copyable,
            # e.g. a pool allocation); copy just the member before the launch
            if f.t(x) == "." and f.is_ident(x - 1) and f.is_ident(x + 1) and f.t(x - 2) not in (".", "->", "::"):
                return True
            t = f.t(x)
            if t == "(" and f.is_ident(x - 1) and f.t(x - 1) not in ("sizeof",):
                return True
            # memory reads (host arrays, pointers, references) happen on the host
            # at launch time in CUDA: evaluate them before the kernel
            if t in ("[", "->"):
                return True
            if t in ("*", "&") and (x == a or f.t(x - 1) in ("(", ",", "+", "-", "*", "/", "=", "?", ":")):
                return True
            if t in ("this", "->", "new", "++", "--", "=", "+=", "-="):
                return True
            if f.is_ident(x) and f.t(x - 1) not in (".", "->", "::") and f.t(x + 1) not in ("::", "(") \
                    and t not in locals_ and t not in TYPE_KEYWORDS \
                    and (not t[0].isupper() or t in _host_globals(self.proj)) \
                    and t not in ("sizeof", "true", "false", "nullptr"):
                return True
        return False

    # ------------------------------------------------------------------
    # preprocessor pass (on rendered output)
    # ------------------------------------------------------------------
    def _pp_pass(self, text: str) -> str:
        lines = text.split("\n")
        out: list[str] = []
        inserted = False
        uses_arch = "__CUDA_ARCH_LIST__" in text
        arch_noted = False
        is_cu = self.f.path.suffix.lower() in (".cu", ".cuh")
        # a header that also tells the CUDA / HIP compilers apart itself is a
        # multi-backend library: its SYCL branches are its own port for a SYCL
        # compiler (c10::Half's sycl::half conversions stand in for the
        # __half ones it declares under __CUDACC__), so they keep their meaning
        own_sycl_port = _PORTABLE_GUARD.search(self.f.text) is not None
        # ... and there nvcc's identity macros keep their SYCL-compiler meaning
        cudacc = not own_sycl_port_toks(self.f.toks)
        i = 0
        while i < len(lines):
            line = lines[i]
            # gather continuation lines
            full = line
            j = i
            while full.rstrip("\r").endswith("\\") and j + 1 < len(lines):
                j += 1
                full += "\n" + lines[j]
            st = full.lstrip()
            if cudacc and re.match(r"#\s*(if|ifdef|ifndef|elif)\b", st) and _CUDACC_GUARD.search(st):
                full = _cudacc_guard(full)
                st = full.lstrip()
            elif re.match(r"#\s*(if|ifdef|ifndef|elif)\b", st) and "__NVCC__" in st:
                full = _nvcc_directive(full)
                st = full.lstrip()
            if st.startswith("#"):
                m = re.match(r"#\s*include\s*([<\"])([^>\"]+)[>\"]", st)
                if m:
                    hdr = m.group(2).strip()
                    base = hdr.split("/")[-1]
                    local = m.group(1) == '"' and \
                        resolved(self.f.path.parent / hdr) in self.proj.unit_paths()
                    lib = None if local else unsupported_lib(hdr)
                    if lib:
                        self.diags.error(self.f, -1, "UNSUPPORTED-LIB",
                                         f"<{hdr}>: {lib} has no SYCL mapping in cu2sycl; calls into it are "
                                         "left untranslated and need a SYCL library (oneMKL, oneDPL, ...) or a port")
                    if hdr == "omp.h" and not local:
                        # DPC++'s open-source clang ships no OpenMP runtime: without
                        # <omp.h>, the serial OpenMP API (the pragmas are ignored)
                        ind_ = full[:len(full) - len(full.lstrip())]
                        out.append(f"{ind_}#if __has_include(<omp.h>)\n{full.rstrip()}\n{ind_}#else\n"
                                   f'{ind_}#include "cu2sycl/omp_serial.hpp"\n{ind_}#endif')
                        i = j + 1
                        continue
                    shim_hdr = shim_header(hdr)
                    if shim_hdr and not local:
                        if not inserted:
                            out.extend(self._include_lines())
                            inserted = True
                        shim = f'#include "cu2sycl/{shim_hdr}"'
                        if shim not in out:
                            out.append(shim)
                        i = j + 1
                        continue
                    if (base in CUDA_INCLUDES or hdr.startswith("cooperative_groups")) and not local:
                        if not inserted:
                            out.extend(self._include_lines())
                            inserted = True
                        i = j + 1
                        continue
                    if (hdr.endswith(".cuh") or hdr.endswith(".cu") or (hdr.endswith(".c") and local)) and \
                            (m.group(1) == '"' or self._project_header(hdr)):
                        # a '.c' file the project translates is written as .cpp
                        # '<ops.cuh>' found through an include directory is a project
                        # header too (it is translated to ops.hpp)
                        tgt = Path(hdr)
                        if _out_key(self.f.path.parent / hdr) in _KEEP_SUFFIX:
                            tgt = Path(hdr + (".hpp" if hdr.endswith(".cuh") else ".cpp"))
                        new = str(out_name(tgt) if tgt.suffix in (".cu", ".cuh", ".c") else tgt).replace("\\", "/")
                        full = full.replace(hdr, new, 1)
                elif re.match(r"#\s*(if|ifdef|ifndef|elif)\b", st) and _SYCL_GUARD.search(st) and not own_sycl_port:
                    # the CUDA source's own SYCL branches are dead under nvcc; keep them dead
                    full = _dead_sycl_guard(full)
                elif re.match(r"#\s*(if|ifdef|ifndef|elif)\b", st) and "__CUDA_ARCH__" in st:
                    full, arch_value = _arch_directive(full)
                    if arch_value and not arch_noted:
                        arch_noted = True
                        self.diags.note(self.f, -1, "CUDA-ARCH",
                                        f"__CUDA_ARCH__ comparisons resolve to {self.opts.cuda_arch} in device code "
                                        f"(--cuda-arch; undefined on the host)")
                    uses_arch |= arch_value
                elif re.match(r"#\s*define\s+[A-Za-z_]\w*\s+#\s*pragma\b", st) and "\n" not in full:
                    # '#define UNROLL #pragma unroll': nvcc's front end expands the
                    # directive, clang rejects a '#' in an object-like macro body
                    # ("expected expression"); _Pragma is the portable spelling
                    mp = re.match(r"(\s*#\s*define\s+[A-Za-z_]\w*\s+)#\s*pragma\s+(.*?)\s*(//.*)?$", full)
                    if mp:
                        arg = mp.group(2).replace("\\", "\\\\").replace('"', '\\"')
                        full = f'{mp.group(1)}_Pragma("{arg}"){"  " + mp.group(3) if mp.group(3) else ""}'
                elif re.match(r"#\s*(if|ifdef|ifndef|elif)\b", st) and \
                        re.search(r"\b(CUDA_VERSION|CUDART_VERSION|__CUDACC_VER_MAJOR__|__CUDACC_VER_MINOR__)\b", st):
                    self.diags.warn(self.f, -1, "VERSION-GUARD",
                                    f"'{st.strip()}' tests the CUDA version: CUDART_VERSION and CUDA_VERSION are "
                                    "12000 in the SYCL build (cu2sycl/runtime.hpp, override with -D), "
                                    "__CUDACC_VER_MAJOR__/MINOR__ follow it (12.0); check that the selected branch "
                                    "does not rely "
                                    "on CUDA-only builtins")
                elif re.match(r"#\s*define\b", st):
                    full = fold_pow_text(self._macro(full))
                    full, used = _arch_value_uses(full)
                    uses_arch |= used
            elif "__CUDA_ARCH__" in full:
                full, used = _arch_value_uses(full)
                uses_arch |= used
            out.extend(full.split("\n"))
            i = j + 1
        if not inserted and (is_cu or re.search(r"\b(sycl|cu2sycl)::", text)):
            # insert after leading comment block / pragma once
            k = 0
            while k < len(out) and (out[k].strip().startswith("//") or out[k].strip() == "" or
                                    out[k].strip().startswith("#pragma once")):
                k += 1
            out[k:k] = self._include_lines()
            inserted = True
        if uses_arch or (inserted and self.opts.cuda_arch != DEFAULT_CUDA_ARCH):
            # one arch level per translation; the runtime (device properties)
            # reads the same macro, so host-side dispatch on the compute
            # capability agrees with the device-side #if branches.  Files that
            # include the runtime get the prologue first unless the level is the
            # default, which is also the runtime's fallback (compute capability 8.0)
            k = 0
            while k < len(out) and (out[k].strip().startswith("//") or out[k].strip() == "" or
                                    out[k].strip().startswith("#pragma once")):
                k += 1
            out[k:k] = arch_prologue(self.opts.cuda_arch)
        if inserted and is_cu and any(_COMPLEX_SHIMS.search(ln) for ln in out):
            # DPC++'s <complex> wrapper calls clog() unqualified: included after a
            # 'using namespace std;' in one of the program's headers (which come
            # ahead of the runtime include), through thrust.hpp, cufft.hpp ..., that
            # call is ambiguous with std::clog.  Included first, it is parsed before.
            k = 0
            while k < len(out) and (out[k].strip().startswith("//") or out[k].strip() == ""):
                k += 1
            out[k:k] = ["#include <complex>  // cu2sycl: before the program's headers (see the runtime shims)"]
        return "\n".join(out)

    def _project_header(self, hdr: str) -> bool:
        """Is '<hdr>' (an angle-bracket include) one of the project's files, as
        found through an include directory?  Matched on trailing path components."""
        want = tuple(p for p in hdr.split("/") if p not in ("", "."))
        if not want or ".." in want:
            return False
        return any(path.parts[-len(want):] == want for path in self.proj.unit_paths())

    def _include_lines(self) -> list[str]:
        lines = ["#include <sycl/sycl.hpp>"]
        p = self.proj
        # CUDA's global overloads clash only with global ones of the project
        # (or macros); a namespaced template max (cute::max) coexists with
        # them in CUDA, where 'max(float, float)' still means fmaxf
        # the program's own non-template min/max would clash with the runtime's
        # global overloads; a template one coexists with them (as with CUDA's)
        # (overloads for the program's own types, 'int2 min(int2, int2)', do not)
        own = {n for n in ("min", "max") if any(fn.qualname == n and not fn.in_class and not fn.tparams
                                                and _scalar_params(fn) for fn in p.funcs.get(n, ()))}
        if own or {"min", "max"} & p.user_macros or \
                any(n in ("min", "max") for u in p.units for n, _ in u.plain_protos):
            lines.append("#define CU2SYCL_NO_GLOBAL_MINMAX")
        lines.append('#include "cu2sycl/runtime.hpp"')
        if self.opts.fmad:
            # nvcc compiles device code with --fmad=true: a*b+c may become an FMA
            # across statements.  Clang's default contracts only within one
            # expression and emits mul.rn/add.rn, which ptxas may not fuse.
            lines.append("#pragma clang fp contract(fast)")
        return lines

    def _macro(self, full: str) -> str:
        m = re.match(r"(\s*#\s*define\s+[A-Za-z_]\w*(?:\([^)]*\))?)(.*)", full, re.S)
        if not m:
            return full
        head, body = m.group(1), m.group(2)
        if not re.search(r"\b(cuda\w+|CUDA_SUCCESS|CUresult|CUdevice|cuGetError\w+|threadIdx|blockIdx|blockDim|gridDim|__syncthreads|__shfl\w*|__ld\w+|__trap|__brkpt|atomic\w+|warpSize|__global__|__device__|__host__|__forceinline__|__align__|__launch_bounds__)\b", body):
            # device intrinsics and CUDA math with a device mapping ('sincosf(..)', '__expf(..)')
            if not any(w in INTRINSICS for w in re.findall(r"\b([A-Za-z_]\w*)\s*\(", body)):
                return full
        return head + translate_fragment(body, self.proj)


# ---------------------------------------------------------------------------
# __CUDA_ARCH__ policy
#
# CUDA compiles device code once per target arch with __CUDA_ARCH__ set to that
# arch, and leaves it undefined in the host pass.  SYCL has one device pass and
# no arch number, so cu2sycl resolves the macro against a single arch level
# chosen at translation time (Options.cuda_arch, --cuda-arch):
#   #ifdef __CUDA_ARCH__ / defined(__CUDA_ARCH__)  -> __SYCL_DEVICE_ONLY__
#   __CUDA_ARCH__ in #if / #elif expressions      -> CU2SYCL_CUDA_ARCH, defined
#       only in the device pass, so the host pass sees 0 exactly as in CUDA
#   other value uses (code, #define bodies)        -> CU2SYCL_CUDA_ARCH_LEVEL,
#       defined in both passes (SYCL parses device code in the host pass too)
# The level can be overridden at compile time with -DCU2SYCL_CUDA_ARCH_LEVEL=N.
# The runtime reports it as the device's compute capability, so host code that
# dispatches on cudaDeviceProp::major/minor picks the kernels whose device-side
# branches were compiled.
# ---------------------------------------------------------------------------
DEFAULT_CUDA_ARCH = 800
ARCH_DEVICE = "CU2SYCL_CUDA_ARCH"
ARCH_LEVEL = "CU2SYCL_CUDA_ARCH_LEVEL"


def arch_prologue(level: int) -> list[str]:
    return [f"#ifndef {ARCH_LEVEL}",
            f"#define {ARCH_LEVEL} {level}  // cu2sycl --cuda-arch: CUDA arch level of device code",
            "#endif",
            f"#if defined(__SYCL_DEVICE_ONLY__) && !defined({ARCH_DEVICE})",
            f"#define {ARCH_DEVICE} {ARCH_LEVEL}",
            "#endif",
            # nvcc defines the list of compiled archs in both passes; host code
            # uses it to find the device code that exists (one arch here)
            "#ifndef __CUDA_ARCH_LIST__",
            f"#define __CUDA_ARCH_LIST__ {ARCH_LEVEL}",
            "#endif"]


def _split_comment(line: str) -> tuple[str, str]:
    i = line.find("//")
    return (line, "") if i < 0 else (line[:i], line[i:])


def _nvcc_directive(full: str) -> str:
    """'#if defined(__NVCC__)' asks "is this the CUDA compiler?", mostly to
    gate inline-PTX features (ldmatrix, cvta) and nvcc-only attributes.  The
    translation is the code nvcc would compile, its inline PTX kept for the
    NVIDIA backend, so the test holds (in both passes, as for nvcc); without
    it such code falls into 'unsupported' branches that trap at run time."""
    out = []
    for ln in full.split("\n"):
        code, com = _split_comment(ln)
        code = re.sub(r"^(\s*#\s*)ifdef\s+__NVCC__\b", r"\1if 1 /* __NVCC__ */", code)
        code = re.sub(r"^(\s*#\s*)ifndef\s+__NVCC__\b", r"\1if 0 /* !__NVCC__ */", code)
        code = re.sub(r"\bdefined\s*\(\s*__NVCC__\s*\)|\bdefined\s+__NVCC__\b", "1 /* __NVCC__ */", code)
        out.append(code + com)
    return "\n".join(out)


def _arch_directive(full: str) -> tuple[str, bool]:
    """Rewrite __CUDA_ARCH__ in an #if/#ifdef/#ifndef/#elif directive.
    Returns the new text and whether a value use (needs the prologue) remained."""
    out, value = [], False
    for ln in full.split("\n"):
        code, com = _split_comment(ln)
        code = re.sub(r"^(\s*#\s*if(?:n)?def\s+)__CUDA_ARCH__\b", r"\1__SYCL_DEVICE_ONLY__", code)
        code = re.sub(r"\bdefined\s*\(\s*__CUDA_ARCH__\s*\)", "defined(__SYCL_DEVICE_ONLY__)", code)
        code = re.sub(r"\bdefined\s+__CUDA_ARCH__\b", "defined __SYCL_DEVICE_ONLY__", code)
        if re.search(r"\b__CUDA_ARCH__\b", code):
            value = True
            code = re.sub(r"\b__CUDA_ARCH__\b", ARCH_DEVICE, code)
        out.append(code + com)
    return "\n".join(out), value


def _arch_value_uses(full: str) -> tuple[str, bool]:
    """__CUDA_ARCH__ used as a value outside a conditional directive."""
    out, used = [], False
    for ln in full.split("\n"):
        code, com = _split_comment(ln)
        if re.search(r"\b__CUDA_ARCH__\b", code):
            used = True
            code = re.sub(r"\b__CUDA_ARCH__\b", ARCH_LEVEL, code)
        out.append(code + com)
    return "\n".join(out), used


ALWAYS_INLINE = "__attribute__((always_inline))"
ALWAYS_INLINE_CALL = "[[clang::always_inline]] "   # statement attribute: inline this call


def _launch_bounds(fn, tmap: dict[str, str]) -> tuple[str, str] | None:
    """The kernel's '__launch_bounds__(maxThreads[, minBlocks])' with its
    template parameters replaced by the launch's arguments; None when it has
    none, or uses a template parameter the launch does not name."""
    f = fn.file
    q = next((x for x in fn.quals if f.t(x) == "__launch_bounds__" and f.t(x + 1) == "("), None)
    if q is None:
        return None
    parts = f.split_commas(q + 2, f.close_of(q + 1))
    if not parts or not 1 <= len(parts) <= 3:
        return None
    tnames = {tp.name for tp in fn.tparams}
    texts = []
    for a, b in parts[:2]:
        if any(f.is_ident(x) and f.t(x) in tnames and f.t(x) not in tmap for x in range(a, b)):
            return None
        texts.append(subst_words(f.text_of(a, b).strip(), tmap))
    return texts[0], (texts[1] if len(texts) > 1 else "1")


def _all_pointer_params_restrict(fn) -> bool:
    """No two pointer parameters of kernel `fn` may alias (what
    [[intel::kernel_args_restrict]] asserts), and at least one is __restrict__.
    That holds when at most one pointer parameter is not __restrict__: C's
    restrict already forbids every pair that involves a restrict pointer from
    aliasing (an object a restrict pointer accesses and anything modifies is
    accessed through that pointer only), so only two plain pointers may alias.
    A parameter of template-parameter type (maybe a pointer) counts as a plain
    pointer."""
    f = fn.file
    tnames = {tp.name for tp in fn.tparams}
    n_restrict = n_plain = 0
    for a, b in fn.param_ranges():
        toks = [f.t(x) for x in range(a, b)]
        depth = 0
        ptr = False
        for t in toks:
            if t in ("<", "(", "["):
                depth += 1
            elif t in (">", ")", "]"):
                depth -= 1
            elif t == "*" and depth == 0:
                ptr = True
        if ptr:
            restrict = bool({"__restrict__", "__restrict", "restrict"} & set(toks))
            n_restrict += restrict
            n_plain += not restrict
        elif any(t in tnames for t in toks[:2]) and "&" not in toks:
            n_plain += 1
    return n_restrict > 0 and n_plain <= 1
STRAY_QUALS = {"__host__", "__device__", "__global__", "__forceinline__", "__inline__", "__noinline__",
               "__align__", "__launch_bounds__", "__cluster_dims__", "__maxnreg__"}

DEV_ATTRS = {
    "MultiProcessorCount": "multiProcessorCount", "MaxThreadsPerBlock": "maxThreadsPerBlock",
    "WarpSize": "warpSize", "MaxSharedMemoryPerBlock": "sharedMemPerBlock",
    "ClockRate": "clockRate", "ComputeCapabilityMajor": "major", "ComputeCapabilityMinor": "minor",
    "MaxBlockDimX": "maxThreadsDim[0]", "MaxBlockDimY": "maxThreadsDim[1]",
    "MaxBlockDimZ": "maxThreadsDim[2]", "MaxGridDimX": "maxGridSize[0]",
    "MaxGridDimY": "maxGridSize[1]", "MaxGridDimZ": "maxGridSize[2]",
    "L2CacheSize": "l2CacheSize", "MaxThreadsPerMultiProcessor": "maxThreadsPerMultiProcessor",
    "ConcurrentKernels": "concurrentKernels", "ManagedMemory": "managedMemory",
    "UnifiedAddressing": "unifiedAddressing", "MemoryBusWidth": "memoryBusWidth",
    "GlobalMemoryBusWidth": "memoryBusWidth", "MemoryClockRate": "memoryClockRate",
    "MaxSharedMemoryPerBlockOptin": "sharedMemPerBlockOptin",
    "MaxSharedMemoryPerMultiprocessor": "sharedMemPerMultiprocessor",
    "CooperativeLaunch": "cooperativeLaunch", "Integrated": "integrated",
    "PciBusId": "pciBusID", "PciDeviceId": "pciDeviceID", "PciDomainId": "pciDomainID",
    "TotalConstantMemory": "totalConstMem", "MaxRegistersPerBlock": "regsPerBlock",
    "ComputeMode": "computeMode",
    "MaxRegistersPerMultiprocessor": "regsPerMultiprocessor", "CanMapHostMemory": "canMapHostMemory",
    "AsyncEngineCount": "asyncEngineCount", "ComputeMode": "computeMode", "EccEnabled": "ECCEnabled",
    "MaxBlocksPerMultiprocessor": "maxBlocksPerMultiProcessor",
    "CanUseHostPointerForRegisteredMem": "canUseHostPointerForRegisteredMem",
    "PageableMemoryAccess": "pageableMemoryAccess", "ConcurrentManagedAccess": "concurrentManagedAccess",
    "HostNativeAtomicSupported": "hostNativeAtomicSupported",
    "StreamPrioritiesSupported": "streamPrioritiesSupported",
    "GlobalL1CacheSupported": "globalL1CacheSupported", "LocalL1CacheSupported": "localL1CacheSupported",
    "MemoryPoolsSupported": "memoryPoolsSupported", "ClusterLaunch": "clusterLaunch",
    "ReservedSharedMemoryPerBlock": "reservedSharedMemPerBlock",
    "GpuOverlap": "deviceOverlap",
    "MaxPitch": "memPitch", "TextureAlignment": "textureAlignment",
    "TexturePitchAlignment": "texturePitchAlignment", "SurfaceAlignment": "surfaceAlignment",
    "KernelExecTimeout": "kernelExecTimeoutEnabled", "IsMultiGpuBoard": "isMultiGpuBoard",
    "MultiGpuBoardGroupID": "multiGpuBoardGroupID", "TccDriver": "tccDriver",
    "ComputePreemptionSupported": "computePreemptionSupported",
    "DirectManagedMemAccessFromHost": "directManagedMemAccessFromHost",
    "MaxPersistingL2CacheSize": "persistingL2CacheMaxSize",
    "MaxAccessPolicyWindowSize": "accessPolicyMaxWindowSize",
    "SingleToDoublePrecisionPerfRatio": "singleToDoublePrecisionPerfRatio",
    "PageableMemoryAccessUsesHostPageTables": "pageableMemoryAccessUsesHostPageTables",
    "HostRegisterSupported": "hostRegisterSupported",
    "MaxTexture1DWidth": "maxTexture1D", "MaxTexture1DLinearWidth": "maxTexture1DLinear",
    "MaxTexture2DWidth": "maxTexture2D[0]", "MaxTexture2DHeight": "maxTexture2D[1]",
    "MaxTexture3DWidth": "maxTexture3D[0]", "MaxTexture3DHeight": "maxTexture3D[1]",
    "MaxTexture3DDepth": "maxTexture3D[2]", "MaxSurface1DWidth": "maxSurface1D",
    "MaxSurface2DWidth": "maxSurface2D[0]", "MaxSurface2DHeight": "maxSurface2D[1]",
}


def _deref(s: str) -> str:
    t = strip_addr(s)
    return t if t else f"*({s})"


# ---------------------------------------------------------------------------
# fragments (macro bodies)
# ---------------------------------------------------------------------------

def translate_fragment(text: str, proj: Project) -> str:
    """Translate a code fragment (e.g. a macro body) without function context.
    Device builtins are mapped assuming a 3-D nd_item named 'item'."""
    from .parse import Unit
    f = SourceFile("<macro>", text)
    u = Unit(f)
    ft = FileTranslator(proj, u)
    ctx_d = Ctx(None, device=True, dims=3)
    ctx_h = Ctx(None, device=False)
    p = 0
    has_device = any(f.t(x) in INDEX_BUILTINS or f.t(x) in GROUP_FUNCS or f.t(x) in WARP_FUNCS
                     or f.t(x) in ATOMICS or f.t(x).startswith("__ld")
                     or f.t(x) in ("__trap", "__brkpt") or (f.t(x) in INTRINSICS and f.t(x + 1) == "(")
                     for x in range(len(f.sig)))
    while p < len(f.sig):
        s = f.t(p)
        if s in ("__device__", "__host__", "__global__", "__forceinline__", "__noinline__"):
            ft.rw.replace(p, p + 1, "" if s != "__forceinline__" else f"{ALWAYS_INLINE} inline")
            p += 1
        elif s.startswith("cuda") or s in TYPE_MAP or s in ("cuGetErrorString", "cuGetErrorName"):
            p = ft._host_token(ctx_h, p)
        elif has_device:
            p = ft._device_token(ctx_d, p)
        elif s in ("__device__", "__host__", "__global__", "__forceinline__"):
            ft.rw.replace(p, p + 1, "" if s != "__forceinline__" else f"{ALWAYS_INLINE} inline")
            p += 1
        else:
            p += 1
    ft._stray_qualifiers()
    return ft.rw.render_file()


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

@dataclass
class Result:
    path: Path
    out_path: Path
    text: str


# CUB device-wide algorithms cub.hpp does not implement
CUB_DEVICE_MISSING = {"DevicePartition", "DeviceHistogram", "DeviceTopK",
                      "DeviceSpmv", "DeviceAdjacentDifference", "DeviceMergeSort",
                      "DeviceFor", "DeviceCopy", "DeviceMemcpy", "DeviceTransform", "DeviceFind"}
_MAIN_RE = re.compile(r"^[ 	]*(?:int|auto)\s+main\s*\(", re.M)
_QINCLUDE = re.compile(r'^[ 	]*#[ 	]*include[ 	]*"([^"]+)"', re.M)
_SRC_EXTS = (".cu", ".cpp", ".cc", ".cxx", ".c", ".c++")
_DEVICE_DEF = re.compile(r"\b__(?:global|device)__\b[^;{}()]*?\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{")


def program_groups(sources: dict[str, str], merge: bool = True) -> list[list[str]]:
    """A directory of independent programs ('experiments/*.cu', each with its own
    main) is translated program by program: same-named kernels and helpers in
    different programs are different functions.  Each group is a main file and
    the files it includes; groups sharing a file are merged.  Anything else (a
    second source linked into the programs) keeps the whole tree together."""
    def key(x) -> str:
        return os.path.normcase(os.path.normpath(str(x)))
    keys = {key(p): p for p in sources}
    mains = [p for p, t in sources.items()
             if str(p).lower().endswith(_SRC_EXTS) and _MAIN_RE.search(t)]
    if len(mains) < 2:
        return [list(sources)]
    def closure(p) -> set:
        seen, stack = set(), [p]
        while stack:
            q = stack.pop()
            if q in seen:
                continue
            seen.add(q)
            base = os.path.dirname(str(q))
            for inc in _QINCLUDE.findall(sources[q]):
                k = key(os.path.join(base, inc))
                if k in keys:
                    stack.append(keys[k])
                else:                               # through an -I directory: by path suffix
                    tail = key(os.sep + inc)
                    stack += [v for kk, v in keys.items() if kk.endswith(tail)]
        return seen
    groups = [closure(m) for m in mains]
    if any(len(g & set(mains)) > 1 for g in groups):
        return [list(sources)]                      # a main file includes another
    covered = set().union(*groups)
    for p in sources:
        if p in covered or not str(p).lower().endswith(_SRC_EXTS):
            continue
        # a source linked into programs ('kernels_b.cu' next to 'main.cu'): it
        # joins the programs it shares a header with
        cl = closure(p)
        hits = [g for g in groups if (g & cl) - {p}]
        # ... or the programs that name a kernel / device function it defines
        # ('__global__ void k(int *);' declared in main.cu, defined in k.cu)
        dev = set(_DEVICE_DEF.findall(sources[p]))
        if dev:
            pat = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(dev))) + r")\b")
            hits += [g for g in groups if g not in hits and any(pat.search(sources[q]) for q in g)]
        if not hits:
            if dev:
                return [list(sources)]              # device code nothing ties to a program
            continue                                # host-only helper: translated on its own
        for g in hits:
            g |= cl
    covered = set().union(*groups)
    merged: list[set] = []
    for g in groups:
        for m in [m for m in merged if merge and m & g]:
            merged.remove(m)
            g = g | m
        merged.append(g)
    rest = [p for p in sources if p not in covered]  # headers no program includes
    out = [[p for p in sources if p in g] for g in merged]
    return out + ([rest] if rest else [])


def translate_sources(sources: dict[str, str], opts: Options | None = None,
                      diags: Diagnostics | None = None) -> tuple[list[Result], Diagnostics]:
    from . import lexer
    if lexer._cache_budget:
        return _translate_sources(sources, opts, diags)
    # the passes tokenize each file text several times: keep token lists for
    # about one version of the tree while this runs (the passes go over the
    # files in order, so the previous version is dropped as the next comes)
    lexer.set_token_cache(sum(map(len, sources.values())) + (1 << 20))
    try:
        return _translate_sources(sources, opts, diags)
    finally:
        lexer.set_token_cache(0)


def _translate_sources(sources: dict[str, str], opts: Options | None = None,
                       diags: Diagnostics | None = None) -> tuple[list[Result], Diagnostics]:
    opts = opts or Options()
    diags = diags or Diagnostics()
    groups = program_groups(sources, merge=False)
    if len(groups) == 1:
        return _translate_group(sources, opts, diags, list(sources))
    # programs sharing headers ('common/helper.h') are translated one by one; a
    # shared file must come out the same for each, else those programs are
    # translated together
    for attempt in (0, 1):
        trial = Diagnostics()
        results: dict[str, Result] = {}
        clash = False
        for g in groups:
            r, _ = _translate_group({p: sources[p] for p in g}, opts, trial, list(sources))
            for x in r:
                k = str(x.out_path)
                if k in results and results[k].text != x.text:
                    clash = True
                results.setdefault(k, x)
        if not clash:
            diags.items += [d for d in trial.items if d not in diags.items]
            return list(results.values()), diags
        groups = program_groups(sources, merge=True)
        if len(groups) == 1:
            break
    return _translate_group(sources, opts, diags, list(sources))


def _translate_group(sources: dict[str, str], opts: Options, diags: Diagnostics,
                     all_paths: list) -> tuple[list[Result], Diagnostics]:
    sources = dict(sources)
    plan_out_names(all_paths)
    # a file that is not C/C++ (a vendored e-mail under a .h name) is passed through
    unlexable: dict[str, str] = {}
    for path, text in list(sources.items()):
        try:
            tokenize(text)
        except LexError as e:
            unlexable[path] = text
            del sources[path]
            diags.items.append(Diag("warning", "NOT-CXX", str(path), 0, f"not translated: {e}"))
    sources = lift_shared_globals(expand_launch_conditionals(normalize_launch_chevrons(sources)))
    sources = lower_launch_ex(sources, diags)
    sources = inline_launch_wrappers(sources, diags)
    sources, expanded = expand_project(sources)
    sources = rename_internal(sources)
    sources = reserve_names(sources)
    sources = unqualify_builtins(sources)
    set_qualifier_macros(sources)
    files = [SourceFile(p, t) for p, t in sources.items()]
    units = [parse(f) for f in files]
    changed = lower_kernel_ptrs(units, diags)
    if changed:
        files = [SourceFile(f.path, changed[str(f.path)]) if str(f.path) in changed else f for f in files]
        units = [parse(f) if str(f.path) in changed else u for f, u in zip(files, units)]
    if opts.narrow_width:
        files, units, opts = _narrow_warps(files, units, sources, expanded, opts, diags)
    proj = Project(units, opts, diags)
    proj.user_macros = defined_names(sources) - expanded
    _device_allocs(proj)
    _device_setters(proj)
    _int_consts(proj, sources)
    proj.const_macros = _const_macros(sources)
    proj.index_macros = _index_macros(sources)
    proj.macro_syms = _macro_syms(proj, sources)
    _device_copyable(proj)
    _ref_params(proj, sources)
    _macro_facts(proj)
    proj.run()
    _item_names(proj)
    _externals(proj)
    _plan_sym_accessors(proj)
    results = []
    for u in units:
        proj.set_translation_unit(u.file)
        ft = FileTranslator(proj, u)
        text = ft.run()
        if opts.comments:
            text = _inline_comments(text, u.file, diags)
        results.append(Result(u.file.path, out_name(u.file.path), text))
    proj.set_translation_unit(None)
    for path, text in unlexable.items():
        results.append(Result(Path(path), Path(path), text))
    _propagate_preamble(results)
    if any(Path(r.path).suffix.lower() == ".c" for r in results):
        void_fns = _void_ptr_functions(sources)
        enum_fns = enum_param_functions(sources)
        for r in results:
            if Path(r.path).suffix.lower() == ".c":
                r.text = cast_enum_args(c_as_cpp(r.text, void_fns), enum_fns)
    for r in results:
        r.text = drop_extra_qualification(r.text)
    return results, diags


_C_ALLOCS = ("malloc", "calloc", "realloc", "aligned_alloc", "memchr", "memcpy", "memmove", "memset", "bsearch")
_VOID_PTR_FN = re.compile(r"\bvoid\s*\*\s*([A-Za-z_]\w*)\s*\(")


def _void_ptr_functions(sources: dict[str, str]) -> set[str]:
    """Functions of the program declared to return 'void *'."""
    out: set[str] = set()
    for t in sources.values():
        if "void" in t:
            out.update(_VOID_PTR_FN.findall(t))
    return out


_ENUM_PARAM_FN = re.compile(r"\b([A-Za-z_]\w*)\s*\(([^;{}()]*\benum\s+[A-Za-z_]\w*[^;{}()]*)\)\s*[;{]")


def enum_param_functions(sources: dict[str, str]) -> dict[str, dict[int, str]]:
    """Program functions with enum-typed parameters: name -> {index: 'enum X'}
    (a C caller may pass an int there; C++ needs the cast)."""
    out: dict[str, dict[int, str]] = {}
    for t in sources.values():
        if "enum" not in t:
            continue
        for m in _ENUM_PARAM_FN.finditer(t):
            if m.group(1) in ("if", "while", "for", "switch", "return", "sizeof"):
                continue
            params = [x.strip() for x in m.group(2).split(",")]
            idx = {}
            for i, prm in enumerate(params):
                e = re.match(r"(?:const\s+)?enum\s+([A-Za-z_]\w*)\b(?!\s*\*)", prm)
                if e:
                    idx[i] = f"enum {e.group(1)}"
            if idx:
                out.setdefault(m.group(1), {}).update(idx)
    return out


_CLASS_HEAD = re.compile(r"\b(?:class|struct)\s+(?:alignas\s*\([^)]*\)\s*)?([A-Za-z_]\w*)\b[^;{()]*\{")
_NOT_DECL_WORDS = {"return", "case", "else", "throw", "new", "delete", "co_return", "goto", "sizeof"}


def _blank_comments_strings(text: str) -> str:
    """The text with comments and string / character literals replaced by
    spaces (same length and line breaks): for brace matching."""
    out = list(text)
    for m in re.finditer(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', text, re.S):
        for k in range(m.start(), m.end()):
            if out[k] != "\n":
                out[k] = " "
    return "".join(out)


def drop_extra_qualification(text: str) -> str:
    """'class C { C::C(int); int C::f(); };': nvcc's front end accepts a member
    declared with its own class as qualifier (pbrt-minus does this), clang
    rejects it ('extra qualification on member'). Drop 'C::' from member
    declarations directly in C's body (not from qualified calls inside member
    function bodies, which are a brace level deeper)."""
    if "::" not in text:
        return text
    blank = _blank_comments_strings(text)
    cuts: list[tuple[int, int]] = []
    for m in _CLASS_HEAD.finditer(blank):
        name, open_b = m.group(1), m.end() - 1
        if f"{name}::" not in blank[open_b:]:
            continue
        depth, k, n = 0, open_b, len(blank)
        pat = re.compile(r"(?<![\w:])" + re.escape(name) + r"::(?=~?[A-Za-z_]\w*\s*\()")
        while k < n:
            c = blank[k]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            elif depth == 1 and c == name[0]:
                q = pat.match(blank, k)
                if q:
                    j = k - 1
                    while j >= 0 and blank[j] in " \t\r\n":
                        j -= 1
                    prev = blank[j] if j >= 0 else "\n"
                    word = re.search(r"([A-Za-z_]\w*)$", blank[max(0, j - 40):j + 1])
                    if prev in ";{}:*&>)" or (word and word.group(1) not in _NOT_DECL_WORDS) or j < 0:
                        cuts.append((k, q.end()))
                    k = q.end()
                    continue
            k += 1
    for a, b in sorted(cuts, reverse=True):
        text = text[:a] + text[b:]
    return text


def _split_args(text: str, lp: int) -> tuple[list[tuple[int, int]], int] | None:
    """Top-level argument spans of the call whose '(' is at lp, and its ')'."""
    depth, start, spans = 0, lp + 1, []
    j = lp
    while j < len(text):
        c = text[j]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                spans.append((start, j))
                return spans, j
        elif c == "," and depth == 1:
            spans.append((start, j))
            start = j + 1
        elif c in "\"'":
            q = c
            j += 1
            while j < len(text) and text[j] != q:
                j += 2 if text[j] == "\\" else 1
        j += 1
    return None


def cast_enum_args(text: str, enum_fns: dict[str, dict[int, str]]) -> str:
    """'gpujpeg_marker_name(marker)' with an int 'marker' and an enum parameter:
    C converts implicitly, C++ needs '(enum X)(marker)'."""
    if not enum_fns:
        return text
    rx = re.compile(r"(?<![\w.>])(" + "|".join(map(re.escape, sorted(enum_fns, key=len, reverse=True))) + r")\s*\(")
    out, pos = [], 0
    for m in rx.finditer(text):
        if m.start() < pos:
            continue
        before = text[max(0, m.start() - 40):m.start()].rstrip()
        if re.search(r"(?:\w|\*)\s*$", before) and not re.search(r"(?:return|=|,|\(|;|\{|\}|&&|\|\||!|\?|:)\s*$", before):
            continue                                  # a declaration or definition, not a call
        lp = m.end() - 1
        r = _split_args(text, lp)
        if r is None:
            continue
        spans, rp = r
        parts, last = [], lp + 1
        for i, (a, b) in enumerate(spans):
            ty = enum_fns[m.group(1)].get(i)
            arg = text[a:b]
            if ty and arg.strip() and not arg.strip().startswith("("):
                parts.append(text[last:a] + f"({ty})({arg.strip()})")
                last = b
        if not parts:
            continue
        out.append(text[pos:lp + 1] + "".join(parts) + text[last:rp])
        pos = rp
    return "".join(out) + text[pos:]


_C_TYPE = r"((?:(?:const|volatile|unsigned|signed|struct|enum|union)\s+)*[A-Za-z_]\w*(?:\s+(?:const|volatile))?\s*\*+)"


def c_as_cpp(text: str, void_fns: set[str] = frozenset()) -> str:
    """A C source translated as C++ (it calls the CUDA runtime): C's '_Bool' and
    'restrict' become C++'s 'bool' and '__restrict', and a 'void *' result
    (malloc and friends, or a program function returning 'void *') assigned to
    a typed pointer gets the cast C++ requires ('char *p = malloc(n)')."""
    text = re.sub(r"\b_Bool\b", "bool", text)
    text = re.sub(r"\brestrict\b", "__restrict", text)
    # '= {0}' zero-initializes any aggregate in C; C++ needs '{}' when the first
    # member is not arithmetic (an enum, a struct)
    text = re.sub(r"=\s*\{\s*0\s*\}", "= {}", text)
    # 'static enum { A, B } f(...)': C allows defining a type in a function's
    # return type, C++ does not; the enum gets a name before the function
    text = re.sub(r"^([ \t]*)((?:static\s+|inline\s+)*)enum\s*\{([^{}]*)\}\s*([A-Za-z_]\w*)\s*\(",
                  lambda m: f"{m.group(1)}enum {m.group(4)}_result_t {{{m.group(3)}}};\n"
                            f"{m.group(1)}{m.group(2)}enum {m.group(4)}_result_t {m.group(4)}(", text, flags=re.M)
    # 'T *x = *pp;' with 'void **pp' declared in this file: the void * it reads
    vpp = set(re.findall(r"\bvoid\s*\*\s*\*\s*(?:const\s+)?([A-Za-z_]\w*)", text))
    if vpp:
        alt_v = "|".join(map(re.escape, sorted(vpp, key=len, reverse=True)))
        text = re.sub(_C_TYPE + r"\s*([A-Za-z_]\w*)\s*=\s*\*\s*(" + alt_v + r")\s*;",
                      lambda m: (m.group(0) if m.group(1).strip().startswith("void") else
                                 f"{m.group(1)}{m.group(2)} = ({m.group(1).strip()})*{m.group(3)};"), text)
    callees = set(_C_ALLOCS) | set(void_fns)
    if not any(c + "(" in text or c + " (" in text for c in callees):
        return text
    alt = "|".join(sorted(map(re.escape, callees), key=len, reverse=True))
    # 'T *name = f(' (declarations)
    decl = re.compile(_C_TYPE + r"\s*([A-Za-z_]\w*)\s*=\s*(?=(?:" + alt + r")\s*\()")
    text = decl.sub(lambda m: f"{m.group(1)}{m.group(2)} = ({m.group(1).strip()})", text)
    # 'name = f(' with name declared as a typed pointer in this file
    types: dict[str, str] = {}
    for m in re.finditer(_C_TYPE + r"\s*([A-Za-z_]\w*)\s*(?=[;,=)\[])", text):
        ty = m.group(1).strip()
        if not ty.startswith("void") or ty.count("*") > 1:
            types.setdefault(m.group(2), ty)
    assign = re.compile(r"(?<![\w.>*])([A-Za-z_]\w*)\s*=\s*(?!=)(?=(?:" + alt + r")\s*\()")

    def cast(m):
        ty = types.get(m.group(1))
        return f"{m.group(1)} = ({ty})" if ty else m.group(0)
    text = assign.sub(cast, text)
    # 'coder->data = malloc(n)': a member of unknown type here; the call is
    # wrapped in cu2sycl::c_void_ptr, which converts to any object pointer as
    # C's void * does
    member = re.compile(r"(?:->|\.)\s*[A-Za-z_]\w*\s*=\s*(?!=)(?:" + alt + r")\s*\(")
    out, pos = [], 0
    for m in member.finditer(text):
        call = text.index("(", m.end() - 1)
        start = m.end() - 1
        while start > m.start() and text[start - 1] not in "= \t":
            start -= 1
        depth, j = 0, call
        while j < len(text):
            if text[j] == "(":
                depth += 1
            elif text[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= len(text):
            continue
        out.append(text[pos:start] + "cu2sycl::c_void_ptr{" + text[start:j + 1] + "}")
        pos = j + 1
    return "".join(out) + text[pos:]


def _prepare(proj: Project, sources: dict[str, str], expanded: set[str]) -> None:
    proj.user_macros = defined_names(sources) - expanded
    _device_allocs(proj)
    _device_setters(proj)
    _int_consts(proj, sources)
    proj.const_macros = _const_macros(sources)
    proj.index_macros = _index_macros(sources)
    proj.macro_syms = _macro_syms(proj, sources)
    _device_copyable(proj)
    _ref_params(proj, sources)
    _macro_facts(proj)
    proj.run()


def _narrow_warps(files, units, sources, expanded, opts: Options, diags: Diagnostics):
    """--sub-group-size: plan the kernels that can run with narrower warps on an
    analysis of the project, rewrite their warp-size uses in the source, and
    parse the result for the translation (warpwidth.py)."""
    from dataclasses import replace
    from .warpwidth import plan_and_rewrite
    scratch = Diagnostics()
    proj = Project(units, opts, scratch)
    _prepare(proj, {str(f.path): f.text for f in files}, expanded)
    plan, rewritten = plan_and_rewrite(proj, opts.narrow_width, list(opts.warp_size_symbols))
    for k, why in sorted(plan.stays.items()):
        fn = next((x for x in proj.funcs.get(k, []) if x.is_kernel), None)
        if fn is not None:
            diags.note(fn.file, fn.name_p, "WARP-WIDTH", f"kernel '{k}' keeps 32-lane sub-groups: {why}")
    for k in sorted(plan.kernels):
        fn = next((x for x in proj.funcs.get(k, []) if x.is_kernel), None)
        if fn is not None:
            diags.note(fn.file, fn.name_p, "WARP-WIDTH", f"kernel '{k}' runs with {opts.narrow_width}-lane sub-groups")
    if rewritten:
        files = [SourceFile(f.path, rewritten[str(f.path)]) if str(f.path) in rewritten else f for f in files]
        units = [parse(f) if str(f.path) in rewritten else u for f, u in zip(files, units)]
    return files, units, replace(opts, narrow_kernels=frozenset(plan.kernels))


def _preamble(text: str) -> list[str] | None:
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if ln.strip() == "#include <sycl/sycl.hpp>":
            j = i
            while j + 1 < len(lines) and lines[j + 1].lstrip().startswith(("#define CU2SYCL_", '#include "cu2sycl/')):
                j += 1
            return lines[i:j + 1]
    return None


def _propagate_preamble(results: list[Result]) -> None:
    """A file without the SYCL preamble that includes a header with it gets the
    preamble first: otherwise the program's own macros, defined before that
    include ('#define T double' in a common header), leak into the SYCL headers."""
    key = lambda p: os.path.normcase(os.path.abspath(str(p)))  # noqa: E731
    by = {key(r.out_path): r for r in results}
    pre = {k: _preamble(r.text) for k, r in by.items()}
    changed = True
    while changed:
        changed = False
        for k, r in by.items():
            if pre[k] or r.out_path.suffix.lower() == ".c":
                continue
            for inc in _QINCLUDE.findall(r.text):
                t = pre.get(key(os.path.join(os.path.dirname(k), inc)))
                if t:
                    out = r.text.split("\n")
                    i = 0
                    while i < len(out) and (out[i].strip().startswith("//") or out[i].strip() == ""
                                            or out[i].strip().startswith("#pragma once")):
                        i += 1
                    out[i:i] = t
                    r.text = "\n".join(out)
                    pre[k] = t
                    changed = True
                    break


def _host_globals(proj: Project) -> set[str]:
    """Names of non-const variables declared at file or namespace scope in host
    code ('int Size;', 'float *m_cuda, *a_cuda;'): a kernel lambda cannot capture
    them, so launch arguments that read them are evaluated before the launch."""
    cache = getattr(proj, "_host_globals_cache", None)
    if cache is not None:
        return cache
    out: set[str] = set()
    skip = {"typedef", "using", "template", "struct", "class", "union", "enum", "const", "constexpr",
            "extern", "static_assert", "namespace", "friend", "operator", "return"}
    for un in proj.units:
        f = un.file
        n = len(f.sig)
        depth, start, p = 0, 0, 0
        while p < n:
            t = f.t(p)
            if t == "{":
                # namespace bodies are file scope; any other brace is a body or initializer
                if f.t(p - 1) == "namespace" or (f.is_ident(p - 1) and f.t(p - 2) == "namespace"):
                    start = p + 1
                    p += 1
                    continue
                q = f.match.get(p, p)
                p = q + 1
                if depth == 0 and f.t(p) != ";" and f.t(p) != ",":
                    start = p                       # a function body ends the declaration
                continue
            if t == "}":
                start = p + 1
            elif t == ";":
                toks = [f.t(x) for x in range(start, p)]
                if toks and not (set(toks) & skip) and not any(x in GLOBAL_QUALS for x in toks) \
                        and toks[0] != "#":
                    pd = 0
                    for x in range(start, p):
                        tx = f.t(x)
                        if tx in ("(", "["):
                            pd += 1
                        elif tx in (")", "]"):
                            pd -= 1
                        elif pd == 0 and f.is_ident(x) and f.t(x + 1) in ("=", ";", ",", "[") \
                                and (f.is_ident(x - 1) or f.t(x - 1) in ("*", "&", ",", ">")) and x > start:
                            out.add(tx)
                            if f.t(x + 1) == "=":            # skip the initializer
                                while x + 1 < p and f.t(x + 1) != ",":
                                    x += 1
                start = p + 1
            p += 1
    proj._host_globals_cache = out
    return out


GLOBAL_QUALS = {"__device__", "__constant__", "__managed__", "__shared__", "__global__", "__host__"}


def _device_copyable(proj: Project) -> None:
    """Classes passed to kernels by value that declare a destructor or copy
    operations are not trivially copyable, so SYCL rejects them as kernel
    arguments; CUDA copies kernel arguments bytewise regardless.  They get a
    sycl::is_device_copyable specialization (emitted after the class)."""
    need: set[str] = set()
    for fns in proj.funcs.values():
        for k in fns:
            if not (k.is_kernel and k.body):
                continue
            f = k.file
            for a, b in k.param_ranges():
                toks = [f.t(x) for x in range(a, b)]
                if any(t in ("*", "&", "[") for t in toks):
                    continue
                name_p = _param_name_pos(f, a, b)
                if name_p is None or name_p == a:
                    continue
                ty = [f.t(x) for x in range(a, name_p) if f.t(x) not in ("const", "struct", "class")]
                if len(ty) == 1:
                    need.add(ty[0])
                elif len(ty) > 2 and ty[1] == "<" and ty[-1] in (">", ">>") and _PLAIN_IDENT.fullmatch(ty[0]):
                    need.add(ty[0])                 # 'Bounds3<float> b': the class template
    # classes with __device__ member functions are meant to travel to the device
    for fns in proj.funcs.values():
        for fn in fns:
            if fn.in_class and fn.is_device_code and "::" in fn.qualname:
                need.add(fn.qualname.split("::")[-2])
    # one scan per file for each form ('~T(', 'T &operator=', 'T(const T &'),
    # collecting the class names it is spelled with; names that are not plain
    # identifiers keep a pattern of their own
    plain = {n for n in need if _PLAIN_IDENT.fullmatch(n)}
    found: set[str] = set()
    for u in proj.units:
        t = u.file.text
        named = {m.group(1) for m in _DTOR_RE.finditer(t)}
        named |= {m.group(1) for m in _ASSIGN_RE.finditer(t)}
        named |= {m.group(1) for m in _COPY_CTOR_RE.finditer(t) if m.group(1) == m.group(2)}
        found |= plain & named
        for n in need - plain:
            if re.search(rf"~\s*{n}\s*\(|\b{n}\s*&\s*operator\s*=|\b{n}\s*\(\s*const\s+{n}\s*&", t):
                found.add(n)
    # a class holding such a class by value ('class Transform { SquareMatrix<4> m; ... }') is not
    # trivially copyable either: it is specialized too (until nothing changes)
    bodies: dict[str, list[str]] = {}
    for u in proj.units:
        blank = _blank_comments_strings(u.file.text)
        for m in _CLASS_HEAD.finditer(blank):
            if m.group(1) in plain and m.group(1) not in found:
                close = _close_brace(blank, m.end() - 1)
                if close is not None:
                    bodies.setdefault(m.group(1), []).append(_depth1(blank[m.end():close]))
    changed = True
    while changed and bodies:
        changed = False
        alt = "|".join(sorted(map(re.escape, found), key=len, reverse=True))
        if not alt:
            break
        member = re.compile(rf"(?:^|[;{{}}:])\s*(?:mutable\s+|const\s+)*(?:{alt})\b\s*(?:<[^;{{}}()]*>)?\s+[A-Za-z_]\w*"
                            rf"\s*(?:\[[^\]]*\]\s*)*(?:=[^;]*|\{{[^;]*\}})?;")
        for name in list(bodies):
            if any(member.search(b) for b in bodies[name]):
                found.add(name)
                del bodies[name]
                changed = True
    proj.device_copyable = found


def _macro_visible(proj: Project, f: SourceFile, name: str) -> bool:
    """A project macro of this name is defined in f or a project file it includes (a vendored
    header that defines min/max but is never included does not count)."""
    if name not in proj.user_macros:
        return False
    cache = proj.__dict__.setdefault("_macro_vis", {})
    key = (id(f), name)
    if key not in cache:
        pat = re.compile(r"^[ \t]*#[ \t]*define[ \t]+" + re.escape(name) + r"\b", re.M)
        cache[key] = any(pat.search(g.text) for g in proj.includes_of(f) | {f})
    return cache[key]


def _free_function(proj: Project, name: str, within=None) -> bool:
    """The project defines a free (non-member) function of this name: an unqualified call may
    reach it ('min(a, b)' next to a member 'Point3::min' still means CUDA's ::min)."""
    if any(not fn.in_class for fn in proj.funcs.get(name, [])):
        return True
    # inside a member function of a class with a member of that name, the call means the member
    if within is not None and "::" in within.qualname:
        cls = within.qualname.rsplit("::", 1)[0]
        return any(fn.in_class and fn.qualname.rsplit("::", 1)[0] == cls for fn in proj.funcs.get(name, []))
    return False


def _template_head(f: SourceFile, gt: int) -> tuple[str, str] | None:
    """For 'template <typename T, int N = 3, class... R>' ending at token gt:
    (parameters without defaults, arguments 'T, N, R...'); None for a
    specialization ('template <>') or anything it cannot read."""
    depth, lt = 0, None
    for k in range(gt, -1, -1):
        if f.t(k) in (">", ">>"):
            depth += 2 if f.t(k) == ">>" else 1
        elif f.t(k) == "<":
            depth -= 1
            if depth == 0:
                lt = k
                break
    if lt is None or lt == 0 or f.t(lt - 1) != "template" or lt + 1 == gt:
        return None
    params, args, cur = [], [], []
    depth = 0
    for k in range(lt + 1, gt + 1):
        t = f.t(k)
        if k == gt or (t == "," and depth == 0):
            if "=" in cur:
                cur = cur[:cur.index("=")]
            names = [x for x in cur if _PLAIN_IDENT.fullmatch(x) and x not in ("typename", "class", "int",
                                                                                 "unsigned", "bool", "size_t",
                                                                                 "long", "short", "char", "auto")]
            if not cur or not names:
                return None
            params.append(" ".join(cur).replace(" ...", "...").replace("... ", "... "))
            args.append(names[-1] + ("..." if "..." in cur else ""))
            cur = []
            continue
        if t in ("<", "(", "["):
            depth += 1
        elif t in (">", ")", "]"):
            depth -= 1
        cur.append(t)
    return ", ".join(params), ", ".join(args)


def _close_brace(blank: str, open_b: int) -> int | None:
    depth = 0
    for k in range(open_b, len(blank)):
        if blank[k] == "{":
            depth += 1
        elif blank[k] == "}":
            depth -= 1
            if depth == 0:
                return k
    return None


def _depth1(body: str) -> str:
    """The parts of a class body at its own brace level (member function bodies
    and nested classes replaced by '{}')."""
    out, depth = [], 0
    for c in body:
        if c == "{":
            if depth == 0:
                out.append("{")
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                out.append("}")
        elif depth == 0:
            out.append(c)
    return "".join(out)


_PLAIN_IDENT = re.compile(r"[A-Za-z_]\w*")
_DTOR_RE = re.compile(r"~\s*([A-Za-z_]\w*)\s*\(")
_ASSIGN_RE = re.compile(r"\b([A-Za-z_]\w*)\s*&\s*operator\s*=")
_COPY_CTOR_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(\s*const\s+([A-Za-z_]\w*)\s*&")


def _int_consts(proj: Project, sources: dict[str, str]) -> None:
    """Integer constants with a literal value ('#define N 45', 'const int N = 45;')."""
    out: dict[str, int] = {}
    pat = re.compile(r"^[ 	]*#[ 	]*define[ 	]+([A-Za-z_]\w*)[ 	]+\(?\s*(\d+)[uUlL]*\s*\)?[ 	]*$"
                     r"|\b(?:const|constexpr)\s+(?:static\s+)?(?:unsigned\s+|signed\s+)?(?:int|long|size_t|short)"
                     r"\s+([A-Za-z_]\w*)\s*=\s*(\d+)[uUlL]*\s*;", re.M)
    for t in sources.values():
        for m in pat.finditer(t):
            name, val = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            out[name] = int(val)
    proj.int_consts = out


_CONST_TOKEN = re.compile(r"\s*(?:0[xX][0-9a-fA-F]+[uUlL]*|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?[uUlLfF]*"
                          r"|'(?:[^'\\]|\\.)+'|[-+*/%()<>&|^~!?:]|<<|>>|[A-Za-z_]\w*)")


def _const_macros(sources: dict[str, str]) -> set[str]:
    """Object-like macros whose every definition is a constant expression of
    literals, operators, arithmetic type names and other such macros."""
    from .macros import DEFINE
    defs: dict[str, list[str | None]] = {}
    for t in sources.values():
        for m in DEFINE.finditer(t):
            body = None if m.group(2) is not None else re.sub(r"/\*.*?\*/|//.*", "", m.group(3)).strip()
            defs.setdefault(m.group(1), []).append(body)
    types = {"int", "unsigned", "signed", "long", "short", "char", "float", "double", "bool", "size_t"}

    def idents(body: str) -> set[str] | None:
        out, pos = set(), 0
        while pos < len(body):
            m = _CONST_TOKEN.match(body, pos)
            if not m or m.end() == pos:
                return None if body[pos:].strip() else out
            tok = m.group(0).strip()
            if tok and (tok[0].isalpha() or tok[0] == "_"):
                out.add(tok)
            pos = m.end()
        return out

    deps: dict[str, set[str]] = {}
    for name, bodies in defs.items():
        need: set[str] = set()
        for b in bodies:
            ids = idents(b) if b else None
            if ids is None:
                need = None
                break
            need |= ids - types
        if need is not None:
            deps[name] = need
    ok = set(deps)
    changed = True
    while changed:
        changed = False
        for name in list(ok):
            if not deps[name] <= ok:
                ok.discard(name)
                changed = True
    return ok


def _macro_syms(proj: Project, sources: dict[str, str]) -> dict[str, set[str]]:
    """Macros whose expansion (transitively) names a __constant__ / __device__
    variable ('#define ID(i, j) ((i) * c[0] + (j))'): a function using the macro
    uses the variable, so it gets the variable's implicit parameter (named like
    the variable, which the macro text then finds)."""
    from .macros import DEFINE, macro_params
    syms = {n for n, g in proj.globals.items()
            if g.space in ("constant", "device") and not g.tparams and not g.is_const_value}
    if not syms:
        return {}
    bodies: dict[str, tuple[set[str], set[str]]] = {}
    for t in sources.values():
        for m in DEFINE.finditer(t):
            ps = set(macro_params(m.group(2) or "()"))
            body = re.sub(r'"(?:[^"\\]|\\.)*"', " ", m.group(3))
            words = set(re.findall(r"(?<![.\w])(?<!->)(?<!::)[A-Za-z_]\w*", body)) - ps
            old = bodies.get(m.group(1), (set(), set()))
            bodies[m.group(1)] = (old[0] | words, ps)
    out: dict[str, set[str]] = {n: w & syms for n, (w, _) in bodies.items() if w & syms}
    changed = True
    while changed:
        changed = False
        for n, (w, _) in bodies.items():
            add = set().union(*(out[x] for x in w if x in out and x != n)) if w & out.keys() else set()
            if add - out.get(n, set()):
                out[n] = out.get(n, set()) | add
                changed = True
    return out


def _index_macros(sources: dict[str, str]) -> dict[str, int]:
    """Macros whose expansion (transitively) uses threadIdx / blockIdx /
    blockDim / gridDim: name -> number of dimensions they touch."""
    from .macros import DEFINE
    bodies: dict[str, str] = {}
    for t in sources.values():
        for m in DEFINE.finditer(t):
            bodies[m.group(1)] = bodies.get(m.group(1), "") + " " + m.group(3)
    direct: dict[str, int] = {}
    pat = re.compile(r"\b(?:threadIdx|blockIdx|blockDim|gridDim)\s*\.\s*([xyz])\b")
    for n, b in bodies.items():
        comps = pat.findall(b)
        if comps:
            direct[n] = max(COMPONENT[c] + 1 for c in comps)
    changed = True
    while changed:
        changed = False
        for n, b in bodies.items():
            d = max((direct[w] for w in re.findall(r"[A-Za-z_]\w*", b) if w in direct and w != n), default=0)
            if d > direct.get(n, 0):
                direct[n] = d
                changed = True
    return direct


def _device_allocs(proj: Project) -> None:
    """Names of pointers allocated with cudaMalloc/cudaMallocAsync anywhere in
    the project, and whether the program uses explicit streams."""
    names: set[str] = set()
    streams = False
    for u in proj.units:
        f = u.file
        for p in range(len(f.sig)):
            t = f.t(p)
            if t in ("cudaStreamCreate", "cudaStreamCreateWithFlags", "cudaStreamCreateWithPriority"):
                streams = True
            if t in ("cudaMalloc", "cudaMallocAsync") and f.t(p + 1) == "(":
                q = p + 2
                while f.t(q) in ("(", "void", "*", ")", "&", "reinterpret_cast", "static_cast", "<", ">", "char"):
                    q += 1
                if f.is_ident(q) and f.t(q + 1) in (",", ")"):
                    names.add(f.t(q))
    proj.device_allocs = names
    proj.uses_streams = streams


def _device_setters(proj: Project) -> None:
    """cudaSetDevice and the host functions that (transitively) call it.  A
    host function calling one of these must not take the default queue once
    on entry: CUDA's current device can change in between."""
    calls: dict[str, set[str]] = {}
    for fs in proj.funcs.values():
        for fn in fs:
            if fn.body is None or fn.is_device_code:
                continue
            f = fn.file
            lb, rb = fn.body
            calls.setdefault(fn.name, set()).update(
                f.t(p) for p in range(lb + 1, rb) if f.is_ident(p) and f.t(p + 1) == "(")
    setters = {"cudaSetDevice"}
    changed = True
    while changed:
        changed = False
        for name, called in calls.items():
            if name not in setters and called & setters:
                setters.add(name)
                changed = True
    proj.device_setters = setters


def _param_name_pos(f: SourceFile, a: int, b: int) -> int | None:
    end = b
    for p in range(a, b):
        if f.t(p) == "=":
            end = p
            break
    for p in range(end - 1, a - 1, -1):
        if f.is_ident(p) and f.t(p) not in TYPE_KEYWORDS:
            return p
    return None


_ASSIGN = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", "++", "--"}


def _ref_params(proj: Project, sources: dict[str, str]) -> None:
    """Kernel parameters passed by value whose type is a project class or a
    template type parameter, and which the kernel never modifies: these become
    'const T&' and their launch arguments are staged (cu2sycl::stage), because
    DPC++ launch cost grows with the byte size of kernel arguments."""
    classes = {m.group(2) for t in sources.values()
               for m in re.finditer(r"\b(struct|class)\s+([A-Za-z_]\w*)\s*(?:final\s*)?[:{<]", t)}
    out: dict[str, set[int]] = {}
    plain: set[tuple[str, int]] = set()     # (kernel, param) whose struct has no array member
    cidx, cmemo = None, {}
    for name, fns in proj.funcs.items():
        defs = [d for d in fns if d.body and d.is_kernel]
        if len(defs) != 1 or len(fns) > 1 and any(d.is_kernel != defs[0].is_kernel for d in fns):
            continue
        k = defs[0]
        f = k.file
        tparams = {tp.name for tp in k.tparams}
        ix = set()
        for i, (a, b) in enumerate(k.param_ranges()):
            toks = [f.t(p) for p in range(a, b)]
            if any(t in ("*", "&", "&&", "[", "(", "=", "...", "volatile") for t in toks):
                continue
            name_p = _param_name_pos(f, a, b)
            if name_p is None or name_p == a:
                continue
            ty = [t for t in toks[: name_p - a] if t not in ("const", "struct", "class", "typename")]
            base = ty[-1] if ty else ""
            if ty and ty[-1] == ">":                     # Foo<...>: name before '<'
                depth = 0
                for t in reversed(ty):
                    depth += t == ">"
                    depth -= t == "<"
                    if depth == 0 and t not in ("<", ">"):
                        base = t
                        break
            if not (base in classes or base in tparams and len(ty) == 1):
                continue
            if base in tparams and base not in classes and _scalar_targ(proj, name, k, base):
                continue                                     # e.g. index_t = int
            pname = f.t(name_p)
            if _modified(f, k.body, pname, proj, set(k.param_names())):
                continue
            ix.add(i)
            if base in classes and cidx is None:
                cidx = _class_index(sources)
            if base in classes and not _class_has_array(sources, base, cidx, cmemo):
                plain.add((name, i))
        if ix:
            out[name] = ix
    proj.ref_params = out
    proj.ref_plain = plain


_BRACE = re.compile(r"[{}]")
_CLASS_HEAD = re.compile(r"\b(?:struct|class)\s+([A-Za-z_]\w*)\b\s*(?:final\s*)?(:[^{;]*)?\{")


def _class_index(sources: dict[str, str]) -> dict[str, list[tuple[str, str]]]:
    """name -> [(base-clause, member text at the class's own brace depth)]
    for every class definition in the sources (nested braces removed,
    comments and preprocessor lines blanked)."""
    idx: dict[str, list[tuple[str, str]]] = {}
    for t in sources.values():
        for m in _CLASS_HEAD.finditer(t):
            depth, pos, parts = 1, m.end(), []
            for b in _BRACE.finditer(t, m.end()):
                if depth == 1:
                    parts.append(t[pos:b.start()])
                depth += 1 if b.group() == "{" else -1
                pos = b.end()
                if depth == 0:
                    break
            body = "".join(parts)
            body = re.sub(r"//[^\n]*|/\*.*?\*/", " ", body, flags=re.S)
            body = re.sub(r"^\s*#[^\n]*", " ", body, flags=re.M)
            body = re.sub(r"\[\[.*?\]\]|operator\s*\[\s*\]|\boperator\b[^(]*\(", " ", body)
            idx.setdefault(m.group(1), []).append((m.group(2) or "", body))
    return idx


def _class_has_array(sources: dict[str, str], name: str, idx=None, memo=None) -> bool:
    """Does class 'name' (with its bases and class-type members) declare an
    array data member?  DPC++ copies a by-value kernel struct with an array
    indexed at run time into per-thread local memory; one without arrays is
    read from the parameter (constant) bank, which is faster than a staged
    copy in global memory.  Unknown classes count as having arrays."""
    if idx is None:
        idx = _class_index(sources)
    memo = {} if memo is None else memo
    if name in memo:
        return memo[name]
    memo[name] = False                     # in progress (recursive types)
    bodies = idx.get(name)
    res = not bodies
    for bases, body in bodies or ():
        if any("[" in d and "(" not in d.split("[", 1)[0] for d in body.split(";")):
            res = True
            break
        words = set(re.findall(r"[A-Za-z_]\w*", bases + " " + body)) & idx.keys()
        if any(_class_has_array(sources, w, idx, memo) for w in sorted(words - {name})):
            res = True
            break
    memo[name] = res
    return res


_SCALARS = {"int", "unsigned", "long", "short", "char", "float", "double", "bool", "size_t",
            "int64_t", "uint64_t", "int32_t", "uint32_t", "int16_t", "uint16_t", "int8_t",
            "uint8_t", "unsigned int", "long long", "unsigned long long", "unsigned long"}


def _scalar_targ(proj: Project, kname: str, k, tparam: str) -> bool:
    """Is template parameter 'tparam' of kernel k bound to a scalar type at a launch?"""
    names = [tp.name for tp in k.tparams]
    j = names.index(tparam)
    for ln in proj.launches:
        if ln.callee == kname and ln.targs is not None and j < len(ln.targs):
            if " ".join(ln.targs[j].split()) in _SCALARS:
                return True
    return False


def _modified(f: SourceFile, body: tuple[int, int], name: str, proj: Project | None = None,
              fn_params: set[str] | None = None, depth: int = 0) -> bool:
    """Could the object 'name' be written in this body (directly, through a
    member/subscript, or by a callee that takes it by non-const reference)?"""
    if depth > 4:
        return True
    lb, rb = body
    fn_params = fn_params or set()
    for p in range(lb + 1, rb):
        if f.t(p) != name or f.t(p - 1) in (".", "->", "::"):
            continue
        if f.t(p - 1) in ("++", "--", "&"):
            return True
        q = p + 1
        while q < rb and f.t(q) in (".", "[", "->"):        # name.a.b[i] = ...
            if f.t(q) == "[":
                q = f.close_of(q) + 1
            else:
                q += 2
        if f.t(q) in _ASSIGN:
            return True
        if f.t(q) == "(":                                   # op(x) / s.method(x)
            return True
        if f.t(p - 1) in ("(", ",") and f.t(p + 1) in (",", ")"):
            # whole object passed to a call: inspect the callee's parameter
            lp, argi, d = p - 1, 0, 0
            while lp > lb:
                t = f.t(lp)
                if t in (")", "]", "}"):
                    d += 1
                elif t in ("(", "[", "{"):
                    if d == 0:
                        break
                    d -= 1
                elif t == "," and d == 0:
                    argi += 1
                lp -= 1
            if f.t(lp) != "(" or not f.is_ident(lp - 1) or proj is None:
                return True
            callee = f.t(lp - 1)
            if callee in fn_params:
                callee = "operator()"
            defs = [d_ for d_ in proj.funcs.get(callee, []) if d_.body]
            if not defs:
                return True
            for d_ in defs:
                prs = d_.param_ranges()
                if argi >= len(prs):
                    continue
                a, b = prs[argi]
                toks = [d_.file.t(x) for x in range(a, b)]
                if "&" not in toks or "const" in toks:
                    continue                                 # by value or const&
                pn = _param_name_pos(d_.file, a, b)
                if pn is None or _modified(d_.file, d_.body, d_.file.t(pn), proj,
                                           set(d_.param_names()), depth + 1):
                    return True
    return False


_HEADER_SUFFIXES = (".cuh", ".h", ".hpp", ".hh", ".hxx", ".h++", ".ipp", ".tpp", ".tcc", ".inl")


def _is_header(f) -> bool:
    return f.path.suffix.lower() in _HEADER_SUFFIXES


def _per_tu_symbol(g) -> bool:
    """Does every translation unit that sees device symbol g have its own copy:
    file-local ('static', unnamed namespace), or defined in a header (nvcc
    without -rdc compiles device code per TU, so each includer of
    '__device__ int count;' in a header has its own; with -rdc a header
    definition included twice does not link)."""
    return g.internal or (_is_header(g.file) and not g.is_extern and not g.tparams)


def _sym_type(g) -> str:
    """The C++ type of device symbol g ('float[4]'; 'T a[] = {..}' sized by its initializer)."""
    dims = list(g.dims)
    if dims and dims[0].strip() == "" and g.init is not None:
        iv = g.init.strip()
        if iv.startswith("{") and iv.endswith("}"):
            dims[0] = str(len([e for e in _top_level_split(iv[1:-1]) if e.strip()]))
    return g.type_text + "".join(f"[{d}]" for d in dims)


def _launch_sym_plan(proj: Project, kname: str, imp: Implicit, lf) -> tuple[str, str] | None:
    """See FileTranslator._launch_sym: None, or (accessor name, symbol type)."""
    if imp.kind != "sym" or imp.targs is not None or imp.sym is None:
        return None
    cache = proj.__dict__.setdefault("_launch_sym_cache", {})
    key = (kname, imp.sym.name, id(lf))
    if key in cache:
        return cache[key]
    res = None
    seen_l = proj.includes_of(lf) | {lf}
    defs = [d for d in proj.funcs.get(kname, []) if d.body and d.is_kernel]
    here = [d for d in defs if d.file in seen_l]
    kdef = here[0].file if here else (defs[0].file if len({d.file for d in defs}) == 1 else None)
    name = imp.sym.name
    cands = [g for u in proj.units for g in u.globals
             if g.name == name and not g.is_extern and not g.tparams]
    seen_k = proj.includes_of(kdef) | {kdef} if kdef is not None else seen_l
    vis = [g for g in cands if g.file in seen_k]
    # the symbol the kernel's code sees: in its own TU, else (a -rdc device
    # function of another file reads it) the only definition of that name
    g = vis[0] if len(vis) == 1 else (cands[0] if not vis and len(cands) == 1 else None)
    if g is not None and _per_tu_symbol(g) and not g.is_const_value and g.file is not lf \
            and not (here and g.file in seen_l):
        owner = g.file if not _is_header(g.file) else kdef
        if owner is not None and not _is_header(owner):
            import hashlib
            tag = hashlib.md5(str(owner.path).encode("utf-8", "surrogateescape")).hexdigest()[:6]
            stem = re.sub(r"\W", "_", owner.path.stem)
            acc = f"cu2sycl_sym_{stem}_{tag}_{name}"
            res = (acc, _sym_type(g))
            proj.__dict__.setdefault("_sym_accessors", {}).setdefault(id(owner), {})[acc] = g.qual + name
    cache[key] = res
    return res


def _plan_sym_accessors(proj: Project) -> None:
    """Accessors the launches need (see _launch_sym_plan), so that each owner
    file can define its own before the files are translated."""
    proj._sym_accessors = {}
    for ln in proj.launches:
        for imp in proj.implicit_of(ln.callee):
            _launch_sym_plan(proj, ln.callee, imp, ln.file)


def _externals(proj: Project) -> None:
    """Device functions/kernels defined in one translation unit and declared or
    launched from another need SYCL_EXTERNAL (on every declaration).  Function
    templates included: a template defined in a .cu, declared in a header and
    explicitly instantiated next to its definition (separate compilation)."""
    defs: dict[str, set] = {}
    for u in proj.units:
        if u.file.path.suffix.lower() not in (".cu", ".cpp", ".cc", ".cxx", ".c"):
            continue     # definitions in headers are compiled into each includer
        for fn in u.functions:
            spec = {fn.file.t(x) for x in range(fn.decl_start, fn.name_p)}
            if fn.body and fn.is_device_code and not fn.in_class \
                    and not spec & {"static", "inline", "__forceinline__", "constexpr"}:
                defs.setdefault(fn.name, set()).add(u.file)
    ext: set[str] = set()
    for u in proj.units:
        seen = proj.includes_of(u.file) | {u.file}
        used = [fn.name for fn in u.functions if fn.body is None] + [n for n, _ in u.plain_protos]
        used += [ln.callee for ln in u.launches]
        for n in used:
            if n in defs and not defs[n] & seen:
                ext.add(n)
    proj.externals = ext


def _item_names(proj: Project) -> None:
    proj.item_names = {}
    for name, fns in proj.funcs.items():
        clash = False
        for fn in fns:
            f = fn.file
            hi = fn.body[1] if fn.body else fn.rparen
            if any(f.t(x) == "item" for x in range(fn.lparen, hi)):
                clash = True
        if clash:
            proj.item_names[name] = "nd_item"


def _macro_facts(proj: Project) -> None:
    """Functions that use macros containing device builtins get those facts;
    such macros are translated assuming a 3-D nd_item named 'item'."""
    mac_builtin: set[str] = set()
    mac_warp: set[str] = set()
    warp_re = r"\b(__shfl\w*|__ballot\w*|__any_sync|__all_sync|__syncwarp|warpSize)\b"
    for u in proj.units:
        f = u.file
        for m in DEFINE.finditer(f.text):
            if re.search(r"\b(threadIdx|blockIdx|blockDim|gridDim|__syncthreads\w*)\b", m.group(3)) or \
                    re.search(warp_re, m.group(3)):
                mac_builtin.add(m.group(1))
            if re.search(warp_re, m.group(3)):
                mac_warp.add(m.group(1))
    proj.builtin_macros = mac_builtin
    if not mac_builtin:
        return
    orig = proj._facts

    def facts_with_macros(fn):
        orig(fn)
        ff = proj.facts[fn.name]
        f = fn.file
        lb, rb = fn.body
        for p in range(lb + 1, rb):
            if f.t(p) in mac_builtin:
                ff.uses_item = ff.uses_nd = True     # (translated with the 3-D 'item')
                ff.dims_used = 3
                if f.t(p) in mac_warp:
                    ff.uses_sg = True
    proj._facts = facts_with_macros


def _inline_comments(text: str, f: SourceFile, diags: Diagnostics) -> str:
    """Append '// cu2sycl: ...' review comments for warnings (not notes)."""
    ws = [d for d in diags.for_file(f) if d.level != "note" and d.line > 0]
    if not ws:
        return text
    # map by searching the original line text in output is fragile; instead
    # put a summary block at the top of the file.
    lines = ["// cu2sycl: review the following translation diagnostics:"]
    for d in ws:
        lines.append(f"//   line {d.line}: [{d.code}] {d.message}")
    return "\n".join(lines) + "\n" + text
