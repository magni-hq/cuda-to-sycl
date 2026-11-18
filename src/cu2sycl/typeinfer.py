"""Lightweight expression type inference for device code.

Used to decide when a C math call (``expf(x)``, ``fmaxf(a, 0)``) can be
rewritten to the SYCL builtin (``sycl::exp(x)``, ``sycl::fmax(a, 0.0f)``).
SYCL math builtins are templates over floating-point types, so the rewrite is
only legal when every argument is provably float/double; anything uncertain
keeps the C spelling (which is still valid SYCL, just potentially slower).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .lexer import K
from .source import SourceFile

INT_TYPES = {"int", "unsigned", "signed", "short", "long", "char", "size_t", "int32_t", "uint32_t",
             "int64_t", "uint64_t", "int8_t", "uint8_t", "int16_t", "uint16_t", "ptrdiff_t", "bool",
             "uint", "ssize_t", "intptr_t", "uintptr_t"}
FLOAT_TYPES = {"float", "double"}
VEC_RE = re.compile(r"^(float|double|int|uint|short|ushort|char|uchar|longlong|ulonglong)([234])$")
QUALS = {"const", "volatile", "__restrict__", "__restrict", "restrict", "static", "register",
         "constexpr", "inline", "extern", "__shared__", "__constant__", "__device__"}

# C math functions: name -> 'float' (f-suffixed) | 'generic' (overloaded)
MATH_NAMES = ["exp", "exp2", "exp10", "expm1", "log", "log2", "log10", "log1p", "sqrt", "cbrt",
              "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh",
              "acosh", "atanh", "pow", "fabs", "floor", "ceil", "round", "trunc", "fmin", "fmax",
              "fmod", "fma", "erf", "erfc", "tgamma", "lgamma", "hypot", "copysign", "rint", "fdim",
              "logb", "nextafter", "remainder", "sinpi", "cospi", "ldexp"]
MATH_F = {n + "f": n for n in MATH_NAMES}
MATH_D = {n: n for n in MATH_NAMES}
FLOAT_RESULT_CALLS = set(MATH_F) | {"rsqrtf", "__expf", "__logf", "__sinf", "__cosf", "__powf",
                                    "__fdividef", "__saturatef", "__frcp_rn", "__fsqrt_rn",
                                    "__fmul_rn", "__fadd_rn", "__int_as_float", "__uint_as_float",
                                    "fdividef", "__exp10f", "__log2f", "__tanf"}
SHUFFLE_VALUE_ARG = {"__shfl_sync": 1, "__shfl_down_sync": 1, "__shfl_up_sync": 1,
                     "__shfl_xor_sync": 1, "__shfl": 0, "__shfl_down": 0, "__shfl_up": 0, "__shfl_xor": 0,
                     "__ldg": -1}


@dataclass(frozen=True)
class Ty:
    base: str      # 'float' | 'double' | 'int' | vector name | other
    ptr: int = 0

    @property
    def scalar_kind(self) -> str | None:
        if self.ptr:
            return None
        if self.base in FLOAT_TYPES:
            return self.base
        if self.base in INT_TYPES:
            return "int"
        return None


def _norm_base(toks: list[str]) -> str | None:
    toks = [t for t in toks if t not in QUALS and t not in ("std", "::", "sycl")]
    if not toks:
        return None
    if all(t in INT_TYPES for t in toks):
        return "int"
    if len(toks) == 1:
        return toks[0]
    return None


class TypeEnv:
    def __init__(self, f: SourceFile, a: int, b: int, ret_types: dict[str, Ty] | None = None):
        self.f = f
        self.vars: dict[str, Ty] = {}
        self.ret = ret_types or {}
        self._walked: set[int] = set()
        self._scan(a, b)

    # -- declarations ----------------------------------------------------
    def _scan(self, a: int, b: int) -> None:
        f = self.f
        p = a
        while p < b:
            s = f.t(p)
            base = None
            if s in FLOAT_TYPES or s in INT_TYPES or VEC_RE.match(s):
                # collect a run of type tokens
                q = p
                toks = []
                while q < b and (f.t(q) in INT_TYPES or f.t(q) in FLOAT_TYPES or f.t(q) in QUALS
                                 or VEC_RE.match(f.t(q))):
                    toks.append(f.t(q))
                    q += 1
                base = _norm_base(toks)
                if base is None:
                    p = q
                    continue
                if f.t(p - 1) in ("(",) and f.t(q) == ")" :
                    p = q  # a cast
                    continue
                if f.t(p - 1) == "<" or f.t(q) in (">", "(", ")"):
                    p = q
                    continue
                self._declarators(q, b, base)
                p = q
                continue
            p += 1

    def _declarators(self, q: int, b: int, base: str) -> None:
        f = self.f
        walked = self._walked
        while q < b:
            # a walk from a declarator start depends only on that position, and
            # names only take their first type: from a start an earlier walk
            # passed (a long parameter list, read once per type in it) nothing
            # new is declared
            if q in walked:
                return
            walked.add(q)
            ptr = 0
            while f.t(q) in ("*", "&", "&&") or f.t(q) in QUALS:
                if f.t(q) == "*":
                    ptr += 1
                q += 1
            if f.t(q) == "(" and f.t(q + 1) in ("&", "*"):
                # 'float (&s)[N]'
                q += 2
                if f.is_ident(q):
                    self.vars.setdefault(f.t(q), Ty(base, ptr + 1))
                return
            if not f.is_ident(q):
                return
            name = f.t(q)
            q += 1
            dims = 0
            while f.t(q) == "[":
                dims += 1
                q = f.close_of(q) + 1
            if f.t(q) == "(" and dims == 0:
                return  # function declaration / ctor call
            self.vars.setdefault(name, Ty(base, ptr + dims))
            # skip initializer to ',' at depth 0
            while q < b and f.t(q) not in (",", ";", ")"):
                if f.t(q) in ("(", "[", "{"):
                    q = f.close_of(q)
                q += 1
            if f.t(q) != ",":
                return
            q += 1

    # -- expressions -----------------------------------------------------
    def infer(self, a: int, b: int) -> Ty | None:
        f = self.f
        while a < b and f.t(a) == "(" and f.close_of(a) == b - 1:
            a, b = a + 1, b - 1
        if a >= b:
            return None
        leaves = []
        start = a
        p = a
        while p < b:
            s = f.t(p)
            if s in ("(", "[", "{") and p in f.match:
                p = f.match[p] + 1
                continue
            if s in ("?", "==", "!=", "<", ">", "<=", ">=", "&&", "||", "=", "+=", "-=", "*=", "/=",
                     ",", "<<", ">>", "&", "|", "^"):
                if s in ("<", ">") and p > a and f.t(p - 1) in ("static_cast", "reinterpret_cast"):
                    p += 1
                    continue
                return None
            if s in ("+", "-", "*", "/", "%") and p > start and f.t(p - 1) not in (
                    "+", "-", "*", "/", "%", "(", ","):
                leaves.append((start, p))
                start = p + 1
            p += 1
        leaves.append((start, b))
        tys = [self.leaf(x, y) for x, y in leaves]
        if any(t is None for t in tys):
            return None
        if len(tys) == 1:
            return tys[0]
        if any(t.ptr for t in tys):
            return None
        kinds = {t.scalar_kind for t in tys}
        if None in kinds:
            return None
        if "double" in kinds:
            return Ty("double")
        if "float" in kinds:
            return Ty("float")
        return Ty("int")

    def leaf(self, a: int, b: int) -> Ty | None:
        f = self.f
        while a < b and f.t(a) in ("-", "+", "~", "!"):
            a += 1
        if a >= b:
            return None
        s = f.t(a)
        k = f.kind(a)
        if b - a == 1 and k is K.NUMBER:
            return literal_type(s)
        if s == "(" and a in f.match:
            c = f.match[a]
            inner = [f.t(x) for x in range(a + 1, c)]
            base = _norm_base(inner)
            if base and c + 1 < b and all(t in INT_TYPES | FLOAT_TYPES | QUALS for t in inner):
                return Ty(base)  # C cast
            if c == b - 1:
                return self.infer(a + 1, c)
            return self._postfix(self.infer(a + 1, c), c + 1, b)
        if s in ("static_cast", "reinterpret_cast") and f.t(a + 1) == "<":
            end = f.skip_angles(a + 1)
            base = _norm_base([f.t(x) for x in range(a + 2, end - 1)])
            ptr = sum(1 for x in range(a + 2, end - 1) if f.t(x) == "*")
            return Ty(base, ptr) if base else None
        if s in FLOAT_TYPES and f.t(a + 1) == "(":
            return Ty(s)
        if s in ("threadIdx", "blockIdx", "blockDim", "gridDim") and f.t(a + 1) == ".":
            return Ty("int")
        if s in ("warpSize", "sizeof"):
            return Ty("int")
        if s == "*":
            t = self.leaf(a + 1, b)
            return Ty(t.base, t.ptr - 1) if t and t.ptr else None
        if s == "&":
            t = self.leaf(a + 1, b)
            return Ty(t.base, t.ptr + 1) if t else None
        if not f.is_ident(a):
            return None
        # qualified name sycl::foo / std::foo
        while f.t(a + 1) == "::" and f.is_ident(a + 2):
            a += 2
            s = f.t(a)
        if f.t(a + 1) == "(":
            c = f.close_of(a + 1)
            t = self.call_type(s, a)
            return self._postfix(t, c + 1, b)
        t = self.vars.get(s)
        return self._postfix(t, a + 1, b)

    def _postfix(self, t: Ty | None, p: int, b: int) -> Ty | None:
        f = self.f
        while t is not None and p < b:
            s = f.t(p)
            if s == "[":
                if t.ptr == 0:
                    return None
                t = Ty(t.base, t.ptr - 1)
                p = f.close_of(p) + 1
            elif s in (".", "->"):
                if s == "->":
                    if t.ptr != 1:
                        return None
                    t = Ty(t.base)
                if t.ptr:
                    return None
                m = VEC_RE.match(t.base)
                if not m or f.t(p + 1) not in ("x", "y", "z", "w"):
                    return None
                comp = m.group(1)
                t = Ty({"float": "float", "double": "double"}.get(comp, "int"))
                p += 2
            elif s in ("++", "--"):
                p += 1
            else:
                return None
        return t

    def call_type(self, name: str, p: int) -> Ty | None:
        f = self.f
        if name in FLOAT_RESULT_CALLS:
            return Ty("float")
        args = f.split_commas(p + 2, f.close_of(p + 1))
        if name in MATH_D or name in ("min", "max", "abs"):
            tys = [self.infer(x, y) for x, y in args]
            if tys and all(t is not None and t.scalar_kind for t in tys):
                kinds = {t.scalar_kind for t in tys}
                if name in MATH_D and kinds == {"int"}:
                    return Ty("double")
                return Ty("double") if "double" in kinds else (Ty("float") if "float" in kinds else Ty("int"))
            return None
        if name in SHUFFLE_VALUE_ARG:
            i = SHUFFLE_VALUE_ARG[name]
            if i == -1:
                t = self.infer(*args[0]) if args else None
                return Ty(t.base, t.ptr - 1) if t and t.ptr else None
            return self.infer(*args[i]) if len(args) > i else None
        if name in ("__popc", "__clz", "__ffs", "__float_as_int", "__float2int_rn", "__mul24"):
            return Ty("int")
        if name in self.ret:
            return self.ret[name]
        if VEC_RE.match(name.replace("make_", "")) and name.startswith("make_"):
            return Ty(name[5:])
        return None


def literal_type(s: str) -> Ty:
    low = s.lower()
    if low.startswith("0x"):
        return Ty("int")
    if low.endswith("f") and ("." in low or "e" in low):
        return Ty("float")
    if "." in low or "e" in low:
        return Ty("double")
    return Ty("int")


def float_literal(s: str, kind: str) -> str | None:
    """Rewrite an integer literal as a float/double literal ('0' -> '0.0f')."""
    if not re.fullmatch(r"\d+", s):
        return None
    return f"{s}.0f" if kind == "float" else f"{s}.0"
