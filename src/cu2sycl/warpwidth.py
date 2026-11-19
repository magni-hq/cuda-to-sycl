"""Opt-in narrower warps: ``--sub-group-size N --warp-size-symbol NAME ...``.

CUDA warps are 32 lanes.  Intel GPUs run best with 16-lane sub-groups, and code
that is written generically in the warp size (it asks ``warpSize`` or a
project symbol such as a ``WARP_SIZE`` macro or a ``constexpr`` function for
the width, as a HIP port does for 64-lane wavefronts) can run with them.  The
user declares the symbols that name the warp size; the translator then
decides per kernel, and a kernel runs with N-lane sub-groups only if

* every lane-width-dependent construct in it and in the device functions it
  reaches traces to ``warpSize`` or a declared symbol (see ``_violations``):
  literal shuffle widths / offsets / source lanes that only fit 32 lanes,
  partial lane masks, full-mask comparisons, lane / warp-id arithmetic with
  literal 32 / 31 / 0x1f / 5-bit shifts, 32-wide tiles;
* the device functions whose width it fixes (they use a declared symbol or
  ``warpSize`` themselves, or call a function that takes the width from a
  defaulted template / function parameter) are not also reached by a kernel
  that stays at 32 lanes;
* the host code that reads the warp size for its launches (``warpSize`` of
  ``cudaDeviceProp``, members assigned from it, declared symbols) launches,
  directly or through the host functions it calls, only kernels of one width.

Such a kernel's code is rewritten in the source before translation: declared
symbols and ``warpSize`` become N inside it and in its device functions, calls
that leave a width-defaulted template or function argument to its default get
it explicitly, and the host warp-size reads that feed its launches become N.
Everything else stays as without the option; the translation then emits
``reqd_sub_group_size(N)`` for the planned kernels.  Kernels that stay at 32
lanes get a note naming the construct.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .parse import Function
from .source import Rewriter, SourceFile

SHUFFLE_ARGS = {  # name -> (index of lane / offset argument, index of width argument)
    "__shfl_sync": (2, 3), "__shfl_up_sync": (2, 3), "__shfl_down_sync": (2, 3), "__shfl_xor_sync": (2, 3),
    "__shfl": (1, 2), "__shfl_up": (1, 2), "__shfl_down": (1, 2), "__shfl_xor": (1, 2),
}
MASKED = set(SHUFFLE_ARGS) | {"__ballot_sync", "__any_sync", "__all_sync", "__syncwarp", "__reduce_add_sync",
                              "__reduce_min_sync", "__reduce_max_sync", "__reduce_and_sync", "__reduce_or_sync",
                              "__reduce_xor_sync", "__match_any_sync", "__match_all_sync"}
FULL_MASKS = {"0xffffffff", "0xFFFFFFFF", "0xffffffffu", "0xFFFFFFFFu", "0xffffffffU", "0xFFFFFFFFU", "-1",
              "~0", "~0u", "~0U", "__activemask()"}
LANE_LITERALS = {("%", "32"), ("/", "32"), ("&", "31"), ("&", "0x1f"), ("&", "0x1F"), (">>", "5"), ("<<", "5"),
                 ("%", "32u"), ("/", "32u"), ("&", "31u")}
OPERAND_START = {"(", ",", "=", "?", ":", "return", "&&", "||", "!", ";", "{", "}"}
OPERAND_END = {")", ";", ",", "?", ":", "&&", "||", "]", "}"}
LANEISH = re.compile(r"(?i)lane|warp|threadIdx|laneid")


@dataclass
class WarpPlan:
    width: int
    kernels: set[str] = field(default_factory=set)          # kernels that run with `width` lanes
    narrow_fns: set[str] = field(default_factory=set)       # functions rewritten for `width`
    host_fns: set[str] = field(default_factory=set)         # host functions whose warp-size reads become `width`
    stays: dict[str, str] = field(default_factory=dict)     # width-dependent kernel -> reason it keeps 32


def _int(s: str) -> int | None:
    s = s.rstrip("uUlL")
    try:
        return int(s, 0)
    except ValueError:
        return None


class _Planner:
    def __init__(self, proj, width: int, symbols: list[str]):
        self.p = proj
        self.w = width
        self.syms = set(symbols)
        self.fns: dict[str, list[Function]] = {n: [f for f in fs if f.body] for n, fs in proj.funcs.items()}
        self.fns = {n: fs for n, fs in self.fns.items() if fs}
        self._wv: dict[str, set[str]] = {}
        self._cur = ""

    # ---- token helpers -------------------------------------------------
    @staticmethod
    def _body(fn: Function) -> range:
        return range(fn.body[0] + 1, fn.body[1])

    def _sym_use(self, f: SourceFile, p: int) -> int:
        """Tokens of a declared-symbol use at p ('WARP_SIZE' / 'f()'), else 0."""
        s = f.t(p)
        if s not in self.syms or f.t(p - 1) in (".", "->", "define"):
            return 0
        if f.t(p + 1) == "(" and f.t(p + 2) == ")":
            return 3
        return 1 if f.t(p + 1) != "(" else 0

    def _lit(self, t: str) -> int | None:
        """Integer value of a literal, or of an integer constant / object-like
        macro of the project that is not a declared warp-size symbol."""
        v = _int(t)
        if v is None and re.fullmatch(r"[A-Za-z_]\w*", t or "") and t not in self.syms and                 t in self.p.user_macros and t not in self._wv.get(self._cur, ()):
            v = self.p.int_consts.get(t)
        return v

    def _width_operand_left(self, f: SourceFile, op: int) -> bool:
        """The whole left operand of the comparison at `op` is the warp width."""
        if f.t(op - 1) == ")" and f.t(op - 2) == "(" and f.t(op - 3) in self.syms:
            start = op - 3
        elif self._widthish(f, op - 1):
            start = op - 1
        else:
            return False
        return f.t(start - 1) in OPERAND_START

    def _width_operand_right(self, f: SourceFile, op: int) -> bool:
        if not self._widthish(f, op + 1):
            return False
        end = op + 3 if f.t(op + 2) == "(" and f.t(op + 3) == ")" else op + 1
        return f.t(end + 1) in OPERAND_END

    def _widthish(self, f: SourceFile, p: int) -> bool:
        """A width token, or (at the end of an expression) a name holding the width."""
        if self._width_tok(f, p):
            return True
        if f.t(p) == ")" and f.t(p - 1) == "(" and f.t(p - 2) in self.syms:
            return True                       # 'sym()' ending at p
        return f.is_ident(p) and f.t(p) in self._wv.get(self._cur, ()) and f.t(p - 1) not in (".", "->")

    def _width_tok(self, f: SourceFile, p: int) -> bool:
        return f.t(p) == "warpSize" or bool(self._sym_use(f, p))

    def _calls(self, fn: Function) -> set[str]:
        f = fn.file
        out = set()
        for p in self._body(fn):
            s = f.t(p)
            if s in self.fns and s != fn.name and f.t(p + 1) in ("(", "<") and f.t(p - 1) not in (".", "->"):
                out.add(s)
        return out

    def _stmt(self, f: SourceFile, p: int, lo: int, hi: int) -> tuple[int, int]:
        a = p
        while a > lo and f.t(a - 1) not in (";", "{", "}"):
            a -= 1
        b = p
        while b < hi and f.t(b) not in (";", "{", "}"):
            b += 1
        return a, b

    # ---- width-defaulted parameters of callees ---------------------------
    def _tparam_defaults(self, fn: Function) -> list[tuple[str, str | None]]:
        f = fn.file
        if f.t(fn.decl_start) != "template":
            return []
        lt = fn.decl_start + 1
        if f.t(lt) != "<":
            return []
        gt = f.skip_angles(lt) - 1
        out = []
        for a, b in f.split_commas(lt + 1, gt):
            eq = next((q for q in range(a, b) if f.t(q) == "="), None)
            name = f.t((eq if eq is not None else b) - 1)
            out.append((name, f.compact(eq + 1, b) if eq is not None else None))
        return out

    def _is_width_text(self, t: str | None) -> bool:
        if not t:
            return False
        t = t.strip()
        return t == "warpSize" or t in self.syms or t.endswith("()") and t[:-2] in self.syms

    def _pins(self, caller: Function) -> tuple[list[tuple[int, str]], list[str]]:
        """Insertions that make width-defaulted arguments of calls in `caller`
        explicit: [(sig index to insert after, text)], plus reasons a call
        cannot be pinned."""
        f = caller.file
        ins, bad = [], []
        for p in self._body(caller):
            s = f.t(p)
            if s not in self.fns or f.t(p - 1) in (".", "->"):
                continue
            decls = self.p.funcs.get(s, [])
            # template parameter defaults
            tdefs = [self._tparam_defaults(d) for d in decls]
            widx = {next((i for i, (_, dv) in enumerate(td) if self._is_width_text(dv)), None) for td in tdefs}
            q = p + 1
            explicit = 0
            if f.t(q) == "<":
                close = f.skip_angles(q)
                if close > q + 1:
                    explicit = len(f.split_commas(q + 1, close - 1))
                q = close
            if f.t(q) != "(":
                continue
            widx.discard(None)
            if widx:
                if len(widx) > 1:
                    bad.append(f"overloads of '{s}' take the warp width at different template positions")
                else:
                    i = widx.pop()
                    if explicit <= i:
                        if explicit < i:
                            bad.append(f"call of '{s}' leaves template arguments before the width implicit")
                        elif explicit == 0:
                            ins.append((p, f"<{self.w}>"))
                        else:
                            ins.append((q - 2, f", {self.w}"))
            # function parameter defaults
            fdefs = set()
            for d in decls:
                for k, (a, b) in enumerate(d.param_ranges()):
                    eq = next((r for r in range(a, b) if d.file.t(r) == "="), None)
                    if eq is not None and self._is_width_text(d.file.compact(eq + 1, b)):
                        fdefs.add(k)
            if fdefs:
                if len(fdefs) > 1:
                    bad.append(f"overloads of '{s}' take the warp width at different argument positions")
                    continue
                k = fdefs.pop()
                close = f.close_of(q)
                nargs = 0 if close == q + 1 else len(f.split_args(q + 1, close))
                if nargs == k:
                    ins.append((close - 1, f", {self.w}" if nargs else f"{self.w}"))
                elif nargs < k:
                    bad.append(f"call of '{s}' omits arguments before its warp-width parameter")
        return ins, bad

    # ---- device-side detector ---------------------------------------------
    def _violations(self, fn: Function) -> list[str]:
        f = fn.file
        out = []
        lo, hi = fn.body
        self._cur = fn.name
        derived = self._derived(fn)
        for p in self._body(fn):
            s = f.t(p)
            line = f.line_of(p)
            if s == "__shared__":
                _, e = self._stmt(f, p, lo, hi)
                if any(f.t(x) == "[" and _int(f.t(x + 1)) == 32 and f.t(x + 2) == "]" for x in range(p, e)):
                    out.append(f"line {line}: a __shared__ array sized 32 (one slot per lane or per 32-lane warp)")
            elif s in ("==", "!=", "<", ">", "<=", ">=") and (
                    (self._width_operand_left(f, p) and self._lit(f.t(p + 1)) is not None and
                     f.t(p + 2) in OPERAND_END) or
                    (self._width_operand_right(f, p) and self._lit(f.t(p - 1)) is not None and
                     f.t(p - 2) in OPERAND_START)):
                other = f.t(p + 1) if self._lit(f.t(p + 1)) is not None else f.t(p - 1)
                out.append(f"line {line}: compares the warp width with {other} (code for particular widths)")
            elif s == "static_assert" and f.t(p + 1) == "(":
                close = f.close_of(p + 1)
                if any(self._width_tok(f, x) or (f.t(x) in derived and f.t(x - 1) not in (".", "->"))
                       for x in range(p + 2, close)):
                    out.append(f"line {line}: a static_assert on the warp width")
            elif s in SHUFFLE_ARGS and f.t(p + 1) == "(":
                args = f.split_args(p + 2, f.close_of(p + 1))
                li, wi = SHUFFLE_ARGS[s]
                if s.endswith("_sync") and args:
                    m = f.compact(*args[0])
                    if _int(m) is not None and m not in FULL_MASKS:
                        out.append(f"line {line}: '{s}' with the partial lane mask {m}")
                if len(args) > li:
                    v = self._lit(f.compact(*args[li]))
                    if v is not None and v >= self.w:
                        out.append(f"line {line}: '{s}' with lane / offset {v}")
                if len(args) > wi:
                    t = f.compact(*args[wi])
                    v = self._lit(t)
                    tps = [nm for nm, _ in self._tparam_defaults(fn)]
                    if v is not None and v > self.w:
                        out.append(f"line {line}: '{s}' with width {t}")
                    elif v is None and not (self._is_width_text(t) or t in self._wv.get(fn.name, ()) or t in tps):
                        out.append(f"line {line}: '{s}' with width '{t}', which is not the warp width")
            elif s in MASKED and s not in SHUFFLE_ARGS and s.endswith("_sync") and f.t(p + 1) == "(":
                args = f.split_args(p + 2, f.close_of(p + 1))
                if args:
                    m = f.compact(*args[0])
                    if _int(m) is not None and m not in FULL_MASKS:
                        out.append(f"line {line}: '{s}' with the partial lane mask {m}")
            elif s in ("==", "!=") and (f.t(p + 1) in FULL_MASKS or f.t(p - 1) in FULL_MASKS):
                a, b = self._stmt(f, p, lo, hi)
                if any(f.t(x) in ("__ballot_sync", "__ballot", "__activemask") for x in range(a, b)):
                    out.append(f"line {line}: a lane mask compared with a 32-lane full mask")
            elif s in ("%", "/", "&", ">>", "<<") and (
                    (s, f.t(p + 1)) in LANE_LITERALS or
                    (self._lit(f.t(p + 1)) is not None and f.t(p + 1) not in ("0x1f", "0x1F") and
                     (s, str(self._lit(f.t(p + 1)))) in LANE_LITERALS)):
                a, b = self._stmt(f, p, lo, hi)
                if any(LANEISH.search(f.t(x)) for x in range(a, b) if f.is_ident(x)):
                    out.append(f"line {line}: lane / warp arithmetic '{s} {f.t(p + 1)}'")
            elif s in ("tiled_partition", "thread_block_tile") and f.t(p + 1) == "<" and \
                    _int(f.t(p + 2)) is not None and _int(f.t(p + 2)) > self.w:
                out.append(f"line {line}: '{s}<{f.t(p + 2)}>'")
            elif s in self.fns and s != fn.name and f.t(p + 1) == "(" and f.t(p - 1) not in (".", "->") and \
                    any(self._width_fparams_of(d) for d in self.p.funcs.get(s, [])):
                close = f.close_of(p + 1)
                args = f.split_args(p + 2, close) if close > p + 2 else []
                for d in self.p.funcs.get(s, []):
                    for k in self._width_fparams_of(d):
                        if k < len(args):
                            t = f.compact(*args[k])
                            v = self._lit(t)
                            if not (v is not None and v <= self.w or self._is_width_text(t) or
                                    t in self._wv.get(fn.name, ()) or
                                    t in [nm for nm, _ in self._tparam_defaults(fn)]):
                                out.append(f"line {line}: '{s}(...)' passes a warp width '{t}' that is not the warp width")
            elif s in self.fns and f.t(p + 1) == "<" and s != fn.name:
                close = f.skip_angles(p + 1)
                if f.t(close) == "(" and self.p.sg_required.get(s):
                    out += self._check_width_targs(fn, s, [f.compact(a, b) for a, b in f.split_commas(p + 2, close - 1)],
                                                   line)
            elif s in self.fns and s != fn.name and f.t(p + 1) == "(" and f.t(p - 1) not in (".", "->", "::") and \
                    self._tpw.get(s):
                out += self._check_width_targs(fn, s, [], line)        # all template arguments defaulted / deduced
        return out

    def _tp_widths(self, dev: set[str]) -> dict[str, set[int]]:
        """Per device function: positions of its template parameters that are
        used as a warp width (a shuffle's width argument, or passed to such a
        parameter of a callee), to a fixpoint."""
        names = {n: [nm for fn in self.fns[n][:1] for nm, _ in self._tparam_defaults(fn)] for n in dev}
        out: dict[str, set[int]] = {n: set() for n in dev}
        for n in dev:
            for fn in self.fns[n]:
                f = fn.file
                for q in self._body(fn):
                    if f.t(q) in SHUFFLE_ARGS and f.t(q + 1) == "(":
                        args = f.split_args(q + 2, f.close_of(q + 1))
                        wi = SHUFFLE_ARGS[f.t(q)][1]
                        if len(args) > wi:
                            t = f.compact(*args[wi])
                            if t in names[n]:
                                out[n].add(names[n].index(t))
        # template parameters passed to a callee's width-defaulted function parameter
        for n in dev:
            for fn in self.fns[n]:
                f = fn.file
                for q in self._body(fn):
                    c = f.t(q)
                    if c not in dev or c == n or f.t(q + 1) != "(" or f.t(q - 1) in (".", "->"):
                        continue
                    pos = set().union(*(self._width_fparams_of(d) for d in self.p.funcs.get(c, [])))
                    if not pos:
                        continue
                    close = f.close_of(q + 1)
                    args = f.split_args(q + 2, close) if close > q + 2 else []
                    for k in pos:
                        if k < len(args) and f.compact(*args[k]) in names[n]:
                            out[n].add(names[n].index(f.compact(*args[k])))
        changed = True
        while changed:
            changed = False
            for n in dev:
                for fn in self.fns[n]:
                    f = fn.file
                    for q in self._body(fn):
                        c = f.t(q)
                        if c not in dev or c == n or f.t(q + 1) != "<" or not out.get(c):
                            continue
                        close = f.skip_angles(q + 1)
                        if f.t(close) != "(":
                            continue
                        for i, (a, b) in enumerate(f.split_commas(q + 2, close - 1)):
                            t = f.compact(a, b)
                            if i in out[c] and t in names[n] and names[n].index(t) not in out[n]:
                                out[n].add(names[n].index(t))
                                changed = True
        return out

    def _width_fparams_of(self, d: Function) -> set[int]:
        """Function parameter positions of d whose default is the warp width."""
        out = set()
        for k, (a, b) in enumerate(d.param_ranges()):
            eq = next((r for r in range(a, b) if d.file.t(r) == "="), None)
            if eq is not None and self._is_width_text(d.file.compact(eq + 1, b)):
                out.add(k)
        return out

    def _check_width_targs(self, fn: Function, callee: str, targs: list[str], line: int) -> list[str]:
        """A call of `callee` from fn: every template parameter used as a warp
        width must be bound to the width (or a literal <= N); one bound to fn's
        own template parameter is checked at fn's calls instead."""
        out = []
        pos = self._tpw.get(callee, set()) | self._width_params(callee)
        defaults = next((self._tparam_defaults(d) for d in self.p.funcs.get(callee, []) if d.body), [])
        tps = [nm for nm, _ in self._tparam_defaults(fn)]
        for i in sorted(pos):
            if i < len(targs):
                t = targs[i]
            elif i < len(defaults) and defaults[i][1] is not None:
                t = defaults[i][1]
            else:
                continue
            v = self._lit(t)
            if v is not None and v <= self.w or self._is_width_text(t) or t in self._wv.get(fn.name, ()) or t in tps:
                continue
            out.append(f"line {line}: '{callee}' gets the warp width '{t}', which is not the warp width")
        for t in targs:
            if self._lit(t) == 32 and self.p.sg_required.get(callee):
                out.append(f"line {line}: '{callee}<...{t}...>' passes 32 to a warp function")
                break
        return out

    def _width_params(self, name: str) -> set[int]:
        """Template parameter positions of `name` whose default is the warp width."""
        out = set()
        for d in self.p.funcs.get(name, []):
            for i, (_, dv) in enumerate(self._tparam_defaults(d)):
                if self._is_width_text(dv):
                    out.add(i)
        return out

    def _width_valued(self, dev: set[str]) -> dict[str, set[str]]:
        """Per device function: names that always hold the warp width itself.
        Locals initialised with a width token, template parameters defaulted to
        it, and template parameters every call binds to a width-valued
        argument (to a fixpoint)."""
        wv: dict[str, set[str]] = {}
        tp_names: dict[str, list[str]] = {}
        for n in dev:
            names = set()
            for fn in self.fns[n]:
                f = fn.file
                td = self._tparam_defaults(fn)
                tp_names[n] = [nm for nm, _ in td]
                names |= {nm for nm, dv in td if self._is_width_text(dv)}
                names |= {fn.param_names()[k] for k in self._width_fparams_of(fn)}
                lo, hi = fn.body
                for q in range(lo + 1, hi):
                    if f.t(q) == "=" and f.is_ident(q - 1):
                        _, e = self._stmt(f, q, lo, hi)
                        if self._is_width_text(f.compact(q + 1, e)):
                            names.add(f.t(q - 1))
            wv[n] = names
        # template parameters bound to the width at every call
        while True:
            bound: dict[tuple[str, int], bool] = {}
            for n in dev:
                for fn in self.fns[n]:
                    f = fn.file
                    for q in self._body(fn):
                        c = f.t(q)
                        if c not in dev or c == n or f.t(q + 1) != "<" or f.t(q - 1) in (".", "->"):
                            continue
                        close = f.skip_angles(q + 1)
                        if f.t(close) != "(":
                            continue
                        for i, (a, b) in enumerate(f.split_commas(q + 2, close - 1)):
                            t = f.compact(a, b)
                            ok = self._is_width_text(t) or t in wv[n]
                            bound[(c, i)] = bound.get((c, i), True) and ok
            changed = False
            for (c, i), ok in bound.items():
                names = tp_names.get(c, [])
                if ok and i < len(names) and names[i] not in wv[c]:
                    wv[c].add(names[i])
                    changed = True
            if not changed:
                return wv

    def _derived(self, fn: Function) -> set[str]:
        """Locals and template parameters computed from the warp width."""
        f = fn.file
        names: set[str] = set()
        for nm, dv in self._tparam_defaults(fn):
            if self._is_width_text(dv):
                names.add(nm)
        lo, hi = fn.body
        grew = True
        while grew:
            grew = False
            for p in range(lo + 1, hi):
                if f.t(p) == "=" and f.is_ident(p - 1) and f.t(p - 1) not in names:
                    _, e = self._stmt(f, p, lo, hi)
                    if any(self._width_tok(f, x) or f.t(x) in names for x in range(p + 1, e)):
                        names.add(f.t(p - 1))
                        grew = True
        return names

    def _direct_width(self, fn: Function) -> bool:
        f = fn.file
        return any(self._width_tok(f, p) for p in self._body(fn))

    # ---- host side -----------------------------------------------------------
    def _host_sources(self) -> set[str]:
        """Member names that carry the device warp size (assigned from
        'prop.warpSize' or from another such member), by fixpoint."""
        tainted = {"warpSize"}
        changed = True
        while changed:
            changed = False
            for fs in self.fns.values():
                for fn in fs:
                    f = fn.file
                    for p in self._body(fn):
                        if f.t(p) == "=" and f.t(p - 2) in (".", "->") and f.is_ident(p - 1) and \
                                f.t(p - 1) not in tainted:
                            a, b = self._stmt(f, p, fn.body[0], fn.body[1])
                            if any(f.t(x) in tainted and f.t(x - 1) in (".", "->") for x in range(p + 1, b)):
                                tainted.add(f.t(p - 1))
                                changed = True
        return tainted

    def _host_reads(self, fn: Function, members: set[str]) -> list[tuple[int, int]]:
        """Sig ranges of warp-size reads in host function fn."""
        f = fn.file
        out = []
        for p in self._body(fn):
            n = self._sym_use(f, p)
            if n:
                out.append((p, p + n))
            elif f.t(p) in members and f.t(p - 1) in (".", "->") and f.t(p + 1) != "=":
                a = self._chain_start(f, p - 1, fn.body[0])
                if a is not None:
                    out.append((a, p + 1))
        return out

    @staticmethod
    def _chain_start(f: SourceFile, dot: int, lo: int) -> int | None:
        """Start of the postfix expression that ends at the member operator `dot`."""
        q = dot - 1
        while q > lo:
            t = f.t(q)
            if t in (")", "]"):
                o = q - 1
                depth = 1
                while o > lo and depth:
                    if f.t(o) in (")", "]"):
                        depth += 1
                    elif f.t(o) in ("(", "["):
                        depth -= 1
                    o -= 1
                q = o
                continue
            if f.is_ident(q):
                if f.t(q - 1) in (".", "->", "::"):
                    q -= 2
                    continue
                return q
            return None
        return None

    def _fed(self, host: set[str], members: set[str], wdep: set[str]) -> dict:
        """For every warp-size read in host code: the width-dependent kernels
        whose launch configuration or arguments its value reaches (through
        locals assigned from it and the parameters of host functions it is
        passed to)."""
        launches: dict[str, list] = {}
        for ln in self.p.launches:
            if ln.func is not None:
                launches.setdefault(ln.func.name, []).append(ln)
        out = {}
        for h in sorted(host):
            for fn in self.fns[h]:
                if fn.is_kernel:
                    continue
                for a, b in self._host_reads(fn, members):
                    out[(h, (str(fn.file.path), a))] = self._flow(fn, (a, b), launches, wdep, host)
        return out

    def _flow(self, fn: Function, read, launches, wdep: set[str], host: set[str]) -> set[str]:
        ks: set[str] = set()
        seen = set()
        todo = [(fn, frozenset(), read)]
        while todo:
            g, tparams, rd = todo.pop()
            key = (str(g.file.path), g.name_p, tparams, rd)
            if key in seen:
                continue
            seen.add(key)
            f = g.file
            names = set(tparams)
            lo, hi = g.body

            def hot(x0, x1):
                return any((rd is not None and rd[0] <= x < rd[1]) or
                           (f.t(x) in names and f.t(x - 1) not in (".", "->")) for x in range(x0, x1))
            # locals assigned from the read or from tainted names (to a fixpoint)
            grew = True
            while grew:
                grew = False
                for p in range(lo + 1, hi):
                    if f.t(p) == "=" and f.is_ident(p - 1) and f.t(p - 1) not in names:
                        _, e = self._stmt(f, p, lo, hi)
                        if hot(p + 1, e):
                            names.add(f.t(p - 1))
                            grew = True
                    elif f.is_ident(p) and f.t(p + 1) in ("(", "{") and f.is_ident(p - 1) and \
                            f.t(p - 1) not in ("return", "else", "new", "delete") and f.t(p) not in names and \
                            f.t(p) not in self.fns and f.t(p - 1) not in self.fns:
                        close = f.close_of(p + 1)
                        if hot(p + 2, close):
                            names.add(f.t(p))      # 'T x(expr)' / 'T x{expr}'
                            grew = True
            for ln in launches.get(g.name, []):
                if ln.file is not f or not (lo < ln.stmt[0] < hi):
                    continue
                if ln.callee in wdep and (hot(ln.stmt[0], ln.stmt[1]) or
                                          any(hot(a, b) for a, b in list(ln.cfg) + list(ln.args))):
                    ks.add(ln.callee)
            # host functions it passes a tainted value to
            for p in range(lo + 1, hi):
                c = f.t(p)
                if c not in host or c == g.name or f.t(p - 1) in (".", "->"):
                    continue
                q = p + 1
                if f.t(q) == "<":
                    q = f.skip_angles(q)
                if f.t(q) != "(":
                    continue
                close = f.close_of(q)
                args = f.split_args(q + 1, close) if close > q + 1 else []
                idx = {i for i, (a, b) in enumerate(args) if hot(a, b)}
                if not idx:
                    continue
                for d in self.fns.get(c, []):
                    if d.is_kernel or (d.is_device_code and not d.is_host_device):
                        continue
                    pn = d.param_names()
                    tp = frozenset(pn[i] for i in idx if i < len(pn) and pn[i])
                    if tp:
                        todo.append((d, tp, None))
        return ks

    # ---- the plan ---------------------------------------------------------------
    def plan(self) -> WarpPlan:
        p = self.p
        plan = WarpPlan(self.w)
        kernels = {n for n, fs in self.fns.items() if any(fn.is_kernel for fn in fs)}
        dev = {n for n, fs in self.fns.items() if any(fn.is_device_code for fn in fs)}
        calls = {n: set().union(*(self._calls(fn) for fn in fs)) for n, fs in self.fns.items()}

        def closure(k: str, within: set[str]) -> set[str]:
            seen, todo = {k}, [k]
            while todo:
                for c in calls.get(todo.pop(), ()):
                    if c in within and c not in seen:
                        seen.add(c)
                        todo.append(c)
            return seen

        dclos = {k: closure(k, dev) for k in kernels}
        self._wv = self._width_valued(dev)
        self._tpw = self._tp_widths(dev)
        direct = {n for n in dev if any(self._direct_width(fn) for fn in self.fns[n])}
        pins = {n: [self._pins(fn) for fn in self.fns[n]] for n in dev}
        pinning = {n for n, ps in pins.items() if any(ins for ins, _ in ps)}
        sensitive = direct | pinning
        viol = {n: [v for fn in self.fns[n] for v in self._violations(fn)] +
                   [b for _, bs in pins[n] for b in bs] for n in dev}
        # width-dependent kernels: warp operations or the width itself somewhere below
        wdep = {k for k in kernels if p.sg_required.get(k) or dclos[k] & sensitive}
        narrow = set()
        for k in sorted(wdep):
            v = next((x for n in sorted(dclos[k]) for x in viol[n] if n not in self.syms), None)
            if v is None:
                narrow.add(k)
            else:
                plan.stays[k] = v
        members = self._host_sources()
        host = {n for n, fs in self.fns.items() if any(not fn.is_device_code or fn.is_host_device for fn in fs)}
        fed = self._fed(host, members, wdep)        # (fn, read) -> width-dependent kernels it feeds
        changed = True
        while changed:
            changed = False
            # device functions that fix the width must not be shared with 32-lane kernels
            wide_reach = set().union(*(dclos[k] for k in wdep - narrow)) if wdep - narrow else set()
            for k in sorted(narrow):
                shared = sorted((dclos[k] & sensitive & wide_reach) - {k} - self.syms)
                if shared:
                    narrow.discard(k)
                    plan.stays[k] = f"its device function '{shared[0]}' fixes the warp width and is also used " \
                                    f"by a kernel that keeps 32 lanes"
                    changed = True
            # a warp-size read on the host feeds the launches of kernels of one width only
            for (h, _), ks in sorted(fed.items()):
                if ks & narrow and ks - narrow:
                    for k in sorted(ks & narrow):
                        narrow.discard(k)
                        plan.stays[k] = f"a warp-size read in host function '{h}' feeds its launch and that of " \
                                        f"the 32-lane kernel '{sorted(ks - narrow)[0]}'"
                    changed = True
        plan.kernels = narrow
        plan.narrow_fns = set().union(*(dclos[k] for k in narrow)) - self.syms if narrow else set()
        self._rewrite_reads = {key for key, ks in fed.items() if ks and ks <= narrow}
        plan.host_fns = {h for h, _ in self._rewrite_reads}
        return plan

    # ---- rewrite -----------------------------------------------------------------
    def rewrite(self, plan: WarpPlan) -> dict[str, str]:
        rws: dict[str, tuple[SourceFile, Rewriter]] = {}

        def rw_of(f: SourceFile) -> Rewriter:
            k = str(f.path)
            if k not in rws:
                rws[k] = (f, Rewriter(f))
            return rws[k][1]

        done: set[tuple[str, int]] = set()
        for n in sorted(plan.narrow_fns):
            for fn in self.fns.get(n, []):
                if not fn.is_device_code:
                    continue
                f = fn.file
                rw = rw_of(f)
                # the declaration too: __launch_bounds__(..., WARP_SIZE) and similar
                for q in range(fn.decl_start, fn.body[1]):
                    if (str(f.path), q) in done:
                        continue
                    if fn.lparen < q < fn.rparen:
                        continue          # parameter defaults are pinned at the calls instead
                    m = 1 if f.t(q) == "warpSize" else self._sym_use(f, q)
                    if m:
                        rw.replace(q, q + m, str(self.w))
                        done.add((str(f.path), q))
                for (q, text) in (i for ins, _ in [self._pins(fn)] for i in ins):
                    if (str(f.path), q, text) not in done:
                        rw.insert_after(q, text)
                        done.add((str(f.path), q, text))
        members = self._host_sources()
        for h in sorted(plan.host_fns):
            for fn in self.fns.get(h, []):
                if fn.is_kernel or (fn.is_device_code and not fn.is_host_device):
                    continue
                f = fn.file
                for a, b in self._host_reads(fn, members):
                    if (h, (str(f.path), a)) in self._rewrite_reads and (str(f.path), a) not in done:
                        rw_of(f).replace(a, b, str(self.w))
                        done.add((str(f.path), a))
        return {k: rw.render_file() for k, (f, rw) in rws.items()}


def plan_and_rewrite(proj, width: int, symbols: list[str]) -> tuple[WarpPlan, dict[str, str]]:
    pl = _Planner(proj, width, symbols)
    plan = pl.plan()
    return plan, pl.rewrite(plan)
