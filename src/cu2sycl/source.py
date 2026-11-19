"""Source file model: tokens, significant-token view, bracket matching and a
nesting-aware rewriter.

Positions used throughout the translator are *significant-token indices*
(``p``) into ``SourceFile.sig``; ``SourceFile.tok(p)`` returns the token.  The
rewriter records edits over half-open significant ranges ``[a, b)`` and
renders them back to text, preserving all trivia (whitespace, comments) and
preprocessor lines that are not touched.
"""
from __future__ import annotations
import re

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .lexer import K, Token, tokenize, view

OPEN = {"(": ")", "[": "]", "{": "}"}
_IDENT = K.IDENT
CLOSE = {v: k for k, v in OPEN.items()}


class SourceFile:
    def __init__(self, path: str | Path, text: str):
        self.path = Path(path)
        self.text = text
        self.toks: list[Token] = tokenize(text)
        # a text seen before shares its tokens (lexer cache), and with them
        # the sig view and bracket matches (not modified after this)
        self.sig, self.match, self._stoks, self._stext = view(self.toks, self._views)
        self._n = len(self.sig)

    def _views(self) -> tuple[list[int], dict[int, int], list[Token], list[str]]:
        dead = _dead_regions(self.toks)
        # significant tokens: not trivia, not preprocessor, not EOF, not in '#if 0'
        self.sig: list[int] = [
            i for i, t in enumerate(self.toks)
            if not t.trivia and not t.in_pp and t.kind is not K.EOF and i not in dead
        ]
        self._stoks = [self.toks[i] for i in self.sig]      # sig tokens and their texts, for tok() / t()
        self._stext = [t.text for t in self._stoks]
        self._n = len(self.sig)
        self.match: dict[int, int] = {}
        self._match_brackets()
        return self.sig, self.match, self._stoks, self._stext

    # -- basic access -----------------------------------------------------
    def __len__(self) -> int:
        return len(self.sig)

    def tok(self, p: int) -> Token:
        if 0 <= p < self._n:
            return self._stoks[p]
        return self.toks[-1]  # EOF

    def t(self, p: int) -> str:
        """Text of significant token p ('' when out of range)."""
        if 0 <= p < self._n:
            return self._stext[p]
        return ""

    def kind(self, p: int) -> K:
        if 0 <= p < self._n:
            return self._stoks[p].kind
        return self.toks[-1].kind

    def is_ident(self, p: int) -> bool:
        return 0 <= p < self._n and self._stoks[p].kind is _IDENT

    def adjacent(self, p: int, q: int) -> bool:
        """True if sig tokens p and q touch in the source (no trivia between)."""
        return self.tok(p).end == self.tok(q).start

    def text_of(self, a: int, b: int) -> str:
        """Original source text covering sig tokens [a, b) (incl. inner trivia)."""
        if a >= b:
            return ""
        return self.text[self.tok(a).start:self.tok(b - 1).end]

    def compact(self, a: int, b: int) -> str:
        """Token texts of [a, b) joined with single spaces where needed."""
        out: list[str] = []
        for p in range(a, b):
            s = self.t(p)
            if out and _needs_space(out[-1], s):
                out.append(" ")
            out.append(s)
        return "".join(out)

    def line_indent(self, p: int) -> str:
        """Leading whitespace of the line containing sig token p."""
        start = self.tok(p).start
        ls = self.text.rfind("\n", 0, start) + 1
        j = ls
        while j < len(self.text) and self.text[j] in " \t":
            j += 1
        return self.text[ls:j]

    def line_of(self, p: int) -> int:
        return self.text.count("\n", 0, self.tok(p).start) + 1

    def pp_condition(self, p: int) -> str | None:
        """The preprocessor condition under which sig token p is compiled, as an
        '#if' expression ('defined(A) && !(B > 1)'), or None when p is not
        inside a conditional branch.  Include guards ('#ifndef X' directly
        followed by '#define X') are not conditions."""
        ti = self.sig[p]
        frames: list[list[str]] = []   # per open #if: the branch conditions so far (last = current)
        i, n = 0, len(self.toks)
        while i < n and i < ti:
            t = self.toks[i]
            if t.kind is not K.PP_BEGIN:
                i += 1
                continue
            j, words = i + 1, []
            while j < n and self.toks[j].kind is not K.PP_END:
                if not self.toks[j].trivia:
                    words.append(self.toks[j].text)
                j += 1
            d, arg = (words[0] if words else ""), " ".join(words[1:])
            if d in ("if", "ifdef", "ifndef"):
                c = {"if": f"({arg})", "ifdef": f"defined({arg})", "ifndef": f"!defined({arg})"}[d]
                if d == "ifndef" and self._defines_next(j, arg):
                    c = ""                                  # include guard
                frames.append([c])
            elif d == "elif" and frames:
                frames[-1].append(f"({arg})")
            elif d == "else" and frames:
                frames[-1].append("")
            elif d == "endif" and frames:
                frames.pop()
            i = j
        conds = []
        for fr in frames:
            *prev, cur = fr
            neg = [f"!({c})" for c in prev if c]
            if not cur and not neg:
                continue
            conds.append(" && ".join(([cur] if cur else []) + neg))
        conds = [c for c in conds if c]
        return " && ".join(f"({c})" for c in conds) if conds else None

    def _defines_next(self, j: int, name: str) -> bool:
        """The directive after token j is '#define name' (an include guard)."""
        n = len(self.toks)
        while j < n and self.toks[j].kind is not K.PP_BEGIN:
            if not self.toks[j].trivia and self.toks[j].kind is not K.PP_END:
                return False
            j += 1
        words = []
        j += 1
        while j < n and self.toks[j].kind is not K.PP_END:
            if not self.toks[j].trivia:
                words.append(self.toks[j].text)
            j += 1
        return words[:2] == ["define", name]

    # -- brackets ---------------------------------------------------------
    def _match_brackets(self) -> None:
        stack: list[int] = []
        # Conditional branches that each open (or close) a bracket, e.g.
        #   #ifdef A  for (...) {  #else  for (...) {  #endif ... }
        # are matched as the compiler sees one branch: every #elif/#else
        # branch starts from the stack as it was at the #if, and at #endif
        # the first branch's state wins when the branches disagree.
        events = _pp_events(self.toks)
        ev = 0
        frames: list[list] = []      # [stack at #if, stack at end of first branch or None]
        for p in range(len(self.sig)):
            ti = self.sig[p]
            while ev < len(events) and events[ev][0] < ti:
                d = events[ev][1]
                if d in ("if", "ifdef", "ifndef"):
                    frames.append([list(stack), None])
                elif d in ("elif", "else") and frames:
                    if frames[-1][1] is None:
                        frames[-1][1] = list(stack)
                    stack = list(frames[-1][0])
                elif d == "endif" and frames:
                    saved, first = frames.pop()
                    if first is not None and stack != first:
                        stack = first
                ev += 1
            tk = self.tok(p)
            if tk.kind is not K.PUNCT:
                continue
            s = tk.text
            if s in OPEN:
                stack.append(p)
            elif s in CLOSE:
                # tolerate imbalance (e.g. from #if branches): pop to a match
                while stack and self.t(stack[-1]) != CLOSE[s]:
                    stack.pop()
                if stack:
                    q = stack.pop()
                    self.match[q] = p
                    self.match[p] = q

    def in_brackets(self, x: int, a: int, b: int) -> bool:
        """Is sig token x (a <= x < b) nested inside (), [] or {} within [a, b)?"""
        depth = 0
        for q in range(a, x):
            t = self.t(q)
            if t in ("(", "[", "{"):
                depth += 1
            elif t in (")", "]", "}"):
                depth -= 1
        return depth > 0

    def close_of(self, p: int) -> int:
        return self.match.get(p, len(self.sig))

    def split_commas(self, a: int, b: int) -> list[tuple[int, int]]:
        """Split [a, b) at top-level commas (respects (), [], {} and simple <>)."""
        parts: list[tuple[int, int]] = []
        start = a
        p = a
        angle = 0
        while p < b:
            s = self.t(p)
            if s in OPEN and p in self.match:
                p = self.match[p] + 1
                continue
            if s == "<" and self._looks_template_open(p):
                angle += 1
            elif s == ">" and angle:
                angle -= 1
            elif s == ">>" and angle:
                angle = max(0, angle - 2)
            elif s == "," and angle == 0:
                parts.append((start, p))
                start = p + 1
            p += 1
        if start < b or parts:
            parts.append((start, b))
        return parts

    def split_args(self, a: int, b: int) -> list[tuple[int, int]]:
        """split_commas that also keeps template-ids whole: an identifier
        followed by '<' whose matching '>' is followed by ',', ')', '(', '::',
        '>' or the end ('k<A, B, C>' and 'f<T>(x)', but not 'a < b, c > d')."""
        parts: list[tuple[int, int]] = []
        start = p = a
        while p < b:
            s = self.t(p)
            if s in OPEN and p in self.match:
                p = self.match[p] + 1
                continue
            if s == "<" and p > a and self.is_ident(p - 1):
                e = self._template_close(p, b)
                if e is not None:
                    p = e
                    continue
            if s == ",":
                parts.append((start, p))
                start = p + 1
            p += 1
        if start < b or parts:
            parts.append((start, b))
        return parts

    def _template_close(self, p: int, b: int) -> int | None:
        """p at '<' after an identifier: index just past the matching '>' if
        the bracket looks like a template argument list, else None."""
        depth = 0
        q = p
        while q < b:
            s = self.t(q)
            if s in OPEN and q in self.match:
                q = self.match[q] + 1
                continue
            if s == "<":
                depth += 1
            elif s in (">", ">>"):
                depth -= 1 if s == ">" else 2
                if depth <= 0:
                    if depth < 0:
                        return None
                    nxt = self.t(q + 1) if q + 1 < b else ","
                    return q + 1 if nxt in (",", ")", "(", "::", ">", "{") else None
            elif s in (";", "{", "}", "&&", "||", "?"):
                return None
            q += 1
        return None

    def _looks_template_open(self, p: int) -> bool:
        prev = self.t(p - 1)
        return prev in ("static_cast", "reinterpret_cast", "const_cast", "dynamic_cast",
                        "template", "vector", "array", "tuple", "pair", "complex",
                        "numeric_limits", "atomic_ref", "unique_ptr", "shared_ptr")

    def skip_angles(self, p: int) -> int:
        """p is at '<'; return index just past the matching '>'."""
        depth = 0
        n = len(self.sig)
        while p < n:
            s = self.t(p)
            if s in ("(", "[", "{") and p in self.match:
                p = self.match[p] + 1
                continue
            if s == "<":
                depth += 1
            elif s == ">":
                depth -= 1
            elif s == ">>":
                depth -= 2
            elif s in (";", "{", "}"):
                return p
            p += 1
            if depth <= 0:
                return p
        return p


def _pp_events(toks: list[Token]) -> list[tuple[int, str]]:
    """(token index, directive) for every conditional directive, in order."""
    out = []
    i, n = 0, len(toks)
    while i < n:
        if toks[i].kind is K.PP_BEGIN:
            j = i + 1
            while j < n and toks[j].trivia and toks[j].kind is not K.PP_END:
                j += 1
            d = toks[j].text if j < n and toks[j].kind is not K.PP_END else ""
            if d in ("if", "ifdef", "ifndef", "elif", "else", "endif"):
                out.append((i, d))
        i += 1
    return out


# nvcc's compiler-identity macros, as the translated (CUDA) code saw them:
# '#ifdef __CUDACC__' branches are the ones that were translated, so they stay
# live; nvcc's version is the one the runtime declares (CUDART_VERSION 12000)
CUDACC_VALUES = {"__CUDACC__": "1", "__NVCC__": "1", "__CUDACC_VER_MAJOR__": "12", "__CUDACC_VER_MINOR__": "0",
                 "__CUDACC_VER_BUILD__": "0"}
CUDACC_UNDEF = {"__CUDACC_RTC__", "__CUDACC_DEBUG__"}


def _cudacc_cond(d: str, arg: str):
    """True/False for a branch condition that only tests whether nvcc's
    identity macros are defined ('#ifndef __CUDACC__', '#if !defined(__NVCC__)'),
    None for anything else."""
    names = CUDACC_VALUES.keys() | CUDACC_UNDEF
    if d in ("ifdef", "ifndef"):
        if arg in names:
            return (arg in CUDACC_VALUES) == (d == "ifdef")
        return None
    m = re.fullmatch(r"(!\s*)?(?:defined\s*\(\s*(\w+)\s*\)|defined\s+(\w+))", arg.strip())
    if m:
        n = m.group(2) or m.group(3)
        if n in names:
            return (n in CUDACC_VALUES) != bool(m.group(1))
    return None


SYCL_GUARD_NAMES = {"SYCL_LANGUAGE_VERSION", "CL_SYCL_LANGUAGE_VERSION", "__SYCL_DEVICE_ONLY__", "SYCL_EXTERNAL"}
_BACKEND_NAMES = {"__CUDACC__", "__HIPCC__"}


def own_sycl_port_toks(toks: list[Token]) -> bool:
    """Conditional directives test both a SYCL macro and __CUDACC__ / __HIPCC__."""
    seen_sycl = seen_backend = False
    i, n = 0, len(toks)
    while i < n:
        if toks[i].kind is K.PP_BEGIN:
            j = i + 1
            words = []
            while j < n and toks[j].kind is not K.PP_END:
                if not toks[j].trivia:
                    words.append(toks[j].text)
                j += 1
            if words and words[0] in ("if", "ifdef", "ifndef", "elif"):
                ws = set(words[1:])
                seen_sycl = seen_sycl or bool(ws & SYCL_GUARD_NAMES)
                seen_backend = seen_backend or bool(ws & _BACKEND_NAMES)
                if seen_sycl and seen_backend:
                    return True
            i = j
        i += 1
    return False


def own_sycl_port(text: str) -> bool:
    return own_sycl_port_toks(tokenize(text))


def _dead_regions(toks: list[Token]) -> set[int]:
    """Token indices inside '#if 0' (or '#elif 0') branches, and inside the
    branches nvcc's identity macros rule out ('#ifndef __CUDACC__')."""
    dead: set[int] = set()
    stack: list[tuple[bool, bool]] = []   # per #if level: (outer dead, a branch surely taken)
    i, n = 0, len(toks)
    # a multi-backend library (it tests the SYCL compiler as well as CUDA / HIP)
    # keeps its own SYCL port: there nvcc's identity macros are left alone
    cudacc = not own_sycl_port_toks(toks)
    cur_dead = False
    while i < n:
        t = toks[i]
        if t.kind is K.PP_BEGIN:
            j = i + 1
            words = []
            while j < n and toks[j].kind is not K.PP_END:
                if not toks[j].trivia:
                    words.append(toks[j].text)
                j += 1
            d = words[0] if words else ""
            arg = " ".join(words[1:])
            if d in ("if", "ifdef", "ifndef"):
                c = False if d == "if" and arg in ("0", "(0)") else (_cudacc_cond(d, arg) if cudacc else None)
                stack.append((cur_dead, c is True))
                cur_dead = cur_dead or c is False
            elif d in ("else", "elif") and stack:
                outer, taken = stack[-1]
                c = None if d == "else" else (False if arg in ("0", "(0)") else
                                              _cudacc_cond("if", arg) if cudacc else None)
                cur_dead = outer or taken or c is False
                stack[-1] = (outer, taken or (d == "else") or c is True)
            elif d == "endif" and stack:
                cur_dead = stack.pop()[0]
            i = j
            continue
        if cur_dead:
            dead.add(i)
        i += 1
    return dead


def _needs_space(a: str, b: str) -> bool:
    if not a or not b:
        return False
    wa = a[-1].isalnum() or a[-1] == "_"
    wb = b[0].isalnum() or b[0] == "_"
    if wa and wb:
        return True
    # avoid gluing operators into new tokens ('-' '-' -> '--', '<' '<' etc.)
    if a[-1] in "+-<>&|=" and b[0] in "+-<>&|=":
        return True
    return False


# ---------------------------------------------------------------------------
# Rewriter
# ---------------------------------------------------------------------------

Render = Callable[[int, int], str]


@dataclass
class _Edit:
    a: int
    b: int
    fn: Callable[[Render], str]
    prio: int = 0


@dataclass
class Rewriter:
    """Nesting-aware edit list over significant-token ranges.

    * ``replace(a, b, fn)`` replaces sig tokens [a, b).  ``fn(render)`` builds
      the replacement; it may call ``render(x, y)`` for any sub-range of
      [a, b) to obtain that sub-range *with inner edits applied*.
    * ``insert_before(p, text)`` / ``insert_after(p, text)`` add text.
    Edits must nest properly (no partial overlap); for edits sharing a start
    the widest wins at the outer level.
    """

    src: SourceFile
    edits: list[_Edit] = field(default_factory=list)
    before: dict[int, list[str]] = field(default_factory=dict)
    after: dict[int, list[str]] = field(default_factory=dict)

    def replace(self, a: int, b: int, fn: Callable[[Render], str] | str, prio: int = 0) -> None:
        if isinstance(fn, str):
            s = fn
            fn = lambda _r, s=s: s  # noqa: E731
        self.edits.append(_Edit(a, b, fn, prio))

    def insert_before(self, p: int, text: str) -> None:
        self.before.setdefault(p, []).append(text)

    def insert_after(self, p: int, text: str) -> None:
        self.after.setdefault(p, []).append(text)

    def covered(self, p: int) -> bool:
        """Some replace() edit spans sig token p."""
        # the union of the edit ranges as sorted disjoint [a, b) intervals,
        # brought up to date with the edits added since the last call
        starts, ends, seen = self.__dict__.setdefault("_cov", ([], [], [0]))
        for e in self.edits[seen[0]:]:
            a, b = e.a, e.b
            if a >= b:
                continue
            i = bisect_right(ends, a - 1)          # first interval ending at or after a
            j = bisect_left(starts, b + 1)         # intervals [i, j) touch [a, b)
            if i < j:
                a, b = min(a, starts[i]), max(b, ends[j - 1])
            starts[i:j] = [a]
            ends[i:j] = [b]
        seen[0] = len(self.edits)
        i = bisect_right(starts, p) - 1
        return i >= 0 and p < ends[i]

    def render_file(self) -> str:
        self._index()
        src = self.src
        body = self._render(0, len(src.sig))
        # leading / trailing text outside the first/last significant token
        if not src.sig:
            return src.text
        head = src.text[: src.tok(0).start]
        tail = src.text[src.tok(len(src.sig) - 1).end:]
        return head + body + tail

    # -- internals --------------------------------------------------------
    def _index(self) -> None:
        self._by_start: dict[int, list[_Edit]] = {}
        for e in self.edits:
            self._by_start.setdefault(e.a, []).append(e)
        for lst in self._by_start.values():
            lst.sort(key=lambda e: (-(e.b - e.a), -e.prio))
        self._active: set[int] = set()

    def _gap(self, p: int) -> str:
        """Source text between sig token p and p+1 (trivia / pp lines)."""
        src = self.src
        g = src.text[src.tok(p).end: src.tok(p + 1).start]
        dla = getattr(self, "drop_line_after", None)
        if dla and p in dla:
            k = g.find("\n")
            if k != -1 and g[:k].strip(" \t\r") == "":
                return g[k + 1:]
        drop = getattr(self, "drop_gap_after", None)
        if drop and p in drop:
            lines_before = getattr(self, "drop_line_before", set())
            if (p + 1) in lines_before or g.strip(" \t") == "":
                return ""
            # drop only the leading spaces of the gap
            return g.lstrip(" \t")
        dl = getattr(self, "drop_line_before", None)
        if dl and (p + 1) in dl:
            # removing a whole line: drop the indentation before it
            k = g.rfind("\n")
            if k != -1 and g[k + 1:].strip(" \t") == "":
                return g[:k + 1]
        return g

    def _render(self, a: int, b: int) -> str:
        src = self.src
        out: list[str] = []
        p = a
        while p < b:
            edit = None
            for e in self._by_start.get(p, ()):
                if e.b <= b and id(e) not in self._active and e.b > e.a:
                    edit = e
                    break
            for s in self.before.get(p, ()):
                out.append(s)
            if edit is not None:
                self._active.add(id(edit))
                try:
                    out.append(edit.fn(self._render))
                finally:
                    self._active.discard(id(edit))
                q = edit.b
                # zero-width edits at the end are not supported; keep trivia
                # between q-1 and q.
                for s in self.after.get(q - 1, ()):
                    out.append(s)
                if q < b:
                    out.append(self._gap(q - 1))
                p = q
                continue
            out.append(src.t(p))
            for s in self.after.get(p, ()):
                out.append(s)
            if p + 1 < b:
                out.append(self._gap(p))
            p += 1
        return "".join(out)
