"""A lossless C++/CUDA tokenizer.

Every byte of the input belongs to exactly one token (whitespace and comments
are kept as trivia tokens), so the original text can be reproduced exactly and
rewrites can be expressed as edits over source offsets.  Preprocessor
directives are tokenized too, but each directive line is bracketed by
``PP_BEGIN``/``PP_END`` markers so structural passes can skip them while the
API/type renaming passes can still look inside macro bodies.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
import re


class K(Enum):
    IDENT = auto()
    NUMBER = auto()
    STRING = auto()
    CHAR = auto()
    PUNCT = auto()
    WS = auto()          # spaces/tabs (no newline)
    NEWLINE = auto()
    COMMENT = auto()
    PP_BEGIN = auto()    # the '#' that starts a directive (text == '#')
    PP_END = auto()      # zero-width marker at the end of a directive
    EOF = auto()


TRIVIA = (K.WS, K.NEWLINE, K.COMMENT)


@dataclass(slots=True)
class Token:
    kind: K
    text: str
    start: int
    end: int
    in_pp: bool = False   # token is part of a preprocessor directive

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"Token({self.kind.name}, {self.text!r}, {self.start})"

    @property
    def trivia(self) -> bool:
        return self.kind in TRIVIA

    def is_(self, text: str) -> bool:
        return self.text == text and self.kind in (K.PUNCT, K.IDENT)


# Longest punctuators first.
_PUNCTS = sorted(
    """>>= <<= <=> ->* ... && || ++ -- << >> <= >= == != += -= *= /= %= &= |= ^= -> :: .*
    { } [ ] ( ) ; : , . ? ~ ! + - * / % ^ & | = < > #""".split(),
    key=len,
    reverse=True,
)

_ident_re = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_number_re = re.compile(
    r"""(?:0[xX][0-9a-fA-F']*(?:\.[0-9a-fA-F']*)?(?:[pP][+-]?[0-9]+)?
        |0[bB][01']+
        |(?:[0-9][0-9']*\.?[0-9']*|\.[0-9][0-9']*)(?:[eE][+-]?[0-9]+)?)
        [A-Za-z_0-9]*""",
    re.X,
)
_ws_re = re.compile(r"[ \t\f\v]+|\\\r?\n")
_raw_string_re = re.compile(r'(?:u8|u|U|L)?R"([^ ()\\\t\v\f\n]{0,16})\(')
_string_prefix_re = re.compile(r'(?:u8|u|U|L)?"')
_char_prefix_re = re.compile(r"(?:u8|u|U|L)?'")


class LexError(Exception):
    pass


def tokenize(src: str) -> list[Token]:
    toks: list[Token] = []
    i = 0
    n = len(src)
    at_line_start = True
    in_pp = False

    def add(kind: K, j: int) -> None:
        nonlocal i
        toks.append(Token(kind, src[i:j], i, j, in_pp))
        i = j

    while i < n:
        c = src[i]
        # newline handling (ends directives)
        if c == "\n" or (c == "\r" and i + 1 < n and src[i + 1] == "\n"):
            if in_pp:
                toks.append(Token(K.PP_END, "", i, i, True))
                in_pp = False
            add(K.NEWLINE, i + (2 if c == "\r" else 1))
            at_line_start = True
            continue
        m = _ws_re.match(src, i)
        if m:
            add(K.WS, m.end())
            continue
        if src.startswith("//", i):
            j = i
            # line comments may be continued with backslash-newline
            while True:
                k = src.find("\n", j)
                if k == -1:
                    k = n
                    break
                if src[k - 1] == "\\" or (src[k - 1] == "\r" and src[k - 2] == "\\"):
                    j = k + 1
                    continue
                if src[k - 1] == "\r":
                    k -= 1
                break
            add(K.COMMENT, k)
            continue
        if src.startswith("/*", i):
            k = src.find("*/", i + 2)
            if k == -1:
                raise LexError(f"unterminated block comment at offset {i}")
            add(K.COMMENT, k + 2)
            continue
        if c == "#" and at_line_start and not in_pp:
            in_pp = True
            at_line_start = False
            toks.append(Token(K.PP_BEGIN, "#", i, i + 1, True))
            i += 1
            # #include <...>: lex the header-name as a single STRING token
            m = re.compile(r"([ \t]*)(include|include_next|import)([ \t]*)(<[^>\n]*>)").match(src, i)
            if m:
                if m.group(1):
                    add(K.WS, i + len(m.group(1)))
                add(K.IDENT, i + len(m.group(2)))
                if m.group(3):
                    add(K.WS, i + len(m.group(3)))
                add(K.STRING, i + len(m.group(4)))
            continue
        at_line_start = False
        m = _raw_string_re.match(src, i)
        if m:
            delim = ")" + m.group(1) + '"'
            k = src.find(delim, m.end())
            if k == -1:
                raise LexError(f"unterminated raw string at offset {i}")
            add(K.STRING, k + len(delim))
            continue
        m = _string_prefix_re.match(src, i)
        if m:
            add(K.STRING, _scan_quoted(src, m.end(), '"', i))
            continue
        m = _char_prefix_re.match(src, i)
        if m and not (c.isdigit()):
            add(K.CHAR, _scan_quoted(src, m.end(), "'", i))
            continue
        if c.isdigit() or (c == "." and i + 1 < n and src[i + 1].isdigit()):
            m = _number_re.match(src, i)
            assert m
            add(K.NUMBER, m.end())
            continue
        m = _ident_re.match(src, i)
        if m:
            add(K.IDENT, m.end())
            continue
        for p in _PUNCTS:
            if src.startswith(p, i):
                add(K.PUNCT, i + len(p))
                break
        else:
            # Unknown byte (e.g. stray unicode or '@'); keep it as punctuation.
            add(K.PUNCT, i + 1)
    if in_pp:
        toks.append(Token(K.PP_END, "", n, n, True))
    toks.append(Token(K.EOF, "", n, n))
    return toks


def _scan_quoted(src: str, j: int, q: str, start: int) -> int:
    n = len(src)
    while j < n:
        c = src[j]
        if c == "\\":
            j += 2
            continue
        if c == q:
            return j + 1
        if c == "\n":
            break
        j += 1
    raise LexError(f"unterminated literal at offset {start}")


def untokenize(toks: list[Token]) -> str:
    return "".join(t.text for t in toks)
