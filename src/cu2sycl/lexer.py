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


_include_re = re.compile(r"([ \t]*)(include|include_next|import)([ \t]*)(<[^>\n]*>)")

# One dispatch pattern, its alternatives in the order the token classes are
# tried: newline, whitespace, comments, '#', raw string, string, character,
# number, identifier, punctuator (longest first).  The group that matched
# (lastgroup) names the class.
_master_re = re.compile(
    r"(?P<nl>\r?\n)"
    r"|(?P<ws>" + _ws_re.pattern + r")"
    r"|(?P<lc>//)"
    r"|(?P<bc>/\*)"
    r"|(?P<hash>\#)"
    r"|(?P<raw>(?:u8|u|U|L)?R\"(?P<delim>[^ ()\\\t\v\f\n]{0,16})\()"
    r"|(?P<str>" + _string_prefix_re.pattern + r")"
    r"|(?P<chr>" + _char_prefix_re.pattern + r")"
    r"|(?P<num>(?=[0-9]|\.[0-9])(?:" + _number_re.pattern + r"))"
    r"|(?P<id>" + _ident_re.pattern + r")"
    r"|(?P<punct>" + "|".join(re.escape(p) for p in _PUNCTS) + r")",
    re.X)


# Token lists by text, while a translation runs: its passes tokenize the same
# file text several times.  Least recently used texts are dropped beyond the
# budget (in characters); budget 0 disables the cache.  The lists are shared,
# so callers must not modify them.
_cache: dict[str, list[Token]] = {}
_views: dict[int, object] = {}     # id of a cached list -> data derived from it (see view())
_cache_chars = 0
_cache_budget = 0


def set_token_cache(budget: int) -> None:
    """Empty the token cache and let it hold texts totalling `budget` chars."""
    global _cache_chars, _cache_budget
    _cache.clear()
    _views.clear()
    _ids.clear()
    _cache_chars, _cache_budget = 0, budget


def view(toks: list[Token], make=None):
    """Data derived from a token list that tokenize() returned from its cache,
    kept as long as the list is: the stored value, or make() stored (when
    `make` is given and the list is cached)."""
    k = id(toks)
    if k in _views:
        return _views[k]
    if make is None:
        return None
    v = make()
    if _cache_budget and k in _ids:
        _views[k] = v
    return v


_ids: set[int] = set()


def tokenize(src: str) -> list[Token]:
    global _cache_chars
    if not _cache_budget:
        return _tokenize(src)
    toks = _cache.pop(src, None)
    if toks is None:
        toks = _tokenize(src)
        if len(src) > _cache_budget:
            return toks
        _cache_chars += len(src)
        while _cache_chars > _cache_budget:
            old = next(iter(_cache))
            gone = _cache.pop(old)
            _ids.discard(id(gone))
            _views.pop(id(gone), None)
            _cache_chars -= len(old)
        _ids.add(id(toks))
    _cache[src] = toks
    return toks


def _tokenize(src: str) -> list[Token]:
    toks: list[Token] = []
    append = toks.append
    match = _master_re.match
    i = 0
    n = len(src)
    at_line_start = True
    in_pp = False
    _IDENT, _WS, _PUNCT, _NUMBER, _NEWLINE = K.IDENT, K.WS, K.PUNCT, K.NUMBER, K.NEWLINE

    while i < n:
        m = match(src, i)
        g = m.lastgroup if m else None
        if g == "id":
            j = m.end()
            append(Token(_IDENT, src[i:j], i, j, in_pp))
            at_line_start = False
            i = j
            continue
        if g == "ws":
            j = m.end()
            append(Token(_WS, src[i:j], i, j, in_pp))
            i = j
            continue
        if g == "punct":
            if src[i] == "." and i + 1 < n and src[i + 1].isdigit():
                raise AssertionError        # a non-ASCII digit after '.' (as the number scan always did)
            j = m.end()
            append(Token(_PUNCT, src[i:j], i, j, in_pp))
            at_line_start = False
            i = j
            continue
        if g == "nl":
            # newline handling (ends directives)
            if in_pp:
                append(Token(K.PP_END, "", i, i, True))
                in_pp = False
            j = m.end()
            append(Token(_NEWLINE, src[i:j], i, j, in_pp))
            at_line_start = True
            i = j
            continue
        if g == "num":
            j = m.end()
            append(Token(_NUMBER, src[i:j], i, j, in_pp))
            at_line_start = False
            i = j
            continue
        if g == "lc":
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
            append(Token(K.COMMENT, src[i:k], i, k, in_pp))
            i = k
            continue
        if g == "bc":
            k = src.find("*/", i + 2)
            if k == -1:
                raise LexError(f"unterminated block comment at offset {i}")
            append(Token(K.COMMENT, src[i:k + 2], i, k + 2, in_pp))
            i = k + 2
            continue
        if g == "hash" and at_line_start and not in_pp:
            in_pp = True
            at_line_start = False
            append(Token(K.PP_BEGIN, "#", i, i + 1, True))
            i += 1
            # #include <...>: lex the header-name as a single STRING token
            m = _include_re.match(src, i)
            if m:
                for kind, part in ((_WS, m.group(1)), (_IDENT, m.group(2)), (_WS, m.group(3)),
                                   (K.STRING, m.group(4))):
                    if part:
                        append(Token(kind, part, i, i + len(part), True))
                        i += len(part)
            continue
        at_line_start = False
        if g == "raw":
            delim = ")" + m.group("delim") + '"'
            k = src.find(delim, m.end())
            if k == -1:
                raise LexError(f"unterminated raw string at offset {i}")
            j = k + len(delim)
            append(Token(K.STRING, src[i:j], i, j, in_pp))
            i = j
            continue
        if g == "str" or g == "chr":
            q = '"' if g == "str" else "'"
            j = _scan_quoted(src, m.end(), q, i)
            append(Token(K.STRING if g == "str" else K.CHAR, src[i:j], i, j, in_pp))
            i = j
            continue
        if g == "hash":
            append(Token(_PUNCT, "#", i, i + 1, in_pp))
            i += 1
            continue
        if src[i].isdigit():
            raise AssertionError            # a non-ASCII digit (as the number scan always did)
        # Unknown byte (e.g. stray unicode or '@'); keep it as punctuation.
        append(Token(_PUNCT, src[i], i, i + 1, in_pp))
        i += 1
    if in_pp:
        append(Token(K.PP_END, "", n, n, True))
    append(Token(K.EOF, "", n, n))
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
