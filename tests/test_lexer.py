"""Lossless lexer tests."""
from __future__ import annotations

from pathlib import Path

import pytest

from cu2sycl.lexer import K, LexError, tokenize, untokenize

ROOT = Path(__file__).resolve().parents[1]
CORPUS = sorted((ROOT / "bench" / "kernels").glob("*/*.cu")) + \
    sorted((ROOT / "tests" / "programs").glob("*.cu"))


def sig(src: str) -> list[str]:
    return [t.text for t in tokenize(src) if not t.trivia and t.kind not in (K.EOF, K.PP_END)]


def code(src: str) -> list[tuple[K, str]]:
    return [(t.kind, t.text) for t in tokenize(src) if not t.trivia and not t.in_pp and t.kind is not K.EOF]


@pytest.mark.parametrize("path", CORPUS, ids=[f"{p.parent.name}/{p.name}" for p in CORPUS])
def test_roundtrip_corpus(path):
    text = path.read_text(encoding="utf-8")
    toks = tokenize(text)
    assert untokenize(toks) == text
    # contiguous coverage: every byte belongs to exactly one token
    pos = 0
    for t in toks:
        assert t.start == pos, t
        assert text[t.start:t.end] == t.text
        pos = t.end
    assert pos == len(text)


def test_corpus_not_empty():
    assert len([p for p in CORPUS if "bench" in p.parts]) >= 10


@pytest.mark.parametrize("src", [
    "",
    "\n",
    "int x;\r\nint y;\r\n",
    "a /* multi\nline */ b // tail",
    "#define X 1 \\\n  + 2\nint y = X;\n",
    "x = 'a' + '\\'' + L'b' + u8'c';",
    's = "a\\"b" u8"x" L"y" U"z";',
    "f(1'000'000, 0x1'00, 0b1'0, 1.5e-3f, .5, 0x1p-2);",
    'r = R"(a "quoted" ) value)"; t = R"xy(a )" b)xy";',
    "int a@b;",  # unknown byte is preserved
    "\tint\x0bx;\f",
])
def test_roundtrip_snippets(src):
    assert untokenize(tokenize(src)) == src


def test_raw_string_single_token():
    src = 'auto s = R"delim(line1\n)" not end\n)delim"; int z;'
    toks = code(src)
    strings = [t for k, t in toks if k is K.STRING]
    assert strings == ['R"delim(line1\n)" not end\n)delim"']
    assert toks[-3:] == [(K.IDENT, "int"), (K.IDENT, "z"), (K.PUNCT, ";")]


def test_prefixed_raw_string():
    toks = code('auto s = u8R"(x)"; auto w = LR"--(y)--";')
    assert [t for k, t in toks if k is K.STRING] == ['u8R"(x)"', 'LR"--(y)--"']


def test_digit_separators_are_one_number():
    toks = code("int a = 1'000'000; long b = 0xFF'FFu; float c = 3.141'59f;")
    nums = [t for k, t in toks if k is K.NUMBER]
    assert nums == ["1'000'000", "0xFF'FFu", "3.141'59f"]
    assert not any(k is K.CHAR for k, _ in toks)


def test_number_suffixes():
    nums = [t for k, t in code("x = 1u + 2ull + 3.0f + 1e10 + 0x10UL + 1.f;") if k is K.NUMBER]
    assert nums == ["1u", "2ull", "3.0f", "1e10", "0x10UL", "1.f"]


def test_triple_chevrons_lex_as_shift_plus_angle():
    toks = code("k<<<g, b>>>(x);")
    texts = [t for _, t in toks]
    assert texts == ["k", "<<", "<", "g", ",", "b", ">>", ">", "(", "x", ")", ";"]
    full = tokenize("k<<<g, b>>>(x);")
    lt = [t for t in full if t.text in ("<<", "<")]
    assert lt[0].end == lt[1].start  # adjacent: the parser relies on this
    gt = [t for t in full if t.text in (">>", ">")]
    assert gt[0].end == gt[1].start


def test_shift_with_space_is_not_launch_adjacent():
    full = [t for t in tokenize("a << <b") if not t.trivia]
    assert full[1].text == "<<" and full[2].text == "<"
    assert full[1].end != full[2].start


def test_longest_punctuators():
    texts = [t for _, t in code("a<<=b; c>>=d; e<=>f; g->*h; i...; j::k; l->m;")]
    for p in ("<<=", ">>=", "<=>", "->*", "...", "::", "->"):
        assert p in texts


def test_preprocessor_directive_brackets():
    src = "#include <cuda_runtime.h>\n#define SQ(x) ((x)*(x))\nint y;\n"
    toks = tokenize(src)
    begins = [t for t in toks if t.kind is K.PP_BEGIN]
    ends = [t for t in toks if t.kind is K.PP_END]
    assert len(begins) == 2 and len(ends) == 2
    hdr = [t for t in toks if t.kind is K.STRING]
    assert hdr[0].text == "<cuda_runtime.h>" and hdr[0].in_pp
    # tokens after the directives are not in_pp
    assert [(k, t) for k, t in code(src)] == [(K.IDENT, "int"), (K.IDENT, "y"), (K.PUNCT, ";")]


def test_pp_continuation_lines_stay_in_directive():
    src = "#define M(a) \\\n  do { a; } \\\n  while (0)\nint after;\n"
    toks = tokenize(src)
    in_pp = [t.text for t in toks if t.in_pp and not t.trivia and t.kind not in (K.PP_BEGIN, K.PP_END)]
    assert "while" in in_pp and "do" in in_pp
    assert code(src) == [(K.IDENT, "int"), (K.IDENT, "after"), (K.PUNCT, ";")]
    assert sum(1 for t in toks if t.kind is K.PP_END) == 1


def test_pp_continuation_crlf():
    src = "#define M 1 \\\r\n  + 2\r\nint z;\r\n"
    assert untokenize(tokenize(src)) == src
    assert code(src) == [(K.IDENT, "int"), (K.IDENT, "z"), (K.PUNCT, ";")]


def test_hash_not_at_line_start_is_punct():
    toks = tokenize("#define S(x) #x\n")
    assert sum(1 for t in toks if t.kind is K.PP_BEGIN) == 1


def test_indented_directive():
    src = "  #  pragma unroll\nfor(;;);\n"
    toks = tokenize(src)
    assert any(t.kind is K.PP_BEGIN for t in toks)
    assert code(src)[0] == (K.IDENT, "for")


def test_line_comment_with_continuation():
    src = "// comment \\\ncontinued\nint q;\n"
    toks = tokenize(src)
    assert toks[0].kind is K.COMMENT and "continued" in toks[0].text
    assert code(src) == [(K.IDENT, "int"), (K.IDENT, "q"), (K.PUNCT, ";")]


def test_comment_markers_inside_strings():
    src = 'const char* s = "/* not a comment */ // nor this"; int k;'
    assert [k for k, _ in code(src)].count(K.STRING) == 1
    assert not any(t.kind is K.COMMENT for t in tokenize(src))


def test_char_literals():
    toks = code("c = '\\n'; d = '\\x41'; e = '\"';")
    assert [t for k, t in toks if k is K.CHAR] == ["'\\n'", "'\\x41'", "'\"'"]


def test_unterminated_block_comment_raises():
    with pytest.raises(LexError):
        tokenize("int a; /* never closed")


def test_unterminated_string_raises():
    with pytest.raises(LexError):
        tokenize('const char *s = "abc\nint x;')


def test_unterminated_raw_string_raises():
    with pytest.raises(LexError):
        tokenize('auto s = R"x(abc)";')


def test_eof_token_last():
    toks = tokenize("int a;")
    assert toks[-1].kind is K.EOF and toks[-1].start == toks[-1].end == 6
