"""Inline PTX in device code.

CUDA device code may contain GNU inline asm with PTX (mma.sync, ldmatrix,
cp.async, shfl, prmt, lop3, ...).  DPC++'s CUDA backend compiles device code
with clang's NVPTX target, which accepts the same PTX and operand constraints,
so the statements are kept verbatim.  But SYCL is single-source: the same
function is also compiled on the host (and possibly for other device targets),
where PTX does not assemble and NVPTX constraints such as "l" or "h" are
rejected.  Each asm statement in device code is therefore wrapped in
CU2SYCL_DEVICE_ASM(...) (cu2sycl/ptx.hpp), which keeps it only in the NVPTX
device pass.  Operand expressions inside the parentheses are still translated
by the normal device-token pass (they may use threadIdx, shared arrays, ...).
"""
from __future__ import annotations

from .source import Rewriter, SourceFile

ASM_KEYWORDS = frozenset({"asm", "__asm__", "__asm"})
ASM_QUALIFIERS = frozenset({"volatile", "__volatile__", "__volatile", "inline", "goto"})


def asm_paren(f: SourceFile, p: int) -> int | None:
    """Index of the '(' of the asm statement whose keyword is at p, or None
    when p does not start an asm statement (e.g. an identifier named 'asm' in a
    declaration, or a file-scope asm label)."""
    q = p + 1
    while f.t(q) in ASM_QUALIFIERS:
        q += 1
    if f.t(q) != "(":
        return None
    # a declaration's 'asm("label")' follows a declarator, not a statement start
    if f.t(p - 1) not in ("", ";", "{", "}", ")", ":", "else", "do") and not f.t(p - 1).startswith("#"):
        return None
    return q


def guard(rw: Rewriter, f: SourceFile, p: int, lparen: int) -> None:
    rw.insert_before(p, "CU2SYCL_DEVICE_ASM(")
    rparen = f.close_of(lparen)
    _operand_commas(rw, f, lparen, rparen)
    rw.insert_after(rparen, ")")


def _operand_commas(rw: Rewriter, f: SourceFile, lparen: int, rparen: int) -> None:
    """nvcc accepts operands with a missing comma, '"r"(a) "r"(b)' (FasterTransformer
    ships one); clang rejects it.  Insert the comma: in the operand sections, an
    operand's closing ')' directly followed by the next constraint string."""
    depth, in_operands = 0, False
    for i in range(lparen + 1, rparen):
        tok = f.t(i)
        if tok in ("(", "["):
            depth += 1
        elif tok in (")", "]"):
            depth -= 1
            if depth == 0 and in_operands and tok == ")" and f.t(i + 1).startswith('"'):
                rw.insert_after(i, ",")
        elif depth == 0 and tok in (":", "::"):
            in_operands = True
