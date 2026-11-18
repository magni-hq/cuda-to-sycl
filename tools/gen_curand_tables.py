"""Generate src/cu2sycl/runtime/cu2sycl/curand_tables.hpp (skip-ahead tables).

    python tools/gen_curand_tables.py [--check]

Deterministic, pure Python, runs in about a second.  --check also verifies the
tables against direct stepping of the generators.

XORWOW
  The 160-bit state v[0..4] evolves by a GF(2)-linear map A (the Weyl counter
  d is handled separately: d += 362437 per step).  Instead of NVIDIA's 160x160
  bit jump matrices (3200 bytes each) we store jump *polynomials*: with P the
  characteristic polynomial of A (degree 160, found by Berlekamp-Massey on an
  output bit stream; primitive, so it is also the minimal polynomial),
  A^n = q_n(A) where q_n = x^n mod P has degree < 160, i.e. 5 words.  The
  runtime applies q(A) v = sum_i q_i A^i v with 160 generator steps and XOR
  accumulation.  Tables: q for n = 2^k (k = 0..63, curand_init offset and
  skipahead) and n = 2^(67+k) (k = 0..63, subsequence / skipahead_sequence).
  128 x 5 words = 2.5 KB, versus 128 x 3.2 KB = 400 KB for matrices; the price
  is 160 cheap steps per set bit instead of one 160x160 bit mat-vec (similar
  cost: a mat-vec is 160 conditional 5-word XORs too).

MRG32k3a
  Each component is a 3x3 linear recurrence mod m1 / m2.  Tables hold
  A1^(2^k) mod m1 and A2^(2^k) mod m2 for k = 0..63 (skipahead), 76..139
  (skipahead_subsequence: 2^76 per subsequence, used by curand_init) and
  127..190 (skipahead_sequence: 2^127 per sequence).  192 x 18 words = 13.5 KB.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "src" / "cu2sycl" / "runtime" / "cu2sycl" / "curand_tables.hpp"
M32 = 0xFFFFFFFF

# --------------------------------------------------------------------------- XORWOW


def xorwow_step(v):
    """One step of the linear part (the 5-word state, d excluded)."""
    t = (v[0] ^ (v[0] >> 2)) & M32
    n4 = (v[4] ^ (v[4] << 4) ^ t ^ (t << 1)) & M32
    return [v[1], v[2], v[3], v[4], n4]


def berlekamp_massey(bits):
    """Minimal polynomial (int, bit i = coeff of x^i, monic) of a GF(2) sequence."""
    c, b = 1, 1
    L, m = 0, 1
    for n, s in enumerate(bits):
        d = s
        for i in range(1, L + 1):
            d ^= ((c >> i) & 1) & bits[n - i]
        if d == 0:
            m += 1
        elif 2 * L <= n:
            t = c
            c ^= b << m
            L, b, m = n + 1 - L, t, 1
        else:
            c ^= b << m
            m += 1
    # c is the connection polynomial C(x) = 1 + c1 x + ... + cL x^L; the
    # characteristic polynomial is its reciprocal x^L C(1/x)
    p = 0
    for i in range(L + 1):
        if (c >> i) & 1:
            p |= 1 << (L - i)
    return p, L


def gf2_mulmod(a, b, p, deg):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if (a >> deg) & 1:
            a ^= p
    return r


def xorwow_charpoly():
    v = [123456789, 362436069, 521288629, 88675123, 5783321]
    bits = []
    for _ in range(400):
        v = xorwow_step(v)
        bits.append(v[4] & 1)
    p, L = berlekamp_massey(bits)
    assert L == 160, L
    return p


def xpow2k(p, deg, k):
    """x^(2^k) mod p."""
    r = 2  # x
    for _ in range(k):
        r = gf2_mulmod(r, r, p, deg)
    return r


def apply_poly(q, v):
    acc = [0] * 5
    w = list(v)
    for i in range(160):
        if (q >> i) & 1:
            acc = [a ^ b for a, b in zip(acc, w)]
        w = xorwow_step(w)
    return acc


def poly_words(q):
    return [(q >> (32 * i)) & M32 for i in range(5)]


# --------------------------------------------------------------------------- MRG32k3a
M1, M2 = 4294967087, 4294944443
A1 = [[0, 1, 0], [0, 0, 1], [M1 - 810728, 1403580, 0]]
A2 = [[0, 1, 0], [0, 0, 1], [M2 - 1370589, 0, 527612]]


def matmul(a, b, m):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) % m for j in range(3)] for i in range(3)]


def matpow2k(a, k, m):
    for _ in range(k):
        a = matmul(a, a, m)
    return a


def mrg_step(s1, s2):
    p1 = (1403580 * s1[1] - 810728 * s1[0]) % M1
    p2 = (527612 * s2[2] - 1370589 * s2[0]) % M2
    return [s1[1], s1[2], p1], [s2[1], s2[2], p2]


def matvec(a, v, m):
    return [sum(a[i][k] * v[k] for k in range(3)) % m for i in range(3)]


# --------------------------------------------------------------------------- output


def fmt_rows(rows, per_line):
    out = []
    for r in rows:
        words = [f"0x{w:08x}u" for w in r]
        for i in range(0, len(words), per_line):
            out.append("    " + ", ".join(words[i:i + per_line]) + ",")
    return "\n".join(out)


def main():
    check = "--check" in sys.argv
    p = xorwow_charpoly()
    xo = [poly_words(xpow2k(p, 160, k)) for k in range(64)]
    xs = [poly_words(xpow2k(p, 160, 67 + k)) for k in range(64)]

    m1rows, m2rows = [], []
    a1, a2 = A1, A2
    pw1, pw2 = {}, {}
    for k in range(191):
        pw1[k], pw2[k] = a1, a2
        a1, a2 = matmul(a1, a1, M1), matmul(a2, a2, M2)
    for base in (0, 76, 127):
        for k in range(64):
            m1rows.append([x for row in pw1[base + k] for x in row])
            m2rows.append([x for row in pw2[base + k] for x in row])

    if check:
        import random
        rnd = random.Random(1)
        v0 = [rnd.getrandbits(32) for _ in range(5)]
        for n in (1, 2, 3, 77, 160, 161, 1000, 4097, 12345):
            w = list(v0)
            for _ in range(n):
                w = xorwow_step(w)
            q = 1
            for k in range(64):
                if (n >> k) & 1:
                    q = gf2_mulmod(q, xpow2k(p, 160, k), p, 160)
            assert apply_poly(q, v0) == w, n
        # x^(2^67 * 3) via table == applying the 2^67 polynomial three times
        q67 = xpow2k(p, 160, 67)
        w = apply_poly(q67, apply_poly(q67, apply_poly(q67, v0)))
        q = gf2_mulmod(q67, xpow2k(p, 160, 68), p, 160)
        assert apply_poly(q, v0) == w
        s1, s2 = [12345, 23456, 34567], [45678, 56789, 67890]
        t1, t2 = list(s1), list(s2)
        for _ in range(1000):
            t1, t2 = mrg_step(t1, t2)
        r1, r2 = list(s1), list(s2)
        for k in range(10):
            if (1000 >> k) & 1:
                r1, r2 = matvec(pw1[k], r1, M1), matvec(pw2[k], r2, M2)
        assert (r1, r2) == (t1, t2)
        print("tables verified")

    text = f"""// cu2sycl/curand_tables.hpp - skip-ahead tables for cu2sycl/curand.hpp.
// GENERATED by tools/gen_curand_tables.py; do not edit.
//
// xorwow_jump[k] (k < 64): x^(2^k) mod P, k >= 64: x^(2^(67+(k-64))) mod P,
//   P = characteristic polynomial of the XORWOW state transition over GF(2)
//   (0x{p:041x}); 5 words, little-endian bit order.
// mrg_jump1 / mrg_jump2 [64*j + k]: A^(2^(b_j + k)) mod m (row-major 3x3) with
//   b = (0, 76, 127) for skipahead / skipahead_subsequence / skipahead_sequence.
#pragma once

namespace cu2sycl {{
namespace rand {{

inline constexpr unsigned int xorwow_jump[128][5] = {{
{fmt_rows(xo + xs, 5)}
}};

inline constexpr unsigned int mrg_jump1[192][9] = {{
{fmt_rows(m1rows, 9)}
}};

inline constexpr unsigned int mrg_jump2[192][9] = {{
{fmt_rows(m2rows, 9)}
}};

}}  // namespace rand
}}  // namespace cu2sycl
"""
    OUT.write_text(text, encoding="ascii", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
