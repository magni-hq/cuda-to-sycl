"""Compare harness outputs (out.bin) against the CUDA reference.

f32 outputs: max |a-b| relative to max |ref|, and the count of elements off by
more than 1e-5 of that scale.  q8_1 outputs (36-byte blocks: half d, half s,
int8 qs[32]): quant mismatches, max relative error of d, and of s (ggml-sycl
stores s as the sum of the float inputs, ggml-cuda as d * sum(qs), so s is
expected to differ slightly between those two)."""
from __future__ import annotations

import struct
import sys
from array import array


def _f32(b: bytes) -> array:
    a = array("f")
    a.frombytes(b)
    return a


def compare(ref: bytes, out: bytes, kind: str) -> dict:
    if len(ref) != len(out):
        return {"ok": False, "why": f"size {len(out)} != {len(ref)}"}
    if kind == "f32":
        r, o = _f32(ref), _f32(out)
        scale = max((abs(x) for x in r if x == x), default=1.0) or 1.0
        worst, bad, nan = 0.0, 0, 0
        for x, y in zip(r, o):
            if x != x or y != y:
                nan += (x != x) != (y != y)
                continue
            d = abs(x - y) / scale
            worst = max(worst, d)
            bad += d > 1e-5
        return {"ok": bad == 0 and nan == 0, "max_err": worst, "n_bad": bad, "nan_mismatch": nan, "n": len(r)}
    if kind == "q8_1":
        nb = len(ref) // 36
        qbad, dworst, sworst = 0, 0.0, 0.0
        for i in range(nb):
            rd, rs = struct.unpack_from("<ee", ref, 36 * i)
            od, os_ = struct.unpack_from("<ee", out, 36 * i)
            rq = ref[36 * i + 4:36 * i + 36]
            oq = out[36 * i + 4:36 * i + 36]
            qbad += sum(a != b for a, b in zip(rq, oq))
            dworst = max(dworst, abs(rd - od) / max(abs(rd), 1e-6))
            sworst = max(sworst, abs(rs - os_) / max(abs(rs), 1.0))
        return {"ok": qbad == 0 and dworst < 1e-3, "q_mismatch": qbad, "n_q": nb * 32,
                "d_max_rel": dworst, "s_max_rel": sworst}
    raise ValueError(kind)


if __name__ == "__main__":
    a, b, kind = sys.argv[1:4]
    print(compare(open(a, "rb").read(), open(b, "rb").read(), kind))
