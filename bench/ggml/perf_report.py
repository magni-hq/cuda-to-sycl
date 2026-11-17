"""Per-kernel GPU time breakdown from ggml_modal.py::perf runs.

    python bench/ggml/perf_report.py _work/perf_base.json [_work/perf_x.json ...] [--top 12]

Groups nsys kernel rows into ggml kernels.  CUDA rows carry the kernel's
demangled name; SYCL rows carry the (mangled or "typeinfo name for")
kernel-lambda type, whose enclosing launcher names the ggml kernel, e.g.
`_ZTSZL27mul_mat_vec_q_switch_fusion...` -> mul_mat_vec_q,
`quantize_row_q8_1_cuda(...)::[lambda]` -> quantize_q8_1.  Prints a markdown
table of ms per llama-bench run (nsys runs 1 warm-up + N timed repetitions).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
from collections import defaultdict
from pathlib import Path

# (regex on the raw nsys name, ggml kernel group); first match wins
GROUPS = [
    (r"mul_mat_q_stream_k_fixup|mmq_stream_k_fixup", "mul_mat_q fixup"),
    (r"mul_mat_q_few|mmq_few", "mul_mat_q_few"),
    (r"mul_mat_q\b|mul_mat_q<|\d+mul_mat_q[IE]|launch_mul_mat_q|mul_mat_q_case", "mul_mat_q"),
    (r"mul_mat_vec_q", "mul_mat_vec_q"),
    (r"mul_mat_vec_f|mul_mat_vec\b", "mul_mat_vec_f"),
    (r"mul_mat_f\b|mul_mat_f<|mul_mat_f_switch", "mul_mat_f"),
    (r"gemm_tc_kernel", "cuBLAS shim GEMM (tensor cores)"),
    (r"gemm_kernel|cublas|gemm|sm\d+_xmma|ampere_|cutlass", "cuBLAS GEMM"),
    (r"flash_attn_stream_k_fixup|flash_attn_combine|fattn_combine|combine_results", "flash_attn fixup/combine"),
    (r"flash_attn_ext_f16|fattn_mma", "flash_attn mma"),
    (r"fattn_tile|flash_attn_tile", "flash_attn tile"),
    (r"flash_attn_ext_vec|fattn_vec", "flash_attn vec"),
    (r"quantize_mmq_q8_1|quantize_mmq", "quantize_mmq_q8_1"),
    (r"quantize_q8_1|quantize_row_q8_1", "quantize_q8_1"),
    (r"dequantize|convert_unary|to_fp16|to_fp32|convert", "dequantize / convert"),
    (r"rms_norm", "rms_norm"),
    (r"rope", "rope"),
    (r"unary_gated|glu|swiglu|silu", "glu (silu)"),
    (r"bin_bcast|op_add|op_mul", "binary (add/mul)"),
    (r"set_rows", "set_rows"),
    (r"get_rows", "get_rows"),
    (r"soft_max", "soft_max"),
    (r"cpy|copy", "cpy"),
    (r"k_compute_batched_ptrs", "batched GEMM pointers"),
    (r"tc_probe", "shim probe"),
]


def group_of(name: str) -> str:
    for rx, g in GROUPS:
        if re.search(rx, name):
            return g
    return "other: " + name[:60]


def kern_rows(text: str) -> list[dict]:
    i = text.find("Time (%)")
    return list(csv.DictReader(io.StringIO(text[i:]))) if i >= 0 else []


def breakdown(run: dict, key: str, reps: int) -> tuple[dict, float]:
    rows = kern_rows(run.get(key, {}).get("csv", ""))
    out: dict[str, float] = defaultdict(float)
    for r in rows:
        out[group_of(r["Name"])] += float(r["Total Time (ns)"]) / 1e6 / reps
    return out, sum(out.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--reps", type=int, default=4, help="runs captured by nsys (warm-up + -r)")
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    cols, tables = [], {}
    for f in a.files:
        d = json.loads(Path(f).read_text())
        for v, r in d["variants"].items():
            if r.get("missing"):
                continue
            tag = f"{v} ({Path(f).stem})" if len(a.files) > 1 else v
            cols.append(tag)
            tables[tag] = {k: breakdown(r, f"nsys_{k}", a.reps) for k in ("pp512", "tg128")}
            rows = r.get("llama_bench")
            lb = {(x.get("n_prompt"), x.get("n_gen")): x.get("avg_ts")
                  for x in (rows if isinstance(rows, list) else []) if isinstance(x, dict)}
            tables[tag]["ts"] = lb
    for k in ("pp512", "tg128"):
        groups = defaultdict(float)
        for c in cols:
            for g, ms in tables[c][k][0].items():
                groups[g] = max(groups[g], ms)
        order = sorted(groups, key=lambda g: -groups[g])[:a.top]
        print(f"\n### {k}: GPU ms per llama-bench run\n")
        print("| kernel | " + " | ".join(cols) + " |")
        print("|---|" + "---:|" * len(cols))
        for g in order:
            print(f"| {g} | " + " | ".join(f"{tables[c][k][0].get(g, 0):.2f}" for c in cols) + " |")
        print("| **total** | " + " | ".join(f"**{tables[c][k][1]:.2f}**" for c in cols) + " |")
        ts_key = (512, 0) if k == "pp512" else (0, 128)
        print("| llama-bench t/s | " + " | ".join(
            f"{tables[c]['ts'].get(ts_key) or 0:,.0f}" for c in cols) + " |")


if __name__ == "__main__":
    main()
