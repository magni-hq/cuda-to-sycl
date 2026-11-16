"""llama.cpp ggml-cuda feasibility study driver.

    python bench/ggml/ggml.py prepare  --llama ../llamacpp-src/llama.cpp
    python bench/ggml/ggml.py coverage --llama ../llamacpp-src/llama.cpp
    modal run bench/ggml/ggml_modal.py              # front-end compile check + kernel bench
    python bench/ggml/ggml.py report

`prepare` builds the micro-harness: for each kernel it copies the ggml-cuda
kernel (and launcher) and the matching ggml-sycl kernel verbatim from the
llama.cpp checkout, prepends a small prelude of stand-ins (harness/*_prelude*)
and appends a host driver (harness/<kernel>.cu, harness/<kernel>_sycl.cpp).
The CUDA program is then translated with cu2sycl, giving three programs per
kernel: cuda (nvcc), cu2sycl (DPC++ on the translation), sycl (DPC++ on
ggml-sycl's own kernel).

`coverage` translates all of ggml/src/ggml-cuda, scans every __global__ kernel
(and the __device__ functions it reaches) for CUDA features cu2sycl does not
handle, and stages the translated tree for the DPC++ front-end compile check.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE / "_work"
HARNESS = HERE / "harness"
RESULTS = ROOT / "bench" / "results"
LLAMA_COMMIT = "c7518dbec59281c430ca5278ab4e60eadbc88b13"

CU = "ggml/src/ggml-cuda/"
SY = "ggml/src/ggml-sycl/"
CUDA_COMMON = [(CU + "common.cuh", [
    "ggml_cuda_get_physical_warp_size", "ggml_cuda_get_max_cpy_bytes", "ggml_cuda_shfl_xor",
    "warp_reduce_sum!half2", "warp_reduce_max!half2", "block_reduce_method", "block_reduce_policy;",
    "block_reduce_policy", "block_reduce",
    "ggml_cuda_memcpy_1", "ggml_cuda_pdl_sync", "ggml_cuda_pdl_lc", "init_fastdiv_values", "fastdiv", "fastmodulo",
    "get_alibi_slope"])]
SYCL_COMMON = [(SY + "common.hpp", [
    "warp_reduce_sum!half2", "warp_reduce_max", "calculate_offset", "get_pointer", "get_alibi_slope",
    "ggml_sycl_get_max_cpy_bytes", "ggml_sycl_memcpy_1", "ceil_div"])]

KERNELS = {
    "rms_norm": {
        "cuda": [(CU + "norm.cu", ["rms_norm_load4", "rms_norm_store4", "rms_norm_f32"])],
        "sycl": [(SY + "norm.cpp", ["rms_norm_f32", "rms_norm_f32_sycl"])],
        "out": "f32",
    },
    "softmax": {
        "cuda": [(CU + "softmax.cu", ["t2f32", "soft_max_params", "soft_max_f32", "launch_soft_max_kernels"])],
        "sycl": [(SY + "softmax.cpp", ["t2f32", "soft_max_params", "soft_max_f32", "launch_soft_max_kernels",
                                       "soft_max_f32_sycl"])],
        "out": "f32",
    },
    "rope": {
        "cuda": [(CU + "rope.cu", ["rope_corr_dims", "rope_yarn_ramp", "rope_yarn", "rope_norm", "rope_norm_cuda"])],
        "sycl": [(SY + "rope.cpp", ["rope_corr_dims", "rope_yarn_ramp", "rope_yarn", "rope_norm", "rope_norm_sycl"])],
        "out": "f32",
    },
    "dequant_q4_0": {
        "cuda": [(CU + "convert.cu", ["dequantize_block_q4_0", "dequantize_row_q4_0_cuda"])],
        "sycl": [(SY + "dequantize.hpp", ["dequantize_block_q4_0"]),
                 (SY + "convert.cpp", ["dequantize_row_q4_0_sycl"])],
        "out": "f32",
    },
    "quantize_q8_1": {
        "cuda": [(CU + "quantize.cu", ["quantize_q8_1"])],
        "sycl": [(SY + "quantize.hpp", ["quantize_q8_1_impl", "quantize_q8_1", "quantize_row_q8_1_sycl"])],
        "out": "q8_1",
    },
}


# ---------------------------------------------------------------------------
# verbatim extraction of top-level definitions


def _clean(text: str) -> str:
    """Blank out comments and string/char literals (same length, newlines kept)."""
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            j += 1
            for k in range(i + 1, min(j - 1, n)):
                if out[k] != "\n":
                    out[k] = " "
            i = j
            continue
        else:
            i += 1
            continue
        for k in range(i, j):
            if out[k] != "\n":
                out[k] = " "
        i = j
    return "".join(out)


def _depths(clean: str) -> list[int]:
    d, res = 0, []
    for c in clean:
        res.append(d)
        if c == "{":
            d += 1
        elif c == "}":
            d -= 1
    return res


def _match_brace(clean: str, i: int) -> int:
    d = 0
    for j in range(i, len(clean)):
        if clean[j] == "{":
            d += 1
        elif clean[j] == "}":
            d -= 1
            if d == 0:
                return j
    raise ValueError("unbalanced braces")


def definitions(text: str, name: str, exclude: str | None = None,
                declaration: bool = False) -> list[tuple[int, int]]:
    """Spans of the top-level definitions of `name` (functions, overloads,
    specializations, structs, enums), including template headers; with
    `declaration`, its forward declarations instead."""
    clean = _clean(text)
    depth = _depths(clean)
    spans = []
    for m in re.finditer(r"\b" + re.escape(name) + r"\b", clean):
        p = m.start()
        ls = clean.rfind("\n", 0, p) + 1
        if depth[p] != 0 or "(" in clean[ls:p] or "=" in clean[ls:p]:
            continue
        nxt = clean[m.end():].lstrip()[:2]
        if not nxt or nxt[0] not in ("(<{:;" if declaration else "(<{:") or nxt == "::":
            continue
        brace = semi = None
        for j in range(m.end(), len(clean)):
            if clean[j] in "{;" and depth[j] == 0:
                brace, semi = (j, None) if clean[j] == "{" else (None, j)
                break
        if declaration:
            if semi is None:
                continue
            brace = semi
        elif brace is None:
            continue
        if exclude and exclude in clean[ls:brace]:
            continue
        start = ls
        while start > 0:  # template headers / return type / attributes on previous lines
            ps = clean.rfind("\n", 0, start - 1) + 1
            prev = clean[ps:start - 1].strip()
            if not prev or prev.startswith("#") or prev[-1] in ";{}":
                break
            start = ps
        end = semi + 1 if declaration else _match_brace(clean, brace) + 1
        rest = clean[end:end + 8].lstrip()
        if rest.startswith(";"):
            end = clean.index(";", end) + 1
        spans.append((start, end))
    return spans


def extract(llama: Path, spec: list[tuple[str, list[str]]]) -> str:
    chunks = []
    for rel, names in spec:
        text = (llama / rel).read_text(encoding="utf-8")
        spans = []
        for nm in names:
            name, _, excl = nm.partition("!")
            decl = name.endswith(";")
            got = definitions(text, name.rstrip(";"), excl or None, declaration=decl)
            if not got:
                raise SystemExit(f"{rel}: definition of {name} not found")
            spans += got
        seen = set()
        for a, b in sorted(set(spans)):
            if any(a >= x and b <= y for x, y in seen):
                continue
            seen.add((a, b))
            line = text.count("\n", 0, a) + 1
            chunks.append(f"// ---- llama.cpp@{LLAMA_COMMIT[:10]} {rel}:{line}\n{text[a:b]}\n")
    return "\n".join(chunks)


# ---------------------------------------------------------------------------
# prepare: generate the three variants of each kernel


# __CUDA_ARCH__ level the backend is translated for (cu2sycl --cuda-arch).
# sm_72 is the highest NVIDIA arch for which ggml compiles no tensor-core code:
# VOLTA_MMA_AVAILABLE needs exactly 700, TURING_MMA_AVAILABLE / AMPERE_MMA_AVAILABLE /
# CP_ASYNC_AVAILABLE need >= 750 / 800.  It still gets the dp4a, fast-fp16 and
# 16-byte-copy paths, and the host predicates (turing_mma_available(cc), ...) agree
# because the runtime reports the same level as the compute capability.  Ampere
# (800) would add only __reduce_add_sync and __bfloat1622float2, both equivalent
# to the paths taken here, but would also turn on mma.sync / ldmatrix / cp.async PTX.
CUDA_ARCH = 720


def prepare(llama: Path) -> None:
    kdir = WORK / "kernels"
    kdir.mkdir(parents=True, exist_ok=True)
    for name, k in KERNELS.items():
        d = kdir / name
        (d / "cu2sycl").mkdir(parents=True, exist_ok=True)
        cuda = ((HARNESS / "cuda_prelude.cuh").read_text() + "\n" + extract(llama, CUDA_COMMON + k["cuda"]) +
                "\n// ---- harness driver\n" + (HARNESS / f"{name}.cu").read_text())
        sycl = ((HARNESS / "sycl_prelude.hpp").read_text() + "\n" + extract(llama, SYCL_COMMON + k["sycl"]) +
                "\n// ---- harness driver\n" + (HARNESS / f"{name}_sycl.cpp").read_text())
        (d / "cuda.cu").write_text(cuda, encoding="utf-8", newline="\n")
        (d / "sycl.cpp").write_text(sycl, encoding="utf-8", newline="\n")
        r = subprocess.run([sys.executable, "-m", "cu2sycl", str(d / "cuda.cu"), "-o", str(d / "cu2sycl"),
                            "--report", str(d / "cu2sycl" / "report.json"),
                            "--cuda-arch", str(CUDA_ARCH)],
                           cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                           capture_output=True, text=True)
        print(f"{name}: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'translated'}")
        for line in r.stderr.splitlines()[:-1]:
            print("   ", line)
        if name in ALT_EDITS:  # A/B experiment: hand-edited copy of the translation
            old, new = ALT_EDITS[name]
            text = (d / "cu2sycl" / "cuda.cpp").read_text(encoding="utf-8")
            if old not in text:
                raise SystemExit(f"{name}: A/B edit target not found")
            (d / "cu2sycl" / "alt.cpp").write_text(text.replace(old, new), encoding="utf-8", newline="\n")


# The kernels are translated for CUDA_ARCH (sm_72), so ggml's Ampere+ branches are
# not taken.  For quantize_q8_1 that means a 5-step shuffle tree instead of
# __reduce_add_sync (-> one sub-group reduce); the alt variant takes the Ampere
# branch to measure the cost.
ALT_EDITS = {
    "quantize_q8_1": (
        "#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CU2SYCL_CUDA_ARCH >= GGML_CUDA_CC_AMPERE",
        "#if 1  // A/B: Ampere+ branch (__reduce_add_sync -> sycl::reduce_over_group)"),
}


# ---------------------------------------------------------------------------
# coverage: translator diagnostics + static feature scan of every kernel

# device-code features cu2sycl does not translate (or translates only via the
# fp16 shim), most severe first; a kernel is attributed to every feature it
# (transitively) uses
DEVICE_FEATURES = [
    ("tensor-core MMA (mma.cuh / ldmatrix / wmma)",
     r"\bmma\s*::|\bldmatrix\b|\bwmma\b|\bmma\.sync\b|\bggml_cuda_mma\b|\bmma_\w+\(|\btile<"),
    ("inline PTX (asm)", r"\basm\s*(?:volatile\s*)?\("),
    ("cp.async / TMA", r"cp\.async|\bcp_async\w*|\bcuda::memcpy_async|\bcuTensorMap"),
    ("cooperative grid sync", r"\bthis_grid\b|\bgrid_group\b"),
    ("fp8 / fp4 types", r"__nv_fp8\w*|__nv_fp4\w*|__nv_cvt_\w*fp4\w*"),
    ("int8 SIMD intrinsics (dp4a, vsub4, ...)",
     r"\b__dp4a\b|\bggml_cuda_dp4a\b|\b__vsub4\b|\b__vcmp\w+4\b|\b__vabsdiff\w*4\b|\b__byte_perm\b|\b__vsubss4\b"),
    ("half/bf16 arithmetic (fp16 shim)",
     r"\b__h(?:add|sub|mul|fma|max|min|div)2?\b|\b__h2div\b|\bh2exp\b|\bhexp\b|\b__hneg2?\b|\b__habs2?\b"),
    ("half/bf16 storage & conversion (fp16 shim)",
     r"\b(?:__)?half2?\b|\b(?:__)?nv_bfloat162?\b|\bggml_half2?\b|\b__float2half\w*|\b__half2float\b"),
]
# type-dispatch helpers whose branches for other types (fp8, bf16, ...) are
# discarded by `if constexpr`; following them would attribute every type's
# features to every caller
GENERIC_HELPERS = {"ggml_cuda_cast"}

HOST_FEATURES = [
    ("cuBLAS / cuBLASLt", r"\bcublas\w*"),
    ("CUB / thrust / CCCL", r"\bcub::|<cub/|\bthrust::|<cuda/std|\bcuda::std::"),
    ("CUDA graphs", r"\bcudaGraph\w*|\bcudaStreamBeginCapture\b|\bcudaStreamEndCapture\b"),
    ("driver API / VMM (cuMem*)", r"\bcuMem\w+|\bcuDevice\w+|\bCUdevice\b|\bcuGetErrorString\b"),
    ("NCCL", r"\bnccl\w*"),
    ("cudaLaunchKernelEx / PDL", r"\bcudaLaunchKernelEx\b|\bcudaLaunchAttribute\w*"),
    ("cooperative launch", r"\bcudaLaunchCooperativeKernel\b"),
    ("peer access / P2P copies", r"\bcudaMemcpyPeer\w*|\bcudaDeviceCanAccessPeer\b|\bcudaDeviceEnablePeerAccess\b"),
]


def _functions(text: str) -> list[dict]:
    """__global__ / __device__ function definitions in a file: name, kind, body."""
    clean = _clean(text)
    depth = _depths(clean)
    out = []
    for m in re.finditer(r"\b__(global|device)__\b", clean):
        if depth[m.start()] != 0:
            continue
        # find the declarator: last identifier before the first '(' at paren depth 0
        j = m.end()
        par = clean.find("(", j)
        brace = clean.find("{", j)
        semi = clean.find(";", j)
        if par < 0 or brace < 0 or (0 <= semi < brace and semi < par):
            continue
        # skip __launch_bounds__(...) before the name
        head = clean[j:par]
        while head.rstrip().endswith("__launch_bounds__"):
            close = clean.find(")", par)
            par = clean.find("(", close + 1)
            head = clean[j:par]
        names = re.findall(r"[A-Za-z_]\w*", head)
        if not names:
            continue
        name = names[-1]
        # the body starts at the first '{' at depth 0 after the parameter list
        k = par
        pd = 0
        while k < len(clean):
            if clean[k] == "(":
                pd += 1
            elif clean[k] == ")":
                pd -= 1
            elif clean[k] in "{;" and pd == 0:
                break
            k += 1
        if k >= len(clean) or clean[k] == ";":
            continue
        try:
            end = _match_brace(clean, k) + 1
        except ValueError:  # braces split across #if branches
            end = len(clean)
        out.append({"name": name, "kind": m.group(1), "line": text.count("\n", 0, m.start()) + 1,
                    "body": clean[m.start():end]})
    return out


def scan(llama: Path) -> dict:
    src = llama / "ggml/src/ggml-cuda"
    files = sorted(p for p in src.rglob("*") if p.suffix in (".cu", ".cuh", ".h"))
    texts = {p: p.read_text(encoding="utf-8", errors="replace") for p in files}
    funcs = []
    for p, t in texts.items():
        for f in _functions(t):
            f["file"] = p.relative_to(src).as_posix()
            funcs.append(f)
    devs = defaultdict(list)
    for f in funcs:
        devs[f["name"]].append(f)
    ident = re.compile(r"[A-Za-z_]\w*")

    def reach(f):
        seen, stack, bodies = {f["name"]}, [f], []
        while stack:
            g = stack.pop()
            bodies.append(g["body"])
            for nm in set(ident.findall(g["body"])):
                if nm in devs and nm not in seen and nm not in GENERIC_HELPERS:
                    seen.add(nm)
                    stack.extend(devs[nm])
        return bodies

    kernels = {}
    for f in funcs:
        if f["kind"] != "global":
            continue
        key = f"{f['file']}::{f['name']}"
        if key in kernels:
            continue
        text = "\n".join(reach(f))
        feats = [n for n, rx in DEVICE_FEATURES if re.search(rx, text)]
        kernels[key] = {"file": f["file"], "name": f["name"], "line": f["line"], "features": feats}
    host = {}
    for p, t in texts.items():
        if p.name in ("hip.h", "musa.h"):  # other vendors' shims, not on the CUDA path
            continue
        c = _clean(t)
        feats = [n for n, rx in HOST_FEATURES if re.search(rx, c)]
        if feats:
            host[p.relative_to(src).as_posix()] = feats
    return {"files": [p.relative_to(src).as_posix() for p in files],
            "lines": sum(t.count("\n") for t in texts.values()),
            "template_instance_files": sum(1 for p in files if "template-instances" in p.parts),
            "kernels": kernels, "host": host}


def coverage(llama: Path, cuda_arch: int = CUDA_ARCH) -> None:
    out = WORK / "ggml-sycl-out"
    rep = WORK / "translate_report.json"
    WORK.mkdir(parents=True, exist_ok=True)
    # ggml-common.h holds the quant block structs and pulls in <cuda_fp16.h>
    # under GGML_COMMON_DECL_CUDA, so it is translated together with the backend
    r = subprocess.run([sys.executable, "-m", "cu2sycl", str(llama / "ggml/src/ggml-cuda"),
                        str(llama / "ggml/src/ggml-common.h"), "-o", str(out), "--report", str(rep), "-q",
                        "--cuda-arch", str(cuda_arch)],
                       cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, capture_output=True, text=True)
    tr = json.loads(rep.read_text())
    # CUDA library headers the translated tree still includes get empty stand-ins
    # so the front-end check reports the uses instead of stopping at the #include
    # (cuBLAS / cuBLASLt / CUB / <cuda/iterator> map to cu2sycl shims)
    for h in ("cuda_fp4.h", "nccl.h"):
        (WORK / "stubs" / h).parent.mkdir(parents=True, exist_ok=True)
        (WORK / "stubs" / h).write_text("// empty stand-in (cu2sycl ggml study)\n", encoding="utf-8")
    s = scan(llama)
    s["translate_seconds"] = tr["seconds"]
    s["translated_files"] = len(tr["files"])
    s["diagnostics"] = [{k: d[k] for k in ("level", "code", "line", "message")} |
                        {"file": Path(d["file"]).name} for d in tr["diagnostics"]]
    s["translate_rc"] = r.returncode
    (WORK / "coverage.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    ks = s["kernels"].values()
    print(f"{len(s['files'])} files, {s['lines']} lines, {len(ks)} kernels; translated in {tr['seconds']:.1f}s")
    c = Counter(f for k in ks for f in k["features"])
    for n, _ in DEVICE_FEATURES:
        print(f"  {c[n]:4d} kernels  {n}")
    clean = [k for k in ks if not k["features"]]
    print(f"  {len(clean):4d} kernels use none of these")
    print(Counter((d["level"], d["code"]) for d in s["diagnostics"]).most_common())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "coverage", "report"])
    ap.add_argument("--llama", default=os.environ.get("LLAMA_CPP", "../llamacpp-src/llama.cpp"),
                    help="llama.cpp checkout at LLAMA_COMMIT")
    ap.add_argument("--cuda-arch", type=int, default=CUDA_ARCH,
                    help=f"__CUDA_ARCH__ level for the translation (default {CUDA_ARCH}, see CUDA_ARCH)")
    ap.add_argument("--work", default=None,
                    help="output directory (default bench/ggml/_work); e.g. bench/ollama/_work for Ollama's llama.cpp pin")
    a = ap.parse_args()
    if a.work:
        global WORK
        WORK = Path(a.work).resolve()
    llama = Path(a.llama)
    if a.cmd == "prepare":
        prepare(llama)
    elif a.cmd == "coverage":
        coverage(llama, a.cuda_arch)
    else:
        from report import write_report
        write_report()


if __name__ == "__main__":
    main()
