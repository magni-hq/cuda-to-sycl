"""Summarise _work/{coverage,frontend,kernels}.json into bench/results/ggml.json
and print the markdown tables used in bench/ggml/README.md."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "_work"
OUT = HERE.parents[1] / "bench" / "results" / "ggml.json"

# first matching category wins; order = most specific first
ERROR_CATEGORIES = [
    ("cuBLAS / cuBLASLt", r"cublas|CUBLAS"),
    ("CUB / CCCL", r"\bcub\b|cub::|cuda::|thrust"),
    ("CUDA graphs", r"cudaGraph|cudaStreamCapture|StreamBeginCapture|cuda_graph"),
    ("driver API / VMM", r"\bCU[a-z_]*\b|cuMem|cuDevice|CUdevice|CUmem|cuGetErrorString"),
    ("NCCL", r"nccl"),
    ("tensor-core MMA / ldmatrix", r"\bmma\b|ldmatrix|\btile<|mma_|ggml_cuda_mma"),
    ("inline PTX", r"\basm\b|__asm__|constraint|inline assembly"),
    ("int8 SIMD intrinsics", r"__dp4a|__vsub|__vcmp|__byte_perm|__vabsdiff|__vsubss4|__vadd"),
    ("fp8 / fp4", r"fp8|fp4|e4m3|e2m1|ue8m0|__nv_cvt"),
    ("half / bf16 API gaps", r"half|bfloat|__h[a-z]+2?\b|__float2half|__half"),
    ("launch attributes / PDL / occupancy", r"cudaLaunch|LaunchAttribute|cudaOccupancy|cudaFuncAttributes|launch_params"),
    ("other CUDA runtime API", r"\bcuda[A-Z]\w*|CUDA_|cudaStream|cudaError"),
    ("warp/vote/intrinsic gaps", r"__shfl|__ballot|__activemask|__reduce|__syncwarp|__ldg|__funnelshift|__popc|__clz|__ffs"),
]


def classify(msg: str) -> str:
    for name, rx in ERROR_CATEGORIES:
        if re.search(rx, msg):
            return name
    return "other (translation/type errors)"


def summarize() -> dict:
    cov = json.loads((WORK / "coverage.json").read_text())
    res: dict = {"llama_commit": None, "files": len(cov["files"]), "lines": cov["lines"],
                 "template_instance_files": cov["template_instance_files"],
                 "translate_seconds": round(cov["translate_seconds"], 1)}
    from ggml import DEVICE_FEATURES, LLAMA_COMMIT
    res["llama_commit"] = LLAMA_COMMIT
    ks = list(cov["kernels"].values())
    res["kernels"] = len(ks)
    feat = Counter(f for k in ks for f in k["features"])
    res["kernel_features"] = {n: feat[n] for n, _ in DEVICE_FEATURES}
    hard = [n for n, _ in DEVICE_FEATURES if "shim" not in n]
    res["kernels_without_hard_blockers"] = sum(1 for k in ks if not set(k["features"]) & set(hard))
    res["kernels_hard_blocked"] = sorted(f"{k['file']}::{k['name']}" for k in ks if set(k["features"]) & set(hard))
    host = Counter(f for fs in cov["host"].values() for f in fs)
    res["host_feature_files"] = dict(host.most_common())
    res["translator_diagnostics"] = dict(Counter(f"{d['level']}:{d['code']}" for d in cov["diagnostics"]).most_common())

    fe_path = WORK / "frontend.json"
    if fe_path.exists():
        fe = json.loads(fe_path.read_text())
        ok = sorted(t for t, v in fe.items() if v["rc"] == 0)
        cat_tus = defaultdict(set)
        cat_errs = Counter()
        cat_sites = defaultdict(set)  # distinct file:line:col sites (shared headers count once)
        for t, v in fe.items():
            for e in v["errors"]:
                c = classify(e.split("error:", 1)[-1])
                cat_tus[c].add(t)
                cat_errs[c] += 1
                cat_sites[c].add(e.split(": error:")[0].replace("template-instances/../", ""))
        res["frontend"] = {
            "tus": len(fe), "pass": len(ok), "passing": ok,
            "template_instances": sum(1 for t in fe if t.startswith("ggml-cuda/template-instances/")),
            "template_instances_pass": sum(1 for t in ok if t.startswith("ggml-cuda/template-instances/")),
            "by_category": {c: {"tus": len(cat_tus[c]), "errors": cat_errs[c], "sites": len(cat_sites[c])}
                            for c, _ in sorted(cat_errs.items(), key=lambda x: -len(cat_tus[x[0]]))},
            "total_errors": sum(cat_errs.values()),
            "total_sites": len(set().union(*cat_sites.values())) if cat_sites else 0,
        }
        # errors that are not CUDA-feature gaps: the translator's own residue
        other = Counter()
        for t, v in fe.items():
            for e in v["errors"]:
                m = e.split("error:", 1)[-1].strip()
                if classify(m).startswith("other"):
                    other[re.sub(r"'[^']*'", "'…'", m)[:110]] += 1
        res["frontend"]["top_other_errors"] = other.most_common(15)
        undeclared, first = Counter(), Counter()
        for t, v in fe.items():
            for e in v["errors"]:
                m = re.search(r"use of undeclared identifier '([^']*)'|unknown type name '([^']*)'"
                              r"|no matching (?:function for call to|constructor for initialization of) '([^']*)'", e)
                if m:
                    undeclared[next(g for g in m.groups() if g)] += 1
            if v["errors"]:
                first[re.sub(r"^\S+: ", "", re.sub(r":\d+:\d+", "", v["errors"][0]))[:120]] += 1
        res["frontend"]["top_missing_names"] = undeclared.most_common(25)
        res["frontend"]["first_error"] = first.most_common(5)

    pr_path = WORK / "profile.json"
    if pr_path.exists():  # nsys cuda_gpu_kern_sum: average device time per launch
        prof = {}
        for key, txt in json.loads(pr_path.read_text()).items():
            for line in txt.splitlines():
                m = re.match(r"[\d.]+,\d+,(\d+),([\d.]+),([\d.]+)", line)
                if m and key != "nsys":
                    prof[key] = {"launches": int(m.group(1)), "avg_us": round(float(m.group(2)) / 1000, 2),
                                 "median_us": round(float(m.group(3)) / 1000, 2)}
        res["nsys_device_time"] = prof

    kn_path = WORK / "kernels.json"
    if kn_path.exists():
        kn = json.loads(kn_path.read_text())
        res["kernel_bench"] = kn
    return res


def write_report() -> None:
    res = summarize()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    slim = dict(res)
    if "kernel_bench" in slim:
        kb = json.loads(json.dumps(slim["kernel_bench"]))
        for row in kb["kernels"].values():
            for v in row.values():
                v.pop("build_log", None)
        slim["kernel_bench"] = kb
    OUT.write_text(json.dumps(slim, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    print(f"\n{res['files']} files / {res['lines']} lines / {res['kernels']} kernels\n")
    print("| Device feature | Kernels |\n|---|---:|")
    for n, c in res["kernel_features"].items():
        print(f"| {n} | {c} |")
    print(f"| none of the hard blockers | {res['kernels_without_hard_blockers']} |")
    print("\n| Host feature | Files |\n|---|---:|")
    for n, c in res["host_feature_files"].items():
        print(f"| {n} | {c} |")
    if "frontend" in res:
        fe = res["frontend"]
        print(f"\nfront end: {fe['pass']}/{fe['tus']} TUs pass "
              f"(template instances {fe['template_instances_pass']}/{fe['template_instances']}); "
              f"{fe['total_errors']} errors")
        print(f"distinct error sites: {fe['total_sites']}")
        print("\n| Error category | TUs affected | Distinct sites | Errors |\n|---|---:|---:|---:|")
        for c, v in fe["by_category"].items():
            print(f"| {c} | {v['tus']} | {v['sites']} | {v['errors']} |")
        print("\npassing:", ", ".join(fe["passing"]))
        print("\nmost frequent unresolved names:")
        for m, n in fe["top_missing_names"]:
            print(f"  {n:5d}  {m}")
        print("\nfirst error per TU:", fe["first_error"])
        print("\nother errors:")
        for m, n in fe["top_other_errors"]:
            print(f"  {n:5d}  {m}")
    if "kernel_bench" in res:
        kb = res["kernel_bench"]
        print(f"\nGPU: {kb['gpu']}, best of {kb['rounds']} runs x {kb['iters']} launches\n")
        print("| Kernel | CUDA µs | cu2sycl µs | ggml-sycl µs | cu2sycl/CUDA | ggml-sycl/CUDA | cu2sycl output | ggml-sycl output |")
        print("|---|---:|---:|---:|---:|---:|---|---|")
        for k, row in kb["kernels"].items():
            c = row.get("cuda", {}).get("best_us")

            def cell(v):
                return f"{row[v]['best_us']:.1f}" if row.get(v, {}).get("best_us") else "–"

            def ratio(v):
                b = row.get(v, {}).get("best_us")
                return f"{b / c:.2f}x" if b and c else "–"

            def chk(v):
                ch = row.get(v, {}).get("check")
                if not ch:
                    return "–"
                if "max_err" in ch:
                    return ("match" if ch["ok"] else "MISMATCH") + f" (max err {ch['max_err']:.1e})"
                return ("match" if ch["ok"] else "MISMATCH") + \
                    f" (q diff {ch['q_mismatch']}, s rel {ch['s_max_rel']:.1e})"
            print(f"| {k} | {cell('cuda')} | {cell('cu2sycl')} | {cell('sycl')} | {ratio('cu2sycl')} | "
                  f"{ratio('sycl')} | {chk('cu2sycl')} | {chk('sycl')} |")
            if "cu2sycl_alt" in row:
                print(f"| {k} (cu2sycl, Ampere branch) | | {cell('cu2sycl_alt')} | | {ratio('cu2sycl_alt')} | "
                      f"| {chk('cu2sycl_alt')} | |")


if __name__ == "__main__":
    write_report()
