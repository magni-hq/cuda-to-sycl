"""Score the broad raw-agent baseline (PREREG Amendment 5) from broad_modal.py's results.

    python bench/agentport/broad_score.py            # -> bench/results/agentport_broad.{json,md}

Strict match = the wild sweep's rule (wild.output_match over the stable CUDA lines,
exit code equal, no failure text), with D4 inside wild._line_eq. Programs without a
clean CUDA run are scored on builds only. Agent usage (wall time, tokens, tool calls,
compiler calls) comes from the subagent transcripts listed in _work/broad/agent_ids.json.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "bench" / "wild"))
sys.path.insert(0, str(ROOT / "bench" / "hecbench"))
import hec  # noqa: E402
import wild  # noqa: E402

WORK = HERE / "_work" / "broad"
SCORE = WORK / "score"
TRANSCRIPTS = Path.home() / ".claude/projects/C--Users-ahame-Documents-Projects-cuda-to-sycl--claude-worktrees-agent-port-bench-608f88/fdb249b1-2ce0-413c-a29f-dae4221453cf/subagents"
OUT = ROOT / "bench" / "results" / "agentport_broad"
SYCL_VARIANTS = ["cu2sycl", "syclomatic", "agent"]
# PREREG Amendment 5 D3 footnote: inputs that may carry a SYCL hint
HINTS = {"hybridsort": "upstream tmp/ of SYCLomatic output was staged (only listed, not read; scored, flagged)",
         "msm": "CUDA header msm.h has its own SYCL branch upstream",
         "rmsnorm-quant": "CUDA header fp8_e4m3.h has its own SYCL branch upstream",
         "sobel": "used the SYCL_LANGUAGE_VERSION branch of the shared include/SDKBitMap.h",
         "urng": "used the SYCL_LANGUAGE_VERSION branch of the shared include/SDKBitMap.h"}
# Manual rule read (prompt: "only SYCL 2020 and standard C++17"), done on the sources before scoring.
# Tier "device": NVIDIA-specific device code that is live on the CUDA backend (NVVM builtins / inline PTX).
# Tier "ext": oneAPI extensions (bfloat16, queue priority, peer access, experimental device queries/printf).
RULE = {**{n: ("device", why) for n, why in {
            "clock": "__nvvm_read_ptx_sreg_clock", "gsplat3d": "__nvvm_*_rn_f / rcp.approx builtins",
            "atomicIntrinsics": "__nvvm_atom_inc/dec (guarded, with a portable fallback)"}.items()},
        **{n: ("ext", why) for n, why in {
            "addBiasResidualLayerNorm": "ext::oneapi::bfloat16", "attention-paged": "ext::oneapi::bfloat16",
            "attentionMergeState": "ext::oneapi::bfloat16", "blas-dot": "ext::oneapi::bfloat16",
            "conversion": "ext::oneapi::bfloat16", "fma": "ext::oneapi::bfloat16",
            "hadamard": "ext::oneapi::bfloat16", "mxfp4": "ext::oneapi::bfloat16",
            "quantVLLM": "ext::oneapi::bfloat16", "softmax-fused": "ext::oneapi::bfloat16",
            "streamPriority": "ext::oneapi queue priority", "p2p": "ext_oneapi peer access",
            "putget": "ext_oneapi peer access", "graphB+": "experimental printf, intel device info",
            "blas-fp8gemm": "experimental architecture query", "cc": "experimental architecture query",
            "minibude": "[[intel::kernel_args_restrict]]", "blas-fp4gemm": "backend::ext_oneapi_cuda check"}.items()}}


def usage(agent_id: str) -> dict:
    p = TRANSCRIPTS / f"agent-{agent_id}.jsonl"
    if not p.exists():
        return {}
    from datetime import datetime
    L = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    ts = [datetime.fromisoformat(l["timestamp"].replace("Z", "+00:00")) for l in L if l.get("timestamp")]
    asst = [l for l in L if l.get("type") == "assistant" and "usage" in l.get("message", {})]
    u = asst[-1]["message"]["usage"] if asst else {}
    tokens = sum(u.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
                                        "output_tokens"))
    calls, compiles = 0, []
    for l in L:
        for c in l.get("message", {}).get("content", []) if isinstance(l.get("message", {}).get("content"), list) else []:
            if not isinstance(c, dict):
                continue
            if c.get("type") == "tool_use":
                calls += 1
                if "modal_compile.sh" in json.dumps(c.get("input", {})):
                    compiles.append(c["id"])
    ok = None
    for l in L:
        for c in l.get("message", {}).get("content", []) if isinstance(l.get("message", {}).get("content"), list) else []:
            if isinstance(c, dict) and c.get("type") == "tool_result" and c.get("tool_use_id") in compiles:
                m = re.findall(r"COMPILE_EXIT=(-?\d+)", json.dumps(c.get("content")))
                if m:
                    ok = m[-1] == "0"
    return {"wall_s": round((max(ts) - min(ts)).total_seconds(), 1) if ts else None, "tokens": tokens,
            "tool_calls": calls, "compiles": len(compiles), "last_compile_ok": ok}


def score() -> tuple[list[dict], dict]:
    sys.argv = sys.argv[:1]
    import broad_modal  # noqa: E402  (program list incl. D1/D3; importing it does not start Modal)
    progs = broad_modal.programs()
    tr = json.loads((SCORE / "translate.json").read_text())
    builds = json.loads((SCORE / "builds.json").read_text())
    runs = json.loads((SCORE / "runs.json").read_text()) if (SCORE / "runs.json").exists() else {}
    meta = json.loads((SCORE / "meta.json").read_text())
    ids = json.loads((WORK / "agent_ids.json").read_text())
    order = [p["name"] for p in json.loads((HERE / "broad_programs.json").read_text())["programs"]]
    id_of = {order[int(k) - 1]: v for k, v in ids.items()}
    rows = []
    for b in progs:
        n = b["name"]
        row = {"name": n, "group": b["group"], "args": b["args"], "deps": b["deps"]}
        row["cuda_built"] = builds.get(f"{n}-cuda", {}).get("rc") == 0
        cr = runs.get(n, {}).get("cuda", [])
        row["cuda_ok"] = wild.cuda_ok(cr)
        if cr and not row["cuda_ok"]:
            row["cuda_out_tail"] = cr[0]["out"][-600:]
        ref = wild.stable_lines([r["out"] for r in cr]) if row["cuda_ok"] else []
        row["ref_lines"] = len(ref)
        if row["cuda_ok"]:
            row["cuda_wall"] = round(cr[0]["wall"], 3)
        for v in SYCL_VARIANTS:
            x = {}
            if v == "cu2sycl":
                t = tr.get(n, {})
                x["translated"] = t.get("rc") == 0
                x["translate_s"] = t.get("wall")
            lb = builds.get(f"{n}-{v}", {})
            x["built"] = lb.get("rc") == 0
            if not x["built"]:
                x["build_log"] = lb.get("log", "")[-3000:]
            rr = runs.get(n, {}).get(v, [])
            if rr and row["cuda_ok"]:
                r0 = rr[0]
                rc_ok = r0["rc"] == cr[0]["rc"] and not r0["timed_out"]
                fail_text = bool(hec.FAIL_RE.search(r0["out"]))
                m, first = wild.output_match(ref, r0["out"])
                x["match"] = rc_ok and not fail_text and m
                x["mismatch"] = "" if x["match"] else (
                    "timeout" if r0["timed_out"] else f"exit code {r0['rc']} (CUDA {cr[0]['rc']})" if not rc_ok
                    else "failure text in output" if fail_text else f"wrong or missing line: {first}")
                hrow = {"cuda": {"built": True, "output": cr[0]["out"], "rc": [cr[0]["rc"]]},
                        v: {"built": True, "output": r0["out"], "rc": [r0["rc"]], "timed_out": r0["timed_out"]}}
                x["hec_verdict"] = hec.verdict(hrow, v)
                tm = hec.ratio(hec.parse_metrics(cr[0]["out"]), hec.parse_metrics(r0["out"]))
                x["speed"] = tm if tm else (cr[0]["wall"] / r0["wall"] if r0["wall"] > 0.05 else None)
                x["speed_from"] = "timers" if tm else "wall"
                x["wall"] = round(r0["wall"], 3)
                if not x["match"]:
                    x["out_tail"] = r0["out"][-1200:]
            elif row["cuda_ok"] and x["built"]:
                x["match"], x["mismatch"] = False, "not run"
            row[v] = x
        if n in id_of:
            row["agent"]["usage"] = usage(id_of[n])
        if n in HINTS:
            row["hint"] = HINTS[n]
        if n in RULE:
            row["agent"]["rule"] = {"tier": RULE[n][0], "why": RULE[n][1]}
        rows.append(row)
    return rows, meta


def _gm(xs: list[float]) -> float | None:
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def _f(x, fmt="{:.3f}x") -> str:
    return "–" if x is None else fmt.format(x)


# cu2sycl refuses a program whose sources include a CUDA library it has no mapping for ([UNSUPPORTED-LIB],
# exit 1).  The scoring run passes -q, so the reasons below come from re-running cu2sycl 70d015a without -q
# on the staged CUDA sources of every program that failed to translate.
LIB_REFUSAL = {
    "Thrust": "coordinates f16sp kurtosis logic-rewrite minmax mtf nonzero nosync radixsort2 remap rotary "
              "rowwiseMoments scan3 scatterThrust segment-reduce sort sortKV ssim su3 tsne wordcount",
    "cuSPARSE": "sddmm-batch spd2s spgeam spgemm spmm spmv spnnz sps2d spsm spsort",
    "cuRAND": "dropout ising mrg32k3a", "cuSOLVER": "determinant vdi", "WMMA": "trimul wmma",
    "cuDNN": "convolution3D", "cuFFT": "slit", "libcu++ cuda::barrier": "awbarrier",
    "cub::DeviceSegmentedReduce": "segment-reduce2",
}
REFUSED = {n: k for k, v in LIB_REFUSAL.items() for n in v.split()}


def aggregate(rows: list[dict]) -> dict:
    out = {}
    for g in ("all", "tuned", "wild"):
        R = [r for r in rows if g == "all" or r["group"] == g]
        S = [r for r in R if r["cuda_ok"]]
        a = {"programs": len(R), "cuda_built": sum(r["cuda_built"] for r in R), "scored": len(S),
             "builds_only": len(R) - len(S)}
        for v in SYCL_VARIANTS:
            P = [r for r in S if r[v].get("match")]
            a[v] = {"built": sum(r[v]["built"] for r in R), "built_scored": sum(r[v]["built"] for r in S),
                    "pass": len(P), "pass_rate": len(P) / len(S) if S else None,
                    "hec_verdict_pass": sum(bool(r[v].get("hec_verdict")) for r in S),
                    "speed_geomean": _gm([r[v].get("speed") for r in P]),
                    "speed_median": statistics.median([r[v]["speed"] for r in P if r[v].get("speed")])
                    if any(r[v].get("speed") for r in P) else None}
        a["agent"]["pass_rule_clean"] = sum(1 for r in S if r["agent"].get("match") and "rule" not in r["agent"])
        a["agent"]["pass_rule_device_clean"] = sum(1 for r in S if r["agent"].get("match")
                                                   and r["agent"].get("rule", {}).get("tier") != "device")
        both = [r for r in S if r["agent"].get("match") and r["cu2sycl"].get("match")]
        a["agent_vs_cu2sycl"] = {
            "both": len(both),
            "agent_only": sum(1 for r in S if r["agent"].get("match") and not r["cu2sycl"].get("match")),
            "cu2sycl_only": sum(1 for r in S if r["cu2sycl"].get("match") and not r["agent"].get("match")),
            "neither": sum(1 for r in S if not r["agent"].get("match") and not r["cu2sycl"].get("match")),
            "agent_speed_common": _gm([r["agent"].get("speed") for r in both]),
            "cu2sycl_speed_common": _gm([r["cu2sycl"].get("speed") for r in both])}
        F = [r for r in S if not r["cu2sycl"].get("match")]
        a["cu2sycl_fail"] = {
            "translate": sum(1 for r in F if not r["cu2sycl"].get("translated")),
            "translate_lib_refusal": sum(1 for r in F if not r["cu2sycl"].get("translated") and r["name"] in REFUSED),
            "build": sum(1 for r in F if r["cu2sycl"].get("translated") and not r["cu2sycl"]["built"]),
            "run": sum(1 for r in F if r["cu2sycl"]["built"])}
        a["agent_pass_where_cu2sycl_refused"] = sum(1 for r in S if r["name"] in REFUSED and r["agent"].get("match"))
        U = [r["agent"]["usage"] for r in R if r["agent"].get("usage")]
        if U:
            a["agent_usage"] = {k: {"median": statistics.median([u[k] for u in U if u.get(k) is not None]),
                                    "total": sum(u[k] for u in U if u.get(k) is not None)}
                                for k in ("wall_s", "tokens", "tool_calls", "compiles")}
            a["agent_usage"]["ports"] = len(U)
            a["agent_usage"]["last_compile_ok"] = sum(1 for u in U if u.get("last_compile_ok"))
        out[g] = a
    return out


def report(rows: list[dict], agg: dict, meta: dict) -> str:
    L = ["# Broad raw-agent baseline (PREREG Amendment 5)", "",
         f"458 HeCBench programs (183 tuned-suite + 275 wild), each ported once by a raw agent "
         f"(no cu2sycl, no MCP) and scored on one NVIDIA L4 together with the CUDA original, cu2sycl at "
         f"`{meta['translator_commit'][:7]}` (main) and SYCLomatic c2s. HeCBench `{meta['hecbench_commit'][:10]}`; "
         f"run timeout {meta['run_timeout_s']} s; GPU hosts: {'; '.join(meta.get('hosts', [])) or '?'}.", "",
         "**PASS** = the strict wild-sweep match: every stable CUDA result line appears in order with equal "
         "numbers (relative 1e-3), the exit code matches and there is no failure text. Programs without a clean "
         "CUDA run (missing inputs, CUDA failing or timing out) are scored on builds only. **Speed** = CUDA time / "
         "variant time from the program's own timers, else wall time; geometric mean over passing programs.", "",
         "Deviations D1–D4 (recorded before scoring, PREREG) apply to every variant: recovered run arguments, "
         "libomp in the image, the same sibling directories next to every variant with `tmp/` and `*.dp.*` "
         "removed, and `__FILE__` names compared by stem.", ""]
    for g, title in (("all", "All 458"), ("tuned", "Tuned suite"), ("wild", "Wild")):
        a = agg[g]
        L += [f"## {title}", "",
              f"{a['programs']} programs, {a['scored']} with a clean CUDA run (scored), {a['builds_only']} builds only.", "",
              "| variant | builds (all) | PASS (scored) | pass rate | speed vs CUDA (geomean / median) | hec verdict |",
              "|---|---|---|---|---|---|"]
        L.append(f"| CUDA | {a['cuda_built']}/{a['programs']} | {a['scored']}/{a['scored']} | – | 1.000x | – |")
        for v, name in (("cu2sycl", "cu2sycl"), ("syclomatic", "SYCLomatic"), ("agent", "raw agent")):
            x = a[v]
            L.append(f"| {name} | {x['built']}/{a['programs']} | {x['pass']}/{a['scored']} | "
                     f"{_f(x['pass_rate'], '{:.1%}')} | {_f(x['speed_geomean'])} / {_f(x['speed_median'])} | "
                     f"{x['hec_verdict_pass']}/{a['scored']} |")
        x = a["agent"]
        nf, nd = x['pass'] - x['pass_rule_clean'], x['pass'] - x['pass_rule_device_clean']
        L += ["", f"Rule read: agent passes using features outside plain SYCL 2020: {nf} "
                  f"({nd} NVIDIA-specific device code, {nf - nd} oneAPI extensions); "
                  f"agent PASS counting only rule-clean ports: {x['pass_rule_clean']}/{a['scored']}."]
        h = a["agent_vs_cu2sycl"]
        L += ["", f"Agent vs cu2sycl on the scored programs: both pass {h['both']}, only the agent {h['agent_only']}, "
                  f"only cu2sycl {h['cu2sycl_only']}, neither {h['neither']}. On the {h['both']} programs both pass: "
                  f"agent {_f(h['agent_speed_common'])}, cu2sycl {_f(h['cu2sycl_speed_common'])} vs CUDA.", ""]
        f = a["cu2sycl_fail"]
        L += [f"cu2sycl's {sum(f.values()) - f['translate_lib_refusal']} scored non-passes: {f['translate']} refused at "
              f"translation ({f['translate_lib_refusal']} for an unmapped CUDA library), {f['build']} fail to build, "
              f"{f['run']} build but fail the match. The agent passes {a['agent_pass_where_cu2sycl_refused']} of the "
              f"library-refused programs.", ""]
        if "agent_usage" in a:
            u = a["agent_usage"]
            L += [f"Agent cost per port ({u['ports']} ports): wall time median {u['wall_s']['median'] / 60:.1f} min "
                  f"(total {u['wall_s']['total'] / 3600:.1f} h), tokens median {u['tokens']['median']:,.0f} "
                  f"(total {u['tokens']['total']:,.0f}), tool calls median {u['tool_calls']['median']:.0f}, "
                  f"compiler calls median {u['compiles']['median']:.0f} (CPU compile only; last compile succeeded "
                  f"in {u['last_compile_ok']}/{u['ports']}).", ""]
    L += ["## cu2sycl library refusals", "",
          "cu2sycl stops with `[UNSUPPORTED-LIB]` when a program includes a CUDA library it has no SYCL mapping for "
          "(read from a re-run without `-q`; the scoring run is quiet): "
          + "; ".join(f"{k} {len(v.split())}" for k, v in LIB_REFUSAL.items()) + ".", ""]
    L += ["## Per program", "",
          "`P` pass, `F` fails the match (reason in the JSON), `B` builds but CUDA has no clean run, `x` does "
          "not build. Speed in parentheses.", "",
          "| program | group | CUDA | cu2sycl | SYCLomatic | agent |", "|---|---|---|---|---|---|"]

    def cell(r, v):
        x = r[v]
        if not x["built"]:
            return "x"
        if not r["cuda_ok"]:
            return "B"
        return ("P" if x.get("match") else "F") + (f" ({x['speed']:.2f})" if x.get("match") and x.get("speed") else "")

    for r in rows:
        cu = "ok" if r["cuda_ok"] else ("built" if r["cuda_built"] else "x")
        L.append(f"| {r['name']}{' †' if r.get('hint') else ''}{' ‡' if 'rule' in r['agent'] else ''} | {r['group']} | {cu} | {cell(r, 'cu2sycl')} | "
                 f"{cell(r, 'syclomatic')} | {cell(r, 'agent')} |")
    L += ["", "† Possible hints in the input (PREREG D3): " +
          "; ".join(f"{n}: {t}" for n, t in HINTS.items()) + ".", "",
          "‡ Agent port uses features outside plain SYCL 2020 (manual rule read): " +
          "; ".join(f"{n}: {w} ({t})" for n, (t, w) in sorted(RULE.items())) + ".", ""]
    return "\n".join(L)


def main() -> None:
    rows, meta = score()
    agg = aggregate(rows)
    OUT.with_suffix(".json").write_text(json.dumps({"meta": meta, "aggregates": agg, "programs": rows}, indent=1)
                                        + "\n", encoding="utf-8", newline="\n")
    OUT.with_suffix(".md").write_text(report(rows, agg, meta), encoding="utf-8", newline="\n")
    for g in ("all", "tuned", "wild"):
        a = agg[g]
        print(g, a["scored"], {v: (a[v]["pass"], _f(a[v]["speed_geomean"])) for v in SYCL_VARIANTS})


if __name__ == "__main__":
    main()
