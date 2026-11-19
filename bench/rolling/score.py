"""Rolling held-out pipeline: score batch ROLL_BATCH, phase ROLL_PHASE (before|after), from
score_modal.py's results (same rules as bench/holdout2/PREREG.md).

Strict match = the current wild rule (test/corpus-sweep 4e93c99): every stable CUDA
result line appears in order in the variant's output with equal numbers (relative 1e-3,
absolute 1e-5), exit code equal, no failure text; D4/D6/D7/D8 inside wild's routines.
Speed = CUDA time / variant time from the programs' own timers (hec.parse_metrics),
else wall time; geomean over matching programs.

    ROLL_BATCH=2 ROLL_PHASE=before python bench/rolling/score.py
        # -> _private/batch2/score-before/rows.json (per program, private)
        #    _private/batch2/aggregate-before.json (aggregates only: the numbers the report may show)
"""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import os  # noqa: E402

import pick  # noqa: E402
import roll  # noqa: E402

hec, wild = pick.harness()
PRIV = roll.PRIV
PHASE = os.environ.get("ROLL_PHASE", "before")
SCORE = PRIV / f"score-{PHASE}"
VARIANTS = ["cu2sycl", "syclomatic"]


def gm(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def cause(v: str, b: dict, x: dict) -> str | None:
    if v == "cu2sycl":
        t = b.get("translate", {})
        if t.get("rc") not in (0, None):
            log = t.get("log", "")
            m = re.search(r"\[(UNSUPPORTED-[A-Z]+)\]\s*([^\n]{0,60})", log)
            if m:
                lib = re.search(r"(?i)(thrust|cusparse|curand|cusolver|cufft|cudnn|wmma|cub\w*|cuda::\w+|nccl|"
                                r"cublas\w*|nvrtc|cutlass|cute|libcu\+\+|cooperative|graph|texture|driver api)",
                                m.group(2))
                return f"translator refusal: {m.group(1)}" + (f" ({lib.group(1)})" if lib else "")
            if "Traceback" in log:
                last = [l for l in log.strip().splitlines() if l.strip()][-1]
                return "translator crash: " + wild._norm_err(last.split(":", 1)[0])
            errs = re.findall(r"error[^:\n]*:\s*([^\n]+)", log)
            return "translator error: " + (wild._norm_err(errs[0])[:80] if errs else "?")
    bb = b.get(v, {})
    if bb.get("rc") != 0:
        log = bb.get("log", "")
        if v == "syclomatic" and "c2s migration failed" in log:
            return "c2s migration failed"
        errs = [wild._norm_err(m.group(1)) for m in wild.ERR_RE.finditer(log)]
        if errs:
            return "build: " + errs[0][:90]
        if "undefined reference" in log:
            return "build: link: undefined reference"
        return "build: other"
    if x.get("match") is False:
        return "run: " + x["mismatch"].split(":")[0]
    return None


def main() -> None:
    roll.need_batch()
    units = json.loads((PRIV / "list.json").read_text())
    builds = json.loads((SCORE / "builds.json").read_text())
    runs = json.loads((SCORE / "runs.json").read_text())
    meta = json.loads((SCORE / "meta.json").read_text())
    rows = []
    for u in units:
        n = u["name"]
        b = builds.get(n, {})
        cr = runs.get(n, {}).get("cuda", [])
        row = {"name": n, "domain": u["domain"], "multi_file": u["multi_file"], "lines": u["lines"],
               "features": u["features"], "cuda_built": b.get("cuda", {}).get("rc") == 0, "cuda_ok": wild.cuda_ok(cr)}
        ref = wild.stable_lines([r["out"] for r in cr]) if row["cuda_ok"] else []
        row["ref_lines"] = len([l for l in ref if not wild.INFO_RE.search(l)])
        for v in VARIANTS:
            x = {"translated": b.get("translate", {}).get("rc") == 0 if v == "cu2sycl" else None,
                 "built": b.get(v, {}).get("rc") == 0}
            rr = runs.get(n, {}).get(v, [])
            if row["cuda_ok"] and rr:
                r0 = rr[0]
                rc_ok = r0["rc"] == cr[0]["rc"] and not r0["timed_out"]
                fail = bool(hec.FAIL_RE.search(r0["out"]))
                m, first = wild.output_match(ref, r0["out"])
                x["match"] = rc_ok and not fail and m
                x["mismatch"] = "" if x["match"] else (
                    "timeout" if r0["timed_out"] else f"exit code {r0['rc']} (CUDA {cr[0]['rc']})" if not rc_ok
                    else "failure text in output" if fail else f"wrong or missing line: {first}")
                hrow = {"cuda": {"built": True, "output": cr[0]["out"], "rc": [cr[0]["rc"]]},
                        v: {"built": True, "output": r0["out"], "rc": [r0["rc"]], "timed_out": r0["timed_out"]}}
                x["hec_verdict"] = hec.verdict(hrow, v)
                tm = hec.ratio(hec.parse_metrics(cr[0]["out"]), hec.parse_metrics(r0["out"]))
                x["speed"] = tm if tm else (cr[0]["wall"] / r0["wall"] if r0["wall"] > 0.05 else None)
                x["speed_from"] = "timers" if tm else "wall"
                if not x["match"]:
                    x["out_tail"] = r0["out"][-1000:]
            elif row["cuda_ok"] and x["built"]:
                x["match"], x["mismatch"] = False, "not run"
            elif row["cuda_ok"]:
                x["match"], x["mismatch"] = False, "not built"
            x["cause"] = cause(v, b, x) if row["cuda_ok"] else None
            if not x["built"]:
                x["log"] = (b.get("translate", {}).get("log", "") if v == "cu2sycl" and not x["translated"]
                            else b.get(v, {}).get("log", ""))[-2500:]
            row[v] = x
        rows.append(row)
    (SCORE / "rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    S = [r for r in rows if r["cuda_ok"]]
    agg = {"translator": meta["translator"], "hosts": meta.get("hosts"), "programs": len(rows),
           "cuda_built": sum(r["cuda_built"] for r in rows), "scored": len(S)}
    for v in VARIANTS:
        P = [r for r in S if r[v].get("match")]
        sp = [r[v]["speed"] for r in P if r[v].get("speed")]
        agg[v] = {"translated": sum(bool(r[v]["translated"]) for r in rows) if v == "cu2sycl" else None,
                  "built": sum(r[v]["built"] for r in rows), "built_scored": sum(r[v]["built"] for r in S),
                  "match": len(P), "hec_verdict": sum(bool(r[v].get("hec_verdict")) for r in S),
                  "geomean": gm(sp), "median": statistics.median(sp) if sp else None,
                  "below_0.8": sum(x < 0.8 for x in sp), "below_0.5": sum(x < 0.5 for x in sp),
                  "causes": Counter(r[v]["cause"] for r in S if r[v].get("cause")).most_common(),
                  "by_domain": {d: [sum(1 for r in S if r["domain"] == d), sum(1 for r in P if r["domain"] == d)]
                                for d in sorted({r["domain"] for r in S})},
                  "multi_file": [sum(1 for r in S if r["multi_file"]), sum(1 for r in P if r["multi_file"])],
                  "single_file": [sum(1 for r in S if not r["multi_file"]), sum(1 for r in P if not r["multi_file"])]}
    both = [r for r in S if r["cu2sycl"].get("match") and r["syclomatic"].get("match")]
    agg["common"] = {"n": len(both), "cu2sycl": gm([r["cu2sycl"].get("speed") for r in both]),
                     "syclomatic": gm([r["syclomatic"].get("speed") for r in both])}
    agg["features"] = {f: [sum(1 for r in S if f in r["features"]),
                           sum(1 for r in S if f in r["features"] and r["cu2sycl"].get("match"))]
                       for f in sorted({f for r in S for f in r["features"]})}
    (PRIV / f"aggregate-{PHASE}.json").write_text(json.dumps(agg, indent=1), encoding="utf-8")
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
