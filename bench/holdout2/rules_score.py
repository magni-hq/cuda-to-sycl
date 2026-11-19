"""Scoring-rule effect table for Phase C (holdout audit, Task 2).

Rules (all applied to every variant alike when on):
  D1 recovered run arguments        (run side; rules_modal.py re-runs the 63 programs with no args)
  D2 libomp in the image            (build side; rules_modal.py rebuilds the 58 OpenMP programs without it)
  D3 tmp/ + *.dp.* scrub, siblings  (build side; hybridsort re-run unscrubbed; sibling staging was already
                                     in the wild harness, so it changes no scoring input)
  D4 __FILE__ names compared by stem          (scoring only)
  D5 fast math when the CUDA Makefile uses it (build side; rules_modal.py rebuilds the 23 programs)
  D6 timing lines: time units, unit labels, Parboil timer labels      (scoring only)
  D7 timing-derived lines: rates, speedups, bare numbers under a measurement header (scoring only)
  D8 -0.00 == 0.00 incl. the sign's pad space (scoring only)

Phase C as published = D1-D4. Current rules = D1-D8. Outcomes of programs a build/run rule does not
touch come from the cached Phase C runs; for touched programs, the Phase C configuration uses the cached
Phase C run too, and any other configuration the re-run from rules_modal.py.

    python bench/holdout2/rules_score.py   # -> _work/rules/table.{json,md}
"""
from __future__ import annotations

import itertools
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HARNESS = HERE / "_work" / "harness"
WORK = HERE / "_work" / "rules"
PHASEC = Path(ROOT.parent / "agent-port-bench-608f88" / "bench" / "agentport" / "_work" / "broad" / "score")
sys.path[:0] = [str(HARNESS / "bench" / "hecbench"), str(HARNESS / "bench" / "wild")]
import hec  # noqa: E402  (4e93c99)
import wild  # noqa: E402  (4e93c99)

RULES = ["D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8"]
SYCL = ["cu2sycl", "syclomatic", "agent"]
NUM = wild.NUM
_SRCNAME_RE = re.compile(r"\b([\w-]+)\.(?:dp\.cpp|cu|cpp)\b")


class Rules:
    def __init__(self, on: set[str]):
        self.on = on

    def timing_flags(self, lines: list[str]) -> list[bool]:
        d6, d7 = "D6" in self.on, "D7" in self.on
        out, block = [], False
        for line in lines:
            s = line.strip()
            if d7 and block and hec.BARE_NUMS_RE.match(s):
                out.append(True)
                continue
            block = bool(s) and not re.search(r"\d", s) and bool(hec.TIMING_HEADER_RE.search(s)) if d7 else False
            t = bool(hec.TIME_RE.search(s) or hec.HOST_TIMER_RE.search(s))
            if d6 and hec.TIMING_EXTRA_RE.search(s):
                t = True
            if d7 and re.search(r"\d", s) and (hec.RATE_RE.search(s) or hec.SPEEDUP_RE.search(s)):
                t = True
            out.append(t)
        return out

    def result_lines(self, out: str) -> list[str]:
        lines = out.splitlines()
        return [l.strip() for l, t in zip(lines, self.timing_flags(lines)) if l.strip() and not t]

    def skeleton(self, line: str):
        sk = NUM.sub("#", line)
        if "D8" in self.on:
            sk = wild._PAD_RE.sub(" #", sk)
        return sk, NUM.findall(line)

    def line_eq(self, x: str, y: str) -> bool:
        if "D4" in self.on:
            x, y = _SRCNAME_RE.sub(r"\1", x), _SRCNAME_RE.sub(r"\1", y)
        sx, nx = self.skeleton(x)
        sy, ny = self.skeleton(y)
        return sx == sy and len(nx) == len(ny) and all(wild._num_eq(p, q) for p, q in zip(nx, ny))

    def stable(self, outs: list[str]) -> list[str]:
        a = self.result_lines(outs[0])
        others = [self.result_lines(o) for o in outs[1:]]
        return [l for i, l in enumerate(a) if all(i < len(o) and self.line_eq(l, o[i]) for o in others)]

    def match(self, ref: list[str], out: str) -> bool:
        got = self.result_lines(out)
        j = 0
        for l in ref:
            if wild.INFO_RE.search(l):
                continue
            while j < len(got) and not self.line_eq(l, got[j]):
                j += 1
            if j == len(got):
                return False
            j += 1
        return True


def outcome(rules: Rules, runs: dict) -> dict:
    """{scored, <variant>: (pass, speed)} for one program from its run record."""
    cr = runs.get("cuda", [])
    if not wild.cuda_ok(cr):
        return {"scored": False}
    ref = rules.stable([r["out"] for r in cr])
    o = {"scored": True}
    for v in SYCL:
        rr = runs.get(v, [])
        if not rr:
            o[v] = (False, None)
            continue
        r0 = rr[0]
        ok = (r0["rc"] == cr[0]["rc"] and not r0["timed_out"] and not hec.FAIL_RE.search(r0["out"])
              and rules.match(ref, r0["out"]))
        sp = None
        if ok:
            tm = hec.ratio(hec.parse_metrics(cr[0]["out"]), hec.parse_metrics(r0["out"]))
            sp = tm if tm else (cr[0]["wall"] / r0["wall"] if r0["wall"] > 0.05 else None)
        o[v] = (ok, sp)
    return o


def main() -> None:
    meta = json.loads((WORK / "meta.json").read_text())
    sets = meta["sets"]
    pc_builds = json.loads((PHASEC / "builds.json").read_text())
    pc_runs = json.loads((PHASEC / "runs.json").read_text())
    nb = json.loads((WORK / "builds.json").read_text())
    nr = json.loads((WORK / "runs.json").read_text()) if (WORK / "runs.json").exists() else {}
    bp = json.loads((HARNESS / "bench/agentport/broad_programs.json").read_text())["programs"]
    names = [p["name"] for p in bp]
    group = {p["name"]: p["group"] for p in bp}

    def record(n: str, on: set[str]) -> tuple[dict, dict]:
        """(runs, builds-ok per variant) of program n under the build/run rules in `on`."""
        d1 = "D1" in on or n not in sets["d1"]
        d5 = "D5" in on and n in sets["d5"]
        d3 = "D3" in on or n not in sets["d3"]
        if d1 and not d5 and d3:
            runs = pc_runs.get(n, {})
            built = {v: pc_builds.get(f"{n}-{v}", {}).get("rc") == 0 for v in SYCL}
            cfg = "base"
        else:
            tag = ("d1off+d5on" if (not d1 and d5) else "d1off" if not d1 else "d5on" if d5 else "d3off")
            runs = nr.get(f"{n}@{tag}", {})
            cfg = {"d1off": "base", "d5on": "fm", "d1off+d5on": "fm", "d3off": "noscrub"}[tag]
            built = {v: nb.get(f"{cfg}:{n}-{v}", {}).get("rc") == 0 for v in SYCL}
        if "D2" not in on and n in sets["omp"]:
            for v in SYCL:
                if not nb.get(f"noomp:{n}-{v}", {}).get("rc") == 0:
                    built[v] = False
            if nb.get(f"noomp:{n}-cuda", {}).get("rc") not in (0, None):
                runs = {}
        runs = {v: (rr if v == "cuda" or built.get(v) else []) for v, rr in runs.items()}
        return runs, built

    def row(on: set[str]) -> dict:
        r = Rules(on)
        res = {"scored": 0, **{v: {"pass": 0, "speeds": []} for v in SYCL},
               "by_group": {g: {"scored": 0, **{v: 0 for v in SYCL}} for g in ("tuned", "wild")}}
        per = {}
        for n in names:
            runs, _ = record(n, on)
            o = outcome(r, runs)
            per[n] = o
            if not o["scored"]:
                continue
            res["scored"] += 1
            res["by_group"][group[n]]["scored"] += 1
            for v in SYCL:
                if o[v][0]:
                    res[v]["pass"] += 1
                    res["by_group"][group[n]][v] += 1
                    if o[v][1]:
                        res[v]["speeds"].append(o[v][1])
        for v in SYCL:
            s = res[v].pop("speeds")
            res[v]["geomean"] = math.exp(sum(map(math.log, s)) / len(s)) if s else None
        return res, per

    rows = []
    published = set(RULES[:4])
    current = set(RULES)
    base, base_per = row(set())
    rows.append(("none", "all rules off", base))
    on = set()
    for k in RULES:
        on = on | {k}
        rows.append(("cum", f"+{k}", row(on)[0]))
    singles = [("single", f"only {k}", row({k})[0]) for k in RULES]
    loo = [("loo", f"current minus {k}", row(current - {k})[0]) for k in RULES]
    pub, pub_per = row(published)
    cur, cur_per = row(current)
    # noise: affected programs, Phase C cached run vs the fresh control run in the rules container
    flips = {v: 0 for v in SYCL}
    nctl = 0
    for n in sorted(set(sets["d1"]) | set(sets["d5"]) | set(sets["d3"])):
        c = nr.get(f"{n}@phaseC")
        if not c:
            continue
        nctl += 1
        a = outcome(Rules(published), pc_runs.get(n, {}))
        b = outcome(Rules(published), c)
        for v in SYCL:
            if a.get(v, (False,))[0] != b.get(v, (False,))[0]:
                flips[v] += 1
    out = {"rows": [{"kind": k, "label": l, **r} for k, l, r in rows + singles + loo],
           "published": pub, "current": cur, "control_flips": {"programs": nctl, **flips}}
    (WORK / "table.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    def fmt(r):
        return f"| {r['scored']} | " + " | ".join(
            f"{r[v]['pass']} ({r[v]['geomean']:.3f}x)" if r[v]["geomean"] else f"{r[v]['pass']}" for v in SYCL) + " |"
    L = ["| rules | scored | cu2sycl | SYCLomatic | agent |", "|---|---|---|---|---|"]
    prev = None
    for k, l, r in rows:
        d = "" if prev is None else " (" + ", ".join(f"{v} {r[v]['pass'] - prev[v]['pass']:+d}" for v in SYCL) + ")"
        L.append(f"| {l}{d} " + fmt(r))
        prev = r
    L += ["", "| one rule | scored | cu2sycl | SYCLomatic | agent |", "|---|---|---|---|---|"]
    for k, l, r in singles:
        L.append(f"| {l} (vs none: " + ", ".join(f"{v} {r[v]['pass'] - base[v]['pass']:+d}" for v in SYCL) + ") " + fmt(r))
    L += ["", "| leave one out | scored | cu2sycl | SYCLomatic | agent |", "|---|---|---|---|---|"]
    for k, l, r in loo:
        L.append(f"| {l} (vs current: " + ", ".join(f"{v} {r[v]['pass'] - cur[v]['pass']:+d}" for v in SYCL) + ") " + fmt(r))
    L += ["", f"control flips (Phase C cached vs fresh control, published rules): {out['control_flips']}"]
    L += ["", "by group, published vs current: " + json.dumps({"published": pub["by_group"], "current": cur["by_group"]})]
    (WORK / "table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
