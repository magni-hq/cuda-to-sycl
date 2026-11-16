"""cu2sycl vs LLM agents porting CUDA -> SYCL (raw, and with the cu2sycl MCP server).

Two program sets (see PREREG.md):
  tuned    21 programs from bench/hecbench/suite.json (cu2sycl was tuned on these); arm: agent
  holdout  16 programs from the sealed hold-out set; arms: agent, agentmcp (headline)

    python bench/agentport/agentport.py scratch --set S --arm A --scratch DIR
    python bench/agentport/agentport.py prompt  --set S --arm A --scratch DIR NAME
    python bench/agentport/agentport.py collect --set S --arm A --scratch DIR
    python bench/agentport/agentport.py audit   --set S --arm A        # source rule checks
    python bench/agentport/agentport.py fmtcheck --set S               # output lines vs CUDA
    python bench/agentport/agentport.py stage   --set S                # stage all variants for hec_modal.py
    python bench/agentport/agentport.py modal   --set S                # CPU build + one L4 run (all variants)
    python bench/agentport/agentport.py report                         # bench/results/agentport.md

Held-out per-program data (ports, sessions, results) stays in the git-ignored
`_private/` directory; committed files report held-out results as aggregates only.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "bench" / "hecbench"))
import hec  # noqa: E402

# HeCBench checkout next to the repository (a git worktree's main checkout counts)
_common = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                         capture_output=True, text=True).stdout.strip()
_main = Path(_common).parent if _common else ROOT
HEC = Path(os.environ.get("HECBENCH_SRC", _main.parent / "hecbench-src" / "HeCBench" / "src"))
PRIVATE = HERE / "_private"

SETS = {
    "tuned": {"programs": HERE / "programs.json", "prompt": HERE / "PROMPT_TUNED.md",
              "ports": HERE / "ports", "sessions": HERE / "sessions.json",
              "stage": ROOT / "bench" / "hecbench" / "_work" / "src",
              "suite": ROOT / "bench" / "hecbench" / "suite.json",
              "results": ROOT / "bench" / "results" / "agentport.json",
              "times": HERE / "translate_times.json", "arms": ["agent"]},
    "holdout": {"programs": HERE / "holdout_programs.json", "prompt": HERE / "PROMPT.md",
                "ports": PRIVATE / "ports", "sessions": PRIVATE / "sessions_holdout.json",
                "stage": HERE / "_work" / "holdout" / "src",
                "suite": HERE / "_work" / "holdout" / "suite.json",
                "results": PRIVATE / "holdout.json",
                "times": PRIVATE / "translate_times_holdout.json", "arms": ["agent", "agentmcp", "agentmcpt"]},
}


def cfg(a) -> dict:
    return SETS[a.set]


def programs(c: dict) -> list[dict]:
    """Program entries with name/args/cuda_sources (+ the manifest fields for held-out)."""
    doc = json.loads(c["programs"].read_text())
    if "programs" in doc:
        return doc["programs"]
    man = {b["name"]: b for b in json.loads((ROOT / "bench/holdout/manifest.json").read_text())["benchmarks"]}
    return [man[n] for n in doc["names"]]


def port_dir(c: dict, arm: str, name: str) -> Path:
    # tuned-set raw ports predate the agent+MCP arm and live directly under ports/
    return c["ports"] / name if c is SETS["tuned"] else c["ports"] / arm / name


def to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return f"/mnt/{s[0].lower()}{s[2:]}"


def cmd_scratch(a) -> None:
    c, sc = cfg(a), Path(a.scratch)
    for p in programs(c):
        d = sc / a.arm / p["name"] if a.set == "holdout" else sc / p["name"]
        (d / "out").mkdir(parents=True, exist_ok=True)
        if not (d / "cuda").exists():
            shutil.copytree(HEC / f"{p['name']}-cuda", d / "cuda",
                            ignore=shutil.ignore_patterns("*.o", "main", ".git"))
    print(f"staged {len(programs(c))} programs in {sc}")


def render(a, name: str) -> str:
    c, sc = cfg(a), Path(a.scratch)
    p = next(x for x in programs(c) if x["name"] == name)
    text = c["prompt"].read_text(encoding="utf-8").split("\n---\n", 1)[1].strip()
    if a.set == "holdout":
        d = sc / a.arm / name
        for tag, keep in (("mcp", a.arm in ("agentmcp", "agentmcpt")), ("mcpt", a.arm == "agentmcpt")):
            text = re.sub(rf"\[{tag}\]\n?(.*?)\[/{tag}\]\n?", (lambda m: m.group(1)) if keep else "", text,
                          flags=re.S)
        sub = {"{PROG_DIR}": str(d), "{COMPILE}": str(sc / "_tools" / "modal_compile.sh"),
               "{MCP}": str(sc / "_tools" / "cu2sycl_mcp.sh")}
    else:
        d = sc / name
        sub = {"{WSL_OUT_DIR}": to_wsl(d / "out"), "{WSL_COMPILE}": to_wsl(sc / "sycl_compile.sh")}
    sub.update({"{NAME}": name, "{CUDA_DIR}": str(d / "cuda"), "{OUT_DIR}": str(d / "out"),
                "{SOURCES}": ", ".join(p["cuda_sources"]), "{ARGS}": p["args"] or "(no arguments)"})
    for k, v in sub.items():
        if a.set == "holdout":
            v = v.replace("\\", "/")  # paths are used inside bash commands
        text = text.replace(k, v)
    return text


def cmd_prompt(a) -> None:
    print(render(a, a.name))


def cmd_collect(a) -> None:
    c, sc = cfg(a), Path(a.scratch)
    for p in programs(c):
        src = (sc / a.arm / p["name"] if a.set == "holdout" else sc / p["name"]) / "out"
        dst = port_dir(c, a.arm, p["name"])
        if not (src / "port.json").exists():
            print(f"{p['name']}: no port.json")
            continue
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("main", "*.o", "*.out", "*.exe"))
    print(f"collected into {c['ports']}")


FORBIDDEN = re.compile(r"dpct|syclomatic|c2s\b|hecbench|-sycl\b|cuda_runtime|<cuda|_work|holdout|results", re.I)


def cmd_audit(a) -> None:
    """Rule checks on the produced ports (tool calls are checked from the transcripts)."""
    c = cfg(a)
    bad = 0
    for p in programs(c):
        d = port_dir(c, a.arm, p["name"])
        if not d.exists():
            continue
        for f in d.rglob("*"):
            if not (f.is_file() and f.suffix in hec.SRC_EXT | {".json"}):
                continue
            if a.arm.startswith("agentmcp") and "include" in f.relative_to(d).parts[:1]:
                continue  # cu2sycl runtime headers written by translate_project
            for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                if FORBIDDEN.search(line) or (a.arm == "agent" and "cu2sycl" in line.lower()):
                    bad += 1
                    print(f"{p['name']}/{f.relative_to(d)}:{i}: {line.strip()[:120]}")
    print(f"audit: {bad} suspicious lines")


FMT_RE = re.compile(r'(?:printf|fprintf\s*\(\s*\w+\s*,|puts)\s*\(?\s*"((?:[^"\\]|\\.)*)"')


def _fmts(d: Path) -> list[str]:
    out = []
    for f in sorted(d.rglob("*")):
        if f.is_file() and f.suffix in hec.SRC_EXT and "include" not in f.relative_to(d).parts[:1]:
            out += FMT_RE.findall(f.read_text(errors="replace"))
    return out


def fmt_missing(cuda: Path, port: Path) -> list[str]:
    """printf/puts format strings of the CUDA program that the port no longer prints."""
    have = set(_fmts(port))
    return [s for s in dict.fromkeys(_fmts(cuda)) if s not in have]


def cmd_fmtcheck(a) -> None:
    c = cfg(a)
    out = {}
    for p in programs(c):
        n = p["name"]
        for arm in c["arms"] + ["cu2sycl"]:
            d = c["stage"] / f"{n}-cu2sycl" if arm == "cu2sycl" else port_dir(c, arm, n)
            if d.exists():
                miss = fmt_missing(HEC / f"{n}-cuda", d)
                out.setdefault(n, {})[arm] = miss
                if miss and (a.set == "tuned" or a.verbose):
                    print(f"{n} [{arm}]: {len(miss)} CUDA format string(s) not found: {miss[:4]}")
    path = (PRIVATE if a.set == "holdout" else HERE) / f"fmtcheck_{a.set}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    tot = {arm: sum(bool(v.get(arm)) for v in out.values()) for arm in c["arms"] + ["cu2sycl"]}
    print(f"programs with missing format strings: {tot} (details in {path.name})")


def cmd_stage(a) -> None:
    """Stage every variant into the set's stage dir for hec_modal.py and time cu2sycl."""
    c = cfg(a)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    stage = c["stage"]
    stage.mkdir(parents=True, exist_ok=True)
    times = {}
    progs = programs(c)
    for p in progs:
        n = p["name"]
        for v in ("cuda", "sycl"):
            dst = stage / f"{n}-{v}"
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(HEC / f"{n}-{v}", dst, ignore=shutil.ignore_patterns("*.o", "main", ".git"))
        for dep in p.get("deps", []):
            if not (stage / dep).exists():
                shutil.copytree(HEC / dep, stage / dep)
        out = stage / f"{n}-cu2sycl"
        best = None
        for _ in range(3):  # best of 3 (process start-up included)
            if out.exists():
                shutil.rmtree(out)
            t0 = time.perf_counter()
            r = subprocess.run([sys.executable, "-m", "cu2sycl", str(stage / f"{n}-cuda"), "-o", str(out), "-q"],
                               env=env, capture_output=True, text=True, timeout=300)
            dt = time.perf_counter() - t0
            best = dt if best is None else min(best, dt)
        if r.returncode:
            print(f"[translate-error] {n}: {r.stderr[-300:]}")
        src = stage / f"{n}-cuda"
        for f in src.rglob("*"):
            rel = f.relative_to(src)
            if f.is_file() and not (out / rel).exists() and f.suffix not in (".cu", ".cuh") \
                    and f.name not in ("Makefile", "CMakeLists.txt"):
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, out / rel)
        times[n] = round(best, 2)
        for arm in c["arms"]:
            ag = stage / f"{n}-{arm}"
            if ag.exists():
                shutil.rmtree(ag)
            if (port_dir(c, arm, n) / "port.json").exists():
                shutil.copytree(port_dir(c, arm, n), ag)
    c["times"].parent.mkdir(exist_ok=True)
    c["times"].write_text(json.dumps(times, indent=1) + "\n", encoding="utf-8", newline="\n")
    if a.set == "holdout":
        man = json.loads((ROOT / "bench/holdout/manifest.json").read_text())
        c["suite"].write_text(json.dumps({"hecbench_commit": man["hecbench_commit"], "benchmarks": progs}, indent=1),
                              encoding="utf-8", newline="\n")
    print(f"staged {len(times)} programs in {stage}")


def cmd_modal(a) -> None:
    """CPU build of every variant + one batched L4 run, in a dedicated Modal app/volume."""
    c = cfg(a)
    names = ",".join(p["name"] for p in programs(c))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", CU2SYCL_HEC_APP=f"cu2sycl-agentport-{a.set}",
               CU2SYCL_HEC_STAGE=str(c["stage"]), CU2SYCL_HEC_SUITE=str(c["suite"]))
    variants = ",".join(["cuda", "sycl", "cu2sycl"] + c["arms"])
    cmd = [sys.executable, "-m", "modal", "run", str(ROOT / "bench/hecbench/hec_modal.py") + "::main",
           "--only", names, "--shards", "6", "--rounds", "2", "--variants", variants,
           "--run-variants", variants, "--results", str(c["results"])]
    c["results"].parent.mkdir(exist_ok=True)
    sys.exit(subprocess.run(cmd, cwd=ROOT, env=env).returncode)


# ------------------------------------------------------------------ MCP share
def mcp_share(c: dict, name: str, arm: str = "agentmcp") -> dict:
    """How much of an agent+MCP port is unchanged cu2sycl output: share of the
    port's source lines (runtime headers excluded) that match cu2sycl's own
    translation of the program (default options, as translate_project uses)."""
    port = port_dir(c, arm, name)
    ref = c["stage"] / f"{name}-cu2sycl"
    tot = same = 0
    for f in port.rglob("*"):
        rel = f.relative_to(port)
        if not f.is_file() or f.suffix not in hec.SRC_EXT or rel.parts[0] == "include":
            continue
        lines = [l.strip() for l in f.read_text(errors="replace").splitlines() if l.strip()]
        tot += len(lines)
        r = ref / rel
        if r.exists():
            rl = [l.strip() for l in r.read_text(errors="replace").splitlines() if l.strip()]
            sm = difflib.SequenceMatcher(None, rl, lines, autojunk=False)
            same += sum(b.size for b in sm.get_matching_blocks())
    uses_rt = any(port.glob("include/cu2sycl/*.hpp"))
    return {"lines": tot, "cu2sycl_lines": same, "share": same / tot if tot else 0.0, "runtime_headers": uses_rt}


# ------------------------------------------------------------------ report
LAB = {"cuda": "CUDA (nvcc)", "sycl": "native SYCL (HeCBench port)", "cu2sycl": "cu2sycl (translator alone)",
       "agent": "raw agent", "agentmcp": "agent + cu2sycl MCP (optional)",
       "agentmcpt": "agent + cu2sycl MCP (translate first)"}


def fail_kind(row: dict, v: str) -> str:
    x = row.get(v, {})
    if not x:
        return "–"
    if not x.get("built"):
        return "compile fail"
    if x.get("timed_out"):
        return "timeout"
    if any(r < 0 or r > 128 for r in (x.get("rc") or [])):
        return "crash"
    return "PASS" if hec.verdict(row, v) else "wrong output"


def summarize(c: dict, rows: dict, overrides: dict) -> dict:
    """Per-variant pass counts, failure kinds and speeds over each variant's own passes."""
    V = ["cuda", "sycl", "cu2sycl"] + c["arms"]
    out = {v: {"pass": 0, "kinds": {}, "speed": []} for v in V}
    per = {}
    for p in programs(c):
        r = rows.get(p["name"], {})
        per[p["name"]] = {}
        for v in V:
            k = fail_kind(r, v)
            if k == "PASS" and overrides.get(p["name"], {}).get(v):
                k = "rule fail"  # changed verification / output / problem size (fmtcheck review)
            per[p["name"]][v] = {"status": k}
            out[v]["kinds"][k] = out[v]["kinds"].get(k, 0) + 1
            out[v]["pass"] += k == "PASS"
            if v != "cuda" and k == "PASS":
                x, how = hec.compare(r, "cuda", v)
                per[p["name"]][v].update(speed=x, how=how)
                if x:
                    out[v]["speed"].append(x)
    return {"variants": out, "per": per, "n": len(programs(c))}


def _agg_lines(c: dict, s: dict) -> list[str]:
    g = lambda xs: f"{hec.geomean(xs):.3f}×" if xs else "–"
    md = lambda xs: f"{hec.median(xs):.3f}×" if xs else "–"
    lines = ["| variant | passes | median speed vs CUDA | geomean speed vs CUDA | failures |",
             "|---|---|---|---|---|"]
    for v, x in s["variants"].items():
        fails = ", ".join(f"{n} {k}" for k, n in sorted(x["kinds"].items()) if k != "PASS") or "–"
        sp = (md(x["speed"]), g(x["speed"])) if v != "cuda" else ("1", "1")
        lines.append(f"| {LAB[v]} | {x['pass']}/{s['n']} | {sp[0]} | {sp[1]} | {fails} |")
    return lines


def _both(s: dict, a: str, b: str) -> list[tuple[float, float]]:
    return [(x[a]["speed"], x[b]["speed"]) for x in s["per"].values() if x[a].get("speed") and x[b].get("speed")]


def cmd_report(a) -> None:
    T, H = SETS["tuned"], SETS["holdout"]
    g = lambda xs: f"{hec.geomean(xs):.3f}×" if xs else "–"
    md = lambda xs: f"{hec.median(xs):.3f}×" if xs else "–"
    ovr = json.loads((HERE / "rule_overrides.json").read_text()) if (HERE / "rule_overrides.json").exists() else {}
    secs = {}
    for key, c in (("holdout", H), ("tuned", T)):
        if c["results"].exists():
            data = json.loads(c["results"].read_text())
            secs[key] = (data, summarize(c, {r["name"]: r for r in data["benchmarks"]}, ovr.get(key, {})))
    pre = Path(a.preamble).read_text(encoding="utf-8") if a.preamble else ""
    lines = ["# cu2sycl vs LLM agents porting CUDA → SYCL", "", pre.strip(), ""]

    # ---- held-out (headline, aggregates only)
    if "holdout" in secs:
        data, s = secs["holdout"]
        sess = json.loads(H["sessions"].read_text()) if H["sessions"].exists() else {}
        tt = json.loads(H["times"].read_text())
        lines += [f"## Held-out set ({s['n']} programs, {data.get('gpu', '?')}) — headline", "",
                  "Aggregates only (hold-out policy). Speeds are over each variant's own passing programs.", ""]
        lines += _agg_lines(H, s)
        both = _both(s, "agent", "agentmcp")
        lines += ["", f"On the {len(both)} programs where both agent arms pass: raw agent median "
                  f"{md([x[0] for x in both])} / geomean {g([x[0] for x in both])}; agent + MCP median "
                  f"{md([x[1] for x in both])} / geomean {g([x[1] for x in both])}.", ""]
        lines += ["| arm | agent wall time (median / total) | tokens (median / total) | tool calls (median) | "
                  "compiler calls (median / max) |", "|---|---|---|---|---|"]
        for arm in H["arms"]:
            xs = [sess.get(arm, {}).get(p["name"], {}) for p in programs(H)]
            xs = [x for x in xs if x]
            if not xs:
                continue
            w = [x["wall_s"] for x in xs]; t = [x["tokens"] for x in xs]
            lines.append(f"| {LAB[arm]} | {hec.median(w) / 60:.1f} / {sum(w) / 60:.0f} min | "
                         f"{hec.median(t):,.0f} / {sum(t):,} | {hec.median([x['tool_calls'] for x in xs]):.0f} | "
                         f"{hec.median([x['compiles'] for x in xs]):.0f} / {max(x['compiles'] for x in xs)} |")
        lines.append(f"| cu2sycl alone | {hec.median(list(tt.values())):.1f} s / {sum(tt.values()):.0f} s "
                     "(no model) | – | – | – |")
        shares = [mcp_share(H, p["name"]) for p in programs(H) if (port_dir(H, "agentmcp", p["name"]) / "port.json").exists()]
        if shares:
            used = [x for x in shares if x["runtime_headers"]]
            lines += ["", f"**How much of the agent + MCP output is cu2sycl's.** {len(used)}/{len(shares)} agent + MCP "
                      "ports ship the cu2sycl runtime headers (i.e. build on `translate_project` output). Across all "
                      f"agent + MCP ports, {sum(x['cu2sycl_lines'] for x in shares):,} of "
                      f"{sum(x['lines'] for x in shares):,} non-blank source lines "
                      f"({sum(x['cu2sycl_lines'] for x in shares) / max(1, sum(x['lines'] for x in shares)):.0%}) "
                      "are identical to cu2sycl's own translation of the same program (runtime headers excluded); "
                      f"per port the median share is {hec.median([x['share'] for x in shares]):.0%} "
                      f"(range {min(x['share'] for x in shares):.0%}–{max(x['share'] for x in shares):.0%}).", ""]
        # private per-program detail
        priv = [f"# PRIVATE held-out per-program detail (not for commit)", "",
                "| program | " + " | ".join(LAB[v] for v in s["variants"]) + " |",
                "|---|" + "---|" * len(s["variants"])]
        for n, x in s["per"].items():
            cell = lambda d: d["status"] + (f" {d['speed']:.2f}" if d.get("speed") else "")
            priv.append(f"| {n} | " + " | ".join(cell(x[v]) for v in s["variants"]) + " |")
        if shares:
            priv += ["", "| program | MCP share | lines |", "|---|---|---|"]
            for p in programs(H):
                if (port_dir(H, "agentmcp", p["name"]) / "port.json").exists():
                    m = mcp_share(H, p["name"])
                    priv.append(f"| {p['name']} | {m['share']:.0%} | {m['lines']} |")
        (PRIVATE / "holdout_detail.md").write_text("\n".join(priv) + "\n", encoding="utf-8", newline="\n")

    # ---- tuned set (per program)
    if "tuned" in secs:
        data, s = secs["tuned"]
        sess = json.loads(T["sessions"].read_text())
        tt = json.loads(T["times"].read_text())
        lines += [f"## Tuned set ({s['n']} programs from the cu2sycl tuning suite, {data.get('gpu', '?')})", "",
                  "cu2sycl was developed against these programs, so its numbers here are optimistic; raw agents only "
                  "(this set was ported before the agent + MCP arm was added).", ""]
        lines += _agg_lines(T, s)
        both = _both(s, "cu2sycl", "agent")
        lines += ["", f"On the {len(both)} programs where both cu2sycl and the raw agent pass: cu2sycl median "
                  f"{md([x[0] for x in both])} / geomean {g([x[0] for x in both])}, raw agent median "
                  f"{md([x[1] for x in both])} / geomean {g([x[1] for x in both])}.", "",
                  "| program | difficulty | native SYCL | cu2sycl | raw agent | native / CUDA | cu2sycl / CUDA | "
                  "agent / CUDA | agent time | agent tokens | compiler calls | cu2sycl time |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        f = lambda d: (f"{d['speed']:.2f}" + ("†" if d.get("how") == "wall" else "")) if d.get("speed") else "–"
        for p in programs(T):
            x, ss = s["per"][p["name"]], sess.get(p["name"], {})
            lines.append(f"| {p['name']} | {p['difficulty']} | {x['sycl']['status']} | {x['cu2sycl']['status']} | "
                         f"{x['agent']['status']} | {f(x['sycl'])} | {f(x['cu2sycl'])} | {f(x['agent'])} | "
                         f"{ss.get('wall_s', 0) / 60:.1f} min | {ss.get('tokens', 0):,} | {ss.get('compiles', '?')} | "
                         f"{tt.get(p['name'], 0):.1f} s |")
        w = [x["wall_s"] for x in sess.values()]; t = [x["tokens"] for x in sess.values()]
        lines += [f"| **total** | | | | | | | | {sum(w) / 60:.0f} min | {sum(t):,} | | {sum(tt.values()):.0f} s |",
                  "", "† whole-process wall time (no comparable timer lines)."]
    post = Path(a.postamble).read_text(encoding="utf-8") if a.postamble else ""
    lines += ["", post.strip(), ""]
    out = Path(a.output or ROOT / "bench" / "results" / "agentport.md")
    out.write_text("\n".join(lines).replace("\n\n\n", "\n\n"), encoding="utf-8", newline="\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("scratch", "prompt", "collect", "audit", "fmtcheck", "stage", "modal"):
        p = sp.add_parser(name)
        p.add_argument("--set", choices=SETS, required=True)
        p.add_argument("--arm", choices=["agent", "agentmcp", "agentmcpt"], default="agent")
        if name in ("scratch", "prompt", "collect"):
            p.add_argument("--scratch", required=True)
        if name == "prompt":
            p.add_argument("name")
        if name == "fmtcheck":
            p.add_argument("--verbose", action="store_true")
    p = sp.add_parser("report"); p.add_argument("--output"); p.add_argument("--preamble"); p.add_argument("--postamble")
    a = ap.parse_args()
    {"scratch": cmd_scratch, "prompt": cmd_prompt, "collect": cmd_collect, "audit": cmd_audit,
     "fmtcheck": cmd_fmtcheck, "stage": cmd_stage, "modal": cmd_modal, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
