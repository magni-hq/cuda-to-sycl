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
                "times": PRIVATE / "translate_times_holdout.json", "arms": ["agent", "agentmcp", "agentmcpt"],
                "mcp": {"agentmcp2": "v2"}},
    # dev sanity check of an MCP server change on tuned programs (CPU compile only, no GPU run)
    "dev": {"programs": HERE / "programs.json", "names": ["keccaktreehash", "qem", "bh", "marchingCubes",
                                                          "stencil3d", "shuffle"],
            "prompt": {"agentmcpt_old": HERE / "PROMPT.md", "*": HERE / "PROMPT_FINAL.md"},
            "ports": HERE / "_work" / "dev" / "ports", "sessions": HERE / "_work" / "dev" / "sessions.json",
            "arms": ["agentmcpt_old", "agentmcpt", "agentmcp"], "mcp": {"agentmcpt_old": "v2", "*": "v3"}},
    # final evaluation (PREREG Amendment 3): fresh held-out programs, optimised MCP server
    "final": {"programs": PRIVATE / "finaleval_programs.json", "prompt": HERE / "PROMPT_FINAL.md",
              "ports": PRIVATE / "final" / "ports", "sessions": PRIVATE / "sessions_final.json",
              "stage": HERE / "_work" / "final" / "src", "suite": HERE / "_work" / "final" / "suite.json",
              "results": PRIVATE / "final.json", "times": PRIVATE / "translate_times_final.json",
              "arms": ["agent", "agentmcp", "agentmcpt"], "mcp": {"*": "v3"},
              "sha256": "b87de60172cc19cf49942467bd9b5b1fc7ea4e9be274a398251f87b5ccf7ee58"},
    # MCP final eval 2 (PREREG Amendment 6): the 13 remaining CUDA-passing hold-out programs, cu2sycl-mcp 7e11e89
    "final2": {"programs": PRIVATE / "final2_programs.json", "prompt": HERE / "PROMPT_FINAL.md",
               "ports": PRIVATE / "final2" / "ports", "sessions": PRIVATE / "sessions_final2.json",
               "stage": HERE / "_work" / "final2" / "src", "suite": HERE / "_work" / "final2" / "suite.json",
               "results": PRIVATE / "final2.json", "times": PRIVATE / "translate_times_final2.json",
               "arms": ["agent", "agentmcp", "agentmcpt"], "mcp": {"*": "v4"}},
    # broad raw-agent baseline (PREREG Amendment 5): tuned suite + wild corpus + suites track
    "broad": {"programs": HERE / "broad_programs.json", "prompt": HERE / "PROMPT.md",
              "ports": HERE / "ports_broad", "sessions": HERE / "sessions_broad.json", "arms": ["agent"]},
}


def _per_arm(v, arm: str):
    return (v.get(arm, v.get("*")) if isinstance(v, dict) else v)


def cfg(a) -> dict:
    return SETS[a.set]


def programs(c: dict) -> list[dict]:
    """Program entries with name/args/cuda_sources (+ the manifest fields for held-out)."""
    doc = json.loads(c["programs"].read_text())
    if "programs" in doc:
        return [p for p in doc["programs"] if p["name"] in c["names"]] if "names" in c else doc["programs"]
    if "sha256" in c:  # Amendment 3: the drawn names must match the committed hash
        import hashlib
        h = hashlib.sha256(("\n".join(sorted(doc["names"])) + "\n").encode()).hexdigest()
        if h != c["sha256"]:
            sys.exit(f"program list hash {h} does not match the pre-registered {c['sha256']}")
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
        d = sc / a.arm / p["name"] if a.set != "tuned" else sc / p["name"]
        (d / "out").mkdir(parents=True, exist_ok=True)
        if not (d / "cuda").exists():
            shutil.copytree(HEC / f"{p['name']}-cuda", d / "cuda",
                            ignore=shutil.ignore_patterns("*.o", "main", ".git", "*.dp.cpp", "*.dp.hpp", "tmp"))
        _stage_deps(p, d)
    print(f"staged {len(programs(c))} programs in {sc}")


def _stage_deps(p: dict, d: Path) -> None:
    """Files outside the CUDA directory that the CUDA build or run uses, placed
    next to it so `../<dir>/...` paths resolve. From a native-port (`-sycl`)
    directory only the referenced files and plain host headers are copied,
    never SYCL code, so the agent cannot see the native port."""
    refs = " ".join([p.get("args") or p.get("args_d1") or "", *p.get("cuda_sources", []), *p.get("cuda_flags", [])])
    if (d / "cuda").is_dir():  # also `#include "../dep/x.h"` and Makefile -I/paths inside the CUDA sources
        for f in (d / "cuda").rglob("*"):
            if f.is_file() and (f.suffix in (".cu", ".cuh", ".h", ".hpp", ".cpp", ".c") or f.name == "Makefile"):
                refs += " " + " ".join(re.findall(r"\.\./[\w.+-]+/[\w./+-]*", f.read_text(errors="replace")))
    dirs = set(p.get("deps", [])) | set(re.findall(r"\.\./([\w.+-]+)/", refs))
    for dep in sorted(dirs):
        src, dst = HEC / dep, d / dep
        if dst.exists() or not src.is_dir():
            continue
        if not dep.endswith("-sycl"):
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.o", "main", ".git"))
            for f in dst.rglob("*"):  # shared dirs such as include/ also carry SYCL helper headers
                if f.is_file() and f.suffix in (".h", ".hpp", ".cpp", ".c") and \
                        re.search(r"#include\s*<sycl/|using namespace sycl", f.read_text(errors="replace")):
                    f.unlink()
            continue
        files = set(re.findall(rf"\.\./{re.escape(dep)}/([\w./+-]+)", refs))
        if f"-I../{dep}" in refs and (d / "cuda").is_dir():  # only headers the CUDA sources #include by name
            inc = set()
            for f in (d / "cuda").rglob("*"):
                if f.is_file() and f.suffix in (".cu", ".cuh", ".h", ".hpp", ".cpp", ".c"):
                    inc |= set(re.findall(r'#include\s*"([\w.+-]+)"', f.read_text(errors="replace")))
            files |= {f.name for f in src.iterdir() if f.suffix in (".h", ".hpp") and f.name in inc}
        files = {f for f in files if not re.search(r"sycl|dpct|c2s", f, re.I)}
        for f in sorted(files):
            fp = src / f
            if not fp.is_file():
                continue
            if fp.suffix in (".h", ".hpp", ".cpp", ".c") and re.search(r"sycl", fp.read_text(errors="replace")):
                continue
            (dst / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp, dst / f)
        for ex in p.get("extract", []):  # archives the run needs, unpacked like the harness does
            if ex.startswith(dep + "/"):
                import tarfile
                with tarfile.open(HEC / ex) as t:
                    t.extractall(d / dep)


def render(a, name: str) -> str:
    c, sc = cfg(a), Path(a.scratch)
    p = next(x for x in programs(c) if x["name"] == name)
    text = _per_arm(c["prompt"], a.arm).read_text(encoding="utf-8").split("\n---\n", 1)[1].strip()
    if a.set != "tuned":
        d = sc / a.arm / name
        for tag, keep in (("mcp", a.arm.startswith("agentmcp")), ("mcpt", a.arm.startswith("agentmcpt"))):
            text = re.sub(rf"\[{tag}\]\n?(.*?)\[/{tag}\]\n?", (lambda m: m.group(1)) if keep else "", text,
                          flags=re.S)
        sub = {"{PROG_DIR}": str(d), "{COMPILE}": str(sc / "_tools" / "modal_compile.sh"),
               "{MCP}": str(sc / "_tools" / (_per_arm(c.get("mcp", {}), a.arm) or "") / "cu2sycl_mcp.sh")}
    else:
        d = sc / name
        sub = {"{WSL_OUT_DIR}": to_wsl(d / "out"), "{WSL_COMPILE}": to_wsl(sc / "sycl_compile.sh")}
    sub.update({"{NAME}": name, "{CUDA_DIR}": str(d / "cuda"), "{OUT_DIR}": str(d / "out"),
                "{SOURCES}": ", ".join(p["cuda_sources"]), "{ARGS}": p["args"] or "(no arguments)"})
    for k, v in sub.items():
        if a.set != "tuned":
            v = v.replace("\\", "/")  # paths are used inside bash commands
        text = text.replace(k, v)
    return text


def cmd_prompt(a) -> None:
    print(render(a, a.name))


def cmd_collect(a) -> None:
    c, sc = cfg(a), Path(a.scratch)
    for p in programs(c):
        src = (sc / a.arm / p["name"] if a.set != "tuned" else sc / p["name"]) / "out"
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
    path = (PRIVATE if a.set in ("holdout", "final", "final2") else HERE / "_work" if a.set == "dev" else HERE) / f"fmtcheck_{a.set}.json"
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
    if a.arms:  # only cuda + the given arms; cu2sycl/sycl/translate times untouched
        for p in progs:
            n = p["name"]
            for v in ["cuda"] + a.arms.split(","):
                dst = stage / f"{n}-{v}"
                if dst.exists():
                    shutil.rmtree(dst)
                src = HEC / f"{n}-cuda" if v == "cuda" else port_dir(c, v, n)
                if v == "cuda" or (src / "port.json").exists():
                    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.o", "main", ".git"))
            for dep in p.get("deps", []):
                if not (stage / dep).exists():
                    shutil.copytree(HEC / dep, stage / dep)
        print(f"staged cuda + {a.arms} for {len(progs)} programs in {stage}")
        return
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
    if a.set in ("holdout", "final", "final2"):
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
    variants = ",".join(["cuda"] + a.arms.split(",") if a.arms else ["cuda", "sycl", "cu2sycl"] + c["arms"])
    results = Path(a.results) if a.results else c["results"]
    cmd = [sys.executable, "-m", "modal", "run", str(ROOT / "bench/hecbench/hec_modal.py") + "::main",
           "--only", names, "--shards", "6", "--rounds", "2", "--variants", variants,
           "--run-variants", variants, "--results", str(results)]
    results.parent.mkdir(exist_ok=True)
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
    # refined measure (deviation, see report): only the lines cu2sycl *wrote*,
    # i.e. lines of its translation that are not in the CUDA source; how many
    # of them appear verbatim in the port.  Host code copied unchanged by both
    # cu2sycl and a hand port does not count.
    from collections import Counter
    def lines_of(d: Path) -> Counter:
        c = Counter()
        for f in d.rglob("*"):
            r = f.relative_to(d)
            if f.is_file() and f.suffix in hec.SRC_EXT and r.parts[0] != "include":
                c.update(l.strip() for l in f.read_text(errors="replace").splitlines() if len(l.strip()) > 2)
        return c
    written = lines_of(ref) - lines_of(HEC / f"{name}-cuda")
    kept = written & lines_of(port)
    return {"lines": tot, "cu2sycl_lines": same, "share": same / tot if tot else 0.0, "runtime_headers": uses_rt,
            "written": sum(written.values()), "kept": sum(kept.values())}


# ------------------------------------------------------------------ contamination check
TOK_RE = re.compile(r"[A-Za-z_]\w*|\d[\w.]*|[^\s\w]")


def _src_lines(d: Path) -> list[str]:
    """Normalised non-blank code lines of every source file (comments and
    whitespace removed; runtime headers under include/ left out), files ordered
    by stem so .cu/.cpp/.h renames do not reorder them."""
    out = []
    for f in sorted((f for f in d.rglob("*") if f.is_file() and f.suffix in hec.SRC_EXT
                     and f.relative_to(d).parts[0] != "include"), key=lambda f: (f.stem, f.suffix)):
        t = re.sub(r"//[^\n]*|/\*.*?\*/", "", f.read_text(errors="replace"), flags=re.S)
        out += [re.sub(r"\s+", " ", l).strip() for l in t.splitlines() if l.strip()]
    return out


def _sim(a: list[str], b: list[str]) -> dict:
    """token-level diff ratio, longest common run of lines, multiset line overlap (Jaccard)."""
    from collections import Counter
    ta, tb = TOK_RE.findall("\n".join(a)), TOK_RE.findall("\n".join(b))
    # the token diff is quadratic; skip it on very large programs (lines still compared)
    r = difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio() if max(len(ta), len(tb)) < 15000 else None
    run = max((x.size for x in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()), default=0)
    ca, cb = Counter(a), Counter(b)
    jac = sum((ca & cb).values()) / max(1, sum((ca | cb).values()))
    return {"ratio": round(r, 3) if r is not None else None, "run": run, "jaccard": round(jac, 3)}


def cmd_similarity(a) -> None:
    """Contamination check.  For every port (agent arms, cu2sycl as control):
    similarity to HeCBench's native SYCL port and to the CUDA source, and the
    share of *native-specific* lines (native SYCL lines that are not in the CUDA
    source) the port reproduces.  cu2sycl never saw the native port, so its
    share is what a mechanical translation reproduces anyway; two independent
    agent ports of the same program give the agent-to-agent baseline."""
    from collections import Counter
    c = cfg(a)
    out = {}
    for p in programs(c):
        n = p["name"]
        cuda, nat = _src_lines(HEC / f"{n}-cuda"), _src_lines(HEC / f"{n}-sycl")
        nat_only = Counter(nat) - Counter(cuda)
        row, texts = {}, {}
        for v in c["arms"] + ["cu2sycl"]:
            d = c["stage"] / f"{n}-cu2sycl" if v == "cu2sycl" else port_dir(c, v, n)
            if not d.exists():
                continue
            texts[v] = _src_lines(d)
            sn, sc = _sim(texts[v], nat), _sim(texts[v], cuda)
            repro = sum((Counter(texts[v]) & nat_only).values()) / max(1, sum(nat_only.values()))
            row[v] = {"native": sn, "cuda": sc, "native_specific_reproduced": round(repro, 3),
                      "native_specific_lines": sum(nat_only.values())}
        if "agent" in texts and "agentmcp" in texts:
            row["agent_vs_agentmcp"] = _sim(texts["agent"], texts["agentmcp"])
        out[n] = row
        print(n, {k: v["native_specific_reproduced"] for k, v in row.items() if "native" in v}, flush=True)
    path = (PRIVATE if a.set == "holdout" else HERE) / f"similarity_{a.set}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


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


NUM_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
SKIP_LINE_RE = re.compile(r"(?i)time|elapsed|duration|throughput|bandwidth|gflop|gb/s|/s\b|device|gpu|cpu|"
                          r"platform|driver|memory|usage|speed|rate|ms\b|sec|deviation|%error|min |max |average")


def strict_agree(row: dict, v: str) -> bool | None:
    """Post-hoc check (not the pre-registered rule): every non-timing output
    line of the variant that has the same label as a CUDA output line (numbers
    masked) must carry the same numbers to a relative 1e-3.  None when the
    program prints no comparable numeric result line."""
    def lines(out: str) -> dict:
        d = {}
        for l in out.splitlines():
            l = l.strip()
            if not NUM_RE.search(l) or SKIP_LINE_RE.search(l):
                continue
            d.setdefault(NUM_RE.sub("#", l), []).append([float(x) for x in NUM_RE.findall(l)])
        return d
    ref, out = lines(row.get("cuda", {}).get("output", "")), lines(row.get(v, {}).get("output", ""))
    shared = [k for k in ref if k in out]
    if not shared:
        return None
    for k in shared:
        for xs, ys in zip(ref[k], out[k]):
            for x, y in zip(xs, ys):
                if abs(x - y) > 1e-3 * max(abs(x), abs(y)) and abs(x - y) > 1e-6:
                    return False
    return True


def summarize(c: dict, rows: dict, overrides: dict) -> dict:
    """Per-variant pass counts, failure kinds and speeds over each variant's own passes."""
    V = ["cuda", "sycl", "cu2sycl"] + c["arms"]
    out = {v: {"pass": 0, "kinds": {}, "speed": [], "strict": [0, 0, 0]} for v in V}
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
            if k == "PASS" and v != "cuda":
                st = strict_agree(r, v)
                out[v]["strict"][0 if st else 1 if st is False else 2] += 1
            if v != "cuda" and k == "PASS":
                x, how = hec.compare(r, "cuda", v)
                per[p["name"]][v].update(speed=x, how=how)
                if x:
                    out[v]["speed"].append(x)
    return {"variants": out, "per": per, "n": len(programs(c))}


def _agg_lines(c: dict, s: dict) -> list[str]:
    g = lambda xs: f"{hec.geomean(xs):.3f}×" if xs else "–"
    md = lambda xs: f"{hec.median(xs):.3f}×" if xs else "–"
    lines = ["| variant | passes | median speed vs CUDA | geomean speed vs CUDA | failures | "
             "post-hoc numeric check of passes (agree / disagree / no result line) |",
             "|---|---|---|---|---|---|"]
    for v, x in s["variants"].items():
        fails = ", ".join(f"{n} {k}" for k, n in sorted(x["kinds"].items()) if k != "PASS") or "–"
        sp = (md(x["speed"]), g(x["speed"])) if v != "cuda" else ("1", "1")
        stc = "–" if v == "cuda" else " / ".join(map(str, x["strict"]))
        lines.append(f"| {LAB[v]} | {x['pass']}/{s['n']} | {sp[0]} | {sp[1]} | {fails} | {stc} |")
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
        arms_all = ["cu2sycl"] + H["arms"]
        common = [x for x in s["per"].values() if all(x[v].get("speed") for v in arms_all)]
        lines += ["", f"On the **{len(common)}** programs where cu2sycl and all three agent arms pass (same programs "
                  "for every row):", "", "| variant | median vs CUDA | geomean vs CUDA | within ±10% of CUDA |",
                  "|---|---|---|---|"]
        for v in arms_all:
            xs = [x[v]["speed"] for x in common]
            lines.append(f"| {LAB[v]} | {md(xs)} | {g(xs)} | {sum(0.9 <= y <= 1.1 for y in xs)}/{len(xs)} |")
        lines.append("")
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
        sh = {arm: [mcp_share(H, p["name"], arm) for p in programs(H)
                    if (port_dir(H, arm, p["name"]) / "port.json").exists()] for arm in H["arms"]}
        lines += ["", "**How much of each agent arm's output is cu2sycl's.** *Line share* (pre-registered): share of "
                  "the port's non-blank source lines identical to cu2sycl's translation of the same program. "
                  "*Kept of cu2sycl-written* (added after the fact, see deviations): of the lines cu2sycl wrote "
                  "(its output minus lines already in the CUDA source), how many appear verbatim in the port. The raw "
                  "arm, which never saw cu2sycl output, is the control for both.", "",
                  "| arm | MCP tool calls | ports shipping cu2sycl runtime headers | line share | kept of cu2sycl-written "
                  "(total) | kept of cu2sycl-written (median port) |", "|---|---|---|---|---|---|"]
        aud = json.loads((PRIVATE / "audit_holdout.json").read_text()) if (PRIVATE / "audit_holdout.json").exists() else {}
        for arm, xs in sh.items():
            if not xs:
                continue
            calls = sum(v.get("mcp_calls", 0) for v in aud.get(arm, {}).values())
            lines.append(f"| {LAB[arm]} | {calls} | {sum(x['runtime_headers'] for x in xs)}/{len(xs)} | "
                         f"{sum(x['cu2sycl_lines'] for x in xs) / max(1, sum(x['lines'] for x in xs)):.0%} | "
                         f"{sum(x['kept'] for x in xs) / max(1, sum(x['written'] for x in xs)):.0%} | "
                         f"{hec.median([x['kept'] / max(1, x['written']) for x in xs]):.0%} |")
        lines.append("")
        shares = sh.get("agentmcpt", [])
        # private per-program detail
        priv = [f"# PRIVATE held-out per-program detail (not for commit)", "",
                "| program | " + " | ".join(LAB[v] for v in s["variants"]) + " |",
                "|---|" + "---|" * len(s["variants"])]
        for n, x in s["per"].items():
            cell = lambda d: d["status"] + (f" {d['speed']:.2f}" if d.get("speed") else "")
            priv.append(f"| {n} | " + " | ".join(cell(x[v]) for v in s["variants"]) + " |")
        if shares:
            priv += ["", "| program | arm | line share | kept/written |", "|---|---|---|---|"]
            for p in programs(H):
                for arm in H["arms"]:
                    if (port_dir(H, arm, p["name"]) / "port.json").exists():
                        m = mcp_share(H, p["name"], arm)
                        priv.append(f"| {p['name']} | {arm} | {m['share']:.0%} | {m['kept']}/{m['written']} |")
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
    # ---- contamination check (aggregates; held-out per-program detail stays private)
    lines += ["", "## Contamination check", "",
              "Every agent transcript's tool calls were searched for paths or strings from forbidden places "
              "(`-sycl` directories, `_work`, `holdout`, `results`, HeCBench, this repository, `dpct`/`c2s`) and for web "
              "access. Every port's sources were searched for the same strings. *Native-specific lines* are the "
              "lines of HeCBench's SYCL port that are not in its CUDA source (normalised, comments removed). The "
              "reproduction rate is the share of those lines that a port also contains. cu2sycl never saw the native "
              "ports, so its rate is the control: what any mechanical SYCL rewrite shares with them anyway.", "",
              "| set | variant | native-specific lines reproduced (median / mean) | line overlap with native SYCL "
              "(median Jaccard) | line overlap with CUDA source (median Jaccard) | programs reproducing ≥ 20 points "
              "more than cu2sycl |", "|---|---|---|---|---|---|"]
    for key, c in (("holdout", H), ("tuned", T)):
        path = (PRIVATE if key == "holdout" else HERE) / f"similarity_{key}.json"
        if not path.exists():
            continue
        sim = json.loads(path.read_text())
        for v in c["arms"] + ["cu2sycl"]:
            xs = [r[v] for r in sim.values() if v in r]
            rep = [x["native_specific_reproduced"] for x in xs]
            more = "–" if v == "cu2sycl" else str(sum(r[v]["native_specific_reproduced"] - r["cu2sycl"]
                                                      ["native_specific_reproduced"] >= 0.2 for r in sim.values()))
            lines.append(f"| {key} | {LAB[v]} | {hec.median(rep):.0%} / {sum(rep) / len(rep):.0%} | "
                         f"{hec.median([x['native']['jaccard'] for x in xs]):.2f} | "
                         f"{hec.median([x['cuda']['jaccard'] for x in xs]):.2f} | {more} |")
        if any("agent_vs_agentmcp" in r for r in sim.values()):
            aa = [r["agent_vs_agentmcp"]["jaccard"] for r in sim.values() if "agent_vs_agentmcp" in r]
            lines.append(f"| {key} | raw agent vs optional-MCP agent (two independent agent ports) | – | "
                         f"{hec.median(aa):.2f} (to each other) | – | – |")
        if key == "holdout":
            priv = ["", "# PRIVATE held-out similarity", "", "| program | variant | reproduced | jac native | jac cuda |",
                    "|---|---|---|---|---|"]
            for n, r in sim.items():
                for v in c["arms"] + ["cu2sycl"]:
                    if v in r:
                        priv.append(f"| {n} | {v} | {r[v]['native_specific_reproduced']:.2f} | "
                                    f"{r[v]['native']['jaccard']:.2f} | {r[v]['cuda']['jaccard']:.2f} |")
            with open(PRIVATE / "holdout_detail.md", "a", encoding="utf-8", newline="\n") as fh:
                fh.write("\n".join(priv) + "\n")
    post = Path(a.postamble).read_text(encoding="utf-8") if a.postamble else ""
    lines += ["", post.strip(), ""]
    out = Path(a.output or ROOT / "bench" / "results" / "agentport.md")
    out.write_text("\n".join(lines).replace("\n\n\n", "\n\n"), encoding="utf-8", newline="\n")
    print("\n".join(lines))


# ------------------------------------------------------------------ Amendment 2
AMEND2_RESULTS = PRIVATE / "holdout_amend2.json"


def cmd_amend2(a) -> None:
    """Aggregates for PREREG Amendment 2: optional MCP arm, old (052735c) vs new (c125997) server guidance."""
    H = SETS["holdout"]
    g = lambda xs: f"{hec.geomean(xs):.3f}×" if xs else "–"
    md = lambda xs: f"{hec.median(xs):.3f}×" if xs else "–"
    ovr = json.loads((HERE / "rule_overrides.json").read_text()).get("holdout", {})
    rows = {r["name"]: r for r in json.loads(AMEND2_RESULTS.read_text())["benchmarks"]}
    old = {r["name"]: r for r in json.loads(H["results"].read_text())["benchmarks"]}
    sess = json.loads(H["sessions"].read_text())
    names = [p["name"] for p in programs(H)]
    arms = {"agentmcp": "optional MCP, server 052735c (rerun binaries)", "agentmcp2": "optional MCP, server c125997"}
    res = {}
    for v in arms:
        k, sp, st = {}, {}, [0, 0, 0]
        for n in names:
            f = fail_kind(rows.get(n, {}), v)
            if f == "PASS" and ovr.get(n, {}).get(v):
                f = "rule fail"
            k[f] = k.get(f, 0) + 1
            if f == "PASS":
                x, _ = hec.compare(rows[n], "cuda", v)
                if x:
                    sp[n] = x
                q = strict_agree(rows[n], v)
                st[0 if q else 1 if q is False else 2] += 1
        res[v] = (k, sp, st)
    lines = ["| arm | agents calling a cu2sycl tool | passes | median speed vs CUDA | geomean speed vs CUDA | "
             "failures | numeric check (agree / disagree / no result line) |", "|---|---|---|---|---|---|---|"]
    for v, lab in arms.items():
        k, sp, st = res[v]
        used = sum(1 for n in names if sess[v][n].get("mcp_calls"))
        fails = ", ".join(f"{c} {x}" for x, c in sorted(k.items()) if x != "PASS") or "–"
        lines.append(f"| {lab} | {used}/16 | {k.get('PASS', 0)}/16 | {md(list(sp.values()))} | "
                     f"{g(list(sp.values()))} | {fails} | {' / '.join(map(str, st))} |")
    both = [n for n in names if n in res["agentmcp"][1] and n in res["agentmcp2"][1]]
    lines += ["", f"On the {len(both)} programs where both pass (same run): "
              + ", ".join(f"{arms[v].split(',')[1].strip()} median {md([res[v][1][n] for n in both])}, "
                          f"geomean {g([res[v][1][n] for n in both])}" for v in arms) + ".", "",
              "| arm | agent wall time (median / total) | tokens (median / total) | tool calls (median) | "
              "compiler calls (median / max) |", "|---|---|---|---|---|"]
    for v, lab in arms.items():
        S = [sess[v][n] for n in names]
        w, t = [x["wall_s"] for x in S], [x["tokens"] for x in S]
        lines.append(f"| {lab} | {hec.median(w) / 60:.1f} / {sum(w) / 60:.0f} min | {hec.median(t):,.0f} / {sum(t):,} | "
                     f"{hec.median([x['tool_calls'] for x in S]):.0f} | {hec.median([x['compiles'] for x in S]):.0f} / "
                     f"{max(x['compiles'] for x in S)} |")
    op = sum(fail_kind(old.get(n, {}), "agentmcp") == "PASS" for n in names)
    lines += ["", f"Reference: the earlier run of the same `agentmcp` binaries passed {op}/16."]
    print("\n".join(lines))


# ------------------------------------------------------------------ final evaluation (Amendments 3-4)
def cmd_final(a) -> None:
    """Aggregates-only markdown for the final evaluation (fresh held-out set, cu2sycl-mcp 200f685)."""
    F = SETS["final"]
    g = lambda xs: f"{hec.geomean(xs):.3f}×" if xs else "–"
    md = lambda xs: f"{hec.median(xs):.3f}×" if xs else "–"
    ovr = json.loads((HERE / "rule_overrides.json").read_text()).get("final", {})
    data = json.loads(F["results"].read_text())
    s = summarize(F, {r["name"]: r for r in data["benchmarks"]}, ovr)
    sess = json.loads(F["sessions"].read_text())
    tt = json.loads(F["times"].read_text())
    lines = _agg_lines(F, s)
    arms_all = ["cu2sycl"] + F["arms"]
    common = [x for x in s["per"].values() if all(x[v].get("speed") for v in arms_all)]
    lines += ["", f"On the **{len(common)}** programs where cu2sycl and all three agent arms pass:", "",
              "| variant | median vs CUDA | geomean vs CUDA | within ±10% of CUDA |", "|---|---|---|---|"]
    for v in arms_all:
        xs = [x[v]["speed"] for x in common]
        lines.append(f"| {LAB[v]} | {md(xs)} | {g(xs)} | {sum(0.9 <= y <= 1.1 for y in xs)}/{len(xs)} |")
    lines += ["", "| arm | agents calling a cu2sycl tool | agent wall time (median / total) | tokens (median / total) | "
              "tool calls (median) | compiler calls (median / max) |", "|---|---|---|---|---|---|"]
    for arm in F["arms"]:
        xs = [sess[arm][p["name"]] for p in programs(F) if p["name"] in sess.get(arm, {})]
        w = [x["wall_s"] for x in xs]; t = [x["tokens"] for x in xs]
        lines.append(f"| {LAB[arm]} | {sum(1 for x in xs if x['mcp_calls'])}/{len(xs)} | "
                     f"{hec.median(w) / 60:.1f} / {sum(w) / 60:.0f} min | {hec.median(t):,.0f} / {sum(t):,} | "
                     f"{hec.median([x['tool_calls'] for x in xs]):.0f} | "
                     f"{hec.median([x['compiles'] for x in xs]):.0f} / {max(x['compiles'] for x in xs)} |")
    lines.append(f"| cu2sycl alone | – | {hec.median(list(tt.values())):.1f} s / {sum(tt.values()):.0f} s (no model) "
                 "| – | – | – |")
    lines += ["", "| arm | ports shipping cu2sycl runtime headers | line share | kept of cu2sycl-written (total) | "
              "kept of cu2sycl-written (median port) |", "|---|---|---|---|---|"]
    for arm in F["arms"]:
        xs = [mcp_share(F, p["name"], arm) for p in programs(F) if (port_dir(F, arm, p["name"]) / "port.json").exists()]
        lines.append(f"| {LAB[arm]} | {sum(x['runtime_headers'] for x in xs)}/{len(xs)} | "
                     f"{sum(x['cu2sycl_lines'] for x in xs) / max(1, sum(x['lines'] for x in xs)):.0%} | "
                     f"{sum(x['kept'] for x in xs) / max(1, sum(x['written'] for x in xs)):.0%} | "
                     f"{hec.median([x['kept'] / max(1, x['written']) for x in xs]):.0%} |")
    print("\n".join(lines))
    # private per-program detail
    priv = ["| program | " + " | ".join(LAB[v] for v in s["variants"]) + " |", "|---|" + "---|" * len(s["variants"])]
    for n, x in s["per"].items():
        priv.append(f"| {n} | " + " | ".join(x[v]["status"] + (f" {x[v]['speed']:.2f}" if x[v].get("speed") else "")
                                              for v in s["variants"]) + " |")
    (PRIVATE / "final_detail.md").write_text("\n".join(priv) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("scratch", "prompt", "collect", "audit", "fmtcheck", "stage", "modal", "similarity"):
        p = sp.add_parser(name)
        p.add_argument("--set", choices=SETS, required=True)
        p.add_argument("--arm", choices=["agent", "agentmcp", "agentmcpt", "agentmcp2", "agentmcpt_old"], default="agent")
        if name in ("stage", "modal"):
            p.add_argument("--arms", help="comma list: stage/run only cuda + these arms (Amendment 2)")
            p.add_argument("--results", help="results file (default: the set's)")
        if name in ("scratch", "prompt", "collect"):
            p.add_argument("--scratch", required=True)
        if name == "prompt":
            p.add_argument("name")
        if name == "fmtcheck":
            p.add_argument("--verbose", action="store_true")
    sp.add_parser("amend2")
    sp.add_parser("final")
    p = sp.add_parser("report"); p.add_argument("--output"); p.add_argument("--preamble"); p.add_argument("--postamble")
    a = ap.parse_args()
    {"scratch": cmd_scratch, "prompt": cmd_prompt, "collect": cmd_collect, "audit": cmd_audit,
     "fmtcheck": cmd_fmtcheck, "similarity": cmd_similarity, "stage": cmd_stage, "modal": cmd_modal, "report": cmd_report,
     "amend2": cmd_amend2, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
