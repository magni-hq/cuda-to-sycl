"""LLM-kernel benchmark: stage, translate, report.

    python bench/llmk/llmk.py stage [--only a,b]      # copy sources + translate with cu2sycl
    python bench/llmk/llmk.py report                  # bench/results/llmk.json -> llmk.md

Each kernel lives in bench/llmk/<name>/ with a CUDA driver (main.cu) and a
kernel.json:

    {"sources": [{"repo": "vllm", "path": "csrc/layernorm_kernels.cu",
                  "dest": "vllm/layernorm_kernels.cu",
                  "strip": {"drop_includes": ["torch/", "ATen/"], "cut_from": "^void rms_norm\\("}}],
     "nvcc_flags": ["--expt-relaxed-constexpr"], "defines": ["-DFOO"], "includes": ["vllm"]}

Upstream files are copied byte for byte from the pinned clone (bench/llmk/
sources.json, clones under $LLMK_SRC, default ../llmk-src next to the repo).
The only change allowed is removing the PyTorch binding layer of a torch
extension: `drop_includes` removes #include lines of the listed header prefixes
and `cut_from` drops the file from the first line matching the regex (the host
wrappers that take torch::Tensor).  What was removed is recorded in
PROVENANCE.json next to the staged copy, with the sha256 of the original.
Kernel code is never edited.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE = HERE / "_stage"
RESULTS = ROOT / "bench" / "results" / "llmk.json"
SRC = Path(os.environ.get("LLMK_SRC", ROOT.parent / "llmk-src"))
if not SRC.exists():  # worktrees live in <repo>/.claude/worktrees/<name>
    for up in ROOT.parents:
        if (up / "llmk-src").exists():
            SRC = up / "llmk-src"
            break


def kernels() -> list[dict]:
    out = []
    for kj in sorted(HERE.glob("*/kernel.json")):
        k = json.loads(kj.read_text())
        k["name"] = kj.parent.name
        k["dir"] = kj.parent
        out.append(k)
    return out


def _strip(text: str, spec: dict) -> tuple[str, dict]:
    lines = text.splitlines(keepends=True)
    removed = {"includes": [], "cut_from_line": None, "cut_lines": 0}
    keep = []
    pre = tuple(spec.get("drop_includes", []))
    cut = re.compile(spec["cut_from"]) if spec.get("cut_from") else None
    for i, ln in enumerate(lines, 1):
        if cut and cut.search(ln):
            removed["cut_from_line"] = i
            removed["cut_lines"] = len(lines) - i + 1
            break
        m = re.match(r'\s*#\s*include\s*[<"]([^>"]+)[>"]', ln)
        if m and pre and m.group(1).startswith(pre):
            removed["includes"].append(f"{i}: {ln.strip()}")
            keep.append("\n")  # keep line numbers stable
            continue
        keep.append(ln)
    if cut and removed["cut_from_line"] is None:
        raise SystemExit(f"cut_from {spec['cut_from']!r} not found")
    if spec.get("drop_functions"):
        keep = _drop_functions(keep, spec["drop_functions"], removed)
    return "".join(keep), removed


def _drop_functions(lines: list[str], patterns: list[str], removed: dict) -> list[str]:
    """Blank whole top-level host wrapper functions (binding layer interleaved
    with kernels): from a line matching one of the regexes to the brace that
    closes the function body.  Line numbers stay stable."""
    rx = [re.compile(p) for p in patterns]
    out = list(lines)
    removed["dropped_functions"] = []
    i = 0
    while i < len(out):
        if any(r.search(out[i]) for r in rx):
            depth, opened, j = 0, False, i
            while j < len(out):
                code = re.sub(r'//.*$|"(?:\\.|[^"\\])*"', "", out[j])
                for ch in code:
                    if ch == "{":
                        depth += 1
                        opened = True
                    elif ch == "}":
                        depth -= 1
                if opened and depth == 0:
                    break
                j += 1
            if not opened:
                raise SystemExit(f"drop_functions: no body after line {i + 1}")
            removed["dropped_functions"].append(f"{i + 1}-{j + 1}: {out[i].strip()[:100]}")
            for k in range(i, j + 1):
                out[k] = "\n"
            i = j + 1
            continue
        i += 1
    if not removed["dropped_functions"]:
        raise SystemExit(f"drop_functions {patterns!r} matched nothing")
    return out


def _configure(text: str, defs: dict) -> str:
    """#cmakedefine VAR -> '#define VAR [value]' when VAR is in defs, else
    '/* #undef VAR */', as CMake's configure_file does."""
    def rep(m):
        var = m.group(1)
        if var in defs:
            v = defs[var]
            return f"#define {var}" + (f" {v}" if v not in (None, "", True) else "")
        return f"/* #undef {var} */"
    return re.sub(r"^#cmakedefine\s+(\w+).*$", rep, text, flags=re.M)


_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.M)


def _include_closure(root: Path, starts: list[str], incdirs: list[str]) -> set[str]:
    """Files under root reachable through #include from the start files (every
    #include line counts, whatever #if it sits in: a superset of what any
    configuration compiles).  Paths relative to root, '/'-separated."""
    seen: set[str] = set()
    todo = [s for s in starts if (root / s).is_file()]
    dirs = [root / d for d in incdirs] + [root]
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        p = root / rel
        for inc in _INCLUDE_RE.findall(p.read_text(encoding="utf-8", errors="replace")):
            for base in [p.parent, *dirs]:
                q = (base / inc).resolve()
                if q.is_file() and root.resolve() in q.parents:
                    todo.append(str(q.relative_to(root.resolve())).replace("\\", "/"))
                    break
    return seen


def _copy_sources(sources: list[dict], cdir: Path, srcs: dict) -> list[dict]:
    """Copy upstream files from the pinned clones into cdir; their provenance."""
    prov = []
    for s in sources:
        repo = srcs[s["repo"]]
        clone = SRC / s["repo"]
        head = subprocess.run(["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
        if head != repo["commit"]:
            raise SystemExit(f"{s['repo']}: clone at {head}, sources.json pins {repo['commit']}")
        paths = [s["path"]] if "path" in s else []
        for g in s.get("glob", []):
            paths += sorted(str(p.relative_to(clone)).replace("\\", "/") for p in clone.glob(g) if p.is_file())
        for rel in paths:
            orig = (clone / rel).read_bytes()
            dest = cdir / (s["dest"] if "dest" in s else f"{s['repo']}/{rel}")
            if "dest_dir" in s:
                sp = s.get("strip_prefix")
                dest = cdir / s["dest_dir"] / (Path(rel).relative_to(sp) if sp else Path(rel))
            dest.parent.mkdir(parents=True, exist_ok=True)
            ent = {"repo": s["repo"], "commit": repo["commit"], "path": rel,
                   "sha256": hashlib.sha256(orig).hexdigest(), "staged_as": str(dest.relative_to(cdir))}
            if "configure" in s:  # CMake configure_file(): generated headers such as cmake_macros.h
                text = _configure(orig.decode("utf-8"), s["configure"])
                dest.write_text(text, encoding="utf-8", newline="")
                ent["configured"] = s["configure"]
            elif s.get("strip"):
                text, removed = _strip(orig.decode("utf-8"), s["strip"])
                dest.write_text(text, encoding="utf-8", newline="")
                ent["removed"] = removed
            else:
                dest.write_bytes(orig)
            prov.append(ent)
    return prov


def stage_one(k: dict, srcs: dict) -> Path:
    n = k["name"]
    cdir = STAGE / f"{n}-cuda"
    if cdir.exists():
        shutil.rmtree(cdir)
    cdir.mkdir(parents=True)
    for p in k["dir"].rglob("*"):  # driver + driver-side shims (subdirectories kept)
        if p.is_file() and p.name != "kernel.json":
            (cdir / p.relative_to(k["dir"])).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, cdir / p.relative_to(k["dir"]))
    shutil.copytree(HERE / "common", cdir / "common")
    prov = _copy_sources(k.get("sources", []), cdir, srcs)
    if k.get("prune_unreachable"):
        kept = _include_closure(cdir, ["main.cu", *k.get("units", [])], k.get("includes", []))
        staged = {e["staged_as"].replace("\\", "/") for e in prov}
        for p in list(cdir.rglob("*")):
            rel = str(p.relative_to(cdir)).replace("\\", "/")
            if p.is_file() and rel in staged and rel not in kept:
                p.unlink()
        prov = [e for e in prov if e["staged_as"].replace("\\", "/") in kept]
    (cdir / "PROVENANCE.json").write_text(json.dumps(prov, indent=1) + "\n")
    return cdir


def stage_toolchain(k: dict, cdir: Path, srcs: dict) -> None:
    """CUDA-toolchain headers the upstream project builds against instead of
    the CUDA toolkit's own copy (FlashInfer compiles with the CCCL it pins as a
    submodule).  They belong to the nvcc toolchain, not to the kernel, so they
    are staged into the CUDA build only, after translation, and put on its
    include path ahead of the toolkit with "nvcc_includes"."""
    if not k.get("toolchain_sources"):
        return
    prov = _copy_sources(k["toolchain_sources"], cdir, srcs)
    summary: dict[tuple, int] = {}
    for e in prov:
        summary[(e["repo"], e["commit"])] = summary.get((e["repo"], e["commit"]), 0) + 1
    (cdir / "PROVENANCE.toolchain.json").write_text(json.dumps(
        [{"repo": r, "commit": c, "files": n} for (r, c), n in summary.items()], indent=1) + "\n")


def translate_argv(k: dict, cdir: Path, out: Path, report: Path, python: str = sys.executable) -> list[str]:
    return [python, "-m", "cu2sycl", str(cdir), "-o", str(out), "-q",
            "--cuda-arch", str(k.get("cuda_arch", 890)), "--report", str(report), *k.get("cu2sycl_args", [])]


def finish_translation(cdir: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for p in cdir.rglob("*"):  # non-source files (provenance, data) next to the translation
        rel = p.relative_to(cdir)
        if p.is_file() and not (out / rel).exists() and p.suffix not in (".cu", ".cuh"):
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out / rel)


def translate_one(k: dict, cdir: Path) -> dict:
    n = k["name"]
    out = STAGE / f"{n}-cu2sycl"
    if out.exists():
        shutil.rmtree(out)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run(translate_argv(k, cdir, out, STAGE / f"{n}.report.json"),
                       env=env, capture_output=True, text=True, timeout=3600)
    finish_translation(cdir, out)
    return {"rc": r.returncode, "log": (r.stdout + r.stderr)[-4000:]}


def build_commands(k: dict) -> dict[str, str]:
    n = k["name"]
    inc = " ".join(f"-I{x}" for x in k.get("includes", []))
    nvinc = " ".join(f"-I{x}" for x in k.get("nvcc_includes", []))
    defs = " ".join(k.get("defines", []))
    ldf = " ".join(k.get("ldflags", []))
    nv = " ".join(k.get("nvcc_flags", []))
    sy = " ".join(k.get("sycl_flags", []) + os.environ.get("LLMK_SYCL_EXTRA", "").split())  # env: experiments only
    nvcc = f"nvcc -O3 -std=c++17 -w -arch=sm_$CU2SYCL_SM -lineinfo {nv} {nvinc} {inc} {defs}"
    sycl = f"$CU2SYCL_SYCLCXX $SYCL_CUDA_FLAGS -O3 -std=c++17 -w -Iinclude {sy} {inc} {defs}"
    # DPC++ compiles device code at link time, one module after another unless told
    # to use the cores (nvcc compiles it per translation unit, in the parallel jobs)
    plink = "-fsycl-max-parallel-link-jobs=$(nproc)"
    units = k.get("units", [])
    if not units:
        return {"cuda": f"cd {n}-cuda && {nvcc} main.cu -o main {ldf}",
                "cu2sycl": f"cd {n}-cu2sycl && {sycl} {plink} main.cpp -o main {ldf}"}
    # separately compiled translation units (as upstream builds them), in parallel, then linked

    def par(compiler, srcs, ext):
        objs = [f"u{i}.o" for i in range(len(srcs))]
        jobs = " ".join(f"( {compiler} -c {s} -o {o} || echo FAIL > {o}.fail ) &" for s, o in zip(srcs, objs))
        return f"{{ {jobs} wait; }} && ! ls *.o.fail >/dev/null 2>&1 && {compiler.split()[0]} " + \
               ("" if ext == "cu" else f"$SYCL_CUDA_FLAGS {plink} ") + f"{' '.join(objs)} -o main {ldf}"
    cu = ["main.cu", *units]
    cpp = [re.sub(r"\.cu$", ".cpp", s) for s in cu]
    return {"cuda": f"cd {n}-cuda && rm -f *.o *.o.fail && " + par(nvcc, cu, "cu"),
            "cu2sycl": f"cd {n}-cu2sycl && rm -f *.o *.o.fail && " + par(sycl, cpp, "cpp")}


LINE_RE = re.compile(r"^LLMK case=(\S+) us=([\d.eE+-]+|nan|inf) err=(\S+) ok=(\d)(?: stream_us=([\d.eE+-]+))?")


def parse(out: str) -> dict[str, dict]:
    res = {}
    for ln in out.splitlines():
        m = LINE_RE.match(ln.strip())
        if m:
            res[m.group(1)] = {"us": float(m.group(2)), "err": m.group(3), "ok": m.group(4) == "1",
                               "stream_us": float(m.group(5)) if m.group(5) else None}
    return res


def cmd_stage(a) -> None:
    srcs = json.loads((HERE / "sources.json").read_text())
    want = set(a.only.split(",")) if a.only else None
    STAGE.mkdir(exist_ok=True)
    log = {}
    for k in kernels():
        if want and k["name"] not in want:
            continue
        cdir = stage_one(k, srcs)
        t = translate_one(k, cdir)
        stage_toolchain(k, cdir, srcs)
        log[k["name"]] = t
        print(f"{k['name']}: translate rc={t['rc']}" + ("" if t["rc"] == 0 else "\n" + t["log"]))
    (STAGE / "translate.json").write_text(json.dumps(log, indent=1))


def geomean(xs):
    import math
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def cmd_report(a) -> None:
    res = json.loads(Path(a.input).read_text())
    notes = {k["name"]: k.get("baseline_note", "") for k in kernels()}
    rows = ["| kernel | case | pass | CUDA µs | cu2sycl µs | ratio | CUDA stream µs | cu2sycl stream µs | stream ratio |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    per_kernel, excluded = [], []
    all_dev, all_str = [], []
    for k in res["kernels"]:
        c = k.get("cuda", {}).get("cases", {})
        s = k.get("cu2sycl", {}).get("cases", {})
        dev, strm, passed, total = [], [], 0, 0
        if not c:
            rows.append(f"| {k['name']} | – | CUDA: {k.get('cuda', {}).get('status', 'n/a')} | | | |")
        for case, cv in c.items():
            sv = s.get(case)
            if not cv["ok"]:  # no valid baseline: neither counted nor timed against
                why = "no valid baseline: the nvcc build fails the CPU-reference check"
                excluded.append((k["name"], case, why + (f"; {notes[k['name']]}" if notes.get(k["name"]) else "")))
            elif not cv["us"] > 0:
                excluded.append((k["name"], case, "correctness-only case: the driver checks it but does not time it"))
            if sv is None:
                rows.append(f"| {k['name']} | {case} | ✗ ({k.get('cu2sycl', {}).get('status', 'missing')}) | "
                            f"{cv['us']:.2f} | – | – |")
                if cv["ok"]:
                    total += 1
                continue
            r = cv["us"] / sv["us"] if sv["us"] > 0 else float("nan")
            cs, ss = cv.get("stream_us"), sv.get("stream_us")
            sr = f"{cs / ss:.3f}" if cs and ss else "–"
            rows.append(f"| {k['name']} | {case} | {'✓' if sv['ok'] else '✗'}{'' if cv['ok'] else ' (CUDA ✗)'} | "
                        f"{cv['us']:.2f} | {sv['us']:.2f} | {r:.3f} | {cs or 0:.2f} | {ss or 0:.2f} | {sr} |")
            if not cv["ok"]:
                continue
            total += 1
            passed += bool(sv["ok"])
            if sv["ok"] and cv["us"] > 0 and sv["us"] > 0:
                dev.append(r)
                if cs and ss:
                    strm.append(cs / ss)
        all_dev += dev
        all_str += strm
        per_kernel.append((k["name"], passed, total, dev, strm))

    def gw(xs):
        return (f"{geomean(xs):.3f}", f"{min(xs):.3f}") if xs else ("–", "–")

    summ = ["| kernel | cases passed | device geomean | device worst | stream geomean | stream worst |",
            "|---|---|---:|---:|---:|---:|"]
    for n, p, t, dev, strm in per_kernel:
        summ.append(f"| {n} | {p}/{t} | {' | '.join(gw(dev))} | {' | '.join(gw(strm))} |")
    summ.append(f"| **all** | {sum(x[1] for x in per_kernel)}/{sum(x[2] for x in per_kernel)} | "
                f"{' | '.join(gw(all_dev))} | {' | '.join(gw(all_str))} |")
    exc = ["| kernel | case | reason |", "|---|---|---|"] + [f"| {n} | {c} | {w} |" for n, c, w in excluded]
    md = [f"# LLM kernels through cu2sycl ({res.get('gpu', '?')})", "",
          "Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Device time: a batch of "
          "launches enqueued behind a busy kernel, so the GPU runs them back to back (host submission excluded, as "
          "with CUDA graphs); stream time: the same batch on an idle GPU (includes per-launch host submission). "
          "Median of 25 batches per case; variants run back to back in one container, order alternating per "
          "round (best round kept). Pass = the cu2sycl result matches the driver's CPU reference; "
          "'(CUDA ✗)' marks cases where the nvcc build itself fails that check. Geomeans and worst cases cover the "
          "timed cases that pass in both builds; a case cu2sycl fails counts against 'cases passed'. Every case left "
          "out of the counts is listed under 'Excluded cases' with its reason.", "", *summ, "",
          "## Excluded cases", "", *(exc if excluded else ["None."]), "", "## Per case", "", *rows, ""]
    Path(a.output).write_text("\n".join(md), encoding="utf-8", newline="\n")
    print("\n".join(summ))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("stage")
    s.add_argument("--only", default="")
    r = sp.add_parser("report")
    r.add_argument("--input", default=str(RESULTS))
    r.add_argument("--output", default=str(RESULTS.with_suffix(".md")))
    a = ap.parse_args()
    {"stage": cmd_stage, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
