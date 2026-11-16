"""HeCBench comparison: CUDA (nvcc) vs native SYCL (HeCBench's own hand-written
port) vs cu2sycl(CUDA version), on the same GPU.

HeCBench (https://github.com/zjin-lcf/HeCBench) ships every benchmark as
independent hand-written CUDA and SYCL programs that print identical result and
timing lines, which makes it a direct "translated vs written-in-SYCL" test.

    python bench/hecbench/hec.py prepare --hec /path/to/HeCBench/src
    python bench/hecbench/hec.py local            # CPU compile check of cu2sycl output (WSL)
    modal run bench/hecbench/hec_modal.py         # build (CPU) + run (GPU), writes results
    python bench/hecbench/hec.py report           # tables from bench/results/hecbench.json

Staging lives in bench/hecbench/_work (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
WORK = HERE / "_work"
# overridable so other drivers (bench/agentport) can reuse hec_modal.py on their own staging
STAGE = Path(os.environ.get("CU2SYCL_HEC_STAGE", WORK / "src"))
SUITE = Path(os.environ.get("CU2SYCL_HEC_SUITE", HERE / "suite.json"))
RESULTS = ROOT / "bench" / "results" / "hecbench.json"

# Library / feature dependencies that are out of scope for a source translator
# (they need cuBLAS/oneMKL-style library mapping, textures, PTX, ...).
EXCLUDE_RE = re.compile(
    r"cublas|thrust|cub/|cub::|curand|cufft|cusparse|cusolver|nvrtc|cudnn|nvml|cuda_fp16|cuda_bf16|"
    r"__half|__nv_bfloat|asm\s*\(|asm volatile|tex[123]D|cudaTexture|cudaArray|this_grid|wmma|"
    r"cuda::|<cuda/|cudaGraph|cudaLaunchCooperative|cudaMallocAsync|nvcuda|"
    r"cudaOccupancy|clock64|__nanosleep|"
    r"mpi.h|PeerAccess|nccl"
)
DATA_RE = re.compile(r"\.\./|\$\(|\.(txt|bin|dat|csv|bmp|ppm|pgm|raw|gz|graph|egr|mtx|jpg|png|in|xyz|obj|pdb)\b|^\s*$")
SRC_EXT = {".cu", ".cuh", ".h", ".hpp", ".cpp", ".c", ".inc", ".inl"}


# --------------------------------------------------------------------------- makefile parsing
def _mk_text(mk: Path) -> str:
    return re.sub(r"\\\n", " ", mk.read_text(errors="replace"))


def _mk_var(text: str, name: str) -> str:
    m = re.search(rf"^{name}\s*[:+]?=\s*(.*)$", text, re.M)
    return m.group(1).strip() if m else ""


def _run_args(text: str) -> str | None:
    m = re.search(r"^run\s*:.*\n((?:\t.*\n?)+)", text, re.M)
    if not m:
        return None
    lines = [l.strip() for l in m.group(1).splitlines() if l.strip()]
    if len(lines) != 1:
        return None
    l = lines[0]
    l = l.replace("$(LAUNCHER)", "").strip()
    if not l.startswith("./$(program)"):
        return None
    return l[len("./$(program)"):].strip()


def _flags(text: str) -> list[str]:
    """-I/-D flags from the standard CFLAGS block (unconditional part)."""
    head = text.split("ifeq", 1)[0]
    out = []
    for line in head.splitlines():
        if re.match(r"\s*(CFLAGS|CXXFLAGS)\s*[:+]?=", line):
            out += re.findall(r"(-[ID]\S+|--expt-relaxed-constexpr|--extended-lambda|--expt-extended-lambda|-rdc=true)", line)
    return [f for f in out if "$(" not in f]


def _ldflags(text: str) -> list[str]:
    head = text.split("ifeq", 1)[0]
    v = _mk_var(head, "LDFLAGS")
    return [f for f in v.split() if f.startswith("-l") and f in ("-lm", "-lpthread")]


# --------------------------------------------------------------------------- selection
def select(hec: Path) -> list[dict]:
    suite = []
    for cdir in sorted(hec.glob("*-cuda")):
        name = cdir.name[:-5]
        sdir = hec / f"{name}-sycl"
        cmk, smk = cdir / "Makefile", sdir / "Makefile"
        if not (sdir.is_dir() and cmk.is_file() and smk.is_file()):
            continue
        ct, st = _mk_text(cmk), _mk_text(smk)
        args = _run_args(ct)
        if args is None or _run_args(st) != args or (args and DATA_RE.search(args)):
            continue
        csrc = _mk_var(ct, "source").split()
        ssrc = _mk_var(st, "source").split()
        if not csrc or not ssrc or any("/" in s or "$(" in s for s in csrc + ssrc):
            continue
        files = [p for p in cdir.iterdir() if p.suffix in SRC_EXT]
        text = "\n".join(p.read_text(errors="replace") for p in files)
        if EXCLUDE_RE.search(text) or "pass" not in text.lower():
            continue
        if any(p.stat().st_size > 2_000_000 for p in cdir.iterdir() if p.is_file()):
            continue
        # sibling directories pulled in via -I../x or #include "../x/..."
        deps = sorted(set(re.findall(r"\.\./([\w.+-]+)", st + ct + text)) - {cdir.name, sdir.name})
        if any(not (hec / d).is_dir() for d in deps):
            continue
        suite.append({
            "name": name, "args": args,
            "cuda_sources": csrc, "sycl_sources": ssrc,
            "cuda_flags": _flags(ct), "sycl_flags": _flags(st),
            "ldflags": sorted(set(_ldflags(ct) + _ldflags(st))),
            "deps": deps,
        })
    return suite


def _copy_dir(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.o", "main", ".git"))


def cmd_prepare(a) -> None:
    hec = Path(a.hec).resolve()
    suite = select(hec)
    if a.only:
        keep = set(a.only.split(","))
        suite = [b for b in suite if b["name"] in keep]
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    for b in suite:
        for d in {f"{b['name']}-cuda", f"{b['name']}-sycl", *b["deps"]}:
            if not (STAGE / d).exists():
                _copy_dir(hec / d, STAGE / d)
    rev = subprocess.run(["git", "-C", str(hec), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    SUITE.write_text(json.dumps({"hecbench_commit": rev, "benchmarks": suite}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"selected {len(suite)} benchmarks (HeCBench {rev[:10]}); staged in {STAGE}")
    cmd_translate(a)


def cmd_translate(a) -> None:
    suite = json.loads(SUITE.read_text())["benchmarks"]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    bad = 0
    for b in suite:
        src = STAGE / f"{b['name']}-cuda"
        out = STAGE / f"{b['name']}-cu2sycl"
        if out.exists():
            shutil.rmtree(out)
        extra = ["--warp", "fast", "--index-type", "native"] if getattr(a, "fast", False) else []
        r = subprocess.run([sys.executable, "-m", "cu2sycl", str(src), "-o", str(out), "-q",
                            "--report", str(WORK / f"{b['name']}.report.json"), *extra],
                           env=env, capture_output=True, text=True, timeout=120)
        # keep non-source files (inputs, headers we did not touch) next to the translation
        out.mkdir(parents=True, exist_ok=True)
        for p in src.rglob("*"):
            rel = p.relative_to(src)
            if p.is_file() and not (out / rel).exists() and p.suffix not in (".cu", ".cuh") \
                    and p.name not in ("Makefile", "CMakeLists.txt"):
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, out / rel)
        if r.returncode:
            bad += 1
            print(f"[translate-error] {b['name']}: {r.stderr.strip()[:300]}")
    print(f"translated {len(suite)} benchmarks, {bad} with errors")


# --------------------------------------------------------------------------- build / run scripts
def _cu2sycl_sources(b: dict) -> list[str]:
    return [re.sub(r"\.cu$", ".cpp", s) for s in b["cuda_sources"]]


def build_commands(b: dict, target: str) -> dict[str, str]:
    """Shell commands (run from the staging root) that build each variant to
    <variant-dir>/main.  target: 'gpu' (nvptx, Modal) or 'cpu' (spir64, WSL)."""
    n = b["name"]
    sy = "$SYCL_CUDA_FLAGS" if target == "gpu" else "-fsycl"
    ld = " ".join(b["ldflags"])
    cmds = {
        "cu2sycl": f"cd {n}-cu2sycl && $CU2SYCL_SYCLCXX {sy} -O3 -std=c++17 -w -Iinclude "
                   f"{' '.join(x for x in b['cuda_flags'] if x[:2] in ('-I', '-D'))} {' '.join(_cu2sycl_sources(b))} -o main {ld}",
        "sycl": f"cd {n}-sycl && $CU2SYCL_SYCLCXX {sy} -O3 -std=c++17 -w -DUSE_GPU "
                f"{' '.join(b['sycl_flags'])} {' '.join(b['sycl_sources'])} -o main {ld}",
    }
    for arm in ("agent", "agentmcp", "agentmcpt", "agentmcp2"):  # ports written by LLM agents (bench/agentport)
        port = STAGE / f"{n}-{arm}" / "port.json"
        if port.exists():
            pj = json.loads(port.read_text())
            cmds[arm] = (f"cd {n}-{arm} && $CU2SYCL_SYCLCXX {sy} -O3 -std=c++17 -w "
                         f"{' '.join(pj.get('flags', []))} {' '.join(pj['sources'])} -o main {ld}")
    if target == "gpu":
        cmds["cuda"] = (f"cd {n}-cuda && nvcc -O3 -std=c++17 -w -arch=sm_$CU2SYCL_SM "
                        f"{' '.join(b['cuda_flags'])} {' '.join(b['cuda_sources'])} -o main {ld}")
    return cmds


def cmd_local(a) -> None:
    """Compile (and optionally run, small) the cu2sycl translations for the CPU in WSL."""
    suite = json.loads(SUITE.read_text())["benchmarks"]
    if a.only:
        keep = set(a.only.split(","))
        suite = [b for b in suite if b["name"] in keep]
    lines = ["#!/usr/bin/env bash", "set -u", 'cd "$1"', "one() {"]
    lines.append('  case "$1" in')
    for b in suite:
        c = build_commands(b, "cpu")["cu2sycl"]
        lines.append(f"  {b['name']}) ( {c} ) > {b['name']}-cu2sycl/build.log 2>&1; "
                     f"echo $? > {b['name']}-cu2sycl/build.rc ;;")
    lines += ["  esac", "}", "export -f one",
              f"printf '%s\\n' {' '.join(b['name'] for b in suite)} | xargs -P {a.jobs} -I{{}} bash -c 'one \"$@\"' _ {{}}",
              "echo LOCAL_DONE"]
    sh = WORK / "local_build.sh"
    sh.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    sys.path.insert(0, str(ROOT / "tests"))
    from test_programs import _in_toolchain, _to_wsl  # reuse the WSL plumbing
    r = _in_toolchain(f"bash '{_to_wsl(sh)}' '{_to_wsl(STAGE)}'", timeout=7200)
    if "LOCAL_DONE" not in r.stdout:
        sys.exit(f"local build driver failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    ok, fail = [], []
    for b in suite:
        d = STAGE / f"{b['name']}-cu2sycl"
        rc = (d / "build.rc").read_text().strip() if (d / "build.rc").exists() else "?"
        (ok if rc == "0" else fail).append(b["name"])
    summary = {"ok": ok, "fail": fail}
    (WORK / "local_status.json").write_text(json.dumps(summary, indent=1))
    print(f"cu2sycl CPU compile: {len(ok)}/{len(suite)} ok")
    for n in fail:
        log = (STAGE / f"{n}-cu2sycl" / "build.log").read_text(errors="replace")
        errs = [l for l in log.splitlines() if "error" in l][:3]
        print(f"  FAIL {n}: " + " | ".join(e.strip()[:220] for e in errs))


# --------------------------------------------------------------------------- output parsing
TIME_RE = re.compile(
    r"(?i)^(?P<label>[^\n]*?(?:time|elapsed|duration|throughput|bandwidth|gflop|gb/s)[^\n]*?)"
    r"(?P<val>[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*(?P<unit>\(?\s*[a-zA-Z/%]*\)?)")


HOST_TIMER_RE = re.compile(r"(?i)\bcpu\b|serial time|host execution time|host time")


def parse_metrics(out: str) -> dict[str, float]:
    """Timing lines -> {normalized label: value}.  Labels are the line text with
    numbers stripped, so the same printf in CUDA and SYCL lines up.  Timers of
    the programs' CPU reference code are skipped: they compare host compilers,
    not GPU code."""
    res: dict[str, float] = {}
    for line in out.splitlines():
        m = TIME_RE.search(line.strip())
        if not m or HOST_TIMER_RE.search(line):
            continue
        label = re.sub(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?", "#", line.strip()).lower()
        label = re.sub(r"\s+", " ", label)
        label = re.sub(r"\b(cuda|sycl|gpu|device|kernel)s?\b", "", label).strip()
        try:
            v = float(m.group("val"))
        except ValueError:
            continue
        if v <= 0 or math.isinf(v):
            continue
        key, i = label, 2
        while key in res:
            key, i = f"{label}#{i}", i + 1
        res[key] = v
    return res


def higher_is_better(label: str) -> bool:
    return bool(re.search(r"(?i)throughput|bandwidth|gflop|gb/s|gbytes|/s\b|ops", label))


FAIL_RE = re.compile(r"(?i)\b(fail|failed|failure|mismatch|incorrect|wrong)\b|error opening|cannot be opened|"
                     r"illegal|aborted|terminate called|segmentation|"
                     r"(?:^|\n)\s*usage:|invalid (?:infile|input|argument)")
PASS_RE = re.compile(r"(?i)\b(pass|passed|success|successful|correct|ok)\b")


def passed(out: str, rc: int) -> bool:
    """Stand-alone verdict (used before the CUDA reference is known)."""
    return rc == 0 and not FAIL_RE.search(out)


def verdict(row: dict, v: str) -> bool:
    """A variant passes when it finishes, reports no failure, exits like the
    CUDA program, and prints a success line if the CUDA program did."""
    x, c = row.get(v, {}), row.get("cuda", {})
    if not x.get("built") or "output" not in x or x.get("timed_out"):
        return False
    out = x.get("output", "")
    if FAIL_RE.search(out):
        return False
    rcs = x.get("rc")
    rc_ref = (c.get("rc") or [0])[0]
    if rcs is not None and any(r != rc_ref for r in rcs):
        return False
    if rcs is None and not x.get("passed") and not PASS_RE.search(out):
        return False
    if v != "cuda" and PASS_RE.search(c.get("output", "")) and not PASS_RE.search(out):
        return False
    if v != "cuda" and not _same_checksums(c.get("output", ""), out):
        return False
    return True


CHECK_RE = re.compile(r"(?i)\b(checksum|check ?sum|digest)\b.*")
NUM_RE = re.compile(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")


def _same_checksums(ref: str, out: str) -> bool:
    """Programs that print a checksum instead of PASS/FAIL must print the
    CUDA program's checksums (to a relative 1e-3)."""
    a = [NUM_RE.findall(m.group(0)) for m in CHECK_RE.finditer(ref)]
    b = [NUM_RE.findall(m.group(0)) for m in CHECK_RE.finditer(out)]
    if not a or len(a) != len(b):
        return True
    for xs, ys in zip(a, b):
        for x, y in zip(xs, ys):
            x, y = float(x), float(y)
            if abs(x - y) > 1e-3 * max(abs(x), abs(y), 1e-9) and abs(x - y) > 1e-6:
                return False
    return True


# --------------------------------------------------------------------------- report
def ratio(base: dict, other: dict) -> float | None:
    """geomean over shared metrics of other-speed / base-speed (>1 = other faster)."""
    logs = []
    for k, v in base.items():
        if HOST_TIMER_RE.search(k):
            continue
        if k in other and other[k] > 0:
            r = (other[k] / v) if higher_is_better(k) else (v / other[k])
            logs.append(math.log(r))
    return math.exp(sum(logs) / len(logs)) if logs else None


def geomean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def compare(row: dict, base: str, other: str) -> tuple[float | None, str]:
    """(speed ratio other/base, how): from the programs' own timing lines when
    both print matching ones, else from whole-program wall time."""
    b, o = row.get(base, {}), row.get(other, {})
    if not (verdict(row, base) and verdict(row, other)):
        return None, ""
    r = ratio(b.get("metrics", {}), o.get("metrics", {}))
    if r is not None:
        return r, "timer"
    if b.get("wall_s") and o.get("wall_s"):
        return b["wall_s"] / o["wall_s"], "wall"
    return None, ""


def cmd_report(a) -> None:
    data = json.loads(Path(a.input or RESULTS).read_text())
    rows = sorted(data["benchmarks"], key=lambda r: r["name"])
    V = ["cuda", "sycl", "cu2sycl"]
    cnt = {v: {"build": 0, "pass": 0} for v in V}
    table = ["| benchmark | cuda | native SYCL | cu2sycl | SYCL / CUDA | cu2sycl / CUDA | cu2sycl / SYCL |",
             "|---|---|---|---|---|---|---|"]
    trip = []
    for row in rows:
        st = {}
        for v in V:
            x = row.get(v, {})
            st[v] = "no-build"
            if x.get("built"):
                cnt[v]["build"] += 1
                ok = verdict(row, v)
                st[v] = "PASS" if ok else ("TIMEOUT" if x.get("timed_out") else "FAIL")
                cnt[v]["pass"] += ok
        (a1, h1), (a2, h2), (a3, h3) = compare(row, "cuda", "sycl"), compare(row, "cuda", "cu2sycl"),             compare(row, "sycl", "cu2sycl")
        if a1 and a2 and a3:
            trip.append((row["name"], a1, a2, a3, h3))
        f = lambda x, h: (f"{x:.2f}" + ("†" if h == "wall" else "")) if x else "–"
        table.append(f"| {row['name']} | {st['cuda']} | {st['sycl']} | {st['cu2sycl']} | {f(a1, h1)} | "
                     f"{f(a2, h2)} | {f(a3, h3)} |")
    n = len(rows)
    g = lambda xs: f"{geomean(xs):.3f}" if geomean(xs) else "–"
    c2s = [t[3] for t in trip]
    lines = [f"# HeCBench: CUDA vs native SYCL vs cu2sycl ({data.get('gpu', '?')})", "",
             f"HeCBench commit `{data.get('hecbench_commit', '?')[:10]}`; {n} benchmarks selected "
             f"(self-contained, no CUDA libraries, no input files). Each benchmark's CUDA program was "
             "compiled with nvcc; HeCBench's hand-written SYCL port and the cu2sycl translation of the "
             f"CUDA program were compiled with DPC++ for the same GPU. All three variants of a benchmark run "
             f"back to back in the same container; best of {data.get('rounds', '?')} interleaved rounds (one round "
             "for programs over 30 s).", "",
             "Hosts: " + ", ".join(sorted({r.get("gpu", data.get("gpu", "?")) for r in rows})) + ".", "",
             "| variant | builds | passes |", "|---|---|---|"]
    for v, lab in zip(V, ["CUDA (nvcc)", "native SYCL (HeCBench port)", "cu2sycl (from the CUDA program)"]):
        lines.append(f"| {lab} | {cnt[v]['build']}/{n} | {cnt[v]['pass']}/{n} |")
    lines += ["", f"On the **{len(trip)}** benchmarks where all three pass (geomean speed, higher = faster):", "",
              "| | vs CUDA | vs native SYCL |", "|---|---|---|",
              f"| native SYCL | {g([t[1] for t in trip])}× | 1 |",
              f"| cu2sycl | {g([t[2] for t in trip])}× | {g(c2s)}× |", "",
              f"Median speed vs CUDA: native SYCL {median([t[1] for t in trip]):.3f}×, cu2sycl "
              f"{median([t[2] for t in trip]):.3f}×. cu2sycl is within ±10% of CUDA on "
              f"{sum(0.9 <= t[2] <= 1.1 for t in trip)}, slower on {sum(t[2] < 0.9 for t in trip)}, faster on "
              f"{sum(t[2] > 1.1 for t in trip)}; counting nothing above 1.1× (every win capped), the geomean is "
              f"{g([min(t[2], 1.1) for t in trip])}×.", "",
              f"cu2sycl vs native SYCL: faster on {sum(x > 1.03 for x in c2s)}, within ±3% on "
              f"{sum(abs(x - 1) <= 0.03 for x in c2s)}, slower on {sum(x < 0.97 for x in c2s)}.", "",
              "Ratios come from the timing lines each program prints (kernel / region timers); "
              "† marks programs without comparable timer output, where whole-process wall time is used.", ""]
    worst = sorted(trip, key=lambda t: t[3])[:15]
    lines += ["### Largest cu2sycl deficits vs native SYCL", "",
              "| benchmark | cu2sycl / SYCL | cu2sycl / CUDA |", "|---|---|---|"]
    lines += [f"| {t[0]} | {t[3]:.2f} | {t[2]:.2f} |" for t in worst]
    lines += ["", "### All benchmarks", ""] + table
    out = Path(a.output or RESULTS.with_suffix(".md"))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines[:22]))


def median(xs):
    xs = sorted(x for x in xs if x)
    if not xs:
        return float("nan")
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


GPU_PRICE_NOTE = "L4, A10G, A100, H100, L40S, T4"


def summarize(path: Path) -> dict:
    data = json.loads(path.read_text())
    rows = data["benchmarks"]
    trip = []
    for r in rows:
        a2, _ = compare(r, "cuda", "cu2sycl")
        a1, _ = compare(r, "cuda", "sycl")
        if a1 and a2 and verdict(r, "sycl"):
            trip.append((a1, a2))
    out = {"gpu": data.get("gpu", "?"), "n": len(rows), "trip": len(trip)}
    for v in ("cuda", "sycl", "cu2sycl"):
        out[v + "_pass"] = sum(verdict(r, v) for r in rows)
    out["sycl_geo"], out["c2s_geo"] = geomean([t[0] for t in trip]), geomean([t[1] for t in trip])
    out["sycl_med"], out["c2s_med"] = median([t[0] for t in trip]), median([t[1] for t in trip])
    out["c2s_within10"] = sum(0.9 <= t[1] <= 1.1 for t in trip)
    out["c2s_capped"] = geomean([min(t[1], 1.1) for t in trip])
    return out


def cmd_gpus(a) -> None:
    """Run the same suite on several GPU types (one Modal run each, binaries
    built for each GPU's SM) and write a cross-GPU summary."""
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    for gpu in gpus:
        if a.summary_only:
            break
        env = dict(os.environ, CU2SYCL_MODAL_GPU=gpu, PYTHONIOENCODING="utf-8")
        cmd = [sys.executable, "-m", "modal", "run", str(HERE / "hec_modal.py") + "::main",
               "--shards", str(a.shards), "--rounds", str(a.rounds)]
        if a.only:
            cmd += ["--only", a.only]
        print(f"== {gpu}: {' '.join(cmd[3:])}", flush=True)
        log = WORK / f"modal_{gpu}.log"
        with open(log, "w", encoding="utf-8") as fh:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
    lines = ["# HeCBench across GPUs", "",
             "Same suite, translator and harness on each GPU type; every program's three variants run in "
             "one container. Speed is relative to CUDA on that GPU, over programs where all three pass.", "",
             "| GPU | CUDA passes | native SYCL passes | cu2sycl passes | all pass | native geomean | "
             "native median | cu2sycl geomean | cu2sycl median | cu2sycl capped at 1.1× | cu2sycl within ±10% |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for gpu in gpus:
        path = RESULTS.with_name("hecbench.json" if gpu == "L4" else f"hecbench_{gpu.replace('-', '_')}.json")
        if not path.exists():
            continue
        x = summarize(path)
        lines.append(f"| {x['gpu']} | {x['cuda_pass']}/{x['n']} | {x['sycl_pass']}/{x['n']} | "
                     f"{x['cu2sycl_pass']}/{x['n']} | {x['trip']} | {x['sycl_geo']:.3f}× | {x['sycl_med']:.3f}× | "
                     f"{x['c2s_geo']:.3f}× | {x['c2s_med']:.3f}× | {x['c2s_capped']:.3f}× | "
                     f"{x['c2s_within10']}/{x['trip']} |")
    out = RESULTS.with_name("hecbench_gpus.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare"); p.add_argument("--hec", required=True); p.add_argument("--only")
    p.add_argument("--fast", action="store_true")
    p = sp.add_parser("translate"); p.add_argument("--fast", action="store_true")
    p = sp.add_parser("local"); p.add_argument("--only"); p.add_argument("--jobs", type=int, default=8)
    p = sp.add_parser("report"); p.add_argument("--input"); p.add_argument("--output")
    p = sp.add_parser("gpus", help="run the suite on several GPU types and summarize")
    p.add_argument("--gpus", default="L4,A10G,A100"); p.add_argument("--only")
    p.add_argument("--shards", type=int, default=6); p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "translate": cmd_translate, "local": cmd_local, "report": cmd_report,
     "gpus": cmd_gpus}[a.cmd](a)


if __name__ == "__main__":
    main()
