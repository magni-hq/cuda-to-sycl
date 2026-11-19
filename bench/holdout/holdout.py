"""Sealed hold-out set: CUDA vs native SYCL vs cu2sycl on programs the
translator was never tuned on (see README.md for the evaluation policy).

    python bench/holdout/holdout.py prepare --hec /path/to/HeCBench/src
    python -m modal run bench/holdout/holdout_modal.py      # build (CPU) + run (GPU)
    python bench/holdout/holdout.py report                  # aggregate table only

Programs come from HeCBench but are disjoint from bench/hecbench/suite.json.
Most were left out of the main suite only because they read input files, take
Makefile-variable arguments, or print no PASS line; here their inputs are
staged and their arguments resolved by hand (HOLDOUT below).  Staging lives in
bench/holdout/_work (git-ignored).  The driver reuses bench/hecbench/hec.py
(Makefile parsing, translation, build commands, verdicts, speed ratios).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "bench" / "hecbench"))
import hec  # noqa: E402

WORK = HERE / "_work"
STAGE = WORK / "src"
MANIFEST = HERE / "manifest.json"
RESULTS = ROOT / "bench" / "results" / "holdout.json"
ORIGIN = "https://github.com/zjin-lcf/HeCBench"

# name -> overrides.  `args` is one command line valid from every variant
# directory (inputs are addressed as ../<dir>/file so all three variants read
# the same staged file).  Keys not given are derived from the Makefiles.
HOLDOUT: dict[str, dict] = {
    # --- programs that read input files / take Makefile-variable arguments
    "abacus": {"args": "100"},  # ITERS ?= 100
    "boxfilter": {"args": "../boxfilter-sycl/data/lenaRGB.ppm 10000",
                  "cuda_sources": ["main.cu", "../boxfilter-sycl/shrUtils.cpp",
                                   "../boxfilter-sycl/cmd_arg_reader.cpp", "../boxfilter-sycl/reference.cpp"]},
    "condor": {"args": "--nx 128 --ny 128 --nz 128 --nodes 512 --iters 1000 --warmup 1000"},
    "gc": {"args": "../mis-cuda/internet.egr 100"},
    "geodesic": {"args": "../geodesic-cuda/locations.txt 1000"},
    "gis": {"args": "3 288841 96 339700 100 8"},  # TABLES ROWS DIM SELECTED REPEAT MAX_RUN defaults
    "haversine": {"args": "../geodesic-cuda/locations.txt 100"},
    "inversek2j": {"args": "../inversek2j-sycl/coord_in.txt 100000"},
    "log2": {"args": "../log2-cuda/log2_parameters.config"},
    "medianfilter": {"args": "../medianfilter-sycl/data/SierrasRGB.ppm 1000",
                     "cuda_sources": ["main.cu", "../boxfilter-sycl/shrUtils.cpp", "MedianFilterHost.cpp"],
                     "sycl_sources": ["main.cpp", "../boxfilter-sycl/shrUtils.cpp",
                                      "../medianfilter-cuda/MedianFilterHost.cpp"]},
    "nms": {"args": "../nms-cuda/detections.txt output.txt 1000"},
    "quantBnB": {"args": "16777216 100"},  # the CUDA program's problem size for both
    "rsc": {"args": "-f ../rsc-cuda/input/vectors.csv -g 512"},
    "sptrsv": {"args": "../sptrsv-sycl/lp1.mtx 2000", "extract": ["sptrsv-sycl/lp1.mtx.tgz"],
               "cuda_sources": ["../sptrsv-sycl/main.cpp", "sptrsv_syncfree.cu"],
               "sycl_flags_add": ["-DWARP_SIZE=32"]},
    "tqs": {"args": "-f ../tqs-cuda/input/patternsNP100NB512FB25.txt"},
    "tsp": {"args": "../tsp-cuda/d493.tsp 24 100"},
    # --- self-contained programs that print timings but no PASS line
    **{n: {} for n in (
        "aobench aop atan2 black-scholes bonds cobahh collision colorwheel depixel distort doh eikonal "
        "extrema fdtd3d hausdorff heat hypterm lda libor lr lrn michalewicz ne particles rsbench "
        "rushlarsen simplemoc simpleSpmv thomas vmc zmddft").split()},
}


def _expand(text: str) -> str:
    """Substitute simple Makefile variables ($(SPATH), $(inc), ...) so -I/-D
    flags that go through a variable are kept."""
    defs = {}
    for m in re.finditer(r"^([A-Za-z_][A-Za-z0-9_]*)\s*[?:]?=\s*(.*)$", text, re.M):
        k = m.group(1)
        if k not in defs and k not in ("CFLAGS", "CXXFLAGS", "LDFLAGS", "CC", "obj", "source"):
            defs[k] = m.group(2).strip()
    for _ in range(3):
        text = re.sub(r"\$\((\w+)\)", lambda m: defs.get(m.group(1), m.group(0)), text)
    return text


def _resolve_source(d: Path, mk: str, s: str) -> str:
    """A `source` entry that is not in the program's directory: take the
    first prerequisite of its object rule (e.g. `main.o: ../x-cuda/main.cpp`)."""
    if (d / s).is_file():
        return s
    stem = Path(s).stem
    m = re.search(rf"^{re.escape(stem)}\.o\s*:\s*(\S+)", mk, re.M)
    if m and (d / m.group(1)).is_file():
        return m.group(1)
    return s


def derive(hecsrc: Path, name: str, ov: dict) -> dict:
    cdir, sdir = hecsrc / f"{name}-cuda", hecsrc / f"{name}-sycl"
    ct, st = _expand(hec._mk_text(cdir / "Makefile")), _expand(hec._mk_text(sdir / "Makefile"))
    files = [p for p in cdir.rglob("*") if p.suffix in hec.SRC_EXT]
    text = "\n".join(p.read_text(errors="replace") for p in files)
    if hec.EXCLUDE_RE.search(text):
        raise SystemExit(f"{name}: uses an excluded library/feature")
    b = {
        "name": name,
        "args": ov.get("args", hec._run_args(hec._mk_text(cdir / "Makefile"))),
        "cuda_sources": ov.get("cuda_sources", hec._mk_var(ct, "source").split()),
        "sycl_sources": ov.get("sycl_sources", hec._mk_var(st, "source").split()),
        "cuda_flags": ov.get("cuda_flags", hec._flags(ct)) + ov.get("cuda_flags_add", []),
        "sycl_flags": ov.get("sycl_flags", hec._flags(st)) + ov.get("sycl_flags_add", []),
        "ldflags": sorted(set(hec._ldflags(ct) + hec._ldflags(st))),
        "extract": ov.get("extract", []),
    }
    for key, d, mk in (("cuda_sources", cdir, ct), ("sycl_sources", sdir, st)):
        b[key] = [_resolve_source(d, mk, s) for s in b[key]]
    blob = " ".join([st, ct, text, b["args"]] + b["cuda_sources"] + b["sycl_sources"]
                    + b["cuda_flags"] + b["sycl_flags"])
    deps = set(re.findall(r"\.\./([\w.+-]+)", blob)) - {cdir.name, sdir.name}
    b["deps"] = sorted(d for d in deps if d.strip(".") and (hecsrc / d).is_dir())
    if b["args"] is None or not b["cuda_sources"] or not b["sycl_sources"]:
        raise SystemExit(f"{name}: could not derive args/sources: {b}")
    return b


def _use_holdout_paths() -> None:
    """Point hec's module-level paths at the hold-out staging area."""
    hec.WORK, hec.STAGE, hec.SUITE, hec.RESULTS = WORK, STAGE, MANIFEST, RESULTS


def cmd_prepare(a) -> None:
    hecsrc = Path(a.hec).resolve()
    main_suite = {b["name"] for b in json.loads((ROOT / "bench/hecbench/suite.json").read_text())["benchmarks"]}
    overlap = sorted(set(HOLDOUT) & main_suite)
    if overlap:
        raise SystemExit(f"hold-out overlaps the tuning suite: {overlap}")
    progs = [derive(hecsrc, n, ov) for n, ov in sorted(HOLDOUT.items())]
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    for b in progs:
        for d in {f"{b['name']}-cuda", f"{b['name']}-sycl", *b["deps"]}:
            if not (STAGE / d).exists():
                hec._copy_dir(hecsrc / d, STAGE / d)
        for arc in b["extract"]:
            with tarfile.open(STAGE / arc) as t:
                members = [m for m in t.getmembers() if m.isfile() and ".." not in m.name and not m.name.startswith("/")]
                t.extractall(STAGE / Path(arc).parent, members=members)
    rev = subprocess.run(["git", "-C", str(hecsrc), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    doc = {"origin": {"repo": ORIGIN, "commit": rev}, "hecbench_commit": rev,
           "policy": "sealed hold-out; see bench/holdout/README.md", "benchmarks": progs}
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"hold-out: {len(progs)} programs (HeCBench {rev[:10]}); staged in {STAGE}")
    cmd_translate(a)


def cmd_translate(a) -> None:
    _use_holdout_paths()
    hec.cmd_translate(argparse.Namespace(fast=False))


# --------------------------------------------------------------------------- aggregate report
BURNED = HERE / "burned.json"


def burned() -> set[str]:
    """Hold-out programs whose exposed defects led to translator changes."""
    if not BURNED.exists():
        return set()
    return {b["name"] for b in json.loads(BURNED.read_text())["burned"]}


def aggregate(data: dict, exclude: set[str] = frozenset()) -> dict:
    rows = [r for r in data["benchmarks"] if r["name"] not in exclude]
    V = ["cuda", "sycl", "cu2sycl"]
    cnt = {v: {"build": 0, "pass": 0} for v in V}
    c2c, s2c, c2s = [], [], []
    for row in rows:
        for v in V:
            if row.get(v, {}).get("built"):
                cnt[v]["build"] += 1
                cnt[v]["pass"] += hec.verdict(row, v)
        a1, _ = hec.compare(row, "cuda", "sycl")
        a2, _ = hec.compare(row, "cuda", "cu2sycl")
        a3, _ = hec.compare(row, "sycl", "cu2sycl")
        if a1 and a2 and a3:
            s2c.append(a1); c2c.append(a2); c2s.append(a3)
    med = lambda xs: hec.median(xs) if xs else None
    within = lambda xs: sum(abs(x - 1) <= 0.10 for x in xs)
    return {"n": len(rows), "counts": cnt, "all_pass": len(c2c),
            "cu2sycl_vs_cuda": {"geomean": hec.geomean(c2c), "median": med(c2c), "within10": within(c2c)},
            "sycl_vs_cuda": {"geomean": hec.geomean(s2c), "median": med(s2c), "within10": within(s2c)},
            "cu2sycl_vs_sycl": {"geomean": hec.geomean(c2s), "median": med(c2s), "within10": within(c2s)}}


def cmd_report(a) -> None:
    data = json.loads(Path(a.input or RESULTS).read_text())
    burn = burned() & {r["name"] for r in data["benchmarks"]}
    sets = [("full set", aggregate(data))] + ([("clean set (burned excluded)", aggregate(data, burn))] if burn else [])
    n = sets[0][1]["n"]
    f = lambda x: f"{x:.3f}×" if x else "–"
    lab = {"cuda": "CUDA (nvcc)", "sycl": "native SYCL (HeCBench port)", "cu2sycl": "cu2sycl (from the CUDA program)"}
    lines = [f"# Hold-out set: CUDA vs native SYCL vs cu2sycl ({data.get('gpu', '?')})", "",
             f"{n} HeCBench programs (commit `{data.get('hecbench_commit', '?')[:10]}`) that are **not** in the "
             "tuning suite (`bench/hecbench/suite.json`). Sealed set: this report shows aggregates only (the raw per-program data is kept in "
             "`holdout.json` for reproducibility, not as a debugging aid), and the "
             "translator is not changed in response to individual results (see `bench/holdout/README.md`). "
             f"Same method as the main suite: all three variants of a program run in the same GPU container, "
             f"best of {data.get('rounds', '?')} interleaved rounds.", ""]
    if burn:
        lines += [f"{len(burn)} program(s) are **burned** (`bench/holdout/burned.json`): defects they exposed "
                  "led to translator changes, so the clean set leaves them out.", ""]
    hdr = " | ".join(f"{name} builds | {name} passes" for name, _ in sets)
    lines += [f"| variant | {hdr} |", "|---|" + "---|" * (2 * len(sets))]
    for v in ("cuda", "sycl", "cu2sycl"):
        cells = " | ".join(f"{g['counts'][v]['build']}/{g['n']} | {g['counts'][v]['pass']}/{g['n']}" for _, g in sets)
        lines.append(f"| {lab[v]} | {cells} |")
    for name, g in sets:
        lines += ["", f"**{name}**: on the **{g['all_pass']}** programs where all three variants pass "
                  "(speed ratio, higher = faster):", "",
                  "| | geomean | median | within ±10% |", "|---|---|---|---|"]
        for k, t in (("sycl_vs_cuda", "native SYCL vs CUDA"), ("cu2sycl_vs_cuda", "cu2sycl vs CUDA"),
                     ("cu2sycl_vs_sycl", "cu2sycl vs native SYCL")):
            x = g[k]
            lines.append(f"| {t} | {f(x['geomean'])} | {f(x['median'])} | {x['within10']}/{g['all_pass']} |")
    lines += ["", "Ratios come from the timing lines each program prints; whole-process wall time where a "
              "program prints no comparable timer.", ""]
    out = Path(a.output or RESULTS.with_suffix(".md"))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare"); p.add_argument("--hec", required=True)
    sp.add_parser("translate")
    p = sp.add_parser("report"); p.add_argument("--input"); p.add_argument("--output")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "translate": cmd_translate, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
