#!/usr/bin/env python3
"""cu2sycl benchmark driver: translate, build, run and compare every kernel in
bench/kernels/manifest.json across several CUDA->SYCL variants.

    python bench/harness/bench.py --backend local            # WSL, OpenCL CPU device
    python bench/harness/bench.py --backend modal            # NVIDIA GPU on Modal (default L4)
    python bench/harness/bench.py --backend local --kernels vector_add,scan --variants cu2sycl,handwritten
    python bench/harness/bench.py --report-only --backend local   # re-render markdown from JSON

Variants
    cuda          original .cu, nvcc -O3 -std=c++17 -arch=sm_$CU2SYCL_SM      (modal only)
    cu2sycl       cu2sycl translation (defaults), DPC++ -fsycl -O3 -std=c++17
    cu2sycl-fast  cu2sycl --warp fast --index-type native (ablation)
    syclomatic    SYCLomatic c2s migration, unmodified, + dpct headers
    handwritten   expert <name>.sycl.cpp reference

Results: bench/results/<backend>.json and bench/results/<backend>.md
Work dirs: bench/out/<backend>/<variant>/<kernel>/
Python 3.10 stdlib only (``modal`` is imported only for --backend modal).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import pathlib
import shutil
import statistics
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KERNELS = ROOT / "bench" / "kernels"
RUNTIME = ROOT / "src" / "cu2sycl" / "runtime"
RESULTS = ROOT / "bench" / "results"
OUT = ROOT / "bench" / "out"

ALL_VARIANTS = ["cuda", "cu2sycl", "cu2sycl-fast", "syclomatic", "handwritten"]
CU2SYCL_FLAGS = {"cu2sycl": [], "cu2sycl-fast": ["--warp", "fast", "--index-type", "native"]}
# Build order: slowest first (c2s migration + build), so the parallel pool drains evenly.
BUILD_ORDER = ["syclomatic", "cu2sycl", "cu2sycl-fast", "handwritten", "cuda"]


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- staging


def translate_cu2sycl(cu: pathlib.Path, outdir: pathlib.Path, flags: list[str]) -> dict:
    """Run the cu2sycl CLI in a subprocess (pure Python, runs on the host)."""
    report = outdir / "cu2sycl_report.json"
    cmd = [sys.executable, "-m", "cu2sycl", str(cu), "-o", str(outdir), "-q", "--no-runtime",
           "--report", str(report), *flags]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
        rc, err = r.returncode, (r.stderr or "") + (r.stdout or "")
    except subprocess.TimeoutExpired:
        rc, err = -9, "timeout"
    wall = time.perf_counter() - t0
    info: dict = {"ok": False, "returncode": rc, "wall_s": round(wall, 4), "flags": flags,
                  "cmd": "python -m cu2sycl " + " ".join(cmd[3:])}
    out = outdir / (cu.stem + ".cpp")
    if report.exists():
        try:
            rep = json.loads(report.read_text(encoding="utf-8"))
            diags = rep.get("diagnostics", [])
            info["internal_s"] = rep.get("seconds")
            info["diagnostics"] = len(diags)
            levels: dict[str, int] = {}
            for dg in diags:
                levels[dg.get("level", "?")] = levels.get(dg.get("level", "?"), 0) + 1
            info["diagnostics_by_level"] = levels
            info["diagnostic_codes"] = sorted({dg.get("code", "?") for dg in diags})
        except (OSError, ValueError) as e:
            info["report_error"] = str(e)
    info["ok"] = rc == 0 and out.exists()
    if not info["ok"]:
        lines = [l for l in err.splitlines() if l.strip()]
        info["error"] = (lines[-1] if lines else f"rc={rc}, no output {out.name}")[:400]
        info["log_tail"] = err[-2000:]
    return info


def stage(backend: str, programs: list[dict], variants: list[str], repeats: int,
          scale_of, run_timeout: int) -> pathlib.Path:
    """Create bench/out/<backend>/ with one job dir per (variant, kernel)."""
    root = OUT / backend
    for v in variants:  # only wipe what we re-create
        shutil.rmtree(root / v, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    rt = root / "_runtime"
    shutil.rmtree(rt, ignore_errors=True)
    shutil.copytree(RUNTIME, rt)  # snapshot: the translator/runtime may change under us

    jobs = []
    for p in programs:
        name = p["name"]
        cu = KERNELS / p["cu"]
        for v in variants:
            d = root / v / name
            d.mkdir(parents=True, exist_ok=True)
            src = None
            if v in ("cuda", "syclomatic"):
                shutil.copy2(cu, d / cu.name)
                src = cu.name
            elif v == "handwritten":
                ref = KERNELS / p["sycl_ref"]
                shutil.copy2(ref, d / ref.name)
                src = ref.name
            else:
                info = translate_cu2sycl(cu, d, CU2SYCL_FLAGS[v])
                (d / "translate.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
                tag = "ok " if info["ok"] else "ERR"
                log(f"  translate [{tag}] {v:13s} {name:14s} {info['wall_s']:.2f}s "
                    f"diags={info.get('diagnostics')}" + ("" if info["ok"] else f"  {info.get('error')}"))
                src = cu.stem + ".cpp"
                if not info["ok"]:
                    src = None
            env_lines = [f"VARIANT={v}", f"KERNEL={name}", f"SRC={src or ''}",
                         f"SCALE={scale_of(p)}", f"REPEATS={repeats}", f"RUN_TIMEOUT={run_timeout}"]
            with open(d / "job.env", "w", newline="\n", encoding="utf-8") as f:
                f.write("\n".join(env_lines) + "\n")
            if src is not None:
                jobs.append((v, name))
    rel = lambda v, n: f"{v}/{n}"  # noqa: E731
    build = sorted(jobs, key=lambda j: (BUILD_ORDER.index(j[0]), j[1]))
    order = {p["name"]: i for i, p in enumerate(programs)}
    runs = sorted(jobs, key=lambda j: (order[j[1]], ALL_VARIANTS.index(j[0])))
    with open(root / "jobs.txt", "w", newline="\n") as f:
        f.write("".join(rel(*j) + "\n" for j in build))
    with open(root / "runs.txt", "w", newline="\n") as f:
        f.write("".join(rel(*j) + "\n" for j in runs))
    # Jobs whose translation failed are not in jobs.txt; remember them for the report.
    (root / "skipped.json").write_text(json.dumps(
        [rel(v, p["name"]) for p in programs for v in variants if (v, p["name"]) not in jobs]))
    return root


def merge_skipped(root: pathlib.Path, recs: list[dict]) -> list[dict]:
    """Add records for jobs that never reached the build (cu2sycl translation failed)."""
    skipped = json.loads((root / "skipped.json").read_text())
    for rel in skipped:
        v, k = rel.split("/")
        tr = json.loads((root / rel / "translate.json").read_text(encoding="utf-8"))
        recs.append({"kernel": k, "variant": v, "job": rel, "translate": tr,
                     "code": {"loc": None, "helper_refs": None, "helper_includes": None},
                     "build": {"attempted": False, "ok": False, "error": "translation failed: " + str(tr.get("error"))},
                     "run": {"attempted": False, "pass": False, "time_ms": None, "error": None, "runs": []}})
    return recs


# --------------------------------------------------------------------------- backends


def wsl_repo() -> str:
    if os.environ.get("CU2SYCL_WSL_REPO"):
        return os.environ["CU2SYCL_WSL_REPO"]
    p = ROOT.as_posix()
    if len(p) > 1 and p[1] == ":":
        return f"/mnt/{p[0].lower()}{p[2:]}"
    return p


def run_local(root: pathlib.Path, parallel: int) -> list[dict]:
    sys.path.insert(0, str(ROOT / "tools"))
    from localguard import local_build_problem, local_jobs
    why = local_build_problem()
    if why:
        raise SystemExit(f"--backend local refused: {why}")
    parallel = local_jobs(parallel)
    distro = os.environ.get("CU2SYCL_WSL_DISTRO", "Ubuntu-24.04")
    repo = wsl_repo()
    rel = root.relative_to(ROOT).as_posix()
    snippet = (f"source '{repo}/tools/env.sh' && bash bench/harness/run_all.sh {rel} {parallel} "
               f"{rel}/_runtime '-fsycl' {rel}/raw.json")
    if os.name == "nt":
        cmd = ["wsl.exe", "-d", distro, "--cd", repo, "--exec", "bash", "-lc", snippet]
    else:  # already inside WSL / Linux
        cmd = ["bash", "-lc", snippet]
    env = dict(os.environ, MSYS_NO_PATHCONV="1", MSYS2_ARG_CONV_EXCL="*")
    log(f"== WSL: {snippet}")
    subprocess.run(cmd, env=env, cwd=ROOT, check=False)
    raw = root / "raw.json"
    if not raw.exists():
        raise SystemExit(f"no {raw}: the WSL run failed before collecting results")
    return json.loads(raw.read_text(encoding="utf-8"))


def run_modal(root: pathlib.Path, parallel: int, timeout: int) -> tuple[list[dict], dict]:
    import modal  # noqa: F401  (only needed here)

    sys.path.insert(0, str(HERE))
    import modal_app  # type: ignore

    files: dict[str, bytes] = {}
    for f in ("runner.sh", "run_all.sh", "collect.py"):
        files[f"harness/{f}"] = (HERE / f).read_bytes().replace(b"\r\n", b"\n")
    for p in root.rglob("*"):
        if p.is_file() and p.name not in ("raw.json", "remote.json") and "c2s_out" not in p.parts:
            files["jobs/" + p.relative_to(root).as_posix()] = p.read_bytes()
    size = sum(len(b) for b in files.values())
    log(f"== Modal: shipping {len(files)} files ({size / 1024:.0f} KiB) in one run_job call")
    commands = [
        "nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader; "
        "nvcc --version | tail -1; clang++ --version | head -1; c2s --version | grep -m1 -i version; sycl-ls",
        f"bash harness/run_all.sh jobs {parallel} jobs/_runtime \"$SYCL_CUDA_FLAGS\"",
    ]
    t0 = time.time()
    with modal.enable_output():
        with modal_app.app.run():
            res = modal_app.run_job.remote(files, commands, timeout)
    wall = time.time() - t0
    gpu = res.get("gpu", {})
    log(f"== Modal GPU: {gpu.get('query') or gpu.get('name')}  (call wall {wall:.0f}s, "
        f"job {res.get('total_wall_s')}s)")
    (root / "remote.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    meta = {"gpu": gpu.get("name"), "gpu_query": gpu.get("query"), "modal_call_wall_s": round(wall, 1),
            "remote_job_wall_s": res.get("total_wall_s")}
    r0 = res["results"][0]
    meta["toolchain"] = (r0.get("stdout") or "").strip()
    print(meta["toolchain"])
    last = res["results"][-1]
    out = last.get("stdout") or ""
    # Echo the remote progress log.
    print("\n".join(l for l in out.split("BENCH_JSON_BEGIN")[0].splitlines()))
    if "BENCH_JSON_BEGIN" not in out:
        print(last.get("stderr", "")[-4000:])
        raise SystemExit("remote job produced no results JSON (see bench/out/modal/remote.json)")
    blob = out.split("BENCH_JSON_BEGIN", 1)[1].split("BENCH_JSON_END", 1)[0]
    recs = json.loads(blob)
    for r in recs:  # save c2s output locally for inspection, keep JSON small
        gen = r.pop("generated_source", None)
        if gen is not None:
            p = root / r["generated_file"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(gen, encoding="utf-8", newline="\n")
    return recs, meta


# --------------------------------------------------------------------------- report


def geomean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def fmt(x, nd=3, suffix="") -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}{suffix}"
    return f"{x}{suffix}"


def enrich(recs: list[dict]) -> None:
    by = {(r["kernel"], r["variant"]): r for r in recs}
    for r in recs:
        t = r["run"].get("time_ms")
        for base in ("handwritten", "cuda"):
            b = by.get((r["kernel"], base))
            bt = b["run"].get("time_ms") if b else None
            # speedup > 1  ==  this variant is faster than the baseline
            r[f"speedup_vs_{base}"] = (bt / t) if (t and bt) else None


def summarize(recs: list[dict], variants: list[str]) -> dict:
    out = {}
    for v in variants:
        rs = [r for r in recs if r["variant"] == v]
        tr = [r["translate"].get("wall_s") for r in rs if r.get("translate") and r["translate"].get("wall_s") is not None]
        dg = [r["translate"].get("diagnostics") for r in rs if r.get("translate") and r["translate"].get("diagnostics") is not None]
        loc = [r["code"]["loc"] for r in rs if r["code"].get("loc") is not None]
        refs = [r["code"]["helper_refs"] for r in rs if r["code"].get("helper_refs") is not None]
        incs = [r["code"]["helper_includes"] for r in rs if r["code"].get("helper_includes") is not None]
        out[v] = {
            "kernels": len(rs),
            "translated": sum(1 for r in rs if (r.get("translate") or {"ok": True}).get("ok")),
            "compiled": sum(1 for r in rs if r["build"].get("ok")),
            "passed": sum(1 for r in rs if r["run"].get("pass")),
            "geomean_speedup_vs_handwritten": geomean([r.get("speedup_vs_handwritten") for r in rs]),
            "n_vs_handwritten": sum(1 for r in rs if r.get("speedup_vs_handwritten")),
            "geomean_speedup_vs_cuda": geomean([r.get("speedup_vs_cuda") for r in rs]),
            "n_vs_cuda": sum(1 for r in rs if r.get("speedup_vs_cuda")),
            "mean_translate_s": statistics.mean(tr) if tr else None,
            "total_diagnostics": sum(dg) if dg else None,
            "total_loc": sum(loc) if loc else None,
            "total_helper_refs": sum(refs) if refs else None,
            "total_helper_includes": sum(incs) if incs else None,
        }
    return out


def _md_escape(s: str | None, n: int = 140) -> str:
    if not s:
        return ""
    s = s.replace("|", "\\|").replace("\n", " ").replace("`", "'")
    return s if len(s) <= n else s[: n - 1] + "…"


def render_markdown(doc: dict) -> str:
    recs, variants, meta = doc["records"], doc["variants"], doc["meta"]
    kernels = doc["kernels"]
    by = {(r["kernel"], r["variant"]): r for r in recs}
    L = []
    L.append(f"# cu2sycl benchmark — backend `{meta['backend']}`\n")
    dev = meta.get("gpu_query") or meta.get("device") or "?"
    L.append(f"- Generated: {meta['timestamp']}  ")
    L.append(f"- Device: {dev}  ")
    L.append(f"- Repeats: {meta['repeats']} process runs per variant; TIME_MS = median of the per-process "
             f"in-program medians (each program: {meta.get('warmup_iters', '?')} warm-up + "
             f"{meta.get('timed_iters', '?')} timed iterations)  ")
    L.append(f"- Scale: {meta['scale_desc']}  ")
    L.append("- Speedup = t(baseline) / t(variant); > 1 means the variant is faster than the baseline.\n")

    L.append("## Summary\n")
    hdr = ["variant", "translated", "compiles", "PASS", "geomean vs handwritten (n)",
           "geomean vs cuda (n)", "mean translate s", "diagnostics", "LOC", "helper refs", "helper #includes"]
    L.append("| " + " | ".join(hdr) + " |")
    L.append("|" + "---|" * len(hdr))
    for v in variants:
        s = doc["summary"][v]
        n = s["kernels"]
        L.append("| " + " | ".join([
            f"`{v}`", f"{s['translated']}/{n}", f"{s['compiled']}/{n}", f"{s['passed']}/{n}",
            f"{fmt(s['geomean_speedup_vs_handwritten'], 2, 'x')} ({s['n_vs_handwritten']})" if v != "handwritten" else "1.00x",
            (f"{fmt(s['geomean_speedup_vs_cuda'], 2, 'x')} ({s['n_vs_cuda']})" if v != "cuda" else "1.00x")
            if "cuda" in variants else "–",
            fmt(s["mean_translate_s"], 2) if v in ("cu2sycl", "cu2sycl-fast", "syclomatic") else "–",
            fmt(s["total_diagnostics"]) if v in ("cu2sycl", "cu2sycl-fast", "syclomatic") else "–",
            fmt(s["total_loc"]), fmt(s["total_helper_refs"]), fmt(s["total_helper_includes"]),
        ]) + " |")
    L.append("")

    L.append("## TIME_MS matrix (median ms; ✗ = no PASS)\n")
    hdr = ["kernel"] + [f"`{v}`" for v in variants]
    L.append("| " + " | ".join(hdr) + " |")
    L.append("|" + "---|" * len(hdr))
    for k in kernels:
        row = [k]
        for v in variants:
            r = by.get((k, v))
            if r is None:
                row.append("")
            elif r["run"].get("pass"):
                extra = []
                if v != "handwritten" and r.get("speedup_vs_handwritten"):
                    extra.append(f"{r['speedup_vs_handwritten']:.2f}x hw")
                if v != "cuda" and r.get("speedup_vs_cuda"):
                    extra.append(f"{r['speedup_vs_cuda']:.2f}x cuda")
                row.append(f"{r['run']['time_ms']:.3f}" + (f" ({', '.join(extra)})" if extra else ""))
            elif not r["build"].get("ok"):
                row.append("✗ build" if r["build"].get("attempted") else "✗ translate")
            else:
                row.append("✗ run")
        L.append("| " + " | ".join(row) + " |")
    L.append("")

    L.append("## Per-kernel details\n")
    hdr = ["kernel", "variant", "translate s", "diags", "compiles", "PASS", "TIME_MS", "vs hw", "vs cuda",
           "LOC", "helper refs", "helper inc", "first error"]
    L.append("| " + " | ".join(hdr) + " |")
    L.append("|" + "---|" * len(hdr))
    for k in kernels:
        for v in variants:
            r = by.get((k, v))
            if r is None:
                continue
            tr = r.get("translate") or {}
            err = None
            if tr and not tr.get("ok", True):
                err = "translate: " + str(tr.get("error"))
            elif not r["build"].get("ok"):
                err = r["build"].get("error")
            elif not r["run"].get("pass"):
                err = r["run"].get("error")
            L.append("| " + " | ".join([
                k, f"`{v}`", fmt(tr.get("wall_s"), 2) if tr else "–", fmt(tr.get("diagnostics")) if tr else "–",
                "yes" if r["build"].get("ok") else "**no**",
                "yes" if r["run"].get("pass") else ("**no**" if r["build"].get("ok") else "–"),
                fmt(r["run"].get("time_ms")), fmt(r.get("speedup_vs_handwritten"), 2, "x"),
                fmt(r.get("speedup_vs_cuda"), 2, "x"), fmt(r["code"].get("loc")),
                fmt(r["code"].get("helper_refs")), fmt(r["code"].get("helper_includes")), _md_escape(err),
            ]) + " |")
    L.append("")
    L.append("Notes: LOC = non-blank, non-comment lines of the single generated/compiled source file "
             "(helper headers `cu2sycl/runtime.hpp` and `dpct/*.hpp` are not counted). Helper refs = "
             "`dpct::` + `cu2sycl::` tokens outside comments. Translate time = wall time of the "
             "translator process (cu2sycl: host Python subprocess; c2s: inside the build machine). "
             "Diagnostics: cu2sycl = entries in `--report` JSON; c2s = `DPCT1xxx` warnings in its output.")
    L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", choices=["local", "modal"], default="modal",
                    help="modal (default) or local; local needs CU2SYCL_LOCAL_BUILD=1 on Windows and WSL")
    ap.add_argument("--kernels", help="comma-separated subset of manifest names")
    ap.add_argument("--variants", help=f"comma-separated subset of {','.join(ALL_VARIANTS)}")
    ap.add_argument("--repeats", type=int, default=3, help="process runs per job (median taken)")
    ap.add_argument("--scale", type=int, help="override problem-size scale for every kernel")
    ap.add_argument("--jobs", type=int, help="parallel builds (default: local 4, modal 6)")
    ap.add_argument("--run-timeout", type=int, default=120, help="seconds per program run")
    ap.add_argument("--modal-timeout", type=int, default=3000, help="seconds budget for the remote job")
    ap.add_argument("--json", help="results JSON path (default bench/results/<backend>.json)")
    ap.add_argument("--markdown", help="markdown path (default bench/results/<backend>.md)")
    ap.add_argument("--report-only", action="store_true", help="re-render markdown from the existing JSON")
    a = ap.parse_args(argv)

    json_path = pathlib.Path(a.json) if a.json else RESULTS / f"{a.backend}.json"
    md_path = pathlib.Path(a.markdown) if a.markdown else RESULTS / f"{a.backend}.md"
    if a.report_only:
        doc = json.loads(json_path.read_text(encoding="utf-8"))
        md_path.write_text(render_markdown(doc), encoding="utf-8")
        log(f"wrote {md_path}")
        return 0

    manifest = json.loads((KERNELS / "manifest.json").read_text(encoding="utf-8"))
    programs = manifest["programs"]
    if a.kernels:
        want = [k.strip() for k in a.kernels.split(",") if k.strip()]
        unknown = set(want) - {p["name"] for p in programs}
        if unknown:
            ap.error(f"unknown kernels: {sorted(unknown)}")
        programs = [p for p in programs if p["name"] in want]
    variants = [v.strip() for v in a.variants.split(",")] if a.variants else list(ALL_VARIANTS)
    bad = set(variants) - set(ALL_VARIANTS)
    if bad:
        ap.error(f"unknown variants: {sorted(bad)}")
    if a.backend == "local" and "cuda" in variants:
        if a.variants:
            log("note: 'cuda' variant needs an NVIDIA GPU; skipped on --backend local")
        variants.remove("cuda")
    variants = [v for v in ALL_VARIANTS if v in variants]

    if a.backend == "local":
        scale_of = lambda p: a.scale or p.get("local_scale", 1)  # noqa: E731
        scale_desc = f"--scale {a.scale}" if a.scale else "manifest local_scale (default 1)"
    else:
        scale_of = lambda p: a.scale or 1  # noqa: E731
        scale_desc = f"--scale {a.scale}" if a.scale else "1 (manifest default)"
    parallel = a.jobs or (4 if a.backend == "local" else 6)

    t0 = time.time()
    log(f"== staging {len(programs)} kernels x {len(variants)} variants -> bench/out/{a.backend}/")
    root = stage(a.backend, programs, variants, a.repeats, scale_of, a.run_timeout)
    meta = {"backend": a.backend, "repeats": a.repeats, "scale_desc": scale_desc,
            "warmup_iters": manifest.get("protocol", {}).get("warmup_iters"),
            "timed_iters": manifest.get("protocol", {}).get("timed_iters"),
            "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
            "host_python": sys.version.split()[0]}
    if a.backend == "local":
        recs = run_local(root, parallel)
        meta["device"] = "WSL (Ubuntu-24.04), DPC++ 7.2 JIT spir64 on Intel OpenCL CPU runtime (opencl:cpu)"
    else:
        recs, m = run_modal(root, parallel, a.modal_timeout)
        meta.update(m)
    recs = merge_skipped(root, recs)
    enrich(recs)
    meta["total_wall_s"] = round(time.time() - t0, 1)
    doc = {"meta": meta, "variants": variants, "kernels": [p["name"] for p in programs],
           "summary": summarize(recs, variants), "records": recs}
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    md = render_markdown(doc)
    md_path.write_text(md, encoding="utf-8")
    log(f"== wrote {json_path} and {md_path} ({meta['total_wall_s']}s)")
    sys.stdout.buffer.write((md + "\n").encode("utf-8", errors="replace"))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
