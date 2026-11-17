"""Modal driver for the HeCBench comparison.

    python bench/hecbench/hec.py prepare --hec /path/to/HeCBench/src
    modal run bench/hecbench/hec_modal.py [--only a,b,c] [--shards 6] [--rounds 2]

Builds all three variants (nvcc, DPC++ on HeCBench's SYCL port, DPC++ on the
cu2sycl translation) on CPU-only containers, then runs each benchmark's three
binaries back to back on one GPU container (rounds interleaved, best time kept),
and writes bench/results/hecbench.json + .md.
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import shutil
import sys
import tarfile

import modal

GPU = os.environ.get("CU2SYCL_MODAL_GPU", "L4")
SM = {"L4": "89", "A10G": "86", "T4": "75", "A100": "80", "A100-80GB": "80", "H100": "90", "L40S": "89"}[GPU]
# binaries and results are kept per GPU type (L4 keeps the original locations)
BINROOT = "/bins" if GPU == "L4" else f"/bins/{GPU}"
TAG = "" if GPU == "L4" else "_" + GPU.replace("-", "_")
DPCPP_URL = "https://github.com/intel/llvm/releases/download/v7.2.0/sycl_linux.tar.gz"
C2S_URL = "https://github.com/oneapi-src/SYCLomatic/releases/download/20260928/linux_release.tgz"

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "libzstd1", "zlib1g")
    .run_commands(f"mkdir -p /opt/dpcpp && curl -fsSL {DPCPP_URL} | tar -xz -C /opt/dpcpp")
    .run_commands(f"mkdir -p /opt/syclomatic && curl -fsSL {C2S_URL} | tar -xz -C /opt/syclomatic",
                  "/opt/syclomatic/bin/c2s --version")
    .env({
        "PATH": "/opt/dpcpp/bin:/opt/syclomatic/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "CU2SYCL_C2S": "/opt/syclomatic/bin/c2s",
        "CU2SYCL_CUDA_INC": "/usr/local/cuda/include",
        "DPCT_INC": "/opt/syclomatic/include",
        "LD_LIBRARY_PATH": "/opt/dpcpp/lib:/usr/local/cuda/lib64",
        "CU2SYCL_SYCLCXX": "/opt/dpcpp/bin/clang++",
        "CU2SYCL_SM": SM,
        "SYCL_CUDA_FLAGS": "-fsycl -fsycl-targets=nvptx64-nvidia-cuda --cuda-path=/usr/local/cuda "
                           f"-Xsycl-target-backend --offload-arch=sm_{SM}",
        "ONEAPI_DEVICE_SELECTOR": "cuda:gpu",
    })
)
# CU2SYCL_HEC_APP gives a run its own app + binaries volume (e.g. bench/agentport)
APP = os.environ.get("CU2SYCL_HEC_APP", "cu2sycl-hecbench")
app = modal.App(APP, image=image)


def _untar(data: bytes, dst: pathlib.Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        t.extractall(dst, filter="data")


def _tar(root: pathlib.Path, paths: list[str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for p in paths:
            if (root / p).exists():
                t.add(root / p, arcname=p)
    return buf.getvalue()


VOL = modal.Volume.from_name(os.environ.get("CU2SYCL_HEC_VOLUME", f"{APP}-bins"), create_if_missing=True)
VARIANTS = ["cuda", "sycl", "cu2sycl", "syclomatic"]          # default set
AGENT_VARIANTS = ["agent", "agentmcp", "agentmcpt", "agentmcp2"]  # bench/agentport, opt-in


@app.function(cpu=8.0, memory=16384, timeout=3600, volumes={"/bins": VOL})
def build(src_tgz: bytes, jobs: list[dict]) -> dict:
    """jobs: [{name, variant, cmd}] -> builds in parallel; binaries go to the volume."""
    import shutil
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    work = pathlib.Path(tempfile.mkdtemp())
    _untar(src_tgz, work)

    def one(j):
        d = f"{j['name']}-{j['variant']}"
        try:
            r = subprocess.run(["bash", "-c", j["cmd"]], cwd=work, capture_output=True, timeout=900)
            rc, log = r.returncode, (r.stdout + r.stderr).decode(errors="replace")
        except subprocess.TimeoutExpired:
            rc, log = -9, "build timeout"
        dst = pathlib.Path(BINROOT) / d
        if dst.exists():
            shutil.rmtree(dst)
        if rc == 0 and (work / d / "main").exists():
            dst.mkdir(parents=True)
            shutil.copy2(work / d / "main", dst / "main")
        # keep SYCLomatic's migrated sources (unmodified) for inspection
        c2s_out = pathlib.Path("/tmp/c2s_out") / j["name"]
        files = _tar(c2s_out, sorted(x.name for x in c2s_out.iterdir()))             if j["variant"] == "syclomatic" and c2s_out.is_dir() else b""
        return d, rc, log[-6000:], files

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, jobs))
    VOL.commit()
    return {d: {"rc": rc, "log": log, "files": files} for d, rc, log, files in res}


@app.function(gpu=GPU, cpu=4.0, memory=16384, timeout=3600, volumes={"/bins": VOL}, max_containers=8)
def run(src_tgz: bytes, b: dict, rounds: int, variants: list[str] | None = None) -> dict:
    """Run one benchmark's variants back to back (rounds interleaved)."""
    import shutil
    import subprocess
    import tempfile
    import time

    work = pathlib.Path(tempfile.mkdtemp())
    _untar(src_tgz, work)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    res = {}
    variants = variants or VARIANTS + AGENT_VARIANTS
    for v in variants:
        src = pathlib.Path(BINROOT) / f"{b['name']}-{v}" / "main"
        if src.exists():
            if v == "syclomatic":  # same working-directory files as the CUDA program
                shutil.copytree(work / f"{b['name']}-cuda", work / f"{b['name']}-{v}", dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("main"))
            (work / f"{b['name']}-{v}").mkdir(exist_ok=True)
            shutil.copy2(src, work / f"{b['name']}-{v}" / "main")
    def gpu_temp() -> int:
        q = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.strip()
        try:
            return int(q.splitlines()[0])
        except (ValueError, IndexError):
            return 0

    def cool_down(limit=240.0):
        """A long (or killed) run leaves the GPU hot and clock-throttled, which
        slows whatever runs next; wait until it is back near its starting
        temperature (and idle) before measuring the next variant."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < limit:
            q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout.strip()
            idle = q.splitlines() and q.splitlines()[0].strip() == "0"
            if idle and gpu_temp() <= base_temp + 4:
                break
            time.sleep(2.0)
        time.sleep(2.0)

    def run_one(v):
        d = work / f"{b['name']}-{v}"
        (d / "main").chmod(0o755)
        t0 = time.monotonic()
        try:
            r = subprocess.run(f"./main {b['args']}", shell=True, cwd=d, capture_output=True, timeout=240)
            rc, txt, to = r.returncode, (r.stdout + r.stderr).decode(errors="replace"), False
        except subprocess.TimeoutExpired as e:
            rc, txt, to = -9, ((e.stdout or b"") + (e.stderr or b"")).decode(errors="replace"), True
        wall = time.monotonic() - t0
        res.setdefault(v, []).append({"rc": rc, "out": txt[-8000:], "wall": wall, "timed_out": to})
        if to or rc < 0 or wall > 60:
            cool_down()

    base_temp = gpu_temp()
    # The native port runs last in round 1: a killed (timed-out) process leaves
    # its queued kernels running on the GPU, which would slow whatever follows.
    order = [v for v in ("cuda", "cu2sycl", "syclomatic", "sycl", *AGENT_VARIANTS) if v in variants]
    present = [v for v in order if (work / f"{b['name']}-{v}" / "main").exists()]
    for rnd in range(rounds):
        long_ = any(x["wall"] > 30 for xs in res.values() for x in xs)
        if rnd > 0 and long_:
            # long programs: one round each, except that short variants measured
            # after a long one are repeated now that the GPU has cooled down
            for v in present:
                xs = res.get(v, [])
                if xs and not xs[0]["timed_out"] and xs[0]["wall"] <= 60:
                    run_one(v)
            break
        # alternate the order so no variant always runs right after another
        for v in (present if rnd % 2 == 0 else list(reversed(present))):
            if any(x["timed_out"] for x in res.get(v, [])):
                continue
            run_one(v)
    return {"gpu": gpu, "name": b["name"], "runs": res, "host_gpu": gpu}


@app.function(cpu=4.0, memory=8192, timeout=1800)
def shell(src_tgz: bytes, cmd: str) -> str:
    """Run a shell command over an unpacked source tree (e.g. dump PTX)."""
    import subprocess
    import tempfile

    work = pathlib.Path(tempfile.mkdtemp())
    _untar(src_tgz, work)
    r = subprocess.run(["bash", "-c", cmd], cwd=work, capture_output=True, timeout=1700)
    return (r.stdout + r.stderr).decode(errors="replace")


@app.function(gpu=GPU, cpu=4.0, memory=8192, timeout=1800)
def gpu_shell(src_tgz: bytes, cmd: str) -> str:
    return shell.local(src_tgz, cmd)


@app.local_entrypoint()
def sh(cmd: str, only: str = "", extra: str = "", gpu: bool = False):
    """modal run bench/hecbench/hec_modal.py::sh --only scatter --cmd '...'
    (--extra DIR ships a local directory as ./extra)."""
    here = pathlib.Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import hec  # noqa: E402

    suite = {b["name"]: b for b in json.loads(hec.SUITE.read_text())["benchmarks"]}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for n in filter(None, only.split(",")):
            for d in [f"{n}-{v}" for v in ("cuda", "sycl", "cu2sycl")] + list(suite[n]["deps"]):
                if (hec.STAGE / d).exists():
                    t.add(hec.STAGE / d, arcname=d)
        if extra:
            t.add(extra, arcname="extra")
        t.add(hec.ROOT / "src" / "cu2sycl" / "runtime", arcname="cu2sycl_runtime")
    print((gpu_shell if gpu else shell).remote(buf.getvalue(), cmd))


def _bench_tgz(stage: pathlib.Path, b: dict) -> bytes:
    dirs = [f"{b['name']}-{v}" for v in ("cuda", "sycl", "cu2sycl", "agent", "agentmcp", "agentmcpt", "agentmcp2")] + list(b["deps"])
    return _tar(stage, dirs)


@app.local_entrypoint()
def main(only: str = "", shards: int = 6, rounds: int = 2, build_only: bool = False, variants: str = "",
         skip_build: bool = False, run_variants: str = "", results: str = ""):
    """--results NAME writes bench/results/NAME.json (default hecbench[_GPU]); a path
    (as bench/agentport passes) is used as is and skips the report.
    Variants: cuda, sycl, cu2sycl, syclomatic (default: these four), plus the
    agent-port variants when staged by bench/agentport."""
    here = pathlib.Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import hec  # noqa: E402

    suite_doc = json.loads(hec.SUITE.read_text())
    is_path = bool(results) and (results.endswith(".json") or "/" in results or "\\" in results)
    results_path = pathlib.Path(results) if is_path else hec.RESULTS.with_name(f"{results or 'hecbench' + TAG}.json")
    suite = suite_doc["benchmarks"]
    if only:
        keep = set(only.split(","))
        suite = [b for b in suite if b["name"] in keep]
    stage = hec.STAGE
    want = set(variants.split(",")) if variants else set(VARIANTS)
    logs_path = hec.WORK / f"modal_build{TAG}.json"
    logs = json.loads(logs_path.read_text()) if logs_path.exists() else {}
    if not skip_build:
        src_tgz = _tar(stage, sorted(p.name for p in stage.iterdir()))
        print(f"{len(suite)} benchmarks, source tarball {len(src_tgz) / 1e6:.1f} MB")
        jobs = [{"name": b["name"], "variant": v, "cmd": c}
                for b in suite for v, c in hec.build_commands(b, "gpu").items() if v in want]
        shards = max(1, min(shards, len(jobs)))
        c2s_dir = hec.WORK / "c2s_out"
        for r in build.map([src_tgz] * shards, [jobs[i::shards] for i in range(shards)]):
            for d, x in r.items():
                files = x.pop("files", b"")
                if d.endswith("-syclomatic"):
                    x["c2s"] = hec.c2s_stats(x["log"])
                    dst = c2s_dir / d[: -len("-syclomatic")]
                    if dst.exists():
                        shutil.rmtree(dst)
                    if files:  # local Python may predate tarfile's extraction filters
                        with tarfile.open(fileobj=io.BytesIO(files), mode="r:gz") as t:
                            t.extractall(dst, members=[m for m in t.getmembers() if m.isfile() and
                                                       ".." not in m.name and not m.name.startswith("/")])
            logs.update(r)
        logs_path.write_text(json.dumps(logs, indent=1), encoding="utf-8")
        for v in sorted(want):
            mine = {k: x for k, x in logs.items() if k.endswith("-" + v) and k[: -len(v) - 1] in
                    {b["name"] for b in suite}}
            bad = sorted(k[: -len(v) - 1] for k, x in mine.items() if x["rc"] != 0)
            print(f"{v}: {len(mine) - len(bad)}/{len(mine)} built; failed: {','.join(bad)}")
    if build_only:
        return

    runs = {}
    hosts = {}
    gpu = "?"
    rv = run_variants.split(",") if run_variants else [v for v in VARIANTS if v in want]
    for r in run.map([_bench_tgz(stage, b) for b in suite], suite, [rounds] * len(suite),
                     [rv] * len(suite), return_exceptions=True):
        if isinstance(r, Exception):
            print(f"run error: {r}")
            continue
        runs[r["name"]] = r["runs"]
        hosts[r["name"]] = r["gpu"]
        gpu = r["gpu"]

    rows = {}
    if results_path.exists():
        old = json.loads(results_path.read_text())
        rows = {r["name"]: r for r in old["benchmarks"]}
    for b in suite:
        row = dict(rows.get(b["name"], {}), name=b["name"], args=b["args"])
        if b["name"] in hosts:
            row["gpu"] = hosts[b["name"]]
        for v in rv:
            lg = logs.get(f"{b['name']}-{v}", {"rc": None, "log": ""})
            rr = runs.get(b["name"], {}).get(v, [])
            ent = {"built": lg["rc"] == 0, "build_log": "" if lg["rc"] == 0 else lg["log"][-3000:]}
            if v == "syclomatic":
                ent["c2s"] = lg.get("c2s")
            if rr:
                ent["passed"] = all(hec.passed(x["out"], x["rc"]) for x in rr)
                ent["rc"] = [x["rc"] for x in rr]
                ent["timed_out"] = any(x["timed_out"] for x in rr)
                best = {}
                for m in (hec.parse_metrics(x["out"]) for x in rr):
                    for k, val in m.items():
                        hib = hec.higher_is_better(k)
                        if k not in best or (val > best[k] if hib else val < best[k]):
                            best[k] = val
                ent["metrics"] = best
                ent["wall_s"] = min(x["wall"] for x in rr)
                ent["output"] = rr[-1]["out"][-2500:]
            row[v] = ent
        rows[b["name"]] = row
    names = {b["name"] for b in suite_doc["benchmarks"]}
    res = {"gpu": gpu, "hecbench_commit": suite_doc["hecbench_commit"], "rounds": rounds,
           "benchmarks": [rows[n] for n in sorted(rows) if n in names]}
    results_path.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {results_path}")
    if is_path:
        return
    if "syclomatic" in rv:
        sys.argv = ["hec.py", "c2s-report", "--input", str(results_path), "--output", str(results_path.with_suffix(".md"))]
    else:
        sys.argv = ["hec.py", "report", "--input", str(results_path), "--output", str(results_path.with_suffix(".md"))]
    hec.main()
