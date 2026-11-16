"""Modal driver for the sealed hold-out set (app `cu2sycl-holdout`).

    python bench/holdout/holdout.py prepare --hec /path/to/HeCBench/src
    python -m modal run bench/holdout/holdout_modal.py [--rounds 2] [--build-only]

Same method as bench/hecbench/hec_modal.py (whose image definition is mirrored
here so this app is independent of the tuning app): all variants are built on
CPU containers, then each program's three binaries run back to back in ONE GPU
container -- round 1 cuda, cu2sycl, native SYCL; round 2 reversed; cool-down
after long or killed runs.  Writes bench/results/holdout.json (full data) and
holdout.md (aggregates only).
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import sys
import tarfile

import modal

GPU = os.environ.get("CU2SYCL_MODAL_GPU", "L4")
SM = {"L4": "89", "A10G": "86", "T4": "75", "A100": "80", "H100": "90", "L40S": "89"}[GPU]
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
app = modal.App("cu2sycl-holdout", image=image)
VOL = modal.Volume.from_name(os.environ.get("CU2SYCL_HOLDOUT_VOLUME", "cu2sycl-holdout-bins"), create_if_missing=True)
# CU2SYCL_HOLDOUT_SYCLOMATIC=1 adds Intel SYCLomatic (c2s, unmodified output) as a
# fourth variant and writes bench/results/holdout_syclomatic.json instead.
SYCLOMATIC = os.environ.get("CU2SYCL_HOLDOUT_SYCLOMATIC") == "1"
VARIANTS = ("cuda", "sycl", "cu2sycl", "syclomatic") if SYCLOMATIC else ("cuda", "sycl", "cu2sycl")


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


@app.function(cpu=8.0, memory=16384, timeout=3600, volumes={"/bins": VOL})
def build(src_tgz: bytes, jobs: list[dict]) -> dict:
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
        dst = pathlib.Path("/bins") / d
        if dst.exists():
            shutil.rmtree(dst)
        if rc == 0 and (work / d / "main").exists():
            dst.mkdir(parents=True)
            shutil.copy2(work / d / "main", dst / "main")
        return d, rc, log[-6000:]

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, jobs))
    VOL.commit()
    return {d: {"rc": rc, "log": log} for d, rc, log in res}


@app.function(gpu=GPU, cpu=4.0, memory=16384, timeout=3600, volumes={"/bins": VOL}, max_containers=8)
def run(src_tgz: bytes, b: dict, rounds: int) -> dict:
    """Run one program's three variants back to back in this container."""
    import shutil
    import subprocess
    import tempfile
    import time

    work = pathlib.Path(tempfile.mkdtemp())
    _untar(src_tgz, work)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    for v in VARIANTS:
        src = pathlib.Path("/bins") / f"{b['name']}-{v}" / "main"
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
        t0 = time.monotonic()
        while time.monotonic() - t0 < limit:
            q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout.strip()
            idle = q.splitlines() and q.splitlines()[0].strip() == "0"
            if idle and gpu_temp() <= base_temp + 4:
                break
            time.sleep(2.0)
        time.sleep(2.0)

    res: dict = {}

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
    order = [v for v in ("cuda", "cu2sycl", "syclomatic", "sycl") if v in VARIANTS]
    present = [v for v in order if (work / f"{b['name']}-{v}" / "main").exists()]
    for rnd in range(rounds):
        long_ = any(x["wall"] > 30 for xs in res.values() for x in xs)
        if rnd > 0 and long_:
            for v in present:
                xs = res.get(v, [])
                if xs and not xs[0]["timed_out"] and xs[0]["wall"] <= 60:
                    run_one(v)
            break
        for v in (present if rnd % 2 == 0 else list(reversed(present))):
            if any(x["timed_out"] for x in res.get(v, [])):
                continue
            run_one(v)
    return {"gpu": gpu, "name": b["name"], "runs": res}


@app.local_entrypoint()
def main(rounds: int = 2, shards: int = 6, build_only: bool = False, skip_build: bool = False):
    here = pathlib.Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import holdout  # noqa: E402  (also imports bench/hecbench/hec.py)
    hec = holdout.hec

    doc = json.loads(holdout.MANIFEST.read_text())
    suite = doc["benchmarks"]
    stage = holdout.STAGE
    logs_path = holdout.WORK / "modal_build.json"
    logs = json.loads(logs_path.read_text()) if logs_path.exists() else {}
    if not skip_build:
        src_tgz = _tar(stage, sorted(p.name for p in stage.iterdir()))
        print(f"{len(suite)} programs, source tarball {len(src_tgz) / 1e6:.1f} MB")
        jobs = [{"name": b["name"], "variant": v, "cmd": c}
                for b in suite for v, c in hec.build_commands(b, "gpu").items() if v in VARIANTS]
        shards = max(1, min(shards, len(jobs)))
        for r in build.map([src_tgz] * shards, [jobs[i::shards] for i in range(shards)]):
            for d, x in r.items():
                if d.endswith("-syclomatic"):
                    x["c2s"] = hec.c2s_stats(x["log"])
            logs.update(r)
        logs_path.write_text(json.dumps(logs, indent=1), encoding="utf-8")
        for v in VARIANTS:
            ok = sum(logs.get(f"{b['name']}-{v}", {}).get("rc") == 0 for b in suite)
            print(f"{v}: {ok}/{len(suite)} built")
    if build_only:
        return

    runs, hosts = {}, {}
    tgzs = [_tar(stage, [f"{b['name']}-{v}" for v in VARIANTS if v != "syclomatic"] + list(b["deps"])) for b in suite]
    for r in run.map(tgzs, suite, [rounds] * len(suite), return_exceptions=True):
        if isinstance(r, Exception):
            print(f"run error: {type(r).__name__}")
            continue
        runs[r["name"]] = r["runs"]
        hosts[r["name"]] = r["gpu"]

    rows = []
    for b in suite:
        row = {"name": b["name"], "args": b["args"], "gpu": hosts.get(b["name"], "?")}
        for v in VARIANTS:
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
        rows.append(row)
    gpus = sorted(set(hosts.values()))
    res = {"gpu": gpus[0] if len(gpus) == 1 else ", ".join(gpus), "hecbench_commit": doc["hecbench_commit"],
           "origin": doc["origin"], "rounds": rounds, "benchmarks": rows}
    if SYCLOMATIC:  # aggregates only; the full report is `hec.py c2s-report`
        path = holdout.RESULTS.with_name("holdout_syclomatic.json")
        path.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {path}")
        print("\n".join(hec.syclomatic_lines(hec.four_way(rows), per_program=False)))
        return
    holdout.RESULTS.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {holdout.RESULTS}")
    sys.argv = ["holdout.py", "report"]
    holdout.main()
