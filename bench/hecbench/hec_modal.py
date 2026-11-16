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
import sys
import tarfile

import modal

GPU = os.environ.get("CU2SYCL_MODAL_GPU", "L4")
SM = {"L4": "89", "A10G": "86", "T4": "75", "A100": "80", "H100": "90", "L40S": "89"}[GPU]
DPCPP_URL = "https://github.com/intel/llvm/releases/download/v7.2.0/sycl_linux.tar.gz"

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "libzstd1", "zlib1g")
    .run_commands(f"mkdir -p /opt/dpcpp && curl -fsSL {DPCPP_URL} | tar -xz -C /opt/dpcpp")
    .env({
        "PATH": "/opt/dpcpp/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LD_LIBRARY_PATH": "/opt/dpcpp/lib:/usr/local/cuda/lib64",
        "CU2SYCL_SYCLCXX": "/opt/dpcpp/bin/clang++",
        "CU2SYCL_SM": SM,
        "SYCL_CUDA_FLAGS": "-fsycl -fsycl-targets=nvptx64-nvidia-cuda --cuda-path=/usr/local/cuda "
                           f"-Xsycl-target-backend --offload-arch=sm_{SM}",
        "ONEAPI_DEVICE_SELECTOR": "cuda:gpu",
    })
)
app = modal.App("cu2sycl-hecbench", image=image)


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


@app.function(cpu=16.0, memory=32768, timeout=3600)
def build(src_tgz: bytes, jobs: list[dict]) -> dict:
    """jobs: [{name, variant, cmd}] -> builds in parallel; returns binaries + logs."""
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
        return d, rc, log[-6000:]

    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(one, jobs))
    built = [f"{d}/main" for d, rc, _ in res if rc == 0 and (work / d / "main").exists()]
    return {"logs": {d: {"rc": rc, "log": log} for d, rc, log in res}, "bins": _tar(work, built)}


@app.function(gpu=GPU, cpu=4.0, memory=16384, timeout=3600)
def run(src_tgz: bytes, bins_tgz: list[bytes], benches: list[dict], rounds: int) -> dict:
    import subprocess
    import tempfile
    import time

    work = pathlib.Path(tempfile.mkdtemp())
    _untar(src_tgz, work)
    for b in bins_tgz:
        _untar(b, work)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    out = {}
    for b in benches:
        res = {}
        for rnd in range(rounds):
            for v in ("cuda", "sycl", "cu2sycl"):
                d = work / f"{b['name']}-{v}"
                if not (d / "main").exists():
                    continue
                (d / "main").chmod(0o755)
                t0 = time.monotonic()
                try:
                    r = subprocess.run(f"./main {b['args']}", shell=True, cwd=d, capture_output=True, timeout=300)
                    rc, txt, to = r.returncode, (r.stdout + r.stderr).decode(errors="replace"), False
                except subprocess.TimeoutExpired as e:
                    rc, txt, to = -9, ((e.stdout or b"") + (e.stderr or b"")).decode(errors="replace"), True
                res.setdefault(v, []).append({"rc": rc, "out": txt[-8000:], "wall": time.monotonic() - t0,
                                              "timed_out": to})
                if to:
                    break
        out[b["name"]] = res
    return {"gpu": gpu, "runs": out}


@app.local_entrypoint()
def main(only: str = "", shards: int = 6, rounds: int = 2, build_only: bool = False, variants: str = ""):
    here = pathlib.Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import hec  # noqa: E402

    suite_doc = json.loads(hec.SUITE.read_text())
    suite = suite_doc["benchmarks"]
    if only:
        keep = set(only.split(","))
        suite = [b for b in suite if b["name"] in keep]
    stage = hec.STAGE
    names = {p.name for p in stage.iterdir()}
    src_tgz = _tar(stage, sorted(names))
    print(f"{len(suite)} benchmarks, source tarball {len(src_tgz) / 1e6:.1f} MB")

    want = set(variants.split(",")) if variants else {"cuda", "sycl", "cu2sycl"}
    jobs = [{"name": b["name"], "variant": v, "cmd": c}
            for b in suite for v, c in hec.build_commands(b, "gpu").items() if v in want]
    shard_jobs = [jobs[i::shards] for i in range(shards)]
    built = list(build.map([src_tgz] * shards, shard_jobs))
    logs = {}
    for r in built:
        logs.update(r["logs"])
    bins = [r["bins"] for r in built]
    ok = sum(1 for x in logs.values() if x["rc"] == 0)
    print(f"built {ok}/{len(jobs)}")
    if build_only:
        dst = hec.WORK / "modal_build.json"
        dst.write_text(json.dumps(logs, indent=1), encoding="utf-8")
        for v in sorted(want):
            bad = sorted(k[: -len(v) - 1] for k, x in logs.items() if k.endswith("-" + v) and x["rc"] != 0)
            print(f"{v}: {sum(1 for k, x in logs.items() if k.endswith('-' + v) and x['rc'] == 0)} ok, "
                  f"failed: {','.join(bad)}")
        return

    bshards = [suite[i::shards] for i in range(shards)]
    runs = list(run.map([src_tgz] * shards, [bins] * shards, bshards, [rounds] * shards))
    gpu = runs[0]["gpu"]
    allruns = {}
    for r in runs:
        allruns.update(r["runs"])

    rows = []
    for b in suite:
        row = {"name": b["name"], "args": b["args"]}
        for v in ("cuda", "sycl", "cu2sycl"):
            lg = logs.get(f"{b['name']}-{v}", {"rc": None, "log": ""})
            rr = allruns.get(b["name"], {}).get(v, [])
            ent = {"built": lg["rc"] == 0, "build_log": "" if lg["rc"] == 0 else lg["log"][-3000:]}
            if rr:
                ent["passed"] = all(hec.passed(x["out"], x["rc"]) for x in rr)
                ent["timed_out"] = any(x["timed_out"] for x in rr)
                ms = [hec.parse_metrics(x["out"]) for x in rr]
                best = {}
                for m in ms:
                    for k, val in m.items():
                        better = (lambda a, c: a > c) if hec.higher_is_better(k) else (lambda a, c: a < c)
                        if k not in best or better(val, best[k]):
                            best[k] = val
                ent["metrics"] = best
                ent["wall_s"] = min(x["wall"] for x in rr)
                ent["output"] = rr[-1]["out"][-2500:]
            row[v] = ent
        rows.append(row)
    res = {"gpu": gpu, "hecbench_commit": suite_doc["hecbench_commit"], "rounds": rounds, "benchmarks": rows}
    dst = hec.RESULTS if not only else hec.RESULTS.with_name("hecbench_partial.json")
    dst.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {dst}")
    sys.argv = ["hec.py", "report", "--input", str(dst), "--output", str(dst.with_suffix(".md"))]
    hec.main()
