"""Run the semantic test programs (tests/programs/*.cu) on an NVIDIA GPU.

    python -m modal run tools/modal_gpu_programs.py [--only a,b] [--dir DIR]

tests/test_programs.py runs the translations on the SYCL CPU device; this
builds them for the CUDA backend instead (DPC++ nvptx64), so NVIDIA-only
runtime paths (inline PTX atomics and shuffles) are exercised. Each program
is also built with nvcc as a check of the test itself. Translation happens
locally from the working tree.
"""
from __future__ import annotations

import io
import os
import pathlib
import subprocess
import sys
import tarfile

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
GPU = os.environ.get("CU2SYCL_MODAL_GPU", "L4")
SM = {"L4": "89", "A10G": "86", "T4": "75", "A100": "80", "H100": "90"}[GPU]
DPCPP_URL = "https://github.com/intel/llvm/releases/download/v7.2.0/sycl_linux.tar.gz"

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "libzstd1", "zlib1g")
    .run_commands(f"mkdir -p /opt/dpcpp && curl -fsSL {DPCPP_URL} | tar -xz -C /opt/dpcpp")
    .env({"PATH": "/opt/dpcpp/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
          "LD_LIBRARY_PATH": "/opt/dpcpp/lib:/usr/local/cuda/lib64", "ONEAPI_DEVICE_SELECTOR": "cuda:gpu"})
)
app = modal.App("cu2sycl-gpu-programs", image=image)


@app.function(gpu=GPU, cpu=8.0, memory=16384, timeout=3600)
def run(tgz: bytes, names: list[str]) -> dict:
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    w = pathlib.Path(tempfile.mkdtemp())
    with tarfile.open(fileobj=io.BytesIO(tgz), mode="r:gz") as t:
        t.extractall(w, filter="data")
    sy = (f"clang++ -fsycl -fsycl-targets=nvptx64-nvidia-cuda --cuda-path=/usr/local/cuda "
          f"-Xsycl-target-backend --offload-arch=sm_{SM} -O2 -std=c++17 -w -I runtime")

    def build(n):
        out = {}
        for v, cmd in (("sycl", f"{sy} {n}.cpp -o {n}.sycl"),
                       ("cuda", f"nvcc -O2 -std=c++17 -w --extended-lambda -arch=sm_{SM} {n}.cu -o {n}.cuda -lcublas -lcublasLt -lcurand -lcusparse -lcufft -lcusolver")):
            r = subprocess.run(cmd, shell=True, cwd=w, capture_output=True, text=True)
            out[v] = r.returncode, (r.stdout + r.stderr)[-3000:]
        return n, out

    with ThreadPoolExecutor(8) as ex:
        built = dict(ex.map(build, names))
    res = {}
    for n in names:
        res[n] = {}
        for v in ("cuda", "sycl"):
            rc, log = built[n][v]
            if rc:
                res[n][v] = {"build_rc": rc, "log": log}
                continue
            try:
                r = subprocess.run([f"./{n}.{v}"], cwd=w, capture_output=True, text=True, timeout=120)
                res[n][v] = {"rc": r.returncode, "out": (r.stdout + r.stderr)[-2000:]}
            except subprocess.TimeoutExpired:
                res[n][v] = {"rc": "timeout", "out": "timed out after 120 s"}
    return res


@app.local_entrypoint()
def main(only: str = "", dir: str = ""):
    """--dir runs every single-file *.cu program under DIR instead (OK or PASS = success)."""
    src_dir = pathlib.Path(dir) if dir else ROOT / "tests" / "programs"
    files = {p.stem: p for p in sorted(src_dir.rglob("*.cu") if dir else src_dir.glob("*.cu"))}
    progs = sorted(files)
    if only:
        progs = [p for p in progs if p in set(only.split(","))]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(ROOT / "src" / "cu2sycl" / "runtime", arcname="runtime")
        for n in progs:
            src = files[n]
            r = subprocess.run([sys.executable, "-m", "cu2sycl", str(src), "--stdout", "-q"], env=env,
                               capture_output=True, text=True, encoding="utf-8")
            data = r.stdout.encode()
            ti = tarfile.TarInfo(f"{n}.cpp")
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
            t.add(src, arcname=f"{n}.cu")
    res = run.remote(buf.getvalue(), progs)
    bad = 0
    for n, r in res.items():
        line = []
        for v in ("cuda", "sycl"):
            x = r[v]
            ok = x.get("rc") == 0 and ("OK" in x.get("out", "") or "PASS" in x.get("out", ""))
            bad += v == "sycl" and not ok
            line.append(f"{v}={'OK' if ok else ('BUILD-FAIL' if 'build_rc' in x else 'FAIL rc=%s' % x.get('rc'))}")
            if not ok:
                print(f"--- {n} [{v}]\n{x.get('log') or x.get('out')}")
        print(f"{n:28s} {' '.join(line)}")
    print(f"{len(res) - bad}/{len(res)} translated programs OK on {GPU}")
    if bad:
        raise SystemExit(1)
