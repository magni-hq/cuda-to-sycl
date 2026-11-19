"""Build integration on Modal: the synthetic projects in tests/build_integration
built with real nvcc and with cu2sycl-cc, then run.

    python -m modal run tools/modal_build_integration.py            # NVIDIA L4: CUDA, SYCL GPU, SYCL CPU
    python -m modal run tools/modal_build_integration.py --cpu-only # no GPU: builds, SYCL CPU runs only
    python -m modal run tools/modal_build_integration.py --only cmake-sycl-gpu,make-sycl-gpu

cu2sycl is pip-installed from the working tree (console scripts and the CMake
toolchain as a user gets them).  SYCL jobs run without nvcc on PATH; the CUDA
toolkit stays installed only for DPC++'s NVIDIA target (--cuda-path).

Jobs:
  cmake-cuda          CMake, real nvcc
  cmake-sycl-gpu      CMake + cu2sycl toolchain file, nvptx64 sm_89; then an
                      incremental rebuild after a header edit
  cmake-sycl-cpu      CMake + cu2sycl toolchain file, default SPIR-V target, OpenCL CPU device
  cmake-direct-gpu    CMake with -DCMAKE_CUDA_COMPILER=cu2sycl-cc -DCMAKE_CXX_COMPILER=cu2sycl-cxx
  make-cuda           make (nvcc)
  make-sycl-gpu       make NVCC=cu2sycl-cc CXX=cu2sycl-cxx, nvptx64
  make-sycl-cpu       the same, default target, OpenCL CPU device
  make-shims-gpu      a Makefile that hard-codes nvcc and g++ (bench/realproj/smoke/mk, read only),
                      built through cu2sycl-cc --make-shims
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
DPCPP_URL = "https://github.com/intel/llvm/releases/download/v7.2.0/sycl_linux.tar.gz"
OCL_URL = "https://github.com/intel/llvm/releases/download/2026-WW42/oclcpuexp-2026.23.10.0.02_160000_rel.tar.gz"
TBB_URL = "https://github.com/uxlfoundation/oneTBB/releases/download/v2023.2.0/oneapi-tbb-2023.2.0-lin.tgz"
BASE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

image = (
    # the first layers are those of tools/modal_gpu_programs.py (shared cache); cmake comes from PyPI
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "libzstd1", "zlib1g")
    .run_commands(f"mkdir -p /opt/dpcpp && curl -fsSL {DPCPP_URL} | tar -xz -C /opt/dpcpp")
    .env({"PATH": "/opt/dpcpp/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
          "LD_LIBRARY_PATH": "/opt/dpcpp/lib:/usr/local/cuda/lib64", "ONEAPI_DEVICE_SELECTOR": "cuda:gpu"})
    .pip_install("cmake==3.28.4")
    .run_commands(f"mkdir -p /opt/ocl && curl -fsSL {TBB_URL} | tar -xz -C /opt/ocl && "
                  f"mkdir -p /opt/ocl/cpu && curl -fsSL {OCL_URL} | tar -xz -C /opt/ocl/cpu && "
                  "for f in libtbb.so libtbb.so.12 libtbbmalloc.so libtbbmalloc.so.2; do "
                  "ln -sfn /opt/ocl/oneapi-tbb-2023.2.0/lib/intel64/gcc4.8/$f /opt/ocl/cpu/x64/$f; done && "
                  "mkdir -p /opt/ocl/vendors && echo /opt/ocl/cpu/x64/libintelocl.so > /opt/ocl/vendors/intel_expcpu.icd")
    .env({"PATH": f"/opt/dpcpp/bin:/usr/local/cuda/bin:{BASE_PATH}",
          "LD_LIBRARY_PATH": "/opt/dpcpp/lib:/opt/ocl/cpu/x64:/usr/local/cuda/lib64",
          "OCL_ICD_VENDORS": "/opt/ocl/vendors"})
)
app = modal.App("cu2sycl-build-integration", image=image)

W = pathlib.Path("/work")
SM = "89"


def sh(cmd: str, cwd, env: dict, timeout: int = 1800) -> tuple[int, str]:
    try:
        r = subprocess.run(["bash", "-c", "set -o pipefail; " + cmd], cwd=cwd, env=env, capture_output=True,
                           text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        return -9, f"timeout\n{e.stdout or ''}{e.stderr or ''}"


def job(name: str, gpu: bool) -> dict:
    import shutil
    proj, variant = name.split("-", 1)
    d = W / "jobs" / name
    shutil.rmtree(d, ignore_errors=True)
    src = {"cmake": W / "bi" / "cmake_project", "make": W / "bi" / "make_project",
           "make-shims": W / "smoke_mk"}["make-shims" if variant.startswith("shims") else proj]
    shutil.copytree(src, d / "src")
    p, b = d / "src", d / "build"
    sycl = "sycl" in variant or "direct" in variant or "shims" in variant
    cpu_dev = variant.endswith("cpu")
    env = dict(os.environ)
    if sycl:
        env["PATH"] = f"/opt/dpcpp/bin:{BASE_PATH}"           # no nvcc
        env.pop("CUDA_PATH", None)
        if not cpu_dev:
            env["CU2SYCL_TARGET"] = "nvptx64-nvidia-cuda"
    run_env = dict(env, ONEAPI_DEVICE_SELECTOR="opencl:cpu" if cpu_dev else "cuda:gpu")
    steps = []

    def step(label, cmd, cwd, e=env, timeout=1800):
        rc, out = sh(cmd, cwd, e, timeout)
        steps.append({"step": label, "rc": rc, "cmd": cmd, "log": out[-6000:]})
        return rc, out

    can_run = gpu or cpu_dev
    if proj == "cmake":
        if variant == "cuda":
            cfg = f"cmake -S {p} -B {b} -DCMAKE_CUDA_ARCHITECTURES={SM}"
        elif variant == "direct-gpu":
            cfg = (f"cmake -S {p} -B {b} -DCMAKE_CUDA_ARCHITECTURES={SM} -DCMAKE_CUDA_COMPILER=$(which cu2sycl-cc) "
                   f"-DCMAKE_CXX_COMPILER=$(which cu2sycl-cxx)")
        else:
            cfg = f"cmake -S {p} -B {b} -DCMAKE_CUDA_ARCHITECTURES={SM} -DCMAKE_TOOLCHAIN_FILE=$(cu2sycl-cc --cmake-toolchain)"
        if step("configure", cfg, d)[0]:
            return {"name": name, "ok": False, "steps": steps}
        if step("build", f"cmake --build {b} -j8 -v", d)[0]:
            return {"name": name, "ok": False, "steps": steps}
        ok = True
        if can_run:
            rc, out = step("run", f"{b}/app", b, run_env, 600)
            ok = rc == 0 and "OK" in out
        if variant == "sycl-gpu":
            # incremental: a header edit rebuilds the units that include it (dependency files point at the sources)
            with open(p / "include" / "kern.cuh", "a") as f:
                f.write("// edited\n")
            rc, out = step("rebuild", f"cmake --build {b} -j8 -v", d)
            rebuilt = sum(x in out for x in ("scale.cu.o", "reduce.cu.o", "main.cpp.o"))
            steps.append({"step": "incremental", "rc": 0 if rebuilt == 3 else 1,
                          "cmd": "count rebuilt objects", "log": f"rebuilt {rebuilt}/3 objects after a kern.cuh edit"})
            ok = ok and rc == 0 and rebuilt == 3
            if can_run:
                rc, out = step("rerun", f"{b}/app", b, run_env, 600)
                ok = ok and rc == 0 and "OK" in out
        return {"name": name, "ok": ok, "steps": steps, "ran": can_run}
    # make
    if variant == "cuda":
        cmd = "make -j4"
    elif variant.startswith("shims"):
        cmd = "cu2sycl-cc --make-shims /tmp/shims-$$ >/dev/null && PATH=/tmp/shims-$$:$PATH make -j4 CUDA_PATH=$(cu2sycl-cc --print-toolkit)"
    else:
        cmd = "make -j4 NVCC=cu2sycl-cc CXX=cu2sycl-cxx CUDA_PATH=$(cu2sycl-cc --print-toolkit)"
    if step("build", cmd, p)[0]:
        return {"name": name, "ok": False, "steps": steps}
    ok = True
    if can_run:
        rc, out = step("run", "./app 1000" if variant.startswith("shims") else "./app", p, run_env, 600)
        ok = rc == 0 and ("OK" in out or (variant.startswith("shims") and "sum 5000.0" in out))
    return {"name": name, "ok": ok, "steps": steps, "ran": can_run}


def _setup(tgz: bytes) -> None:
    import shutil
    shutil.rmtree(W, ignore_errors=True)
    W.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(tgz), mode="r:gz") as t:
        t.extractall(W, filter="data")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(W / "pkg")], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout + r.stderr)


def _run_all(tgz: bytes, names: list[str], gpu: bool) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor
    _setup(tgz)
    info = sh("cmake --version | head -1; clang++ --version | head -1; cu2sycl-cc --version | tail -2; "
              "which nvcc; which cu2sycl-cc", W, dict(os.environ))[1]
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda n: job(n, gpu), names))
    return [{"name": "env", "ok": True, "steps": [{"step": "info", "rc": 0, "cmd": "", "log": info}]}] + res


@app.function(gpu="L4", cpu=8.0, memory=16384, timeout=3600)
def run_gpu(tgz: bytes, names: list[str]) -> list[dict]:
    return _run_all(tgz, names, True)


@app.function(cpu=8.0, memory=16384, timeout=3600)
def run_cpu(tgz: bytes, names: list[str]) -> list[dict]:
    return _run_all(tgz, names, False)


JOBS = ["cmake-cuda", "cmake-sycl-gpu", "cmake-sycl-cpu", "cmake-direct-gpu",
        "make-cuda", "make-sycl-gpu", "make-sycl-cpu", "make-shims-gpu"]


@app.local_entrypoint()
def main(only: str = "", cpu_only: bool = False, verbose: bool = False):
    names = [n for n in JOBS if not only or n in only.split(",")]
    buf = io.BytesIO()
    skip = {"__pycache__", ".pytest_cache"}
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        flt = (lambda ti: None if set(pathlib.Path(ti.name).parts) & skip else ti)
        t.add(ROOT / "src", arcname="pkg/src", filter=flt)
        t.add(ROOT / "pyproject.toml", arcname="pkg/pyproject.toml")
        t.add(ROOT / "README.md", arcname="pkg/README.md")
        t.add(ROOT / "tests" / "build_integration", arcname="bi", filter=flt)
        t.add(ROOT / "bench" / "realproj" / "smoke" / "mk", arcname="smoke_mk", filter=flt)
    res = (run_cpu if cpu_only else run_gpu).remote(buf.getvalue(), names)
    bad = 0
    for r in res:
        if r["name"] == "env":
            print(r["steps"][0]["log"].strip())
            continue
        status = "OK" if r["ok"] else "FAIL"
        if r["ok"] and not r.get("ran", True):
            status = "BUILT (not run: no GPU)"
        bad += not r["ok"]
        print(f"{r['name']:20s} {status}   " + " ".join(f"{s['step']}={s['rc']}" for s in r["steps"]))
        for s in r["steps"]:
            if s["step"] in ("run", "rerun", "incremental") and s["rc"] == 0:
                print("    " + s["log"].strip().replace("\n", "\n    ")[-400:])
            if s["rc"] or (verbose and s["step"] in ("build", "configure")):
                print(f"--- {r['name']} [{s['step']}] $ {s['cmd']}\n{s['log']}")
    print(f"{len(res) - 1 - bad}/{len(res) - 1} jobs passed")
    if bad:
        raise SystemExit(1)
