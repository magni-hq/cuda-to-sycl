"""Modal GPU harness for cu2sycl benchmarks.

Image: NVIDIA CUDA devel (nvcc) + Intel open-source DPC++ (intel/llvm, with the
CUDA Unified-Runtime adapter so ``clang++ -fsycl -fsycl-targets=nvptx64-nvidia-cuda``
works) + SYCLomatic (c2s + dpct headers) + python3.

Usage
-----
    modal run bench/harness/modal_app.py::smoke          # end-to-end smoke test
    CU2SYCL_MODAL_GPU=A10G modal run bench/harness/modal_app.py::smoke

From Python (e.g. the benchmark driver)::

    import modal
    run_job = modal.Function.from_name("cu2sycl-bench", "run_job")   # if deployed
    # or, inside `with app.run():`, call run_job.remote(...) directly.
    res = run_job.remote({"a.cu": b"..."}, ["nvcc -O3 -arch=sm_$CU2SYCL_SM a.cu -o a", "./a"], 600)

Inside every command the following env vars are available:
    CU2SYCL_SM        compute capability without the dot, e.g. "89" for L4
    CU2SYCL_SYCLCXX   DPC++ clang++
    CU2SYCL_C2S       SYCLomatic c2s
    CU2SYCL_CUDA_PATH /usr/local/cuda
    DPCT_INC          dpct helper header dir
    SYCL_CUDA_FLAGS   "-fsycl -fsycl-targets=nvptx64-nvidia-cuda --cuda-path=... \
                       -Xsycl-target-backend --offload-arch=sm_$CU2SYCL_SM"
    ONEAPI_DEVICE_SELECTOR=cuda:gpu
"""

from __future__ import annotations

import os
import pathlib

import modal

GPU = os.environ.get("CU2SYCL_MODAL_GPU", "L4")

CUDA_IMAGE = "nvidia/cuda:12.9.1-devel-ubuntu24.04"
DPCPP_VER = "v7.2.0"
DPCPP_URL = f"https://github.com/intel/llvm/releases/download/{DPCPP_VER}/sycl_linux.tar.gz"
C2S_VER = "20260928"
C2S_URL = f"https://github.com/oneapi-src/SYCLomatic/releases/download/{C2S_VER}/linux_release.tgz"

image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "libzstd1", "zlib1g", "time")
    .run_commands(
        f"mkdir -p /opt/dpcpp && curl -fsSL {DPCPP_URL} | tar -xz -C /opt/dpcpp",
        f"mkdir -p /opt/syclomatic && curl -fsSL {C2S_URL} | tar -xz -C /opt/syclomatic",
        "/opt/dpcpp/bin/clang++ --version && /opt/syclomatic/bin/c2s --version",
    )
    .env(
        {
            "PATH": "/opt/dpcpp/bin:/opt/syclomatic/bin:/usr/local/cuda/bin:"
            "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "LD_LIBRARY_PATH": "/opt/dpcpp/lib:/usr/local/cuda/lib64",
            "CU2SYCL_SYCLCXX": "/opt/dpcpp/bin/clang++",
            "CU2SYCL_C2S": "/opt/syclomatic/bin/c2s",
            "CU2SYCL_CUDA_PATH": "/usr/local/cuda",
            "CU2SYCL_CUDA_INC": "/usr/local/cuda/include",
            "DPCT_INC": "/opt/syclomatic/include",
            "ONEAPI_DEVICE_SELECTOR": "cuda:gpu",
        }
    )
)

app = modal.App("cu2sycl-bench", image=image)


def _gpu_info() -> dict:
    import subprocess

    def q(args):
        try:
            return subprocess.run(args, capture_output=True, text=True, timeout=60).stdout.strip()
        except Exception as e:  # pragma: no cover
            return f"<error: {e}>"

    csv = q(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,driver_version,memory.total,clocks.max.sm",
            "--format=csv,noheader",
        ]
    )
    parts = [p.strip() for p in csv.splitlines()[0].split(",")] if csv else []
    info = {"query": csv, "nvidia_smi": q(["nvidia-smi"])}
    if len(parts) >= 2:
        info["name"] = parts[0]
        info["compute_cap"] = parts[1]
        info["sm"] = parts[1].replace(".", "")
    return info


@app.function(gpu=GPU, timeout=3600, cpu=4.0, memory=16384)
def run_job(files: dict[str, bytes], commands: list[str], timeout: float = 600) -> dict:
    """Write ``files`` into a fresh workdir and run ``commands`` sequentially.

    Each command runs via ``bash -lc`` in the workdir. ``timeout`` is the total
    budget in seconds; each command gets the remaining budget. Execution stops
    at the first failing command (later commands are reported as skipped).
    """
    import subprocess
    import tempfile
    import time

    gpu = _gpu_info()
    work = pathlib.Path(tempfile.mkdtemp(prefix="cu2sycl_job_"))
    for rel, data in files.items():
        p = (work / rel).resolve()
        if work.resolve() not in p.parents:
            raise ValueError(f"file path escapes workdir: {rel}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, (bytes, bytearray)) else str(data).encode())

    env = dict(os.environ)
    sm = gpu.get("sm", "89")
    env["CU2SYCL_SM"] = sm
    env["SYCL_CUDA_FLAGS"] = (
        "-fsycl -fsycl-targets=nvptx64-nvidia-cuda --cuda-path=/usr/local/cuda "
        f"-Xsycl-target-backend --offload-arch=sm_{sm}"
    )

    results = []
    t_start = time.monotonic()
    failed = False
    for cmd in commands:
        if failed:
            results.append({"cmd": cmd, "skipped": True})
            continue
        remaining = timeout - (time.monotonic() - t_start)
        t0 = time.monotonic()
        try:
            r = subprocess.run(
                ["bash", "-lc", cmd],
                cwd=work,
                env=env,
                capture_output=True,
                timeout=max(1.0, remaining),
            )
            rc, out, err, to = r.returncode, r.stdout, r.stderr, False
        except subprocess.TimeoutExpired as e:
            rc, out, err, to = -9, e.stdout or b"", e.stderr or b"", True
        results.append(
            {
                "cmd": cmd,
                "returncode": rc,
                "stdout": out.decode(errors="replace"),
                "stderr": err.decode(errors="replace"),
                "wall_s": round(time.monotonic() - t0, 4),
                "timed_out": to,
            }
        )
        failed = rc != 0
    return {
        "gpu": gpu,
        "workdir": str(work),
        "results": results,
        "ok": not failed,
        "total_wall_s": round(time.monotonic() - t_start, 3),
    }


SMOKE_SYCL = r"""
#include <sycl/sycl.hpp>
#include <cstdio>
int main() {
  sycl::queue q;
  std::printf("SYCL device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  const int n = 1 << 20;
  float *x = sycl::malloc_shared<float>(n, q);
  q.parallel_for(n, [=](sycl::id<1> i) { x[i] = 2.0f * i[0]; }).wait();
  int bad = 0;
  for (int i = 0; i < n; ++i) bad += x[i] != 2.0f * i;
  sycl::free(x, q);
  std::printf(bad ? "RESULT: FAIL\n" : "RESULT: PASS\n");
  return bad != 0;
}
"""


@app.local_entrypoint()
def smoke():
    """nvcc build+run, DPC++ nvptx64 build+run (plus feature probe), c2s migrate+build+run."""
    import json

    root = pathlib.Path(__file__).resolve().parents[2]
    sel = root / "tools" / "selftest"
    files = {
        "vadd.cu": (sel / "vadd.cu").read_bytes(),
        "sycl_features.cpp": (sel / "sycl_features.cpp").read_bytes(),
        "smoke_sycl.cpp": SMOKE_SYCL.encode(),
    }
    commands = [
        "nvcc --version | tail -2; clang++ --version | head -1; c2s --version | grep -m1 version",
        "nvcc -O3 -arch=sm_$CU2SYCL_SM vadd.cu -o vadd_cuda",
        "./vadd_cuda",
        "clang++ $SYCL_CUDA_FLAGS -O3 smoke_sycl.cpp -o smoke_sycl",
        "sycl-ls && ./smoke_sycl",
        "clang++ $SYCL_CUDA_FLAGS -O3 sycl_features.cpp -o feat && ./feat",
        "c2s --cuda-include-path=/usr/local/cuda/include --out-root=out vadd.cu > c2s.log 2>&1 || (cat c2s.log; false)",
        "clang++ $SYCL_CUDA_FLAGS -O3 -I$DPCT_INC -Wno-deprecated-declarations out/vadd.dp.cpp -o vadd_sycl && ./vadd_sycl",
    ]
    res = run_job.remote(files, commands, 900)
    print("GPU:", res["gpu"].get("query"))
    for r in res["results"]:
        if r.get("skipped"):
            print(f"[SKIP] {r['cmd']}")
            continue
        status = "OK " if r["returncode"] == 0 else f"ERR {r['returncode']}"
        print(f"[{status}] ({r['wall_s']:.2f}s) {r['cmd']}")
        for stream in ("stdout", "stderr"):
            txt = r[stream].strip()
            if txt and (r["returncode"] != 0 or stream == "stdout"):
                print("    " + "\n    ".join(txt.splitlines()[-25:]))
    print("SMOKE:", "PASS" if res["ok"] else "FAIL", f"total {res['total_wall_s']}s")
    if os.environ.get("CU2SYCL_SMOKE_JSON"):
        pathlib.Path(os.environ["CU2SYCL_SMOKE_JSON"]).write_text(json.dumps(res, indent=2))
