"""Run the semantic test programs (tests/programs/*.cu) on an NVIDIA GPU.

    python -m modal run tools/modal_gpu_programs.py [--only a,b] [--dir DIR]

The multi-file projects under tests/projects/ (see tools/projects.py) run
too: translated together, each unit compiled separately and linked.

tests/test_programs.py runs the translations on the SYCL CPU device; this
builds them for the CUDA backend instead (DPC++ nvptx64), so NVIDIA-only
runtime paths (inline PTX atomics and shuffles) are exercised. Each program
is also built with nvcc as a check of the test itself. Translation happens
locally from the working tree.
"""
from __future__ import annotations

import io
import re
import os
import pathlib
import shutil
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


SYCL_FLAGS = (f"-fsycl -fsycl-targets=nvptx64-nvidia-cuda --cuda-path=/usr/local/cuda "
              f"-Xsycl-target-backend --offload-arch=sm_{SM} -O2 -std=c++17 -w")


# Programs whose native CUDA reference build is expected to fail on the L4 (the translation is what
# is tested; these check cu2sycl's documented behaviour or use what nvcc sm_89 does not accept).
# Shown as cuda=EXPECTED; a reference failure not listed here is shown as cuda=FAIL-NEW.
KNOWN_CUDA_REF = {
    "device_info": "expects cudaDevAttrCooperativeLaunch == 0, as cu2sycl reports; the L4 reports 1",
    "unsupported_paths": "expects cudaDevAttrCooperativeLaunch == 0, as cu2sycl reports; the L4 reports 1",
    "fast_mod_div_bounds": "cuda::fast_mod_div needs a newer CUDA (libcu++) than the image's nvcc",
    "raw_funnel_fastdiv": "cuda::fast_mod_div needs a newer CUDA (libcu++) than the image's nvcc",
    "launch_ex_pdl": "griddepcontrol (programmatic dependent launch) needs sm_90; the L4 is sm_89",
    "launch_forms": "static-member __global__ kernels: accepted by cu2sycl, rejected by nvcc",
    "minmax_adl": "ambiguous min/max overloads under nvcc's own device overloads; cu2sycl resolves them",
    "vector_ops_lookup": "includes helper_math.h from cuda-samples, not in the CUDA image",
}


@app.function(gpu=GPU, cpu=8.0, memory=16384, timeout=3600)
def run(tgz: bytes, names: list[str], projects: dict | None = None) -> dict:
    """projects: name -> {"sycl": cmd, "cuda": cmd}, built in projects/<name>
    (translation) and projects/<name>/cuda (the CUDA sources)."""
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    w = pathlib.Path(tempfile.mkdtemp())
    with tarfile.open(fileobj=io.BytesIO(tgz), mode="r:gz") as t:
        t.extractall(w, filter="data")
    sy = f"clang++ {SYCL_FLAGS} -I runtime"
    projects = projects or {}
    jobs = {}   # key -> {variant: (cwd, build command, executable)}
    for n in names:
        # a program may ask for host compiler flags ('// cu2sycl-test: host-flags=-fno-exceptions')
        m = re.search(r"cu2sycl-test: host-flags=(.*)", (w / f"{n}.cu").read_text(errors="replace"))
        hf = m.group(1).strip() if m else ""
        xc = " ".join(f"-Xcompiler {x}" for x in hf.split())
        jobs[n] = {"sycl": (w, f"{sy} {hf} {n}.cpp -o {n}.sycl", f"./{n}.sycl"),
                   "cuda": (w, f"nvcc -O2 -std=c++17 -w --extended-lambda -arch=sm_{SM} {xc} {n}.cu -o {n}.cuda -lcublas -lcublasLt -lcurand -lcusparse -lcufft -lcusolver", f"./{n}.cuda")}
    for n, c in projects.items():
        d = w / "projects" / n
        jobs[f"project:{n}"] = {"sycl": (d, c["sycl"], f"./{n}.bin"), "cuda": (d / "cuda", c["cuda"], f"./{n}.cuda")}

    def build(k):
        out = {}
        for v, (cwd, cmd, _) in jobs[k].items():
            r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
            out[v] = r.returncode, (r.stdout + r.stderr)[-3000:]
        return k, out

    with ThreadPoolExecutor(8) as ex:
        built = dict(ex.map(build, jobs))
    res = {}
    for k in jobs:
        res[k] = {}
        for v in ("cuda", "sycl"):
            rc, log = built[k][v]
            if rc:
                res[k][v] = {"build_rc": rc, "log": log}
                continue
            cwd, _, exe = jobs[k][v]
            try:
                r = subprocess.run([exe], cwd=cwd, capture_output=True, text=True, timeout=120)
                res[k][v] = {"rc": r.returncode, "out": (r.stdout + r.stderr)[-2000:]}
            except subprocess.TimeoutExpired:
                res[k][v] = {"rc": "timeout", "out": "timed out after 120 s"}
    return res


@app.local_entrypoint()
def main(only: str = "", dir: str = "", show: bool = False):
    """--dir runs every single-file *.cu program under DIR instead (OK or PASS = success).
    --show prints every run's output (for programs that report timings)."""
    import tempfile
    sys.path.insert(0, str(ROOT / "tools"))
    import projects as P

    src_dir = pathlib.Path(dir) if dir else ROOT / "tests" / "programs"
    files = {p.stem: p for p in sorted(src_dir.rglob("*.cu") if dir else src_dir.glob("*.cu"))}
    progs = sorted(files)
    projs = [] if dir else P.names()
    if only:
        sel = set(only.split(","))
        progs = [p for p in progs if p in sel]
        projs = [p for p in projs if p in sel]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    buf = io.BytesIO()
    projects = {}
    tmp = pathlib.Path(tempfile.mkdtemp())
    try:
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
            for n in projs:
                r = P.translate(n, tmp / n)
                if r.returncode:
                    print(f"--- project {n}: cu2sycl rc={r.returncode}\n{r.stderr[-2000:]}")
                t.add(tmp / n, arcname=f"projects/{n}")
                t.add(P.PROJ_DIR / n, arcname=f"projects/{n}/cuda")
                projects[n] = {"sycl": P.sycl_script(n, "clang++", SYCL_FLAGS, "../../runtime"),
                               "cuda": P.nvcc_command(n, SM)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    res = run.remote(buf.getvalue(), progs, projects)
    bad = 0
    new_ref, fixed_ref = [], []
    for n, r in res.items():
        line = []
        for v in ("cuda", "sycl"):
            x = r[v]
            ok = x.get("rc") == 0 and ("OK" in x.get("out", "") or "PASS" in x.get("out", ""))
            bad += v == "sycl" and not ok
            if v == "cuda" and n in KNOWN_CUDA_REF and not dir:
                line.append("cuda=OK (listed as expected to fail)" if ok else "cuda=EXPECTED")
                if ok:
                    fixed_ref.append(n)
                continue
            st = 'OK' if ok else ('BUILD-FAIL' if 'build_rc' in x else 'FAIL rc=%s' % x.get('rc'))
            if v == "cuda" and not ok and not dir:
                st, _ = st + " NEW", new_ref.append(n)
            line.append(f"{v}={st}")
            if not ok or show:
                print(f"--- {n} [{v}]\n{x.get('log') or x.get('out')}")
        print(f"{n:28s} {' '.join(line)}")
    print(f"{len(res) - bad}/{len(res)} translated programs OK on {GPU}")
    if new_ref:
        print(f"CUDA reference failures not in KNOWN_CUDA_REF: {', '.join(new_ref)}")
    if fixed_ref:
        print(f"CUDA references now passing (remove from KNOWN_CUDA_REF): {', '.join(fixed_ref)}")
    if bad:
        raise SystemExit(1)
