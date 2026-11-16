"""Modal side of the llama.cpp ggml-cuda study (app cu2sycl-ggml).

    python bench/ggml/ggml.py prepare && python bench/ggml/ggml.py coverage
    modal run bench/ggml/ggml_modal.py::frontend    # DPC++ front-end check of the translated backend (CPU)
    modal run bench/ggml/ggml_modal.py::kernels     # build (CPU) + run (L4) the 5-kernel harness

Same image as bench/hecbench/hec_modal.py: CUDA 12.9 devel + DPC++ 7.2 with
the CUDA backend.  Results go to bench/ggml/_work/{frontend,kernels}.json.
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
SYCL_CUDA = ("-fsycl -fsycl-targets=nvptx64-nvidia-cuda --cuda-path=/usr/local/cuda "
             f"-Xsycl-target-backend --offload-arch=sm_{SM}")

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "libzstd1", "zlib1g")
    .run_commands(f"mkdir -p /opt/dpcpp && curl -fsSL {DPCPP_URL} | tar -xz -C /opt/dpcpp")
    .env({
        "PATH": "/opt/dpcpp/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LD_LIBRARY_PATH": "/opt/dpcpp/lib:/usr/local/cuda/lib64",
        "ONEAPI_DEVICE_SELECTOR": "cuda:gpu",
    })
)
app = modal.App("cu2sycl-ggml", image=image)

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE / "_work"
KERNEL_OUT = {"rms_norm": "f32", "softmax": "f32", "rope": "f32", "dequant_q4_0": "f32", "quantize_q8_1": "q8_1"}


def _tar(items: list[tuple[pathlib.Path, str]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for src, arc in items:
            t.add(src, arcname=arc)
    return buf.getvalue()


def _untar(data: bytes, dst: pathlib.Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        t.extractall(dst, filter="data")


# ---------------------------------------------------------------------------
# front-end compile check of the whole translated backend


@app.function(cpu=8.0, memory=32768, timeout=3600)
def check_tus(src_tgz: bytes, tus: list[str]) -> dict:
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    work = pathlib.Path(tempfile.mkdtemp())
    _untar(src_tgz, work)
    inc = ("-Iout/ggml-cuda -Iout -Iout/include -Istubs -Illama/ggml/include -Illama/ggml/src "
           "-DNDEBUG -DGGML_SCHED_MAX_COPIES=4 -DGGML_CUDA_PEER_MAX_BATCH_SIZE=128")

    def one(tu):
        cmd = f"clang++ {SYCL_CUDA} -std=c++17 -fsyntax-only -ferror-limit=0 -Wno-everything {inc} out/{tu}"
        try:
            r = subprocess.run(["bash", "-c", cmd], cwd=work, capture_output=True, timeout=1200)
            rc, log = r.returncode, (r.stdout + r.stderr).decode(errors="replace")
        except subprocess.TimeoutExpired:
            rc, log = -9, "timeout"
        errs = [ln for ln in log.splitlines() if ": error: " in ln or ": fatal error: " in ln]
        return tu, {"rc": rc, "n_errors": len(errs), "errors": errs[:400]}

    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, tus))


@app.local_entrypoint()
def frontend(shards: int = 4):
    out = WORK / "ggml-sycl-out"
    llama = pathlib.Path(os.environ.get("LLAMA_CPP", "../llamacpp-src/llama.cpp"))
    items = [(out, "out"), (WORK / "stubs", "stubs"), (llama / "ggml/include", "llama/ggml/include")]
    items += [(p, f"llama/ggml/src/{p.name}") for p in (llama / "ggml/src").glob("*.h")]
    tgz = _tar(items)
    tus = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.cpp"))
    print(f"{len(tus)} translation units, tarball {len(tgz) / 1e6:.1f} MB")
    res = {}
    for r in check_tus.map([tgz] * shards, [tus[i::shards] for i in range(shards)]):
        res.update(r)
    (WORK / "frontend.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    ok = sum(1 for v in res.values() if v["rc"] == 0)
    print(f"{ok}/{len(res)} translation units pass the DPC++ front end")


# ---------------------------------------------------------------------------
# kernel harness: build on CPU, run on the GPU


@app.function(cpu=8.0, memory=16384, timeout=1800)
def build_kernels(src_tgz: bytes) -> dict:
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    work = pathlib.Path(tempfile.mkdtemp())
    _untar(src_tgz, work)
    jobs = []
    for k in KERNEL_OUT:
        jobs += [(k, "cuda", f"nvcc -O3 -std=c++17 -arch=sm_{SM} -o {k}/cuda.bin {k}/cuda.cu"),
                 (k, "cu2sycl", f"clang++ {SYCL_CUDA} -O3 -std=c++17 -I{k}/cu2sycl/include "
                                f"-o {k}/cu2sycl.bin {k}/cu2sycl/cuda.cpp"),
                 (k, "sycl", f"clang++ {SYCL_CUDA} -O3 -std=c++17 -Wno-narrowing -o {k}/sycl.bin {k}/sycl.cpp")]
        if (work / k / "cu2sycl" / "alt.cpp").exists():  # hand-edited translation for an A/B experiment
            jobs.append((k, "cu2sycl_alt", f"clang++ {SYCL_CUDA} -O3 -std=c++17 -I{k}/cu2sycl/include "
                                           f"-o {k}/cu2sycl_alt.bin {k}/cu2sycl/alt.cpp"))

    def one(j):
        k, v, cmd = j
        r = subprocess.run(["bash", "-c", cmd], cwd=work, capture_output=True, timeout=1200)
        b = work / k / f"{v}.bin"
        return f"{k}/{v}", {"rc": r.returncode, "log": (r.stdout + r.stderr).decode(errors="replace")[-4000:],
                            "bin": b.read_bytes() if r.returncode == 0 and b.exists() else None}

    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, jobs))


@app.function(gpu=GPU, cpu=4.0, memory=16384, timeout=1800)
def run_kernels(bins: dict, rounds: int, iters: int) -> dict:
    import subprocess
    import tempfile

    work = pathlib.Path(tempfile.mkdtemp())
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    res = {}
    for key, data in bins.items():
        d = work / key
        d.mkdir(parents=True)
        (d / "main").write_bytes(data)
        (d / "main").chmod(0o755)
    order = ["cuda", "cu2sycl", "cu2sycl_alt", "sycl"]
    for k in KERNEL_OUT:
        present = [v for v in order if f"{k}/{v}" in bins]
        for rnd in range(rounds):
            for v in (present if rnd % 2 == 0 else present[::-1]):
                d = work / f"{k}/{v}"
                try:
                    r = subprocess.run(["./main", str(iters)], cwd=d, capture_output=True, timeout=300)
                    rc, txt = r.returncode, (r.stdout + r.stderr).decode(errors="replace")
                except subprocess.TimeoutExpired:
                    rc, txt = -9, "timeout"
                ent = res.setdefault(f"{k}/{v}", {"runs": []})
                t = [float(x.split("=")[1]) for x in txt.split() if x.startswith("time_us=")]
                ent["runs"].append({"rc": rc, "time_us": t[0] if t else None, "out": txt[-1500:]})
                if rnd == 0 and (d / "out.bin").exists():
                    ent["output"] = (d / "out.bin").read_bytes()
    return {"gpu": gpu, "results": res}


@app.local_entrypoint()
def kernels(rounds: int = 5, iters: int = 200):
    sys.path.insert(0, str(HERE))
    from compare import compare

    kdir = WORK / "kernels"
    items = []
    for k in KERNEL_OUT:
        items += [(kdir / k / "cuda.cu", f"{k}/cuda.cu"), (kdir / k / "sycl.cpp", f"{k}/sycl.cpp"),
                  (kdir / k / "cu2sycl", f"{k}/cu2sycl")]
    built = build_kernels.remote(_tar(items))
    for key, b in built.items():
        print(f"build {key}: rc={b['rc']}")
        if b["rc"]:
            print(b["log"][-2500:])
    bins = {key: b["bin"] for key, b in built.items() if b["bin"]}
    run = run_kernels.remote(bins, rounds, iters)
    out = {"gpu": run["gpu"], "rounds": rounds, "iters": iters, "kernels": {}}
    for k, kind in KERNEL_OUT.items():
        row = {}
        ref = run["results"].get(f"{k}/cuda", {}).get("output")
        for v in ("cuda", "cu2sycl", "cu2sycl_alt", "sycl"):
            if v == "cu2sycl_alt" and f"{k}/{v}" not in built:
                continue
            e = run["results"].get(f"{k}/{v}")
            b = built.get(f"{k}/{v}", {})
            if not e:
                row[v] = {"built": b.get("rc") == 0, "build_log": b.get("log", "")[-1500:]}
                continue
            times = [x["time_us"] for x in e["runs"] if x["time_us"] is not None]
            row[v] = {"built": True, "rc": [x["rc"] for x in e["runs"]], "best_us": min(times) if times else None,
                      "median_us": sorted(times)[len(times) // 2] if times else None, "times_us": times,
                      "check": compare(ref, e["output"], kind) if ref and e.get("output") else None}
            if any(x["rc"] for x in e["runs"]):
                row[v]["log"] = e["runs"][0]["out"]
        out["kernels"][k] = row
        print(k, {v: (row[v].get("best_us"), (row[v].get("check") or {}).get("ok")) for v in row})
    (WORK / "kernels.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {WORK / 'kernels.json'} ({run['gpu']})")


profile_image = image.run_commands(
    "apt-get update && (apt-get install -y cuda-nsight-systems-12-9 || apt-get install -y nsight-systems-cli) "
    "&& ln -sf $(ls -d /opt/nvidia/nsight-systems/*/bin/nsys /usr/local/cuda/bin/nsys 2>/dev/null | head -1) /usr/local/bin/nsys")


@app.function(gpu=GPU, cpu=4.0, memory=16384, timeout=1800, image=profile_image)
def profile_kernels(bins: dict, iters: int) -> dict:
    """nsys kernel-time summary per binary: separates device time from host
    submission overhead in the harness's per-launch wall time."""
    import shutil
    import subprocess
    import tempfile

    work = pathlib.Path(tempfile.mkdtemp())
    nsys = shutil.which("nsys") or next(iter(sorted(pathlib.Path("/usr/local/cuda").glob("**/bin/nsys"))), None)
    out = {"nsys": str(nsys)}
    for key, data in bins.items():
        d = work / key
        d.mkdir(parents=True)
        (d / "main").write_bytes(data)
        (d / "main").chmod(0o755)
        if not nsys:
            continue
        r = subprocess.run(f"{nsys} profile -o prof -t cuda --force-overwrite true ./main {iters} > run.txt 2>&1; "
                           f"{nsys} stats -r cuda_gpu_kern_sum -f csv prof.nsys-rep",
                           shell=True, cwd=d, capture_output=True, timeout=600)
        out[key] = (r.stdout + r.stderr).decode(errors="replace")[-3000:] + "\n" + (d / "run.txt").read_text()[-300:]
    return out


@app.local_entrypoint()
def profile(only: str = "rms_norm,quantize_q8_1,rope", iters: int = 200):
    kdir = WORK / "kernels"
    keep = only.split(",")
    items = []
    for k in keep:
        items += [(kdir / k / "cuda.cu", f"{k}/cuda.cu"), (kdir / k / "sycl.cpp", f"{k}/sycl.cpp"),
                  (kdir / k / "cu2sycl", f"{k}/cu2sycl")]
    built = build_kernels.remote(_tar(items))
    bins = {key: b["bin"] for key, b in built.items() if b["bin"] and key.split("/")[0] in keep}
    res = profile_kernels.remote(bins, iters)
    (WORK / "profile.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for key, txt in res.items():
        print(f"===== {key}\n{txt}")


# ---------------------------------------------------------------------------
# cuBLAS shim check: harness/gemm_check.cu with cuBLAS vs. translated
# (cu2sycl/cublas.hpp portable GEMM), built and run on the GPU


@app.function(gpu=GPU, cpu=8.0, memory=16384, timeout=1800)
def gemm_run(src_tgz: bytes, iters: int) -> dict:
    import subprocess
    import tempfile

    work = pathlib.Path(tempfile.mkdtemp())
    _untar(src_tgz, work)
    builds = {"cuda": f"nvcc -O3 -std=c++17 -arch=sm_{SM} -o cuda.bin cuda.cu -lcublas",
              "cu2sycl": f"clang++ {SYCL_CUDA} -O3 -std=c++17 -Icu2sycl/include -o cu2sycl.bin cu2sycl/gemm_check.cpp"}
    res = {"gpu": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip()}
    for v, cmd in builds.items():
        r = subprocess.run(["bash", "-c", cmd], cwd=work, capture_output=True, timeout=1200)
        ent = res[v] = {"build_rc": r.returncode, "build_log": (r.stdout + r.stderr).decode(errors="replace")[-3000:]}
        if r.returncode:
            continue
        d = work / f"run_{v}"
        d.mkdir()
        r = subprocess.run([str(work / f"{v}.bin"), str(iters)], cwd=d, capture_output=True, timeout=600)
        ent["rc"], ent["out"] = r.returncode, (r.stdout + r.stderr).decode(errors="replace")[-3000:]
        if (d / "out.bin").exists():
            ent["bin"] = (d / "out.bin").read_bytes()
    return res


@app.local_entrypoint()
def gemm(iters: int = 20):
    import array
    import subprocess

    src = HERE / "harness" / "gemm_check.cu"
    out = WORK / "gemm" / "cu2sycl"
    subprocess.run([sys.executable, "-m", "cu2sycl", str(src), "-o", str(out), "-q"], check=True,
                   cwd=HERE.parents[1], env={**os.environ, "PYTHONPATH": str(HERE.parents[1] / "src")})
    res = gemm_run.remote(_tar([(src, "cuda.cu"), (out, "cu2sycl")]), iters)
    print(res["gpu"])
    for v in ("cuda", "cu2sycl"):
        e = res[v]
        print(f"== {v}: build rc={e['build_rc']} run rc={e.get('rc')}\n{e.get('out', e['build_log'])}")
    summary = {"gpu": res["gpu"], "iters": iters, "cuda": res["cuda"].get("out"), "cu2sycl": res["cu2sycl"].get("out")}
    if "bin" in res["cuda"] and "bin" in res["cu2sycl"]:
        a, b = array.array("f", res["cuda"]["bin"]), array.array("f", res["cu2sycl"]["bin"])
        summary["max_abs_ref"] = max(abs(x) for x in a)
        summary["max_abs_diff"] = max(abs(x - y) for x, y in zip(a, b)) if len(a) == len(b) else None
        print(f"max |cuBLAS - cu2sycl| = {summary['max_abs_diff']} (max |C| = {summary['max_abs_ref']})")
    (WORK / "gemm.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
