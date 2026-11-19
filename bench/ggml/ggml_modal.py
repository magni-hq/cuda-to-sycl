"""Modal side of the llama.cpp ggml-cuda study (app cu2sycl-ggml).

    python bench/ggml/ggml.py prepare && python bench/ggml/ggml.py coverage
    modal run bench/ggml/ggml_modal.py::frontend    # DPC++ front-end check of the translated backend (CPU)
    modal run bench/ggml/ggml_modal.py::kernels     # build (CPU) + run (L4) the 5-kernel harness

Backend pipeline (translated ggml-cuda as a real ggml backend, see
bench/ggml/README.md "Backend build and test pipeline"):

    modal run bench/ggml/ggml_modal.py::build_host      # llama.cpp host build + nvcc ggml-cuda (CPU) -> Volume
    modal run bench/ggml/ggml_modal.py::build_cu2sycl   # translated ggml-cuda with DPC++ (CPU) -> Volume
    modal run bench/ggml/ggml_modal.py::run_backends    # test-backend-ops / llama-bench / llama-completion (L4)

Same image as bench/hecbench/hec_modal.py: CUDA 12.9 devel + DPC++ 7.2 with
the CUDA backend.  Results go to bench/ggml/_work/*.json.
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
WORK = pathlib.Path(os.environ["CU2SYCL_GGML_WORK"]).resolve() if os.environ.get("CU2SYCL_GGML_WORK") else HERE / "_work"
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
# backend pipeline: llama.cpp with GGML_BACKEND_DL=ON, the CUDA backend slot
# filled either by nvcc's libggml-cuda.so (baseline) or by the DPC++ build of
# cu2sycl's translation (bench/ggml/backend/CMakeLists.txt)
#
# Volume layout (cu2sycl-ggml-build):
#   host/bin/                 host tools + libggml-base/ggml/llama/ggml-cpu (no CUDA backend)
#   host/info.json            cmake options, nvcc ggml-cuda compile definitions
#   backends/cuda/            nvcc libggml-cuda.so
#   backends/cu2sycl/         translated libggml-cuda.so (once it links)
#   backends/probe/           DPC++ toolchain probe module
#   models/                   pinned GGUF model(s)
#   ccache/, logs/

build_image = image.apt_install("cmake", "ninja-build", "ccache", "git")
VOL = "/vol"
vol = modal.Volume.from_name("cu2sycl-ggml-build", create_if_missing=True)

MODEL = {
    "name": "qwen2.5-0.5b-instruct-q4_0.gguf",
    "url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/"
           "9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_0.gguf",
    "sha256": "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed",
}
# Held-out models (not used for tuning): single-file GGUFs, fetched to the
# Volume's models/ by fetch_model (the sha256 is recorded, not checked).
EXTRA_MODELS = {
    "llama31-8b-q4_k_m": "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/"
                         "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    "llama31-8b-q6_k": "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/"
                       "Meta-Llama-3.1-8B-Instruct-Q6_K.gguf",
}
# Same CUDA backend configuration for the nvcc baseline and the translation:
# no VMM (driver API), no CUDA graphs, no NCCL, one real arch.
HOST_CMAKE = [
    "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON",
    "-DGGML_BACKEND_DL=ON", "-DGGML_NATIVE=OFF", "-DGGML_CPU=ON",
    "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={SM}-real",
    "-DGGML_CUDA_NO_VMM=ON", "-DGGML_CUDA_GRAPHS=OFF", "-DGGML_CUDA_NCCL=OFF",
    "-DLLAMA_BUILD_TESTS=ON", "-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_SERVER=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_OPENSSL=OFF",
    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
    "-DCMAKE_C_COMPILER_LAUNCHER=ccache", "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
    "-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache",
]
HOST_TARGETS = ["test-backend-ops", "llama-bench", "llama-completion", "llama-perplexity", "ggml-cpu", "ggml-cuda"]
# llama.cpp top-level entries that the build does not need
LLAMA_SKIP = {".git", ".github", ".devops", "docs", "models", "media", "ui", "benches", "conversion",
              "gguf-py", "app", "pocs", "examples", "skills", ".pi", ".gemini"}
# ops on the LLM inference path (a quick filter for translated-backend runs)
CORE_OPS = ("ADD,MUL,SCALE,RMS_NORM,NORM,ROPE,SOFT_MAX,GET_ROWS,SET_ROWS,CPY,CONT,GLU,UNARY,"
            "MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT,ARGSORT,TOP_K,SUM_ROWS,ARGMAX")


def _sh(cmd, cwd=None, env=None, timeout=None, log=None) -> tuple[int, str]:
    import subprocess
    try:
        r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, timeout=timeout,
                           shell=isinstance(cmd, str), stdin=subprocess.DEVNULL)
        rc, out = r.returncode, (r.stdout + r.stderr).decode(errors="replace")
    except subprocess.TimeoutExpired as e:
        rc, out = -9, ((e.stdout or b"") + (e.stderr or b"")).decode(errors="replace") + "\n<timeout>"
    if log:
        pathlib.Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            f.write(f"$ {cmd if isinstance(cmd, str) else ' '.join(cmd)}\n{out}\n[rc={rc}]\n")
    return rc, out


def _fetch_model(dst: pathlib.Path) -> str:
    import hashlib
    import urllib.request
    path = dst / MODEL["name"]
    if not path.exists():
        dst.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL["url"], tmp)
        tmp.rename(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != MODEL["sha256"]:
        path.unlink()
        raise RuntimeError(f"{MODEL['name']}: sha256 mismatch {h.hexdigest()}")
    return str(path)


@app.function(image=build_image, cpu=16.0, memory=32768, timeout=3600, volumes={VOL: vol})
def build_llama(src_tgz: bytes) -> dict:
    """Host build of llama.cpp (gcc) + nvcc ggml-cuda, stored on the Volume."""
    import shlex
    import shutil
    import time

    vroot = pathlib.Path(VOL)
    src, bld = pathlib.Path("/tmp/llama"), pathlib.Path("/tmp/build")
    _untar(src_tgz, src)
    log = vroot / "logs" / "host.log"
    log.unlink(missing_ok=True)
    env = {**os.environ, "CCACHE_DIR": f"{VOL}/ccache", "CCACHE_MAXSIZE": "5G", "CCACHE_COMPRESS": "1",
           "CCACHE_BASEDIR": "/tmp"}
    t0 = time.time()
    rc, out = _sh(["cmake", "-S", str(src), "-B", str(bld), *HOST_CMAKE], env=env, log=log)
    res = {"cmake_rc": rc, "cmake_args": HOST_CMAKE}
    if rc == 0:
        rc, out = _sh(["ninja", "-C", str(bld), "-j16", *HOST_TARGETS], env=env, log=log)
    res |= {"build_rc": rc, "build_s": round(time.time() - t0), "log_tail": out[-6000:]}
    _, res["ccache"] = _sh("ccache -s", env=env)
    if rc != 0:
        vol.commit()
        return res

    # compile definitions nvcc used for ggml-cuda, for the translated build to reuse
    cc = json.loads((bld / "compile_commands.json").read_text())
    ent = next(e for e in cc if e["file"].endswith("ggml-cuda/ggml-cuda.cu"))
    res["cuda_defines"] = [a[2:] for a in shlex.split(ent["command"]) if a.startswith("-D")]
    res["cuda_command"] = ent["command"]

    hostbin, cudadir = vroot / "host" / "bin", vroot / "backends" / "cuda"
    for d in (hostbin, cudadir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    for p in (bld / "bin").iterdir():
        if p.is_file() or p.is_symlink():
            dst = cudadir if p.name.startswith("libggml-cuda") else hostbin
            shutil.copy2(p, dst / p.name, follow_symlinks=False)
    res["host_files"] = sorted(p.name for p in hostbin.iterdir())
    res["cuda_files"] = sorted(p.name for p in cudadir.iterdir())
    _, res["ldd_cuda"] = _sh(f"ldd {cudadir}/libggml-cuda.so")
    res["model"] = _fetch_model(vroot / "models")
    (vroot / "host" / "info.json").write_text(json.dumps({k: res[k] for k in ("cmake_args", "cuda_defines")}))
    vol.commit()
    return res


# clang diagnostics -> categories; the first five are being fixed in the
# translator in parallel, the rest are what this pipeline is meant to surface
ERROR_CATEGORIES = [
    ("cuBLAS", r"cublas|CUBLAS|cudaDataType|CUDA_R_\d|cublasLt"),
    ("CUB / CCCL", r"\bcub\b|cub::|\bcuda::|thrust"),
    ("__CUDA_ARCH__ policy", r"__CUDA_ARCH__|NO_DEVICE_CODE|no_device_code|__CUDA_ARCH_LIST__"),
    ("launch wrapper", r"std::forward|ggml_cuda_kernel_launch"),
    ("mmq function pointers", r"mmq_util|vec_dot_mmq|load_tiles|mmq_write_back|ggml_cuda_mmq|function pointer"),
    ("int8 SIMD intrinsics", r"__vsub4|__vcmp\w*4|__dp4a|__byte_perm|__vabsdiff|__vsubss4|__vadd\w*4"),
    ("host runtime API", r"'cuda[A-Z]\w*'|'cu[A-Z]\w*'|'CU_\w+'|'CU[a-z]\w*'|cudaDevAttr|MemPerBlockOptin|"
                         r"'cudaError|'__trap'|'device_prop'|cu2sycl::\w+"),
]


def _parse_build_log(text: str) -> dict:
    import re
    from collections import Counter
    failed = sorted({ln.split("FAILED: ", 1)[1].strip() for ln in text.splitlines() if ln.startswith("FAILED: ")})
    rx = re.compile(r"^(/\S+?):(\d+):(\d+): (?:fatal )?error: (.*)$")
    locs, by_cat, msgs, per_file = {}, Counter(), Counter(), Counter()
    for ln in text.splitlines():
        m = rx.match(ln)
        if not m:
            continue
        f, line, _, msg = m.groups()
        f = f.split("/out/")[-1].split("/llama/")[-1]
        cat = next((c for c, pat in ERROR_CATEGORIES if re.search(pat, msg)), "other")
        by_cat[cat] += 1
        per_file[f] += 1
        key = (f, int(line), msg)
        if key not in locs:
            locs[key] = cat
            msgs[(cat, msg)] += 1
    link_errors = [ln for ln in text.splitlines() if "undefined reference" in ln or "undefined symbol" in ln
                   or "ld: error" in ln or "ld.lld: error" in ln][:200]
    return {"failed_objects": failed, "errors_by_category": dict(by_cat.most_common()),
            "distinct_locations": len(locs),
            "distinct_locations_by_category": dict(Counter(locs.values()).most_common()),
            "top_messages": [[c, m, n] for (c, m), n in msgs.most_common(300)],
            "errors_by_file": dict(per_file.most_common(80)), "link_errors": link_errors}


@app.function(image=build_image, cpu=32.0, memory=65536, timeout=7200, volumes={VOL: vol})
def build_translated(tgz: bytes, targets: list[str], extra_defines: list[str], variant: str = "cu2sycl",
                     sycl_flags: str = "") -> dict:
    """DPC++ build of the translated ggml-cuda (and the probe) against the
    host build's libggml-base.so; ninja -k 0 so every failing TU is reported."""
    import shutil
    import time

    vol.reload()
    vroot = pathlib.Path(VOL)
    info = json.loads((vroot / "host" / "info.json").read_text())
    work, bld = pathlib.Path("/tmp/w"), pathlib.Path("/tmp/w/build")
    _untar(tgz, work)
    log = vroot / "logs" / f"{variant}.log"
    log.unlink(missing_ok=True)
    defines = [d for d in info["cuda_defines"] if not d.startswith(("GGML_USE_NCCL", "GGML_CUDA_USE_GRAPHS"))]
    defines += extra_defines
    t0 = time.time()
    # ccache keyed on the translated sources + headers: a translator change that
    # touches a few files rebuilds only those (/tmp/w is the same path every run)
    cenv = {**os.environ, "CCACHE_DIR": f"{VOL}/ccache-sycl", "CCACHE_MAXSIZE": "12G", "CCACHE_COMPRESS": "1",
            "CCACHE_BASEDIR": "/tmp/w", "CCACHE_SLOPPINESS": "time_macros,include_file_mtime,include_file_ctime"}
    rc, out = _sh(["cmake", "-S", str(work / "backend"), "-B", str(bld), "-G", "Ninja",
                   "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=clang++",
                   "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
                   f"-DCU2SYCL_OUT={work}/out", f"-DLLAMA_SRC={work}/llama", f"-DCU2SYCL_STUBS={work}/stubs",
                   f"-DGGML_BASE_LIB={VOL}/host/bin/libggml-base.so", f"-DSYCL_ARCH=sm_{SM}",
                   "-DSYCL_EXTRA_FLAGS=-ferror-limit=0 -w " + sycl_flags, "-DGGML_CUDA_DEFINES=" + ";".join(defines)],
                  env=cenv, log=log)
    res = {"cmake_rc": rc, "cmake_log": out[-3000:], "defines": defines, "targets": {}}
    if rc == 0:
        for t in targets:
            rc, out = _sh(["ninja", "-C", str(bld), "-k", "0", "-j32", t], env=cenv, log=log, timeout=6600)
            r = {"rc": rc, **_parse_build_log(out), "log_tail": out[-3000:]}
            so = bld / f"lib{t}.so"
            if rc == 0 and so.exists():
                dst = vroot / "backends" / (variant if t == "ggml-cuda" else "probe")
                shutil.rmtree(dst, ignore_errors=True)
                dst.mkdir(parents=True)
                shutil.copy2(so, dst / so.name)
                _, r["ldd"] = _sh(f"ldd {dst / so.name}")
            res["targets"][t] = r
        _, ntus = _sh(f"ninja -C {bld} -t targets all | grep -c '\\.cpp\\.o:'")
        res["n_objects"] = ntus.strip()
    res["seconds"] = round(time.time() - t0)
    vol.commit()
    return res


@app.function(image=build_image, cpu=8.0, memory=32768, timeout=1800, volumes={VOL: vol})
def compile_remarks_run(tgz: bytes, src: str, flags: list[str], grep: str) -> dict:
    """Compile one translated file like the backend build (device only) with
    optimization remarks; return the remark lines matching `grep`."""
    import re
    vol.reload()
    info = json.loads((pathlib.Path(VOL) / "host" / "info.json").read_text())
    work = pathlib.Path("/tmp/w")
    _untar(tgz, work)
    defines = [d for d in info["cuda_defines"] if not d.startswith(("GGML_USE_NCCL", "GGML_CUDA_USE_GRAPHS"))]
    cmd = (["clang++", "-fsycl", "-fsycl-targets=nvptx64-nvidia-cuda", f"-Xsycl-target-backend=nvptx64-nvidia-cuda",
            f"--offload-arch=sm_{SM}", "-fsycl-device-only", "-fno-sycl-rdc", "-fsycl-id-queries-range=size_t",
            "-O3", "-std=gnu++17", "-w", "-c", "-o", "/tmp/o.bc",
            f"-I{work}/out/ggml-cuda", f"-I{work}/out", f"-I{work}/out/include", f"-I{work}/llama/ggml/src",
            f"-I{work}/llama/ggml/include", f"-I{work}/stubs", "-Xsycl-target-frontend", "-ffp-contract=fast"]
           + [f"-D{d}" for d in defines] + flags + [str(work / "out" / src)])
    rc, out = _sh(cmd, timeout=1500)
    lines = [ln for ln in out.splitlines() if re.search(grep, ln)]
    return {"rc": rc, "lines": lines[:200], "tail": out[-3000:]}


@app.local_entrypoint()
def compile_remarks(src: str = "ggml-cuda/mmvq.cpp", flags: str = "-Rpass-missed=loop-unroll,-Rpass=loop-unroll,-Rpass-analysis=loop-unroll",
                    grep: str = "mmvq.cpp:9[67][0-9]"):
    llama = pathlib.Path(os.environ.get("LLAMA_CPP", "../llamacpp-src/llama.cpp"))
    items = [(WORK / "ggml-sycl-out", "out"), (WORK / "stubs", "stubs"),
             (llama / "ggml/include", "llama/ggml/include")]
    items += [(p, f"llama/ggml/src/{p.name}") for p in (llama / "ggml/src").glob("*.h")]
    res = compile_remarks_run.remote(_tar(items), src, [f for f in flags.split(",") if f], grep)
    print("rc", res["rc"])
    print("\n".join(res["lines"]) or res["tail"])


@app.function(image=build_image, cpu=8.0, memory=32768, timeout=1800, volumes={VOL: vol})
def load_census_run(tgz: bytes, src: str, fn_re: str, flags: list[str]) -> dict:
    """Optimized device LLVM IR of one translated file (with line tables):
    for each function matching fn_re, count loads/stores by
    (address space, type, alignment, source line)."""
    import collections
    import re
    vol.reload()
    info = json.loads((pathlib.Path(VOL) / "host" / "info.json").read_text())
    work = pathlib.Path("/tmp/w")
    _untar(tgz, work)
    defines = [d for d in info["cuda_defines"] if not d.startswith(("GGML_USE_NCCL", "GGML_CUDA_USE_GRAPHS"))]
    cmd = (["clang++", "-fsycl", "-fsycl-targets=nvptx64-nvidia-cuda", f"-Xsycl-target-backend=nvptx64-nvidia-cuda",
            f"--offload-arch=sm_{SM}", "-fsycl-device-only", "-fno-sycl-rdc", "-fsycl-id-queries-range=size_t",
            "-O3", "-std=gnu++17", "-w", "-S", "-emit-llvm", "-gline-tables-only", "-o", "/tmp/o.ll",
            f"-I{work}/out/ggml-cuda", f"-I{work}/out", f"-I{work}/out/include", f"-I{work}/llama/ggml/src",
            f"-I{work}/llama/ggml/include", f"-I{work}/stubs", "-Xsycl-target-frontend", "-ffp-contract=fast",
            "-mllvm", "-unroll-partial-threshold=300"]
           + [f"-D{d}" for d in defines] + flags + [str(work / "out" / src)])
    rc, out = _sh(cmd, timeout=1500)
    if rc:
        return {"rc": rc, "tail": out[-4000:]}
    ir = pathlib.Path("/tmp/o.ll").read_text(errors="replace")
    locs = {m.group(1): (m.group(2), m.group(3)) for m in
            re.finditer(r"^(![0-9]+) = !DILocation\(line: ([0-9]+), column: [0-9]+, scope: (![0-9]+)", ir, re.M)}
    scopes = {}
    for m in re.finditer(r"^(![0-9]+) = distinct !DISubprogram\(name: \"([^\"]*)\".*?file: (![0-9]+)", ir, re.M):
        scopes[m.group(1)] = m.group(3)
    for m in re.finditer(r"^(![0-9]+) = (?:distinct )?!DILexicalBlock(?:File)?\(scope: ![0-9]+, file: (![0-9]+)", ir, re.M):
        scopes[m.group(1)] = m.group(2)
    files = {m.group(1): m.group(2) for m in re.finditer(r'^(![0-9]+) = !DIFile\(filename: "([^"]*)"', ir, re.M)}
    res = {}
    for m in re.finditer(r"^define [^@]*@([^(]+)\(.*?^}", ir, re.M | re.S):
        name = m.group(1)
        if not re.search(fn_re, name):
            continue
        c = collections.Counter()
        for ln in m.group(0).splitlines():
            mm = re.search(r"= load ([^,]+), ptr addrspace\(([0-9])\)[^,]*, align ([0-9]+).*!dbg (![0-9]+)", ln) or                  re.search(r"= load ([^,]+), ptr [^,]*, align ([0-9]+)()(?:.*!dbg (![0-9]+))?", ln)
            st = re.search(r"store ([^,]+?) [^ ,]+, ptr addrspace\(([0-9])\)[^,]*, align ([0-9]+).*!dbg (![0-9]+)", ln)
            for kind, x in (("ld", mm), ("st", st)):
                if not x:
                    continue
                if kind == "ld" and x.re.pattern.startswith("= load ([^,]+), ptr [^,]*"):
                    ty, al, asp, dbg = x.group(1), x.group(2), "0", x.group(4)
                else:
                    ty, asp, al, dbg = x.group(1), x.group(2), x.group(3), x.group(4)
                line, sc = locs.get(dbg, ("?", None))
                fname = files.get(scopes.get(sc, ""), "?").rsplit("/", 1)[-1]
                c[(kind, "as" + asp, ty, "a" + al, f"{fname}:{line}")] += 1
        res[name[:200]] = sorted(([*k, v] for k, v in c.items()), key=lambda r: (r[1], r[0], -r[-1]))
    return {"rc": 0, "functions": res}


@app.local_entrypoint()
def load_census(src: str = "ggml-cuda/template-instances/mmq-instance-q4_0.cpp", fn_re: str = "mul_mat_q",
                flags: str = ""):
    llama = pathlib.Path(os.environ.get("LLAMA_CPP", "../llamacpp-src/llama.cpp"))
    items = [(WORK / "ggml-sycl-out", "out"), (WORK / "stubs", "stubs"),
             (llama / "ggml/include", "llama/ggml/include")]
    items += [(p, f"llama/ggml/src/{p.name}") for p in (llama / "ggml/src").glob("*.h")]
    res = load_census_run.remote(_tar(items), src, fn_re, [f for f in flags.split(",") if f])
    (WORK / "load_census.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if res["rc"]:
        print(res["tail"])
        return
    for fn, rows in res["functions"].items():
        print("==", fn)
        for r in rows:
            if r[1] in ("as3", "as0"):
                print("   ", *r)


@app.function(image=build_image, cpu=8.0, memory=16384, timeout=1800, volumes={VOL: vol})
def nvcc_census_run(tgz: bytes, src: str, fn_re: str) -> dict:
    """nvcc -lineinfo PTX of one ggml-cuda file: per function matching fn_re,
    count ld/st by (state space + vector width + type, file:line)."""
    import collections
    import re
    vol.reload()
    info = json.loads((pathlib.Path(VOL) / "host" / "info.json").read_text())
    work = pathlib.Path("/tmp/w")
    _untar(tgz, work)
    defines = [d for d in info["cuda_defines"] if not d.startswith(("GGML_USE_NCCL", "GGML_CUDA_USE_GRAPHS"))]
    cmd = (["nvcc", f"-arch=sm_{SM}", "-O3", "-use_fast_math", "-lineinfo", "-ptx", "-std=c++17", "-w",
            "-o", "/tmp/o.ptx", f"-I{work}/llama/ggml/src/ggml-cuda", f"-I{work}/llama/ggml/src",
            f"-I{work}/llama/ggml/include"] + [f"-D{d}" for d in defines] + [str(work / "llama/ggml/src" / src)])
    rc, out = _sh(cmd, timeout=1500)
    if rc:
        return {"rc": rc, "tail": out[-4000:]}
    ptx = pathlib.Path("/tmp/o.ptx").read_text(errors="replace")
    files = {m.group(1): m.group(2).rsplit("/", 1)[-1] for m in re.finditer(r'^\s*\.file\s+(\d+)\s+"([^"]+)"', ptx, re.M)}
    res = {}
    for m in re.finditer(r"^(?:\.visible\s+|\.weak\s+)?\.entry\s+(\S+)\((.*?)^}", ptx, re.M | re.S):
        if not re.search(fn_re, m.group(1)):
            continue
        c = collections.Counter()
        loc = "?"
        for ln in m.group(2).splitlines():
            ml = re.match(r"\s*\.loc\s+(\d+)\s+(\d+)", ln)
            if ml:
                loc = f"{files.get(ml.group(1), '?')}:{ml.group(2)}"
                continue
            mi = re.match(r"\s*(?:@%p\d+\s+)?((?:ld|st|ldmatrix|cp\.async)[.\w]*)", ln)
            if mi:
                c[(mi.group(1), loc)] += 1
        res[m.group(1)[:200]] = sorted(([*k, v] for k, v in c.items()), key=lambda r: (r[0], -r[-1]))
    return {"rc": 0, "functions": res}


@app.local_entrypoint()
def nvcc_census(src: str = "ggml-cuda/template-instances/mmq-instance-q4_0.cu",
                fn_re: str = "mul_mat_qIL9ggml_type2ELi128ELb0EL9ggml_prec30ELb0EE"):
    llama = pathlib.Path(os.environ.get("LLAMA_CPP", "../llamacpp-src/llama.cpp"))
    items = [(llama / "ggml/include", "llama/ggml/include"), (llama / "ggml/src/ggml-cuda", "llama/ggml/src/ggml-cuda")]
    items += [(p, f"llama/ggml/src/{p.name}") for p in (llama / "ggml/src").glob("*.h")]
    res = nvcc_census_run.remote(_tar(items), src, fn_re)
    (WORK / "nvcc_census.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if res["rc"]:
        print(res["tail"])
        return
    for fn, rows in res["functions"].items():
        print("==", fn)
        for r in rows:
            if "shared" in r[0] or r[0].startswith(("ldmatrix", "cp.async")):
                print("   ", *r)


@app.function(gpu=GPU, cpu=8.0, memory=32768, timeout=3600, volumes={VOL: vol})
def mm_check_run(src_tgz: bytes, variants: list[str], cases: list[str]) -> dict:
    """bench/ggml/mm_check.cpp (MUL_MAT on CUDA0 vs the CPU backend) against
    staged backends; cases are 'ENV=VAL ... types ns' lines."""
    import shutil
    vol.reload()
    vroot = pathlib.Path(VOL)
    work = pathlib.Path("/tmp/mmc")
    _untar(src_tgz, work)
    shutil.copytree(vroot / "host" / "bin", work / "bin", symlinks=True)
    rc, log = _sh(f"g++ -O2 -std=c++17 {work}/src/mm_check.cpp -I{work}/include -L{work}/bin -lggml -lggml-base "
                  f"-Wl,-rpath,{work}/bin -o {work}/mm_check", timeout=600)
    if rc:
        return {"build": log[-3000:]}
    out = {}
    for v in variants:
        d = work / f"be-{v}"
        d.mkdir()
        shutil.copy2(vroot / "backends" / v / "libggml-cuda.so", d)
        for f in (work / "bin").glob("libggml-cpu*.so"):
            shutil.copy2(f, d)
        res = []
        for c in cases:
            parts = c.split()
            env = dict(x.split("=", 1) for x in parts if "=" in x)
            args = [x for x in parts if "=" not in x]
            rc, txt = _sh([str(work / "mm_check"), *args], cwd=d, env={**os.environ, **env}, timeout=1800)
            res.append({"case": c, "rc": rc,
                        "lines": [ln for ln in txt.splitlines() if "MUL_MAT" in ln or "subnormal" in ln or "failing" in ln]})
        out[v] = res
    return out


@app.local_entrypoint()
def mm_check(variants: str = "cuda,cu2sycl",
             cases: str = "q4_0,q4_K,q5_K,q6_K,q8_0 16,32,64;MM_TINY=1 q4_K,q5_K 16,32,64"):
    """MUL_MAT regression check beyond test-backend-ops' shapes: model-sized K,
    batches of 16-64 (MMQ with J>=32) and, with MM_TINY=1, K-quant weights whose
    fp16 block scales are subnormal as in real models."""
    llama = pathlib.Path(os.environ.get("LLAMA_CPP", "../llamacpp-src/llama.cpp"))
    items = [(HERE / "mm_check.cpp", "src/mm_check.cpp"), (llama / "ggml/include", "include")]
    res = mm_check_run.remote(_tar(items), variants.split(","), cases.split(";"))
    (WORK / "mm_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if "build" in res:
        print(res["build"])
        return
    for v, rs in res.items():
        for r in rs:
            fails = [ln for ln in r["lines"] if "FAIL" in ln and "MUL_MAT" in ln]
            print(f"{v:8s} [{r['case']}] rc={r['rc']} {r['lines'][-1] if r['lines'] else ''}")
            for ln in [x for x in r["lines"] if "subnormal" in x][:3] + fails[:6]:
                print("     ", ln)


@app.function(image=build_image, cpu=2.0, memory=4096, timeout=3600, volumes={VOL: vol})
def fetch_model_run(names: list[str]) -> dict:
    """Download EXTRA_MODELS to the Volume's models/ (once); report sizes and sha256."""
    import hashlib
    import urllib.request
    out = {}
    dst = pathlib.Path(VOL) / "models"
    dst.mkdir(parents=True, exist_ok=True)
    for n in names:
        path = dst / f"{n}.gguf"
        if not path.exists():
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(EXTRA_MODELS[n], tmp)
            tmp.rename(path)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        out[n] = {"bytes": path.stat().st_size, "sha256": h.hexdigest(), "url": EXTRA_MODELS[n]}
    vol.commit()
    return out


@app.local_entrypoint()
def fetch_model(names: str = "llama31-8b-q4_k_m,llama31-8b-q6_k"):
    res = fetch_model_run.remote(names.split(","))
    (WORK / "models_fetched.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


@app.function(image=build_image, cpu=2.0, memory=4096, timeout=900)
def cpu_cmd_run(cmd: str) -> str:
    """A shell command in the build image (toolchain headers, no GPU)."""
    return _sh(["bash", "-c", cmd], timeout=800)[1][-12000:]


@app.local_entrypoint()
def cpu_cmd(cmd: str):
    print(cpu_cmd_run.remote(cmd))


@app.function(image=build_image, cpu=4.0, memory=8192, timeout=900)
def native_sycl_configure_run(tgz: bytes, target: str) -> dict:
    """Configure llama.cpp's own SYCL backend (GGML_SYCL=ON) with this DPC++
    for `target`; returns cmake's exit code and output (no build)."""
    work, bld = pathlib.Path("/tmp/ll"), pathlib.Path("/tmp/ll/build")
    _untar(tgz, work)
    rc, out = _sh(["cmake", "-S", str(work), "-B", str(bld), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                   "-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++", "-DGGML_SYCL=ON",
                   f"-DGGML_SYCL_TARGET={target}", "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF"], timeout=600)
    return {"rc": rc, "log": out[-4000:]}


@app.local_entrypoint()
def native_sycl_configure(target: str = "NVIDIA"):
    llama = pathlib.Path(os.environ.get("LLAMA_CPP", "../llamacpp-src/llama.cpp"))
    res = native_sycl_configure_run.remote(_tar(_llama_items(llama)), target)
    WORK.mkdir(exist_ok=True)
    (WORK / f"native_sycl_{target}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("cmake rc", res["rc"])
    print(res["log"][-2500:])


def _parse_tbo(text: str) -> dict:
    import re
    from collections import defaultdict
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    per_op = defaultdict(lambda: {"ok": 0, "fail": 0, "unsupported": 0, "skipped": 0})
    fails = []
    for ln in text.splitlines():
        m = re.match(r"^  ([A-Z][A-Z0-9_]*)\((.*)\): (.*)$", ln)
        if not m:
            continue
        op, rest = m.group(1), m.group(3).strip()
        if rest.startswith("not supported"):
            per_op[op]["unsupported"] += 1
        elif rest.startswith("skipping"):
            per_op[op]["skipped"] += 1
        elif rest.endswith("OK"):
            per_op[op]["ok"] += 1
        else:
            per_op[op]["fail"] += 1
            fails.append(ln.strip()[:300])
    summ = re.findall(r"^\s+(\d+)/(\d+) tests passed", text, re.M)
    passed, total = (int(summ[-1][0]), int(summ[-1][1])) if summ else (None, None)
    return {"passed": passed, "total": total, "backend_ok": "Backend CUDA0: OK" in text,
            "ok": sum(v["ok"] for v in per_op.values()), "fail": sum(v["fail"] for v in per_op.values()),
            "unsupported": sum(v["unsupported"] for v in per_op.values()),
            "per_op": dict(sorted(per_op.items())), "fails": fails[:200]}


@app.function(image=build_image, gpu=GPU, cpu=8.0, memory=32768, timeout=3600, volumes={VOL: vol})
def run_suite(variants: list[str], ops: str, jobs: int, bench: bool, probe: bool) -> dict:
    """One GPU session: for each backend variant present on the Volume, run
    test-backend-ops on CUDA0, llama-bench and a greedy llama-completion.
    The host tools are shared; the variant's libggml-cuda.so is found by
    ggml's loader in the current directory."""
    import shutil
    import time

    vol.reload()
    vroot = pathlib.Path(VOL)
    run = pathlib.Path("/tmp/run")
    shutil.copytree(vroot / "host" / "bin", run / "bin", symlinks=True)
    model = run / MODEL["name"]
    shutil.copy2(vroot / "models" / MODEL["name"], model)
    binp = run / "bin"
    env = {**os.environ, "LD_LIBRARY_PATH": f"{binp}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
    out = {"gpu": _sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader")[1].strip(),
           "model": MODEL, "ops": ops, "variants": {}}

    def stage(v):
        cwd = run / f"be-{v}"
        shutil.rmtree(cwd, ignore_errors=True)
        cwd.mkdir()
        shutil.copy2(vroot / "backends" / v / "libggml-cuda.so", cwd)
        return cwd

    if probe and (vroot / "backends/probe").exists():
        so = next((vroot / "backends/probe").glob("*.so"))
        rc, txt = _sh([str(binp / "test-backend-ops"), "-b", "CUDA0", "-o", "ADD"], cwd=stage("cuda"),
                      env={**env, "GGML_BACKEND_PATH": str(so)}, timeout=600)
        out["probe"] = {"rc": rc, "lines": [ln for ln in txt.splitlines() if "probe" in ln.lower()][:20],
                        "tbo": {k: v for k, v in _parse_tbo(txt).items() if k != "per_op"}}

    for v in variants:
        if not (vroot / "backends" / v / "libggml-cuda.so").exists():
            out["variants"][v] = {"missing": True}
            continue
        cwd = stage(v)
        r = {}
        t0 = time.time()
        args = [str(binp / "test-backend-ops"), "-b", "CUDA0", "-j", str(jobs)] + (["-o", ops] if ops else [])
        rc, txt = _sh(args, cwd=cwd, env=env, timeout=2400)
        r["test_backend_ops"] = {"rc": rc, "seconds": round(time.time() - t0), **_parse_tbo(txt),
                                 "head": txt[:1500], "tail": txt[-1500:]}
        if bench:
            rc, txt = _sh([str(binp / "llama-bench"), "-m", str(model), "-ngl", "99", "-p", "512", "-n", "128",
                           "-r", "5", "-o", "json"], cwd=cwd, env=env, timeout=900)
            try:
                rows = json.loads(txt[txt.index("["):txt.rindex("]") + 1])
                r["llama_bench"] = [{k: row.get(k) for k in ("n_prompt", "n_gen", "avg_ts", "stddev_ts", "flash_attn",
                                                            "backends", "gpu_info", "model_type", "build_commit")}
                                    for row in rows]
            except ValueError:
                r["llama_bench"] = {"rc": rc, "log": txt[-3000:]}
            rc, txt = _sh([str(binp / "llama-completion"), "-m", str(model), "-ngl", "99", "-no-cnv", "--temp", "0",
                           "--seed", "1", "-n", "48", "-p", "The capital of France is"],
                          cwd=cwd, env=env, timeout=600)
            r["completion"] = {"rc": rc, "text": txt[-2500:]}
        out["variants"][v] = r
    return out


def _llama_items(llama: pathlib.Path) -> list[tuple[pathlib.Path, str]]:
    return [(p, p.name) for p in sorted(llama.iterdir()) if p.name not in LLAMA_SKIP]


@app.local_entrypoint()
def build_host():
    llama = pathlib.Path(os.environ.get("LLAMA_CPP", "../llamacpp-src/llama.cpp"))
    tgz = _tar(_llama_items(llama))
    print(f"llama.cpp source tarball {len(tgz) / 1e6:.1f} MB")
    res = build_llama.remote(tgz)
    WORK.mkdir(exist_ok=True)
    (WORK / "backend_host.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"cmake rc={res['cmake_rc']} build rc={res.get('build_rc')} in {res.get('build_s')} s")
    if res.get("build_rc") or res["cmake_rc"]:
        print(res["log_tail"][-4000:])
    else:
        print("host:", " ".join(res["host_files"]))
        print("cuda:", " ".join(res["cuda_files"]))
        print("ggml-cuda defines:", " ".join(res["cuda_defines"]))


@app.local_entrypoint()
def build_cu2sycl(targets: str = "ggml-cu2sycl-probe,ggml-cuda", defines: str = "", tag: str = "",
                  variant: str = "cu2sycl", sycl_flags: str = ""):
    """defines: extra -D's for the translated TUs, comma separated (e.g. CUDART_VERSION=12000).
    variant: the Volume directory backends/<variant> the module is staged in."""
    llama = pathlib.Path(os.environ.get("LLAMA_CPP", "../llamacpp-src/llama.cpp"))
    items = [(WORK / "ggml-sycl-out", "out"), (WORK / "stubs", "stubs"), (HERE / "backend", "backend"),
             (llama / "ggml/include", "llama/ggml/include")]
    items += [(p, f"llama/ggml/src/{p.name}") for p in (llama / "ggml/src").glob("*.h")]
    res = build_translated.remote(_tar(items), targets.split(","), [d for d in defines.split(",") if d], variant,
                                 sycl_flags)
    (WORK / f"backend_cu2sycl{'_' + tag if tag else ''}.json").write_text(json.dumps(res, indent=1),
                                                                        encoding="utf-8")
    print(f"cmake rc={res['cmake_rc']} objects={res.get('n_objects')} in {res['seconds']} s")
    if res["cmake_rc"]:
        print(res["cmake_log"])
    for t, r in res["targets"].items():
        print(f"== {t}: rc={r['rc']} failed objects={len(r['failed_objects'])} "
              f"distinct error locations={r['distinct_locations']}")
        print("   by category:", r["distinct_locations_by_category"])
        if r["rc"] and not r["failed_objects"]:
            print(r["log_tail"])


@app.local_entrypoint()
def run_backends(variants: str = "cuda,cu2sycl", ops: str = "", jobs: int = 8, bench: bool = True,
                 probe: bool = True):
    """ops: test-backend-ops -o filter ('' = every op, 'core' = CORE_OPS)."""
    res = run_suite.remote(variants.split(","), CORE_OPS if ops == "core" else ops, jobs, bench, probe)
    (WORK / "backend_run.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res["gpu"])
    if "probe" in res:
        print("probe:", res["probe"])
    for v, r in res["variants"].items():
        if r.get("missing"):
            print(f"== {v}: no libggml-cuda.so on the Volume")
            continue
        t = r["test_backend_ops"]
        print(f"== {v}: test-backend-ops rc={t['rc']} {t['passed']}/{t['total']} passed "
              f"(ok {t['ok']}, fail {t['fail']}, unsupported {t['unsupported']}) in {t['seconds']} s")
        lb = r.get("llama_bench")
        for row in lb if isinstance(lb, list) else []:
            print(f"   llama-bench pp{row['n_prompt']} tg{row['n_gen']}: {row['avg_ts']:.1f} t/s "
                  f"(sd {row['stddev_ts']:.1f})")
        if "completion" in r:
            print("   completion:", r["completion"]["text"][-400:].replace("\n", " | "))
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
        res[v] = {"build_rc": r.returncode, "build_log": (r.stdout + r.stderr).decode(errors="replace")[-3000:]}
    # cu2sycl_simt: the same binary with the tensor-core path switched off
    runs = [("cuda", "cuda", {}), ("cu2sycl", "cu2sycl", {}), ("cu2sycl_simt", "cu2sycl", {"CU2SYCL_BLAS_TC": "0"})]
    for v, b, ev in runs:
        if res[b]["build_rc"]:
            continue
        ent = res.setdefault(v, {"build_rc": 0})
        d = work / f"run_{v}"
        d.mkdir()
        r = subprocess.run([str(work / f"{b}.bin"), str(iters)], cwd=d, capture_output=True, timeout=600,
                           env={**os.environ, **ev})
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
    summary = {"gpu": res["gpu"], "iters": iters}
    for v in ("cuda", "cu2sycl", "cu2sycl_simt"):
        e = res.get(v, {"build_rc": None, "build_log": ""})
        print(f"== {v}: build rc={e.get('build_rc')} run rc={e.get('rc')}\n{e.get('out', e.get('build_log', ''))}")
        summary[v] = e.get("out")
        if v != "cuda" and "bin" in res["cuda"] and "bin" in e:
            a, b = array.array("f", res["cuda"]["bin"]), array.array("f", e["bin"])
            summary["max_abs_ref"] = max(abs(x) for x in a)
            summary[f"max_abs_diff_{v}"] = max(abs(x - y) for x, y in zip(a, b)) if len(a) == len(b) else None
            print(f"max |cuBLAS - {v}| = {summary[f'max_abs_diff_{v}']} (max |C| = {summary['max_abs_ref']})")
    (WORK / "gemm.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


@app.function(gpu=GPU, cpu=8.0, memory=32768, timeout=3600, volumes={VOL: vol})
def diag_ops_run(variant: str, ops: list[str], env_extra: dict, wrap: str = "", params: str = "") -> dict:
    """test-backend-ops one op per process, keeping the error context (SYCL
    build logs, CUDA errors, first FAIL lines) for each op."""
    import shutil

    vol.reload()
    vroot = pathlib.Path(VOL)
    run = pathlib.Path("/tmp/run")
    shutil.copytree(vroot / "host" / "bin", run / "bin", symlinks=True)
    binp = run / "bin"
    cwd = run / f"be-{variant}"
    cwd.mkdir()
    shutil.copy2(vroot / "backends" / variant / "libggml-cuda.so", cwd)
    env = {**os.environ, "LD_LIBRARY_PATH": f"{binp}:{os.environ.get('LD_LIBRARY_PATH', '')}", **env_extra}
    res = {}
    for op in ops:
        cmd = wrap.split() + [str(binp / "test-backend-ops"), "-b", "CUDA0", "-o", op] + (["-p", params] if params else [])
        rc, txt = _sh(cmd, cwd=cwd, env=env, timeout=1800)
        lines = txt.splitlines()
        cases = [ln.strip() for ln in lines if ln.strip().startswith(op + "(") and "not supported" not in ln]
        keep = []
        for i, ln in enumerate(lines):
            if any(k in ln for k in ("Build program log", "ERROR", "error", "FAIL", "terminate", "what()",
                                     "Illegal", "ILLEGAL", "ptxas", "undefined")):
                keep.extend(lines[max(0, i - 2):i + 25])
            if len(keep) > 120:
                break
        p = _parse_tbo(txt)
        res[op] = {"rc": rc, "passed": p.get("passed"), "total": p.get("total"), "ok": p.get("ok"),
                   "fail": p.get("fail"), "unsupported": p.get("unsupported"),
                   "context": "\n".join(keep)[:6000], "tail": txt[-1200:], "last_cases": cases[-4:],
                   "sanitizer": "\n".join(ln for ln in lines if ln.startswith("========="))[:8000]}
    return res


@app.local_entrypoint()
def diag_ops(variant: str = "cu2sycl", ops: str = "", env: str = "", wrap: str = "", params: str = ""):
    """ops: comma list (default CORE_OPS); env: KEY=VAL;KEY=VAL extra env vars."""
    ol = (ops or CORE_OPS).split(",")
    ev = dict(kv.split("=", 1) for kv in env.split(";") if kv)
    res = diag_ops_run.remote(variant, ol, ev, wrap, params)
    (WORK / f"diag_ops_{variant}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for op, r in res.items():
        print(f"{op:16s} rc={r['rc']} ok={r['ok']} fail={r['fail']} unsupported={r['unsupported']}")
        for c in r.get("last_cases", []):
            print("    last:", c[:200])
        if r.get("sanitizer"):
            print(r["sanitizer"][:3000])


@app.function(gpu=GPU, cpu=8.0, memory=32768, timeout=3600, volumes={VOL: vol})
def diag_cmd_run(variant: str, cmd: str, env_extra: dict) -> dict:
    """Run a shell command next to a staged backend (host tools in ./bin on
    PATH, model at ./model.gguf) and keep its output, SYCL build logs in full."""
    import shutil

    vol.reload()
    vroot = pathlib.Path(VOL)
    run = pathlib.Path("/tmp/run")
    shutil.copytree(vroot / "host" / "bin", run / "bin", symlinks=True)
    shutil.copy2(vroot / "models" / MODEL["name"], run / "model.gguf")
    cwd = run / f"be-{variant}"
    cwd.mkdir()
    shutil.copy2(vroot / "backends" / variant / "libggml-cuda.so", cwd)
    binp = run / "bin"
    env = {**os.environ, "PATH": f"{binp}:{os.environ['PATH']}",
           "LD_LIBRARY_PATH": f"{binp}:{os.environ.get('LD_LIBRARY_PATH', '')}", "MODEL": str(run / "model.gguf"),
           **env_extra}
    rc, txt = _sh(cmd, cwd=cwd, env=env, timeout=3000)
    i = txt.find("Build program log")
    return {"rc": rc, "build_log": txt[i:i + 20000] if i >= 0 else "", "head": txt[:3000], "tail": txt[-6000:]}


@app.local_entrypoint()
def diag_cmd(cmd: str, variant: str = "cu2sycl", env: str = ""):
    ev = dict(kv.split("=", 1) for kv in env.split(";") if kv)
    res = diag_cmd_run.remote(variant, cmd, ev)
    (WORK / f"diag_cmd_{variant}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("rc", res["rc"])
    print(res["build_log"][:6000] or res["tail"][-4000:])


# ---------------------------------------------------------------------------
# tests/programs/*.cu translated and run on the GPU (NVPTX), for runtime paths
# the CPU test suite cannot reach (tensor cores, native half2, sub-group layout)


@app.function(gpu=GPU, cpu=8.0, memory=16384, timeout=1800)
def gpu_programs_run(src_tgz: bytes, names: list[str], flags: str = "") -> dict:
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    work = pathlib.Path(tempfile.mkdtemp())
    _untar(src_tgz, work)

    def build(n):
        r = subprocess.run(["bash", "-c", f"clang++ {SYCL_CUDA} {flags} -O2 -std=c++17 -I{n}/include -o {n}.bin "
                                          f"{n}/{n}.cpp"], cwd=work, capture_output=True, timeout=1200)
        return n, r.returncode, (r.stdout + r.stderr).decode(errors="replace")[-3000:]

    res = {}
    with ThreadPoolExecutor(8) as ex:
        built = list(ex.map(build, names))
    for n, rc, log in built:
        if rc:
            res[n] = {"build_rc": rc, "log": log}
            continue
        img = work / f"img_{n}"
        img.mkdir()
        r = subprocess.run([str(work / f"{n}.bin")], cwd=img, capture_output=True, timeout=600,
                           env={**os.environ, "SYCL_DUMP_IMAGES": "1", "CU2SYCL_DEBUG_OCCUPANCY": "1"})
        sass = subprocess.run("for f in *.bin; do cuobjdump -sass $f; done", shell=True, cwd=img,
                              capture_output=True, text=True).stdout
        dirs = subprocess.run("for f in *.bin; do cuobjdump -ptx $f; done | grep -oE '[.](maxntid|minnctapersm|maxnreg|reqntid)[^;]*' | sort -u | tr '\n' ' '",
                              shell=True, cwd=img, capture_output=True, text=True).stdout.strip()
        regs = subprocess.run("for f in *.bin; do cuobjdump -res-usage $f; done | grep -o 'REG:[0-9]*' | sort -u | tr '\n' ' '",
                              shell=True, cwd=img, capture_output=True, text=True).stdout.strip()
        res[n] = {"build_rc": 0, "rc": r.returncode, "out": (r.stdout + r.stderr).decode(errors="replace")[-2000:],
                  "ldg": sass.count("LDG.E"), "ldg_constant": sass.count("CONSTANT"),
                  "mufu": sass.count("MUFU"), "ftz": sass.count(".FTZ"), "ffma": sass.count("FFMA"),
                  "sass_lines": sass.count("/*0"), "regs": regs + " " + dirs}
    return res


@app.local_entrypoint()
def gpu_programs(names: str = "fp16_half2_ops,fp16_basic,warp_grid3d_block1d,warp_2d_3d,cublas_gemm", flags: str = ""):
    import subprocess
    import tempfile

    root = HERE.parents[1]
    tmp = pathlib.Path(tempfile.mkdtemp())
    items = []
    for n in names.split(","):
        subprocess.run([sys.executable, "-m", "cu2sycl", str(root / "tests" / "programs" / f"{n}.cu"),
                        "-o", str(tmp / n), "-q"], check=True, cwd=root,
                       env={**os.environ, "PYTHONPATH": str(root / "src")})
        items.append((tmp / n, n))
    res = gpu_programs_run.remote(_tar(items), names.split(","), flags)
    for n, r in res.items():
        ok = r.get("rc") == 0 and "OK" in r.get("out", "")
        print(f"{n:24s} {'OK' if ok else 'FAIL'}  build_rc={r['build_rc']} rc={r.get('rc')} "
              f"LDG={r.get('ldg')} LDG.CONSTANT={r.get('ldg_constant')} SASS={r.get('sass_lines')}")
        if not ok:
            print(r.get("log") or r.get("out"))
        else:
            print("    ", r.get("out", "").strip()[-300:], "|", r.get("regs", ""))


@app.local_entrypoint()
def gpu_sycl(dirs: str, flags: str = ""):
    """Build and run already-translated programs: each dir holds <name>.cpp
    (plus include/), e.g. hand-edited A/B variants of a translation."""
    items = [(pathlib.Path(d), pathlib.Path(d).name) for d in dirs.split(",")]
    res = gpu_programs_run.remote(_tar(items), [n for _, n in items], flags)
    for n, r in res.items():
        print(f"{n:24s} build_rc={r['build_rc']} rc={r.get('rc')} LDG={r.get('ldg')} "
              f"LDG.CONSTANT={r.get('ldg_constant')} MUFU={r.get('mufu')} FTZ={r.get('ftz')} "
              f"FFMA={r.get('ffma')} SASS={r.get('sass_lines')} {r.get('regs')}  {r.get('out', '').strip()[-200:]}")
        if r["build_rc"]:
            print(r["log"])


# ---------------------------------------------------------------------------
# prefill/decode performance: llama-bench per backend variant in one L4
# container, optionally with an nsys per-kernel summary of pp512 and tg128


def _json_obj(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return None


@app.function(image=profile_image, gpu=GPU, cpu=8.0, memory=32768, timeout=5400,
              volumes={VOL: vol})
def perf_run(variants: list[str], reps: int, nsys: bool, ppl_chunks: int, ops: str,
             checked: list[str] | None = None, model_name: str = "") -> dict:
    import re
    import shutil
    import time

    vol.reload()
    vroot = pathlib.Path(VOL)
    run = pathlib.Path("/tmp/run")
    shutil.copytree(vroot / "host" / "bin", run / "bin", symlinks=True)
    mname = f"{model_name}.gguf" if model_name else MODEL["name"]
    model = run / mname
    shutil.copy2(vroot / "models" / mname, model)
    binp = run / "bin"
    env = {**os.environ, "LD_LIBRARY_PATH": f"{binp}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
    nsysb = shutil.which("nsys")
    out = {"gpu": _sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader")[1].strip(),
           "nsys": nsysb, "variants": {}}
    if ppl_chunks:
        import urllib.request
        import zipfile
        url = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
        urllib.request.urlretrieve(url, run / "wt.zip")
        with zipfile.ZipFile(run / "wt.zip") as z:
            z.extractall(run / "wt")
        wt = next((run / "wt").rglob("wiki.test.raw"))
    bench = [str(binp / "llama-bench"), "-m", str(model), "-ngl", "99", "-o", "json"]
    for v in variants:
        so = vroot / "backends" / v / "libggml-cuda.so"
        if not so.exists():
            out["variants"][v] = {"missing": True}
            continue
        cwd = run / f"be-{v}"
        cwd.mkdir()
        shutil.copy2(so, cwd)
        r = out["variants"][v] = {}
        if ops and (not checked or v in checked):
            rc, txt = _sh([str(binp / "test-backend-ops"), "-b", "CUDA0", "-o", ops], cwd=cwd, env=env, timeout=2400)
            r["test_backend_ops"] = {"rc": rc, **{k: x for k, x in _parse_tbo(txt).items() if k != "per_op"},
                                     "tail": txt[-800:]}
        r["llama_bench"] = []
        for pn in (["-p", "512", "-n", "0"], ["-p", "0", "-n", "128"]):
            # one process per test; rows are parsed one JSON object at a time so a
            # crash at process exit does not lose the results already printed
            rc, txt = _sh(bench + pn + ["-r", str(reps)], cwd=cwd, env=env, timeout=1200)
            rows = [_json_obj(m) for m in re.findall(r"\{[^{}]*\}", txt)]
            rows = [x for x in rows if x and "avg_ts" in x]
            r["llama_bench"] += [{k: row.get(k) for k in ("n_prompt", "n_gen", "avg_ts", "stddev_ts")} | {"rc": rc}
                                 for row in rows] or [{"rc": rc, "log": txt[-2000:]}]
        if nsys and nsysb:
            for name, pn in (("pp512", ["-p", "512", "-n", "0"]), ("tg128", ["-p", "0", "-n", "128"])):
                rep = cwd / f"{name}"
                t0 = time.time()
                rc, txt = _sh([nsysb, "profile", "-t", "cuda", "-o", str(rep), "--force-overwrite", "true",
                               *bench, *pn, "-r", "3"], cwd=cwd, env=env, timeout=1200)
                rc2, csv = _sh([nsysb, "stats", "-r", "cuda_gpu_kern_sum", "-f", "csv", "-o", str(rep),
                                f"{rep}.nsys-rep"], cwd=cwd, env=env, timeout=600)
                f = next(cwd.glob(f"{name}_cuda_gpu_kern_sum*.csv"), None)
                r[f"nsys_{name}"] = {"rc": rc, "stats_rc": rc2, "seconds": round(time.time() - t0),
                                     "csv": f.read_text() if f else csv[-5000:], "log": txt[-1500:]}
        if ppl_chunks:
            rc, txt = _sh([str(binp / "llama-perplexity"), "-m", str(model), "-ngl", "99", "-f", str(wt),
                           "--chunks", str(ppl_chunks)], cwd=cwd, env=env, timeout=1800)
            fin = [ln for ln in txt.splitlines() if "Final estimate" in ln]
            r["perplexity"] = {"rc": rc, "final": fin[-1] if fin else txt[-1500:]}
    return out


@app.local_entrypoint()
def perf(variants: str = "cuda,cu2sycl", reps: int = 5, nsys: bool = True, ppl_chunks: int = 0, ops: str = "",
         tag: str = "", checked: str = "", model: str = ""):
    """llama-bench pp512/tg128 per variant (same container), nsys kernel summaries,
    optional llama-perplexity on ppl_chunks WikiText-2 chunks and a test-backend-ops -o filter
    (run on the `checked` variants, default all).  model: an EXTRA_MODELS key
    (fetch_model first); default the Qwen2.5-0.5B Q4_0 model."""
    res = perf_run.remote(variants.split(","), reps, nsys, ppl_chunks, ops, [c for c in checked.split(",") if c],
                          model)
    WORK.mkdir(exist_ok=True)
    (WORK / f"perf{'_' + tag if tag else ''}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res["gpu"], res["nsys"])
    for v, r in res["variants"].items():
        print(f"== {v}")
        if r.get("missing"):
            print("   missing")
            continue
        if "test_backend_ops" in r:
            t = r["test_backend_ops"]
            print(f"   test-backend-ops rc={t['rc']} {t['passed']}/{t['total']} fail={t['fail']}")
        lb = r.get("llama_bench")
        for row in lb:
            print("  ", {k: v for k, v in row.items() if k != "log"}, row.get("log", "")[-300:])
        if "perplexity" in r:
            print("  ", r["perplexity"])
        for k in ("nsys_pp512", "nsys_tg128"):
            if k in r:
                print(f"   {k}: rc={r[k]['rc']} stats_rc={r[k]['stats_rc']} {r[k]['seconds']} s")
