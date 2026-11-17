"""Ollama end to end on cu2sycl's translation of ggml-cuda (Modal app cu2sycl-ollama).

Ollama (OLLAMA_TAG) builds llama.cpp at its pin (LLAMA_TAG, plus Ollama's
compat patch, which does not touch ggml) as `llama-server` with
GGML_BACKEND_DL=ON; the CUDA backend is `lib/ollama/cuda_v12/libggml-cuda.so`,
which the Go server hands to llama-server through GGML_BACKEND_PATH.  This app
builds that stock tree, builds the translated ggml-cuda against Ollama's own
libggml-base.so, swaps it in, and runs `ollama serve` with each backend in one
L4 container.

    python bench/ggml/ggml.py coverage --llama <llama.cpp@b12177> --work bench/ollama/_work
    python -m modal run bench/ollama/ollama_modal.py::build_ollama   # Ollama + nvcc backends + model (CPU)
    python -m modal run bench/ollama/ollama_modal.py::build_cu2sycl  # translated ggml-cuda (DPC++, CPU)
    python -m modal run bench/ollama/ollama_modal.py::run            # ollama serve per backend (L4)

Volume cu2sycl-ollama-build:
    stock/{bin/ollama,lib/ollama/...}    Ollama install tree with nvcc's CUDA backend
    backends/cuda-matched/               nvcc ggml-cuda with the translation's options (no graphs, no VMM)
    backends/cu2sycl/                    translated ggml-cuda (DPC++)
    models/                              OLLAMA_MODELS (OLLAMA_MODEL pulled at build time)
    info.json, logs/, ccache/, go/
Remove it with `modal volume delete cu2sycl-ollama-build`.
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import tarfile

import modal

OLLAMA_TAG = "v0.40.16"
OLLAMA_COMMIT = "d63b702609c4300a2ca07be2bdb0adb9834725e5"
LLAMA_TAG = "b12177"  # Ollama's LLAMA_CPP_VERSION at OLLAMA_TAG
LLAMA_COMMIT = "6c01da6278ab6c69ed67d9124806b50d2b299ba7"
GO_VERSION = "1.26.10"  # go.mod at OLLAMA_TAG
OLLAMA_MODEL = "qwen2.5:0.5b"

GPU = os.environ.get("CU2SYCL_MODAL_GPU", "L4")
SM = {"L4": "89", "A10G": "86", "T4": "75", "A100": "80", "H100": "90", "L40S": "89"}[GPU]
# The translation is made at __CUDA_ARCH__ level 720 (bench/ggml/ggml.py CUDA_ARCH) and
# compiled to sm_<SM> code.  ggml's host dispatch picks the highest listed arch <= the
# compute capability the runtime reports (7.2), so it stays on the 7.2 paths; Ollama
# drops a CUDA device whose driver-reported capability (8.9) is not in system_info's
# ARCHS list, so the list names both.
ARCH_LIST = f"720,{SM}0"
DPCPP_URL = "https://github.com/intel/llvm/releases/download/v7.2.0/sycl_linux.tar.gz"

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "libzstd1", "zlib1g",
                 "cmake", "ninja-build", "ccache", "git")
    .run_commands(f"mkdir -p /opt/dpcpp && curl -fsSL {DPCPP_URL} | tar -xz -C /opt/dpcpp",
                  f"curl -fsSL https://go.dev/dl/go{GO_VERSION}.linux-amd64.tar.gz | tar -xz -C /usr/local")
    .env({
        "PATH": "/usr/local/go/bin:/opt/dpcpp/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:"
                "/usr/sbin:/usr/bin:/sbin:/bin",
        "LD_LIBRARY_PATH": "/opt/dpcpp/lib:/usr/local/cuda/lib64",
        "ONEAPI_DEVICE_SELECTOR": "cuda:gpu",
    })
)
app = modal.App("cu2sycl-ollama", image=image)
VOL = "/vol"
vol = modal.Volume.from_name("cu2sycl-ollama-build", create_if_missing=True)

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE  # remote: /root
WORK = HERE / "_work"
RESULTS = ROOT / "bench" / "results"


def _tar(items: list[tuple[pathlib.Path, str]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for src, arc in items:
            t.add(src, arcname=arc)
    return buf.getvalue()


def _untar(data: bytes, dst: pathlib.Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        t.extractall(dst, filter="data")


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


def _build_env() -> dict:
    return {**os.environ, "CCACHE_DIR": f"{VOL}/ccache", "CCACHE_MAXSIZE": "8G", "CCACHE_COMPRESS": "1",
            "CCACHE_BASEDIR": "/tmp", "CMAKE_C_COMPILER_LAUNCHER": "ccache",
            "CMAKE_CXX_COMPILER_LAUNCHER": "ccache", "CMAKE_CUDA_COMPILER_LAUNCHER": "ccache",
            "CMAKE_EXPORT_COMPILE_COMMANDS": "ON", "CMAKE_GENERATOR": "Ninja",
            "GOPATH": f"{VOL}/go", "GOMODCACHE": f"{VOL}/go/mod", "GOCACHE": "/tmp/gocache",
            "GOFLAGS": "-buildvcs=false"}


# ---------------------------------------------------------------------------
# ollama serve helpers


class Server:
    """`ollama serve` from an install tree, log kept in a file."""

    def __init__(self, tree: pathlib.Path, models: str, port: int, env_extra: dict | None = None):
        self.tree, self.port = tree, port
        self.base = f"http://127.0.0.1:{port}"
        self.log = tree / "serve.log"
        self.env = {**os.environ, "OLLAMA_HOST": f"127.0.0.1:{port}", "OLLAMA_MODELS": models,
                    "OLLAMA_KEEP_ALIVE": "10m", "HOME": str(tree), **(env_extra or {})}
        self.proc = None

    def __enter__(self):
        import subprocess
        import time
        import urllib.request
        self.fh = open(self.log, "w")
        self.proc = subprocess.Popen([str(self.tree / "bin" / "ollama"), "serve"], env=self.env,
                                     stdout=self.fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        for _ in range(240):
            try:
                urllib.request.urlopen(self.base + "/api/version", timeout=2).read()
                return self
            except Exception:
                if self.proc.poll() is not None:
                    break
                time.sleep(0.5)
        raise RuntimeError("ollama serve did not come up:\n" + self.log.read_text()[-4000:])

    def __exit__(self, *exc):
        import signal
        import subprocess
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.fh.close()

    def api(self, path: str, body: dict | None = None, timeout: int = 600) -> dict:
        import urllib.request
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def cli(self, *args: str, timeout: int = 900) -> tuple[int, str]:
        return _sh([str(self.tree / "bin" / "ollama"), *args], env=self.env, timeout=timeout)


# ---------------------------------------------------------------------------
# build: Ollama (stock, nvcc CUDA backend), nvcc backend with the translation's
# options, pinned model


@app.function(cpu=16.0, memory=32768, timeout=7200, volumes={VOL: vol})
def build_ollama_remote(matched: bool, pull: bool) -> dict:
    import shlex
    import shutil
    import time

    vroot = pathlib.Path(VOL)
    log = vroot / "logs" / "ollama.log"
    log.unlink(missing_ok=True)
    env = _build_env()
    src = pathlib.Path("/tmp/ollama")
    res: dict = {"ollama_tag": OLLAMA_TAG, "llama_tag": LLAMA_TAG}
    t0 = time.time()
    rc, out = _sh(["git", "clone", "--depth", "1", "--branch", OLLAMA_TAG,
                   "https://github.com/ollama/ollama.git", str(src)], log=log)
    _, head = _sh(["git", "-C", str(src), "rev-parse", "HEAD"])
    res["ollama_commit"] = head.strip()
    if rc or head.strip() != OLLAMA_COMMIT:
        return res | {"error": "clone", "log": out[-3000:]}
    pin = (src / "LLAMA_CPP_VERSION").read_text().strip()
    if pin != LLAMA_TAG:
        return res | {"error": f"LLAMA_CPP_VERSION is {pin}, expected {LLAMA_TAG}"}

    # stock superbuild: Go binary + CPU llama-server (all CPU variants) + cuda_v12 backend,
    # one real arch to keep the build short (Ollama's release builds list 13 archs)
    bld = src / "build"
    rc, out = _sh(["cmake", "-S", str(src), "-B", str(bld), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                   "-DOLLAMA_LLAMA_BACKENDS=cuda_v12", f"-DCMAKE_CUDA_ARCHITECTURES={SM}-real",
                   f"-DOLLAMA_VERSION={OLLAMA_TAG}"], cwd=src, env=env, log=log)
    res["configure_rc"] = rc
    if rc == 0:
        rc, out = _sh(["cmake", "--build", str(bld), "--parallel", "16"], cwd=src, env=env, log=log, timeout=5400)
    res |= {"build_rc": rc, "build_s": round(time.time() - t0), "build_tail": out[-5000:]}
    if rc:
        vol.commit()
        return res
    llama_src = bld / "_deps" / "llama_cpp-src"
    _, lhead = _sh(["git", "-C", str(llama_src), "rev-parse", "HEAD"])
    res["llama_commit"] = lhead.strip()

    stock = vroot / "stock"
    shutil.rmtree(stock, ignore_errors=True)
    (stock / "bin").mkdir(parents=True)
    shutil.copy2(src / "ollama", stock / "bin" / "ollama")
    shutil.copytree(bld / "lib" / "ollama", stock / "lib" / "ollama", symlinks=True)
    res["lib_files"] = sorted(str(p.relative_to(stock / "lib")) for p in (stock / "lib").rglob("*") if p.is_file())
    _, res["ldd_cuda"] = _sh(f"ldd {stock}/lib/ollama/cuda_v12/libggml-cuda.so")
    cc_stock = bld / "llama-server-cuda_v12" / "compile_commands.json"
    if cc_stock.exists():
        ent = next(e for e in json.loads(cc_stock.read_text()) if e["file"].endswith("ggml-cuda/ggml-cuda.cu"))
        res["stock_cuda_defines"] = [a[2:] for a in shlex.split(ent["command"]) if a.startswith("-D")]

    # nvcc ggml-cuda with the options the translation is built with (no CUDA graphs,
    # no VMM), from the same patched llama.cpp tree; its compile definitions are
    # what the translated build uses
    if matched:
        mb = pathlib.Path("/tmp/build-matched")
        rc, out = _sh(["cmake", "-S", str(src / "llama" / "server"), "--preset", "llama_cuda_v12_user_arch",
                       "-B", str(mb), "-G", "Ninja", f"-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP={llama_src}",
                       "-DOLLAMA_LLAMA_CPP_SKIP_COMPAT_PATCH=ON", f"-DCMAKE_CUDA_ARCHITECTURES={SM}-real",
                       "-DGGML_CUDA_GRAPHS=OFF", "-DGGML_CUDA_NO_VMM=ON", "-DGGML_NATIVE=OFF"],
                      env=env, log=log)
        if rc == 0:
            rc, out = _sh(["ninja", "-C", str(mb), "-j16", "ggml-cuda"], env=env, log=log, timeout=3600)
        res["matched_rc"] = rc
        if rc == 0:
            so = next(mb.rglob("libggml-cuda.so"))
            dst = vroot / "backends" / "cuda-matched"
            shutil.rmtree(dst, ignore_errors=True)
            dst.mkdir(parents=True)
            shutil.copy2(so, dst / so.name)
            ent = next(e for e in json.loads((mb / "compile_commands.json").read_text())
                       if e["file"].endswith("ggml-cuda/ggml-cuda.cu"))
            res["cuda_defines"] = [a[2:] for a in shlex.split(ent["command"]) if a.startswith("-D")]
        else:
            res["matched_tail"] = out[-4000:]
    res["seconds"] = round(time.time() - t0)
    _, res["ccache"] = _sh("ccache -s", env=env)

    if pull:  # CPU-only serve is enough to pull
        with Server(stock, f"{VOL}/models", 11500) as s:
            rc, out = s.cli("pull", OLLAMA_MODEL, timeout=1800)
            res["pull"] = {"rc": rc, "tail": out[-500:]}
            res["model_show"] = {k: v for k, v in s.api("/api/show", {"model": OLLAMA_MODEL}).items()
                                 if k in ("details", "modified_at")}
            res["model_list"] = s.api("/api/tags")
    (vroot / "info.json").write_text(json.dumps({k: res.get(k) for k in (
        "ollama_commit", "llama_commit", "cuda_defines", "stock_cuda_defines", "lib_files")}, indent=1))
    vol.commit()
    return res


@app.local_entrypoint()
def build_ollama(matched: bool = True, pull: bool = True):
    res = build_ollama_remote.remote(matched, pull)
    WORK.mkdir(exist_ok=True)
    (WORK / "build_ollama.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print({k: res.get(k) for k in ("ollama_commit", "llama_commit", "configure_rc", "build_rc", "matched_rc",
                                   "build_s", "seconds", "error")})
    if res.get("build_rc") or res.get("error"):
        print(res.get("build_tail") or res.get("log"))
    if res.get("matched_tail"):
        print(res["matched_tail"])
    print("pull:", res.get("pull"))


# ---------------------------------------------------------------------------
# translated ggml-cuda (DPC++) against Ollama's libggml-base.so


def _parse_build_log(text: str) -> dict:
    import re
    from collections import Counter
    failed = sorted({ln.split("FAILED: ", 1)[1].strip() for ln in text.splitlines() if ln.startswith("FAILED: ")})
    rx = re.compile(r"^(/\S+?):(\d+):(\d+): (?:fatal )?error: (.*)$")
    locs, msgs = set(), Counter()
    for ln in text.splitlines():
        m = rx.match(ln)
        if m:
            f, line, _, msg = m.groups()
            f = f.split("/out/")[-1].split("/llama/")[-1]
            if (f, line, msg) not in locs:
                locs.add((f, line, msg))
                msgs[f"{f}:{line}: {msg}"] += 1
    link = [ln for ln in text.splitlines() if "undefined reference" in ln or "undefined symbol" in ln
            or "ld: error" in ln or "ld.lld: error" in ln][:100]
    return {"failed_objects": failed, "distinct_error_locations": len(locs),
            "errors": list(msgs)[:300], "link_errors": link}


def _stub_base() -> str:
    """Empty libggml-base.so so the objects compile (into ccache) before Ollama's exists."""
    so = "/tmp/stub/libggml-base.so"
    _sh(f"mkdir -p /tmp/stub && echo 'int cu2sycl_stub;' | gcc -shared -x c - -o {so}")
    return so


@app.function(cpu=16.0, memory=32768, timeout=5400, volumes={VOL: vol})
def build_cu2sycl_remote(tgz: bytes, extra_defines: list[str], base_defines: list[str] | None = None) -> dict:
    import shutil
    import time

    vol.reload()
    vroot = pathlib.Path(VOL)
    work, bld = pathlib.Path("/tmp/w"), pathlib.Path("/tmp/w/build")
    _untar(tgz, work)
    log = vroot / "logs" / "cu2sycl.log"
    log.unlink(missing_ok=True)
    env = {**os.environ, "CCACHE_DIR": f"{VOL}/ccache-sycl", "CCACHE_MAXSIZE": "8G", "CCACHE_COMPRESS": "1",
           "CCACHE_BASEDIR": "/tmp"}
    if base_defines is None:  # nvcc's definitions for ggml-cuda (build_ollama, matched build)
        base_defines = json.loads((vroot / "info.json").read_text())["cuda_defines"]
    base = vroot / "stock/lib/ollama/libggml-base.so"
    defines = [d for d in base_defines if not d.startswith(("GGML_USE_NCCL", "GGML_CUDA_USE_GRAPHS"))]
    defines += [f"__CUDA_ARCH_LIST__={ARCH_LIST}"] + extra_defines
    # the fattn-vec instances to compile follow the nvcc target's GGML_CUDA_FA_QUANTS
    fa = next((d.split("=", 1)[1].strip('"') for d in defines if d.startswith("GGML_CUDA_FA_QUANTS=")), None)
    t0 = time.time()
    rc, out = _sh(["cmake", "-S", str(work / "backend"), "-B", str(bld), "-G", "Ninja",
                   "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=clang++",
                   "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
                   f"-DCU2SYCL_OUT={work}/out", f"-DLLAMA_SRC={work}/llama", f"-DCU2SYCL_STUBS={work}/stubs",
                   f"-DGGML_BASE_LIB={base if base.exists() else _stub_base()}", f"-DSYCL_ARCH=sm_{SM}",
                   "-DSYCL_EXTRA_FLAGS=-ferror-limit=0 -w", "-DGGML_CUDA_DEFINES=" + ";".join(defines)]
                  + ([f"-DGGML_CUDA_FA_QUANTS={fa.replace(',', ';')}"] if fa else []), env=env, log=log)
    res = {"cmake_rc": rc, "cmake_log": out[-3000:], "defines": defines}
    if rc == 0:
        rc, out = _sh(["ninja", "-C", str(bld), "-k", "0", "-j16", "ggml-cuda"], env=env, log=log, timeout=5000)
        res |= {"rc": rc, **_parse_build_log(out), "log_tail": out[-3000:]}
        so = bld / "libggml-cuda.so"
        if rc == 0 and so.exists() and base.exists():
            dst = vroot / "backends" / "cu2sycl"
            shutil.rmtree(dst, ignore_errors=True)
            dst.mkdir(parents=True)
            shutil.copy2(so, dst / so.name)
            _, res["ldd"] = _sh(f"ldd {dst / so.name}")
        _, n = _sh(f"ninja -C {bld} -t targets all | grep -c '\\.cpp\\.o:'")
        res["n_objects"] = n.strip()
    res["seconds"] = round(time.time() - t0)
    vol.commit()
    return res


@app.local_entrypoint()
def build_cu2sycl(defines: str = "", base_defines: str = ""):
    """base_defines: JSON file with a "defines" list to use instead of the nvcc build's
    (lets the objects compile into ccache before build_ollama has finished).
    Needs `ggml.py coverage --work bench/ollama/_work` (translation) and LLAMA_CPP_B12177
    (llama.cpp checkout at LLAMA_TAG, for ggml/include and ggml/src/*.h)."""
    llama = pathlib.Path(os.environ.get("LLAMA_CPP_B12177", "../llamacpp-src/llama.cpp-b12177"))
    items = [(WORK / "ggml-sycl-out", "out"), (WORK / "stubs", "stubs"), (ROOT / "bench/ggml/backend", "backend"),
             (llama / "ggml/include", "llama/ggml/include")]
    items += [(p, f"llama/ggml/src/{p.name}") for p in (llama / "ggml/src").glob("*.h")]
    bd = json.loads(pathlib.Path(base_defines).read_text())["defines"] if base_defines else None
    res = build_cu2sycl_remote.remote(_tar(items), [d for d in defines.split(",") if d], bd)
    (WORK / "build_cu2sycl.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"cmake rc={res['cmake_rc']} rc={res.get('rc')} objects={res.get('n_objects')} in {res['seconds']} s")
    if res["cmake_rc"]:
        print(res["cmake_log"])
    print("failed objects:", len(res.get("failed_objects", [])), "error locations:",
          res.get("distinct_error_locations"))
    for e in res.get("errors", [])[:60]:
        print("  ", e[:240])
    for e in res.get("link_errors", [])[:30]:
        print("  ", e[:240])
    if res.get("rc") and not res.get("failed_objects"):
        print(res.get("log_tail"))


# ---------------------------------------------------------------------------
# run: ollama serve with each backend in one GPU container

ANSWER_PROMPT = "Why is the sky blue? Answer in two sentences."
LONG_PROMPT = "Write a detailed, multi-paragraph essay on the history of the printing press."
PROMPT_EVAL_TEXT = " ".join(
    f"Section {i}. The river carried silt from the mountains to the delta, where farmers planted rice, "
    f"traders built warehouses, and engineers measured the tides every morning." for i in range(1, 25))


def _rates(r: dict) -> dict:
    out = {k: r.get(k) for k in ("prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration",
                                 "load_duration", "total_duration")}
    if r.get("eval_duration"):
        out["eval_tps"] = r["eval_count"] / (r["eval_duration"] / 1e9)
    if r.get("prompt_eval_duration"):
        out["prompt_eval_tps"] = r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9)
    return out


def _log_lines(text: str) -> list[str]:
    keys = ("inference compute", "skipping CUDA", "compute capability", "ARCHS", "offload", "GGML_BACKEND_PATH",
            "error", "Error", "panic", "SIGSEGV", "segfault", "terminate", "discovery", "load_backend",
            "CUDA0", "flash_attn", "system_info", "exit status")
    return [ln[:400] for ln in text.splitlines() if any(k in ln for k in keys)][:150]


@app.function(gpu=GPU, cpu=8.0, memory=32768, timeout=3600, volumes={VOL: vol})
def run_remote(variants: list[str], reps: int, num_predict: int) -> dict:
    import shutil
    import time

    vol.reload()
    vroot = pathlib.Path(VOL)
    models = pathlib.Path("/tmp/models")
    shutil.copytree(vroot / "models", models)  # local copy: model load is not timed off the Volume
    out = {"gpu": _sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader")[1].strip(),
           "ollama_tag": OLLAMA_TAG, "model": OLLAMA_MODEL, "variants": {}}
    for port, v in enumerate(variants, start=11500):
        tree = pathlib.Path(f"/tmp/ollama-{v}")
        shutil.copytree(vroot / "stock", tree, symlinks=True)
        if v != "cuda":
            so = vroot / "backends" / v / "libggml-cuda.so"
            if not so.exists():
                out["variants"][v] = {"missing": True}
                continue
            shutil.copy2(so, tree / "lib" / "ollama" / "cuda_v12" / "libggml-cuda.so")
        r: dict = {}
        t0 = time.time()
        try:
            with Server(tree, str(models), port) as s:
                opts = {"temperature": 0, "seed": 42, "num_predict": num_predict}
                w = s.api("/api/generate", {"model": OLLAMA_MODEL, "prompt": "Hello", "stream": False,
                                            "options": {**opts, "num_predict": 8}})
                r["load_s"] = round(time.time() - t0, 1)
                r["warmup"] = _rates(w)
                r["ps"] = s.api("/api/ps")
                r["answer"] = []
                for i in range(reps):
                    g = s.api("/api/generate", {"model": OLLAMA_MODEL, "prompt": ANSWER_PROMPT, "stream": False,
                                                "options": opts})
                    r["answer"].append({"response": g.get("response"), **_rates(g)})
                r["long"] = []  # eval rate over a long greedy generation (the answer above is ~24 tokens)
                for i in range(reps):
                    g = s.api("/api/generate", {"model": OLLAMA_MODEL, "prompt": LONG_PROMPT, "stream": False,
                                                "options": {**opts, "num_predict": 256}})
                    r["long"].append({"response": g.get("response"), **_rates(g)})
                r["prompt_eval"] = []
                for i in range(reps):  # distinct first token per rep: no prompt-cache reuse
                    g = s.api("/api/generate", {"model": OLLAMA_MODEL, "stream": False,
                                                "prompt": f"Request {i + 1}. Summarize in one sentence. "
                                                          + PROMPT_EVAL_TEXT,
                                                "options": {**opts, "num_predict": 32, "num_ctx": 4096}})
                    r["prompt_eval"].append({"response": g.get("response"), **_rates(g)})
                c = s.api("/api/chat", {"model": OLLAMA_MODEL, "stream": False, "options": opts,
                                        "messages": [{"role": "user", "content": "What is the capital of France?"}]})
                r["chat"] = {"content": c.get("message", {}).get("content"), **_rates(c)}
                rc, txt = s.cli("run", OLLAMA_MODEL, "--verbose", "Name three primary colors.", timeout=600)
                r["cli"] = {"rc": rc, "out": txt[-1500:]}
                r["ps_after"] = s.api("/api/ps")
        except Exception as e:  # keep the log of a failed variant
            r["exception"] = repr(e)[:2000]
        logtxt = (tree / "serve.log").read_text(errors="replace")
        r["log"] = _log_lines(logtxt)
        r["log_tail"] = logtxt[-3000:]
        r["seconds"] = round(time.time() - t0)
        out["variants"][v] = r
    return out


@app.local_entrypoint()
def run(variants: str = "cuda,cuda-matched,cu2sycl", reps: int = 3, num_predict: int = 128):
    import statistics
    res = run_remote.remote(variants.split(","), reps, num_predict)
    WORK.mkdir(exist_ok=True)
    (WORK / "run.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res["gpu"])
    summary = {"gpu": res["gpu"], "ollama_tag": OLLAMA_TAG, "ollama_commit": OLLAMA_COMMIT,
               "llama_cpp_tag": LLAMA_TAG, "llama_cpp_commit": LLAMA_COMMIT, "model": OLLAMA_MODEL,
               "arch_list": ARCH_LIST, "variants": {}}
    for v, r in res["variants"].items():
        if r.get("missing") or r.get("exception"):
            print(f"== {v}: {r.get('exception') or 'missing'}")
            print("\n".join(r.get("log", [])[-40:]))
            summary["variants"][v] = {"error": r.get("exception") or "missing", "log": r.get("log", [])[-40:]}
            continue
        ev = [a["eval_tps"] for a in r["long"] if a.get("eval_tps")]
        sev = [a["eval_tps"] for a in r["answer"] if a.get("eval_tps")]
        pe = [a["prompt_eval_tps"] for a in r["prompt_eval"] if a.get("prompt_eval_tps")]
        ps = r["ps"].get("models", [{}])[0]
        s = {"eval_tps_median": statistics.median(ev) if ev else None, "eval_tps": ev,
             "eval_tokens_long": [a.get("eval_count") for a in r["long"]],
             "short_answer_eval_tps": sev,
             "prompt_eval_tps_median": statistics.median(pe) if pe else None, "prompt_eval_tps": pe,
             "prompt_eval_tokens": r["prompt_eval"][0].get("prompt_eval_count"),
             "eval_tokens": r["answer"][0].get("eval_count"),
             "size": ps.get("size"), "size_vram": ps.get("size_vram"), "load_s": r.get("load_s"),
             "answer": r["answer"][0]["response"], "chat": r["chat"]["content"],
             "long_text_head": (r["long"][0]["response"] or "")[:400],
             "answers_identical_across_reps": len({a["response"] for a in r["answer"]}) == 1,
             "inference_compute": [ln for ln in r["log"] if "inference compute" in ln][:4]}
        summary["variants"][v] = s
        print(f"== {v}: eval {s['eval_tps_median']:.1f} t/s, prompt eval {s['prompt_eval_tps_median']:.1f} t/s "
              f"({s['prompt_eval_tokens']} tokens), vram {s['size_vram']}/{s['size']}")
        print("   answer:", (s["answer"] or "").replace("\n", " ")[:300])
        print("   chat:  ", (s["chat"] or "").replace("\n", " ")[:200])
        for ln in s["inference_compute"]:
            print("   ", ln[:300])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "ollama.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"wrote {RESULTS / 'ollama.json'}")
