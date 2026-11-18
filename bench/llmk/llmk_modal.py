"""Modal driver for the LLM-kernel benchmark (bench/llmk).

    python bench/llmk/llmk.py stage                           # local: copy sources, translate
    python -m modal run bench/llmk/llmk_modal.py::stage [--only a,b]  # same, translating on Modal
    python -m modal run bench/llmk/llmk_modal.py [--only a,b] [--build-only] [--rounds 3]
    python -m modal run bench/llmk/llmk_modal.py::sh --cmd '...' [--only a] [--gpu]

Both variants (nvcc on the CUDA driver, DPC++ 7.2 CUDA backend on the cu2sycl
translation) are built on CPU containers; then ONE L4 container runs every
kernel's two binaries back to back, alternating which goes first each round,
and keeps each case's best round.  Results: bench/results/llmk.json + .md.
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
SM = {"L4": "89", "A10G": "86", "A100": "80", "L40S": "89"}[GPU]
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
APP = os.environ.get("CU2SYCL_LLMK_APP", "cu2sycl-llmk")
app = modal.App(APP, image=image)
VOL = modal.Volume.from_name(os.environ.get("CU2SYCL_LLMK_VOLUME", "cu2sycl-llmk-bins"), create_if_missing=True)
VARIANTS = ["cuda", "cu2sycl"]


def _untar(data: bytes, dst: pathlib.Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        if hasattr(tarfile, "data_filter"):
            t.extractall(dst, filter="data")
        else:  # Python < 3.10.12 (laptop): our own tarballs only
            t.extractall(dst)


def _tar(root: pathlib.Path, paths: list[str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for p in paths:
            if (root / p).exists():
                t.add(root / p, arcname=p)
    return buf.getvalue()


@app.function(cpu=16.0, memory=65536, timeout=7200, volumes={"/bins": VOL})
def build(src_tgz: bytes, jobs: list[dict]) -> dict:
    import shutil
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    work = pathlib.Path(tempfile.mkdtemp())
    _untar(src_tgz, work)

    def one(j):
        import time
        d = f"{j['name']}-{j['variant']}"
        t0 = time.time()
        try:
            r = subprocess.run(["bash", "-c", j["cmd"]], cwd=work, capture_output=True, timeout=6600)
            rc, log = r.returncode, (r.stdout + r.stderr).decode(errors="replace")
        except subprocess.TimeoutExpired:
            rc, log = -9, "build timeout"
        secs = round(time.time() - t0)
        dst = pathlib.Path("/bins") / d
        if dst.exists():
            shutil.rmtree(dst)
        if rc == 0 and (work / d / "main").exists():
            dst.mkdir(parents=True)
            shutil.copy2(work / d / "main", dst / "main")
        return d, rc, log[-8000:], secs

    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(one, jobs))
    VOL.commit()
    # build seconds: wall time of the job, sharing the container with up to 3 other jobs
    return {d: {"rc": rc, "log": log, "build_secs": secs} for d, rc, log, secs in res}


@app.function(gpu=GPU, cpu=4.0, memory=16384, timeout=3600, volumes={"/bins": VOL})
def run(names: list[str], rounds: int, timeout_s: int = 300) -> dict:
    """All kernels in one container: per kernel, both variants back to back,
    order alternating per round."""
    import subprocess
    import time

    sys.path.insert(0, "/root")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    out = {"gpu": gpu, "kernels": {}}
    for n in names:
        res = {}
        present = [v for v in VARIANTS if (pathlib.Path("/bins") / f"{n}-{v}" / "main").exists()]
        for rnd in range(rounds):
            for v in (present if rnd % 2 == 0 else list(reversed(present))):
                d = pathlib.Path("/bins") / f"{n}-{v}"
                t0 = time.monotonic()
                try:
                    r = subprocess.run(["./main"], cwd=d, capture_output=True, timeout=timeout_s)
                    rc, txt = r.returncode, (r.stdout + r.stderr).decode(errors="replace")
                except subprocess.TimeoutExpired as e:
                    rc, txt = -9, ((e.stdout or b"") + (e.stderr or b"")).decode(errors="replace") + "\nTIMEOUT"
                res.setdefault(v, []).append({"rc": rc, "out": txt[-12000:], "wall": time.monotonic() - t0})
                if rc == -9:
                    break
        out["kernels"][n] = res
        print(n, {v: [x["rc"] for x in xs] for v, xs in res.items()}, flush=True)
    return out


@app.function(cpu=16.0, memory=65536, timeout=3600, volumes={"/bins": VOL})
def shell(src_tgz: bytes, cmd: str) -> str:
    import subprocess
    import tempfile

    work = pathlib.Path(tempfile.mkdtemp())
    _untar(src_tgz, work)
    r = subprocess.run(["bash", "-c", cmd], cwd=work, capture_output=True, timeout=3500)
    return (r.stdout + r.stderr).decode(errors="replace")[-60000:]


@app.function(gpu=GPU, cpu=8.0, memory=32768, timeout=3600, volumes={"/bins": VOL})
def gpu_shell(src_tgz: bytes, cmd: str) -> str:
    return shell.local(src_tgz, cmd)


@app.function(cpu=2.0, memory=16384, timeout=3600)
def translate(src_tgz: bytes, k: dict) -> dict:
    """Run cu2sycl on one staged CUDA dir (./<name>-cuda, translator in ./src);
    returns the translation as a tarball (the laptop only copies files)."""
    import subprocess
    import time
    work = pathlib.Path("/work")
    _untar(src_tgz, work)
    n = k["name"]
    sys.path.insert(0, str(work / "llmk"))
    import llmk  # noqa: E402
    cdir, out = work / f"{n}-cuda", work / f"{n}-cu2sycl"
    argv = llmk.translate_argv(k, cdir, out, work / f"{n}.report.json", python=sys.executable)
    t0 = time.time()
    r = subprocess.run(argv, env=dict(os.environ, PYTHONPATH=str(work / "src")), capture_output=True,
                       text=True, timeout=3500)
    out.mkdir(parents=True, exist_ok=True)
    paths = [f"{n}-cu2sycl"] + ([f"{n}.report.json"] if (work / f"{n}.report.json").exists() else [])
    return {"rc": r.returncode, "log": (r.stdout + r.stderr)[-4000:], "secs": round(time.time() - t0),
            "tgz": _tar(work, paths)}


def _llmk():
    here = pathlib.Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import llmk  # noqa: E402
    return llmk


@app.local_entrypoint()
def sh(cmd: str, only: str = "", extra: str = "", gpu: bool = False):
    """Run a shell command over staged kernel dirs (./<name>-cuda, ./<name>-cu2sycl);
    --extra DIR ships a local directory as ./extra."""
    llmk = _llmk()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for n in filter(None, only.split(",")):
            for v in VARIANTS:
                if (llmk.STAGE / f"{n}-{v}").exists():
                    t.add(llmk.STAGE / f"{n}-{v}", arcname=f"{n}-{v}")
        if extra:
            t.add(extra, arcname="extra")
        t.add(llmk.ROOT / "src" / "cu2sycl" / "runtime", arcname="cu2sycl_runtime")
    print((gpu_shell if gpu else shell).remote(buf.getvalue(), cmd))


@app.local_entrypoint()
def check(only: str, variants: str = "cu2sycl", run: bool = False, errors: int = 40):
    """Build the given staged kernels in one container and print the first
    compile errors; with --run also run them on the GPU and print the LLMK
    lines.  Touches neither the binaries volume nor bench/results (safe to
    use while iterating on a translator fix):
        modal run bench/llmk/llmk_modal.py::check --only a,b [--variants cuda,cu2sycl] [--run]"""
    llmk = _llmk()
    ks = [k for k in llmk.kernels() if k["name"] in set(only.split(","))]
    cmds = []
    for k in ks:
        for v, c in llmk.build_commands(k).items():
            if v in variants.split(","):
                d = f"{k['name']}-{v}"
                exe = f"(cd {d} && ./main 2>&1 | grep -E 'LLMK|mismatch|ERROR|error' | head -60)" if run else "true"
                cmds.append(f"echo '##### {d}'; ( {c} ) > /tmp/{d}.log 2>&1 && {{ echo BUILD OK; {exe}; }} || "
                            f"{{ echo BUILD FAILED; grep -E 'error|undefined reference' /tmp/{d}.log | head -{errors}; }}")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for k in ks:
            for v in variants.split(","):
                if (llmk.STAGE / f"{k['name']}-{v}").exists():
                    t.add(llmk.STAGE / f"{k['name']}-{v}", arcname=f"{k['name']}-{v}")
    script = "\n".join(cmds)
    print((gpu_shell if run else shell).remote(buf.getvalue(), script))


@app.local_entrypoint()
def main(only: str = "", rounds: int = 3, build_only: bool = False, skip_build: bool = False,
         variants: str = "cuda,cu2sycl", shards: int = 0):
    llmk = _llmk()
    ks = [k for k in llmk.kernels() if not only or k["name"] in set(only.split(","))]
    ks = [k for k in ks if (llmk.STAGE / f"{k['name']}-cuda").exists()]
    want = set(variants.split(","))
    logs_path = llmk.STAGE / "modal_build.json"
    logs = json.loads(logs_path.read_text()) if logs_path.exists() else {}
    if not skip_build:
        jobs = [{"name": k["name"], "variant": v, "cmd": c} for k in ks
                for v, c in llmk.build_commands(k).items() if v in want]
        shards = shards or max(1, min(8, (len(jobs) + 3) // 4))
        groups = [jobs[i::shards] for i in range(shards)]
        tgzs = [_tar(llmk.STAGE, sorted({f"{j['name']}-{j['variant']}" for j in g})) for g in groups]
        print(f"{len(ks)} kernels, {len(jobs)} build jobs in {shards} shards")
        for r in build.map(tgzs, groups):
            logs.update(r)
        logs_path.write_text(json.dumps(logs, indent=1), encoding="utf-8")
        for v in sorted(want):
            bad = [k["name"] for k in ks if logs.get(f"{k['name']}-{v}", {}).get("rc") != 0]
            print(f"{v}: {len(ks) - len(bad)}/{len(ks)} built; failed: {','.join(bad)}")
    if build_only:
        return
    r = run.remote([k["name"] for k in ks], rounds)
    old = {}
    if llmk.RESULTS.exists():
        old = {x["name"]: x for x in json.loads(llmk.RESULTS.read_text())["kernels"]}
    for k in ks:
        n = k["name"]
        row = {"name": n}
        for v in VARIANTS:
            lg = logs.get(f"{n}-{v}", {})
            runs = r["kernels"].get(n, {}).get(v, [])
            ent = {"built": lg.get("rc") == 0}
            if not ent["built"]:
                ent["status"] = "build failed"
                ent["build_log"] = lg.get("log", "")[-3000:]
            elif not runs:
                ent["status"] = "not run"
            else:
                per = {}
                for x in runs:
                    for c, m in llmk.parse(x["out"]).items():
                        per.setdefault(c, []).append(m)
                # best (lowest) time over rounds; a case passes only if every round passed
                ent["cases"] = {c: {"us": min(m["us"] for m in ms), "ok": all(m["ok"] for m in ms),
                                    "stream_us": min((m["stream_us"] for m in ms if m.get("stream_us")),
                                                     default=None),
                                    "err": ms[-1]["err"], "rounds": len(ms)} for c, ms in per.items()}
                ent["rc"] = [x["rc"] for x in runs]
                ent["status"] = "ok" if all(x["rc"] == 0 for x in runs) else f"rc={ent['rc']}"
                ent["output"] = runs[-1]["out"][-3000:]
            row[v] = ent
        old[n] = row
    res = {"gpu": r["gpu"], "rounds": rounds, "kernels": [old[n] for n in sorted(old)]}
    llmk.RESULTS.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    sys.argv = ["llmk.py", "report"]
    llmk.main()


@app.local_entrypoint()
def stage(only: str = "", args: str = "", tag: str = ""):
    """llmk.py stage, with the translation on Modal (one container per kernel):
    sources are copied locally, cu2sycl runs remotely, results land in _stage.
    Experiments: --args '--no-inline' adds translator options, --tag X writes
    the translation to <name>-cu2sycl-X instead (the benchmark ignores it)."""
    llmk = _llmk()
    import shutil
    import tempfile
    srcs = json.loads((llmk.HERE / "sources.json").read_text())
    extra_args = args.split()
    ks = [k for k in llmk.kernels() if not only or k["name"] in set(only.split(","))]
    llmk.STAGE.mkdir(exist_ok=True)
    tgzs, jobs = [], []
    for k in ks:
        cdir = llmk.stage_one(k, srcs)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as t:
            t.add(cdir, arcname=cdir.name)
            t.add(llmk.ROOT / "src", arcname="src")
            t.add(llmk.HERE / "llmk.py", arcname="llmk/llmk.py")
        tgzs.append(buf.getvalue())
        a = {x: k[x] for x in ("name", "cuda_arch", "cu2sycl_args") if x in k}
        a["cu2sycl_args"] = list(a.get("cu2sycl_args", [])) + extra_args
        jobs.append(a)
    logp = llmk.STAGE / "translate.json"
    log = json.loads(logp.read_text()) if logp.exists() else {}
    for k, r in zip(ks, translate.map(tgzs, jobs)):
        n = k["name"]
        out = llmk.STAGE / (f"{n}-cu2sycl-{tag}" if tag else f"{n}-cu2sycl")
        if out.exists():
            shutil.rmtree(out)
        tmp = pathlib.Path(tempfile.mkdtemp(dir=llmk.STAGE))
        _untar(r.pop("tgz"), tmp)
        shutil.move(str(tmp / f"{n}-cu2sycl"), str(out))
        if (tmp / f"{n}.report.json").exists():
            shutil.move(str(tmp / f"{n}.report.json"), str(llmk.STAGE / f"{n}{'-' + tag if tag else ''}.report.json"))
        shutil.rmtree(tmp, ignore_errors=True)
        cdir = llmk.STAGE / f"{n}-cuda"
        llmk.finish_translation(cdir, out)
        llmk.stage_toolchain(k, cdir, srcs)
        log[n + ("-" + tag if tag else "")] = r
        print(f"{n}: translate rc={r['rc']} ({r['secs']} s)" + ("" if r["rc"] == 0 else "\n" + r["log"]))
    logp.write_text(json.dumps(log, indent=1))
