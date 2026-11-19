"""Step 2 of the fresh held-out wild set (PREREG.md): CUDA-only vetting on Modal.

Nothing here runs or looks at cu2sycl or SYCLomatic. For each candidate repo:

  analyze (CPU)  shallow clone at the default branch; drop the repo if any path or
                 source mentions SYCL/DPCT (a SYCL port ships with it), or it needs
                 a library the container lacks (OpenGL/GLUT/OpenCV/MPI/NCCL/cuDNN/
                 torch/Python); find program units = a .cu/.cpp file with main()
                 plus the other sources of its directory (at least one .cu among
                 them); recover run arguments (README / Makefile run line, the D1
                 approach of bench/wild/runargs.py); keep the pruned tree on the Volume.
  build (CPU)    nvcc -O3 -std=c++17 -arch=sm_89 on the unit's sources, libraries
                 from its #includes; if the link fails with undefined references,
                 retry once with every non-main source under the unit directory.
  run (L4)       the binary twice from its directory, stdin closed, 60 s limit each.

    python -m modal run bench/rolling/vet_modal.py --stage analyze|build|run|all|restore

Reads _private/pool.json (written by select.py pool); writes _private/vet_{analyze,build,run}.json.
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import re
import sys
import tarfile

import modal

SM = "89"
image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "ca-certificates", "build-essential", "libomp-dev")
    .env({"PATH": "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
          "LD_LIBRARY_PATH": "/usr/local/cuda/lib64"})
)
app = modal.App("cu2sycl-roll-vet", image=image)
VOL = modal.Volume.from_name("cu2sycl-roll-vet-vol", create_if_missing=True)
V = pathlib.Path("/vol")

SRC_EXT = {".cu", ".cpp", ".cc", ".c", ".cxx"}
HDR_EXT = {".cuh", ".h", ".hpp", ".hh", ".inl", ".inc"}
SKIP_DIRS = {".git", "build", "third_party", "thirdparty", "3rdparty", "external", "extern", "vendor", "deps",
             "cmake-build-debug", "cmake-build-release", "node_modules", "venv", ".venv", "out", "bin"}
MAIN_RE = re.compile(r"^\s*(?:int|void|auto)\s+main\s*\(", re.M)
SYCL_PATH_RE = re.compile(r"(?i)sycl|dpct|\.dp\.(?:cpp|hpp)$|c2s")
SYCL_TEXT_RE = re.compile(r"(?i)#\s*include\s*[<\"](?:sycl|CL/sycl|dpct|oneapi/)|\bsycl::|\bdpct::")
BAD_INC_RE = re.compile(r"#\s*include\s*[<\"](?:GL/|GLFW|glut|GLUT|glad|opencv|cv\.h|highgui|mpi\.h|nccl\.h|cudnn|"
                        r"torch/|ATen/|c10/|pybind11|Python\.h|Eigen/|boost/|SDL|X11/|vulkan|cuda_gl_interop|"
                        r"helper_cuda|helper_functions|benchmark/benchmark|gtest/|catch2|nvml\.h|cutensor|cudss|"
                        r"cufile|nvjpeg|npp|nvshmem|matplot|png\.h|jpeglib|tiff|hdf5|netcdf|fftw3|mkl|zlib\.h)")
LIBS = [(r"cublasLt\.h", "-lcublasLt -lcublas"), (r"cublas(?:_v2)?\.h", "-lcublas"), (r"curand(?:_kernel)?\.h", "-lcurand"),
        (r"cufft", "-lcufft"), (r"cusparse", "-lcusparse"), (r"cusolver", "-lcusolver -lcublas -lcusparse"),
        (r"nvrtc\.h", "-lnvrtc -lcuda"), (r"[<\"]cuda\.h[>\"]", "-lcuda")]
INC_RE = re.compile(r"#\s*include\s*([<\"][^>\"]+[>\"])")
FAST_RE = re.compile(r"(?<![\w-])--?use[_-]fast[_-]math(?![\w-])")
RUN_TIMEOUT = 60


def _read(p: pathlib.Path) -> str:
    try:
        return p.read_text(errors="replace")
    except OSError:
        return ""


def _readme_args(d: pathlib.Path, names: list[str]) -> str | None:
    """D1 approach (bench/wild/runargs.py) for a GitHub program: first README line of the form
    `./<binary> args` (binary = main / the main file's stem / the target name), else None."""
    alt = "|".join(re.escape(n) for n in names if n)
    for name in ("README.md", "README", "README.txt", "readme.md", "Readme.md"):
        p = d / name
        if not p.is_file():
            continue
        for line in _read(p).splitlines():
            m = re.match(rf"\s*(?:\$\s*|>\s*)?\./(?:build/|bin/)?(?:{alt})\b([^`|&;<>]*)", line)
            if m:
                return m.group(1).strip().strip("`").strip()
    return None


def _make_args(d: pathlib.Path, names: list[str]) -> str | None:
    p = d / "Makefile"
    if not p.is_file():
        return None
    t = re.sub(r"\\\n\s*", " ", _read(p))
    m = re.search(r"^run\s*:.*\n((?:\t.*\n?)+)", t, re.M)
    if not m:
        return None
    alt = "|".join(re.escape(n) for n in names if n)
    for line in m.group(1).splitlines():
        mm = re.match(rf"\s*\./(?:{alt}|\$\(\w+\))\b(.*)$", line.strip())
        if mm:
            a = mm.group(1).strip()
            return None if "$(" in a else a
    return None


@app.function(cpu=2.0, memory=4096, timeout=3600, volumes={"/vol": VOL}, max_containers=16)
def analyze(repos: list[dict]) -> list[dict]:
    import shutil
    import subprocess
    import tempfile
    out = []
    for r in repos:
        key = r["full_name"].replace("/", "__")
        rec = {"repo": r["full_name"], "key": key, "units": [], "drop": None}
        tmp = pathlib.Path(tempfile.mkdtemp())
        try:
            p = subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/{r['full_name']}.git",
                                str(tmp / "r")], capture_output=True, text=True, timeout=300,
                               env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1"))
        except subprocess.TimeoutExpired:
            rec["drop"] = "clone timeout"
            out.append(rec)
            continue
        root = tmp / "r"
        if p.returncode:
            rec["drop"] = "clone failed"
            out.append(rec)
            continue
        rec["commit"] = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                       text=True).stdout.strip()
        files = [f for f in root.rglob("*") if f.is_file() and ".git" not in f.relative_to(root).parts]
        rels = [f.relative_to(root).as_posix() for f in files]
        if any(SYCL_PATH_RE.search(x) for x in rels):
            rec["drop"] = "ships SYCL/DPCT files"
        elif any(re.search(r"(?:^|/)[\w.+-]+-cuda/(?:Makefile|main\.cu)$", x) for x in rels):
            rec["drop"] = "copy of HeCBench programs"
        elif any(re.search(r"(?:^|/)(?:train_gpt2\.cu|llmc/)|helper_cuda\.h$", x) for x in rels):
            rec["drop"] = "copy of llm.c / cuda-samples code"
        srcs = [f for f in files if f.suffix in SRC_EXT | HDR_EXT]
        texts = {f: _read(f) for f in srcs if f.stat().st_size < 2_000_000}
        if not rec["drop"] and any(SYCL_TEXT_RE.search(t) for t in texts.values()):
            rec["drop"] = "SYCL code in sources"
        size = sum(f.stat().st_size for f in files)
        if not rec["drop"] and size > 300_000_000:
            rec["drop"] = "tree over 300 MB"
        if rec["drop"]:
            out.append(rec)
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        mains = [f for f in srcs if f.suffix in SRC_EXT and f in texts and MAIN_RE.search(texts[f])
                 and not (set(p.lower() for p in f.relative_to(root).parts[:-1]) & SKIP_DIRS)]
        build_txt = " ".join(_read(f) for f in files if f.name in ("Makefile", "CMakeLists.txt") or f.suffix == ".sh")
        for m in mains:
            d = m.parent
            others = [f for f in d.iterdir() if f.is_file() and f.suffix in SRC_EXT and f != m
                      and not (f in texts and MAIN_RE.search(texts[f]))]
            unit_srcs = [m] + sorted(others)
            if not any(f.suffix == ".cu" for f in unit_srcs):
                continue
            # local headers reached from the unit's sources (one level of the include closure is enough
            # to see bad libraries and to size the program)
            closure, todo = set(unit_srcs), list(unit_srcs)
            while todo:
                f = todo.pop()
                for inc in INC_RE.findall(texts.get(f, "")):
                    if inc[0] != '"':
                        continue
                    for base in (f.parent, d, root, root / "include", root / "src"):
                        c = (base / inc[1:-1])
                        if c.is_file() and c not in closure and c.suffix in SRC_EXT | HDR_EXT:
                            closure.add(c)
                            todo.append(c)
                            break
            ctext = "\n".join(texts.get(f, "") for f in closure)
            u = {"id": f"{key}::{m.relative_to(root).as_posix()}", "repo": r["full_name"], "key": key,
                 "dir": d.relative_to(root).as_posix() or ".", "main": m.name,
                 "sources": [f.name for f in unit_srcs], "files": len(closure),
                 "lines": sum(texts.get(f, "").count("\n") for f in closure)}
            bad = BAD_INC_RE.search(ctext)
            if bad:
                u["drop"] = "needs " + bad.group(0).split(None, 1)[-1]
            libs = []
            for rx, l in LIBS:
                if re.search(rx, ctext) and l not in libs:
                    libs.append(l)
            if re.search(r"omp\.h|#\s*pragma\s+omp", ctext):
                libs.append("-Xcompiler -fopenmp")
            u["libs"] = " ".join(libs)
            incs = []
            for base in (root / "include", root / "inc", root / "src", root / "common", root):
                if base.is_dir() and base != d:
                    incs.append(os.path.relpath(base, d).replace(os.sep, "/"))
            u["includes"] = ["."] + incs
            u["fast_math"] = bool(FAST_RE.search(build_txt))
            names = [m.stem, "main", d.name, r["full_name"].split("/")[1], "a.out"]
            for t in re.findall(r"add_executable\s*\(\s*([\w.-]+)", build_txt) + re.findall(r"-o\s+([\w.-]+)", build_txt):
                names.append(t)
            a, how = _make_args(d, names), "makefile"
            if a is None:
                a, how = _readme_args(d, names), "readme"
            if a is None and d != root:
                a, how = _readme_args(root, names), "readme-root"
            if a is None:
                a, how = "", "none"
            u["args"], u["args_from"] = a, how
            u["features"] = sorted(k for k, rx in {
                "cublas": r"cublas", "curand": r"curand", "cufft": r"cufft", "cusparse/cusolver": r"cusparse|cusolver",
                "thrust": r"thrust::|<thrust/", "cub": r"cub::|<cub/", "half/bf16": r"__half|cuda_fp16|__nv_bfloat|cuda_bf16",
                "textures": r"tex[123]D|cudaTexture|cudaArray|surf[123]D", "inline PTX": r"asm\s*\(|asm volatile",
                "wmma/mma": r"wmma|nvcuda|mma\.sync", "cooperative groups": r"cooperative_groups",
                "streams/events": r"cudaStreamCreate|cudaEventRecord", "graphs": r"cudaGraph",
                "unified memory": r"cudaMallocManaged", "warp intrinsics": r"__shfl|__ballot|__activemask|__any_sync",
                "atomics": r"atomic[A-Z]\w*\(", "templates": r"template\s*<", "constant memory": r"__constant__",
                "dynamic shared": r"extern\s+__shared__"}.items() if re.search(rx, ctext))
            rec["units"].append(u)
        if rec["units"]:
            dst = V / "repos" / key
            if dst.exists():
                shutil.rmtree(dst)
            try:
                shutil.copytree(root, dst, symlinks=True,
                                ignore=lambda dd, names: [n for n in names if n == ".git" or (
                                    pathlib.Path(dd, n).is_file() and pathlib.Path(dd, n).stat().st_size > 50_000_000)])
            except (shutil.Error, OSError) as e:
                rec["drop"], rec["units"] = f"tree copy failed: {str(e)[:120]}", []
        shutil.rmtree(tmp, ignore_errors=True)
        out.append(rec)
    VOL.commit()
    return out


@app.function(cpu=2.0, memory=4096, timeout=3600, volumes={"/vol": VOL}, max_containers=16)
def restore(items: list[tuple[str, str]]) -> dict:
    """Re-create /vol/repos/<key> for (repo, commit) pairs of a sealed list (after score, volume deleted)."""
    import shutil
    import subprocess
    import tempfile
    out = {}
    for repo, commit in items:
        key = repo.replace("/", "__")
        tmp = pathlib.Path(tempfile.mkdtemp())
        root = tmp / "r"
        cmd = (f"git init -q {root} && cd {root} && git remote add origin https://github.com/{repo}.git && "
               f"git fetch -q --depth 1 origin {commit} && git checkout -q FETCH_HEAD")
        p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1"))
        if p.returncode:
            out[repo] = "fetch failed: " + p.stderr[-200:]
            continue
        dst = V / "repos" / key
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(root, dst, symlinks=True,
                        ignore=lambda dd, names: [n for n in names if n == ".git" or (
                            pathlib.Path(dd, n).is_file() and pathlib.Path(dd, n).stat().st_size > 50_000_000)])
        shutil.rmtree(tmp, ignore_errors=True)
        out[repo] = "ok"
    VOL.commit()
    return out


def nvcc_cmd(u: dict, srcs: list[str]) -> str:
    inc = " ".join(f"-I{i}" for i in u["includes"])
    fm = " -use_fast_math" if u.get("fast_math") else ""
    return (f"nvcc -O3 -std=c++17 -w -arch=sm_{SM} --expt-relaxed-constexpr --extended-lambda{fm} {inc} "
            f"{' '.join(srcs)} -o __vet_main {u['libs']} -lpthread")


@app.function(cpu=8.0, memory=16384, timeout=3600, volumes={"/vol": VOL}, max_containers=12)
def build(units: list[dict]) -> dict:
    import shutil
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    VOL.reload()

    def one(u):
        d = V / "repos" / u["key"] / u["dir"]
        res = {"recipe": "A"}
        cmd = nvcc_cmd(u, u["sources"])
        try:
            r = subprocess.run(["bash", "-c", cmd], cwd=d, capture_output=True, timeout=600)
            rc, log = r.returncode, (r.stdout + r.stderr).decode(errors="replace")
        except subprocess.TimeoutExpired:
            rc, log = -9, "timeout"
        if rc and "undefined reference" in log:
            extra = sorted(str(f.relative_to(d)) for f in d.rglob("*") if f.is_file() and f.suffix in SRC_EXT
                           and f.name != u["main"] and not MAIN_RE.search(_read(f))
                           and not (set(x.lower() for x in f.relative_to(d).parts[:-1]) & (SKIP_DIRS | {"test", "tests"})))
            if extra:
                srcs = [u["main"]] + extra
                cmd = nvcc_cmd(u, srcs)
                try:
                    r = subprocess.run(["bash", "-c", cmd], cwd=d, capture_output=True, timeout=900)
                    rc, log = r.returncode, (r.stdout + r.stderr).decode(errors="replace")
                except subprocess.TimeoutExpired:
                    rc, log = -9, "timeout"
                res = {"recipe": "B", "sources_b": srcs}
        res.update(rc=rc, log=log[-3000:], cmd=cmd)
        if rc == 0:
            dst = V / "bin" / u["id"].replace("/", "__").replace("::", "--")
            dst.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d / "__vet_main"), dst / "main")
        return u["id"], res

    with ThreadPoolExecutor(6) as ex:
        res = dict(ex.map(one, units))
    VOL.commit()
    return res


@app.function(gpu="L4", cpu=4.0, memory=16384, timeout=7200, volumes={"/vol": VOL}, max_containers=8)
def run(units: list[dict]) -> dict:
    import shutil
    import subprocess
    import tempfile
    import time
    VOL.reload()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    out = {}
    for u in units:
        work = pathlib.Path(tempfile.mkdtemp())
        shutil.copytree(V / "repos" / u["key"], work / "r", symlinks=True)
        d = work / "r" / u["dir"]
        shutil.copy2(V / "bin" / u["id"].replace("/", "__").replace("::", "--") / "main", d / "__vet_main")
        (d / "__vet_main").chmod(0o755)
        res = []
        for _ in range(2):
            t0 = time.monotonic()
            try:
                r = subprocess.run(f"exec ./__vet_main {u['args']}", shell=True, cwd=d, capture_output=True,
                                   stdin=subprocess.DEVNULL, timeout=RUN_TIMEOUT)
                rc, txt, to = r.returncode, (r.stdout + r.stderr).decode(errors="replace"), False
            except subprocess.TimeoutExpired as e:
                rc, txt, to = -9, ((e.stdout or b"") + (e.stderr or b"")).decode(errors="replace"), True
                time.sleep(2)
            res.append({"rc": rc, "out": txt[-20000:], "wall": time.monotonic() - t0, "timed_out": to})
            if to or rc:
                break
        out[u["id"]] = res
        shutil.rmtree(work, ignore_errors=True)
    return {"gpu": gpu, "runs": out}


HERE = pathlib.Path(__file__).resolve().parent
PRIV = HERE / "_private" / f"batch{os.environ.get('ROLL_BATCH', '0')}"


@app.local_entrypoint()
def main(stage: str = "all", shards: int = 48):
    if stage == "restore":
        units = json.loads((PRIV / "list.json").read_text())
        items = sorted({(u["repo"], u["commit"]) for u in units})
        sp = [items[i::8] for i in range(8) if items[i::8]]
        res = {}
        for r in restore.map(sp):
            res.update(r)
        bad = {k: v for k, v in res.items() if v != "ok"}
        print(f"restored {len(res) - len(bad)}/{len(res)}", bad or "", flush=True)
        return
    if stage in ("analyze", "all", "analyze-missing"):
        pool = json.loads((PRIV / "pool.json").read_text())
        prev = json.loads((PRIV / "vet_analyze.json").read_text()) if stage == "analyze-missing" else []
        done = {r["repo"] for r in prev}
        pool = [r for r in pool if r["full_name"] not in done]
        sp = [pool[i::shards] for i in range(shards) if pool[i::shards]]
        res = list(prev)
        for r in analyze.map(sp, return_exceptions=True):
            if isinstance(r, Exception):
                print("analyze shard error:", r, flush=True)
                continue
            res += r
        (PRIV / "vet_analyze.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"analyzed {len(res)} repos; units {sum(len(r['units']) for r in res)}", flush=True)
    if stage in ("build", "all"):
        units = json.loads((PRIV / "vet_units.json").read_text())  # written by select.py units
        sp = [units[i::24] for i in range(24) if units[i::24]]
        res = {}
        for r in build.map(sp, return_exceptions=True):
            if isinstance(r, Exception):
                print("build shard error:", r, flush=True)
                continue
            res.update(r)
        (PRIV / "vet_build.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"built {sum(1 for x in res.values() if x['rc'] == 0)}/{len(units)}", flush=True)
    if stage in ("run", "all", "run-missing"):
        units = json.loads((PRIV / "vet_units.json").read_text())
        built = json.loads((PRIV / "vet_build.json").read_text())
        todo = [u for u in units if built.get(u["id"], {}).get("rc") == 0]
        res, hosts = {}, set()
        if stage == "run-missing":  # infrastructure failures only: shards that returned nothing
            prev = json.loads((PRIV / "vet_run.json").read_text())
            res, hosts = prev["runs"], set(prev["hosts"])
            todo = [u for u in todo if u["id"] not in res]
            print(f"re-running {len(todo)} units with no run record", flush=True)
        ns = 16  # ~50 units per L4 shard: well inside the function timeout (batch 2 lost shards at 6)
        sp = [todo[i::ns] for i in range(ns) if todo[i::ns]]
        for r in run.map(sp, return_exceptions=True):
            if isinstance(r, Exception):
                print("run shard error:", r, flush=True)
                continue
            res.update(r["runs"])
            hosts.add(r["gpu"])
        (PRIV / "vet_run.json").write_text(json.dumps({"hosts": sorted(hosts), "runs": res}, indent=1), encoding="utf-8")
        print(f"ran {len(res)}; hosts {hosts}", flush=True)
