"""Step 3 of the fresh held-out wild set (PREREG.md): score once on one L4 per shard.

Variants, built on CPU containers, run in the same L4 container in the order
cuda, cu2sycl, syclomatic, cuda (the two CUDA runs tell stable lines from the rest):

  cuda        nvcc, the exact command the vetting step used (vet_modal.nvcc_cmd)
  cu2sycl     cu2sycl at the pinned commit on the program's directory, with the CUDA
              build's include directories (-I) and --use-fast-math when the CUDA build
              uses fast math (D5), then DPC++ -O3 (wild.build_commands' flags)
  syclomatic  SYCLomatic c2s on the same sources (--in-root = the repo), then DPC++
              (hec.syclomatic_command's flags)

Scoring = the current wild rules (test/corpus-sweep 4e93c99: wild.output_match with
D4/D6/D7/D8, D5 builds), see score.py.

    python -m modal run bench/rolling/score_modal.py [--build-only] [--skip-build]
Reads _private/list.json; writes _private/score/{builds,runs,meta}.json.
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile

import modal

GPU, SM = "L4", "89"
DPCPP_URL = "https://github.com/intel/llvm/releases/download/v7.2.0/sycl_linux.tar.gz"
C2S_URL = "https://github.com/oneapi-src/SYCLomatic/releases/download/20260928/linux_release.tgz"
RUN_TIMEOUT = 240
VARIANTS = ["cuda", "cu2sycl", "syclomatic"]
BIN = "__h2_main"

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "libzstd1", "zlib1g", "git", "libomp-dev")
    .run_commands("f=$(find /usr/lib/llvm-* -name omp.h | head -1); test -n \"$f\" && ln -sf $f /usr/local/include/omp.h")
    .run_commands(f"mkdir -p /opt/dpcpp && curl -fsSL {DPCPP_URL} | tar -xz -C /opt/dpcpp")
    .run_commands(f"mkdir -p /opt/syclomatic && curl -fsSL {C2S_URL} | tar -xz -C /opt/syclomatic")
    .env({
        "PATH": "/opt/dpcpp/bin:/opt/syclomatic/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "CU2SYCL_C2S": "/opt/syclomatic/bin/c2s", "CU2SYCL_CUDA_INC": "/usr/local/cuda/include",
        "DPCT_INC": "/opt/syclomatic/include", "LD_LIBRARY_PATH": "/opt/dpcpp/lib:/usr/local/cuda/lib64",
        "CU2SYCL_SYCLCXX": "/opt/dpcpp/bin/clang++", "CU2SYCL_SM": SM,
        "SYCL_CUDA_FLAGS": "-fsycl -fsycl-targets=nvptx64-nvidia-cuda --cuda-path=/usr/local/cuda "
                           f"-Xsycl-target-backend --offload-arch=sm_{SM}",
        "ONEAPI_DEVICE_SELECTOR": "cuda:gpu"})
)
app = modal.App("cu2sycl-roll-score", image=image)
VET_VOL = modal.Volume.from_name("cu2sycl-roll-vet-vol")  # repo trees at the vetted commits
VOL = modal.Volume.from_name("cu2sycl-roll-score-vol", create_if_missing=True)
V, VV = pathlib.Path("/vol"), pathlib.Path("/vet")
SRC_EXT = (".cu", ".cuh", ".h", ".hpp", ".c", ".cc", ".cpp", ".cxx", ".inc", ".inl", ".hh")


def _untar(data: bytes, dst: pathlib.Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        t.extractall(dst, filter="data")


def commands(u: dict) -> dict[str, str]:
    """Build commands, run from <name>-<variant>/<dir> (cuda, cu2sycl) or <name>-cuda/<dir> (c2s)."""
    inc = " ".join(f"-I{i}" for i in u["includes"])
    srcs = u["sources"]
    fm = u.get("fast_math")
    cuda = (f"nvcc -O3 -std=c++17 -w -arch=sm_{SM} --expt-relaxed-constexpr --extended-lambda"
            f"{' -use_fast_math' if fm else ''} {inc} {' '.join(srcs)} -o {BIN} {u['libs']} -lpthread")
    sl = " ".join(l for l in u["libs"].replace("-Xcompiler -fopenmp", "-fopenmp").split()
                  if not re.match(r"-l(cu|nv|cuda)", l))
    sfm = " -Xarch_device -ffast-math" if fm else ""
    c_srcs = " ".join(re.sub(r"\.cu$", ".cpp", s) for s in srcs)
    cu2sycl = (f"$CU2SYCL_SYCLCXX $SYCL_CUDA_FLAGS -O3 -std=c++17 -w -Iinclude {inc}{sfm} {c_srcs} -o {BIN} "
               f"{sl} -lpthread")
    defs = " ".join(f"--extra-arg=-I{i}" for i in u["includes"])
    d_srcs = " ".join(re.sub(r"\.cu$", ".dp.cpp", s) for s in srcs)
    rel_root = os.path.relpath(".", u["dir"]) if u["dir"] != "." else "."
    o = f"/tmp/c2s_out/{u['name']}"
    sy = (f"W=$PWD; rm -rf {o}; mkdir -p {o}; "
          f"$CU2SYCL_C2S --cuda-include-path=$CU2SYCL_CUDA_INC --in-root={rel_root} --out-root={o} "
          f"--extra-arg=-std=c++17 {defs} {' '.join(srcs)} > $W/c2s.log 2>&1; crc=$?; tail -c 3000 $W/c2s.log; "
          f"if [ $crc -eq 0 ] && [ -d {o}/{u['dir']} ]; then cd {o}/{u['dir']} && "
          f"$CU2SYCL_SYCLCXX $SYCL_CUDA_FLAGS -O3 -std=c++17 -w -I$DPCT_INC {inc}{sfm} {d_srcs} -o $W/{BIN}.sy {sl} "
          f"-lpthread; brc=$?; else echo 'c2s migration failed' >&2; brc=1; fi; exit $brc")
    return {"cuda": cuda, "cu2sycl": cu2sycl, "syclomatic": sy}


def closure(ud: pathlib.Path, u: dict) -> list[str]:
    """cu2sycl inputs: the program's sources plus the headers inside its directory that they include
    (transitively, quoted includes, resolved against the including file and the -I directories).
    Headers outside the directory are found by cu2sycl itself. A GitHub directory often holds several
    unrelated programs, so the directory itself is not passed (wild.py passes HeCBench's program dir)."""
    inc_dirs = [(ud / i).resolve() for i in u["includes"]]
    files = [(ud / s).resolve() for s in u["sources"]]
    seen, todo = set(files), list(files)
    while todo:
        f = todo.pop()
        try:
            text = f.read_text(errors="replace")
        except OSError:
            continue
        for m in re.finditer(r'^[ 	]*#[ 	]*include[ 	]*"([^"]+)"', text, re.M):
            for base in [f.parent, *inc_dirs]:
                c = (base / m.group(1)).resolve()
                if c.is_file():
                    if c not in seen and c.is_relative_to(ud.resolve()):
                        seen.add(c)
                        files.append(c)
                        todo.append(c)
                    break
    return [str(f) for f in files]


@app.function(cpu=8.0, memory=24576, timeout=3600, volumes={"/vol": VOL, "/vet": VET_VOL}, max_containers=12)
def build(tsrc_tgz: bytes, units: list[dict]) -> dict:
    import shutil
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor
    work = pathlib.Path(tempfile.mkdtemp())
    tsrc = work / "_translator"
    _untar(tsrc_tgz, tsrc)

    def one(u):
        n = u["name"]
        cdir = work / f"{n}-cuda"
        shutil.copytree(VV / "repos" / u["key"], cdir, symlinks=True)
        res = {}
        cmds = commands(u)
        # cuda
        ud = cdir / u["dir"]
        r = subprocess.run(["bash", "-c", cmds["cuda"]], cwd=ud, capture_output=True, timeout=900)
        res["cuda"] = {"rc": r.returncode, "log": (r.stdout + r.stderr).decode(errors="replace")[-6000:]}
        if r.returncode == 0:
            (V / "bin" / n).mkdir(parents=True, exist_ok=True)
            shutil.move(str(ud / BIN), V / "bin" / n / "cuda")
        # cu2sycl
        out = work / f"{n}-cu2sycl"
        env = dict(os.environ, PYTHONPATH=str(tsrc / "src"), PYTHONDONTWRITEBYTECODE="1")
        inc = [x for i in u["includes"] if i != "." for x in ("-I", str((ud / i).resolve()))]
        fm = ["--use-fast-math"] if u.get("fast_math") else []
        t0 = time.monotonic()
        try:
            t = subprocess.run([sys.executable, "-m", "cu2sycl", *closure(ud, u), "-o", str(out / u["dir"]),
                                "--report", str(work / f"{n}.report.json"), *inc, *fm],
                               env=env, capture_output=True, text=True, timeout=900)
            trc, terr = t.returncode, (t.stderr or "")[-6000:]
        except subprocess.TimeoutExpired:
            trc, terr = -9, "translate timeout (900 s)"
        res["translate"] = {"rc": trc, "log": terr, "wall": round(time.monotonic() - t0, 1)}
        for p in cdir.rglob("*"):  # inputs and untouched files next to the translation (as in wild.py)
            rel = p.relative_to(cdir)
            if p.is_file() and not (out / rel).exists() and p.suffix not in (".cu", ".cuh") \
                    and p.name not in ("Makefile", "CMakeLists.txt") and ".git" not in rel.parts:
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, out / rel)
        if trc == 0:
            r = subprocess.run(["bash", "-c", cmds["cu2sycl"]], cwd=out / u["dir"], capture_output=True, timeout=900)
            res["cu2sycl"] = {"rc": r.returncode, "log": (r.stdout + r.stderr).decode(errors="replace")[-6000:]}
            if r.returncode == 0:
                (V / "bin" / n).mkdir(parents=True, exist_ok=True)
                shutil.move(str(out / u["dir"] / BIN), V / "bin" / n / "cu2sycl")
        # syclomatic
        r = subprocess.run(["bash", "-c", cmds["syclomatic"]], cwd=ud, capture_output=True, timeout=1800)
        res["syclomatic"] = {"rc": r.returncode, "log": (r.stdout + r.stderr).decode(errors="replace")[-6000:]}
        if r.returncode == 0 and (ud / f"{BIN}.sy").exists():
            (V / "bin" / n).mkdir(parents=True, exist_ok=True)
            shutil.move(str(ud / f"{BIN}.sy"), V / "bin" / n / "syclomatic")
        # run tree of the translation (cuda and syclomatic run in a copy of the repo tree)
        dst = V / "tree" / f"{n}-cu2sycl"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(out, dst, symlinks=True, ignore=shutil.ignore_patterns("*.o"))
        shutil.rmtree(cdir, ignore_errors=True)
        shutil.rmtree(out, ignore_errors=True)
        return n, res

    with ThreadPoolExecutor(4) as ex:
        res = dict(ex.map(one, units))
    VOL.commit()
    return res


@app.function(gpu=GPU, cpu=4.0, memory=16384, timeout=7200, volumes={"/vol": VOL, "/vet": VET_VOL},
              max_containers=6)
def run(units: list[dict]) -> dict:
    import shutil
    import tempfile
    import time
    VOL.reload()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    out = {}
    for u in units:
        n = u["name"]
        work = pathlib.Path(tempfile.mkdtemp())
        dirs = {}
        for v in VARIANTS:
            b = V / "bin" / n / v
            if not b.exists():
                continue
            root = work / v
            if v == "cu2sycl":
                shutil.copytree(V / "tree" / f"{n}-cu2sycl", root, symlinks=True)
            else:
                shutil.copytree(VV / "repos" / u["key"], root, symlinks=True)
            d = root / u["dir"]
            shutil.copy2(b, d / BIN)
            (d / BIN).chmod(0o755)
            dirs[v] = d
        res = {}

        def run_one(v):
            if v not in dirs:
                return
            t0 = time.monotonic()
            try:
                r = subprocess.run(f"exec ./{BIN} {u['args']}", shell=True, cwd=dirs[v], capture_output=True,
                                   stdin=subprocess.DEVNULL, timeout=RUN_TIMEOUT)
                rc, txt, to = r.returncode, (r.stdout + r.stderr).decode(errors="replace"), False
            except subprocess.TimeoutExpired as e:
                rc, txt, to = -9, ((e.stdout or b"") + (e.stderr or b"")).decode(errors="replace"), True
                time.sleep(3)
            res.setdefault(v, []).append({"rc": rc, "out": txt[-30000:], "wall": time.monotonic() - t0,
                                          "timed_out": to})

        run_one("cuda")
        c0 = res.get("cuda", [{}])[0]
        if not c0.get("timed_out") and c0.get("rc") == 0:
            for v in VARIANTS[1:]:
                run_one(v)
            run_one("cuda")
        out[n] = res
        shutil.rmtree(work, ignore_errors=True)
    return {"gpu": gpu, "runs": out}


HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
PRIV = HERE / "_private" / f"batch{os.environ.get('ROLL_BATCH', '0')}"
OUT = PRIV / f"score-{os.environ.get('ROLL_PHASE', 'before')}"
TRANSLATOR = os.environ.get("ROLL_TRANSLATOR", "")  # the commit pinned in batch<N>/PREREG.md


@app.local_entrypoint()
def main(build_only: bool = False, skip_build: bool = False, shards: int = 12, run_shards: int = 6):
    assert TRANSLATOR, "set ROLL_TRANSLATOR to the commit pinned in the batch PREREG"
    units = json.loads((PRIV / "list.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    bpath, rpath = OUT / "builds.json", OUT / "runs.json"
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", TRANSLATOR], capture_output=True, text=True,
                            check=True).stdout.strip()
    meta = {"translator": commit, "gpu": GPU, "run_timeout_s": RUN_TIMEOUT, "programs": len(units)}
    builds = json.loads(bpath.read_text()) if bpath.exists() else {}
    if not skip_build:
        ttgz = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar.gz", commit, "src"],
                              capture_output=True, check=True).stdout
        sp = [units[i::shards] for i in range(shards) if units[i::shards]]
        for r in build.map([ttgz] * len(sp), sp, return_exceptions=True):
            if isinstance(r, Exception):
                print("build shard error:", r, flush=True)
                continue
            builds.update(r)
        bpath.write_text(json.dumps(builds, indent=1), encoding="utf-8")
        for v in ["translate", *VARIANTS]:
            print(v, sum(1 for u in units if builds.get(u["name"], {}).get(v, {}).get("rc") == 0), "/", len(units),
                  flush=True)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if build_only:
        return
    todo = [u for u in units if builds.get(u["name"], {}).get("cuda", {}).get("rc") == 0]
    sp = [todo[i::run_shards] for i in range(run_shards) if todo[i::run_shards]]
    runs, hosts = {}, set()
    for r in run.map(sp, return_exceptions=True):
        if isinstance(r, Exception):
            print("run shard error:", r, flush=True)
            continue
        runs.update(r["runs"])
        hosts.add(r["gpu"])
    rpath.write_text(json.dumps(runs, indent=1), encoding="utf-8")
    meta["hosts"] = sorted(hosts)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("hosts:", hosts, "runs:", len(runs), flush=True)
