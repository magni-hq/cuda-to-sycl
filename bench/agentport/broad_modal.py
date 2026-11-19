"""GPU scoring of the broad raw-agent baseline (PREREG Amendment 5, deviations D1-D4).

Variants, built on CPU containers and run on one L4 per program shard:
  cuda        nvcc on the HeCBench CUDA program
  cu2sycl     cu2sycl (a pinned git commit, `--translator`) on the CUDA program, then DPC++
  syclomatic  SYCLomatic c2s on the CUDA program, then DPC++ (hec.syclomatic_command)
  agent       the raw agent's port (bench/agentport/ports_broad/agent/<name>, port.json)

Per program the run order is cuda, cu2sycl, syclomatic, agent, cuda (the two CUDA runs
tell stable output lines from the rest); variants run only after a clean CUDA run.
Applied to every variant alike:
  D1  run arguments: `args`, else the recovered `args_d1`, else none
  D2  libomp-dev in the image
  D3  the same sibling directories (deps + every ../<dir>/ the CUDA sources, Makefile
      or arguments name) next to every variant; tmp/ and *.dp.{cpp,hpp} removed from
      the CUDA directory before anything reads it
  D4  wild._line_eq compares __FILE__ names by stem (scoring side, broad_score.py)

    python bench/agentport/agentport.py collect --set broad --arm agent --scratch S
    python -m modal run bench/agentport/broad_modal.py --translator 70d015a [--only a,b] [--build-only] [--skip-build]
    python bench/agentport/broad_score.py

Writes bench/agentport/_work/broad/score/{translate,builds,runs}.json.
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

GPU = "L4"
SM = "89"
DPCPP_URL = "https://github.com/intel/llvm/releases/download/v7.2.0/sycl_linux.tar.gz"
C2S_URL = "https://github.com/oneapi-src/SYCLomatic/releases/download/20260928/linux_release.tgz"
HEC_URL = "https://github.com/zjin-lcf/HeCBench.git"
RUN_TIMEOUT = int(os.environ.get("CU2SYCL_BROAD_TIMEOUT", "240"))
VARIANTS = ["cuda", "cu2sycl", "syclomatic", "agent"]

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "libzstd1", "zlib1g", "git", "libomp-dev")
    # D2 parity: DPC++ clang does not search libomp-dev's llvm-* include dir, while nvcc's gcc host
    # compiler has its own omp.h; expose libomp's header on clang's default path for the SYCL variants.
    .run_commands("f=$(find /usr/lib/llvm-* -name omp.h | head -1); test -n \"$f\" && ln -sf $f /usr/local/include/omp.h && ls -l /usr/local/include/omp.h")
    .run_commands(f"mkdir -p /opt/dpcpp && curl -fsSL {DPCPP_URL} | tar -xz -C /opt/dpcpp")
    .run_commands(f"mkdir -p /opt/syclomatic && curl -fsSL {C2S_URL} | tar -xz -C /opt/syclomatic",
                  "/opt/syclomatic/bin/c2s --version")
    .env({
        "PATH": "/opt/dpcpp/bin:/opt/syclomatic/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "CU2SYCL_C2S": "/opt/syclomatic/bin/c2s",
        "CU2SYCL_CUDA_INC": "/usr/local/cuda/include",
        "DPCT_INC": "/opt/syclomatic/include",
        "LD_LIBRARY_PATH": "/opt/dpcpp/lib:/usr/local/cuda/lib64",
        "CU2SYCL_SYCLCXX": "/opt/dpcpp/bin/clang++",
        "CU2SYCL_SM": SM,
        "SYCL_CUDA_FLAGS": "-fsycl -fsycl-targets=nvptx64-nvidia-cuda --cuda-path=/usr/local/cuda "
                           f"-Xsycl-target-backend --offload-arch=sm_{SM}",
        "ONEAPI_DEVICE_SELECTOR": "cuda:gpu",
    })
)
app = modal.App("cu2sycl-agentport-broad-score", image=image)
VOL = modal.Volume.from_name("cu2sycl-agentport-broad-score-vol", create_if_missing=True)
V = pathlib.Path("/vol")
SRC_EXT = (".cu", ".cuh", ".h", ".hpp", ".c", ".cc", ".cpp", ".cxx", ".inc")


def _untar(data: bytes, dst: pathlib.Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        t.extractall(dst, filter="data")


def _scrub(cdir: pathlib.Path) -> None:
    """D3: upstream SYCLomatic output shipped inside a CUDA directory is not input."""
    import shutil
    for p in list(cdir.rglob("*")):
        if p.is_dir() and p.name == "tmp":
            shutil.rmtree(p, ignore_errors=True)
        elif p.is_file() and (p.name.endswith(".dp.cpp") or p.name.endswith(".dp.hpp")):
            p.unlink()


@app.function(cpu=4.0, memory=8192, timeout=3600, volumes={"/vol": VOL})
def fetch(commit: str, dirs: list[str]) -> str:
    dst = V / "hec"
    if (dst / ".fetched").exists():
        return "cached"
    sh = (f"rm -rf {dst} && git clone -q --filter=blob:none --no-checkout {HEC_URL} {dst} && cd {dst} && "
          f"git sparse-checkout init --no-cone && "
          f"printf '%s\\n' {' '.join('/src/' + d + '/' for d in dirs)} > .git/info/sparse-checkout && "
          f"git checkout -q {commit} && touch {dst}/.fetched")
    r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True)
    VOL.commit()
    return (r.stdout + r.stderr)[-2000:] or "ok"


@app.function(cpu=8.0, memory=24576, timeout=3600, volumes={"/vol": VOL}, max_containers=12)
def build(tsrc_tgz: bytes, ports_tgz: bytes, progs: list[dict], cmds: list[dict]) -> dict:
    import shutil
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor

    work = pathlib.Path(tempfile.mkdtemp())
    tsrc = work / "_translator"
    _untar(tsrc_tgz, tsrc)
    src = work / "src"
    src.mkdir()
    _untar(ports_tgz, src)  # <name>-agent directories
    hec = V / "hec" / "src"
    need = {"include"}
    for b in progs:
        need |= {f"{b['name']}-cuda", *b["deps"]}
    for d in need:
        if (hec / d).exists():
            shutil.copytree(hec / d, src / d, symlinks=True)
    for b in progs:
        if (src / f"{b['name']}-cuda").exists():
            _scrub(src / f"{b['name']}-cuda")

    def translate(b):
        cdir, out = src / f"{b['name']}-cuda", src / f"{b['name']}-cu2sycl"
        env = dict(os.environ, PYTHONPATH=str(tsrc / "src"), PYTHONDONTWRITEBYTECODE="1")
        t0 = time.monotonic()
        try:
            # the CUDA build's -I directories, so headers reached through them are translated too
            inc = [x for f in b["sycl_defs"] if f.startswith("-I") for x in ("-I", str((cdir / f[2:]).resolve()))]
            r = subprocess.run([sys.executable, "-m", "cu2sycl", str(cdir), "-o", str(out), "-q", *inc],
                               env=env, capture_output=True, text=True, timeout=600)
            rc, err = r.returncode, (r.stderr or "")[-4000:]
        except subprocess.TimeoutExpired:
            rc, err = -9, "translate timeout (600 s)"
        wall = time.monotonic() - t0
        out.mkdir(parents=True, exist_ok=True)
        for p in cdir.rglob("*"):  # inputs and untouched files next to the translation
            rel = p.relative_to(cdir)
            if p.is_file() and not (out / rel).exists() and p.suffix not in (".cu", ".cuh") \
                    and p.name not in ("Makefile", "CMakeLists.txt"):
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, out / rel)
        return {"rc": rc, "stderr": err, "wall": round(wall, 2)}

    with ThreadPoolExecutor(4) as ex:
        tr = dict(zip([b["name"] for b in progs], ex.map(translate, progs)))

    def one(j):
        d = f"{j['name']}-{j['variant']}"
        if j["variant"] == "cu2sycl" and tr[j["name"]]["rc"] != 0:
            return d, None, "not translated"
        if j["variant"] == "agent" and not (src / d / "port.json").exists():
            return d, None, "no port"
        t0 = time.monotonic()
        try:
            r = subprocess.run(["bash", "-c", j["cmd"]], cwd=src, capture_output=True, timeout=900)
            rc, log = r.returncode, (r.stdout + r.stderr).decode(errors="replace")
        except subprocess.TimeoutExpired:
            rc, log = -9, "build timeout (900 s)"
        wall = time.monotonic() - t0
        dst = V / "out" / d
        if dst.exists():
            shutil.rmtree(dst)
        if rc == 0 and (src / d / "main").exists():
            dst.mkdir(parents=True)
            shutil.copy2(src / d / "main", dst / "main")
        return d, rc, log[-8000:], round(wall, 1)

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, cmds))
    # run directories: the CUDA program dir (scrubbed), the cu2sycl dir (inputs copied) and sibling dirs
    for b in progs:
        for d in [f"{b['name']}-cuda", f"{b['name']}-cu2sycl", *b["deps"]]:
            if (src / d).exists():
                dst = V / "tree" / d
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src / d, dst, symlinks=True, ignore=shutil.ignore_patterns("*.o", "main"))
        if (src / f"{b['name']}-agent").exists():
            dst = V / "tree" / f"{b['name']}-agent"
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src / f"{b['name']}-agent", dst, ignore=shutil.ignore_patterns("*.o", "main"))
    VOL.commit()
    return {"translate": tr,
            "builds": {r[0]: {"rc": r[1], "log": r[2], "wall": r[3]} for r in res if r[1] is not None}}


@app.function(gpu=GPU, cpu=4.0, memory=16384, timeout=7200, volumes={"/vol": VOL}, max_containers=8)
def run(progs: list[dict]) -> dict:
    """progs: [{name, args, deps}] run one after another on this GPU."""
    import shutil
    import tempfile
    import time

    VOL.reload()
    work = pathlib.Path(tempfile.mkdtemp())
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    out = {}
    for b in progs:
        n = b["name"]
        for d in [f"{n}-cuda", f"{n}-cu2sycl", f"{n}-agent", *b["deps"]]:
            if (V / "tree" / d).exists() and not (work / d).exists():
                shutil.copytree(V / "tree" / d, work / d, symlinks=True)
        cdir = work / f"{n}-cuda"
        for v in VARIANTS:
            binp = V / "out" / f"{n}-{v}" / "main"
            if not binp.exists():
                continue
            d = work / f"{n}-{v}"
            d.mkdir(exist_ok=True)
            if v in ("syclomatic", "agent") and cdir.exists():
                # the CUDA program's run-time files (inputs), never its sources
                for p in cdir.rglob("*"):
                    rel = p.relative_to(cdir)
                    if p.is_file() and not (d / rel).exists() and p.suffix not in SRC_EXT \
                            and p.name not in ("Makefile", "CMakeLists.txt", "main"):
                        (d / rel).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(p, d / rel)
            shutil.copy2(binp, d / "main")
            (d / "main").chmod(0o755)
        res = {}

        def run_one(v):
            d = work / f"{n}-{v}"
            if not (d / "main").exists():
                return
            t0 = time.monotonic()
            try:
                r = subprocess.run(f"exec ./main {b['args']}", shell=True, cwd=d, capture_output=True,
                                   timeout=RUN_TIMEOUT)
                rc, txt, to = r.returncode, (r.stdout + r.stderr).decode(errors="replace"), False
            except subprocess.TimeoutExpired as e:
                rc, txt, to = -9, ((e.stdout or b"") + (e.stderr or b"")).decode(errors="replace"), True
                time.sleep(3)  # let killed kernels drain
            res.setdefault(v, []).append({"rc": rc, "out": txt[-30000:], "wall": time.monotonic() - t0,
                                          "timed_out": to})

        run_one("cuda")
        c0 = res.get("cuda", [{}])[0]
        if not c0.get("timed_out") and c0.get("rc") == 0:
            for v in VARIANTS[1:]:
                run_one(v)
            run_one("cuda")
        out[n] = res
    return {"gpu": gpu, "runs": out}


# --------------------------------------------------------------------------- local side
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE  # inside a Modal container the file sits in /root
WORK = HERE / "_work" / "broad" / "score"
NV_LIB = re.compile(r"-l(cu|nv|cuda)")


def _hec_src() -> pathlib.Path:
    common = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                            capture_output=True, text=True).stdout.strip()
    main = pathlib.Path(common).parent if common else ROOT
    return pathlib.Path(os.environ.get("HECBENCH_SRC", main.parent / "hecbench-src" / "HeCBench" / "src"))


def programs() -> list[dict]:
    """Broad programs with the build data of their group (suite.json / wild corpus) and D1/D3 applied."""
    sys.path.insert(0, str(ROOT / "bench" / "hecbench"))
    sys.path.insert(0, str(ROOT / "bench" / "wild"))
    hec_src = _hec_src()
    suite = {b["name"]: b for b in json.loads((ROOT / "bench/hecbench/suite.json").read_text())["benchmarks"]}
    corpus = {b["name"]: b for b in json.loads((ROOT / "bench/wild/corpus.json").read_text())["programs"]}
    out = []
    for p in json.loads((HERE / "broad_programs.json").read_text())["programs"]:
        n = p["name"]
        if p["group"] == "tuned":
            s = suite[n]
            b = {"cuda_sources": s["cuda_sources"], "nvcc_flags": s["cuda_flags"],
                 "sycl_defs": [x for x in s["cuda_flags"] if x[:2] in ("-I", "-D")], "libs": s["ldflags"],
                 "deps": list(s["deps"])}
        else:
            c = corpus[n]
            b = {"cuda_sources": c["sources"], "nvcc_flags": c["flags"],
                 "sycl_defs": [x for x in c["flags"] if x[:2] in ("-I", "-D")], "libs": c["libs"],
                 "deps": list(c["deps"])}
        args = p["args"] if p.get("args") is not None else p.get("args_d1")
        b.update(name=n, group=p["group"], args=args or "", cuda_runs=p.get("cuda_runs", True))
        # D3: every sibling directory the CUDA program names
        refs = " ".join([b["args"], *b["cuda_sources"], *b["nvcc_flags"]])
        cdir = hec_src / f"{n}-cuda"
        for f in cdir.rglob("*") if cdir.is_dir() else []:
            if "tmp" in f.relative_to(cdir).parts:
                continue
            if f.is_file() and (f.suffix in SRC_EXT or f.name == "Makefile"):
                refs += " " + " ".join(re.findall(r"\.\./[\w.+-]+/[\w./+-]*", f.read_text(errors="replace")))
        deps = set(b["deps"]) | set(re.findall(r"\.\./([\w.+-]+)/", refs))
        b["deps"] = sorted(d for d in deps if d not in (f"{n}-cuda", ".", "..") and (hec_src / d).is_dir())
        out.append(b)
    return out


def build_commands(b: dict) -> dict[str, str]:
    import hec  # noqa: E402
    n = b["name"]
    ld = " ".join(b["libs"])
    sld = " ".join(l for l in b["libs"] if not NV_LIB.match(l))
    std = next((f for f in b["nvcc_flags"] if f.startswith("-std=")), "-std=c++17")
    nflags = " ".join(f for f in b["nvcc_flags"] if not f.startswith("-std="))
    srcs = " ".join(re.sub(r"\.cu$", ".cpp", s) if not s.startswith("../") else s for s in b["cuda_sources"])
    cmds = {
        "cuda": f"cd {n}-cuda && nvcc -O3 {std} -w -arch=sm_$CU2SYCL_SM {nflags} {' '.join(b['cuda_sources'])} "
                f"-o main {ld}",
        "cu2sycl": f"cd {n}-cu2sycl && $CU2SYCL_SYCLCXX $SYCL_CUDA_FLAGS -O3 -std=c++17 -w -Iinclude "
                   f"{' '.join(b['sycl_defs'])} {srcs} -o main {sld}",
        "syclomatic": hec.syclomatic_command({"name": n, "cuda_flags": b["sycl_defs"],
                                              "cuda_sources": b["cuda_sources"]}, "$SYCL_CUDA_FLAGS", sld),
    }
    pj = HERE / "ports_broad" / "agent" / n / "port.json"
    if pj.exists():
        port = json.loads(pj.read_text())
        cmds["agent"] = (f"cd {n}-agent && $CU2SYCL_SYCLCXX $SYCL_CUDA_FLAGS -O3 -std=c++17 -w "
                         f"{' '.join(port.get('flags', []))} {' '.join(port['sources'])} -o main {sld}")
    return cmds


def _translator_tgz(commit: str) -> bytes:
    """`src/` of the translator at a pinned commit, straight from git (no checkout needed)."""
    r = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar.gz", commit, "src"],
                       capture_output=True, check=True)
    return r.stdout


def _ports_tgz(names: list[str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for n in names:
            d = HERE / "ports_broad" / "agent" / n
            if (d / "port.json").exists():
                t.add(d, arcname=f"{n}-agent", filter=lambda ti: None if ti.name.endswith(("/main", ".o")) else ti)
    return buf.getvalue()


@app.local_entrypoint()
def main(translator: str = "70d015a", only: str = "", build_only: bool = False, skip_build: bool = False,
         shards: int = 12, run_shards: int = 8):
    progs = programs()
    if only:
        keep = set(only.split(","))
        progs = [b for b in progs if b["name"] in keep]
    WORK.mkdir(parents=True, exist_ok=True)
    tpath, bpath, rpath = WORK / "translate.json", WORK / "builds.json", WORK / "runs.json"
    trans = json.loads(tpath.read_text()) if tpath.exists() else {}
    builds = json.loads(bpath.read_text()) if bpath.exists() else {}
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", translator], capture_output=True,
                            text=True, check=True).stdout.strip()
    meta = {"translator_commit": commit, "hecbench_commit": json.loads(
        (ROOT / "bench/hecbench/suite.json").read_text())["hecbench_commit"], "gpu": GPU,
        "run_timeout_s": RUN_TIMEOUT}
    if not skip_build:
        dirs = sorted({"include"} | {f"{b['name']}-cuda" for b in programs()} | {d for b in programs() for d in b["deps"]})
        print("fetch:", fetch.remote(meta["hecbench_commit"], dirs)[-300:], flush=True)
        ttgz = _translator_tgz(commit)
        sp = [progs[i::shards] for i in range(shards) if progs[i::shards]]
        cmds = [[{"name": b["name"], "variant": v, "cmd": c} for b in s for v, c in build_commands(b).items()]
                for s in sp]
        ptgz = [_ports_tgz([b["name"] for b in s]) for s in sp]
        print(f"{len(progs)} programs in {len(sp)} build shards; translator {commit[:7]} "
              f"({len(ttgz) / 1e3:.0f} kB)", flush=True)
        for r in build.map([ttgz] * len(sp), ptgz, sp, cmds, return_exceptions=True):
            if isinstance(r, Exception):
                print(f"build shard error: {r}", flush=True)
                continue
            trans.update(r["translate"])
            builds.update(r["builds"])
        tpath.write_text(json.dumps(trans, indent=1), encoding="utf-8")
        bpath.write_text(json.dumps(builds, indent=1), encoding="utf-8")
        for v in VARIANTS:
            ok = sum(1 for b in progs if builds.get(f"{b['name']}-{v}", {}).get("rc") == 0)
            print(f"{v}: {ok}/{len(progs)} built", flush=True)
    (WORK / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if build_only:
        return
    todo = [b for b in progs if builds.get(f"{b['name']}-cuda", {}).get("rc") == 0]
    print(f"running {len(todo)} programs on {GPU} in {run_shards} shards", flush=True)
    sp = [todo[i::run_shards] for i in range(run_shards) if todo[i::run_shards]]
    runs = json.loads(rpath.read_text()) if rpath.exists() else {}
    hosts = set()
    for r in run.map([[{"name": b["name"], "args": b["args"], "deps": b["deps"]} for b in s] for s in sp],
                     return_exceptions=True):
        if isinstance(r, Exception):
            print(f"run shard error: {r}", flush=True)
            continue
        runs.update(r["runs"])
        hosts.add(r["gpu"])
    rpath.write_text(json.dumps(runs, indent=1), encoding="utf-8")
    meta["hosts"] = sorted(hosts)
    (WORK / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("hosts:", "; ".join(sorted(hosts)), flush=True)
