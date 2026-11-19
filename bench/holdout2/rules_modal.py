"""Scoring-rule effect table (holdout audit, Task 2): re-run only the Phase C programs
whose outcome depends on a build- or run-side harness rule, with that rule off (or on).

Phase C (bench/results/agentport_broad.md) was scored at test/corpus-sweep 032a1ca with
cu2sycl 70d015a under D1-D4; D5 (fast math), D6/D7 (timing lines) and D8 (signed zero)
came later. Pure scoring rules (D4, D6, D7, D8) are re-scored from the cached Phase C
outputs (rules_score.py). Build/run rules need new runs:

  D1 off   the 63 programs whose arguments came from runargs.py run with no arguments
  D5 on    the 23 programs whose CUDA Makefile builds with -use_fast_math: every variant
           gets fast math (nvcc -use_fast_math, cu2sycl --use-fast-math, DPC++
           -Xarch_device -ffast-math for cu2sycl, SYCLomatic and agent builds)
  D3 off   hybridsort without the tmp/ and *.dp.* scrub
  D2 off   the 58 programs that use OpenMP built in an image without libomp-dev (build only)

Each changed configuration runs in the same L4 container as a fresh control run of the
Phase C configuration, so run-to-run noise is visible. Everything else is the Phase C
harness (broad_modal.py at 4e93c99: image, c2s command, build commands, run order
cuda, cu2sycl, syclomatic, agent, cuda; 240 s limit).

    python -m modal run bench/holdout2/rules_modal.py [--build-only] [--skip-build]
Writes _work/rules/{builds,runs,meta}.json.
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
HEC_URL = "https://github.com/zjin-lcf/HeCBench.git"
RUN_TIMEOUT = 240
VARIANTS = ["cuda", "cu2sycl", "syclomatic", "agent"]
ENV = {
    "PATH": "/opt/dpcpp/bin:/opt/syclomatic/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "CU2SYCL_C2S": "/opt/syclomatic/bin/c2s", "CU2SYCL_CUDA_INC": "/usr/local/cuda/include",
    "DPCT_INC": "/opt/syclomatic/include", "LD_LIBRARY_PATH": "/opt/dpcpp/lib:/usr/local/cuda/lib64",
    "CU2SYCL_SYCLCXX": "/opt/dpcpp/bin/clang++", "CU2SYCL_SM": SM,
    "SYCL_CUDA_FLAGS": "-fsycl -fsycl-targets=nvptx64-nvidia-cuda --cuda-path=/usr/local/cuda "
                       f"-Xsycl-target-backend --offload-arch=sm_{SM}",
    "ONEAPI_DEVICE_SELECTOR": "cuda:gpu"}


def _image(libomp: bool):
    im = modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12")
    if libomp:  # Phase C image (D2)
        im = (im.apt_install("curl", "ca-certificates", "build-essential", "libzstd1", "zlib1g", "git", "libomp-dev")
              .run_commands("f=$(find /usr/lib/llvm-* -name omp.h | head -1); test -n \"$f\" && ln -sf $f /usr/local/include/omp.h"))
    else:  # before D2
        im = im.apt_install("curl", "ca-certificates", "build-essential", "libzstd1", "zlib1g", "git")
    return (im.run_commands(f"mkdir -p /opt/dpcpp && curl -fsSL {DPCPP_URL} | tar -xz -C /opt/dpcpp")
            .run_commands(f"mkdir -p /opt/syclomatic && curl -fsSL {C2S_URL} | tar -xz -C /opt/syclomatic")
            .env(ENV))


image, image_noomp = _image(True), _image(False)
app = modal.App("cu2sycl-audit-rules", image=image)
VOL = modal.Volume.from_name("cu2sycl-audit-rules-vol", create_if_missing=True)
V = pathlib.Path("/vol")
SRC_EXT = (".cu", ".cuh", ".h", ".hpp", ".c", ".cc", ".cpp", ".cxx", ".inc")


def _untar(data: bytes, dst: pathlib.Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        t.extractall(dst, filter="data")


def _scrub(cdir: pathlib.Path) -> None:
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


def _build(cfg: str, tsrc_tgz: bytes, ports_tgz: bytes, progs: list[dict], cmds: list[dict]) -> dict:
    """One build configuration (cfg: base | fm | noscrub | noomp) of a shard of programs.
    Binaries go to /vol/<cfg>/out/<name>-<variant>/main, run trees to /vol/<cfg>/tree/."""
    import shutil
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor
    work = pathlib.Path(tempfile.mkdtemp())
    tsrc = work / "_translator"
    _untar(tsrc_tgz, tsrc)
    src = work / "src"
    src.mkdir()
    _untar(ports_tgz, src)
    hec = V / "hec" / "src"
    need = {"include"}
    for b in progs:
        need |= {f"{b['name']}-cuda", *b["deps"]}
    for d in need:
        if (hec / d).exists():
            shutil.copytree(hec / d, src / d, symlinks=True)
    if cfg != "noscrub":
        for b in progs:
            if (src / f"{b['name']}-cuda").exists():
                _scrub(src / f"{b['name']}-cuda")

    def translate(b):
        cdir, out = src / f"{b['name']}-cuda", src / f"{b['name']}-cu2sycl"
        env = dict(os.environ, PYTHONPATH=str(tsrc / "src"), PYTHONDONTWRITEBYTECODE="1")
        inc = [x for f in b["sycl_defs"] if f.startswith("-I") for x in ("-I", str((cdir / f[2:]).resolve()))]
        fm = ["--use-fast-math"] if cfg == "fm" else []
        try:
            r = subprocess.run([sys.executable, "-m", "cu2sycl", str(cdir), "-o", str(out), "-q", *inc, *fm],
                               env=env, capture_output=True, text=True, timeout=600)
            rc, err = r.returncode, (r.stderr or "")[-4000:]
        except subprocess.TimeoutExpired:
            rc, err = -9, "translate timeout (600 s)"
        out.mkdir(parents=True, exist_ok=True)
        for p in cdir.rglob("*"):
            rel = p.relative_to(cdir)
            if p.is_file() and not (out / rel).exists() and p.suffix not in (".cu", ".cuh") \
                    and p.name not in ("Makefile", "CMakeLists.txt"):
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, out / rel)
        return {"rc": rc, "stderr": err}

    with ThreadPoolExecutor(4) as ex:
        tr = dict(zip([b["name"] for b in progs], ex.map(translate, progs)))

    def one(j):
        d = f"{j['name']}-{j['variant']}"
        if j["variant"] == "cu2sycl" and tr[j["name"]]["rc"] != 0:
            return d, None, "not translated", 0
        if j["variant"] == "agent" and not (src / d / "port.json").exists():
            return d, None, "no port", 0
        t0 = time.monotonic()
        try:
            r = subprocess.run(["bash", "-c", j["cmd"]], cwd=src, capture_output=True, timeout=900)
            rc, log = r.returncode, (r.stdout + r.stderr).decode(errors="replace")
        except subprocess.TimeoutExpired:
            rc, log = -9, "build timeout (900 s)"
        dst = V / cfg / "out" / d
        if dst.exists():
            shutil.rmtree(dst)
        if rc == 0 and (src / d / "main").exists():
            dst.mkdir(parents=True)
            shutil.copy2(src / d / "main", dst / "main")
        return d, rc, log[-8000:], round(time.monotonic() - t0, 1)

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, cmds))
    if cfg != "noomp":
        for b in progs:
            for d in [f"{b['name']}-cuda", f"{b['name']}-cu2sycl", f"{b['name']}-agent", *b["deps"]]:
                if (src / d).exists():
                    dst = V / cfg / "tree" / d
                    if dst.exists():
                        shutil.rmtree(dst)
                    shutil.copytree(src / d, dst, symlinks=True, ignore=shutil.ignore_patterns("*.o", "main"))
    VOL.commit()
    return {"cfg": cfg, "translate": tr,
            "builds": {f"{cfg}:{r[0]}": {"rc": r[1], "log": r[2], "wall": r[3]} for r in res if r[1] is not None}}


@app.function(cpu=8.0, memory=24576, timeout=3600, volumes={"/vol": VOL}, max_containers=12)
def build(cfg, tsrc_tgz, ports_tgz, progs, cmds):
    return _build(cfg, tsrc_tgz, ports_tgz, progs, cmds)


@app.function(image=image_noomp, cpu=8.0, memory=24576, timeout=3600, volumes={"/vol": VOL}, max_containers=12)
def build_noomp(cfg, tsrc_tgz, ports_tgz, progs, cmds):
    return _build(cfg, tsrc_tgz, ports_tgz, progs, cmds)


@app.function(gpu=GPU, cpu=4.0, memory=16384, timeout=7200, volumes={"/vol": VOL}, max_containers=6)
def run(insts: list[dict]) -> dict:
    """insts: [{key, name, cfg, args, deps}] -- each instance runs cuda, cu2sycl, syclomatic, agent, cuda
    from the binaries of build configuration `cfg`; all instances of a program share the container."""
    import shutil
    import tempfile
    import time
    VOL.reload()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    out = {}
    for b in insts:
        n, cfg = b["name"], b["cfg"]
        work = pathlib.Path(tempfile.mkdtemp())
        for d in [f"{n}-cuda", f"{n}-cu2sycl", f"{n}-agent", *b["deps"]]:
            if (V / cfg / "tree" / d).exists() and not (work / d).exists():
                shutil.copytree(V / cfg / "tree" / d, work / d, symlinks=True)
        cdir = work / f"{n}-cuda"
        for v in VARIANTS:
            binp = V / cfg / "out" / f"{n}-{v}" / "main"
            if not binp.exists():
                continue
            d = work / f"{n}-{v}"
            d.mkdir(exist_ok=True)
            if v in ("syclomatic", "agent") and cdir.exists():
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
                time.sleep(3)
            res.setdefault(v, []).append({"rc": rc, "out": txt[-30000:], "wall": time.monotonic() - t0,
                                          "timed_out": to})

        run_one("cuda")
        c0 = res.get("cuda", [{}])[0]
        if not c0.get("timed_out") and c0.get("rc") == 0:
            for v in VARIANTS[1:]:
                run_one(v)
            run_one("cuda")
        out[b["key"]] = res
        shutil.rmtree(work, ignore_errors=True)
    return {"gpu": gpu, "runs": out}


# --------------------------------------------------------------------------- local side
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
HARNESS = HERE / "_work" / "harness"
WORK = HERE / "_work" / "rules"
HARNESS_REF, PHASEC_TRANSLATOR = "4e93c99", "70d015a"


def _git_show(path: str, dst: pathlib.Path) -> None:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(subprocess.run(["git", "-C", str(ROOT), "show", f"{HARNESS_REF}:{path}"],
                                       capture_output=True, check=True).stdout)


def plan():
    """Programs (Phase C build data, D1/D3 applied as in broad_modal) and the instances to run."""
    for f in ("bench/wild/wild.py", "bench/wild/runargs.py", "bench/wild/corpus.json", "bench/hecbench/hec.py",
              "bench/hecbench/suite.json", "bench/agentport/broad_modal.py", "bench/agentport/broad_programs.json"):
        _git_show(f, HARNESS / f)
    sys.path[:0] = [str(HARNESS / "bench" / "agentport"), str(HARNESS / "bench" / "hecbench"),
                    str(HARNESS / "bench" / "wild")]
    os.environ.setdefault("HECBENCH_SRC", str(ROOT.parents[2] / "hecbench-src" / "HeCBench" / "src")
                          if (ROOT.parents[2] / "hecbench-src").exists() else
                          str(pathlib.Path.home() / "Documents/Projects/hecbench-src/HeCBench/src"))
    import broad_modal  # noqa: E402  (Phase C program list; defines another Modal app object, never run)
    import hec  # noqa: E402
    import wild  # noqa: E402
    progs = {b["name"]: b for b in broad_modal.programs()}
    bp = {p["name"]: p for p in json.loads((HARNESS / "bench/agentport/broad_programs.json").read_text())["programs"]}
    src = pathlib.Path(os.environ["HECBENCH_SRC"])
    d1 = sorted(n for n, p in bp.items() if p.get("args") is None and p.get("args_d1") is not None)
    d5 = sorted(n for n in progs if (src / f"{n}-cuda/Makefile").exists()
                and wild.mk_fast_math(hec._mk_text(src / f"{n}-cuda/Makefile")))
    omp = sorted(n for n in progs if any(
        re.search(r"omp\.h|#\s*pragma\s+omp|fopenmp", p.read_text(errors="replace"))
        for p in (src / f"{n}-cuda").rglob("*") if p.is_file() and (p.suffix in SRC_EXT or p.name == "Makefile")))
    d3 = ["hybridsort"]
    for n in sorted(set(d1) | set(d5) | set(omp) | set(d3)):  # agent port.json for build_commands
        _git_show(f"bench/agentport/ports_broad/agent/{n}/port.json",
                  HARNESS / f"bench/agentport/ports_broad/agent/{n}/port.json")
    insts = []
    for n in sorted(set(d1) | set(d5) | set(d3)):
        b = progs[n]
        a_on, a_off = b["args"], ""
        combos = [("base", a_on, "phaseC")]
        if n in d1:
            combos.append(("base", a_off, "d1off"))
        if n in d5:
            combos.append(("fm", a_on, "d5on"))
            if n in d1:
                combos.append(("fm", a_off, "d1off+d5on"))
        if n in d3:
            combos.append(("noscrub", a_on, "d3off"))
        for cfg, args, tag in combos:
            insts.append({"key": f"{n}@{tag}", "name": n, "cfg": cfg, "args": args, "deps": b["deps"]})
    return progs, {"d1": d1, "d5": d5, "omp": omp, "d3": d3}, insts, broad_modal


def _cmds(broad_modal, b: dict, cfg: str) -> dict[str, str]:
    c = broad_modal.build_commands(b)
    if cfg == "fm":  # D5 as wild.build_commands spells it, applied to every variant
        c["cuda"] = c["cuda"].replace(" -o main ", " -use_fast_math -o main ", 1)
        for v in ("cu2sycl", "agent"):
            if v in c:
                c[v] = c[v].replace("$SYCL_CUDA_FLAGS", "$SYCL_CUDA_FLAGS -Xarch_device -ffast-math", 1)
        c["syclomatic"] = c["syclomatic"].replace("$CU2SYCL_SYCLCXX $SYCL_CUDA_FLAGS",
                                                  "$CU2SYCL_SYCLCXX $SYCL_CUDA_FLAGS -Xarch_device -ffast-math", 1)
    return c


def _tgz_from_git(ref: str, paths: list[str], rename) -> bytes:
    raw = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", ref, *paths], capture_output=True,
                         check=True).stdout
    buf = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(raw)) as src, tarfile.open(fileobj=buf, mode="w:gz") as dst:
        for m in src.getmembers():
            name = rename(m.name)
            if name is None:
                continue
            m.name = name
            dst.addfile(m, src.extractfile(m) if m.isfile() else None)
    return buf.getvalue()


@app.local_entrypoint()
def main(build_only: bool = False, skip_build: bool = False, shards: int = 8):
    progs, sets, insts, broad_modal = plan()
    WORK.mkdir(parents=True, exist_ok=True)
    print({k: len(v) for k, v in sets.items()}, f"instances {len(insts)}", flush=True)
    bpath, rpath = WORK / "builds.json", WORK / "runs.json"
    builds = json.loads(bpath.read_text()) if bpath.exists() else {}
    meta = {"harness": HARNESS_REF, "translator": PHASEC_TRANSLATOR, "sets": sets, "instances": insts}
    if not skip_build:
        hec_commit = json.loads((HARNESS / "bench/hecbench/suite.json").read_text())["hecbench_commit"]
        dirs = sorted({"include"} | {f"{b['name']}-cuda" for b in progs.values()} | {d for b in progs.values() for d in b["deps"]})
        print("fetch:", fetch.remote(hec_commit, dirs)[-300:], flush=True)
        ttgz = _tgz_from_git(PHASEC_TRANSLATOR, ["src"], lambda n: n)
        cfgs = {"base": sorted({i["name"] for i in insts if i["cfg"] == "base"}),
                "fm": sorted({i["name"] for i in insts if i["cfg"] == "fm"}),
                "noscrub": sorted({i["name"] for i in insts if i["cfg"] == "noscrub"}),
                "noomp": sets["omp"]}
        calls = []
        for cfg, names in cfgs.items():
            sp = [names[i::shards] for i in range(shards) if names[i::shards]]
            for s in sp:
                ps = [progs[n] for n in s]
                pt = _tgz_from_git(HARNESS_REF, [f"bench/agentport/ports_broad/agent/{n}" for n in s],
                                   lambda m: re.sub(r"^bench/agentport/ports_broad/agent/([^/]+)", r"\1-agent", m)
                                   if not m.endswith(("/main", ".o")) else None)
                cmds = [{"name": b["name"], "variant": v, "cmd": c} for b in ps for v, c in _cmds(broad_modal, b, cfg).items()]
                calls.append((cfg, ttgz, pt, ps, cmds))
        futs = [(build_noomp if c[0] == "noomp" else build).spawn(*c) for c in calls]
        for f in futs:
            try:
                r = f.get()
            except Exception as e:  # noqa: BLE001
                print("build shard error:", e, flush=True)
                continue
            builds.update(r["builds"])
            for n, t in r["translate"].items():
                builds[f"{r['cfg']}:{n}-translate"] = {"rc": t["rc"], "log": t["stderr"]}
        bpath.write_text(json.dumps(builds, indent=1), encoding="utf-8")
        for cfg in cfgs:
            for v in VARIANTS:
                print(cfg, v, sum(1 for n in cfgs[cfg] if builds.get(f"{cfg}:{n}-{v}", {}).get("rc") == 0), "/",
                      len(cfgs[cfg]), flush=True)
    (WORK / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if build_only:
        return
    by_prog = {}
    for i in insts:
        by_prog.setdefault(i["name"], []).append(i)
    groups = list(by_prog.values())
    sp = [sum(groups[i::6], []) for i in range(6) if groups[i::6]]
    runs, hosts = (json.loads(rpath.read_text()) if rpath.exists() else {}), set()
    for r in run.map(sp, return_exceptions=True):
        if isinstance(r, Exception):
            print("run shard error:", r, flush=True)
            continue
        runs.update(r["runs"])
        hosts.add(r["gpu"])
    rpath.write_text(json.dumps(runs, indent=1), encoding="utf-8")
    meta["hosts"] = sorted(hosts)
    (WORK / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("hosts:", hosts, f"instances run: {len(runs)}", flush=True)
