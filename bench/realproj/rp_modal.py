"""Real-project suite (bench/realproj/PREREG.md): whole-repository build and test on Modal.

Per project (projects.json), in one CPU container:
  clone     the repository at the pinned commit, submodules included
  cuda      the repository's own CMake / Make build with nvcc (CMAKE_CUDA_ARCHITECTURES=89)
  translate cu2sycl at the pinned translator commit on the repository's source directories (one call),
            the output laid over a copy of the repository; cu2sycl's runtime headers in _cu2sycl_include
  sycl      the same build command on that copy, compilers redirected by cxshim.py (CMake compiler and
            linker launchers; for Make, nvcc/g++/gcc shims first in PATH) -> DPC++ 7.2, sm_89
Both build trees are kept on the Volume at the same absolute paths, then on one L4:
  test      the repository's test command: cuda, sycl, cuda (the two CUDA runs fix the reference set)
  bench     the speed command, if the project has one: cuda, sycl, cuda

    python -m modal run bench/realproj/rp_modal.py --stage build [--only a,b]
    python -m modal run bench/realproj/rp_modal.py --stage run   [--only a,b]
    python -m modal run bench/realproj/rp_modal.py --stage probe --only a   # CUDA build + tests only
Writes _private/results/{build,run}.json (per project; reported in bench/results/real_projects.md).
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile

import modal

GPU, SM = "L4", "89"
DPCPP_URL = "https://github.com/intel/llvm/releases/download/v7.2.0/sycl_linux.tar.gz"
APT = ["curl", "ca-certificates", "build-essential", "libzstd1", "zlib1g", "git", "libomp-dev", "cmake",
       "ninja-build", "pkg-config", "python3", "libgtest-dev", "libboost-all-dev", "libeigen3-dev", "zlib1g-dev",
       "libpng-dev", "libjpeg-dev", "libhdf5-dev", "libfftw3-dev", "libopenblas-dev", "liblapacke-dev",
       "libyaml-cpp-dev", "nlohmann-json3-dev", "libfmt-dev", "libspdlog-dev", "libtbb-dev", "libgflags-dev",
       "libgoogle-glog-dev", "libcxxopts-dev", "catch2", "libbenchmark-dev", "libtiff-dev", "libopenexr-dev",
       "unzip", "wget", "xxd", "time", "libopencv-dev", "libglfw3-dev", "libglu1-mesa-dev", "xorg-dev",
       "libxrandr-dev", "imagemagick", "graphicsmagick", "ffmpeg", "bc", "python3-numpy", "liblapack-dev"]
EXTRA_APT = json.loads(os.environ.get("RP_EXTRA_APT", "[]"))
image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install(*APT, *EXTRA_APT)
    .run_commands(f"mkdir -p /opt/dpcpp && curl -fsSL {DPCPP_URL} | tar -xz -C /opt/dpcpp")
    .run_commands("mkdir -p /opt/shimcuda && cd /opt/shimcuda && for d in include lib64 lib nvvm extras targets "
                  "share; do [ -e /usr/local/cuda/$d ] && ln -s /usr/local/cuda/$d $d; done; mkdir -p bin && "
                  "for f in /usr/local/cuda/bin/*; do ln -s $f bin/; done; rm -f bin/nvcc")
    .env({"PATH": "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
          "LD_LIBRARY_PATH": "/opt/dpcpp/lib:/usr/local/cuda/lib64", "ONEAPI_DEVICE_SELECTOR": "cuda:gpu",
          "CXSHIM_SM": SM, "CXSHIM_SYCLCXX": "/opt/dpcpp/bin/clang++"})
    .add_local_file(pathlib.Path(__file__).parent / "cxshim.py", "/opt/cxshim/cxshim.py")
)
app = modal.App("cu2sycl-realproj", image=image)
VOL = modal.Volume.from_name("cu2sycl-realproj-vol", create_if_missing=True)
V = pathlib.Path("/vol")
W = pathlib.Path("/work")
BUILD_TIMEOUT = 5400
TEST_TIMEOUT = 1500


def sh(cmd: str, cwd, env=None, timeout=BUILD_TIMEOUT, tail=12000) -> dict:
    import time
    t0 = time.monotonic()
    try:
        r = subprocess.run(["bash", "-c", cmd], cwd=cwd, env=env, capture_output=True, timeout=timeout)
        rc, out, to = r.returncode, (r.stdout + r.stderr).decode(errors="replace"), False
    except subprocess.TimeoutExpired as e:
        rc, out, to = -9, ((e.stdout or b"") + (e.stderr or b"")).decode(errors="replace"), True
    import re
    errs = [l[:400] for l in out.splitlines() if re.search(r"error|Error \d|undefined reference|fatal", l)]
    return {"rc": rc, "timed_out": to, "wall": round(time.monotonic() - t0, 1), "cmd": cmd, "log": out[-tail:],
            "errors": errs[:80]}


def build_cmd(p: dict, tree: pathlib.Path, sycl: bool) -> str:
    j = p.get("jobs", 16)
    if p["build"] == "cmake":
        args = " ".join(p.get("cmake_args", []))
        launch = ""
        if sycl:
            s = "/opt/cxshim/cxshim"
            launch = " ".join(f"-DCMAKE_{l}_COMPILER_LAUNCHER={s} -DCMAKE_{l}_LINKER_LAUNCHER={s}"
                              for l in ("CUDA", "CXX", "C"))
        src = tree / p.get("cmake_dir", ".")
        return (f"cmake -S {src} -B {tree}/_build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES={SM} "
                f"{launch} {args} && cmake --build {tree}/_build -j{j} {p.get('cmake_build_args', '')}")
    mk = " ".join(p.get("make_args", []))
    pre = ""
    if sycl:
        pre = "export PATH=/opt/cxshim/bin:$PATH CUDA_PATH=/opt/shimcuda CUDA_HOME=/opt/shimcuda CUDA_DIR=/opt/shimcuda; "
    else:
        pre = "export CUDA_PATH=/usr/local/cuda CUDA_HOME=/usr/local/cuda CUDA_DIR=/usr/local/cuda; "
    return f"{pre}make -C {tree / p.get('make_dir', '.')} -j{j} {mk}"


def shim_env(tree: pathlib.Path, p: dict, logf: pathlib.Path) -> dict:
    return dict(os.environ, CXSHIM_TREE=str(tree), CXSHIM_LOG=str(logf),
                CXSHIM_RUNTIME_INC=str(tree / "_cu2sycl_include"),
                CXSHIM_FAST_MATH="1" if p.get("fast_math") else "0",
                CXSHIM_CU2SYCL_PATH=str(tree.parent / "_translator" / "src"))


def install_shim() -> None:
    d = pathlib.Path("/opt/cxshim")
    (d / "bin").mkdir(parents=True, exist_ok=True)
    launcher = d / "cxshim"  # compiler/linker launcher: argv[1] is the real tool
    launcher.write_text(f'#!/bin/sh\nCXSHIM_AS= exec {sys.executable} /opt/cxshim/cxshim.py "$@"\n')
    launcher.chmod(0o755)
    for name in ("nvcc", "g++", "c++", "gcc", "cc"):  # PATH shims, named after the real tool
        f = d / "bin" / name
        f.write_text(f'#!/bin/sh\nCXSHIM_AS={name} exec {sys.executable} /opt/cxshim/cxshim.py "$@"\n')
        f.chmod(0o755)
    sn = pathlib.Path("/opt/shimcuda/bin/nvcc")
    if not sn.exists():
        sn.symlink_to(d / "bin" / "nvcc")


def clone(p: dict, dst: pathlib.Path) -> dict:
    url = f"https://github.com/{p['repo']}.git"
    r = sh(f"git init -q {dst} && cd {dst} && git remote add origin {url} && git fetch -q --depth 1 origin "
           f"{p['commit']} && git checkout -q FETCH_HEAD && git submodule update -q --init --recursive --depth 1",
           cwd="/", timeout=1800)
    return r


def tar_tree(src: pathlib.Path, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-C", str(src.parent), "--exclude=.git", "-czf", str(dst), src.name], check=True)


@app.function(cpu=16.0, memory=65536, timeout=4 * 3600, volumes={"/vol": VOL}, max_containers=8)
def build(tsrc_tgz: bytes, p: dict, probe: bool = False, src_tgz: bytes = b"") -> dict:
    import shutil
    import time
    install_shim()
    n = p["name"]
    root = W / n
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    res = {"name": n}
    if src_tgz:  # harness smoke test: a local synthetic project
        (root / "src").mkdir()
        with tarfile.open(fileobj=io.BytesIO(src_tgz), mode="r:gz") as t:
            t.extractall(root / "src", filter="data")
        res["clone"] = {"rc": 0}
    else:
        res["clone"] = clone(p, root / "src")
    if res["clone"]["rc"]:
        return res
    for c in p.get("prepare", []):  # e.g. download small test inputs named in the PREREG
        res.setdefault("prepare", []).append(sh(c, cwd=root / "src", timeout=1200))
    # CUDA (kept from the probe when its tree is already on the Volume: the same command and commit)
    if not probe and (V / "trees" / n / "cuda.tgz").exists():
        res["cuda"] = {"rc": 0, "reused": True}
    else:
        shutil.copytree(root / "src", root / "cuda", symlinks=True)
        res["cuda"] = sh(build_cmd(p, root / "cuda", False), cwd=root / "cuda")
        if res["cuda"]["rc"] == 0:
            tar_tree(root / "cuda", V / "trees" / n / "cuda.tgz")
    if probe:
        VOL.commit()
        return res
    # translate
    tsrc = root / "_translator"
    tsrc.mkdir()
    with tarfile.open(fileobj=io.BytesIO(tsrc_tgz), mode="r:gz") as t:
        t.extractall(tsrc, filter="data")
    sy = root / "sycl"
    shutil.copytree(root / "src", sy, symlinks=True)
    tout = root / "tout"
    inputs = [str(sy / d) for d in p.get("translate", ["."])]
    base = pathlib.Path(os.path.commonpath([str(pathlib.Path(i).resolve()) for i in inputs]))
    if len(inputs) == 1 and pathlib.Path(inputs[0]).is_file():
        base = base.parent
    inc = [x for d in p.get("translate_includes", []) for x in ("-I", str(sy / d))]
    fm = ["--use-fast-math"] if p.get("fast_math") else []
    env = dict(os.environ, PYTHONPATH=str(tsrc / "src"), PYTHONDONTWRITEBYTECODE="1")
    t0 = time.monotonic()
    try:
        t = subprocess.run([sys.executable, "-m", "cu2sycl", *inputs, "-o", str(tout), "--no-runtime",
                            "--report", str(root / "report.json"), *inc, *fm], env=env, capture_output=True,
                           text=True, timeout=3600)
        trc, tlog = t.returncode, (t.stderr or "")
    except subprocess.TimeoutExpired:
        trc, tlog = -9, "translate timeout (3600 s)"
    diags = []
    try:
        diags = json.loads((root / "report.json").read_text()).get("diagnostics", [])
    except (OSError, ValueError):
        pass
    nfiles = sum(1 for f in tout.rglob("*") if f.is_file()) if tout.exists() else 0
    res["translate"] = {"rc": trc, "wall": round(time.monotonic() - t0, 1), "files": nfiles, "log": tlog[-12000:],
                        "errors": [d for d in diags if d.get("level") == "error"][:60],
                        "warnings": len([d for d in diags if d.get("level") == "warning"])}
    if tout.exists():
        shutil.copytree(tout, base, dirs_exist_ok=True)
    shutil.copytree(tsrc / "src" / "cu2sycl" / "runtime", sy / "_cu2sycl_include", dirs_exist_ok=True)
    # SYCL build through the shim (translation errors do not stop it: the build shows what they cost)
    logf = root / "shim.jsonl"
    res["sycl"] = sh(build_cmd(p, sy, True), cwd=sy, env=shim_env(sy, p, logf))
    calls = [json.loads(l) for l in logf.read_text().splitlines()] if logf.exists() else []
    kinds = {}
    for c in calls:
        k = c.get("kind", "?")
        kinds.setdefault(k, [0, 0])
        kinds[k][0] += 1
        kinds[k][1] += c.get("rc", 0) != 0
    res["shim"] = {"kinds": kinds, "failed": [{"kind": c.get("kind"), "src": c.get("src"), "cmd": " ".join(c["cmd"])[-600:]}
                                              for c in calls if c.get("rc")][:20]}
    tar_tree(sy, V / "trees" / n / "sycl.tgz")
    VOL.commit()
    return res


def junit(path: pathlib.Path) -> dict:
    import xml.etree.ElementTree as ET
    out = {}
    try:
        for tc in ET.parse(path).getroot().iter("testcase"):
            st = tc.get("status")
            failed = st not in (None, "run", "passed") or tc.find("failure") is not None or tc.find("error") is not None
            skipped = st in ("notrun", "disabled", "skipped") or tc.find("skipped") is not None
            out[tc.get("name")] = "skip" if skipped else ("fail" if failed else "pass")
    except (OSError, ET.ParseError):
        pass
    return out


@app.function(gpu=GPU, cpu=8.0, memory=32768, timeout=4 * 3600, volumes={"/vol": VOL}, max_containers=8)
def run(p: dict, variants: list[str]) -> dict:
    import re
    import shutil
    VOL.reload()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    n = p["name"]
    res = {"gpu": gpu, "test": {}, "bench": {}}
    for v in variants:
        tg = V / "trees" / n / f"{v}.tgz"
        if not tg.exists():
            continue
        (W / n).mkdir(parents=True, exist_ok=True)
        shutil.rmtree(W / n / v, ignore_errors=True)
        subprocess.run(["tar", "-C", str(W / n), "-xzf", str(tg)], check=True)
    order = [v for v in ("cuda", "sycl", "cuda") if (W / n / v).exists()]
    for i, v in enumerate(order):
        tree = W / n / v
        jx = tree / f"_junit{i}.xml"
        cmd = (p["test"].replace("{tree}", str(tree)).replace("{build}", str(tree / "_build"))
               .replace("{junit}", str(jx)).replace("{i}", str(i)).replace("{cudatree}", str(W / n / "cuda")))
        if p.get("ctest") and "{junit}" not in p["test"]:
            cmd += f" --output-junit {jx}"
        r = sh(cmd, cwd=tree / p.get("test_dir", "."), timeout=p.get("test_timeout", TEST_TIMEOUT), tail=400000)
        r["cases"] = junit(jx) if jx.exists() else {}
        if p.get("case_re"):  # custom test drivers: one line per case, (name, status) groups
            for m in re.finditer(p["case_re"], r["log"], re.M):
                r["cases"][m.group(1)] = "pass" if re.match(p.get("pass_word", "(?i)pass|ok"), m.group(2)) else "fail"
        res["test"].setdefault(v, []).append(r)
    if p.get("bench"):
        for v in order:
            tree = W / n / v
            cmd = (p["bench"].replace("{tree}", str(tree)).replace("{build}", str(tree / "_build"))
                   .replace("{cudatree}", str(W / n / "cuda")))
            r = sh(cmd, cwd=tree / p.get("bench_dir", p.get("test_dir", ".")), timeout=900, tail=20000)
            res["bench"].setdefault(v, []).append(r)
    return res


HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
OUT = HERE / "_private" / os.environ.get("RP_OUT", "results")


def local_tgz(p: dict) -> bytes:
    if not p["repo"].startswith("local:"):
        return b""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        src = HERE / p["repo"][6:]
        for f in src.rglob("*"):
            t.add(f, arcname=str(f.relative_to(src)), recursive=False)
    return buf.getvalue()


@app.local_entrypoint()
def main(stage: str = "build", only: str = ""):
    spec = json.loads((HERE / os.environ.get("RP_PROJECTS", "projects.json")).read_text())
    projects = [p for p in spec["projects"] if not only or p["name"] in only.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", spec["translator"]], capture_output=True,
                            text=True, check=True).stdout.strip()
    if stage in ("build", "probe"):
        ttgz = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar.gz", commit, "src"],
                              capture_output=True, check=True).stdout
        bpath = OUT / ("probe.json" if stage == "probe" else "build.json")
        allres = json.loads(bpath.read_text()) if bpath.exists() else {}
        for r in build.map([ttgz] * len(projects), projects, [stage == "probe"] * len(projects),
                           [local_tgz(p) for p in projects], return_exceptions=True):
            if isinstance(r, Exception):
                print("build error:", repr(r)[:500], flush=True)
                continue
            r["translator"] = commit
            allres[r["name"]] = r
            print(r["name"], {k: r[k].get("rc") for k in ("clone", "cuda", "translate", "sycl") if k in r},
                  r.get("shim", {}).get("kinds"), flush=True)
            bpath.write_text(json.dumps(allres, indent=1), encoding="utf-8")
        if stage == "probe":
            todo = [p for p in projects if allres.get(p["name"], {}).get("cuda", {}).get("rc") == 0]
            rr = OUT / "probe_run.json"
            prev = json.loads(rr.read_text()) if rr.exists() else {}
            for p, r in zip(todo, run.map(todo, [["cuda"]] * len(todo), return_exceptions=True)):
                prev[p["name"]] = r if not isinstance(r, Exception) else {"error": repr(r)[:800]}
                rr.write_text(json.dumps(prev, indent=1, default=str), encoding="utf-8")
    if stage == "run":
        rpath = OUT / "run.json"
        allres = json.loads(rpath.read_text()) if rpath.exists() else {}
        built = json.loads((OUT / "build.json").read_text())
        skip = [p for p in projects if built.get(p["name"], {}).get("sycl", {}).get("rc") != 0]
        for p in skip:  # the SYCL build failed: nothing to test (the CUDA reference is in probe_run.json)
            allres[p["name"]] = {"skipped": "SYCL build failed"}
        projects = [p for p in projects if p not in skip]
        rpath.write_text(json.dumps(allres, indent=1, default=str), encoding="utf-8")
        for p, r in zip(projects, run.map(projects, [["cuda", "sycl"]] * len(projects), return_exceptions=True)):
            allres[p["name"]] = r if not isinstance(r, Exception) else {"error": repr(r)[:800]}
            rpath.write_text(json.dumps(allres, indent=1, default=str), encoding="utf-8")
        print("ran", len(projects), flush=True)
