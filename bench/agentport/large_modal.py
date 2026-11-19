"""Modal driver for the large-project scoring harness (PREREG Amendment 6, Scoring).
The scoring logic is in `large_score.py`; this file holds the image, the Volume,
the two stages and the local entrypoint. Project names appear nowhere here:
everything comes from the private `_private/large/set.json` and vetting specs.

    # CUDA builds (+ inputs, + cu2sycl alone), then CUDA-only GPU runs (harness check)
    python -m modal run bench/agentport/large_modal.py --stage build --variants cuda
    python -m modal run bench/agentport/large_modal.py --stage gpu --arms ""
    # port builds + TU share only
    python -m modal run bench/agentport/large_modal.py --stage build --variants agent
    # final: CUDA and all arms built, then one L4 container per project
    python -m modal run bench/agentport/large_modal.py --stage all --arms agent,agentmcp,agentmcpt
    python -m modal volume delete -y cu2sycl-large-score-vol

Options: --only large-01,large-05 limits the projects; --no-upload reuses the
Volume's copies. Ports are read from $CU2SYCL_LARGE_PORTS/<arm>/<id>/out and the
translator from $CU2SYCL_LARGE_C2S (cu2sycl `src/`). Results are merged into
_private/large/results.json. GPU containers run with outbound network blocked
and without curl (a test program uploads what it finds unless it cannot).
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import sys
import tarfile

import modal

HERE = pathlib.Path(__file__).resolve().parent
PRIV = HERE / "_private" / os.environ.get("CU2SYCL_LARGE_SET", "large")  # set folder (large = Amendment 6)
APP = os.environ.get("CU2SYCL_LARGE_APP", "cu2sycl-large-score")
VOLNAME = os.environ.get("CU2SYCL_LARGE_VOLUME", "cu2sycl-large-score-vol")
DPCPP_URL = "https://github.com/intel/llvm/releases/download/v7.2.0/sycl_linux.tar.gz"
PORTS = pathlib.Path(os.environ.get(
    "CU2SYCL_LARGE_PORTS",
    r"C:\Users\ahame\AppData\Local\Temp\claude\4b7aa3fb7aa6ac0a\fdb249b1-2ce0-413c-a29f-dae4221453cf\scratchpad\agentport_large"))
C2S = pathlib.Path(os.environ.get("CU2SYCL_LARGE_C2S", str(HERE.parents[2] / "c2s-514" / "src")
                                  if len(HERE.parents) > 2 else "/nonexistent"))
ARMS = ("agent", "agentmcp", "agentmcpt")


def install_wrappers():
    """Logging wrappers for the compilers (active only when $TU_LOG is set): one line
    per call with cwd and argv, used to find the translation units a build compiles.
    clang++ keeps its argv[0] (driver mode); the real binaries stay where they were."""
    import os
    import stat
    # -march=native / -mtune=native are pinned to a fixed baseline (Amendment 8): builds run in CPU
    # containers and the binaries in L4 containers, which may sit on hosts with different CPUs.
    body = ('#!/bin/bash\n'
            'if [ -n "$TU_LOG" ]; then l="$PWD"; for a in "$@"; do l+=$\'\\x1f\'"$a"; done; '
            'printf \'%s\\n\' "$l" >> "$TU_LOG"; fi\n'
            'args=(); for a in "$@"; do a="${{a//-march=native/-march=x86-64-v3}}"; '
            'a="${{a//-mtune=native/-mtune=generic}}"; args+=("$a"); done\n'
            'exec {argv0} {real} "${{args[@]}}"\n')

    def put(path, real, keep_argv0):
        with open(path, "w") as f:
            f.write(body.format(argv0='-a "$0"' if keep_argv0 else "", real=real))
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH | stat.S_IRUSR)

    for p, keep in (("/opt/dpcpp/bin/clang++", True), ("/usr/local/cuda/bin/nvcc", True)):
        real = os.path.realpath(p)
        if real == os.path.realpath(os.path.dirname(p)) + "/" + os.path.basename(p):  # a file, not a link
            os.rename(real, real + ".real")
            real += ".real"
            p = os.path.realpath(os.path.dirname(p)) + "/" + os.path.basename(p)
        else:
            os.unlink(p)
        put(p, real, keep)
    for name in ("g++", "c++", "gcc", "cc"):
        put(f"/usr/local/bin/{name}", f"/usr/bin/{name}", False)


image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "libzstd1", "zlib1g", "git", "cmake", "ninja-build",
                 "python3", "python3-numpy", "libyaml-cpp-dev", "libgtest-dev", "binutils",
                 "libgmp-dev", "libpetsc-real-dev", "openmpi-bin", "pkg-config", "g++-12", "gfortran",
                 # Amendment 8 host libraries
                 "libprimesieve-dev", "libssl-dev", "zlib1g-dev", "libzstd-dev", "libomp-dev")
    .pip_install("numpy", "coincurve")
    .run_commands(f"mkdir -p /opt/dpcpp && curl -fsSL {DPCPP_URL} | tar -xz -C /opt/dpcpp")
    .run_function(install_wrappers)
    .env({"PATH": "/opt/dpcpp/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
          "LD_LIBRARY_PATH": "/opt/dpcpp/lib:/usr/local/cuda/lib64", "ONEAPI_DEVICE_SELECTOR": "cuda:gpu"})
    .add_local_file(str(HERE / "large_score.py"), "/root/large_score.py")
)
app = modal.App(APP, image=image)
vol = modal.Volume.from_name(VOLNAME, create_if_missing=True)


def _L():
    sys.path.insert(0, "/root")
    import large_score
    return large_score


@app.function(cpu=8.0, memory=32768, timeout=4 * 3600, volumes={"/vol": vol}, max_containers=16)
def build_job(pid: str, variant: str) -> tuple:
    import traceback
    L = _L()
    try:
        res = L.build_cuda(pid) if variant == "cuda" else L.build_port(pid, variant)
    except Exception:  # noqa: BLE001
        res = {"error": traceback.format_exc()[-4000:]}
    vol.commit()
    return pid, variant, res


@app.function(gpu="L4", cpu=4.0, memory=32768, timeout=4 * 3600, volumes={"/vol": vol}, max_containers=9,
              block_network=True)
def gpu_job(pid: str, arms: list[str]) -> tuple:
    import shutil
    import traceback
    for c in ("/usr/bin/curl", "/usr/local/bin/curl", "/bin/curl"):
        try:
            os.unlink(c)
        except OSError:
            pass
    assert shutil.which("curl") is None
    L = _L()
    try:
        res = L.gpu_project(pid, arms)
    except Exception:  # noqa: BLE001
        res = {"error": traceback.format_exc()[-4000:]}
    try:
        vol.commit()
    except Exception:  # noqa: BLE001
        pass
    return pid, res


# --------------------------------------------------------------------------- local

def _src_dir(prog: dict) -> pathlib.Path:
    if prog.get("src"):  # later sets record the local source folder (relative to the set folder)
        return PRIV / prog["src"]
    repo = prog["repo"]
    return PRIV / repo.split(":", 1)[1] if repo.startswith("private:") else PRIV / "full" / prog["id"]


def _c2s_tgz() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(str(C2S), arcname="src",
              filter=lambda ti: None if ("__pycache__" in ti.name or ".egg-info" in ti.name) else ti)
    return buf.getvalue()


def _upload(pids: list[str], progs: dict, arms: list[str], with_src: bool):
    # Clear the target trees first: batch_upload overlays files, so a tree uploaded under an id that
    # earlier held another project would keep that project's leftover files.
    stale = [f"/src/{pid}" for pid in pids] if with_src else []
    stale += [f"/ports/{arm}/{pid}" for arm in arms for pid in pids]
    for path in stale:
        try:
            vol.remove_file(path, recursive=True)
        except Exception:  # noqa: BLE001  (not there yet)
            pass
    with vol.batch_upload(force=True) as b:
        b.put_file(str(PRIV / "set.json"), "/cfg/set.json")
        b.put_directory(str(PRIV / "vet"), "/cfg/vet")
        if (PRIV / "cfg_tools").is_dir():  # later sets: everything prep/check commands need
            b.put_directory(str(PRIV / "cfg_tools"), "/cfg/tools")
        else:
            for f in ("gen_lp.py", "verify_onion.py", "compat_log10f.h"):
                b.put_file(str(PRIV / "tools" / f), f"/cfg/tools/{f}")
        if with_src:
            b.put_file(io.BytesIO(_c2s_tgz()), "/c2s/src.tgz")
            for pid in pids:
                b.put_directory(str(_src_dir(progs[pid])), f"/src/{pid}")
        for arm in arms:
            for pid in pids:
                d = PORTS / arm / pid / "out"
                if d.is_dir() and any(d.iterdir()):
                    b.put_directory(str(d), f"/ports/{arm}/{pid}")
    print(f"uploaded cfg{', sources, translator' if with_src else ''}; ports for {arms or 'none'}", flush=True)


def _summ_build(pid, variant, r):
    if "error" in r:
        return f"{pid} {variant}: ERROR {r['error'][-300:]}"
    if variant == "cuda":
        c = r.get("cu2sycl", {}).get("tu_share") or {}
        return (f"{pid} cuda: build ok={r['build']['ok']} rc={r['build']['rc']} {r['build']['sec']}s "
                f"tus={len(r.get('tus', []))} inputs ok={r.get('inputs', {}).get('ok')} | "
                f"cu2sycl TU {c.get('ok')}/{c.get('n')} ({c.get('tus_from')})")
    if not r.get("available"):
        return f"{pid} {variant}: no port"
    t = r.get("tu_share") or {}
    return (f"{pid} {variant}: build ok={r['build']['ok']} rc={r['build']['rc']} {r['build']['sec']}s "
            f"missing={r['build']['missing']} cudalibs={r['build']['cuda_libs_linked']} | "
            f"TU {t.get('ok')}/{t.get('n')} ({t.get('tus_from')})")


@app.local_entrypoint()
def main(stage: str = "build", variants: str = "cuda", arms: str = "", only: str = "", upload: bool = True):
    sys.path.insert(0, str(HERE))
    import large_score as L
    progs = L.load_cfg(PRIV)
    pids = [p for p in progs if not only or p in only.split(",")]
    arm_list = [a for a in arms.split(",") if a]
    var_list = [v for v in variants.split(",") if v]
    if stage == "all":
        var_list = ["cuda", *arm_list]
    assert all(a in ARMS for a in arm_list) and all(v == "cuda" or v in ARMS for v in var_list)
    raw = PRIV / "score_raw"
    raw.mkdir(exist_ok=True)
    builds, gpus = {}, {}

    if stage in ("build", "all"):
        if upload:
            _upload(pids, progs, [v for v in var_list if v != "cuda"], with_src=True)
        jobs = [(pid, v) for pid in pids for v in var_list]
        for pid, v, r in build_job.starmap(jobs, order_outputs=False):
            builds[(pid, v)] = r
            (raw / f"build_{v}_{pid}.json").write_text(json.dumps(r, indent=1))
            print(_summ_build(pid, v, r), flush=True)
    if stage in ("gpu", "all"):
        if upload and stage == "gpu":
            _upload(pids, progs, [], with_src=False)
        for pid, r in gpu_job.starmap([(pid, arm_list) for pid in pids], order_outputs=False):
            gpus[pid] = r
            (raw / f"gpu_{pid}.json").write_text(json.dumps(r, indent=1))
            if "error" in r:
                print(f"{pid}: ERROR {r['error'][-600:]}", flush=True)
                continue
            cu = r.get("cuda", {})
            fails = [[c["name"] + ": " + c["detail"] for c in run["checks"] if not c["ok"]] for run in cu.get("runs", [])]
            print(f"{pid}: CUDA pass {cu.get('pass')} failed {fails}", flush=True)
            for arm, a in (r.get("arms") or {}).items():
                print(f"   {arm}: {a.get('status')} {a.get('failed_checks', '')} speed {a.get('speed_vs_cuda')}", flush=True)
    L.merge_results(PRIV / "results.json", builds, gpus)
    print("results ->", PRIV / "results.json")
