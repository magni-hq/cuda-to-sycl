"""Remote DPC++ compiler for port agents (PREREG Amendments 5-6), deployed as
a Modal app so each call reuses a warm container image:

    python -m modal deploy bench/agentport/compile_modal.py        # once
    python bench/agentport/remote_cxx.py ...                       # client (see there)

Toolchain: DPC++ v7.2.0 (`clang++`), CPU/spir64 target, as for the earlier arms.
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import tarfile

import modal

DPCPP_URL = "https://github.com/intel/llvm/releases/download/v7.2.0/sycl_linux.tar.gz"
image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "libzstd1", "zlib1g", "cmake", "ninja-build", "python3",
                 # host libraries of the scoring image (Amendments 7 and 8): ports may link them like the CUDA build does
                 *(["libyaml-cpp-dev", "libgtest-dev", "libgmp-dev", "libpetsc-real-dev", "openmpi-bin", "pkg-config",
                    "python3-numpy", "g++-12", "gfortran",
                    # Amendment 8 host libraries
                    "libprimesieve-dev", "libssl-dev", "zlib1g-dev", "libzstd-dev", "libomp-dev"] if os.environ.get("CU2SYCL_COMPILE_HOSTLIBS") else []))
    .run_commands(f"mkdir -p /opt/dpcpp && curl -fsSL {DPCPP_URL} | tar -xz -C /opt/dpcpp")
    .env({"PATH": "/opt/dpcpp/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
          "LD_LIBRARY_PATH": "/opt/dpcpp/lib"})
)
app = modal.App(os.environ.get("CU2SYCL_COMPILE_APP", "cu2sycl-agentport-broad"), image=image)


def _unpack(tgz: bytes) -> pathlib.Path:
    import tempfile
    work = pathlib.Path(tempfile.mkdtemp())
    with tarfile.open(fileobj=io.BytesIO(tgz), mode="r:gz") as t:
        t.extractall(work, filter="data")
    return work


@app.function(cpu=4.0, memory=8192, timeout=900, scaledown_window=60)
def compile_dir(tgz: bytes, args: str) -> str:
    """Agent compile helper: `clang++ -fsycl -O2 -std=c++17 <args>` in out/."""
    import subprocess
    work = _unpack(tgz)
    r = subprocess.run(["bash", "-c", f"cd out && clang++ -fsycl -O2 -std=c++17 {args} 2>&1 | tail -c 20000; "
                                      "echo COMPILE_EXIT=${PIPESTATUS[0]}"], cwd=work, capture_output=True)
    return (r.stdout + r.stderr).decode(errors="replace")


@app.function(cpu=2.0, memory=4096, timeout=900, scaledown_window=60)
def cxx(tgz: bytes, argv: list[str]) -> dict:
    """A plain `clang++ <argv>` run in the unpacked directory (used as the MCP
    server's CU2SYCL_SYCLCXX through remote_cxx.py)."""
    import subprocess
    work = _unpack(tgz)
    r = subprocess.run(["clang++", *argv], cwd=work / "d", capture_output=True)
    return {"rc": r.returncode, "out": r.stdout.decode(errors="replace")[-20000:],
            "err": r.stderr.decode(errors="replace")[-20000:]}


@app.function(cpu=8.0, memory=16384, timeout=3600, scaledown_window=60)
def build_port(tgz: bytes, syntax_only: bool = False) -> str:
    """Large-project helper: build out/ from its port.json with every source
    compiled separately (8 in parallel), then linked. Prints a per-TU summary,
    the first errors of each failing TU, and BUILD_EXIT."""
    import shlex
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    work = _unpack(tgz) / "out"
    try:
        pj = json.loads((work / "port.json").read_text())
    except Exception as e:  # noqa: BLE001
        return f"port.json unreadable: {e}\nBUILD_EXIT=2"
    flags = pj.get("flags", [])
    srcs = pj.get("sources", [])
    base = ["clang++", "-fsycl", "-O2", "-std=c++17", *flags]

    def one(i_s):
        i, s = i_s
        cmd = [*base, "-fsyntax-only", s] if syntax_only else [*base, "-c", s, "-o", f"_obj{i}.o"]
        r = subprocess.run(cmd, cwd=work, capture_output=True, timeout=1200)
        return s, r.returncode, (r.stdout + r.stderr).decode(errors="replace")

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, enumerate(srcs)))
    bad = [(s, log) for s, rc, log in res if rc]
    lines = [f"{len(srcs) - len(bad)}/{len(srcs)} translation units compiled"]
    for s, log in bad[:20]:
        errs = [l for l in log.splitlines() if "error" in l][:8]
        lines += [f"--- {s}"] + errs
    rc = 1 if bad else 0
    if not bad and not syntax_only:
        objs = [f"_obj{i}.o" for i in range(len(srcs))]
        r = subprocess.run([*base, *objs, "-o", "main", *pj.get("libs", [])], cwd=work, capture_output=True)
        rc = r.returncode
        lines.append("link: " + ("ok" if rc == 0 else (r.stdout + r.stderr).decode(errors="replace")[-4000:]))
    return "\n".join(lines)[-30000:] + f"\nBUILD_EXIT={rc}"


@app.function(cpu=8.0, memory=32768, timeout=3600, scaledown_window=60)
def build_script(tgz: bytes) -> str:
    """Large-project helper (Amendment 6): run the port's own `build_sycl.sh` in
    out/ with SYCLCXX=clang++ and SYCL_TARGET_FLAGS=-fsycl (CPU/spir64 target)."""
    import os
    import subprocess
    work = _unpack(tgz) / "out"
    if not (work / "build_sycl.sh").exists():
        return "build_sycl.sh not found in the output directory\nBUILD_EXIT=2"
    env = dict(os.environ, SYCLCXX="clang++", SYCL_TARGET_FLAGS="-fsycl", JOBS="8")
    try:
        r = subprocess.run(["bash", "build_sycl.sh"], cwd=work, env=env, capture_output=True, timeout=3300)
        out, rc = (r.stdout + r.stderr).decode(errors="replace"), r.returncode
    except subprocess.TimeoutExpired:
        out, rc = "build timed out after 55 min", 124
    errs = [l for l in out.splitlines() if "error" in l.lower()]
    head = f"{len(errs)} lines mention 'error'\n" + "\n".join(errs[:60]) + "\n----- last output -----\n"
    return (head + out[-12000:])[-30000:] + f"\nBUILD_EXIT={rc}"
