"""Run the test suite in a Modal CPU container instead of local WSL.

    python -m modal run tools/modal_tests.py                       # full suite
    python -m modal run tools/modal_tests.py --args "-k fp16 tests/test_programs.py"

The image installs the same pinned toolchain as tools/setup_wsl.sh (DPC++
7.2, Intel OpenCL CPU runtime, SYCLomatic, CUDA headers) under /opt/tc, so
tests/test_programs.py runs natively on Linux (it sources tools/env.sh).
The repository is shipped from the current working tree (src/, tests/,
tools/, bench/kernels/, pyproject.toml), so uncommitted edits are tested.
"""
from __future__ import annotations

import io
import pathlib
import sys
import tarfile

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
SHIP = ["src", "tests", "tools", "bench/kernels", "pyproject.toml"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "ca-certificates", "xz-utils", "build-essential", "libzstd1", "zlib1g", "git")
    .pip_install("pytest")
    .add_local_file(str(ROOT / "tools" / "setup_wsl.sh"), "/tmp/setup_toolchain.sh", copy=True)
    .run_commands("CU2SYCL_TC=/opt/tc bash /tmp/setup_toolchain.sh && rm -rf /opt/tc/downloads")
    .env({"CU2SYCL_TC": "/opt/tc"})
)
app = modal.App("cu2sycl-tests", image=image)


def _tarball() -> bytes:
    buf = io.BytesIO()
    skip = {"_build", "__pycache__", ".pytest_cache"}
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for rel in SHIP:
            p = ROOT / rel
            if p.exists():
                t.add(p, arcname=rel, filter=lambda ti: None if set(pathlib.Path(ti.name).parts) & skip else ti)
    return buf.getvalue()


@app.function(cpu=8.0, memory=16384, timeout=3600)
def run_tests(src_tgz: bytes, args: str) -> tuple[int, str]:
    import shlex
    import subprocess
    import tempfile

    work = pathlib.Path(tempfile.mkdtemp())
    with tarfile.open(fileobj=io.BytesIO(src_tgz), mode="r:gz") as t:
        t.extractall(work, filter="data")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", *shlex.split(args)], cwd=work,
                       capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)[-20000:]


@app.local_entrypoint()
def main(args: str = ""):
    rc, out = run_tests.remote(_tarball(), args)
    print(out)
    if rc:
        raise SystemExit(rc)
