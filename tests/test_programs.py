"""End-to-end semantic tests: translate tests/programs/*.cu with the CLI,
compile them with DPC++ and run them on the SYCL CPU device inside WSL.

Every program prints OK (exit 0) or FAIL (exit 1).  All programs are
compiled and run in parallel inside a single WSL invocation.  The multi-file
projects under tests/projects/ (tools/projects.py) are translated together and
built unit by unit, then linked.

On the development laptop (Windows or WSL) these builds are OPT-IN: they run
only with CU2SYCL_LOCAL_BUILD=1 (and then with at most 2 parallel compiles).
The normal path is Modal: ``python -m modal run tools/modal_tests.py``.
Also skipped when WSL / tools/wsl_run.sh / the DPC++ toolchain is
unavailable, or when CU2SYCL_SKIP_WSL=1.  Deselect with ``-m "not wsl"``.
Build products go to tests/_build/ (git-ignored).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path, PureWindowsPath

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from localguard import local_build_problem, local_jobs  # noqa: E402
import projects as P  # noqa: E402
PROG_DIR = ROOT / "tests" / "programs"
BUILD = ROOT / "tests" / "_build"
WSL_RUN = ROOT / "tools" / "wsl_run.sh"
# extra runs of a program translated with more cu2sycl arguments: name -> (program, args)
VARIANTS: dict[str, tuple[str, list[str]]] = {
    "warp_generic_sg16": ("warp_generic", ["--sub-group-size", "16", "--warp-size-symbol", "WARP_SIZE"]),
}
PROGRAMS = sorted([p.stem for p in PROG_DIR.glob("*.cu")] + list(VARIANTS))
PROJECTS = P.names()

pytestmark = pytest.mark.wsl

# Programs that currently fail because of translator bugs.  Each entry is
# tracked with a strict xfail so a fix shows up as XPASS -> remove the entry.
XFAIL: dict[str, str] = {
}
# programs whose CUDA code is NVIDIA-only (inline PTX): checked on the CUDA
# backend by tools/modal_gpu_programs.py, not on the SYCL CPU device
# programs whose run on the SYCL CPU device can need more than the default
# 180 s under the suite's parallel load (large dense factorizations): 600 s
SLOW_RUN = ("cusolver_gesvd", "cusolver_dense", "cusolver_syevd", "cusolver_getrf")
GPU_ONLY: dict[str, str] = {
    "inline_ptx": "inline PTX assembly runs only on the CUDA backend",
    "cuda_barrier": "cuda::barrier waits by spinning, which needs work-items of a group to make independent "
                    "progress (GPUs); the SYCL CPU device runs them in turn",
}


def _to_wsl(p: Path) -> str:
    if sys.platform != "win32":
        return p.as_posix()
    w = PureWindowsPath(p)
    return f"/mnt/{w.drive[0].lower()}{w.as_posix()[2:]}"


def _posix_bash() -> str | None:
    """A POSIX bash able to run tools/wsl_run.sh (git-bash on Windows; not
    System32\\bash.exe, which is WSL itself)."""
    if sys.platform != "win32":
        return shutil.which("bash")
    cands = []
    git = shutil.which("git")
    if git:
        g = Path(git).resolve()
        for up in (g.parent.parent, g.parent.parent.parent):
            cands += [up / "bin" / "bash.exe", up / "usr" / "bin" / "bash.exe"]
    cands += [Path(r"C:\Program Files\Git\bin\bash.exe"), Path(r"C:\Program Files\Git\usr\bin\bash.exe")]
    w = shutil.which("bash")
    if w and "system32" not in w.lower():
        cands.insert(0, Path(w))
    for c in cands:
        if c.is_file():
            return str(c)
    return None


def _in_toolchain(snippet: str, timeout: float) -> subprocess.CompletedProcess:
    """Run a shell snippet with tools/env.sh sourced, inside WSL on Windows or
    directly on Linux."""
    if sys.platform == "win32":
        bash = _posix_bash()
        env = dict(os.environ, CU2SYCL_WSL_REPO=_to_wsl(ROOT))
        return subprocess.run([bash, str(WSL_RUN), snippet], cwd=ROOT, env=env, capture_output=True,
                              text=True, timeout=timeout)
    return subprocess.run(["bash", "-lc", f"source '{ROOT}/tools/env.sh' && {snippet}"], cwd=ROOT,
                          capture_output=True, text=True, timeout=timeout)


def _toolchain_problem() -> str | None:
    if os.environ.get("CU2SYCL_SKIP_WSL") == "1":
        return "CU2SYCL_SKIP_WSL=1"
    why = local_build_problem()
    if why:
        return why
    if not WSL_RUN.is_file() or not (ROOT / "tools" / "env.sh").is_file():
        return "tools/wsl_run.sh or tools/env.sh missing"
    if sys.platform == "win32":
        if not shutil.which("wsl.exe") and not shutil.which("wsl"):
            return "wsl.exe not found"
        if _posix_bash() is None:
            return "no POSIX bash (git-bash) to run tools/wsl_run.sh"
    try:
        r = _in_toolchain('test -x "$CU2SYCL_SYCLCXX" && echo TOOLCHAIN_OK', timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"toolchain probe failed: {e}"
    if "TOOLCHAIN_OK" not in r.stdout:
        return f"DPC++ toolchain not available: {(r.stdout + r.stderr).strip()[:300]}"
    return None


BUILD_SH = r"""#!/usr/bin/env bash
# generated by tests/test_programs.py
set -u
cd "$1"
INC="$2"
JOBS="$3"
shift 3
export INC
one() {
  n="$1"
  rm -f "$n.bin" "$n.compile.rc" "$n.run.rc" "$n.compile.log" "$n.run.log"
  "$CU2SYCL_SYCLCXX" -fsycl -O2 -std=c++17 $(cat "$n.flags" 2>/dev/null) -I "$INC" "$n.cpp" -o "$n.bin" >"$n.compile.log" 2>&1
  echo $? >"$n.compile.rc"
  if [ "$(cat "$n.compile.rc")" = 0 ]; then
    t=180
    case "$n" in
      @SLOW@) t=600 ;;
    esac
    timeout "$t" "./$n.bin" >"$n.run.log" 2>&1
    echo $? >"$n.run.rc"
  fi
}
export -f one
printf '%s\n' "$@" | xargs -P "$JOBS" -I{} bash -c 'one "$@"' _ {}
# multi-file projects: projects/<name>/build.sh compiles each unit and links
proj() {
  d="projects/$1"
  ( cd "$d" && rm -f compile.rc run.rc && bash build.sh >compile.log 2>&1; echo $? >compile.rc
    if [ "$(cat compile.rc)" = 0 ]; then timeout 180 "./$1.bin" >run.log 2>&1; echo $? >run.rc; fi )
}
export -f proj
if [ -d projects ]; then ls projects | xargs -P "$JOBS" -I{} bash -c 'proj "$@"' _ {}; fi
echo BUILD_DONE
"""


@pytest.fixture(scope="session")
def built():
    why = _toolchain_problem()
    if why:
        pytest.skip(why)
    BUILD.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    info: dict[str, dict] = {}
    for name in PROGRAMS:
        src, extra = VARIANTS.get(name, (name, []))
        r = subprocess.run([sys.executable, "-m", "cu2sycl", str(PROG_DIR / f"{src}.cu"), "--stdout", *extra],
                           cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
        (BUILD / f"{name}.cpp").write_text(r.stdout, encoding="utf-8", newline="\n")
        # host compiler flags a program asks for ('// cu2sycl-test: host-flags=-fno-exceptions')
        m = re.search(r"cu2sycl-test: host-flags=(.*)", (PROG_DIR / f"{src}.cu").read_text(encoding="utf-8"))
        (BUILD / f"{name}.flags").write_text(m.group(1).strip() if m else "", encoding="utf-8", newline="\n")
        info[name] = {"translate_rc": r.returncode, "translate_err": r.stderr}
    if (BUILD / "projects").exists():
        shutil.rmtree(BUILD / "projects")
    for name in PROJECTS:
        d = BUILD / "projects" / name
        r = P.translate(name, d)
        info[f"project:{name}"] = {"translate_rc": r.returncode, "translate_err": r.stderr}
        cmd = P.sycl_script(name, '"$CU2SYCL_SYCLCXX"', "-fsycl -O2 -std=c++17",
                            _to_wsl(ROOT / "src" / "cu2sycl" / "runtime"),
                            cc='"$(dirname "$CU2SYCL_SYCLCXX")/clang"')
        (d / "build.sh").write_text("set -e\n" + cmd.replace(" && ", "\n") + "\n", encoding="utf-8", newline="\n")
    (BUILD / "build.sh").write_text(BUILD_SH.replace("@SLOW@", "|".join(SLOW_RUN)), encoding="utf-8", newline="\n")
    jobs = local_jobs(max(1, min(8, os.cpu_count() or 4)))
    names = " ".join(PROGRAMS)
    snippet = (f"bash '{_to_wsl(BUILD / 'build.sh')}' '{_to_wsl(BUILD)}' "
               f"'{_to_wsl(ROOT / 'src' / 'cu2sycl' / 'runtime')}' {jobs} {names}")
    r = _in_toolchain(snippet, timeout=1800)
    if "BUILD_DONE" not in r.stdout:
        pytest.fail(f"WSL build driver failed:\n{r.stdout}\n{r.stderr}")

    def rd(p: Path) -> str:
        return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""

    for name in PROGRAMS:
        d = info[name]
        d["compile_rc"] = rd(BUILD / f"{name}.compile.rc").strip()
        d["compile_log"] = rd(BUILD / f"{name}.compile.log")
        d["run_rc"] = rd(BUILD / f"{name}.run.rc").strip()
        d["run_log"] = rd(BUILD / f"{name}.run.log")
    for name in PROJECTS:
        d, pd = info[f"project:{name}"], BUILD / "projects" / name
        d["compile_rc"] = rd(pd / "compile.rc").strip()
        d["compile_log"] = rd(pd / "compile.log")
        d["run_rc"] = rd(pd / "run.rc").strip()
        d["run_log"] = rd(pd / "run.log")
    return info


def _params():
    out = []
    for n in PROGRAMS:
        marks = [pytest.mark.xfail(strict=True, reason=XFAIL[n])] if n in XFAIL else []
        if n in GPU_ONLY:
            marks = [pytest.mark.skip(reason=GPU_ONLY[n])]
        out.append(pytest.param(n, id=n, marks=marks))
    return out


@pytest.mark.parametrize("name", _params())
def test_program(built, name):
    _check(built[name])


@pytest.mark.parametrize("name", PROJECTS)
def test_project(built, name):
    _check(built[f"project:{name}"])


def _check(d):
    assert d["translate_rc"] == 0, f"cu2sycl reported errors:\n{d['translate_err']}"
    assert d["compile_rc"] == "0", f"DPC++ compile failed:\n{d['compile_log'][-4000:]}"
    assert d["run_rc"] == "0" and "OK" in d["run_log"], \
        f"run failed (rc={d['run_rc']}):\n{d['run_log'][-3000:]}"
