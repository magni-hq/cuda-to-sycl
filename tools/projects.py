"""Multi-file test projects: tests/projects/<name>/ holds the CUDA sources of
one program plus project.json:

    {"sources": ["a.cu", "main.cpp", ...],   # translation units, in link order
     "nvcc_flags": "-rdc=true",              # extra nvcc flags ("" = whole-program)
     "includes": ["include"]}                # -I directories (optional)

The project directory is translated with one cu2sycl invocation (as a real
port would be), then every translated unit is compiled separately (-c) and
the objects are linked, as a Makefile does. Headers and plain C files are
used as they are when cu2sycl leaves them alone.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROJ_DIR = ROOT / "tests" / "projects"


def names() -> list[str]:
    return sorted(p.parent.name for p in PROJ_DIR.glob("*/project.json"))


def manifest(name: str) -> dict:
    return json.loads((PROJ_DIR / name / "project.json").read_text(encoding="utf-8"))


def translated_name(src: str, sources: list[str]) -> str:
    """The file the build compiles for source 'src' (cu2sycl's out_name: x.cu ->
    x.cpp unless x.cpp is also an input, then x.cu.cpp)."""
    if src.endswith(".cu"):
        return src[:-3] + ".cpp" if src[:-3] + ".cpp" not in sources else src + ".cpp"
    return src


def translate(name: str, out: pathlib.Path) -> subprocess.CompletedProcess:
    """Copy the project to 'out' and translate it there in place of the CUDA
    sources (headers come out as .hpp/.cuh-named translations; untouched files
    stay)."""
    src = PROJ_DIR / name
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("*.cu", "*.cuh", "project.json"))
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    inc = [x for i in manifest(name).get("includes", []) for x in ("-I", str(src / i))]
    return subprocess.run([sys.executable, "-m", "cu2sycl", str(src), "-o", str(out), "-q", "--no-runtime", *inc],
                          env=env, capture_output=True, text=True, encoding="utf-8")


def sycl_script(name: str, cxx: str, flags: str, inc: str, cc: str | None = None) -> str:
    """Shell commands that build <name>.bin from the translated sources in the
    current directory: one compile per unit (plain C files with the C compiler
    'cc'), then a link."""
    m = manifest(name)
    cc = cc or (cxx[:-2] if cxx.endswith("++") else cxx)
    inc_dirs = "".join(f" -I {i}" for i in m.get("includes", []))
    objs, cmds = [], []
    for s in m["sources"]:
        t = translated_name(s, m["sources"])
        o = pathlib.PurePosixPath(t).with_suffix(".o").as_posix()
        objs.append(o)
        if t.endswith(".c"):
            cmds.append(f"{cc} -O2 -w{inc_dirs} -c {t} -o {o}")
        else:
            cmds.append(f"{cxx} {flags} -I {inc}{inc_dirs} -c {t} -o {o}")
    cmds.append(f"{cxx} {flags} {' '.join(objs)} -o {name}.bin")
    return " && ".join(cmds)


def nvcc_command(name: str, arch: str) -> str:
    m = manifest(name)
    inc_dirs = "".join(f" -I {i}" for i in m.get("includes", []))
    return (f"nvcc -O2 -std=c++17 -w --extended-lambda -arch=sm_{arch} {m.get('nvcc_flags', '')}{inc_dirs} "
            f"{' '.join(m['sources'])} -o {name}.cuda")
