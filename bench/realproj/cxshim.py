#!/usr/bin/env python3
"""Build-system shim for the real-project suite: lets a repository's own CMake or Make build the
cu2sycl translation of the repository, unchanged build files, one rule for every repository.

Setup (rp_modal.py does this): the repository is copied to $CXSHIM_TREE and the cu2sycl output of the
whole repository is laid over the copy (foo.cu -> foo.cpp next to it, headers in place). Then:

  CMake  -DCMAKE_{CUDA,CXX,C}_COMPILER_LAUNCHER=cxshim  -DCMAKE_{CUDA,CXX,C}_LINKER_LAUNCHER=cxshim
         (the real nvcc stays the CUDA compiler, so configure, find_package(CUDAToolkit) and the
         generated rules are those of the CUDA build)
  Make   a bin dir first in PATH with nvcc, g++, c++, gcc, cc -> cxshim, and CUDA_PATH/CUDA_HOME
         pointing at a toolkit copy whose bin/nvcc is cxshim

Each compiler call:
  compile (-c, -dc) of one source inside $CXSHIM_TREE  -> DPC++ on the translated file (foo.cu -> foo.cpp,
        any other source as is), keeping -I/-D/-U/-include/-O/-g/-std (at least c++17)/dependency flags;
        nvcc-only flags dropped; -Xcompiler/-Xarch flags unpacked
  device link (nvcc -dlink)                               -> an empty object (DPC++ links device code itself)
  link whose inputs hold SYCL device code                 -> DPC++ -fsycl link, CUDA libraries dropped
        (cu2sycl's runtimes replace cuBLAS/cuFFT/... in plain SYCL)
  nvcc compile+link in one call with sources in the tree  -> both of the above in one DPC++ call
  anything else (sources outside the tree: configure checks, fetched test frameworks) -> the real tool
Every call is appended to $CXSHIM_LOG (JSON lines) for the report.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

TREE = Path(os.environ.get("CXSHIM_TREE", "/nonexistent")).resolve()
SYCLCXX = os.environ.get("CXSHIM_SYCLCXX", "/opt/dpcpp/bin/clang++")
SM = os.environ.get("CXSHIM_SM", "89")
RUNTIME_INC = os.environ.get("CXSHIM_RUNTIME_INC", str(TREE / "_cu2sycl_include"))
FAST = os.environ.get("CXSHIM_FAST_MATH") == "1"
LOG = os.environ.get("CXSHIM_LOG")
REAL = {"nvcc": os.environ.get("CXSHIM_REAL_NVCC", "/usr/local/cuda/bin/nvcc"),
        "g++": "/usr/bin/g++", "c++": "/usr/bin/c++", "gcc": "/usr/bin/gcc", "cc": "/usr/bin/cc"}
SYCL_FLAGS = ["-fsycl", "-fsycl-targets=nvptx64-nvidia-cuda", "--cuda-path=/usr/local/cuda",
              "-Xsycl-target-backend", f"--offload-arch=sm_{SM}"]
SRC_EXT = {".cu", ".cpp", ".cc", ".cxx", ".c", ".c++", ".cp"}
OBJ_EXT = {".o", ".obj", ".a", ".so", ".lo"}
TRANSLATED = {".cu": ".cpp", ".c": ".cpp"}
# nvcc options that take a value as the next argument (or after '=')
NVCC_VAL = {"-arch", "--gpu-architecture", "-code", "--gpu-code", "-gencode", "--generate-code", "-ccbin",
            "--compiler-bindir", "-Xptxas", "--ptxas-options", "-Xnvlink", "--nvlink-options", "-maxrregcount",
            "--maxrregcount", "-Xcudafe", "--default-stream", "-t", "--threads", "--split-compile",
            "-diag-suppress", "--diag-suppress", "--diag_suppress", "-Xfatbin", "--fatbin-options",
            "-Xarchive", "--archive-options", "-time", "--time", "-rdc", "--relocatable-device-code",
            "--keep-dir", "-keep-dir", "-odir", "--output-directory", "-ftz", "-prec-div", "-prec-sqrt",
            "-fmad", "--ftz", "--prec-div", "--prec-sqrt", "--fmad", "-cudart", "--cudart", "-cudadevrt",
            "--cudadevrt", "--machine", "--dependency-target-name", "-MJ"}
CUDA_LIB_RE = re.compile(r"^-l(?:cuda|cudart\w*|cudadevrt|cublas\w*|cufft\w*|curand|cusparse\w*|cusolver\w*|"
                         r"nvrtc\w*|nvToolsExt|nvtx3?\w*|nvJitLink\w*|culibos|nppi?\w*|nvjpeg)$")
CUDA_PATH_RE = re.compile(r"(?:^|/)(?:lib(?:cuda|cudart\w*|cudadevrt|cublas\w*|cufft\w*|curand|cusparse\w*|"
                          r"cusolver\w*|nvrtc\w*|nvToolsExt|culibos|nvJitLink\w*)\.(?:so[.\d]*|a))$")
MARKERS = (b"__CLANG_OFFLOAD_BUNDLE__", b".llvm.offloading", b"__sycl_offload", b"llvm.embedded.object")


def log(rec: dict) -> None:
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def expand(args: list[str]) -> list[str]:
    out = []
    i = 0
    while i < len(args):
        a = args[i]
        f = None
        if a in ("--options-file", "-optf") and i + 1 < len(args):
            f, i = args[i + 1], i + 1
        elif a.startswith("--options-file="):
            f = a.split("=", 1)[1]
        elif a.startswith("@") and len(a) > 1 and Path(a[1:]).is_file():
            f = a[1:]
        if f is not None:
            for ff in f.split(","):
                out += expand(shlex.split(Path(ff).read_text()))
        else:
            out.append(a)
        i += 1
    return out


def in_tree(p: str) -> bool:
    try:
        return TREE in Path(p).resolve().parents
    except OSError:
        return False


def mapped(src: str) -> str:
    p = Path(src)
    new = TRANSLATED.get(p.suffix.lower())
    if new:
        for cand in (p.with_name(p.name + new), p.with_suffix(new)):
            if cand.exists() and cand != p:
                return str(cand)
    return src


def has_device_code(p: str) -> bool:
    try:
        with open(p, "rb") as f:
            while True:
                b = f.read(1 << 22)
                if not b:
                    return False
                if any(m in b for m in MARKERS):
                    return True
    except OSError:
        return False


def split_flags(args: list[str]):
    """-> (sources, objects, out, keep_compile, keep_link, mode flags)"""
    srcs, objs, keep_c, keep_l = [], [], [], []
    out = None
    flags = {"c": False, "dlink": False, "E": False, "shared": False, "lib": False, "dc": False}
    std = 17
    i = 0
    n = len(args)

    def nxt():
        nonlocal i
        i += 1
        return args[i] if i < n else ""

    while i < n:
        a = args[i]
        if a in ("-c", "--compile"):
            flags["c"] = True
        elif a in ("-dc", "--device-c", "-dw", "--device-w"):
            flags["c"] = flags["dc"] = True
        elif a in ("-dlink", "--device-link"):
            flags["dlink"] = True
        elif a in ("-lib", "--lib"):
            flags["lib"] = True
        elif a in ("-E", "--preprocess"):
            flags["E"] = True
        elif a == "-o":
            out = nxt()
        elif a.startswith("-o") and len(a) > 2 and not a.startswith("-odir"):
            out = a[2:]
        elif a in ("-I", "-isystem", "-iquote", "-include", "-D", "-U", "-idirafter"):
            v = nxt()
            keep_c += [a, v]
        elif re.match(r"^-(I|D|U|isystem|iquote|idirafter)", a) or a.startswith("-include"):
            keep_c.append(a)
        elif a in ("-MF", "-MT", "-MQ"):
            keep_c += [a, nxt()]
        elif a in ("-MD", "-MMD", "-MP"):
            keep_c.append(a)
        elif a.startswith("-std=") or a.startswith("--std="):
            m = re.search(r"(\d\d)", a)
            if m:
                std = max(std, int(m.group(1)) if int(m.group(1)) < 50 else 17)
        elif a in ("-std", "--std"):
            m = re.search(r"(\d\d)", nxt())
            if m:
                std = max(std, int(m.group(1)) if int(m.group(1)) < 50 else 17)
        elif re.match(r"^-O[0-3sfz]?$", a) or a in ("-g", "-g3", "-g0", "-w"):
            keep_c.append(a)
        elif a in ("-G", "--device-debug", "-lineinfo", "--generate-line-info"):
            pass
        elif a in ("-Xcompiler", "--compiler-options", "-Xarch_host") or a.startswith(("-Xcompiler=", "--compiler-options=")):
            v = a.split("=", 1)[1] if "=" in a else nxt()
            sub = [x for x in re.split(r",(?![^\"]*\")", v) if x]
            sc, sl = host_flags(sub)
            keep_c += sc
            keep_l += sl
        elif a in ("-Xlinker", "--linker-options") or a.startswith(("-Xlinker=", "--linker-options=")):
            v = a.split("=", 1)[1] if "=" in a else nxt()
            keep_l += [f"-Wl,{x}" for x in v.split(",") if x]
        elif a.startswith("-Wl,") or a in ("-pthread", "-rdynamic", "-ldl", "-lm", "-lpthread", "-lrt", "-static-libstdc++"):
            keep_l.append(a)
        elif a == "-L":
            keep_l += ["-L", nxt()]
        elif a.startswith("-L"):
            keep_l.append(a)
        elif a == "-l":
            v = nxt()
            if not CUDA_LIB_RE.match("-l" + v):
                keep_l.append("-l" + v)
        elif a.startswith("-l"):
            if not CUDA_LIB_RE.match(a):
                keep_l.append(a)
        elif a == "-shared" or a == "--shared":
            flags["shared"] = True
            keep_l.append("-shared")
        elif a in ("-fopenmp", "-qopenmp"):
            keep_c += ["-fopenmp"]
            keep_l += ["-fopenmp"]
        elif a in ("-fPIC", "-fpic", "-fPIE", "-fpie", "-pie", "-no-pie"):
            keep_c.append(a)
            keep_l.append(a)
        elif a == "-x":
            nxt()  # source language: the translation is always compiled as C++
        elif a.split("=", 1)[0] in NVCC_VAL:
            if "=" not in a:
                nxt()
        elif a.startswith("-"):
            if a.startswith(("-f", "-W", "-m")) and not a.startswith(("-Werror", "-Wno-deprecated-gpu", "-fmad",
                                                                      "-ftz", "-forward", "-Wext-lambda")):
                keep_c.append(a)
            # anything else: nvcc-only spelling (-expt-*, --use_fast_math, -Wno-deprecated-gpu-targets, ...)
        else:
            suf = Path(a).suffix.lower()
            if suf in SRC_EXT:
                srcs.append(a)
            elif suf in OBJ_EXT or re.search(r"\.so(\.\d+)*$", a):
                if not CUDA_PATH_RE.search(a) and "/usr/local/cuda" not in a:
                    objs.append(a)
            elif suf in (".ptx", ".cubin", ".fatbin"):
                pass
            elif Path(a).is_file():
                objs.append(a)
        i += 1
    return srcs, objs, out, keep_c, keep_l, flags, std


def host_flags(sub: list[str]):
    c, l = [], []
    for x in sub:
        if x.startswith(("-Wl,", "-L", "-l")) or x in ("-rdynamic", "-pthread", "-shared"):
            l.append(x)
        elif x in ("-fopenmp", "-qopenmp"):
            c.append("-fopenmp")
            l.append("-fopenmp")
        elif x.startswith(("-Werror",)):
            continue
        elif x.startswith(("-march", "-mtune", "-mavx", "-msse", "-mfma", "-mf16c")):
            c += ["-Xarch_host", x] if not x.startswith("-march=native") else ["-Xarch_host", x]
        else:
            c.append(x)
            if x in ("-fPIC", "-fpic", "-pthread"):
                l.append(x)
    return c, l


def fix_omp(flags: list[str]) -> list[str]:
    """DPC++ with -fsycl: OpenMP on the host side only."""
    out = []
    for x in flags:
        out += ["-Xarch_host", x] if x == "-fopenmp" else [x]
    return out


def sycl_compile(src: str, out: str | None, keep_c: list[str], std: int) -> list[str]:
    cmd = [SYCLCXX, *SYCL_FLAGS, f"-std=c++{max(std, 17)}", f"-I{RUNTIME_INC}", "-Wno-unknown-cuda-version",
           *fix_omp(keep_c)]
    if FAST:
        cmd += ["-Xarch_device", "-ffast-math"]
    if not any(k.startswith("-O") for k in keep_c):
        cmd.append("-O2")
    cmd += ["-x", "c++", "-c", src]
    if out:
        cmd += ["-o", out]
    return cmd


def translate_now(src: str, keep_c: list[str]) -> str | None:
    """cu2sycl on one CUDA source the build generated (configure-time templates): same options as the
    repository-wide translation, the -I directories of this compile."""
    import tempfile
    d = Path(tempfile.mkdtemp(prefix="cxshim_tr_", dir=str(Path(src).parent)))
    inc = []
    for i, k in enumerate(keep_c):
        if k == "-I" and i + 1 < len(keep_c):
            inc += ["-I", keep_c[i + 1]]
        elif k.startswith("-I") and len(k) > 2:
            inc += ["-I", k[2:]]
    cmd = [sys.executable, "-m", "cu2sycl", src, "-o", str(d), "--no-runtime", "-q", *inc]
    if FAST:
        cmd.append("--use-fast-math")
    env = dict(os.environ, PYTHONPATH=os.environ.get("CXSHIM_CU2SYCL_PATH", ""))
    r = subprocess.run(cmd, env=env)
    log({"kind": "translate-now", "src": src, "cmd": cmd, "rc": r.returncode})
    outs = [p for p in d.rglob("*") if p.is_file() and p.suffix == ".cpp" and p.stem == Path(src).stem]
    return str(outs[0]) if outs else None


def run(cmd: list[str], rec: dict) -> int:
    rec["cmd"] = cmd
    r = subprocess.run(cmd)
    rec["rc"] = r.returncode
    log(rec)
    return r.returncode


def main(argv: list[str]) -> int:
    me = os.environ.get("CXSHIM_AS") or ""
    if me in REAL:  # PATH shim: the tool is our own name
        real, args = REAL[me], argv[1:]
    else:  # compiler / linker launcher: argv[1] is the real tool
        real, args = argv[1], argv[2:]
    tool = Path(real).name
    is_nvcc = tool == "nvcc" or tool.endswith("nvcc")
    try:
        ex = expand(args)
    except OSError:
        ex = args
    srcs, objs, out, keep_c, keep_l, fl, std = split_flags(ex)
    rec = {"tool": tool, "argv": args, "cwd": os.getcwd()}
    tree_srcs = [s for s in srcs if in_tree(s)]
    if fl["E"] or not (tree_srcs or objs or fl["dlink"]):
        return passthru(real, args, rec, "passthru")
    if fl["dlink"] and is_nvcc:  # DPC++ resolves device code at link time
        if out:
            r = subprocess.run([SYCLCXX, "-x", "c++", "-c", "/dev/null", "-o", out])
            rec.update(kind="dlink-empty", rc=r.returncode)
            log(rec)
            return r.returncode
        return 0
    if fl["lib"] and is_nvcc and out:  # nvcc -lib: plain archive
        return run(["ar", "rcs", out, *objs], dict(rec, kind="lib"))
    if fl["c"]:
        if len(srcs) == 1 and tree_srcs:
            src = srcs[0]
            m = mapped(src)
            suf = Path(src).suffix.lower()
            if m == src and suf == ".c":  # plain C that cu2sycl left alone: the real C compiler
                return passthru(real if not is_nvcc else REAL["gcc"], args if not is_nvcc else
                                [*[k for k in keep_c if not k.startswith("-std")], "-c", src, *(["-o", out] if out else [])],
                                rec, "c-passthru")
            if m == src and suf == ".cu":  # generated at build time: translate it now
                m = translate_now(src, keep_c)
                if m is None:
                    rec.update(kind="translate-now", rc=1, src=src)
                    log(rec)
                    return 1
            return run(sycl_compile(m, out, keep_c, std), dict(rec, kind="compile", src=src))
        if tree_srcs and is_nvcc and len(srcs) > 1 and not out:
            rc = 0
            for s in srcs:
                o = Path(s).with_suffix(".o").name
                rc |= run(sycl_compile(mapped(s), o, keep_c, std), dict(rec, kind="compile", src=s))
            return rc
        return passthru(real, args, rec, "passthru-compile")
    # link (maybe with sources: nvcc a.cu b.cu -o app)
    if tree_srcs or (any(has_device_code(o) for o in objs if Path(o).exists())):
        tmp_objs = []
        rc = 0
        for s in srcs:
            if in_tree(s) or is_nvcc:
                o = (out or "a.out") + f".{Path(s).stem}.cxshim.o"
                rc |= run(sycl_compile(mapped(s), o, keep_c, std), dict(rec, kind="compile", src=s))
                tmp_objs.append(o)
            else:
                tmp_objs.append(s)
        if rc:
            return rc
        cmd = [SYCLCXX, *SYCL_FLAGS, *tmp_objs, *objs, *keep_l]
        if FAST:
            cmd += ["-Xarch_device", "-ffast-math"]
        if out:
            cmd += ["-o", out]
        return run(cmd, dict(rec, kind="link"))
    return passthru(real, args, rec, "passthru-link")


def passthru(real: str, args: list[str], rec: dict, kind: str) -> int:
    rec["kind"] = kind
    return run([real, *args], rec)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
