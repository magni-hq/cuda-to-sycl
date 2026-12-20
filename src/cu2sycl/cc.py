"""cu2sycl-cc: an nvcc-compatible compiler driver that builds CUDA sources as SYCL.

    cu2sycl-cc  [nvcc options] files...        (python -m cu2sycl.cc)
    cu2sycl-cxx [g++ options]  files...        (python -m cu2sycl.cc --cu2sycl-mode=c++)

cu2sycl-cc takes nvcc command lines.  A .cu input (or any input after -x cu) is
translated with cu2sycl (see cc_cache: the whole project once, cached) and the
translation is compiled by the SYCL compiler; .cpp inputs are compiled the same
way when they use CUDA, else as plain C++; .c inputs go to the C compiler;
objects and libraries are linked by the SYCL compiler (with -fsycl when they
hold SYCL code).  CUDA libraries (-lcudart, -lcublas, ...) are dropped: cu2sycl's
runtime headers implement them.  nvcc device-link steps (-dlink) produce an
empty object, since the SYCL compiler links device code at the final link.

cu2sycl-cxx takes g++/clang++ command lines (for the C++ sources of a CUDA
project, which call the CUDA runtime too): every flag is kept; CUDA-using
sources are translated; links get -fsycl when needed and lose CUDA libraries.

Configuration (environment):
  CU2SYCL_SYCLCXX      SYCL compiler (default: clang++ on PATH)
  CU2SYCL_TARGET       -fsycl-targets value, e.g. nvptx64-nvidia-cuda, spir64 (default: none)
  CU2SYCL_OFFLOAD_ARCH sm_XX for nvptx64-nvidia-cuda (default: from -arch/-gencode, lowest sm)
  CU2SYCL_CUDA_PATH    --cuda-path for the NVIDIA target (default: $CUDA_PATH, /usr/local/cuda)
  CU2SYCL_CC           C compiler for .c inputs (default: cc)
  CU2SYCL_CACHE        translation cache directory (default: ./.cu2sycl-cache)
  CU2SYCL_ROOT         project root translated as one program (default: see cc_cache)
  CU2SYCL_FLAGS        extra cu2sycl translator options (e.g. "--warp fast")
  CU2SYCL_SYCLFLAGS    extra SYCL compiler flags for translated sources and SYCL links
  CU2SYCL_VERBOSE=1    print the commands run
  CU2SYCL_DRYRUN=1     print the commands instead of running them (translation still happens)
Special options: --version (nvcc's banner), --cmake-toolchain (path of the CMake
toolchain file), --print-toolkit (stub CUDA toolkit root, for CUDA_PATH),
--make-shims DIR (nvcc/g++/c++/gcc/cc shims for Makefiles that hard-code them).
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from . import cc_toolkit as tk

TOOL = "cu2sycl-cc"
CU_EXT = {".cu"}
CXX_EXT = {".cpp", ".cc", ".cxx", ".c++", ".cp", ".C"}
C_EXT = {".c"}
OBJ_EXT = {".o", ".obj", ".a", ".so", ".lo", ".dylib"}
DEV_EXT = {".ptx", ".cubin", ".fatbin", ".fatbin.c", ".optixir"}
CUDA_LIB_RE = re.compile(r"^(?:cuda|cudart\w*|cudadevrt|cublas\w*|cufft\w*|curand\w*|cusparse\w*|cusolver\w*|"
                         r"nvrtc\w*|nvToolsExt|nvtx3?\w*|nvJitLink\w*|culibos|npp\w*|nvjpeg\w*|cutensor\w*)$")
CUDA_FILE_RE = re.compile(r"(?:^|[/\\])lib(?:cuda|cudart\w*|cudadevrt|cublas\w*|cufft\w*|curand\w*|cusparse\w*|"
                          r"cusolver\w*|nvrtc\w*|nvToolsExt|culibos|nvJitLink\w*|npp\w*|nvjpeg\w*)\.(?:so[.\d]*|a)$")
SYCL_MARKERS = (b"__CLANG_OFFLOAD_BUNDLE__", b".llvm.offloading", b"__sycl_offload", b"llvm.embedded.object",
                b"_ZN4sycl", b"__sycl_")
# gcc-style flags that also matter at link time
LINK_TOO = re.compile(r"^(?:-pthread|-fopenmp\S*|-m(?!f$)\S+|-fPIC|-fpic|-fPIE|-fpie|-fsanitize\S*|-flto\S*|"
                      r"-fno-lto|-O\S*|-g\S*|-v|--sysroot=\S+|-fuse-ld=\S+|-static-libstdc\+\+|-static-libgcc|"
                      r"-stdlib=\S+|-rtlib=\S+|--gcc-toolchain=\S+|--gcc-install-dir=\S+|-coverage|--coverage|-pg)$")
_warned: set = set()


def warn(msg: str) -> None:
    if msg not in _warned:
        _warned.add(msg)
        print(f"{TOOL}: warning: {msg}", file=sys.stderr)


# ---------------------------------------------------------------------------
# parsed command

@dataclass
class Cmd:
    """A compiler command in gcc terms."""
    action: str = "link"            # link | compile | E | S | M | MM | dlink | lib | version | none
    out: str | None = None
    sources: list = field(default_factory=list)       # (path, lang)  lang: cu | c++ | c
    items: list = field(default_factory=list)         # link line: objects, -l, -L, -Wl, ('SRC', i) placeholders
    cflags: list = field(default_factory=list)        # compile flags, in order
    incs: list = field(default_factory=list)          # (flag, dir) include directories, in order
    std: int | None = None
    std_gnu: bool = False
    std_c: str | None = None        # -std= value for C (-std=c99)
    archs: list = field(default_factory=list)
    fast_math: bool = False
    no_fmad: bool = False
    verbose: bool = False
    shared: bool = False
    dep_file: str | None = None
    dep_flags: list = field(default_factory=list)
    stray: list = field(default_factory=list)         # non-existing inputs (nvcc -v probe)


def expand_rsp(args: list[str], depth: int = 0) -> list[str]:
    """@file and nvcc's --options-file/-optf (comma lists allowed)."""
    out: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        files = None
        if a in ("--options-file", "-optf") and i + 1 < len(args):
            files, i = args[i + 1].split(","), i + 1
        elif a.startswith(("--options-file=", "-optf=")):
            files = a.split("=", 1)[1].split(",")
        elif a.startswith("@") and len(a) > 1 and os.path.isfile(a[1:]):
            files = [a[1:]]
        if files is not None and depth < 8:
            for f in files:
                try:
                    out += expand_rsp(shlex.split(Path(f).read_text(encoding="utf-8", errors="replace")), depth + 1)
                except OSError:
                    warn(f"cannot read options file {f}")
        else:
            out.append(a)
        i += 1
    return out


def lang_of(path: str) -> str | None:
    p = Path(path)
    suf = p.suffix
    if suf in CU_EXT:
        return "cu"
    if suf in CXX_EXT or suf.lower() in {".cpp", ".cc", ".cxx", ".c++", ".cp"}:
        return "c++"
    if suf in C_EXT:
        return "c"
    return None


def _set_std(cmd: Cmd, v: str) -> None:
    m = re.match(r"^(c|gnu)\+\+(\d\w)$", v)
    if m:
        yy = m.group(2)
        n = {"0x": 11, "1y": 14, "1z": 17, "2a": 20, "2b": 23, "2c": 26}.get(yy)
        if n is None:
            try:
                n = int(yy)
            except ValueError:
                n = 17
        n = n if n < 90 else 3
        cmd.std, cmd.std_gnu = n, m.group(1) == "gnu"
    elif re.match(r"^(c|gnu|iso9899:)\w+$", v):
        cmd.std_c = v


def _host_flags(cmd: Cmd, flags: list[str]) -> None:
    """Flags meant for the host compiler (nvcc -Xcompiler, or g++ flags)."""
    for x in flags:
        if not x:
            continue
        if x.startswith(("-Wl,", "-L", "-l")) or x in ("-rdynamic", "-shared", "-static", "-pie", "-no-pie"):
            if x.startswith("-l") and CUDA_LIB_RE.match(x[2:]):
                continue
            cmd.items.append(x)
            if x == "-shared":
                cmd.shared = True
        elif x.startswith("-std="):
            _set_std(cmd, x[5:])
        elif x.startswith(("-I", "-isystem")) and x not in ("-I", "-isystem"):
            flag = "-I" if x.startswith("-I") else "-isystem"
            cmd.incs.append((flag, x[len(flag):]))
            cmd.cflags.append(("INC", len(cmd.incs) - 1))
        elif x == "-v":
            cmd.verbose = True
            cmd.cflags.append(x)
        else:
            cmd.cflags.append(x)


NV_VALUE = {  # nvcc options with a value that cu2sycl-cc ignores
    "-Xptxas", "--ptxas-options", "-Xnvlink", "--nvlink-options", "-Xcudafe", "-Xfatbin", "--fatbin-options",
    "-Xarchive", "--archive-options", "-maxrregcount", "--maxrregcount", "-t", "--threads", "--split-compile",
    "-split-compile", "-keep-dir", "--keep-dir", "-odir", "--output-directory", "-cudart", "--cudart",
    "-cudadevrt", "--cudadevrt", "-diag-suppress", "--diag-suppress", "--diag_suppress", "-diag-warn",
    "--diag-warn", "-diag-error", "--diag-error", "-time", "--time", "-ccbin", "--compiler-bindir", "-m",
    "--machine", "-ftz", "--ftz", "-prec-div", "--prec-div", "-prec-sqrt", "--prec-sqrt", "-dopt", "--dopt",
    "-Werror", "--Werror", "-static-global-template-stub", "--static-global-template-stub", "-Xcicc",
    "--generate-dependency-targets-file", "-arch-ls", "--list-gpu-arch", "-ext-lambda", "-run-args", "--run-args",
    "-target-dir", "--target-directory", "-Xclang"}
NV_FLAG = {  # nvcc options without a value that cu2sycl-cc ignores
    "--expt-relaxed-constexpr", "-expt-relaxed-constexpr", "--expt-extended-lambda", "-expt-extended-lambda",
    "--extended-lambda", "-extended-lambda", "-forward-unknown-to-host-compiler", "--forward-unknown-to-host-compiler",
    "-forward-unknown-to-host-linker", "--forward-unknown-to-host-linker", "-allow-unsupported-compiler",
    "--allow-unsupported-compiler", "-keep", "--keep", "-lineinfo", "--generate-line-info", "-G", "--device-debug",
    "-Wno-deprecated-gpu-targets", "--Wno-deprecated-gpu-targets", "-Wreorder", "--Wreorder",
    "-Wdefault-stream-launch", "-Wmissing-launch-bounds", "-Wext-lambda-captures-this", "--Wext-lambda-captures-this",
    "-res-usage", "--resource-usage", "-noprof", "--dont-use-profile", "-lto", "-dlto", "--dlink-time-opt",
    "-restrict", "--restrict", "-nohdinitlist", "--no-host-device-initializer-list", "-err-no",
    "--display-error-number", "-no-display-error-number", "--no-display-error-number", "-src-in-ptx",
    "--source-in-ptx", "-ewp", "--extensible-whole-program", "-m64", "--m64", "-use-local-env", "--use-local-env",
    "-no-compress", "--no-compress", "-astoolspatch", "-Wno-deprecated-declarations", "-w", "--disable-warnings",
    "-pg", "-qpp-config", "-hls", "-noeh", "--no-exceptions", "-link", "--link", "-run", "--run",
    "-nvlink-legacy", "--keep-device-functions", "-keep-device-functions", "-fdevice-syntax-only",
    "-Wno-unused-function", "--entries", "-extra-device-vectorization", "--extra-device-vectorization",
    "-dryrun", "--dryrun", "-preserve-relocs", "-Werror=all-warnings"}
NV_MODE_UNSUPPORTED = {"-ptx", "--ptx", "-cubin", "--cubin", "-fatbin", "--fatbin", "-optix-ir", "--optix-ir",
                       "-cuda", "--cuda", "-ltoir", "--ltoir", "-lto-ir"}


def parse_nvcc(args: list[str]) -> Cmd:
    cmd = Cmd()
    xlang = None
    explicit_mode = None
    i = 0
    n = len(args)

    def val(name_len_eq: str | None):
        nonlocal i
        if name_len_eq is not None:
            return name_len_eq
        i += 1
        return args[i] if i < n else ""

    while i < n:
        a = args[i]
        if not a.startswith("-") or a == "-":
            _input(cmd, a, xlang)
            i += 1
            continue
        name, eq = (a.split("=", 1) + [None])[:2] if "=" in a and a.startswith("-") else (a, None)
        # -- modes
        if a in ("-c", "--compile"):
            explicit_mode = explicit_mode or "compile"
        elif a in ("-dc", "--device-c", "-dw", "--device-w"):
            explicit_mode = "compile"
        elif a in ("-dlink", "--device-link"):
            explicit_mode = "dlink"
        elif a in ("-lib", "--lib"):
            explicit_mode = "lib"
        elif a in ("-E", "--preprocess"):
            explicit_mode = "E"
        elif a in ("-M", "--generate-dependencies"):
            explicit_mode = "M"
        elif a in ("-MM", "--generate-nonsystem-dependencies"):
            explicit_mode = "MM"
        elif a in ("-V", "--version", "-version"):
            explicit_mode = "version"
        elif a in NV_MODE_UNSUPPORTED:
            explicit_mode = "unsupported:" + a
        elif a in ("-v", "--verbose"):
            cmd.verbose = True
        # -- output, inputs
        elif name in ("-o", "--output-file"):
            cmd.out = val(eq)
        elif a.startswith("-o") and len(a) > 2 and not a.startswith(("-odir", "-optf")):
            cmd.out = a[2:]
        elif name in ("-x", "--x-language"):
            v = val(eq)
            xlang = {"cu": "cu", "cuda": "cu", "c++": "c++", "c": "c"}.get(v)
        # -- preprocessor
        elif name in ("-I", "--include-path", "-isystem", "--system-include", "-iquote", "-idirafter"):
            v = val(eq)
            flag = {"--include-path": "-I", "--system-include": "-isystem"}.get(name, name)
            for d in (v.split(",") if name.startswith("--") else [v]):
                cmd.incs.append((flag, d))
                cmd.cflags.append(("INC", len(cmd.incs) - 1))
        elif re.match(r"^-(I|isystem|iquote|idirafter)(?=.)", a):
            flag = re.match(r"^-(isystem|iquote|idirafter|I)", a).group(0)
            cmd.incs.append((flag, a[len(flag):]))
            cmd.cflags.append(("INC", len(cmd.incs) - 1))
        elif name in ("-D", "--define-macro"):
            v = val(eq)
            for d in (v.split(",") if name.startswith("--") else [v]):
                cmd.cflags.append("-D" + d)
        elif name in ("-U", "--undefine-macro"):
            cmd.cflags.append("-U" + val(eq))
        elif a.startswith(("-D", "-U")) and len(a) > 2:
            cmd.cflags.append(a)
        elif name in ("-include", "--pre-include"):
            cmd.cflags += ["-include", val(eq)]
        # -- dependencies
        elif a in ("-MD", "--generate-dependencies-with-compile", "-MMD", "--generate-nonsystem-dependencies-with-compile"):
            cmd.dep_flags.append("-MMD" if "MM" in a or "nonsystem" in a else "-MD")
        elif name in ("-MF", "--dependency-output"):
            cmd.dep_file = val(eq)
        elif name in ("-MT", "--dependency-target-name", "-MQ"):
            cmd.dep_flags += ["-MQ" if name == "-MQ" else "-MT", val(eq)]
        elif a in ("-MP", "--generate-dependency-targets"):
            cmd.dep_flags.append("-MP")
        # -- language / optimization
        elif name in ("-std", "--std"):
            _set_std(cmd, val(eq))
        elif name in ("-O", "--optimize") and (eq is not None or a in ("-O", "--optimize")):
            cmd.cflags.append("-O" + val(eq))
        elif re.match(r"^-O[0-3sgz]?$|^-Ofast$", a):
            cmd.cflags.append(a)
        elif a in ("-g", "--debug", "-g3", "-g0", "-ggdb"):
            cmd.cflags.append("-g" if a == "--debug" else a)
        elif a in ("--use_fast_math", "-use_fast_math", "--use-fast-math", "-use-fast-math"):
            cmd.fast_math = True
        elif name in ("-fmad", "--fmad"):
            cmd.no_fmad = val(eq).lower() in ("false", "0")
        elif name in ("-rdc", "--relocatable-device-code"):
            val(eq)                                     # DPC++ always links device code across files
        elif name in ("-arch", "--gpu-architecture", "-code", "--gpu-code", "-gencode", "--generate-code"):
            cmd.archs += [int(x) for x in re.findall(r"(?:sm|compute|lto)_(\d+)", val(eq))]
        elif name in ("--default-stream", "-default-stream"):
            if val(eq) == "per-thread":
                warn("--default-stream per-thread is not modelled: streams keep legacy default-stream semantics")
        # -- host compiler / linker
        elif name in ("-Xcompiler", "--compiler-options", "-Xarch_host"):
            _host_flags(cmd, _split_list(val(eq)))
        elif name in ("-Xlinker", "--linker-options"):
            for x in _split_list(val(eq)):
                cmd.items += ["-Xlinker", x]
        elif name in ("-L", "--library-path"):
            cmd.items.append("-L" + val(eq))
        elif name in ("-l", "--library"):
            for lib in val(eq).split(","):
                if not CUDA_LIB_RE.match(lib):
                    cmd.items.append("-l" + lib)
        elif a.startswith("-L") and len(a) > 2:
            cmd.items.append(a)
        elif a.startswith("-l") and len(a) > 2 and not a.startswith(("-lib", "-lineinfo", "-link", "-lto")):
            if not CUDA_LIB_RE.match(a[2:]):
                cmd.items.append(a)
        elif a in ("-shared", "--shared"):
            cmd.shared = True
            cmd.items.append("-shared")
        elif a.startswith("-Wl,") or a in ("-pthread", "-rdynamic", "-static-libstdc++", "-static-libgcc"):
            (cmd.items if a.startswith("-Wl,") or a == "-rdynamic" else cmd.cflags).append(a)
        # -- ignored nvcc options
        elif name in ("-Werror", "--Werror"):
            if eq is None and i + 1 < n and re.match(r"^(all-warnings|cross-execution-space-call|reorder|"
                                                     r"default-stream-launch|missing-launch-bounds|"
                                                     r"ext-lambda-captures-this|deprecated-declarations)(,|$)",
                                                     args[i + 1]):
                i += 1
        elif name in NV_VALUE:
            if eq is None:
                i += 1
        elif a in NV_FLAG or name in NV_FLAG:
            if a in ("-w", "--disable-warnings"):
                cmd.cflags.append("-w")
        elif a.startswith(("-f", "-W", "-m")) and not a.startswith(("-Werror", "-fmad", "-ftz")):
            cmd.cflags.append(a)                       # gcc flags nvcc forwards to the host compiler
        else:
            warn(f"ignoring unknown nvcc option '{a}'")
        i += 1

    mode = explicit_mode
    if mode is None:
        mode = "link"
    cmd.action = mode
    return cmd


def _split_list(v: str) -> list[str]:
    """nvcc's comma-separated option lists ("-Xcompiler -fPIC,-Wall"); quotes group."""
    out, cur, q = [], "", None
    for ch in v:
        if q:
            if ch == q:
                q = None
            else:
                cur += ch
        elif ch in "\"'":
            q = ch
        elif ch == ",":
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    joined = []
    for x in out:                       # "-Xcompiler -Wl,--as-needed": nvcc splits it, keep it whole
        if joined and joined[-1].strip() == "-Wl":
            joined[-1] = "-Wl," + x
        else:
            joined.append(x)
    res = []
    for x in joined:
        res += shlex.split(x) if " " in x.strip() else ([x.strip()] if x.strip() else [])
    return res


def _input(cmd: Cmd, a: str, xlang: str | None) -> None:
    suf = Path(a).suffix.lower()
    lang = lang_of(a)
    if xlang and suf not in OBJ_EXT and suf not in DEV_EXT:
        lang = xlang
    if lang:
        if not os.path.exists(a):
            cmd.stray.append(a)
        cmd.sources.append((a, lang))
        cmd.items.append(("SRC", len(cmd.sources) - 1))
    elif suf in DEV_EXT:
        warn(f"ignoring device file '{a}' (no PTX/cubin with SYCL)")
    elif suf in OBJ_EXT or re.search(r"\.so(\.\d+)+$", a) or os.path.isfile(a):
        if not _cuda_lib_file(a):
            cmd.items.append(a)
    else:
        cmd.stray.append(a)


def _cuda_lib_file(a: str) -> bool:
    return bool(CUDA_FILE_RE.search(a)) or tk.is_stub_path(a)


def parse_cxx(args: list[str]) -> Cmd:
    """g++/clang++ command line: flags are kept as they are."""
    cmd = Cmd()
    xlang = None
    mode = None
    takes = {"-o", "-I", "-D", "-U", "-include", "-isystem", "-iquote", "-idirafter", "-MF", "-MT", "-MQ", "-x",
             "-L", "-l", "-Xlinker", "-Xclang", "-Xarch_host", "-Xarch_device", "-target", "-B", "-T", "-u", "-e",
             "-imacros", "-isysroot", "--sysroot", "-arch", "-z", "-Xassembler", "-Xpreprocessor", "-MJ",
             "-iprefix", "-iwithprefix", "-iwithprefixbefore", "-dumpbase", "-dumpdir"}
    i, n = 0, len(args)
    while i < n:
        a = args[i]
        v = args[i + 1] if a in takes and i + 1 < n else None
        if a in takes:
            i += 1
        if not a.startswith("-") or a == "-":
            _input(cmd, a, xlang)
        elif a == "-c":
            mode = mode or "compile"
        elif a in ("-E", "-S", "-M", "-MM"):
            mode = a[1:]
        elif a == "-o":
            cmd.out = v
        elif a == "-x":
            xlang = {"c++": "c++", "c": "c", "cu": "cu", "cuda": "cu", "none": None}.get(v or "", None)
            if v not in ("c++", "c", "cu", "cuda", "none"):
                cmd.cflags += ["-x", v]
        elif a in ("-I", "-isystem", "-iquote", "-idirafter"):
            cmd.incs.append((a, v))
            cmd.cflags.append(("INC", len(cmd.incs) - 1))
        elif re.match(r"^-(I|isystem|iquote|idirafter)(?=.)", a):
            flag = re.match(r"^-(isystem|iquote|idirafter|I)", a).group(0)
            cmd.incs.append((flag, a[len(flag):]))
            cmd.cflags.append(("INC", len(cmd.incs) - 1))
        elif a in ("-MD", "-MMD", "-MP"):
            cmd.dep_flags.append(a)
        elif a == "-MF":
            cmd.dep_file = v
        elif a in ("-MT", "-MQ"):
            cmd.dep_flags += [a, v]
        elif a.startswith("-std="):
            _set_std(cmd, a[5:])
            if cmd.std is None and cmd.std_c is None:
                cmd.cflags.append(a)
        elif a in ("-l", "-L", "-Xlinker", "-T", "-u", "-z"):
            if not (a == "-l" and CUDA_LIB_RE.match(v or "")):
                cmd.items += [a, v]
        elif a.startswith("-l") or a.startswith("-L") or a.startswith("-Wl,") or a in (
                "-shared", "-static", "-rdynamic", "-pie", "-no-pie", "-nostdlib", "-nodefaultlibs", "-nostartfiles"):
            if a.startswith("-l") and CUDA_LIB_RE.match(a[2:]):
                pass
            elif a.startswith("-L") and tk.is_stub_path(a[2:]):
                pass
            else:
                cmd.items.append(a)
                cmd.shared |= a == "-shared"
        elif a == "-v":
            cmd.verbose = True
            cmd.cflags.append(a)
        elif a in ("--version", "-dumpversion", "-dumpmachine", "-print-search-dirs") or a.startswith("-print-"):
            mode = "passthrough"
        elif v is not None:
            cmd.cflags += [a, v]
        else:
            cmd.cflags.append(a)
        i += 1
    cmd.action = mode or "link"
    return cmd


# ---------------------------------------------------------------------------
# configuration

def syclcxx() -> str:
    return os.environ.get("CU2SYCL_SYCLCXX") or _which_real("clang++") or "clang++"


def c_compiler() -> str:
    return os.environ.get("CU2SYCL_CC") or _which_real("cc") or "cc"


def _which_real(name: str) -> str | None:
    """'name' on PATH, skipping cu2sycl shim directories."""
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if not d or (Path(d) / ".cu2sycl-shims").exists():
            continue
        p = Path(d) / name
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def targets() -> str:
    return os.environ.get("CU2SYCL_TARGET", "").strip()


def offload_arch(cmd: Cmd | None) -> str | None:
    env = os.environ.get("CU2SYCL_OFFLOAD_ARCH", "").strip()
    if env:
        return env if env.startswith("sm_") else f"sm_{env}"
    if cmd is not None and cmd.archs:
        a = f"sm_{min(cmd.archs)}"
        _record("offload-arch", a)
        return a
    return _recall("offload-arch")


def _record(key: str, value: str) -> None:
    try:
        from .cc_cache import cache_dir
        p = cache_dir() / key
        if not p.exists() or p.read_text(encoding="utf-8") != value:
            p.write_text(value, encoding="utf-8")
    except OSError:
        pass


def _recall(key: str) -> str | None:
    try:
        from .cc_cache import cache_dir
        p = cache_dir() / key
        return p.read_text(encoding="utf-8").strip() or None if p.exists() else None
    except OSError:
        return None


def cuda_path() -> str | None:
    for v in (os.environ.get("CU2SYCL_CUDA_PATH"), os.environ.get("CUDA_PATH"), os.environ.get("CUDA_HOME"),
              "/usr/local/cuda"):
        if v and os.path.isdir(v) and not tk.is_stub_path(v) and os.path.isdir(os.path.join(v, "nvvm")):
            return v
    return None


def sycl_flags(cmd: Cmd | None) -> list[str]:
    f = ["-fsycl"]
    t = targets()
    if t:
        f.append(f"-fsycl-targets={t}")
        if "nvptx64-nvidia-cuda" in t.split(","):
            arch = offload_arch(cmd)
            if arch:
                f += ["-Xsycl-target-backend=nvptx64-nvidia-cuda", f"--offload-arch={arch}"]
            cp = cuda_path()
            if cp:
                f.append(f"--cuda-path={cp}")
            f.append("-Wno-unknown-cuda-version")
    f += shlex.split(os.environ.get("CU2SYCL_SYCLFLAGS", ""))
    return f


# nvcc -use_fast_math: approximate division, square root and intrinsics, flush to zero, but
# infinities and NaNs keep their meaning (mcx tests isinf() on a focal length of -inf)
FAST_MATH = ["-Xarch_device", "-ffast-math", "-Xarch_device", "-fno-finite-math-only"]


def translator_args(cmd: Cmd) -> list[str]:
    a = []
    if cmd.fast_math:
        a.append("--use-fast-math")
    if cmd.no_fmad:
        a.append("--no-fmad")
    return a + shlex.split(os.environ.get("CU2SYCL_FLAGS", ""))


# ---------------------------------------------------------------------------
# commands

def _inc_flags(cmd: Cmd, mirror: list | None = None, drop_stub: bool = False) -> dict:
    out = {}
    for k, (flag, d) in enumerate(cmd.incs):
        fl = []
        if mirror and k < len(mirror) and mirror[k] is not None:
            fl += [flag, str(mirror[k])]
        if not (drop_stub and tk.is_stub_path(d)):
            fl += [flag, d]
        out[k] = fl
    return out


_DEBUG_RE = re.compile(r"^-g(?:[0-3]|gdb[0-3]?|dwarf(?:-\d)?|line-tables-only|line-directives-only)?$")


def _is_debug(x: str) -> bool:
    return _DEBUG_RE.match(x) is not None and x != "-g0"


def _is_openmp(x: str) -> bool:
    return x in ("-fopenmp", "-qopenmp") or x.startswith("-fopenmp=")


_HAS_OMP: bool | None = None


def sycl_has_openmp() -> bool:
    """Whether the SYCL compiler has OpenMP (its own omp.h); DPC++'s open-source
    clang has none. CU2SYCL_OPENMP=1/0 overrides."""
    global _HAS_OMP
    v = os.environ.get("CU2SYCL_OPENMP")
    if v in ("0", "1"):
        return v == "1"
    if _HAS_OMP is None:
        exe = shutil.which(syclcxx())
        root = Path(exe).resolve().parent.parent if exe else None
        _HAS_OMP = bool(root and any(root.glob("lib/clang/*/include/omp.h")))
    return _HAS_OMP


def _link_openmp(x: str) -> str:
    """At the link: the objects the C compiler built with -fopenmp need gcc's
    libgomp when the SYCL compiler has no OpenMP runtime of its own."""
    return "-lgomp" if _is_openmp(x) and not sycl_has_openmp() else x   # not -fopenmp=libgomp: rejected with -fsycl


def _cflags(cmd: Cmd, incs: dict, sycl: bool, lang: str) -> list[str]:
    out = []
    for x in cmd.cflags:
        if isinstance(x, tuple):
            out += incs[x[1]]
            continue
        if sycl:
            if x.startswith("-Werror"):
                continue
            if _is_openmp(x) and not sycl_has_openmp():
                continue        # no OpenMP in the SYCL compiler: serial host code (cu2sycl/omp_serial.hpp)
            if _is_openmp(x) or _is_debug(x) or x.startswith(("-march", "-mtune", "-mavx", "-msse", "-mfma")):
                out += ["-Xarch_host", x]       # debug info: ptxas rejects optimized device code with it
                continue
        if lang == "c" and (x.startswith("-std=") and "++" in x):
            continue
        out.append(x)
    return out


def _std_flag(cmd: Cmd, sycl: bool, lang: str) -> list[str]:
    if lang == "c":
        return [f"-std={cmd.std_c}"] if cmd.std_c else []
    n = cmd.std
    if sycl:
        n = max(n or 17, 17)
    if n is None:
        return []
    return [f"-std={'gnu' if cmd.std_gnu else 'c'}++{n}"]


def _dep(cmd: Cmd, out: str | None) -> list[str]:
    f = list(cmd.dep_flags)
    if cmd.dep_file:
        f += ["-MF", cmd.dep_file]
    return f


def _dep_path(cmd: Cmd, out: str | None) -> Path | None:
    if not any(x in ("-MD", "-MMD") for x in cmd.dep_flags):
        return None
    if cmd.dep_file:
        return Path(cmd.dep_file)
    return Path(out).with_suffix(".d") if out else None


def compile_steps(cmd: Cmd, src: str, lang: str, out: str | None, mode: str = "compile"):
    """-> (argv, Prepared | None) for one source."""
    flag = {"compile": "-c", "E": "-E", "S": "-S", "M": "-M", "MM": "-MM"}.get(mode)
    outp = ["-o", out] if out else []
    from .cli import RUNTIME_DIR, _c_uses_cuda
    from_c = lang == "c"
    if lang == "c" and _c_uses_cuda(Path(src)):
        lang = "cu"                  # calls the CUDA runtime: translated, compiled as C++ (like the CLI)
    elif lang == "c":
        # plain C: CUDA's type headers (vector_types.h, driver_types.h, ...) from C stand-ins
        incs = _inc_flags(cmd, drop_stub=True)
        return [c_compiler(), *_std_flag(cmd, False, "c"), *_cflags(cmd, incs, False, "c"), *_dep(cmd, out),
                "-idirafter", str(RUNTIME_DIR / "cu2sycl" / "c"), flag, src, *outp], None
    if tk.is_probe(src):
        incs = _inc_flags(cmd, drop_stub=True)
        return [syclcxx(), "-x", "c++", *tk.NVCC_MACROS, "-I", str(tk.PROBE_DIR), *_std_flag(cmd, False, "c++"),
                *_cflags(cmd, incs, False, "c++"), *_dep(cmd, out), *([flag] if flag else []), src,
                *outp], None
    from . import cc_cache
    dirs = [d for _, d in cmd.incs]
    prep = cc_cache.prepare(src, lang, dirs, translator_args(cmd))
    for d in prep.diags:
        if not os.environ.get("CU2SYCL_QUIET"):
            print(d, file=sys.stderr)
    if not prep.translated:
        incs = _inc_flags(cmd)
        return [syclcxx(), *_std_flag(cmd, False, "c++"), *_cflags(cmd, incs, False, "c++"), *_dep(cmd, out),
                *(["-x", "c++"] if Path(src).suffix not in CXX_EXT else []), flag, src, *outp], prep
    incs = _inc_flags(cmd, prep.inc_dirs, drop_stub=True)
    fm = FAST_MATH if cmd.fast_math else []
    if from_c:                       # C allows falling off the end of a non-void function
        fm = fm + ["-fno-strict-return"]
    fc = ["-ffp-contract=off"] if cmd.no_fmad else []
    return [syclcxx(), *sycl_flags(cmd), *_std_flag(cmd, True, "c++"), *_cflags(cmd, incs, True, "c++"),
            "-isystem", str(RUNTIME_DIR), *fm, *fc, *_dep(cmd, out), "-x", "c++", flag, str(prep.src), *outp], prep


def has_sycl(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            tail = b""
            while True:
                b = f.read(1 << 22)
                if not b:
                    return False
                chunk = tail + b
                if any(m in chunk for m in SYCL_MARKERS):
                    return True
                tail = b[-64:]
    except OSError:
        return False


def link_argv(cmd: Cmd, items: list[str], out: str | None) -> list[str]:
    keep = []
    k = 0
    while k < len(items):
        x = items[k]
        if x in ("-Xlinker", "-L", "-l", "-T", "-u", "-z") and k + 1 < len(items):
            v = items[k + 1]
            if not ((x == "-L" and tk.is_stub_path(v)) or (x == "-l" and CUDA_LIB_RE.match(v))):
                keep += [x, v]
            k += 2
            continue
        k += 1
        if x.startswith("-L") and tk.is_stub_path(x[2:]):
            continue
        if x.startswith("-l") and CUDA_LIB_RE.match(x[2:]):
            continue
        if not x.startswith("-") and _cuda_lib_file(x):
            continue
        keep.append(x)
    dev = os.environ.get("CU2SYCL_LINK_SYCL") == "1" or any(
        not x.startswith("-") and Path(x).suffix.lower() in {".o", ".obj", ".a", ".lo"} and has_sycl(x) for x in keep)
    if not dev:
        # an executable linked against a shared library built from translated
        # code needs the SYCL runtime too ('app.o -L. -lgpujpeg')
        libdirs = [keep[i + 1] for i, x in enumerate(keep[:-1]) if x == "-L"] + \
                  [x[2:] for x in keep if x.startswith("-L") and len(x) > 2]
        libs = [keep[i + 1] for i, x in enumerate(keep[:-1]) if x == "-l"] + \
               [x[2:] for x in keep if x.startswith("-l") and len(x) > 2]
        shared = [x for x in keep if not x.startswith("-") and re.search(r"\.so(\.\d+)*$", x)]
        shared += [str(Path(d) / f"lib{n}.so") for d in libdirs for n in libs if (Path(d) / f"lib{n}.so").exists()]
        dev = any(has_sycl(x) for x in shared)
    both = [_link_openmp(x) for x in cmd.cflags if isinstance(x, str) and LINK_TOO.match(x)]
    keep = [_link_openmp(x) for x in keep if not (dev and _is_debug(x))]   # device code built at the link
    argv = [syclcxx()]
    if dev:
        argv += sycl_flags(cmd)
        if cmd.fast_math:
            argv += FAST_MATH
    argv += both + keep
    if out:
        argv += ["-o", out]
    return argv


def run(argv: list[str], verbose: bool) -> int:
    dry = os.environ.get("CU2SYCL_DRYRUN") == "1"
    if verbose or dry or os.environ.get("CU2SYCL_VERBOSE"):
        print("#$ " + " ".join(shlex.quote(x) for x in argv), file=sys.stderr)
    if dry:
        return 0
    try:
        return subprocess.run(argv).returncode
    except FileNotFoundError:
        print(f"{TOOL}: error: cannot run '{argv[0]}' (set CU2SYCL_SYCLCXX / CU2SYCL_CC)", file=sys.stderr)
        return 127


def _compile_and_fix(cmd: Cmd, src: str, lang: str, out: str | None, mode: str = "compile") -> int:
    from .cc_cache import rewrite_depfile
    if mode in ("M", "MM"):                  # dependencies only: rewrite them before they are shown
        fd, tmp = tempfile.mkstemp(suffix=".d")
        os.close(fd)
        try:
            argv, prep = compile_steps(cmd, src, lang, tmp, mode)
            rc = run(argv, cmd.verbose)
            if rc == 0 and prep is not None and prep.translated:
                rewrite_depfile(Path(tmp), prep)
            text = Path(tmp).read_text(encoding="utf-8", errors="replace")
            if out:
                Path(out).write_text(text, encoding="utf-8")
            else:
                sys.stdout.write(text)
            return rc
        finally:
            os.remove(tmp)
    argv, prep = compile_steps(cmd, src, lang, out, mode)
    rc = run(argv, cmd.verbose)
    dp = _dep_path(cmd, out)
    if rc == 0 and prep is not None and prep.translated and dp is not None:
        rewrite_depfile(dp, prep)
    return rc


def _default_obj(src: str) -> str:
    return Path(src).with_suffix(".o").name


def execute(cmd: Cmd, nvcc: bool) -> int:
    act = cmd.action
    if act.startswith("unsupported:"):
        print(f"{TOOL}: error: {act.split(':', 1)[1]} is not supported: SYCL builds have no PTX/cubin/fatbin "
              f"outputs", file=sys.stderr)
        return 1
    if nvcc and cmd.verbose:                  # nvcc -v: the toolkit layout CMake parses
        out = cmd.out or "a.out"
        sys.stderr.write(tk.verbose_lines(tk.toolkit_root(), tk.self_exe() or "c++", out))
    if cmd.stray:
        for s in cmd.stray:
            print(f"nvcc fatal   : Don't know what to do with '{s}'" if nvcc else f"{TOOL}: error: no such file: {s}",
                  file=sys.stderr)
        return 1
    if act == "dlink":                         # DPC++ links device code at the final link
        out = cmd.out or "a_dlink.o"
        with tempfile.TemporaryDirectory() as d:
            e = Path(d) / "cu2sycl_dlink.c"
            e.write_text("/* cu2sycl-cc: nvcc device link -> empty object */\n", encoding="utf-8")
            return run([c_compiler(), "-c", str(e), "-o", out, *(["-fPIC"] if "-fPIC" in cmd.cflags else [])],
                       cmd.verbose)
    if act in ("compile", "E", "S", "M", "MM"):
        if not cmd.sources:
            print(f"{TOOL}: error: no input files", file=sys.stderr)
            return 1
        if cmd.out and len(cmd.sources) > 1 and act == "compile":
            print(f"{TOOL}: error: a single input file is required when -o is given with -c", file=sys.stderr)
            return 1
        rc = 0
        for s, lang in cmd.sources:
            out = cmd.out if (cmd.out or act != "compile") else _default_obj(s)
            rc |= _compile_and_fix(cmd, s, lang, out, act)
        return rc
    if act == "lib" or act == "link":
        objs: dict = {}
        tmpd = None
        rc = 0
        for k, (s, lang) in enumerate(cmd.sources):
            if tk.is_probe(s) and act == "link":       # CMake's id probe: compile and link for the host
                argv, _ = compile_steps(cmd, s, lang, cmd.out or "a.out", "link")
                return run(argv, cmd.verbose)
            if tmpd is None:
                tmpd = tempfile.mkdtemp(prefix="cu2sycl-cc-")
            o = os.path.join(tmpd, f"{k}_{Path(s).stem}.o")
            rc |= _compile_and_fix(cmd, s, lang, o)
            objs[k] = o
        try:
            if rc:
                return rc
            items = [objs[x[1]] if isinstance(x, tuple) else x for x in cmd.items]
            if act == "lib":
                out = cmd.out or "a.a"
                if os.path.exists(out):
                    os.remove(out)
                return run(["ar", "rcs", out, *[x for x in items if not x.startswith("-")]], cmd.verbose)
            if not any(not x.startswith("-") for x in items):
                print(f"{TOOL}: error: no input files", file=sys.stderr)
                return 1
            return run(link_argv(cmd, items, cmd.out or "a.out"), cmd.verbose)
        finally:
            if tmpd:
                shutil.rmtree(tmpd, ignore_errors=True)
    return 0


# ---------------------------------------------------------------------------
# entry points

def _special(args: list[str]) -> int | None:
    if args and args[0] == "--cmake-toolchain":
        print(Path(__file__).resolve().parent / "cmake" / "cu2sycl-toolchain.cmake")
        return 0
    if args and args[0] == "--print-toolkit":
        print(tk.toolkit_root())
        return 0
    if args and args[0] == "--make-shims":
        d = Path(args[1] if len(args) > 1 else "cu2sycl-shims").resolve()
        make_shims(d)
        print(d)
        return 0
    return None


def make_shims(d: Path) -> None:
    """nvcc, g++, c++, gcc, cc -> cu2sycl drivers, for Makefiles that hard-code them
    (put the directory first in PATH; cu2sycl-cc skips it when it looks for the
    real compilers)."""
    d.mkdir(parents=True, exist_ok=True)
    (d / ".cu2sycl-shims").write_text("cu2sycl compiler shims\n", encoding="utf-8")
    for name, mode in (("nvcc", "nvcc"), ("g++", "c++"), ("c++", "c++"), ("gcc", "c"), ("cc", "c")):
        p = d / name
        p.write_text("#!/bin/sh\n" + tk._exec_line(mode) + "\n", encoding="utf-8")
        p.chmod(0o755)


def main(argv: list[str] | None = None) -> int:
    global TOOL
    args = list(sys.argv[1:] if argv is None else argv)
    mode = "nvcc"
    if args and args[0].startswith("--cu2sycl-mode="):
        mode = args.pop(0).split("=", 1)[1]
    sp = _special(args)
    if sp is not None:
        return sp
    try:
        args = expand_rsp(args)
    except Exception as e:  # noqa: BLE001 - never crash on a strange command line
        warn(f"response file: {e}")
    if mode in ("c++", "cxx", "c"):          # 'c': gcc/cc shims (queries answered by the real C compiler)
        TOOL = "cu2sycl-cxx"
        cmd = parse_cxx(args)
        if cmd.action == "passthrough" or not args:
            return run([c_compiler() if mode == "c" else syclcxx(), *args], False)
        return execute(cmd, nvcc=False)
    cmd = parse_nvcc(args)
    if cmd.action == "version":
        sys.stdout.write(tk.NVCC_VERSION_TEXT)
        return 0
    if not args:
        print("nvcc fatal   : No input files specified; use option --help for more information", file=sys.stderr)
        return 1
    return execute(cmd, nvcc=True)


def main_cxx() -> int:
    return main(["--cu2sycl-mode=c++", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
