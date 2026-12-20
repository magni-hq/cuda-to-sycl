"""What cu2sycl-cc shows build systems in place of a CUDA toolkit.

CMake identifies a CUDA compiler by running it: ``--version`` must look like
nvcc, ``nvcc -v`` prints the toolkit layout (``#$ TOP=...``, ``#$ INCLUDES=``,
``#$ LIBRARIES=`` and the host link line), and FindCUDAToolkit then looks for
cuda_runtime.h and the CUDA libraries under that root.  cu2sycl's runtime
headers implement those libraries, so the toolkit cu2sycl-cc reports is a stub:
headers that stop an untranslated compile with a clear message, empty library
archives (the drivers drop them from every link) and the directory layout CMake
checks.  It is created on first use under the user cache directory.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

CUDA_VERSION = (12, 4, 131)
NVCC_VERSION_TEXT = (
    "nvcc: NVIDIA (R) Cuda compiler driver\n"
    "Copyright (c) 2005-2024 NVIDIA Corporation\n"
    "Built on cu2sycl (CUDA -> SYCL translating driver)\n"
    f"Cuda compilation tools, release {CUDA_VERSION[0]}.{CUDA_VERSION[1]}, "
    f"V{CUDA_VERSION[0]}.{CUDA_VERSION[1]}.{CUDA_VERSION[2]}\n"
    f"Build cuda_{CUDA_VERSION[0]}.{CUDA_VERSION[1]}.r{CUDA_VERSION[0]}.{CUDA_VERSION[1]}/cu2sycl\n"
)
# the identity macros nvcc defines (CMake's compiler-id probe reads them)
NVCC_MACROS = ["-D__CUDACC__", "-D__NVCC__", f"-D__CUDACC_VER_MAJOR__={CUDA_VERSION[0]}",
               f"-D__CUDACC_VER_MINOR__={CUDA_VERSION[1]}", f"-D__CUDACC_VER_BUILD__={CUDA_VERSION[2]}"]
STUB_MARK = ".cu2sycl-stub-toolkit"
HEADERS = ["cuda.h", "cuda_runtime.h", "cuda_runtime_api.h", "device_launch_parameters.h", "cuda_fp16.h",
           "cuda_bf16.h", "cublas_v2.h", "cublas.h", "cublasLt.h", "cufft.h", "curand.h", "curand_kernel.h",
           "cusparse.h", "cusolverDn.h", "cooperative_groups.h", "nvrtc.h", "nvToolsExt.h", "cuda_profiler_api.h"]
LIBS = ["cudart", "cudart_static", "cudadevrt", "cuda", "cublas", "cublasLt", "cublas_static", "cublasLt_static",
        "culibos", "cufft", "cufft_static", "cufftw", "curand", "curand_static", "cusparse", "cusparse_static",
        "cusolver", "cusolver_static", "nvrtc", "nvToolsExt", "nvJitLink", "nppc", "nvjpeg", "OpenCL"]


def user_cache() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    return Path(base) / "cu2sycl"


def toolkit_root() -> Path:
    """The toolkit directory reported to build systems (created if missing)."""
    env = os.environ.get("CU2SYCL_TOOLKIT")
    root = Path(env) if env else user_cache() / f"toolkit-{'.'.join(map(str, CUDA_VERSION))}"
    if not (root / STUB_MARK).exists():
        make_stub_toolkit(root)
    return root.resolve()


def is_stub_path(p: str) -> bool:
    """True for a path inside a cu2sycl stub toolkit."""
    try:
        q = Path(p).resolve()
    except OSError:
        return False
    for a in [q, *q.parents]:
        if (a / STUB_MARK).exists():
            return True
    return False


def make_stub_toolkit(root: Path) -> None:
    tmp = root.with_name(root.name + f".tmp{os.getpid()}")
    for d in ("bin", "include", "lib64/stubs", "nvvm/libdevice"):
        (tmp / d).mkdir(parents=True, exist_ok=True)
    for h in HEADERS:
        (tmp / "include" / h).write_text(
            f'#error "cu2sycl: <{h}> reached the compiler untranslated: compile this file with cu2sycl-cc '
            f'(nvcc) or cu2sycl-cxx (C++), which translate it to SYCL"\n', encoding="utf-8")
    for lib in LIBS:
        for name in (f"lib{lib}.so", f"lib{lib}.a"):
            (tmp / "lib64" / name).write_bytes(b"!<arch>\n")   # an empty archive
    (tmp / "lib64" / "stubs" / "libcuda.so").write_bytes(b"!<arch>\n")
    (tmp / "nvvm" / "libdevice" / "libdevice.10.bc").write_bytes(b"")
    v = ".".join(map(str, CUDA_VERSION))
    (tmp / "version.json").write_text(json.dumps({"cuda": {"name": "CUDA SDK", "version": v},
                                                  "cuda_cudart": {"name": "CUDA Runtime (cudart)", "version": v},
                                                  "cuda_nvcc": {"name": "CUDA NVCC", "version": v}}), encoding="utf-8")
    nvcc = tmp / "bin" / "nvcc"
    nvcc.write_text("#!/bin/sh\n" + _exec_line("nvcc") + "\n", encoding="utf-8")
    nvcc.chmod(0o755)
    (tmp / STUB_MARK).write_text("cu2sycl stub CUDA toolkit\n", encoding="utf-8")
    try:
        root.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, root)
    except OSError:          # another process made it first
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def _exec_line(mode: str) -> str:
    """A shell line that runs this driver (for the stub's bin/nvcc and shims)."""
    import shlex
    exe = self_exe()
    if exe:
        return f'exec {shlex.quote(exe)} ' + (f'--cu2sycl-mode={mode} ' if mode in ("c++", "c") else "") + '"$@"'
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    return (f'PYTHONPATH={shlex.quote(pkg_parent)}${{PYTHONPATH:+:$PYTHONPATH}} exec {shlex.quote(sys.executable)} '
            f'-m cu2sycl.cc ' + (f'--cu2sycl-mode={mode} ' if mode in ("c++", "c") else "") + '"$@"')


def self_exe() -> str | None:
    """An executable that runs this driver: $CU2SYCL_SELF (set by the CMake
    wrappers), the console script that started us, or cu2sycl-cc on PATH."""
    env = os.environ.get("CU2SYCL_SELF")
    if env:
        return env
    a0 = sys.argv[0] if sys.argv else ""
    if a0 and not a0.endswith(".py") and os.path.isfile(a0) and os.access(a0, os.X_OK):
        return str(Path(a0).resolve())
    import shutil
    w = shutil.which("cu2sycl-cc")
    return w


def verbose_lines(root: Path, link_launcher: str, output: str = "a.out", arch: int = 52) -> str:
    """The '#$ ' lines of 'nvcc -v' that CMake parses (toolkit root, include and
    library directories, default architecture, host link line)."""
    t = str(root)
    libs = f'"-L{t}/lib64/stubs" "-L{t}/lib64"'
    path = os.environ.get("PATH", "")
    return "\n".join([
        "#$ _NVVM_BRANCH_=nvvm",
        "#$ _SPACE_= ",
        "#$ _CUDART_=cudart",
        f"#$ _HERE_={t}/bin",
        f"#$ _THERE_={t}/bin",
        "#$ _TARGET_SIZE_=",
        "#$ _TARGET_DIR_=",
        f"#$ TOP={t}",
        f"#$ NVVMIR_LIBRARY_DIR={t}/nvvm/libdevice",
        f"#$ LD_LIBRARY_PATH={t}/lib64",
        f"#$ PATH={t}/bin:{path}",
        f'#$ INCLUDES="-I{t}/include"  ',
        f"#$ LIBRARIES=  {libs}",
        "#$ CUDAFE_FLAGS=",
        "#$ PTXAS_FLAGS=",
        f'#$ cicc --c++17 --orig_src_file_name "cu2sycl" -arch compute_{arch} -m64 -o "cu2sycl.ptx"',
        f"#$ {link_launcher} -m64 -Wl,--start-group {libs} -lcudadevrt -lcudart_static -lrt -lpthread -ldl "
        f'-Wl,--end-group -o "{output}"',
    ]) + "\n"


PROBE_DIR = Path(__file__).resolve().parent / "cmake" / "probe"
PROBE_SOURCES = {"CMakeCUDACompilerId.cu", "CMakeCUDACompilerABI.cu"}


def is_probe(src: str) -> bool:
    """CMake's CUDA compiler-identification and ABI sources: they are compiled
    for the host with nvcc's identity macros (and a stub cuda_runtime.h for the
    ABI probe's device query, which reports no device), not translated."""
    return Path(src).name in PROBE_SOURCES
