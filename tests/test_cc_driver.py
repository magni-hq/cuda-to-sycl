"""cu2sycl-cc / cu2sycl-cxx: command-line parsing and the commands they build
(pure Python: the compilers are never run; tests/build_integration is built on
Modal by tools/modal_build_integration.py)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from cu2sycl import cc, cc_cache, cc_toolkit


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    for v in ("CU2SYCL_TARGET", "CU2SYCL_OFFLOAD_ARCH", "CU2SYCL_FLAGS", "CU2SYCL_SYCLFLAGS", "CU2SYCL_ROOT",
              "CU2SYCL_LINK_SYCL", "CU2SYCL_CUDA_PATH", "CUDA_PATH", "CUDA_HOME", "CU2SYCL_SELF", "CU2SYCL_DRYRUN"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("CU2SYCL_SYCLCXX", "sycl-cxx")
    monkeypatch.setenv("CU2SYCL_CC", "c-cc")
    monkeypatch.setenv("CU2SYCL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("CU2SYCL_TOOLKIT", str(tmp_path / "toolkit"))
    monkeypatch.setenv("CU2SYCL_QUIET", "1")
    cc._warned.clear()


@pytest.fixture
def proj(tmp_path, monkeypatch):
    """A small CUDA project: two .cu files, a header in include/, a C++ host
    file using CUDA, a C++ file not using it, a C file."""
    p = tmp_path / "proj"
    (p / "src").mkdir(parents=True)
    (p / "include").mkdir()
    (p / "CMakeLists.txt").write_text("project(x LANGUAGES CXX CUDA)\n")
    (p / "include" / "k.cuh").write_text("#pragma once\n#include <cuda_runtime.h>\n"
                                         "__device__ float twice(float);\nvoid run(float*, int);\n")
    (p / "src" / "a.cu").write_text('#include "k.cuh"\n__device__ float twice(float v) { return 2 * v; }\n')
    (p / "src" / "b.cu").write_text('#include "k.cuh"\n#include "table.inc"\n'
                                    "__global__ void k(float* x) { x[threadIdx.x] = twice(x[threadIdx.x]); }\n"
                                    "void run(float* x, int n) { k<<<1, n>>>(x); }\n")
    (p / "src" / "table.inc").write_text("// a table\n")
    (p / "src" / "main.cpp").write_text('#include <cuda_runtime.h>\n#include "k.cuh"\n'
                                        "int main() { float* d; cudaMalloc(&d, 4); run(d, 1); return 0; }\n")
    (p / "src" / "plain.cpp").write_text("int plain() { return 1; }\n")
    (p / "src" / "c.c").write_text("int c_fn(void) { int class = 1; return class; }\n")
    monkeypatch.chdir(tmp_path)
    return p


def nv(*a):
    return cc.parse_nvcc(list(a))


# ---------------------------------------------------------------------------
# nvcc command lines

def test_cmake_cuda_compile_line():
    c = nv("-forward-unknown-to-host-compiler", "-std=c++14", "--generate-code=arch=compute_89,code=[compute_89,sm_89]",
           "-MD", "-MT", "obj.o", "-MF", "obj.o.d", "-x", "cu", "-rdc=true", "-c", "/s/kern.cu", "-o", "obj.o")
    assert c.action == "compile" and c.out == "obj.o"
    assert c.sources == [("/s/kern.cu", "cu")]
    assert c.archs == [89, 89, 89]
    assert c.std == 14
    assert c.dep_flags == ["-MD", "-MT", "obj.o"] and c.dep_file == "obj.o.d"
    assert not cc._warned


@pytest.mark.parametrize("args,archs", [
    (["-arch=sm_80"], [80]),
    (["-arch", "sm_75"], [75]),
    (["--gpu-architecture=compute_70", "--gpu-code=sm_70,compute_70"], [70, 70, 70]),
    (["-gencode", "arch=compute_86,code=sm_86", "-gencode=arch=compute_90,code=sm_90"], [86, 86, 90, 90]),
    (["-arch=native"], []),
    (["-arch=all-major"], []),
])
def test_arch_flags(args, archs):
    assert nv(*args, "-c", "x.cu").archs == archs


def test_offload_arch_lowest_and_env(monkeypatch):
    monkeypatch.setenv("CU2SYCL_TARGET", "nvptx64-nvidia-cuda")
    c = nv("-gencode", "arch=compute_90,code=sm_90", "-gencode", "arch=compute_80,code=sm_80", "-c", "x.cu")
    f = cc.sycl_flags(c)
    assert "-fsycl-targets=nvptx64-nvidia-cuda" in f and "--offload-arch=sm_80" in f
    monkeypatch.setenv("CU2SYCL_OFFLOAD_ARCH", "89")
    assert "--offload-arch=sm_89" in cc.sycl_flags(c)
    monkeypatch.delenv("CU2SYCL_OFFLOAD_ARCH")
    # a later link without arch flags uses the recorded one
    assert "--offload-arch=sm_80" in cc.sycl_flags(nv("x.o"))


def test_spir_target_has_no_arch(monkeypatch):
    monkeypatch.setenv("CU2SYCL_TARGET", "spir64")
    f = cc.sycl_flags(nv("-arch=sm_80", "-c", "x.cu"))
    assert f == ["-fsycl", "-fsycl-targets=spir64"]
    monkeypatch.delenv("CU2SYCL_TARGET")
    assert cc.sycl_flags(None) == ["-fsycl"]


def test_preprocessor_and_misc_flags():
    c = nv("-I/a", "-I", "/b", "-isystem", "/c", "-isystem=/d", "--include-path=/e,/f", "-DX=1", "-D", "Y",
           "--define-macro=Z", "-U", "W", "-include", "pre.h", "-O3", "-g", "-G", "-lineinfo",
           "--expt-relaxed-constexpr", "--expt-extended-lambda", "-ccbin", "/usr/bin/g++", "-Werror",
           "all-warnings", "-Wno-deprecated-gpu-targets", "-maxrregcount=32", "--ptxas-options=-v",
           "-Xptxas", "-O3", "--keep", "--keep-dir", "tmp", "-c", "x.cu")
    assert c.incs == [("-I", "/a"), ("-I", "/b"), ("-isystem", "/c"), ("-isystem", "/d"), ("-I", "/e"),
                      ("-I", "/f")]
    flat = [x for x in c.cflags if isinstance(x, str)]
    assert flat == ["-DX=1", "-DY", "-DZ", "-UW", "-include", "pre.h", "-O3", "-g"]
    assert c.sources == [("x.cu", "cu")] and not cc._warned


@pytest.mark.parametrize("args,expect", [(["--optimize", "2"], "-O2"), (["-O", "1"], "-O1"), (["--optimize=3"], "-O3")])
def test_optimize_spellings(args, expect):
    assert expect in nv(*args, "-c", "x.cu").cflags


def test_xcompiler_and_xlinker():
    c = nv("-Xcompiler", "-fPIC,-Wall", "-Xcompiler=-fvisibility=hidden", "--compiler-options", "'-O3 -march=native'",
           "-Xcompiler", "-fopenmp,-Wl,--as-needed", "-Xlinker", "-rpath,/opt/lib", "--linker-options=--no-undefined",
           "a.o", "-o", "app")
    flat = [x for x in c.cflags if isinstance(x, str)]
    assert flat == ["-fPIC", "-Wall", "-fvisibility=hidden", "-O3", "-march=native", "-fopenmp"]
    assert c.items == ["-Wl,--as-needed", "-Xlinker", "-rpath", "-Xlinker", "/opt/lib", "-Xlinker", "--no-undefined",
                       "a.o"]


def test_cuda_libraries_dropped():
    c = nv("a.o", "-lcublas", "-lcudart", "-l", "cufft", "--library=curand,m", "-lfoo", "-L/opt/lib",
           "-lcublasLt", "-lnvToolsExt", "-o", "app")
    assert c.items == ["a.o", "-lm", "-lfoo", "-L/opt/lib"] and c.action == "link"


@pytest.mark.parametrize("flag,action", [("-c", "compile"), ("-dc", "compile"), ("--device-c", "compile"),
                                         ("-dlink", "dlink"), ("--device-link", "dlink"), ("-lib", "lib"),
                                         ("-E", "E"), ("-M", "M"), ("-MM", "MM"), ("--version", "version")])
def test_modes(flag, action):
    assert nv(flag, "x.cu").action == action


def test_unsupported_mode():
    c = nv("-ptx", "x.cu")
    assert c.action.startswith("unsupported")
    assert cc.execute(c, True) == 1


def test_unknown_flags_warn_once_and_never_crash(capsys):
    c = nv("--bogus-flag", "--bogus-flag", "-qwerty=1", "-c", "x.cu", "-Xcompiler")
    err = capsys.readouterr().err
    assert err.count("ignoring unknown nvcc option '--bogus-flag'") == 1
    assert "-qwerty=1" in err
    assert c.sources == [("x.cu", "cu")]
    for junk in (["-o"], ["-x"], ["-I"], ["--options-file"], ["-gencode"], ["-Xlinker"], ["@"], ["-D"]):
        nv(*junk)


def test_fast_math_and_fmad():
    c = nv("--use_fast_math", "--fmad=false", "-c", "x.cu")
    assert c.fast_math and c.no_fmad
    assert cc.translator_args(c) == ["--use-fast-math", "--no-fmad"]
    assert nv("-use_fast_math", "-c", "x.cu").fast_math


def test_language_selection():
    c = nv("-x", "cu", "-c", "a.cpp")
    assert c.sources == [("a.cpp", "cu")]
    c = nv("a.cu", "b.cpp", "c.c", "d.o", "libe.a", "f.ptx", "-o", "app")
    assert c.sources == [("a.cu", "cu"), ("b.cpp", "c++"), ("c.c", "c")]
    assert c.items == [("SRC", 0), ("SRC", 1), ("SRC", 2), "d.o", "libe.a"]


def test_response_files(tmp_path):
    (tmp_path / "objs.rsp").write_text('a.o "b c.o"\n')
    (tmp_path / "more.rsp").write_text("-lfoo\n")
    args = cc.expand_rsp([f"@{tmp_path / 'objs.rsp'}", "--options-file", f"{tmp_path / 'more.rsp'}", "-o", "x"])
    assert args == ["a.o", "b c.o", "-lfoo", "-o", "x"]
    args = cc.expand_rsp([f"--options-file={tmp_path / 'more.rsp'},{tmp_path / 'objs.rsp'}"])
    assert args == ["-lfoo", "a.o", "b c.o"]


def test_dependency_flags():
    c = nv("-MD", "-MF", "x.d", "-MT", "x.o", "-MP", "-c", "x.cu", "-o", "x.o")
    assert c.dep_flags == ["-MD", "-MT", "x.o", "-MP"] and c.dep_file == "x.d"
    assert cc._dep_path(c, "x.o") == Path("x.d")
    c = nv("-MMD", "-c", "x.cu", "-o", "o/x.o")
    assert cc._dep_path(c, "o/x.o") == Path("o/x.d")


def test_version_banner(capsys):
    assert cc.main(["--version"]) == 0
    out = capsys.readouterr().out
    assert "nvcc: NVIDIA (R) Cuda compiler driver" in out
    assert "Cuda compilation tools, release 12.4, V12.4.131" in out


def test_special_options(capsys, tmp_path):
    assert cc.main(["--cmake-toolchain"]) == 0
    tc = Path(capsys.readouterr().out.strip())
    assert tc.name == "cu2sycl-toolchain.cmake" and tc.is_file()
    text = tc.read_text()
    assert "CMAKE_CUDA_COMPILER" in text and "CMAKE_CXX_COMPILER" in text and "CMAKE_C_COMPILER" in text
    assert cc.main(["--print-toolkit"]) == 0
    root = Path(capsys.readouterr().out.strip())
    assert (root / "include" / "cuda_runtime.h").is_file() and (root / "nvvm" / "libdevice").is_dir()
    assert (root / "lib64" / "libcudart.so").read_bytes() == b"!<arch>\n"
    assert cc.main(["--make-shims", str(tmp_path / "shims")]) == 0
    for n in ("nvcc", "g++", "c++", "gcc", "cc", ".cu2sycl-shims"):
        assert (tmp_path / "shims" / n).is_file()
    assert "--cu2sycl-mode=c++" in (tmp_path / "shims" / "g++").read_text()
    assert "--cu2sycl-mode=c " in (tmp_path / "shims" / "gcc").read_text()


# ---------------------------------------------------------------------------
# commands

def test_openmp_is_dropped_when_the_sycl_compiler_has_none(proj, monkeypatch):
    monkeypatch.setenv("CU2SYCL_OPENMP", "0")
    c = nv("-Xcompiler", "-fopenmp", "-c", str(proj / "src" / "b.cu"), "-o", "b.o")
    argv, _ = cc.compile_steps(c, *c.sources[0], c.out)
    assert "-fopenmp" not in argv                     # host code serial (cu2sycl/omp_serial.hpp)
    c = nv("-Xcompiler", "-fopenmp", "-c", str(proj / "src" / "c.c"), "-o", "c.o")
    assert "-fopenmp" in cc.compile_steps(c, *c.sources[0], c.out)[0]   # the C compiler keeps it
    c = cc.parse_cxx(["a.o", "-fopenmp", "-o", "app"])
    argv = cc.link_argv(c, c.items, "app")
    assert "-lgomp" in argv and not any(a.startswith("-fopenmp") for a in argv)


def test_debug_info_is_host_only_in_sycl_compiles(proj):
    c = nv("-g", "-lineinfo", "-O2", "-c", str(proj / "src" / "b.cu"), "-o", "b.o")
    argv, _ = cc.compile_steps(c, *c.sources[0], c.out)
    assert argv[argv.index("-g") - 1] == "-Xarch_host"      # ptxas: "Optimized debugging not supported"
    c = nv("-g", "-c", str(proj / "src" / "c.c"), "-o", "c.o")
    argv, _ = cc.compile_steps(c, *c.sources[0], c.out)
    assert "-g" in argv and "-Xarch_host" not in argv        # the C compiler keeps it as it is


def test_cu_compile_translates_the_project(proj, monkeypatch):
    monkeypatch.setenv("CU2SYCL_TARGET", "nvptx64-nvidia-cuda")
    monkeypatch.setenv("CU2SYCL_OPENMP", "1")
    c = nv("-std=c++14", "-arch=sm_89", "-I", str(proj / "include"), "-isystem", str(cc_toolkit.toolkit_root() / "include"),
           "-Xcompiler", "-fopenmp,-Werror", "-MD", "-MF", "b.d", "-c", str(proj / "src" / "b.cu"), "-o", "b.o")
    argv, prep = cc.compile_steps(c, *c.sources[0], c.out)
    assert argv[0] == "sycl-cxx" and "-fsycl" in argv and "--offload-arch=sm_89" in argv
    assert "-std=c++17" in argv and "-Werror" not in argv
    assert argv[argv.index("-fopenmp") - 1] == "-Xarch_host"
    assert str(cc_toolkit.toolkit_root() / "include") not in argv          # stub headers never reach the compiler
    src = Path(argv[argv.index("-c") + 1])
    assert src == prep.src and src.name == "b.cpp" and "sycl" in src.read_text()
    tree = prep.tree
    # the mirror include dir comes before the original one
    i = argv.index(str(tree / "include"))
    assert argv[i + 2] == str(proj / "include")
    assert (tree / "include" / "k.hpp").is_file()
    assert (tree / "src" / "table.inc").is_file()                           # untranslated include copied
    assert prep.back["include/k.hpp"] == str((proj / "include" / "k.cuh").resolve())
    # the whole project was translated once: a second unit reuses it
    c2 = nv("-I", str(proj / "include"), "-c", str(proj / "src" / "a.cu"), "-o", "a.o")
    _, prep2 = cc.compile_steps(c2, *c2.sources[0], c2.out)
    assert prep2.tree == tree
    assert "SYCL_EXTERNAL" in (tree / "src" / "a.cpp").read_text()           # whole-program fact
    assert len(list((proj.parent / "cache").glob("p-*"))) == 1


def test_project_cache_key_follows_content(proj):
    c = nv("-I", str(proj / "include"), "-c", str(proj / "src" / "b.cu"))
    _, p1 = cc.compile_steps(c, *c.sources[0], "b.o")
    (proj / "include" / "k.cuh").write_text((proj / "include" / "k.cuh").read_text() + "// edit\n")
    _, p2 = cc.compile_steps(c, *c.sources[0], "b.o")
    assert p1.tree != p2.tree
    c = nv("--use_fast_math", "-I", str(proj / "include"), "-c", str(proj / "src" / "b.cu"))
    argv, p3 = cc.compile_steps(c, *c.sources[0], "b.o")
    assert p3.tree not in (p1.tree, p2.tree)
    assert "-ffast-math" in argv and "-fno-finite-math-only" in argv     # isinf / isnan keep working


def test_cpp_host_file(proj):
    c = cc.parse_cxx(["-O2", "-I" + str(proj / "include"), "-fno-strict-aliasing", "-c", str(proj / "src" / "main.cpp"),
                      "-o", "main.o"])
    argv, prep = cc.compile_steps(c, *c.sources[0], c.out)
    assert prep.translated and "-fsycl" in argv and "-fno-strict-aliasing" in argv
    assert Path(argv[argv.index("-c") + 1]).name == "main.cpp" and "cu2sycl" in prep.src.read_text()
    c = cc.parse_cxx(["-O2", "-std=gnu++14", "-c", str(proj / "src" / "plain.cpp"), "-o", "plain.o"])
    argv, prep = cc.compile_steps(c, *c.sources[0], c.out)
    assert not prep.translated and "-fsycl" not in argv
    assert argv == ["sycl-cxx", "-std=gnu++14", "-O2", "-c", str(proj / "src" / "plain.cpp"), "-o", "plain.o"]


def test_cpp_outside_project_is_checked_for_cuda(tmp_path, monkeypatch):
    d = tmp_path / "gen"
    d.mkdir()
    (d / "probe.cpp").write_text("int main() { return 0; }\n")
    (d / "uses.cpp").write_text('#include "h.h"\nint main() { void* p; cudaMalloc(&p, 4); }\n')
    (d / "h.h").write_text("#include <cuda_runtime.h>\n")
    monkeypatch.setenv("CU2SYCL_ROOT", str(tmp_path / "elsewhere"))
    assert not cc_cache.prepare(str(d / "probe.cpp"), "c++", [], []).translated
    p = cc_cache.prepare(str(d / "uses.cpp"), "c++", [], [])
    assert p.translated and p.src.name == "uses.cpp" and p.src != (d / "uses.cpp")


def test_c_goes_to_the_c_compiler(proj):
    c = nv("-std=c++17", "-Xcompiler", "-fPIC", "-I", str(proj / "include"), "-c", str(proj / "src" / "c.c"), "-o", "c.o")
    argv, prep = cc.compile_steps(c, *c.sources[0], c.out)
    assert prep is None and argv[0] == "c-cc"
    assert not any(a.startswith("-std=c++") for a in argv)
    assert argv[-4:] == ["-c", str(proj / "src" / "c.c"), "-o", "c.o"]
    c = cc.parse_cxx(["-std=c99", "-c", "x.c"])
    assert cc.compile_steps(c, *c.sources[0], "x.o")[0][:2] == ["c-cc", "-std=c99"]


def test_plain_c_sees_c_stand_ins_for_cuda_type_headers(proj):
    c = nv("-c", str(proj / "src" / "c.c"), "-o", "c.o")
    argv, _ = cc.compile_steps(c, *c.sources[0], c.out)
    d = argv[argv.index("-idirafter") + 1]
    for h in ("vector_types.h", "driver_types.h", "cuda_runtime.h", "vector_functions.h"):
        assert (Path(d) / h).is_file()
    assert "dim3;" in (Path(d) / "vector_types.h").read_text()


def test_c_calling_cuda_is_translated_as_cxx(proj):
    (proj / "src" / "host.c").write_text('#include <cuda_runtime.h>\n#include <stdlib.h>\n'
                                         "int alloc(float **d) { return cudaMalloc((void **)d, 4); }\n")
    c = nv("-c", str(proj / "src" / "host.c"), "-o", "host.o")
    argv, prep = cc.compile_steps(c, *c.sources[0], c.out)
    assert prep is not None and prep.translated and argv[0] != "c-cc"
    assert argv[argv.index("-x") + 1] == "c++" and any(a.startswith("-std=c++") for a in argv)
    assert "-fno-strict-return" in argv        # C allows falling off a non-void function


def test_link(tmp_path, monkeypatch):
    monkeypatch.setenv("CU2SYCL_TARGET", "nvptx64-nvidia-cuda")
    monkeypatch.setenv("CU2SYCL_OFFLOAD_ARCH", "sm_89")
    host = tmp_path / "host.o"
    host.write_bytes(b"\x7fELF plain")
    dev = tmp_path / "libk.a"
    dev.write_bytes(b"!<arch>\n...__CLANG_OFFLOAD_BUNDLE__...")
    stub = cc_toolkit.toolkit_root()
    c = cc.parse_cxx([str(host), "-o", "app", f"-L{stub}/lib64", f"-Wl,-rpath,{stub}/lib64", str(dev),
                      f"{stub}/lib64/libcudart.so", "/usr/local/cuda/lib64/libcublas.so", "-lcudadevrt",
                      "-lcudart_static", "-lrt", "-lpthread", "-pthread"])
    argv = cc.link_argv(c, [x for x in c.items if isinstance(x, str)], c.out)
    assert argv[:2] == ["sycl-cxx", "-fsycl"] and "--offload-arch=sm_89" in argv
    assert str(dev) in argv and str(host) in argv and "-lrt" in argv and "-pthread" in argv
    assert not any("cudart" in a or "cublas" in a or a == f"-L{stub}/lib64" for a in argv)
    c = cc.parse_cxx([str(host), "-o", "app2"])
    assert cc.link_argv(c, [str(host)], "app2") == ["sycl-cxx", str(host), "-o", "app2"]


def test_execute_dlink_lib_and_compile_link(proj, monkeypatch):
    calls = []
    monkeypatch.setattr(cc, "run", lambda argv, verbose: calls.append(argv) or 0)
    assert cc.execute(nv("-Xcompiler=-fPIC", "-shared", "-dlink", "a.o", "b.o", "-o", "dlink.o", "-lcudadevrt"), True) == 0
    assert calls[-1][0] == "c-cc" and calls[-1][-3:] == ["-o", "dlink.o", "-fPIC"]
    assert cc.execute(nv("-lib", "a.o", "b.o", "-o", "libx.a"), True) == 0
    assert calls[-1] == ["ar", "rcs", "libx.a", "a.o", "b.o"]
    calls.clear()
    c = nv("-I", str(proj / "include"), str(proj / "src" / "a.cu"), str(proj / "src" / "b.cu"),
           str(proj / "src" / "main.cpp"), "-o", "app", "-lcublas")
    assert cc.execute(c, True) == 0
    assert len(calls) == 4 and all("-fsycl" in x for x in calls[:3])
    assert calls[3][-2:] == ["-o", "app"] and "-lcublas" not in calls[3]


def test_depfile_rewrite(proj, tmp_path):
    c = nv("-I", str(proj / "include"), "-c", str(proj / "src" / "b.cu"))
    _, prep = cc.compile_steps(c, *c.sources[0], "b.o")
    t = prep.tree
    d = tmp_path / "b.d"
    d.write_text(f"b.o: {t / 'src' / 'b.cpp'} \\\n  {t / 'include' / 'k.hpp'} {t / 'src' / 'table.inc'} \\\n"
                 f"  /usr/include/stdio.h\n{t / 'include' / 'k.hpp'}:\n")
    cc_cache.rewrite_depfile(d, prep)
    text = d.read_text()
    assert str(t) not in text
    assert str((proj / "src" / "b.cu").resolve()) in text and str((proj / "include" / "k.cuh").resolve()) in text
    assert str((proj / "src" / "table.inc").resolve()) in text and "/usr/include/stdio.h" in text
    assert text.rstrip().endswith(str((proj / "include" / "k.cuh").resolve()) + ":")


def test_cmake_probes(tmp_path, capsys, monkeypatch):
    calls = []
    monkeypatch.setattr(cc, "run", lambda argv, verbose: calls.append(argv) or 0)
    idf = tmp_path / "CMakeCUDACompilerId.cu"
    idf.write_text("int main() {}\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CU2SYCL_SELF", "/opt/bin/nvcc-wrapper")
    assert cc.main(["--keep", "--keep-dir", "tmp", "-v", str(idf)]) == 0
    argv = calls[-1]
    assert argv[0] == "sycl-cxx" and "-D__NVCC__" in argv and "-D__CUDACC_VER_MAJOR__=12" in argv
    assert "-fsycl" not in argv and argv[-2:] == ["-o", "a.out"] and str(cc_toolkit.PROBE_DIR) in argv
    err = capsys.readouterr().err
    root = cc_toolkit.toolkit_root()
    assert f"#$ TOP={root}" in err and "-arch compute_52" in err
    libs = err.split("#$ LIBRARIES=")[1].split("\n")[0].strip()
    link = [ln for ln in err.splitlines() if ln.startswith("#$ /opt/bin/nvcc-wrapper")][0]
    assert libs in link and "-lcudart_static" in link
    # 'nvcc -v __cmake_determine_cuda': the layout, then nvcc's complaint
    assert cc.main(["-v", "__cmake_determine_cuda"]) == 1
    err = capsys.readouterr().err
    assert f"#$ NVVMIR_LIBRARY_DIR={root}/nvvm/libdevice" in err and "Don't know what to do" in err
    abi = tmp_path / "CMakeCUDACompilerABI.cu"
    abi.write_text("int main() {}\n")
    assert cc.main(["-Xcompiler=-v", "-x", "cu", "-c", str(abi), "-o", "abi.o"]) == 0
    assert calls[-1][-4:] == ["-c", str(abi), "-o", "abi.o"] and "-v" in calls[-1]


def test_find_root(tmp_path, monkeypatch):
    p = tmp_path / "top"
    (p / "lib" / "src").mkdir(parents=True)
    (p / "CMakeLists.txt").write_text("")
    (p / "lib" / "CMakeLists.txt").write_text("")
    f = p / "lib" / "src" / "x.cu"
    f.write_text("")
    monkeypatch.chdir(tmp_path)
    assert cc_cache.find_root(f.resolve()) == p.resolve()
    monkeypatch.chdir(p / "lib")                    # make in a project directory
    (p / "lib" / "Makefile").write_text("")
    assert cc_cache.find_root(f.resolve()) == (p / "lib").resolve()
    monkeypatch.setenv("CU2SYCL_ROOT", str(tmp_path))
    assert cc_cache.find_root(f.resolve()) == tmp_path.resolve()


def test_build_trees_are_not_project_sources(proj):
    b = proj / "build"
    (b / "CMakeFiles" / "x").mkdir(parents=True)
    (b / "CMakeCache.txt").write_text("")
    (b / "gen.cu").write_text("__global__ void g() {}\n")
    (proj / ".hidden").mkdir()
    (proj / ".hidden" / "h.cu").write_text("")
    files = {f.name for f in cc_cache.project_files(proj.resolve())}
    assert files == {"k.cuh", "a.cu", "b.cu", "main.cpp", "plain.cpp"}
    assert cc_cache.in_build_tree((b / "gen.cu").resolve(), proj.resolve())
    # a generated .cu in the build tree is translated on its own
    p = cc_cache.prepare(str(b / "gen.cu"), "cu", [], [])
    assert p.translated and p.src.name == "gen.cpp" and "/u-" in p.src.as_posix()


def test_cxx_mode_passthrough(monkeypatch):
    calls = []
    monkeypatch.setattr(cc, "run", lambda argv, verbose: calls.append(argv) or 0)
    assert cc.main(["--cu2sycl-mode=c++", "--version"]) == 0
    assert calls[-1] == ["sycl-cxx", "--version"]
    c = cc.parse_cxx(["-Wall", "-x", "c++", "-fsanitize=address", "-MD", "-c", "y.cxx", "-o", "y.o"])
    assert c.action == "compile" and c.sources == [("y.cxx", "c++")]
    assert c.cflags == ["-Wall", "-fsanitize=address"] and c.dep_flags == ["-MD"]


def test_link_against_a_shared_library_built_from_translated_code(tmp_path, monkeypatch):
    monkeypatch.delenv("CU2SYCL_TARGET", raising=False)
    host = tmp_path / "app.o"
    host.write_bytes(b"\x7fELF plain host object")
    lib = tmp_path / "libgpujpeg.so"
    lib.write_bytes(b"\x7fELF ... _ZN4sycl3_V15queue6memcpyEPvPKvm ...")
    c = cc.parse_cxx([str(host), "-o", "app", f"-L{tmp_path}", "-lgpujpeg"])
    argv = cc.link_argv(c, [x for x in c.items if isinstance(x, str)], c.out)
    assert "-fsycl" in argv                                   # the SYCL runtime comes with the link
    plain = tmp_path / "libplain.so"
    plain.write_bytes(b"\x7fELF plain shared library")
    c = cc.parse_cxx([str(host), "-o", "app2", f"-L{tmp_path}", "-lplain"])
    assert "-fsycl" not in cc.link_argv(c, [x for x in c.items if isinstance(x, str)], c.out)
