# Using cu2sycl

This page covers the command-line translator, the build drivers that let a CUDA
project's own CMake or Make build produce a SYCL program, the environment variables,
and notes for each target. The architecture and the meaning of each semantic switch
are in [DESIGN.md](DESIGN.md).

## Requirements

- **Python 3.10 or newer.** cu2sycl is pure Python with no dependencies. It needs no
  CUDA headers and no Clang installation to translate.
- **A SYCL 2020 compiler** to build the output:
  - Intel GPUs and CPUs: Intel oneAPI DPC++/C++ (`icpx -fsycl`).
  - NVIDIA GPUs: open-source DPC++ (`clang++ -fsycl`) built with its CUDA backend, plus
    a CUDA toolkit installation for the NVIDIA target. The published benchmarks use
    DPC++ 7.2 and CUDA 12.9.
- **Optional:** oneMKL (or oneMath). cu2sycl's cuBLAS replacement has its own SYCL
  GEMM kernels. Defining `CU2SYCL_USE_ONEMKL` (or `CU2SYCL_USE_ONEMATH`) and linking
  the library sends supported GEMMs to it instead, which is much faster on Intel GPUs
  (see [intel_arc.md](../bench/results/intel_arc.md)).

Install from a checkout:

```bash
pip install -e .          # installs cu2sycl, cu2sycl-cc and cu2sycl-cxx
```

## The translator: `cu2sycl`

```bash
cu2sycl src/ -o sycl_out           # translate a project: every .cu/.cuh, analysed together
cu2sycl kernel.cu --stdout         # print the translation of one file
cu2sycl src/ -o sycl_out --report report.json   # also write a JSON migration report
```

Give it the whole project (directories or files) in one call: device functions,
`__constant__` symbols and kernels used across files are analysed together. The output
directory mirrors the inputs (`.cu` becomes `.cpp`, `.cuh` becomes `.hpp`), and the
runtime headers are copied to `sycl_out/include/cu2sycl/`. Build with that directory on
the include path.

Diagnostics are printed as `file:line: level: [CODE] message` and, unless
`--no-comments`, also left as comments in the output. `--report` writes the same
diagnostics, the list of files and the translation time as JSON.

### Options

Output of `cu2sycl --help`:

```
usage: cu2sycl [-h] [-o OUT] [-I DIR] [--stdout]
               [--index-type {faithful,native}] [--warp {faithful,fast}]
               [--shared {accessor,group-local}] [--no-peephole]
               [--no-nd-inference] [--no-comments] [--no-unroll] [--no-fmad]
               [--no-inline] [--no-ldg] [--plain-launch] [--cuda-arch N]
               [--use-fast-math] [--sub-group-size N]
               [--warp-size-symbol NAME] [--report REPORT] [--no-runtime] [-q]
               [--version]
               inputs [inputs ...]

Translate CUDA sources to SYCL 2020.

positional arguments:
  inputs                .cu/.cuh files or directories

options:
  -h, --help            show this help message and exit
  -o OUT, --out OUT     output directory (default: sycl_out)
  -I DIR, --include-dir DIR
                        include directory of the CUDA build: headers the
                        inputs include from it are translated too and written
                        next to the output (repeatable)
  --stdout              print the translation of a single file
  --index-type {faithful,native}
                        faithful: thread indices are 32-bit unsigned like
                        CUDA; native: size_t
  --warp {faithful,fast}
                        faithful: CUDA-exact out-of-range shuffle semantics;
                        fast: raw SYCL group ops
  --shared {accessor,group-local}
                        __shared__ arrays: group_local_memory (static work-
                        group memory, DPC++; default) or local_accessor
                        hoisted to the launch (portable SYCL 2020)
  --no-peephole         disable global-id idiom recognition
  --no-nd-inference     always use 3-D nd_items
  --no-comments         do not emit diagnostic comments
  --no-unroll           do not add nvcc-like '#pragma unroll' hints (constant
                        loops over per-thread arrays, small run-time loops)
  --no-fmad             no FMA contraction across statements (nvcc
                        --fmad=false)
  --no-inline           leave inlining of __device__ functions to the SYCL
                        compiler
  --no-ldg              do not read kernel 'const T* __restrict__' parameters
                        through the read-only cache
  --plain-launch        emit q.parallel_for/q.submit/q.memcpy instead of the
                        event-free cu2sycl::launch wrappers
  --cuda-arch N         CUDA arch (e.g. 800 = sm_80) that __CUDA_ARCH__
                        resolves to in device code; it stays undefined on the
                        host (default: 800)
  --use-fast-math       like nvcc -use_fast_math: expf, logf, powf, sinf, ...
                        and sqrtf become their fast intrinsic versions
                        (sycl::native::*); build with -ffp-contract=fast to
                        match nvcc's fast-math contraction. Do not add -fgpu-
                        flush-denormals-to-zero: unlike nvcc's --ftz (f32
                        only) it also flushes fp16 subnormals on NVPTX
  --sub-group-size N    run kernels written generically in the warp size (they
                        use warpSize or a --warp-size-symbol for every lane-
                        width-dependent construct) with N-lane sub-groups
                        instead of 32; other kernels keep 32 (a note says why)
  --warp-size-symbol NAME
                        a macro or constexpr function of the project that
                        names the warp size (repeatable); with --sub-group-
                        size it becomes N in the kernels that switch
  --report REPORT       write a JSON migration report to this file
  --no-runtime          do not copy cu2sycl/runtime.hpp to the output
  -q, --quiet
  --version             show program's version number and exit
```

The defaults reproduce CUDA's semantics. `--shared accessor` gives fully portable
SYCL 2020 shared memory (the default uses DPC++'s `group_local_memory` extension).
`--warp fast --index-type native` trades exact CUDA corner cases for raw SYCL
operations.

## Build integration: `cu2sycl-cc`, `cu2sycl-cxx`, CMake, Make

`cu2sycl-cc` is a compiler driver that takes nvcc command lines and builds the SYCL
translation. `cu2sycl-cxx` does the same for g++-style command lines, because the C++
files of a CUDA project call the CUDA runtime too. The project's own build files stay
unchanged. The integration is tested on Linux (the CMake wrappers are POSIX shell
scripts).

- A `.cu` file (or any file after `-x cu`) is translated and compiled by the SYCL
  compiler. A `.cpp` file is translated only when it, or a project header it includes,
  uses CUDA. A `.c` file goes to the C compiler.
- The first compile translates the whole project once, so cross-file facts
  (`SYCL_EXTERNAL` device functions, `extern __constant__`) are right under
  `-rdc`/separable compilation. The translation is cached by content and options, and
  every other compile reuses it. Dependency files point at the original sources, so
  editing a header rebuilds the files that include it.
- Links use the SYCL compiler, adding `-fsycl` when an input holds SYCL code. CUDA
  libraries (`-lcudart`, `-lcublas`, `CUDA::cufft`, ...) are dropped, because cu2sycl's
  runtime headers implement them. The device-link step (`-dlink`) writes an empty
  object, since DPC++ links device code at the final link.
- Supported nvcc flags: `-c -o -I -isystem -D -U -include -std= -O* -g -G -lineinfo -x
  -arch -code -gencode/--generate-code -rdc -dc -dlink -lib -shared --use_fast_math
  --fmad -Xcompiler -Xlinker --expt-relaxed-constexpr --expt-extended-lambda -ccbin -l
  -L -M -MM -MD -MMD -MF -MT -MP @file --options-file`. Unknown flags produce one
  warning and are dropped. Output modes such as `-ptx`, `-cubin` and `-fatbin` are not
  supported. `--version` prints an nvcc-style banner (release 12.4).
- Special options: `--cmake-toolchain` prints the path of the CMake toolchain file,
  `--print-toolkit` the root of a stub CUDA toolkit (for `CUDA_PATH`), and
  `--make-shims DIR` writes `nvcc`/`g++`/`c++` shims for Makefiles that hard-code them.

### CMake

CMake 3.20 or newer; projects that use `project(... LANGUAGES CXX CUDA)` or
`enable_language(CUDA)`, `find_package(CUDAToolkit)`, `CUDA::cudart`/`CUDA::cublas`/...
and `CUDA_SEPARABLE_COMPILATION`:

```bash
# NVIDIA
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=$(cu2sycl-cc --cmake-toolchain) \
      -DCU2SYCL_TARGET=nvptx64-nvidia-cuda -DCU2SYCL_OFFLOAD_ARCH=sm_89
# Intel (DPC++'s default spir64 target)
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=$(cu2sycl-cc --cmake-toolchain) \
      -DCU2SYCL_SYCLCXX=icpx
cmake --build build
```

The toolchain file makes `cu2sycl-cc` the CUDA compiler and `cu2sycl-cxx` the C++
compiler. It records the settings in wrapper scripts in `<build>/cu2sycl-bin`, so later
builds need no environment. CMake's nvcc probes are answered by a stub CUDA toolkit
(headers, empty library archives and the layout CMake and FindCUDAToolkit check). No
CUDA installation is needed, except for DPC++'s NVIDIA target. If
`CMAKE_CUDA_ARCHITECTURES` is set and `CU2SYCL_OFFLOAD_ARCH` is not, the first
architecture is used. Without the toolchain file,
`-DCMAKE_CUDA_COMPILER=$(which cu2sycl-cc) -DCMAKE_CXX_COMPILER=$(which cu2sycl-cxx)`
does the same, configured by the environment.

### Make

```bash
make NVCC=cu2sycl-cc CXX=cu2sycl-cxx CUDA_PATH=$(cu2sycl-cc --print-toolkit)
```

A Makefile that hard-codes `nvcc` or `g++` can be built through shims instead:

```bash
PATH=$(cu2sycl-cc --make-shims shims):$PATH make
```

### Checked how

`tests/test_cc_driver.py` unit-tests the driver. `python -m modal run
tools/modal_build_integration.py` builds and runs the projects in
`tests/build_integration/` (a CMake project with two `.cu` files under separable
compilation, a shared `__constant__` and `__device__` function, a C++ host file with
cuBLAS and a C file; and a Makefile project), each with nvcc and with cu2sycl-cc, on an
NVIDIA L4 (SYCL nvptx64) and on the SYCL CPU device.

## Environment variables

Build drivers (`cu2sycl-cc`, `cu2sycl-cxx`; also accepted as CMake cache variables by
the toolchain file):

| variable | meaning |
|---|---|
| `CU2SYCL_SYCLCXX` | SYCL compiler (default: `clang++` on `PATH`) |
| `CU2SYCL_TARGET` | `-fsycl-targets` value: `nvptx64-nvidia-cuda`, `spir64`, ... (default: none, the compiler's default target) |
| `CU2SYCL_OFFLOAD_ARCH` | `sm_XX` for the NVIDIA target (default: the lowest `sm` in `-arch`/`-gencode`) |
| `CU2SYCL_CUDA_PATH` | `--cuda-path` for the NVIDIA target (default: `$CUDA_PATH`, `$CUDA_HOME`, `/usr/local/cuda`) |
| `CU2SYCL_CC` | C compiler for `.c` inputs (default: `cc`) |
| `CU2SYCL_CACHE` | translation cache (default: `./.cu2sycl-cache`; `<build>/cu2sycl-cache` with the CMake toolchain) |
| `CU2SYCL_ROOT` | project root translated as one program (default: the directory `make` runs in, the top CMake source directory, or the git root) |
| `CU2SYCL_FLAGS` | extra translator options, e.g. `--warp fast` |
| `CU2SYCL_SYCLFLAGS` | extra SYCL compiler flags for translated sources and SYCL links |
| `CU2SYCL_PYTHON` | Python interpreter the CMake wrappers run |
| `CU2SYCL_VERBOSE=1` | print the commands run |
| `CU2SYCL_DRYRUN=1` | print the commands instead of running them (translation still happens) |

Translated programs, at run time:

| variable | meaning |
|---|---|
| `ONEAPI_DEVICE_SELECTOR` | picks the device (the runtime uses `sycl::default_selector_v`) |
| `CU2SYCL_BLAS_TC=0` | NVIDIA: use the portable GEMM kernel instead of the tensor-core one |
| `CU2SYCL_BLAS_LIB=0` | with oneMKL/oneMath compiled in, keep GEMMs on cu2sycl's own kernels |
| `CU2SYCL_LAUNCH_ERRORS=1` | print the SYCL runtime's reason when a launch is rejected |

Compile-time macros for translated programs: `CU2SYCL_USE_ONEMKL` or
`CU2SYCL_USE_ONEMATH` (route supported cuBLAS GEMMs to that library; link it, e.g.
`MKL::MKL_SYCL::BLAS` in CMake), and `CU2SYCL_LAUNCH_NO_MIN_BLOCKS` (drop the
min-blocks part of `__launch_bounds__`).

## Target notes

### NVIDIA (DPC++ CUDA backend)

```bash
clang++ -fsycl -fsycl-targets=nvptx64-nvidia-cuda \
        -Xsycl-target-backend=nvptx64-nvidia-cuda --offload-arch=sm_89 \
        -O3 -I sycl_out/include sycl_out/*.cpp -o app
```

- Inline PTX in device code is kept and compiled for NVIDIA only.
- Translate with `--cuda-arch` set to your GPU (e.g. `--cuda-arch 890`) when the code
  picks paths by `__CUDA_ARCH__`; the default is 800.
- For code built with nvcc `-use_fast_math`, translate with `--use-fast-math` and build
  with `-ffp-contract=fast`. Do not add `-fgpu-flush-denormals-to-zero`.

### Intel GPUs and CPUs

```bash
icpx -fsycl -O3 -I sycl_out/include sycl_out/*.cpp -o app
# with cuBLAS calls routed to oneMKL:
icpx -fsycl -O3 -DCU2SYCL_USE_ONEMKL -I sycl_out/include sycl_out/*.cpp -qmkl -o app
```

- The default target is `spir64` (just-in-time compiled for the device at run time).
- Kernels that use warps run with 32-lane sub-groups, which Intel GPUs support but do
  not prefer. Kernels written generically in the warp size can use 16 lanes with
  `--sub-group-size 16` (and `--warp-size-symbol` for the project's own warp-size
  macro).
- Inline PTX does not build for Intel targets.

### Build notes for every target

- **More than `INT_MAX` work-items in one launch.** DPC++ assumes by default that
  global ids fit in an `int` (`-fsycl-id-queries-fit-in-int`) and aborts a larger
  launch at run time. cu2sycl warns (`ID-RANGE-INT`) when a launch's work-item count is
  a constant above `INT_MAX` or its grid is computed from a 64-bit value. Build such
  programs with `-fno-sycl-id-queries-fit-in-int`.
- **CUDA version guards.** `CUDA_VERSION`, `CUDART_VERSION` and `__CUDACC_VER_*__` are
  not defined in the SYCL build, so `#if CUDA_VERSION >= ...` selects the older branch;
  cu2sycl warns (`VERSION-GUARD`).
- **Device and queue.** The runtime's default queue is an in-order queue on the device
  chosen by `sycl::default_selector_v`; streams are in-order queues on the same device.
  Hand-written additions can use `cu2sycl::default_queue()`.
- **`cudaFuncGetAttributes`** reports the kernel's thread limit and private memory as
  the SYCL runtime sees them. Static shared memory reads as 0, and register counts are
  estimates.
