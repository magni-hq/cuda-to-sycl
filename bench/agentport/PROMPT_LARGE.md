# Agent port prompt (large-project hold-out set, all three arms)

Every large-project port agent receives exactly the text below (PREREG
Amendment 6). `{NAME}` (an anonymous project id), `{PROG_DIR}`, `{CUDA_DIR}`,
`{OUT_DIR}`, `{LOC}`, `{CUDA_BUILD}`, `{TESTS}`, `{BUILD}`, `{COMPILE}`,
`{NCOMPILE}`, `{MINUTES}` and `{MCP}` are filled in per project and arm. The
raw arm gets the text without the `[mcp]` and `[mcpt]` blocks, the optional
MCP arm with `[mcp]` only, the translate-first arm with both (markers removed).
Nothing else is given to the agent.

---

Port the CUDA project `{NAME}` to SYCL 2020, to be compiled with Intel DPC++
(open-source intel/llvm 7.2) and run on an NVIDIA GPU through DPC++'s CUDA
backend.

**Input.** The CUDA project is in `{CUDA_DIR}` (read-only; do not modify it).
It has about {LOC} lines of CUDA/C++. With CUDA it is built (from `{CUDA_DIR}`) as

    {CUDA_BUILD}

and tested with these commands, run from the project root after building:

{TESTS}

**Output.** Write the SYCL version of the project into `{OUT_DIR}`: every
source, header, build and input file the build and the tests need (copy
unchanged host-only files and data over as they are), plus an executable
script `build_sycl.sh` at its root. The script builds every program the tests
run, at the same relative paths as the CUDA build produces them, using the
environment variables `$SYCLCXX` (the DPC++ `clang++`), `$SYCL_TARGET_FLAGS`
(`-fsycl` plus the target flags) and `$JOBS` (parallelism). CMake (3.28),
Ninja, GNU Make and Python 3 are available in the build environment; the CUDA
toolkit and CUDA libraries (cuBLAS, cuSPARSE, cuFFT, cuRAND, Thrust, CUB,
NVRTC, ...) are **not**, and neither is oneMKL. The harness will run
`bash build_sycl.sh` in `{OUT_DIR}` with
`SYCL_TARGET_FLAGS="-fsycl -fsycl-targets=nvptx64-nvidia-cuda ..."` and then
the test commands above on the GPU, and compare their results with the CUDA
build's.

**Requirements.**
- Keep the project's behaviour: the same programs, command-line arguments,
  input and output files and formats, results, verification and test outcomes
  as the CUDA build.
- Do not change algorithms, problem sizes, tolerances, the tests or the
  verification code. Port faithfully; this is not an optimisation task, but the
  port should be about as fast as the CUDA version, so use the natural SYCL
  equivalents (USM, `nd_range` kernels, `local_accessor`, sub-group operations,
  `sycl::atomic_ref`, in-order queues for streams, ...). Anything the CUDA
  version gets from a CUDA library must be implemented in SYCL / standard C++.
- Use only SYCL 2020 and standard C++17. Do not use the DPCT/SYCLomatic helper
  headers (`dpct/...`) or any CUDA headers. Select the device with the default
  selector; the device is chosen by the environment at run time.

[mcp]
**cu2sycl translator (MCP tools).** You can use the cu2sycl CUDA→SYCL
source-to-source translator through its MCP server. Call a tool with

    bash {MCP} {PROG_DIR} <tool> '<json arguments>'

(`bash {MCP} {PROG_DIR} list` prints every tool with its arguments). The tools
are `translate_project(path, out_dir, ...)` (translates a CUDA directory with
cross-file analysis and writes the SYCL tree plus the cu2sycl runtime headers
under `out_dir/include/cu2sycl/`; compile with `-Iinclude`) and
`translate_cuda(source, filename, ...)` (one source string). Paths must lie
inside `{PROG_DIR}`. You may use the translator's output as is, edit it, or
ignore it; the cu2sycl runtime headers count as SYCL 2020 code you may ship.
Tool calls do not count toward the compiler limit below.
[/mcp]
[mcpt]
**Required first step.** Start by running `translate_project` with `path` =
`{CUDA_DIR}` and `out_dir` = `{OUT_DIR}`. Then review its output and
diagnostics and fix whatever is wrong, missing or slow; keep the cu2sycl
output where it is correct. What you change is up to you.
[/mcpt]

**Rules.**
- Work only from `{CUDA_DIR}` and your own knowledge. Do not read, search or
  copy from anything else on this machine or the web: no existing port of this
  project, not the `cuda-to-sycl` / `cu2sycl` project or its files, and do not
  run SYCLomatic (`c2s`, `dpct`) or any other translation tool[mcp] other than
  the cu2sycl MCP tools above (reach cu2sycl only through them)[/mcp].
- You have a remote build machine with DPC++ 7.2 (CPU/spir64 target, 8 cores).

      bash {BUILD} {OUT_DIR}

  runs `bash build_sycl.sh` there with `SYCLCXX=clang++`,
  `SYCL_TARGET_FLAGS=-fsycl` and `JOBS=8`, and prints the lines mentioning
  errors, the end of the output and `BUILD_EXIT=<code>`. For a quick check of
  single files you can also use

      bash {COMPILE} {OUT_DIR} <flags> <sources>

  which runs `clang++ -fsycl -O2 -std=c++17 <your arguments>` in `{OUT_DIR}`
  (add `-fsyntax-only` for a quicker check). Together you may invoke these two
  **at most {NCOMPILE} times**. You cannot run the programs (there is no GPU
  here).
- You have at most **{MINUTES} minutes** of wall time; a port still running
  then is stopped and counts as failed. Write `build_sycl.sh` early and keep
  the output directory in a buildable state.
- When you are done, reply with a short report: the number of build/compile
  invocations used, whether the last one succeeded, which parts of the project
  you ported, and anything you are unsure about.
