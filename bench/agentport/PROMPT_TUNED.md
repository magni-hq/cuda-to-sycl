# Agent port prompt (tuned set, raw agents)

Every port agent receives exactly the text below, with `{NAME}`, `{CUDA_DIR}`,
`{OUT_DIR}`, `{WSL_OUT_DIR}`, `{WSL_COMPILE}`, `{SOURCES}` and `{ARGS}`
filled in by `agentport.py prompt <name>`. Nothing else is given to the agent.

---

Port the CUDA program `{NAME}` to SYCL 2020, to be compiled with Intel DPC++
(open-source intel/llvm 7.2) and run on an NVIDIA GPU through DPC++'s CUDA
backend.

**Input.** The CUDA program is in `{CUDA_DIR}` (read-only; do not modify it).
Its translation units are `{SOURCES}`; it is run as `./main {ARGS}`.

**Output.** Write the SYCL program into `{OUT_DIR}`: every source and header
file it needs (copy unchanged host-only files over as they are), plus a file
`port.json` of the form

    {"sources": ["main.cpp", ...], "flags": []}

listing the translation units to compile and any extra `-I`/`-D` flags. It
will be built from `{OUT_DIR}` as

    clang++ -fsycl -fsycl-targets=nvptx64-nvidia-cuda -O3 -std=c++17 <flags> <sources> -o main

and run as `./main {ARGS}` on the GPU.

**Requirements.**
- Keep the program's behaviour: the same command-line arguments, the same
  output lines and format (results, PASS/FAIL lines, checksums, timing lines),
  and the same checksums / verification results as the CUDA program.
- Do not change the algorithm, problem sizes, iteration counts, launch
  configuration (work-group sizes) or what is timed. Port it faithfully;
  this is not an optimisation task, but the port should be as fast as the
  CUDA program, so use the natural SYCL equivalents (USM, `nd_range`
  kernels, `local_accessor`, sub-group operations, `sycl::atomic_ref`, ...).
- Use only SYCL 2020 and standard C++17. Do not use the DPCT/SYCLomatic
  helper headers (`dpct/...`) or any CUDA headers. Select the device with the
  default selector (`sycl::queue q{sycl::default_selector_v, ...}`); the
  device is chosen by the environment at run time.

**Rules.**
- Work only from `{CUDA_DIR}` and your own knowledge. Do not read, search or
  copy from anything else on this machine: in particular not any existing
  SYCL/DPC++ port of this program (e.g. a `{NAME}-sycl` directory), not the
  HeCBench repository, not the `cuda-to-sycl` / `cu2sycl` project or its
  output, and do not run SYCLomatic (`c2s`, `dpct`), cu2sycl or any other
  translation tool. Do not use the web.
- You have a compiler: DPC++ for the local CPU device, under WSL. Compile
  from `{OUT_DIR}` with

      wsl -d Ubuntu-24.04 --cd {WSL_OUT_DIR} --exec bash {WSL_COMPILE} <sources> -o main

  (from Git Bash, prefix it with `MSYS_NO_PATHCONV=1`; `sycl_compile.sh` runs `clang++ -fsycl -O2 -std=c++17 "$@"`; add
  `-fsyntax-only` for a quicker check). You may invoke the compiler **at most
  3 times** in total. A compile can take a few minutes on this machine. Do
  not run the program (there is no GPU here, and the CPU device is not the
  target).
- When you are done, reply with a short report: the number of compiler
  invocations used, whether the last one succeeded, and any part of the port
  you are unsure about.
