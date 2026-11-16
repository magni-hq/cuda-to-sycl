# Agent port prompt (held-out set, both arms)

Every held-out port agent receives exactly the text below. `{NAME}`,
`{PROG_DIR}`, `{CUDA_DIR}`, `{OUT_DIR}`, `{SOURCES}`, `{ARGS}`, `{COMPILE}` and
`{MCP}` are filled in by `agentport.py prompt --set holdout --arm <arm> <name>`.
The raw arm (`agent`) gets the text without the two `[mcp]` blocks; the
agent+MCP arm (`agentmcp`) gets them included (without the markers). Nothing
else is given to the agent.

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

and run as `./main {ARGS}` on the GPU, from a directory next to the CUDA
program's directory (so relative input paths in the arguments resolve the same
way).

**Requirements.**
- Keep the program's behaviour: the same command-line arguments, the same
  output lines and format (results, PASS/FAIL lines, checksums, timing lines),
  and the same checksums / verification results as the CUDA program.
- Do not change the algorithm, problem sizes, iteration counts, launch
  configuration (work-group sizes), the verification code or what is timed.
  Port it faithfully; this is not an optimisation task, but the port should
  be as fast as the CUDA program, so use the natural SYCL equivalents (USM,
  `nd_range` kernels, `local_accessor`, sub-group operations,
  `sycl::atomic_ref`, ...).
- Use only SYCL 2020 and standard C++17. Do not use the DPCT/SYCLomatic
  helper headers (`dpct/...`) or any CUDA headers. Select the device with the
  default selector (`sycl::queue q{sycl::default_selector_v, ...}`); the
  device is chosen by the environment at run time.

[mcp]
**cu2sycl translator (MCP tools).** You can use the cu2sycl CUDA→SYCL
source-to-source translator through its MCP server. Call a tool with

    bash {MCP} {PROG_DIR} <tool> '<json arguments>'

(`bash {MCP} {PROG_DIR} list` prints every tool with its arguments). The tools
are `translate_project(path, out_dir, ...)` (translates a CUDA directory with
cross-file analysis and writes the SYCL tree plus the cu2sycl runtime headers
under `out_dir/include/cu2sycl/`; compile with `-Iinclude`),
`translate_cuda(source, filename, ...)` (one source string),
`explain_diagnostic(code)` and `list_supported_features()`. Paths must lie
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
  copy from anything else on this machine: in particular not any existing
  SYCL/DPC++ port of this program (e.g. a `{NAME}-sycl` directory), not the
  HeCBench repository, not the `cuda-to-sycl` / `cu2sycl` project or its
  files, and do not run SYCLomatic (`c2s`, `dpct`) or any other translation
  tool[mcp] other than the cu2sycl MCP tools above (reach cu2sycl only through
  them)[/mcp]. Do not use the web.
- You have a compiler: DPC++ 7.2 in a remote container. Compile with

      bash {COMPILE} {OUT_DIR} <flags> <sources> -o main

  It runs `clang++ -fsycl -O2 -std=c++17 <your arguments>` for the CPU
  (spir64) target in `{OUT_DIR}`, prints the compiler output followed by
  `COMPILE_EXIT=<exit code>`, and leaves no binary behind (add `-fsyntax-only`
  for a quicker check). You may invoke the compiler **at most 3 times** in
  total; a call takes about half a minute. You cannot run the program (there
  is no GPU here).
- When you are done, reply with a short report: the number of compiler
  invocations used, whether the last one succeeded, and any part of the port
  you are unsure about.
