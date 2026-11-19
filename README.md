# cu2sycl: a CUDA to SYCL translator that gets more programs right than SYCLomatic

`cu2sycl` translates CUDA C++ (runtime API) into standard SYCL 2020 source, so CUDA code
can run on Intel, NVIDIA and other SYCL devices. On recent GitHub CUDA programs it was
never tuned on, its output matches CUDA's on more programs than Intel's SYCLomatic
(`c2s`, the open-source dpct) in every batch measured so far, and it runs those programs
at about CUDA speed (median).

It is pure Python with no dependencies, needs no CUDA headers or Clang to translate, and
keeps your code readable: formatting and comments survive, and the output is plain SYCL
plus a small header-only runtime for what SYCL has no spelling for.

## cu2sycl vs SYCLomatic

Held-out programs: fresh batches of 100 public GitHub CUDA programs, sealed before
translation and never used for tuning. Both tools' output is built unedited with the same
DPC++ and run next to CUDA on one NVIDIA L4. A program counts only if every stable result
line matches CUDA's.

| measure | cu2sycl | SYCLomatic | source |
|---|---|---|---|
| Held-out programs whose output matches CUDA (batches 1 / 2 / 3, of 100 each) | **77 / 81 / 80** | 59 / 49 / 61 | [audit](bench/results/holdout_audit.md), [rolling](bench/results/holdout_rolling.md) |
| ... that build at all | 86 / 91 / 92 | 71 / 63 / 77 | same |
| Multi-file held-out programs that match (of 35 per batch) | 22 / 23 / 21 | 15 / 11 / 15 | same |
| Held-out programs only this tool gets right (batches 1 / 2 / 3) | 18 / 32 / 24 | 0 / 0 / 5 | same |
| Speed vs CUDA on its own matches, geomean (median) | 0.87x / 0.91x / 0.84x (median 0.96-1.00x) | 0.71x / 0.77x / 0.82x (median 0.98-0.99x) | same |
| Speed vs CUDA on programs both match, geomean | 0.86x / 0.85x / 0.80x | 0.71x / 0.77x / 0.80x | same |
| HeCBench, 183 programs: pass / only this tool passes | 167 / 21 | 147 / 1 | [hecbench_syclomatic.md](bench/results/hecbench_syclomatic.md) |
| HeCBench speed vs CUDA, 141 programs all variants pass, geomean (median) | 1.005x (0.997x) | 0.871x (0.998x) | same |

Each batch is scored once, on the translator of the day, before any work that could have seen it.
Re-scores after one more development round each: batch 2 gave 79 vs 47 matches (geomean
0.95x), batch 3 gave 81 vs 63, both within run-to-run noise on matches; see
[rolling](bench/results/holdout_rolling.md).

**Against native CUDA:** median speed on matching held-out programs is 0.96-1.00x, the geomean
0.84-0.91x per batch ([rolling](bench/results/holdout_rolling.md)). On the 158 HeCBench
programs where CUDA, HeCBench's hand-written SYCL port and cu2sycl all pass, cu2sycl runs
at 1.004x of CUDA and the hand-written port at 0.902x ([hecbench.md](bench/results/hecbench.md)).
llama.cpp's CUDA backend, translated, reaches 0.95x of nvcc's prompt throughput on
Qwen2.5-0.5B and Llama-3.1-8B, with perplexity within 0.04% of nvcc's and all 20,539
backend op tests passing ([ggml_gap.md](bench/results/ggml_gap.md), third-round table).

**Caveats, read these too:**
- **Tuned vs held-out.** HeCBench was used to develop cu2sycl, so its numbers are
  optimistic. An independent audit found the headline numbers "partly overfit": cu2sycl
  matches 94.8% of runnable programs on its tuned corpus but 77-81% on held-out batches
  ([holdout_audit.md](bench/results/holdout_audit.md)).
- **Small programs.** Held-out programs are mostly small (median about 150 lines). Most
  speeds are wall time, which includes SYCL start-up and JIT time, so short programs pull
  the geomean down.
- **Whole projects mostly don't build yet.** In a pre-registered test on 8 real
  open-source CUDA repositories (libSGM, GPUJPEG, mcx, finufft, gunrock, pbrt-minus,
  tiny-cuda-nn, UAMMD), none produced a working SYCL build
  ([real_projects.md](bench/results/real_projects.md)). Later translator changes target
  those failure classes, but the suite has not been rerun.
- **Not an Intel-tuned backend.** On an Intel Arc B390, llama.cpp's hand-written SYCL
  backend is faster than cu2sycl's translation of its CUDA backend (cu2sycl at 0.79-0.90x)
  ([intel_arc.md](bench/results/intel_arc.md)).

### Porting with an AI agent

cu2sycl also ships as an MCP server (`cu2sycl-mcp`) that an AI coding agent can call. Its
latest pre-registered evaluation used fresh, sealed sets: 10 projects of 1k–22k lines and 15
programs of 275–1.6k lines. Each was ported by an agent working alone ("raw"), by an agent
with optional MCP tools, and by an agent told to translate first. Every port was built and
run next to CUDA on an NVIDIA L4
([agentport.md](bench/results/agentport.md), "Final evaluation 4"):

| set | arm | ports that match CUDA | speed vs CUDA (geomean) | agent minutes (median) | tokens (median) |
|---|---|---|---|---|---|
| large (10) | raw agent | 8 | 0.89x | 7.3 | 176k |
| large (10) | agent + optional MCP | **10** | 1.13x | 7.2 | 129k |
| large (10) | agent, translate first | 9 | 1.10x | **4.8** | **127k** |
| small (15) | raw agent | 15 | 0.96x | 3.3 | 95k |
| small (15) | agent + optional MCP | 15 | **1.01x** | 3.3 | 98k |
| small (15) | agent, translate first | 15 | 0.95x | **2.3** | 102k |

With cu2sycl, agents got more large projects right, produced faster code, and used about
27% fewer tokens. On small programs all three arms were correct. The previous evaluation
showed the same pattern (large projects: raw 6, MCP 7, translate-first 9 of 10 passing).
The sets are small (10 and 15), so treat the differences as indicative, not conclusive.

All result docs, and a glossary of their terms, are indexed in
[bench/results/README.md](bench/results/README.md).

## Install

Requires Python 3.10+. To build the output you need a SYCL compiler: Intel oneAPI DPC++
(`icpx`) for Intel GPUs and CPUs, or open-source DPC++ with its CUDA backend (and a CUDA
toolkit) for NVIDIA GPUs. oneMKL is optional (faster cuBLAS GEMMs on Intel).

```bash
pip install -e .        # from a checkout; installs cu2sycl, cu2sycl-cc, cu2sycl-cxx
```

## Quick start

```bash
cu2sycl my_cuda_project/ -o sycl_out --report report.json   # translate all .cu/.cuh together
```

Then build:

```bash
# Intel GPU or CPU
icpx -fsycl -O3 -I sycl_out/include sycl_out/*.cpp -o app

# NVIDIA GPU (open-source DPC++)
clang++ -fsycl -fsycl-targets=nvptx64-nvidia-cuda \
        -Xsycl-target-backend=nvptx64-nvidia-cuda --offload-arch=sm_89 \
        -O3 -I sycl_out/include sycl_out/*.cpp -o app
```

Diagnostics are printed, left as comments in the code and written to `report.json`; an
error marks a construct cu2sycl cannot translate. `cu2sycl kernel.cu --stdout` prints one
file's translation. Flags, target notes and cuBLAS on oneMKL: [docs/usage.md](docs/usage.md).

## Build integration

For a project with a CMake or Make build, leave the build files alone and swap the
compilers. `cu2sycl-cc` accepts nvcc command lines and `cu2sycl-cxx` g++ command lines;
they translate the whole project once (cached) and compile with the SYCL compiler.

```bash
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=$(cu2sycl-cc --cmake-toolchain) \
      -DCU2SYCL_TARGET=nvptx64-nvidia-cuda -DCU2SYCL_OFFLOAD_ARCH=sm_89   # omit both for Intel
cmake --build build

make NVCC=cu2sycl-cc CXX=cu2sycl-cxx CUDA_PATH=$(cu2sycl-cc --print-toolkit)
```

Details, environment variables and the supported nvcc flags: [docs/usage.md](docs/usage.md#build-integration-cu2sycl-cc-cu2sycl-cxx-cmake-make).

## What it supports

- **Kernels:** thread indexing (with CUDA's 32-bit unsigned wraparound), `__shared__` and
  dynamic shared memory, `__constant__`/`__device__` globals, templates and helper chains
  across files, atomics, warp shuffles/vote/ballot with exact CUDA semantics, cooperative
  groups (block, tiles, reductions), `__launch_bounds__`, inline PTX (NVIDIA only).
- **Host:** streams, events and timing, device/host/managed memory, 2-D copies, symbols,
  device queries, error-check macros, stream-capture CUDA graphs.
- **Libraries**, through header-only replacements in plain SYCL: cuBLAS (and cuBLASLt),
  cuFFT, cuRAND, cuSPARSE and dense cuSOLVER (subsets), Thrust, CUB, libcu++, texture
  objects, fp16/bf16/fp8 types, WMMA, cuComplex, NVTX. The full table is in
  [docs/DESIGN.md](docs/DESIGN.md#the-runtime-headers).
- **Performance:** cu2sycl applies what nvcc does implicitly (inlining, FMA contraction,
  unrolling, read-only loads, event-free launches) so translated code keeps CUDA speed.

## How it differs from SYCLomatic

- Output that builds and matches without edits more often (table above). On HeCBench,
  SYCLomatic left 4,926 `DPCT1xxx` review warnings in 150 of 183 programs, and 15 of its
  migrations did not compile ([hecbench_syclomatic.md](bench/results/hecbench_syclomatic.md)).
- Plain SYCL 2020 with a small runtime, instead of code written against the dpct helper
  library.
- Faithful CUDA semantics by default (shuffle edge cases, warp lane order in 2-D/3-D blocks,
  unsigned indices, correctly rounded `sqrtf`), with switches for faster raw SYCL.
- A drop-in nvcc driver for CMake and Make builds.

## Limitations

- **Real projects:** whole repositories mostly don't build yet (see the caveats above).
  Mixed C/C++ projects, vendored dependencies and very large header-only template code are
  the known trouble spots.
- **Not supported:** dynamic parallelism, grid-wide cooperative-group sync, the CUDA driver
  API, surfaces, CUDA graphs that edit nodes, and cuDNN, NCCL, cuTENSOR, NVRTC, NPP, nvJPEG,
  cuFile, NVML and sparse cuSOLVER. These are reported at translation time.
- Library replacements are subsets; a missing function shows up as a compile error.
- Inline PTX builds only for NVIDIA. Warp masks are assumed full (a partial mask warns).
- Intel GPUs run CUDA's 32-lane warp code as 32-lane sub-groups, which is not their
  fastest shape.

## Documentation

- [docs/usage.md](docs/usage.md): command-line flags, environment variables, build
  drivers, CMake/Make, target notes.
- [docs/DESIGN.md](docs/DESIGN.md): architecture, semantic choices, runtime headers,
  known limitations.
- [bench/results/README.md](bench/results/README.md): index of every result and a glossary.
- [bench/README.md](bench/README.md): how to rerun the benchmarks.

## Tests

```bash
pip install -e .[test]
CU2SYCL_SKIP_WSL=1 python -m pytest -q tests -k "not wsl"   # pure-Python tests, a few seconds
python -m pytest -q                                          # everything, if DPC++ is set up
```

The full suite also compiles and runs the 135 CUDA programs in `tests/programs/` on the
SYCL CPU device (toolchain: `tools/setup_wsl.sh`; skipped when missing).
`tools/modal_tests.py` and `tools/modal_gpu_programs.py` run them remotely (CPU, NVIDIA GPU).

## License

Apache License 2.0. See [LICENSE](LICENSE).
