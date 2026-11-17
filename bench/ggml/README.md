# llama.cpp `ggml-cuda` → SYCL: feasibility study

Can cu2sycl translate llama.cpp's CUDA backend (`ggml/src/ggml-cuda/`, the code
Ollama's NVIDIA path is built on), and how do the translated kernels compare
with llama.cpp's hand-maintained SYCL backend (`ggml/src/ggml-sycl/`)?

**Update: the whole backend now translates and runs.** After the translator
work listed in section 6, all 150 objects of the translated ggml-cuda compile
and link with DPC++ 7.2 into a ggml backend module. It loads into an
unmodified llama.cpp and runs Qwen2.5-0.5B-Instruct q4_0 on an NVIDIA L4:

| Check (same L4 container) | nvcc CUDA backend | cu2sycl-translated SYCL backend |
|---|---:|---:|
| Perplexity, WikiText-2 test, 40 × 512-token chunks | 15.919 ± 0.467 | 15.876 ± 0.466 |
| `llama-bench` tg128 (tokens/s) | 374 | 334 (0.89x) |
| `llama-bench` pp512 (tokens/s) | 33,172 | 18,410 (0.55x; was 3,860 before the tensor-core GEMM) |
| `test-backend-ops -b CUDA0`, all ops | 20,539 / 20,539 pass | 20,485 / 20,485 pass, 0 failures |
| Ollama v0.40.16, qwen2.5:0.5b Q4_K_M, eval tokens/s (same build options) | 250 | 228 (0.91x) |

Generation is close to CUDA speed. Prompt processing is slower because the
translation is pinned to sm_72, so ggml's own tensor-core kernels (MMQ,
flash-attention mma) are off. Matrix multiplies go through the cuBLAS shim,
whose f16/bf16 GEMM uses tensor cores via `joint_matrix`; half2 arithmetic is
native. The remaining prefill gap per run is flash attention (5.3 vs 0.9 ms)
plus about 4.6 ms of dequantize/convert kernels around the GEMM; see
`bench/results/ggml_prefill.md` for the per-kernel breakdown. Greedy output
matches CUDA for the
first dozen tokens and then diverges, as expected when the matmuls take
different numeric paths. The perplexity check shows the model quality is
unchanged.

The original feasibility study follows.

**Short answer (feasibility study).** Kernel by kernel, yes. The five self-contained kernels
benchmarked here translate with no manual edits and produce the same output
as CUDA on an NVIDIA L4. Three of them (softmax, rope, q4_0 dequantize) run at
CUDA speed. Two are slower: rms_norm (1.29x) and quantize_q8_1 (1.73x). Both
are still faster than ggml-sycl's own kernels, and an nsys profile shows the
gap is device time. The likely cause is how cu2sycl launches kernels that
combine a 3-D grid with warp operations (see section 2). The backend as a whole
does not translate yet: 0 of 208 translation units pass the DPC++ front end.
The failures come from a short list of fixable translator gaps (one generic
launch wrapper, the `__CUDA_ARCH__` policy, function-pointer tables, a few
intrinsics) plus the library and hardware layers: cuBLAS, CUB, and the
tensor-core `mma` code. A functional, non-tensor-core Ollama-on-SYCL path is
about 3–4 engineer-months of work. Matching CUDA on the matmul and attention
kernels would take another 1–2 months of tensor-core work.

Pinned source: llama.cpp `c7518dbec59281c430ca5278ab4e60eadbc88b13`
(2026-11-17), 306 files / 52,209 lines in `ggml-cuda` (`ggml-sycl`: 52,936 lines).

Note: at this commit `ggml-sycl`'s CMake accepts only `GGML_SYCL_TARGET=INTEL`.
llama.cpp no longer ships a SYCL build for NVIDIA. For the comparison below,
its kernels were compiled for NVPTX by this harness.

## How to reproduce

```bash
git clone https://github.com/ggml-org/llama.cpp ../llamacpp-src/llama.cpp   # then: git checkout c7518dbec5
export LLAMA_CPP=../llamacpp-src/llama.cpp
python bench/ggml/ggml.py coverage                  # translate ggml-cuda, scan kernels -> _work/coverage.json
python bench/ggml/ggml.py prepare                   # build the 5-kernel harness sources -> _work/kernels/
python -m modal run bench/ggml/ggml_modal.py::frontend   # DPC++ front-end check of every translated TU (CPU)
python -m modal run bench/ggml/ggml_modal.py::kernels    # build on CPU, run on an L4
python -m modal run bench/ggml/ggml_modal.py::profile   # optional: nsys kernel times (rms_norm, rope, quantize)
python bench/ggml/report.py                         # -> bench/results/ggml.json + the tables below
```

The llama.cpp checkout is read as data. None of its scripts or build files are run.

## 1. Coverage

### Translator run

`python -m cu2sycl ggml/src/ggml-cuda ggml/src/ggml-common.h` translates all
306 files in about 20 s. Before this study the run took 3.5 min, because path
resolution in include matching was quadratic (fixed in `da4951c`). The run
reports 5 errors (3 dynamic-parallelism launches in `mmf.cuh`, 2 `grid_group`
uses in `softmax.cu`) and 67 warnings: 38 unsupported runtime APIs (graphs,
peer copies, occupancy, `cudaLaunchKernelEx`), 25 `__CUDA_ARCH__` comparisons,
2 device-side PDL calls, 1 partial warp mask and 1 unknown kernel. There are
also 70 informational notes. Most real blockers are not flagged at translation
time; they show up in the compile check below.

### Static feature scan (166 `__global__` kernels)

Each kernel's body and every `__device__` function it reaches is scanned for
CUDA features that cu2sycl does not translate. The two half/bf16 rows are
handled by the new `cu2sycl/fp16.hpp` shim (`328717f`).

| Device feature | Kernels | Where |
|---|---:|---|
| tensor-core MMA (`mma.cuh`, `ldmatrix`, `mma.sync`) | 7 | `mul_mat_q`, `mul_mat_q_few`, `mul_mat_f`, `flash_attn_ext_f16`, conv2d/3d implicit GEMM, lightning indexer |
| inline PTX (`asm`) | 8 | `mul_mat_vec_q(_moe)`, `mul_mat_vec_f`, `flash_attn_ext_vec`, mmq, fattn-mma |
| fp8 / fp4 types (mxfp4, nvfp4) | 8 | mmq / mmvq / mmvf, fp4 quantize/dequantize |
| int8 SIMD intrinsics (`__dp4a`, `__vsub4`, `__vcmpne4`, …) | 8 | quantized dot products (mmvq, mmq, fattn-vec) |
| `cp.async` | 2 | fattn-mma, mmq-few |
| cooperative grid sync | 1 | `soft_max_f32_parallelize_cols` |
| half/bf16 arithmetic (shim) | 22 | |
| half/bf16 storage & conversion (shim) | 40 | |
| **no hard blocker** (only SIMT code, shuffles, atomics, fp16 via the shim) | **149 / 166** | norms, softmax, rope, elementwise ops, get/set rows, dequantize, quantize, conv, ssm, … |

By count, 90% of kernels are within reach. The other 17 are the ones that
matter most for speed: quantized mat-vec (`mul_mat_vec_q`), quantized mat-mat
(`mul_mat_q`), float mat-mat (`mul_mat_f`) and flash attention. Together with
cuBLAS, these kernels do almost all of the arithmetic in LLM inference.

Host-side features (files, excluding the HIP/MUSA vendor headers):

| Host feature | Files |
|---|---:|
| cuBLAS / cuBLASLt (`cublasGemmEx`, `cublasGemmStridedBatchedEx`, `cublasSgemm`, Lt matmul) | 9 |
| CUB / CCCL (`argsort`, `cumsum`, `ssm-scan`, `top-k`, `sum`, `mean`) | 6 |
| NCCL | 3 |
| CUDA graphs | 2 |
| driver API / VMM (`cuMem*`) | 2 |
| `cudaLaunchKernelEx` / PDL | 2 |
| peer access / P2P copies | 1 |
| cooperative launch | 1 |

### DPC++ front-end check (208 translation units)

Every translated `.cpp` was compiled with `clang++ -fsycl -fsycl-targets=nvptx64-nvidia-cuda -fsyntax-only -ferror-limit=0`.
135 of the TUs are template instances. Empty stand-in headers replaced
`cublas_v2.h`, `cublasLt.h`, `cub/cub.cuh`, `cuda/iterator`, `cuda_fp4.h` and
`nccl.h`, so the check reports every use instead of stopping at the first
`#include`.

**0 / 208 TUs pass.** Every TU includes the translated `common.hpp`, which
still uses cuBLAS types, so no TU can pass until cuBLAS is mapped. There are
29,849 errors in total, from 795 distinct source locations. Grouped by cause:

| Cause | Errors | Notes |
|---|---:|---|
| generic launch wrapper `ggml_cuda_kernel_launch(kernel, params, args...)` | 4,141 | The kernel is passed as a function pointer, so cu2sycl cannot add its `nd_item` / local memory. `std::forward` inside the by-copy lambda also fails. The wrapper has 90 call sites in 26 files; there are 191 direct `<<<>>>` launches. |
| `__CUDA_ARCH__` reached through `NO_DEVICE_CODE` | 4,515 | cu2sycl's `__CUDA_ARCH__ >= X` test is always false, so it picks ggml's "unsupported arch" `#else` branches. These expand `NO_DEVICE_CODE`, which uses `__CUDA_ARCH__` as a value. Picking real branches is the arch policy in roadmap item 2. |
| mmq function-pointer tables (`ggml_cuda_mmq_util_funcs`) | 3,454 | `__device__` function pointers: no SYCL equivalent, and no way to pass implicit arguments |
| `item` not threaded into mmq tile loaders | 2,922 | Follows from the tables above: the loaders are reached through pointers |
| int8 SIMD intrinsics `__vsub4`, `__vcmpne4` | 3,442 | Small runtime helpers would fix these |
| cuBLAS types, enums and calls | 3,394 | 82 distinct sites |
| `cudaGetErrorString`, `__trap`, occupancy API, `CUresult` | ~1,550 | Small runtime gaps |
| `const int` declared without initializer in fattn-tile | ~2,500 | Value comes from an arch-dependent `#if` chain that has no branch for SYCL |
| remaining (constructor/overload mismatches, device-copyable checks, …) | ~3,900 | |

See `bench/results/ggml.json` (`frontend.top_missing_names`, `by_category`) for the raw counts.

## 2. Kernel comparison (NVIDIA L4)

`prepare` copies each kernel and its launcher verbatim from the pinned commit
for both backends (the extraction is by name; see `KERNELS` in `ggml.py`). It
adds a small prelude of stand-ins (`harness/*_prelude*`) and a host driver
that feeds both sides identical deterministic inputs. The CUDA program is then
translated by cu2sycl **with no manual edits**. Each program writes its output
and the mean time over 200 back-to-back launches. Times are the best of 5
interleaved runs in one container. Outputs are compared with the CUDA output.

| Kernel (shape) | CUDA µs | cu2sycl µs | ggml-sycl µs | cu2sycl / CUDA | ggml-sycl / CUDA | output vs CUDA (cu2sycl / ggml-sycl) |
|---|---:|---:|---:|---:|---:|---|
| rms_norm (512×4096 f32) | 14.4 | 18.5 | 20.1 | 1.29x | 1.40x | match (bit-exact / 1e-7) |
| softmax (32 heads × 128 tok × 4096, f16 mask) | 569.9 | 570.4 | 543.3 | 1.00x | 0.95x | match (bit-exact / 2e-7) |
| rope, normal mode (512 tok × 32 heads × 128) | 26.3 | 26.9 | 27.0 | 1.02x | 1.03x | match (bit-exact / bit-exact) |
| dequantize q4_0 → f32 (4096×4096) | 314.4 | 314.2 | 314.7 | 1.00x | 1.00x | match (6e-6 / 6e-6, fma contraction) |
| quantize f32 → q8_1 (512×4096) | 22.9 | 39.7 | 53.3 | 1.73x | 2.32x | match (quants identical; ggml-sycl `s` differs by design) |
| ↳ cu2sycl with the Ampere `#if` branch taken (A/B) | | 38.1 | | 1.66x | | match |

Shapes: rms_norm 512×4096 f32. softmax 128 tokens × 32 heads × 4096 KV with
an f16 mask. rope (normal mode) 512 tokens × 32 heads × 128. dequantize q4_0
→ f32, 4096×4096. quantize f32 → q8_1, 512×4096.

Observations:

* **Correctness.** All cu2sycl outputs match CUDA. rms_norm, softmax, rope and
  q8_1 match bit for bit. q4_0 dequantization differs by up to 6e-6 of the
  value range; ggml-sycl shows the same difference, so it comes from fma
  contraction, not from the translation. ggml-sycl's q8_1 stores the block sum
  `s` as the sum of the float inputs, while CUDA stores `d·Σq`, so its `s`
  legitimately differs.
* **Speed.** softmax, rope and q4_0 dequant run at CUDA speed (within 3%).
  ggml-sycl's softmax is about 5% faster than both: above 1024 columns it skips
  the shared-memory cache and uses `native::exp`. cu2sycl beats ggml-sycl on
  rms_norm (18.5 vs 20.1 µs) and quantize_q8_1 (39.7 vs 53.3 µs).
* **rms_norm and quantize_q8_1 are slower than CUDA in device time, not host
  overhead.** An nsys kernel summary (`ggml_modal.py::profile`, one container,
  211 launches each) gives rms_norm 14.6 → 18.8 µs and quantize_q8_1
  22.9 → 39.1 µs. Those match the wall-clock gaps. Both kernels use warp
  operations on a 3-D *grid* with 1-D *blocks*. For any kernel that mixes warp
  operations with multi-dimensional indexing, cu2sycl launches a 1-D
  `nd_range` and rebuilds the 3-D ids per thread in `cu2sycl::warp_item<3>`
  (6 runtime integer div/mods). It does this because SYCL does not pin down
  how sub-groups map onto multi-dimensional work-groups. With a 1-D block the
  mapping is unambiguous, so a plain `nd_item<3>` would do. That is the most
  likely cause; confirming it is roadmap item 4b. rope, which uses no warp
  operations, gets a plain `nd_item<3>`.
* **The `__CUDA_ARCH__` A/B.** ggml uses
  `#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE` to choose `__reduce_add_sync` over
  a 5-step shuffle tree. cu2sycl rewrites the test to
  `defined(__SYCL_DEVICE_ONLY__) >= 800`, which is always false. Taking the
  Ampere branch by hand (the "A/B" row) only saves 1.6 µs. The arch policy
  matters for selecting correct code paths (section 1), not for this gap.
* **Caveat.** In the profiling container rope also showed a device-time gap
  (29.6 vs 38.5 µs), which the timed run did not show (26.3 vs 26.9 µs). The two
  runs were on different hosts and the difference is not yet explained.
  Treat rope's parity as provisional.

## 3. Blockers, ranked by impact on an Ollama path

1. **Tensor-core matmul and attention** (`mma.cuh`: `ldmatrix` / `mma.sync`
   PTX, `cp.async`). Only 7 kernels, but they include `mul_mat_q`,
   `mul_mat_f` and `flash_attn_ext_f16`, the prefill hot path. ggml has
   portable fallbacks (dp4a `mul_mat_q` on pre-Volta, `fattn-tile` /
   `fattn-vec`, `mul_mat_vec_q`), so this blocks *performance*, not function,
   if the arch policy can select those paths.
2. **Kernel launch through function pointers and arch selection.** The generic
   launch wrapper, the mmq function-pointer tables and the always-false
   `__CUDA_ARCH__` test (which selects ggml's `NO_DEVICE_CODE` stubs and
   slower SIMT branches) cause about 15k of the 30k front-end errors. These are
   general translator features, not ggml-specific hacks.
3. **cuBLAS / cuBLASLt** (9 files). The API surface is small: `cublasSgemm`,
   `cublasGemmEx`, `cublasGemmStridedBatchedEx`, batched GEMM, one Lt matmul.
   All of it maps onto oneMath (formerly the oneMKL interfaces), whose cuBLAS
   backend keeps NVIDIA performance.
4. **int8 SIMD intrinsics and small runtime gaps** (`__dp4a`, `__vsub4`,
   `__vcmpne4`, `__byte_perm`, `__trap`, `cudaGetErrorString`, occupancy):
   about 3.5k errors, each a few lines in `runtime.hpp`.
5. **CUB** (6 files: argsort, cumsum, scan, top-k, sum, mean). These map to
   SYCL group algorithms and oneDPL. They are off the main decode path.
6. **Host plumbing that can be configured away**: CUDA graphs (off by default
   in ggml), VMM (`GGML_CUDA_NO_VMM`), NCCL, P2P, PDL. Later: SYCL graphs.
7. **fp8 / fp4 quant types** (mxfp4, nvfp4): extend the existing fp8 shim.
   This only matters for models that use these types.

## 4. Roadmap and effort estimate

| # | Work item | Estimate |
|---|---|---|
| 1 | Inline templated launch wrappers at their call sites (`ggml_cuda_kernel_launch(k<...>, params, args...)` → direct launch) | 1–2 wk |
| 2 | Arch policy: a `--cuda-arch` option that resolves `#if __CUDA_ARCH__ >= X` to a chosen level, and gives `__CUDA_ARCH__` a value where code uses it as one. Choose the Ampere SIMT paths (`__reduce_*_sync`, fp16) but keep the `mma` / PTX branches off | 0.5–1 wk |
| 3 | `__device__` function-pointer tables (mmq util funcs): turn them into `switch`/template dispatch at translation time | 1–2 wk |
| 4 | Runtime helpers: dp4a / `__vsub4` / `__vcmp*4` / `__byte_perm` / `__trap` / error strings / occupancy | 0.5 wk |
| 4b | Launch warp-using kernels with a plain `nd_item<3>` when every launch site has a 1-D block (rms_norm / quantize gap); confirm with PTX + nsys | 0.5 wk |
| 5 | cuBLAS → oneMath shim (`cu2sycl/cublas.hpp`): handle, math mode, Sgemm / GemmEx / strided & pointer-batched, Lt matmul | 1.5–2 wk |
| 6 | CUB → SYCL group algorithms / oneDPL for the 6 files | 1 wk |
| 7 | Remaining front-end residue (fattn-tile const init, device-copyable structs, overload mismatches), iterated until all 208 TUs compile | 2–3 wk |
| 8 | Build glue: CMake for the translated backend, ggml backend registration and device/buffer enumeration through the translated host code, pass `test-backend-ops` against the CPU backend | 2–3 wk |
| 9 | Ollama: build the translated backend as a runner library alongside the CUDA one, device discovery, end-to-end model runs (Llama / Qwen q4_0 / q4_K) | 1–2 wk |
| | **Functional Ollama-on-SYCL path (portable kernels, no tensor cores)** | **≈ 12–18 wk (3–4 months)** |
| 10 | Tensor cores: map `mma.cuh` tiles to `sycl::ext::oneapi::experimental::matrix` (joint_matrix), or to a per-backend PTX escape hatch on NVPTX; `cp.async` → async copies or plain loads | 4–8 wk |
| 11 | fp8/fp4 quant types, CUDA graphs → SYCL graphs | 1–2 wk |

Items 1–4 are general translator features that would also help other CUDA
projects. They remove about half of the current front-end errors and are the
best next step. Item 5 (cuBLAS) unblocks every TU. The estimates assume one
engineer who knows the codebase, and validation on real NVIDIA hardware at
each milestone.

**Prefill vs decode.** Without item 10, decode (mat-vec heavy, memory bound) should
come close to CUDA through the `mul_mat_vec_q` dp4a path. Prefill would run on
`mul_mat_q`'s dp4a path or on cuBLAS through oneMath. With a working cuBLAS
backend in oneMath the cuBLAS route stays fast; otherwise prefill would be
several times slower than CUDA's tensor-core MMQ. These are expectations and
were not measured in this study.

## 5. Backend build and test pipeline

Goal: build the translated `ggml-cuda` as a real ggml backend and run
llama.cpp's own tests and tools on it, unchanged.

**Design.** llama.cpp is configured with `GGML_BACKEND_DL=ON`. The host side
(ggml-base, ggml, ggml-cpu, llama, `test-backend-ops`, `llama-bench`,
`llama-completion`) is built normally with gcc. Every backend is then a
`dlopen()`ed module: ggml's loader looks for `libggml-cuda.so` in the
executable directory and the current directory and calls its
`ggml_backend_init` (`GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)` at the end
of `ggml-cuda.cu`). So the CUDA slot can be filled by either

* nvcc's `libggml-cuda.so` (the baseline, from the same llama.cpp build), or
* `bench/ggml/backend/CMakeLists.txt`, a small CMake project that compiles
  cu2sycl's output with DPC++ (`-fsycl -fsycl-targets=nvptx64-nvidia-cuda
  --offload-arch=sm_89 -fno-sycl-rdc`) into a `libggml-cuda.so` MODULE
  linked against the host build's `libggml-base.so`.

Both modules register the same devices (`CUDA0`, …), so `test-backend-ops -b
CUDA0` and the tools need no changes and the host binaries are byte-identical
between the two runs. The overlay uses the same source globs as
`ggml/src/ggml-cuda/CMakeLists.txt` (top-level files, fattn-tile / fattn-mma /
mmq / mmf instances, fattn-vec instances from `GGML_CUDA_FA_QUANTS`) and the
same compile definitions, which the pipeline reads from the nvcc build's
`compile_commands.json` (including the `GGML_CUDA_FA_<K>_<V>` macros
`fattn.cu` needs). Both backends are configured identically:
`GGML_CUDA_NO_VMM=ON` (no driver API), `GGML_CUDA_GRAPHS=OFF`,
`GGML_CUDA_NCCL=OFF`, `CMAKE_CUDA_ARCHITECTURES=89-real`.

A 50-line probe module (`backend/probe.cpp`), built the same way, runs one
SYCL kernel when ggml loads it through `GGML_BACKEND_PATH`. It checks the
toolchain integration independently of the translation.

**Commands** (Modal app `cu2sycl-ggml`; build outputs live on the Modal Volume
`cu2sycl-ggml-build`: `host/bin`, `backends/{cuda,cu2sycl,probe}`, `models/`,
`ccache/`, `logs/`; remove it with `modal volume delete cu2sycl-ggml-build`):

```bash
export LLAMA_CPP=../llamacpp-src/llama.cpp
python bench/ggml/ggml.py coverage                                  # translate -> _work/ggml-sycl-out
python -m modal run bench/ggml/ggml_modal.py::build_host            # host tools + nvcc backend + model (CPU, ~5 min)
python -m modal run bench/ggml/ggml_modal.py::build_cu2sycl         # translated backend + probe (CPU, ~1-2 min)
python -m modal run bench/ggml/ggml_modal.py::run_backends          # L4: probe, then per backend test-backend-ops,
                                                                    #     llama-bench, llama-completion
```

Options: `build_cu2sycl --defines CUDART_VERSION=12000 --tag x` adds `-D`s to
the translated TUs; `run_backends --variants cuda,cu2sycl --ops core` limits
`test-backend-ops` to the LLM-path ops (`CORE_OPS`), `--ops ''` runs every op.
`build_host` only needs re-running when the llama.cpp commit or the CUDA
options change. Outputs: `_work/backend_{host,cu2sycl,run}.json`; a summary
is in `bench/results/ggml_backend.json`.

Model: `qwen2.5-0.5b-instruct-q4_0.gguf` from `Qwen/Qwen2.5-0.5B-Instruct-GGUF`
at revision `9217f5db79`, sha256 `7671c0c3…edaf6ed` (checked after download).

### Baseline (nvcc backend, NVIDIA L4, driver 610.57)

| | |
|---|---|
| `test-backend-ops -b CUDA0` (all ops) | 20,539 / 20,539 passed, 7,072 cases not supported, 242 s with `-j 8` |
| `llama-bench` pp512 | 31,573 t/s (sd 1,114) |
| `llama-bench` tg128 | 367.5 t/s (sd 1.1) |
| `llama-completion` (greedy, 48 tokens) | "The capital of France is Paris, and it is …" |
| probe module next to the nvcc backend | OK: kernel ran on the L4 via the SYCL CUDA adapter, ggml-base symbols resolved |

### Translated build today (translator at `e075d7f`)

All 149 translated objects still fail to compile (657 distinct error
locations: host runtime API 195, `__CUDA_ARCH__` 136, cuBLAS 135, int8
intrinsics 96, mmq function pointers 53, other 42). The CMake project
configures, the source list and definitions match the nvcc target, and the
probe links and loads, so the module will link as soon as the TUs compile.

Integration issues found (beyond the translator work already in progress):

1. **Host-side arch reporting.** `cu2sycl::device_properties` hard-codes
   compute capability 8.0, and `__CUDA_ARCH_LIST__` is undefined, so
   `ggml_cuda_highest_compiled_arch(cc)` returns `cc`. Host dispatch then
   selects the Turing/Ampere MMA kernels (mmq-mma, mmf, fattn-mma), whose
   device bodies the arch policy compiles to `NO_DEVICE_CODE`. The host cc and
   `__CUDA_ARCH_LIST__` must come from the same arch policy as the device
   code (for example `-D__CUDA_ARCH_LIST__=610` with cc reported as 6.1 until
   the MMA paths work).
2. **`CUDART_VERSION` is undefined.** Every `#if CUDART_VERSION >= …` test
   is false. This silently selects pre-CUDA-11.2 branches: `vendors/cuda.h`
   maps cuBLAS compute types onto `cudaDataType`, FP8 is disabled although the
   f8_e4m3 FA instance is compiled, and the CUB code in argsort / cumsum /
   ssm-scan / top-k is compiled out. With `-DCUDART_VERSION=12000` the error
   count rises (884 locations), and CUB, fp8 intrinsics and
   `cudaLaunchKernelEx` uses appear. cu2sycl needs an explicit
   `CUDART_VERSION` policy; 12000 keeps PDL (≥ 12030) and `cuda_fp4.h`
   (≥ 12080) off.
3. **Allocation failures are invisible.** `cudaMalloc` becomes
   `(ptr = sycl::malloc_device(…), 0)`, so the status is always 0 and an
   out-of-memory returns `nullptr` as success. ggml's pool flush-and-retry
   (`cudaErrorMemoryAllocation`, which is also left untranslated) and
   `llama --fit` never trigger. The status should be `ptr ? 0 : 2`.
4. **Free memory = total memory.** `cu2sycl::mem_get_info` reports total as
   free. llama.cpp's layer fitting and Ollama's scheduler size offload from
   it. Query `ext_intel_free_memory` when the device reports that aspect
   (not yet checked on the CUDA adapter).
5. **Device identity.** `cudaDeviceGetPCIBusId` is untranslated (the backend
   reports `device_id`, which Ollama uses to match GPUs), and so are
   `cudaDeviceGetAttribute(cudaDevAttrCooperativeLaunch)` and
   `sharedMemPerBlockOptin` (ggml sizes shared memory for mmq / fattn /
   softmax from it; the L4 opt-in limit is 99 KiB vs 48 KiB). SYCL has
   `ext_intel_pci_address` and the local-memory size query for these.
6. **Multi-device queue selection.** Translated host functions bind
   `sycl::queue &q = cu2sycl::default_queue()` at entry, before
   `ggml_cuda_set_device(device)` runs (for example in
   `ggml_cuda_device_malloc`). On more than one GPU, allocations would go to
   the previous device. This is harmless on one L4.
7. **Graph, peer and host APIs left over with graphs and peer copy disabled:**
   `cudaStreamCaptureModeRelaxed`, `cudaStreamPerThread` /
   `cudaMemcpyPeerAsync` (add `GGML_CUDA_NO_PEER_COPY` for single-GPU builds),
   `cudaHostGetDevicePointer`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`,
   `cudaGetErrorString` (168 sites, the largest single host gap) and `__trap`.
   `cudaHostRegister` is translated to a no-op that reports success, which is
   functionally fine.
8. **Backend name.** The module registers as `CUDA`, the same as nvcc's, so
   the two cannot be loaded in one process. That is fine for testing (pick one
   per directory), but Ollama-style side-by-side use needs a distinct
   `GGML_CUDA_NAME`.

Translator bugs seen in the residue (minimal repros in the ggml sources):
duplicate hoisted launch arguments `auto int64_t_arg = …` for kernels with
unnamed `int64_t` parameters (`concat.cu`, `concat_non_cont`); a
`__device__ const float a` global passed as an implicit argument that is not
in scope, and the device lambda `load` given an extra `item` argument
(`upscale.cu` bicubic); `[[maybe_unused]] __shared__` not translated
(`mmvq.cu`); kernels assigned to `fattn_kernel_t` function pointers in
`launch_fattn` (the same issue as the mmq tables); and host RAII objects
(`ggml_cuda_pool_alloc<T>`) captured by kernel lambdas (not device-copyable).

## 6. From feasibility to a running backend

Translator and runtime work done after the study, each change with unit
tests and an end-to-end test program. The full suite runs on Modal with
`python -m modal run tools/modal_tests.py`.

| Area | What changed |
|---|---|
| Parser | Braces opened in both arms of `#if`/`#else` are matched once. This was silently dropping functions in fattn-tile, mmf and mmq-load-tiles. |
| Implicit arguments | Threaded through `Cls<Args>::member()`, `obj.member()`, `Alias::member()` and `::f()`, past local lambdas and shadowing locals, and through device function-pointer types (mmq / fattn tables). |
| Launches | Templated launch wrappers (`ggml_cuda_kernel_launch`, `launch_fattn`) are inlined at their call sites, including kernels selected in branches. `cudaLaunchKernelEx` is lowered to an ordinary launch. Every kernel argument, including pack expansions, is evaluated on the host. |
| Arch / version policy | `--cuda-arch` sets the level used for `__CUDA_ARCH__`; ggml is translated at 720 (dp4a and fp16 paths on, MMA off). `CUDART_VERSION` is 12000. The host-reported compute capability matches the device code. |
| Types and intrinsics | `cuda_fp16.h`, `cuda_bf16.h` and `cuda_fp8.h` shims; the SIMD-in-word `__v*` family, `__dp4a`, `__trap`, `__isnanf`. |
| Libraries | cuBLAS / cuBLASLt shim (portable GEMM) and a CUB shim (block and device algorithms). |
| Host runtime | `cudaMalloc` failures, real free memory, PCI bus id, the opt-in shared-memory limit, per-thread current device, peer copies, host registration. |
| Unsupported, made explicit | Graph capture, cooperative launch and grid sync compile and return CUDA's "not supported" codes at run time. |

GPU validation of the translated backend on the L4 (`ggml_modal.py::diag_ops`,
`test-backend-ops -b CUDA0`, one op per process): RMS_NORM, NORM, ROPE,
SOFT_MAX, GET_ROWS, SET_ROWS, CPY, CONT, FLASH_ATTN_EXT (4,366 cases), ARGSORT,
TOP_K, SUM_ROWS, ARGMAX, SCALE, MUL, SUB, DIV, the GLU and unary families,
CONCAT, PAD, REPEAT, IM2COL, UPSCALE and CLAMP pass with 0 failures. After the
`cublasDestroy` teardown fix and building with `-fsycl-id-queries-range=size_t`,
the complete `test-backend-ops` run passes: 20,485 / 20,485 cases, 0 failures.
The CUDA baseline supports 54 more cases, which need the tensor-core paths that
the sm_72 translation leaves out. Ollama v0.40.16 also runs on the translated
backend (`bench/ollama/README.md`).

## Files

* `ggml.py`: verbatim extractor, harness generation (`prepare`), translation and feature scan (`coverage`)
* `ggml_modal.py`: Modal app `cu2sycl-ggml`; front-end check (CPU), kernel build (CPU) + run (L4), backend pipeline (section 5)
* `backend/`: overlay CMake project for the translated `libggml-cuda.so`, plus the toolchain probe module
* `harness/`: preludes and host drivers (CUDA and SYCL) for the five kernels
* `compare.py`: output comparison (f32 and q8_1 blocks)
* `report.py`: writes `bench/results/ggml.json` and prints the tables above
* `harness/gemm_check.cu` + `ggml_modal.py::gemm`: ggml's GEMM shapes through cuBLAS vs. the translated `cu2sycl/cublas.hpp` on the GPU
* cuBLAS / CUB (roadmap 5 and 6): `cublas_v2.h` / `cublasLt.h` map to `cu2sycl/cublas.hpp` (portable tiled GEMM, no Lt matmul) and `<cub/...>` / `<cuda/iterator>` to `cu2sycl/cub.hpp`; the front-end check no longer uses stand-ins for them. cuBLAS errors went from 3,394 to 0 (29,849 → 27,119 total). On an L4 the portable GEMM matches cuBLAS (max abs diff 0.009 for |C| ≤ 176 with f16 inputs) but is 3x slower for f32 and 5–20x slower for f16 than cuBLAS' tensor cores; a oneMath backend is the intended fast path.
* Translator changes made for this study: `da4951c` (path-resolution cache), `328717f` (`cuda_fp16.h` / `cuda_bf16.h` shim), `90785cc` (implicit item through `Cls<Args>::member()` calls)
