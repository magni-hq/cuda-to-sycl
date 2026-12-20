# cu2sycl design

`cu2sycl` is a source-to-source compiler from CUDA C++ (runtime API) to SYCL 2020.
It is written in dependency-free Python and does not need CUDA headers or a
Clang installation to run.

## Pipeline

```
 .cu/.cuh ──► lexer ──► structural parser ──► project analysis ──► rewriter ──► pp pass ──► .cpp/.hpp
            (lossless)   (functions, launches,  (call graph, implicit   (nested edits   (includes,
                          __shared__, globals)   params, nd-range dims)  over tokens)    macros)
```

1. **Lexer** (`lexer.py`): every byte belongs to a token, including whitespace,
   comments and preprocessor lines, so untouched code is reproduced byte for byte.
   Rewrites are edits over token ranges, never regex substitutions on text.
2. **Structural parser** (`parse.py`): recovers scopes (namespaces, `extern "C"`,
   classes), function definitions/prototypes with CUDA execution-space qualifiers
   and template headers, `__constant__`/`__device__` globals, and, inside bodies,
   kernel launches `k<T><<<g, b, smem, s>>>(args)` and `__shared__` declarations.
   It is deliberately not a full C++ parser: it recovers exactly what translation
   needs and tolerates everything else.
3. **Project analysis** (`analysis.py`): runs over *all* input files together.
   * Builds the device call graph and computes each device function's
     **implicit parameters**, the state that is ambient in CUDA but must be
     passed explicitly in SYCL: the `nd_item`, hoisted `__shared__` arrays,
     the dynamic shared-memory buffer and `__constant__`/`__device__` symbols.
     These propagate transitively to a fixed point, so a `__device__` helper
     three calls deep that uses `threadIdx.x` or owns a `__shared__` array works.
   * **ND-range inference**: each kernel gets the smallest dimensionality (1, 2
     or 3) that covers both its index usage (`threadIdx.y` …) and every launch
     configuration (scalar vs. `dim3(a, b)` vs. unknown `dim3` variable). Device
     functions that share an `nd_item` with several kernels are unified with
     union-find. 1-D kernels get `sycl::nd_item<1>` and `get_local_id(0)`
     rather than the 3-D form with reversed indices.
   * **Shared-memory placement**: by default `__shared__` arrays become
     `group_local_memory_for_overwrite` (DPC++'s static work-group memory, like
     CUDA's), so launches need no command-group handler. With
     `--shared accessor` they are instead hoisted to a portable SYCL 2020
     `sycl::local_accessor` at the launch site. Hoisting is impossible when the
     size depends on template parameters that aren't explicit at the launch, or
     when the kernel is launched from another translation unit; those arrays
     keep `group_local_memory_for_overwrite` and a note says why.
4. **Rewriter** (`source.py`, `translate.py`): edits nest properly. An edit's
   replacement is produced by a callback that renders its sub-ranges with inner
   edits already applied (e.g. a kernel argument that contains a type rename and
   a math intrinsic).
5. **Type inference** (`typeinfer.py`): a lightweight expression typer for device
   code (declarations, pointers, subscripts, vector members, casts, literals,
   calls). It is used where the translation's legality depends on types:
   `expf(x)` → `sycl::exp(x)` only when `x` is provably `float`, and
   `fmaxf(v, 0)` → `sycl::fmax(v, 0.0f)`. When the typer can't prove the
   types, the C spelling is kept, which is still valid SYCL.
6. **Preprocessor pass**: CUDA includes become `<sycl/sycl.hpp>` +
   `"cu2sycl/runtime.hpp"`, `.cuh` includes are renamed, `__CUDA_ARCH__` tests
   become `__SYCL_DEVICE_ONLY__`, and macro bodies that contain CUDA constructs
   (error-check macros, `#define TID (blockIdx.x*blockDim.x+threadIdx.x)`) are
   translated as fragments. Functions that use such macros are given a 3-D item
   so that the macro's mapping is consistent everywhere. Macros that contain a
   kernel launch (`#define RUN(K) K<<<g, b>>>(...)`) can't be translated on their
   own, because the right launch depends on the kernel, so they are expanded at
   their use sites first (`macros.py`); every other macro stays a macro.

## Semantics choices (and switches)

| Topic | Default (faithful) | Alternative |
|---|---|---|
| thread indices | `unsigned(item.get_local_id(0))`, the same 32-bit unsigned type and wraparound as CUDA | `--index-type native` (`size_t`) |
| `__shfl_down_sync` etc. | `cu2sycl::shfl_down`: an out-of-range lane returns its own value (CUDA semantics; SYCL leaves it unspecified), `width` supported. On NVPTX this is CUDA's own `shfl.sync` with the clamp/segment operand, so it costs nothing extra | `--warp fast`: raw `sycl::shift_group_left` |
| `__shfl_xor_sync` (full width) | `sycl::permute_group_by_xor`, already exact | — |
| `__shared__` | `group_local_memory_for_overwrite` (static work-group memory like CUDA's; launches need no handler) | `--shared accessor`: portable `local_accessor` hoisted to the launch |
| global id idiom | `blockIdx.x*blockDim.x+threadIdx.x` → `item.get_global_id(0)`; with a `(size_t)` cast → native `size_t` | `--no-peephole` |
| sub-group size | `[[sycl::reqd_sub_group_size(32)]]` only on kernels that (transitively) use warp operations, `warpSize` or tiles | — |
| launches / async copies | `cu2sycl::launch` / `submit` / `memcpy` / `memset`: `sycl_ext_oneapi_enqueue_functions` (no `sycl::event`) when available, plain SYCL otherwise | `--plain-launch` |
| constant loops over per-thread arrays | `#pragma unroll`, like nvcc's default unrolling | `--no-unroll` |
| innermost counted loops with a run-time trip count (`for (j = 0; j < n; j++)`, step 1, no early exit, short body) | `#pragma unroll 4`, nvcc's runtime unroll factor; LLVM's NVPTX heuristics stop at 2 or 1 | `--no-unroll` |
| FMA contraction | `#pragma clang fp contract(fast)`, like nvcc's default `--fmad=true` | `--no-fmad` |
| `__device__` functions | `__attribute__((always_inline))` unless recursive, `__noinline__` or `SYCL_EXTERNAL` across files (nvcc inlines them; LLVM keeps large ones as calls). Kernels are always inlined into their SYCL lambda | `--no-inline` |
| reads of kernel `const T* __restrict__` parameters | `cu2sycl::ldg(&p[i])` (`ld.global.nc`), as nvcc does; DPC++ cannot, because SYCL kernel arguments are lambda captures | `--no-ldg` |
| `sqrtf` / `sqrt(float)` / `__fsqrt_rn` | `cu2sycl::sqrt_rn`: correctly rounded like CUDA (`sycl::sqrt` is `sqrt.approx.f32` on NVIDIA) | — |
| `fabs`/`fabsf`/floating `abs` in device code | `sycl::fabs` (the library forms become compare-and-select in DPC++ device code) | — |

## Host side

* `cudaStream_t` → `sycl::queue*` (`nullptr` = default stream). All queues are
  in-order, matching CUDA stream ordering. `cudaDeviceSynchronize` waits for
  every queue created through the runtime.
* Memory → USM. `cudaMalloc(&p, n * sizeof(T))` becomes
  `p = sycl::malloc_device<T>(n, q)` when `p`'s declaration can be found,
  otherwise a `static_cast` or `void**` form.
* A launch becomes `cu2sycl::launch(q, nd_range, [=](nd_item) { kernel(args..., item, ...); })`,
  or `cu2sycl::submit` when local accessors are needed. A CUDA launch returns
  nothing, so no `sycl::event` is created: this saves about 1.3 µs per launch on the
  CUDA backend. Launches through a kernel pointer become a host-side dispatch over
  the kernels the pointer is assigned. CUDA evaluates launch arguments
  on the host, so arguments that the device lambda can't evaluate itself (calls,
  globals, `a[i]`, `p->x`, `*p`) are hoisted to host locals first.
* `cudaMemset` on device memory and device-to-device `cudaMemcpy` don't block
  the host in CUDA, and they don't in the translation either when the program
  uses no explicit streams (with streams, a host wait keeps the CUDA
  legacy-stream ordering).
* Kernel parameters that are by-value structs the kernel never writes become
  `cu2sycl::arg_t<T>` (or `T&` for a deduced template type). Their launch
  arguments go through `cu2sycl::stage(q, x)`, which copies structs of 256 bytes
  or more into a per-queue device arena. DPC++'s launch cost grows by about
  10 ns per argument byte, and it copies such structs into per-thread local
  memory when they are indexed at run time. HeCBench `axpby` goes from 0.07× to
  0.83× of CUDA, and `scatter` from 0.05× to about 1×.
* Implicit parameters go *before* defaulted parameters and parameter packs, so
  calls that rely on defaults keep compiling. Device functions and kernels that
  are defined in one `.cu` and declared or launched from another get
  `SYCL_EXTERNAL`.
* Status-returning APIs keep working inside expressions (`CUDA_CHECK(cudaMalloc(...))`):
  they become `(stmt, 0)`. SYCL reports errors through exceptions.
* Events use `sycl_ext_oneapi_profiling_tag` where the device supports it, so
  `cudaEventElapsedTime` is a device-timestamp difference like CUDA's. Elsewhere
  a `host_task` records the completion time.

## The runtime headers

`runtime/cu2sycl/runtime.hpp` (header-only, depends only on `<sycl/sycl.hpp>`)
provides what SYCL 2020 has no spelling for: CUDA-layout vector types and
`dim3`, streams/events, device symbols, the type-generic atomics
(`cu2sycl::atomic_add<local_space>(p, v)` deduces `T`), CUDA-exact shuffles,
and cooperative-groups `thread_block`/`thread_block_tile`. Device code
otherwise stays plain SYCL.

The other headers in `runtime/cu2sycl/` replace CUDA libraries and headers.
The translator maps each CUDA include to its replacement, and they are copied
next to the output:

| CUDA | cu2sycl header | notes |
|---|---|---|
| cuBLAS, cuBLASLt, legacy `cublas.h` | `cublas.hpp`, `cublas_level12.hpp`, `cublas_legacy.hpp` | GEMMs run cu2sycl's SYCL kernels (tensor cores through `joint_matrix` on NVIDIA sm_70+). Define `CU2SYCL_USE_ONEMKL` (or `CU2SYCL_USE_ONEMATH`) and link the library to send supported GEMMs to oneMKL / oneMath |
| cuFFT | `cufft.hpp` | plain SYCL, no oneMKL |
| cuRAND (host and device API) | `curand.hpp` | |
| cuSPARSE | `cusparse.hpp` | subset |
| cuSOLVER dense (`cusolverDn*`) | `cusolver.hpp` and helpers | subset, plain SYCL |
| Thrust | `thrust.hpp` | plain SYCL |
| CUB | `cub.hpp` | block and warp primitives; device-wide reduce, scan, radix sort, segmented sort/reduce, select, run-length encode. Other device-wide algorithms (histogram, merge sort, partition, ...) are reported as errors |
| libcu++ / CCCL (`cuda/std/...`, barrier, pipeline) | `cccl.hpp`, `cuda_std.hpp`, `cuda_barrier.hpp`, `cuda_pipeline_lib.hpp` | |
| texture objects, CUDA arrays | `texture.hpp` | in software: ordinary global loads, no texture cache |
| `cuda_fp16.h`, `cuda_bf16.h` | `fp16.hpp` | |
| `cuda_fp8.h` | `fp8.hpp` | E4M3/E5M2 conversions |
| `mma.h` (WMMA) | `wmma.hpp` | |
| `cuComplex.h` | `cucomplex.hpp` | |
| inline PTX helpers | `ptx.hpp` | NVPTX fast paths |
| NVTX | `nvtx.hpp` | no-ops |

Two backend workarounds live there too. On the CUDA backend, DPC++ 7.2 lowers
`float` atomic add to a compare-exchange loop and has no 64-bit
compare-exchange, so `cu2sycl::atomic_add<float>` and 64-bit `atomic_cas` emit
`atom.<scope>.add.f32` / `atom.<scope>.cas.b64` directly when compiling for
NVPTX. Every other target uses `sycl::atomic_ref`. On HeCBench this is the
difference between 0.07× and 0.95× of CUDA for `jacobi` (one contended float
atomic per block).
`cu2sycl/cucomplex.hpp` has the same arithmetic as the CUDA header, and the
fp8 conversions are checked against nvcc. `cooperative_groups::coalesced_threads()` is
built on the opportunistic group from `sycl_ext_oneapi_non_uniform_groups`.

Some translation steps exist only for performance, because nvcc does them
implicitly:
* `pow` of literals is folded when the result is exactly representable.
* Small constant loops that index per-thread arrays get `#pragma unroll`.
* Small innermost loops with a run-time trip count get `#pragma unroll 4`, nvcc's factor.
* Kernel structs are staged, as described under *Host side*.
* Launch arguments that are constant macros (`#define MODULUS 17`) stay in the
  kernel call instead of being hoisted into host variables, so they fold into
  the kernel like the CUDA program's literal arguments.
* Inlining, FMA contraction and read-only-cache loads, as in the table above.

## Known limitations

* Not supported:
  * dynamic parallelism (kernel launches from device code; an error at
    translation time);
  * recursion in device code (SYCL does not allow it);
  * grid-wide `cooperative_groups` synchronization (`this_grid().sync()`
    has no SYCL 2020 equivalent: a warning, and it traps at run time);
  * cooperative launches and CUDA graphs that edit or inspect graph nodes
    (these calls return a CUDA error; plain stream-capture graphs work);
  * the CUDA driver API and surfaces;
  * these libraries, reported as errors at translation time: cuDNN, NCCL,
    cuTENSOR, NVRTC, NPP, nvJPEG, cuFile, cuDLA, NVML, cuSOLVER sparse and
    refactorization, libcu++ `annotated_ptr`, CUB's `cub/device/` and
    `cub/agent/` headers included directly, and the CUB device-wide
    algorithms `cub.hpp` lacks;
  * fp8 arithmetic (only the conversions).
* Library coverage is a subset of each CUDA library: a function the runtime
  header lacks is a compile error in the SYCL build.
* Inline PTX is kept as written and compiled only in the NVPTX device pass,
  so it works only on NVIDIA GPUs.
* There is no full C++ semantic analysis. Overloaded device functions share
  implicit parameters by name. A `__constant__`/`__device__` variable template
  named with a device function's own template parameters (`v<T>` inside
  `f<T>`) is resolved at the launch assuming the kernel uses the same names
  (a warning says so).
* Shuffles, votes and `__syncwarp` with a partial member mask run with that mask on
  NVIDIA. On other devices, and for other warp operations, masks are assumed to be full.
