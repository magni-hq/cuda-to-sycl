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
   * **Shared-memory placement**: `__shared__` arrays are hoisted to
     `sycl::local_accessor` at the launch site (portable SYCL 2020). That is
     impossible when the size depends on template parameters that aren't explicit
     at the launch, or when the kernel is launched from another translation unit.
     In those cases the array falls back to `group_local_memory_for_overwrite`
     and a note says why.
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
| `__shfl_down_sync` etc. | `cu2sycl::shfl_down`: an out-of-range lane returns its own value (CUDA semantics; SYCL leaves it unspecified), `width` supported | `--warp fast`: raw `sycl::shift_group_left` |
| `__shfl_xor_sync` (full width) | `sycl::permute_group_by_xor`, already exact | — |
| `__shared__` | hoisted `local_accessor` | `--shared group-local` |
| global id idiom | `blockIdx.x*blockDim.x+threadIdx.x` → `item.get_global_id(0)`; with a `(size_t)` cast → native `size_t` | `--no-peephole` |
| sub-group size | `[[sycl::reqd_sub_group_size(32)]]` only on kernels that (transitively) use warp operations, `warpSize` or tiles | — |

## Host side

* `cudaStream_t` → `sycl::queue*` (`nullptr` = default stream). All queues are
  in-order, matching CUDA stream ordering. `cudaDeviceSynchronize` waits for
  every queue created through the runtime.
* Memory → USM. `cudaMalloc(&p, n * sizeof(T))` becomes
  `p = sycl::malloc_device<T>(n, q)` when `p`'s declaration can be found,
  otherwise a `static_cast` or `void**` form.
* A launch becomes `q.parallel_for(nd_range, [=](nd_item) { kernel(args..., item, ...); })`,
  or `q.submit` when local accessors are needed. CUDA evaluates launch arguments
  on the host, so arguments that the device lambda can't evaluate itself (calls,
  globals, `a[i]`, `p->x`, `*p`) are hoisted to host locals first.
* `cudaMemset` on device memory and device-to-device `cudaMemcpy` don't block
  the host in CUDA, and they don't in the translation either when the program
  uses no explicit streams (with streams, a host wait keeps the CUDA
  legacy-stream ordering).
* Implicit parameters go *before* defaulted parameters and parameter packs, so
  calls that rely on defaults keep compiling. Device functions and kernels that
  are defined in one `.cu` and declared or launched from another get
  `SYCL_EXTERNAL`.
* Status-returning APIs keep working inside expressions (`CUDA_CHECK(cudaMalloc(...))`):
  they become `(stmt, 0)`. SYCL reports errors through exceptions.
* Events use `sycl_ext_oneapi_profiling_tag` where the device supports it, so
  `cudaEventElapsedTime` is a device-timestamp difference like CUDA's. Elsewhere
  a `host_task` records the completion time.

## The runtime header

`runtime/cu2sycl/runtime.hpp` (~500 lines, header-only, depends only on
`<sycl/sycl.hpp>`) provides what SYCL 2020 has no spelling for: CUDA-layout
vector types and `dim3`, streams/events, device symbols, the type-generic
atomics (`cu2sycl::atomic_add<local_space>(p, v)` deduces `T`), CUDA-exact
shuffles, and cooperative-groups `thread_block`/`thread_block_tile`. Everything
else in the output is plain SYCL.

Two backend workarounds live there too. On the CUDA backend, DPC++ 7.2 lowers
`float` atomic add to a compare-exchange loop and has no 64-bit
compare-exchange, so `cu2sycl::atomic_add<float>` and 64-bit `atomic_cas` emit
`atom.<scope>.add.f32` / `atom.<scope>.cas.b64` directly when compiling for
NVPTX. Every other target uses `sycl::atomic_ref`. On HeCBench this is the
difference between 0.07× and 0.95× of CUDA for `jacobi` (one contended float
atomic per block).
`cuComplex.h` maps to `cu2sycl/cucomplex.hpp`, which has the same arithmetic as
the CUDA header.

## Known limitations

* Not supported: textures/surfaces, dynamic parallelism, `grid_group`,
  CUDA libraries (cuBLAS, cuFFT, thrust, CUB), inline PTX, the driver API,
  `__half`.
* There is no full C++ semantic analysis. Overloaded device functions share
  implicit parameters by name. Kernels launched through function pointers,
  `__constant__` variable templates and `cooperative_groups::coalesced_threads`
  aren't translated.
* Warp masks are assumed to be full. A partial mask produces a warning.
