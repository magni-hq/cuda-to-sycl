# cu2sycl: a CUDA → SYCL 2020 compiler

`cu2sycl` is a source-to-source compiler that turns CUDA C++ (runtime API) into
standard SYCL 2020. The output stays readable: it keeps your formatting and
comments, uses plain SYCL wherever SYCL has a direct equivalent, and relies only on
a small header-only runtime (`cu2sycl/runtime.hpp`) for the things SYCL has no
spelling for.

It is pure Python with no dependencies. It needs neither CUDA headers nor a Clang
installation.

```bash
pip install -e .
cu2sycl src/ -o sycl_out              # translate a project (all .cu/.cuh, cross-file analysis)
cu2sycl kernel.cu --stdout            # print one translation
icpx -fsycl -I sycl_out/include sycl_out/*.cpp       # or open-source DPC++ clang++ -fsycl
```

## Example

```cuda
template <unsigned BLOCK>
__global__ void reduce(const float* in, float* out, size_t n) {
  __shared__ float sdata[BLOCK];
  const unsigned tid = threadIdx.x;
  ...
  v += __shfl_down_sync(0xffffffff, v, offset);
}
reduce<256><<<blocks, 256>>>(d_in, d_out, n);
```
becomes
```cpp
template <unsigned BLOCK>
void reduce(const float* in, float* out, size_t n,
            const sycl::nd_item<1>& item, float (&sdata)[BLOCK]) {
  const unsigned tid = unsigned(item.get_local_id(0));
  ...
  v += cu2sycl::shfl_down(item.get_sub_group(), v, offset);
}
q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> sdata_acc(sycl::range<1>(256), cgh);
    cgh.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(blocks) * 256, sycl::range<1>(256)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
            reduce<256>(d_in, d_out, n, item, *reinterpret_cast<float(*)[256]>(&sdata_acc[0]));
        });
});
```

## What it handles

- **Implicit-state threading.** In CUDA, `threadIdx`, `__shared__` arrays,
  dynamic shared memory and `__constant__`/`__device__` globals are ambient. In
  SYCL they must be passed explicitly. A project-wide call-graph analysis adds
  exactly the parameters each device function needs and propagates them through
  helper chains, templates and headers.
- **Index-space inference.** Each kernel gets the smallest nd_range that covers
  it (1-D, 2-D or 3-D), based on its index usage and every launch site.
  `blockIdx.x*blockDim.x+threadIdx.x` (in any operand order, with or without a
  cast) is recognized and becomes `item.get_global_id(0)`.
- **Exact warp semantics.** Shuffles keep CUDA's out-of-range and `width`
  behavior. Ballot, vote, `__syncthreads_count` and cooperative-groups
  `thread_block`/`thread_block_tile`/`reduce` are supported. Sub-group size 32 is
  required only where warps are actually used. For warp-using kernels with
  multi-dimensional blocks, cu2sycl rebuilds CUDA's lane order (x fastest) over a
  1-D range, because SYCL leaves sub-group layout unspecified for N-D work-groups.
- **Shared memory.** `__shared__` arrays become portable `local_accessor`s, with
  template-argument substitution at the launch site. They fall back to
  `group_local_memory` when hoisting is impossible (for example, sizes from deduced
  template parameters). `extern __shared__` aliases work, as do volatile and
  multi-declarator forms.
- **Type-aware rewriting.** A small expression typer rewrites `expf`/`fmaxf`/…
  to SYCL builtins only when the argument types are provably correct.
  `cudaMalloc(&p, n*sizeof(float))` becomes `p = sycl::malloc_device<float>(n, q)`.
- **Host API.** Covers streams (in-order queues), asynchronous events, USM
  (device, host and managed memory), memset/2-D copies, symbols,
  device-properties queries, and error-check macros (status-returning calls keep
  working inside expressions).
- **Preprocessor.** `#if 0` regions are skipped, `__CUDA_ARCH__` becomes
  `__SYCL_DEVICE_ONLY__`, and macro bodies that contain CUDA constructs are
  translated.

See [docs/DESIGN.md](docs/DESIGN.md) for the architecture and the
faithful-vs-fast semantic switches (`--index-type`, `--warp`, `--shared`).

## Benchmark

There are 12 CUDA programs (reduction, tiled matmul, transpose, histogram, stencil,
softmax, n-body, scan, SpMV, streams, atomics, …). Each one checks its own results.
Five variants of each were built and run on the same **NVIDIA L4**:

* `cuda`: nvcc
* `cu2sycl`: this compiler
* `syclomatic`: Intel SYCLomatic `c2s`, with no manual edits
* `handwritten`: an expert SYCL 2020 port
* `cu2sycl-fast`: an ablation of `cu2sycl` with `--warp fast --index-type native`

All SYCL variants were built with open-source DPC++ 7.2 for `nvptx64`.

| variant | compiles | passes | geomean speed vs CUDA | translate time | translator warnings | generated LOC |
|---|---|---|---|---|---|---|
| CUDA (nvcc) | 12/12 | 12/12 | 1.00× | – | – | 1576 |
| **cu2sycl** | **12/12** | **12/12** | **0.95×** | **0.49 s** | **1** | **1739** |
| cu2sycl-fast | 12/12 | 12/12 | 0.95× | 0.49 s | 1 | 1739 |
| SYCLomatic | 12/12 | 12/12 | 0.94× | 2.55 s | 101 | 2054 |
| hand-written SYCL | 12/12 | 12/12 | 0.89× | – | – | 1318 |

* cu2sycl is faster than SYCLomatic on 11 of 12 kernels; on `spmv_csr` it is
  2.5% slower. It is within 3% of CUDA on 8 kernels and within 7% on all but
  one. The exception, `matmul_tiled`, is a DPC++ code-generation gap rather than
  a translation gap: every SYCL variant runs at 0.73× of CUDA there, the
  hand-written one included.
* The output needs no manual edits. The whole corpus produced one warning, an
  `#if __CUDA_ARCH__ >= 600` that is treated as device-only. SYCLomatic produced
  101 `DPCT1xxx` review warnings, and cu2sycl's output has 15% fewer lines.
* The faithful defaults (CUDA-exact shuffles, 32-bit indices) cost nothing
  measurable compared with the `fast` ablation.
* The hand-written references lose on `nbody` and `atomics_misc` (the expert
  port chose a different algorithm), which is why "vs hand-written" geomeans
  exceed 1.

Full tables, including per-kernel times, LOC and helper usage:
[bench/results/modal.md](bench/results/modal.md). The CPU run (Intel OpenCL CPU
device, under WSL) is in [bench/results/local.md](bench/results/local.md).
Instructions for running the benchmarks are in [bench/README.md](bench/README.md).

## Tests

```bash
python -m pytest -q            # 241 unit tests + 24 compile-and-run programs
```

The 24 programs in `tests/programs/` exercise semantics such as out-of-range
shuffles, width-16 shuffles, warp lane order in 2-D/3-D blocks, unsigned index
wraparound, aliased dynamic shared memory, `atomicInc` wraparound, streams and
events. Each is translated, compiled with DPC++ and run on the SYCL CPU device.
The WSL toolchain is set up with `tools/setup_wsl.sh`; the program tests are
skipped when that toolchain isn't present.

## Layout

```
src/cu2sycl/        lexer, parser, analysis, type inference, code generation, CLI
src/cu2sycl/runtime header-only cu2sycl/runtime.hpp
tests/              unit tests + semantic test programs
bench/kernels/      CUDA programs + hand-written SYCL references
bench/harness/      benchmark driver (local WSL / Modal GPU)
tools/              reproducible toolchain setup (DPC++, OpenCL CPU, SYCLomatic, CUDA headers)
```

## Limitations

The following are not supported: textures, dynamic parallelism, grid-wide
cooperative groups, CUDA libraries (cuBLAS/thrust/CUB), inline PTX, the driver
API and `__half`. Warp masks are assumed to be full; a partial mask produces a
warning.
