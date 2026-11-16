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
| **cu2sycl** | **12/12** | **12/12** | **0.95×** | **0.26 s** | **1** | **1734** |
| cu2sycl-fast | 12/12 | 12/12 | 0.96× | 0.29 s | 1 | 1734 |
| SYCLomatic | 12/12 | 12/12 | 0.92× | 2.00 s | 101 | 2054 |
| hand-written SYCL | 12/12 | 12/12 | 0.88× | – | – | 1318 |

* cu2sycl is at least as fast as SYCLomatic on 11 of 12 kernels; the exception is
  the transfer-bound `saxpy_streams` (see below). The output needs no
  manual edits: the whole corpus produced one warning, an `#if __CUDA_ARCH__ >= 600`
  that is treated as device-only. SYCLomatic produced 101 `DPCT1xxx` review warnings.
* `matmul_tiled` is a DPC++ code-generation gap, not a translation gap: every SYCL
  variant runs at 0.73× of CUDA there, the hand-written one included.
* `saxpy_streams` is transfer-bound and depends on the host. In this run the CUDA
  build was faster than every SYCL build; a separate rerun put all five variants at
  12.9 ms.
* The hand-written references lose on `nbody` and `atomics_misc`, because the expert
  port chose a different algorithm.

Full tables, including per-kernel times, LOC and helper usage:
[bench/results/modal.md](bench/results/modal.md). The CPU run (Intel OpenCL CPU
device, under WSL) is in [bench/results/local.md](bench/results/local.md).
Instructions for running the benchmarks are in [bench/README.md](bench/README.md).

## Against hand-written SYCL at scale (HeCBench)

[HeCBench](https://github.com/zjin-lcf/HeCBench) provides each of its benchmarks as
separate hand-written CUDA and SYCL programs. Every self-contained pair was used:
181 programs that need no CUDA libraries, input files or multiple GPUs. For each one:

* the CUDA program was built with nvcc;
* HeCBench's own SYCL port was built with DPC++;
* the CUDA program was translated by cu2sycl, with no edits, and built with DPC++;

and all three ran back to back on the same NVIDIA L4.

| | builds | passes | speed vs CUDA (154 where all pass) | vs native SYCL |
|---|---|---|---|---|
| CUDA (nvcc) | 180/181 | 167/181 | 1.00× | |
| HeCBench native SYCL port | 176/181 | 159/181 | 0.892× | 1.00× |
| **cu2sycl** (from the CUDA program) | **175/181** | **162/181** | **0.975×** | **1.092×** |

* Against the native port, cu2sycl is faster on 25 programs, within ±3% on 111 and
  slower on 18.
* cu2sycl passes 7 programs that the native port fails: `asta`, `atomicPerf`, `bh`,
  `marchingCubes`, `ntt`, `pso` and `scatter`. Four of those native ports don't even
  build. The native port passes 4 that cu2sycl can't translate: `blockAccess` and
  `btree` (CUB-style block classes), `f8cast` (fp8) and `matrixT` (kernels launched
  through function pointers).
* **Where the gap closed.** On NVIDIA, DPC++ 7.2 compiles `float` atomic add into a
  compare-exchange loop and has no 64-bit compare-exchange at all. cu2sycl's runtime
  emits the native PTX atomics instead. That alone takes `jacobi` from 0.06× to
  0.95× of CUDA, and `stddev` from 0.08× to 1.00×; HeCBench's own ports stay at
  0.07×/0.08×.
* **Where the native ports win.** In the three biggest cases (`atomicCAS`, `ecdh`,
  `rfs`) cu2sycl matches CUDA (1.0–1.3×) and the hand port is faster than CUDA
  itself, so the port does something different from the CUDA original.
* **Remaining gaps.** 29 programs run below 0.9× of CUDA under cu2sycl. On 27 of them
  the hand-written port is also below 0.95×, which points at the compiler, not the
  translation. The two cu2sycl-specific ones are `nbnxm` (warp code in 3-D blocks,
  where cu2sycl rebuilds CUDA's lane order) and `threadfence`.

Full per-program table: [bench/results/hecbench.md](bench/results/hecbench.md).
How to rerun it: [bench/README.md](bench/README.md#hecbench-translated-vs-hand-written-sycl).

## Tests

```bash
python -m pytest -q            # 256 unit tests + 24 compile-and-run programs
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

The following are not supported: textures, dynamic parallelism, grid-wide and
coalesced cooperative groups, CUDA libraries (cuBLAS/thrust/CUB), inline PTX, the
driver API, `__half`/fp8, kernels launched through function pointers, and
`__constant__` variable templates. Warp masks are assumed to be full; a partial mask
produces a warning.
