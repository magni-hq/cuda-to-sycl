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

### Build notes

- **More than `INT_MAX` work-items in one launch.** DPC++ assumes by default
  that global ids fit in an `int` (`-fsycl-id-queries-fit-in-int`) and aborts
  a larger launch at run time. A source translator cannot change compiler
  flags, so cu2sycl warns instead (`ID-RANGE-INT`): when a launch's work-item
  count is a constant above `INT_MAX`, or its grid is computed from a 64-bit
  value. Build such programs with `-fno-sycl-id-queries-fit-in-int`.
- **CUDA version guards.** `CUDA_VERSION`, `CUDART_VERSION` and
  `__CUDACC_VER_*__` are not defined in the SYCL build, so `#if CUDA_VERSION >= …`
  selects the older branch; cu2sycl warns (`VERSION-GUARD`). CUDA 12's
  `__nv_atomic_*` builtins are translated (`cu2sycl::nv_atomic_*`, mapped to
  `sycl::atomic_ref` with the same memory order and scope) in both branches.
- **Device and queue.** The runtime's default queue is an in-order queue on
  the device chosen by `sycl::default_selector_v` (`ONEAPI_DEVICE_SELECTOR`
  applies); streams are in-order queues on the same device. Hand-written
  additions can use `cu2sycl::default_queue()`.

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
183 programs that need no CUDA libraries, input files or multiple GPUs. For each one:

* the CUDA program was built with nvcc;
* HeCBench's own SYCL port was built with DPC++;
* the CUDA program was translated by cu2sycl, with no edits, and built with DPC++;

and all three ran back to back on the same NVIDIA L4.

| | builds | passes | speed vs CUDA (158 where all pass) | vs native SYCL |
|---|---|---|---|---|
| CUDA (nvcc) | 182/183 | 169/183 | 1.00× | |
| HeCBench native SYCL port | 178/183 | 159/183 | 0.902× | 1.00× |
| **cu2sycl** (from the CUDA program) | **183/183** | **169/183** | **1.004×** | **1.114×** |

* **Parity with CUDA.** Over the 168 programs where both CUDA and cu2sycl pass, the
  geomean is 1.004× and the median 0.999×; 136 are within ±10% of CUDA. No program
  that passes under the native port fails under cu2sycl. One program passes under
  CUDA only: `bn` runs for about 170 s under nvcc, and both SYCL builds hit the
  harness's 240 s limit.
* **Against the native port.** cu2sycl is faster on 36 programs, within ±3% on 101
  and slower on 21. It passes 10 programs that the native port fails, including
  `atomicPerf`, `bh`, `marchingCubes`, `scatter` and `filter`.
* **What closed the gap.** DPC++ is a good compiler, but a straight translation hits a
  few costs that nvcc doesn't have. cu2sycl handles each one:
  * Event-free launches and copies (`sycl_ext_oneapi_enqueue_functions`).
  * Large by-value kernel structs staged in device memory: launch cost grows about
    10 ns per argument byte, and run-time-indexed structs end up in local memory.
  * Native PTX for `float` atomic add, 64-bit CAS and `atomicInc`/`atomicDec`; DPC++
    7.2 makes these compare-exchange loops.
  * `#pragma unroll` on small constant loops over per-thread arrays, which nvcc
    unrolls on its own, and nvcc's factor of 4 on small run-time loops.
  * `pow` of literals folded at translation time.
  * nvcc's defaults where DPC++ differs: inlined `__device__` functions, FMA
    contraction, read-only-cache loads for `const __restrict__` kernel arguments,
    correctly rounded `sqrtf`, `abs.f32` for `fabsf` and native `shfl.sync`.
  * Constant-macro launch arguments kept as literals, so DPC++ can fold them.

  These take `jacobi` from 0.06× to 0.95× of CUDA, `scatter` from 0.06× to 0.99×,
  `axpby` from 0.07× to 0.83× and `geglu` from 0.81× to 1.00×. HeCBench's own
  `jacobi` and `axpby` ports stay at 0.07×, and its `scatter` port doesn't build.
* **Remaining gaps.** 19 programs run below 0.9× of CUDA under cu2sycl. On 14 of
  them the hand-written port is also below 0.95×, which points at DPC++ code
  generation: 16-byte struct copies split into 64-bit accesses (`shmembench`),
  launch overhead (`is`), local-memory arrays (`nqueen`), and loops that nvcc
  unrolls further than LLVM (`bezier-surface`). The native port fails
  `atomicIntrinsics`. Three vary between runs: `md5hash` measured 1.59× and
  `quicksort` 0.95× in other runs of the same translation, and `merge` is noisy. On `chi2` the
  kernel's PTX matches the hand port's, so the gap is in instruction scheduling.
* **What is timed.** Ratios use each program's GPU timing lines. Timers that cover a
  program's own CPU reference code ("serial time", "CPU time", "host time") are left
  out, because they compare host compilers rather than GPU code.

### Sealed hold-out set

The translator was tuned on the suite above. As a check against overfitting, 47
other HeCBench programs are kept sealed: only aggregates are reported, and the
translator is not changed in response to individual results
([bench/holdout/README.md](bench/holdout/README.md)). On the latest run, cu2sycl
passes 44/47, CUDA 45/47 and the native port 43/47. Over the 43 programs where all
three pass, cu2sycl runs at 0.942× of CUDA (median 0.984×) and the native port at
0.943× (median 0.996×). The clean set leaves out the 3 programs whose defects led to
translator changes. On it, cu2sycl passes 42/44 and runs at 0.939× of CUDA, against
0.940× for the native port. Summary: [bench/results/holdout.md](bench/results/holdout.md).

### Across GPUs

The same suite and harness were run on three NVIDIA GPUs. Each GPU uses binaries built
for its own SM. Speed is relative to CUDA on that GPU, over programs where all three
variants pass:

| GPU | CUDA passes | native SYCL passes | cu2sycl passes | native SYCL geomean | cu2sycl geomean | cu2sycl median |
|---|---|---|---|---|---|---|
| L4 | 167/183 | 157/183 | 167/183 | 0.892× | 0.995× | 0.998× |
| A10G | 169/183 | 158/183 | 168/183 | 0.866× | 1.004× | 0.998× |
| A100 40GB | 168/183 | 159/183 | 169/183 | 0.857× | 0.998× | 0.996× |

Summary: [bench/results/hecbench_gpus.md](bench/results/hecbench_gpus.md). Rerun with
`python bench/hecbench/hec.py gpus --gpus L4,A10G,A100`.

### Against Intel SYCLomatic

The same 183 programs were also migrated with Intel SYCLomatic (`c2s` 20260928,
default options plus the Makefile's `-I`/`-D` flags). Its output was built with no
edits, using the same DPC++ and flags plus the dpct helper headers. All four variants
ran in the same L4 containers, best of 2 rounds:

| | passes | speed vs CUDA (141 where all four pass): geomean | median |
|---|---|---|---|
| CUDA (nvcc) | 167/183 | 1.00× | 1.00× |
| HeCBench native SYCL port | 159/183 | 0.848× | 0.999× |
| SYCLomatic (c2s, unedited) | 147/183 | 0.871× | 0.998× |
| **cu2sycl** | **167/183** | **1.005×** | **0.997×** |

* **Typical programs.** On the 146 programs both pass, cu2sycl and SYCLomatic are
  within ±3% on 104. cu2sycl is faster on 29 and slower on 13. The median ratio is
  1.000×.
* **The outliers.** The geomean (1.149× in cu2sycl's favour) comes from a few
  programs where SYCLomatic's output, like the hand-written port, is far behind CUDA:
  `ring`, `jacobi`, `axpby`, `stddev`. SYCLomatic's biggest wins are `ecdh` and `rfs`,
  at about 1.6× faster.
* **Failures.** cu2sycl passes 21 programs that SYCLomatic fails:
  * 14 SYCLomatic outputs don't compile. c2s exits 0 but leaves `__nv_atomic_*`,
    `cooperative_groups` and newer runtime APIs untranslated.
  * 4 time out.
  * 3 give wrong results or abort.

  SYCLomatic passes one program cu2sycl failed in that run, `storeKVCache`. There the
  CUDA program itself ends in a CUDA error (out of memory) and SYCLomatic reproduces
  its exit code. cu2sycl now reports the same error and exit code.
* **Warnings.** c2s emitted 4926 `DPCT1xxx` warnings across 150 programs. These are
  places where it asks for manual review.
* **Not yet measured.** This comparison has not been run on the sealed hold-out set.

Details: [bench/results/hecbench_syclomatic.md](bench/results/hecbench_syclomatic.md).

Full per-program table: [bench/results/hecbench.md](bench/results/hecbench.md).
How to rerun it: [bench/README.md](bench/README.md#hecbench-translated-vs-hand-written-sycl).

## Tests

```bash
python -m pytest -q            # 406 unit tests + 55 compile-and-run programs
```

The 55 programs in `tests/programs/` exercise semantics such as out-of-range
shuffles, width-16 shuffles, warp lane order in 2-D/3-D blocks, unsigned index
wraparound, aliased dynamic shared memory, `atomicInc` wraparound, streams and
events, variable-template `__constant__` symbols and correctly rounded `sqrtf`.
Each is translated, compiled with DPC++ and run on the SYCL CPU device.
`python -m modal run tools/modal_gpu_programs.py` builds them for an NVIDIA GPU
instead (DPC++ nvptx64, plus nvcc as a check of each test) and runs them there.
The WSL toolchain is set up with `tools/setup_wsl.sh`; the program tests are
skipped when that toolchain isn't present. `python -m modal run tools/modal_tests.py`
runs the whole suite, program tests included, in a Modal CPU container with the
same toolchain instead.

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
cooperative groups, CUDA libraries (cuBLAS/thrust/CUB), inline PTX, the driver API,
and `__half` and fp8 arithmetic (fp8 conversions are supported). Warp masks are assumed to be full; a partial mask
produces a warning.
