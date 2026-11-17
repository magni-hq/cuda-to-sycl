# HeCBench: cu2sycl vs Intel SYCLomatic (NVIDIA L4, 610.57.04)

HeCBench commit `4426c9fbdb`, the 183 programs of `bench/hecbench/suite.json`. Four variants of each program: the CUDA program built with nvcc, HeCBench's hand-written SYCL port, cu2sycl's translation of the CUDA program, and Intel SYCLomatic's (`c2s` 20260928) migration of the same CUDA program. c2s ran with its default options plus the `-I`/`-D` flags of the CUDA Makefile; its output was compiled unmodified with the same DPC++ (v7.2.0) and flags as the cu2sycl translation (nvptx64, `-O3`, `-std=c++17`) plus the dpct helper headers. A migration or compile failure counts as a failure; there are no hand edits. All four variants of a program run back to back in the same GPU container, best of 2 rounds with alternating order. Verdicts are the same as in `hecbench.md` (no failure output, CUDA's exit code, a PASS line if CUDA prints one, CUDA's checksums).

| variant | builds | passes |
|---|---|---|
| CUDA (nvcc) | 182/183 | 167/183 |
| native SYCL (HeCBench port) | 178/183 | 159/183 |
| cu2sycl (from the CUDA program) | 182/183 | 167/183 |
| SYCLomatic c2s (from the CUDA program) | 168/183 | 147/183 |

Speed vs CUDA on the **141** programs where all four variants pass (higher = faster; capped = every ratio above 1.1× counted as 1.1×):

| vs CUDA | geomean | median | capped geomean | within ±10% |
|---|---|---|---|---|
| native SYCL (HeCBench port) | 0.848× | 0.999× | 0.836× | 102/141 |
| cu2sycl (from the CUDA program) | 1.005× | 0.997× | 0.969× | 112/141 |
| SYCLomatic c2s (from the CUDA program) | 0.871× | 0.998× | 0.840× | 102/141 |

cu2sycl vs SYCLomatic head-to-head on the **146** programs both pass (ratio = cu2sycl speed / SYCLomatic speed):

| cu2sycl faster (>3%) | within ±3% | cu2sycl slower (>3%) | geomean | median |
|---|---|---|---|---|
| 29 | 104 | 13 | 1.149× | 1.000× |

Only cu2sycl passes: 21 programs. Only SYCLomatic passes: 1 program.

SYCLomatic diagnostics: 4926 `DPCT1xxx` warnings in the migrated sources, in 150 of 183 programs. c2s exited with an error on 0 programs; the migrated output of 15 more did not compile. c2s time per program: median 2.0 s, total 473 s.

Only cu2sycl passes: `atomicCAS`, `atomicIntrinsics`, `atomicPerf`, `base64e`, `bh`, `bincount`, `bitpacking`, `blockAccess`, `complex`, `dpid`, `expdist`, `f8cast`, `filter`, `jenkins-hash`, `marchingCubes`, `perlin`, `prefetch`, `quicksort`, `radixsort`, `scatter`, `sdma`.

Only SYCLomatic passes: `storeKVCache`.

## Notes

* **Head-to-head is outlier-driven.** The median cu2sycl/SYCLomatic ratio is 1.000×
  and 104 of 146 programs are within ±3%. The 1.149× geomean comes from a few programs
  where SYCLomatic's output runs at the speed of HeCBench's hand-written port rather
  than CUDA's: `ring` (1741×), `jacobi` (50×), `axpby` (12×), `stddev` (11×),
  `asmooth` (2.3×), `shmembench` (2.1×). SYCLomatic is faster on 13 programs, most
  by under 10%; the largest gaps are `ecdh` (0.63×), `rfs` (0.64×), `merge` (0.69×) and
  `pso` (0.70×).
* **Why SYCLomatic fails where cu2sycl passes.** 14 of the 21 programs fail to compile.
  c2s exits 0 on every program, but leaves CUDA constructs it does not handle in place:
  `__nv_atomic_*` / `__NV_ATOMIC_RELAXED` (`atomicCAS`, `scatter`, `f8cast`),
  `cooperative_groups` (`filter`), device attributes (`bincount`, `sdma`), `cudaMemLocation`
  (`prefetch`), and template / macro rewrites that do not compile (`bitpacking`,
  `blockAccess`, `complex`, `expdist`, `quicksort`, `radixsort`, `perlin`). Four programs time out at
  240 s, as HeCBench's own port does (`atomicIntrinsics`, `atomicPerf`, `bh`,
  `marchingCubes`). Two give wrong results (`dpid`, `jenkins-hash`), and one aborts in
  the CUDA backend (`base64e`).
* **The one SYCLomatic-only pass.** `storeKVCache`'s CUDA program ends with a CUDA error
  (a null-pointer memset) and exits 1. SYCLomatic's version also prints an error and exits
  1. cu2sycl's version throws a SYCL exception (`NULL pointer argument in memory fill
  operation`) and aborts, so its exit code differs from CUDA's. All kernel timings and
  PASS lines before that point match.
* **Infrastructure.** No GPU run errored or was lost, and no rerun was needed. One CPU
  build container was preempted and restarted by Modal. This run used fresh binaries
  of all four variants, so its CUDA, native-port and cu2sycl numbers are a new
  measurement, not those in `hecbench.md`.
* **Held-out set.** The four-way comparison was not run on the sealed hold-out set
  (`bench/holdout`). The code supports it (`CU2SYCL_HOLDOUT_SYCLOMATIC=1 python -m modal
  run bench/holdout/holdout_modal.py`, then `python bench/hecbench/hec.py c2s-report`),
  and the report then adds an aggregates-only section.

Reproduce: `CU2SYCL_HEC_VOLUME=<scratch volume> python -m modal run bench/hecbench/hec_modal.py::main
--rounds 2 --results hecbench_syclomatic`, then `python bench/hecbench/hec.py c2s-report`.
SYCLomatic's migrated sources are kept locally in `bench/hecbench/_work/c2s_out/`.

Ratios come from the timing lines each program prints (kernel / region timers); † marks programs without comparable timer output, where whole-process wall time is used.

### All programs

| program | cuda | native SYCL | cu2sycl | SYCLomatic | DPCT warnings | cu2sycl / CUDA | SYCLomatic / CUDA | cu2sycl / SYCLomatic |
|---|---|---|---|---|---|---|---|---|
| ace | PASS | PASS | PASS | PASS | 14 | 1.05 | 1.05 | 1.00 |
| adam | PASS | FAIL | PASS | PASS | 0 | 1.24 | 0.72 | 1.73 |
| adv | PASS | PASS | PASS | PASS | 18 | 0.95 | 0.95 | 1.00 |
| aidw | PASS | PASS | PASS | PASS | 24 | 0.97 | 0.96 | 1.01 |
| aligned-types | PASS | PASS | PASS | PASS | 0 | 1.00 | 1.00 | 1.00 |
| asmooth | PASS | PASS | PASS | PASS | 8 | 0.92 | 0.40 | 2.31 |
| asta | PASS | no-build | PASS | PASS | 34 | 1.00 | 1.00 | 1.00 |
| atomicAggregate | PASS | PASS | PASS | PASS | 2 | 1.00 | 1.00 | 1.00 |
| atomicCAS | PASS | PASS | PASS | no-build | 0 | 1.49 | – | – |
| atomicIntrinsics | PASS | TIMEOUT | PASS | TIMEOUT | 4 | 0.84 | – | – |
| atomicPerf | PASS | TIMEOUT | PASS | TIMEOUT | 16 | 1.00 | – | – |
| atomicReduction | PASS | PASS | PASS | PASS | 14 | 0.98† | 0.97† | 1.01† |
| axpby | PASS | PASS | PASS | PASS | 4 | 0.83 | 0.07 | 11.55 |
| babelstream | PASS | PASS | PASS | PASS | 4 | 1.08† | 1.08† | 1.00† |
| backprop | PASS | PASS | PASS | PASS | 22 | 26.15 | 28.78 | 0.91 |
| base64e | PASS | PASS | PASS | FAIL | 10 | 0.93 | – | – |
| bezier-surface | PASS | PASS | PASS | PASS | 2 | 0.72 | 0.72 | 1.00 |
| bh | PASS | TIMEOUT | PASS | TIMEOUT | 46 | 0.99 | – | – |
| bilateral | PASS | PASS | PASS | PASS | 6 | 1.00 | 1.00 | 1.00 |
| bincount | PASS | PASS | PASS | no-build | 12 | 1.00 | – | – |
| binomial | PASS | PASS | PASS | PASS | 10 | 1.10 | 1.10 | 1.00 |
| bitonic-sort | PASS | PASS | PASS | PASS | 16 | 1.00 | 0.99 | 1.01 |
| bitpacking | PASS | PASS | PASS | no-build | 34 | 0.97 | – | – |
| bitpermute | PASS | PASS | PASS | PASS | 16 | 0.65 | 0.62 | 1.05 |
| blockAccess | PASS | PASS | PASS | no-build | 28 | 1.00 | – | – |
| bn | TIMEOUT | TIMEOUT | TIMEOUT | TIMEOUT | 8 | – | – | – |
| bspline-vgh | TIMEOUT | FAIL | TIMEOUT | TIMEOUT | 0 | – | – | – |
| btree | PASS | PASS | PASS | PASS | 36 | 1.00 | 1.00 | 1.00 |
| burger | PASS | PASS | PASS | PASS | 0 | 1.01 | 1.01 | 1.00 |
| car | PASS | PASS | PASS | PASS | 2 | 1.01 | 1.01 | 1.00 |
| cbsfil | PASS | PASS | PASS | PASS | 8 | 1.04 | 1.04 | 1.01 |
| ced | FAIL | FAIL | FAIL | FAIL | 10 | – | – | – |
| chacha20 | PASS | PASS | PASS | PASS | 2 | 1.03 | 0.74 | 1.40 |
| channelShuffle | TIMEOUT | TIMEOUT | TIMEOUT | TIMEOUT | 4 | – | – | – |
| chemv | PASS | PASS | PASS | PASS | 8 | 0.98 | 0.98 | 1.00 |
| chi2 | PASS | PASS | PASS | PASS | 2 | 0.90 | 0.88 | 1.02 |
| clink | FAIL | FAIL | FAIL | FAIL | 2 | – | – | – |
| complex | PASS | PASS | PASS | no-build | 12 | 1.09 | – | – |
| compute-score | PASS | PASS | PASS | PASS | 8 | 0.81 | 0.81 | 1.00 |
| concat | PASS | PASS | PASS | PASS | 0 | 1.00 | 1.00 | 1.00 |
| concurrentKernels | PASS | PASS | PASS | PASS | 8 | 1.17 | 1.17 | 1.00 |
| convolution1D | TIMEOUT | TIMEOUT | no-build | no-build | 18 | – | – | – |
| convolutionSeparable | PASS | PASS | PASS | PASS | 8 | 1.00 | 1.00 | 1.00 |
| cooling | PASS | PASS | PASS | PASS | 6 | 0.84 | 0.84 | 1.00 |
| crc64 | PASS | PASS | PASS | PASS | 0 | 1.00† | 0.99† | 1.00† |
| cross | PASS | PASS | PASS | PASS | 6 | 1.00 | 1.00 | 1.00 |
| crs | PASS | PASS | PASS | PASS | 244 | 0.82 | 0.89 | 0.91 |
| dct8x8 | PASS | PASS | PASS | PASS | 8 | 1.00 | 1.00 | 1.00 |
| degrid | PASS | PASS | PASS | PASS | 0 | 0.97 | 1.02 | 0.95 |
| dense-embedding | TIMEOUT | TIMEOUT | TIMEOUT | TIMEOUT | 6 | – | – | – |
| dpid | PASS | PASS | PASS | FAIL | 26 | 0.95 | – | – |
| dwconv | PASS | PASS | PASS | PASS | 18 | 1.00 | 1.00 | 1.00 |
| ecdh | PASS | PASS | PASS | PASS | 0 | 1.02 | 1.62 | 0.63 |
| eigenvalue | PASS | PASS | PASS | PASS | 4 | 1.02 | 1.02 | 1.00 |
| entropy | PASS | PASS | PASS | PASS | 4 | 0.77 | 0.48 | 1.62 |
| epistasis | PASS | PASS | PASS | PASS | 4 | 0.99 | 0.99 | 1.00 |
| expdist | PASS | PASS | PASS | no-build | 12 | 0.97 | – | – |
| f8cast | PASS | PASS | PASS | no-build | 20 | 0.98 | – | – |
| fft | PASS | PASS | PASS | PASS | 32 | 0.96 | 0.91 | 1.06 |
| filter | PASS | no-build | PASS | no-build | 14 | 0.98 | – | – |
| flip | FAIL | PASS | FAIL | FAIL | 4 | – | – | – |
| floydwarshall | PASS | PASS | PASS | PASS | 2 | 1.00 | 1.01 | 1.00 |
| fluidSim | PASS | PASS | PASS | PASS | 8 | 0.97 | 0.96 | 1.02 |
| fpc | PASS | PASS | PASS | PASS | 4 | 0.93 | 0.92 | 1.02 |
| fresnel | no-build | PASS | PASS | PASS | 20 | – | – | 1.00 |
| fsm | PASS | PASS | PASS | PASS | 22 | 1.00† | 1.00† | 1.00† |
| fwt | PASS | PASS | PASS | PASS | 8 | 0.99 | 0.99 | 1.00 |
| ga | PASS | PASS | PASS | PASS | 2 | 0.83 | 0.83 | 1.00 |
| gabor | PASS | PASS | PASS | PASS | 0 | 0.98 | 0.98 | 1.00 |
| gamma-correction | PASS | PASS | PASS | PASS | 4 | 1.00 | 1.00 | 1.00 |
| gaussian | PASS | PASS | PASS | PASS | 0 | 1.00 | 1.00 | 1.00 |
| geglu | PASS | PASS | PASS | PASS | 6 | 1.00 | 0.82 | 1.21 |
| glu | PASS | PASS | PASS | PASS | 0 | 1.00 | 1.00 | 1.00 |
| gmm | FAIL | FAIL | FAIL | FAIL | 98 | – | – | – |
| goulash | PASS | PASS | PASS | PASS | 4 | 1.00 | 1.00 | 1.00 |
| gpp | PASS | PASS | PASS | PASS | 2 | 0.97 | 0.97 | 1.00 |
| gru2 | PASS | PASS | PASS | PASS | 2 | 0.92 | 0.82 | 1.12 |
| gsplat4d | PASS | PASS | PASS | PASS | 38 | 0.96 | 0.96 | 1.00 |
| haccmk | PASS | PASS | PASS | PASS | 0 | 1.09 | 1.09 | 1.00 |
| heat2d | PASS | PASS | PASS | PASS | 0 | 1.00 | 1.00 | 1.00 |
| hellinger | PASS | PASS | PASS | PASS | 0 | 1.52 | 1.56 | 0.98 |
| histogram | PASS | PASS | PASS | PASS | 6 | 1.04 | 0.58 | 1.80 |
| hmm | PASS | PASS | PASS | PASS | 0 | 0.73 | 0.73 | 1.00 |
| hwt1d | PASS | PASS | PASS | PASS | 12 | 1.43 | 1.12 | 1.28 |
| is | PASS | PASS | PASS | PASS | 44 | 0.59 | 0.49 | 1.20 |
| iso2dfd | PASS | PASS | PASS | PASS | 0 | 0.99 | 0.99 | 1.00 |
| jaccard | PASS | PASS | PASS | PASS | 16 | 1.03 | 1.03 | 1.00 |
| jacobi | PASS | PASS | PASS | PASS | 8 | 0.91 | 0.02 | 49.79 |
| jenkins-hash | PASS | PASS | PASS | FAIL | 2 | 0.98 | – | – |
| kalman | PASS | PASS | PASS | PASS | 2 | 1.00 | 1.00 | 1.00 |
| keccaktreehash | PASS | PASS | PASS | PASS | 2 | 1.64 | 1.01 | 1.62 |
| keogh | PASS | PASS | PASS | PASS | 4 | 0.95 | 0.95 | 1.00 |
| knn | PASS | PASS | PASS | PASS | 12 | 0.96† | 0.97† | 0.98† |
| layout | PASS | PASS | PASS | PASS | 4 | 1.04 | 1.03 | 1.00 |
| lfib4 | PASS | PASS | PASS | PASS | 64 | 0.91† | 0.88† | 1.03† |
| lif | PASS | PASS | PASS | PASS | 0 | 1.13 | 1.13 | 1.00 |
| linearprobing | PASS | PASS | PASS | PASS | 0 | 1.15 | 1.14 | 1.00 |
| lombscargle | PASS | PASS | PASS | PASS | 0 | 1.01 | 1.01 | 1.00 |
| mandelbrot | PASS | PASS | PASS | PASS | 0 | 1.02 | 1.01 | 1.02 |
| marchingCubes | PASS | TIMEOUT | PASS | TIMEOUT | 38 | 1.00 | – | – |
| mask | PASS | PASS | PASS | PASS | 12 | 1.00 | 1.00 | 1.00 |
| matern | PASS | PASS | PASS | PASS | 30 | 0.99 | 1.05 | 0.94 |
| matrix-rotate | PASS | PASS | PASS | PASS | 0 | 1.00 | 1.00 | 1.00 |
| matrixT | PASS | PASS | PASS | PASS | 44 | 1.00 | 1.00 | 1.00 |
| maxpool3d | PASS | PASS | PASS | PASS | 0 | 1.01 | 1.01 | 1.00 |
| md5hash | PASS | PASS | PASS | PASS | 4 | 1.16 | 1.30 | 0.89 |
| mdh | TIMEOUT | TIMEOUT | TIMEOUT | TIMEOUT | 338 | – | – | – |
| merge | PASS | PASS | PASS | PASS | 24 | 0.76 | 1.11 | 0.69 |
| mergeVS | PASS | PASS | PASS | PASS | 2 | 0.99 | 0.94 | 1.04 |
| minkowski | PASS | PASS | PASS | PASS | 0 | 1.04 | 1.03 | 1.01 |
| mixbench | PASS | PASS | PASS | PASS | 0 | 1.09 | 1.09 | 1.00 |
| mr | PASS | PASS | PASS | PASS | 6 | 1.00 | 1.00 | 1.00 |
| mrc | PASS | PASS | PASS | PASS | 14 | 1.00 | 1.00 | 1.00 |
| mt | FAIL | FAIL | FAIL | FAIL | 4 | – | – | – |
| nbnxm | PASS | PASS | PASS | PASS | 50 | 0.62 | 0.60 | 1.04 |
| nbody | PASS | PASS | PASS | PASS | 4 | 0.78 | 0.77 | 1.01 |
| nqueen | PASS | PASS | PASS | PASS | 0 | 0.88 | 0.87 | 1.01 |
| ntt | PASS | no-build | PASS | PASS | 2 | 0.96 | 0.93 | 1.03 |
| nw | PASS | PASS | PASS | PASS | 32 | 0.99 | 0.99 | 0.99 |
| overlap | PASS | PASS | PASS | PASS | 10 | 1.00 | 1.00 | 1.00 |
| overlay | PASS | PASS | PASS | PASS | 2 | 1.00 | 1.03 | 0.97 |
| p4 | PASS | PASS | PASS | PASS | 2 | 1.11 | 1.09 | 1.01 |
| page-rank | PASS | PASS | PASS | PASS | 4 | 0.92 | 0.91 | 1.01 |
| particle-diffusion | PASS | PASS | PASS | PASS | 0 | 0.99 | 0.99 | 1.00 |
| pathfinder | PASS | PASS | PASS | PASS | 6 | 2.25 | 1.99 | 1.13 |
| perlin | PASS | PASS | PASS | no-build | 12 | 0.96 | – | – |
| perplexity | PASS | PASS | PASS | PASS | 0 | 0.97 | 1.00 | 0.97 |
| pnpoly | PASS | PASS | PASS | PASS | 18 | 0.97 | 0.97 | 1.00 |
| pointwise | PASS | PASS | PASS | PASS | 12 | 0.94 | 0.88 | 1.07 |
| pool | PASS | PASS | PASS | PASS | 0 | 0.96 | 0.96 | 1.00 |
| prefetch | PASS | PASS | PASS | no-build | 8 | 0.99 | – | – |
| present | PASS | PASS | PASS | PASS | 0 | 0.99 | 0.99 | 1.00 |
| projectile | PASS | PASS | PASS | PASS | 0 | 1.00 | 1.00 | 1.00 |
| pso | PASS | no-build | PASS | PASS | 6 | 1.06 | 1.52 | 0.70 |
| qem | PASS | PASS | PASS | PASS | 20 | 0.98 | 0.98 | 1.00 |
| qrg | PASS | PASS | PASS | PASS | 4 | 1.24 | 1.01 | 1.23 |
| quicksort | PASS | PASS | PASS | no-build | 84 | 0.80 | – | – |
| radixsort | PASS | PASS | PASS | no-build | 44 | 0.98 | – | – |
| rainflow | PASS | PASS | PASS | PASS | 4 | 1.02 | 1.09 | 0.94 |
| randomAccess | PASS | PASS | PASS | PASS | 2 | 1.00 | 1.00 | 1.00 |
| reverse | PASS | PASS | PASS | PASS | 2 | 0.91 | 0.54 | 1.70 |
| rfs | PASS | PASS | PASS | PASS | 6 | 1.00 | 1.56 | 0.64 |
| ring | PASS | PASS | PASS | PASS | 2 | 0.89 | 0.00 | 1741.44 |
| rng-wallace | PASS | PASS | PASS | PASS | 22 | 0.99 | 1.00 | 1.00 |
| romberg | PASS | PASS | PASS | PASS | 6 | 1.00 | 1.00 | 1.00 |
| rtm8 | PASS | PASS | PASS | PASS | 2 | 1.02 | 0.98 | 1.04 |
| s8n | PASS | PASS | PASS | PASS | 10 | 0.98 | 0.98 | 1.00 |
| scan | TIMEOUT | TIMEOUT | TIMEOUT | TIMEOUT | 24 | – | – | – |
| scan2 | PASS | PASS | PASS | PASS | 20 | 1.00 | 1.00 | 1.00 |
| scatter | PASS | no-build | PASS | no-build | 2 | 1.00 | – | – |
| schur-complement | PASS | PASS | PASS | PASS | 14 | 1.00 | 0.99 | 1.00 |
| score | PASS | PASS | PASS | PASS | 6 | 0.94 | 0.95 | 0.99 |
| sdma | PASS | PASS | PASS | no-build | 12 | 1.04† | – | – |
| secp256k1 | PASS | PASS | PASS | PASS | 10 | 1.04 | 1.04 | 1.00 |
| segsort | PASS | PASS | PASS | PASS | 2392 | 0.96 | 0.92 | 1.04 |
| shmembench | PASS | PASS | PASS | PASS | 12 | 0.68 | 0.32 | 2.10 |
| shuffle | PASS | PASS | PASS | PASS | 6 | 1.00 | 1.00 | 1.00 |
| sobol | PASS | PASS | PASS | PASS | 4 | 1.00 | 1.00 | 1.00 |
| sosfil | PASS | PASS | PASS | PASS | 32 | 1.02 | 1.02 | 1.00 |
| split | PASS | PASS | PASS | PASS | 12 | 1.00 | 1.00 | 1.00 |
| sssp | FAIL | FAIL | FAIL | FAIL | 28 | – | – | – |
| stddev | PASS | PASS | PASS | PASS | 0 | 0.97 | 0.09 | 10.69 |
| stencil1d | PASS | PASS | PASS | PASS | 4 | 1.00 | 1.00 | 1.00 |
| stencil3d | PASS | PASS | PASS | PASS | 32 | 1.00 | 1.00 | 1.00 |
| storeKVCache | PASS | PASS | FAIL | PASS | 6 | – | 0.57 | – |
| streamPriority | TIMEOUT | TIMEOUT | TIMEOUT | TIMEOUT | 18 | – | – | – |
| svt | PASS | PASS | PASS | PASS | 10 | 0.88 | 0.93 | 0.94 |
| tensorAccessor | PASS | PASS | PASS | PASS | 8 | 1.00 | 1.00 | 1.00 |
| tensorT | PASS | PASS | PASS | PASS | 10 | 1.01 | 1.00 | 1.01 |
| threadcpy | PASS | PASS | PASS | PASS | 6 | 0.99 | 0.99 | 1.00 |
| threadfence | PASS | PASS | PASS | PASS | 16 | 0.94 | 0.99 | 0.94 |
| tissue | PASS | PASS | PASS | PASS | 4 | 0.94 | 0.93 | 1.00 |
| tsa | PASS | PASS | PASS | PASS | 16 | 0.99 | 0.89 | 1.12 |
| unfold | PASS | PASS | PASS | PASS | 2 | 1.01 | 1.01 | 1.00 |
| upsample | PASS | PASS | PASS | PASS | 8 | 1.00 | 1.00 | 1.00 |
| vanGenuchten | PASS | PASS | PASS | PASS | 0 | 1.01 | 1.01 | 1.00 |
| vol2col | PASS | PASS | PASS | PASS | 6 | 1.00 | 1.00 | 1.00 |
| wedford | PASS | PASS | PASS | PASS | 12 | 1.00 | 1.00 | 1.00 |
| wenofv | FAIL | FAIL | FAIL | FAIL | 2 | – | – | – |
| winograd | PASS | PASS | PASS | PASS | 4 | 0.98 | 0.94 | 1.04 |
| wyllie | PASS | PASS | PASS | PASS | 4 | 1.00 | 1.00 | 1.00 |
| zeropoint | PASS | PASS | PASS | PASS | 2 | 0.95 | 0.99 | 0.97 |
| zoom | PASS | PASS | PASS | PASS | 6 | 0.99 | 0.82 | 1.21 |
