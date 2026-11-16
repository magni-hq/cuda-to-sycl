# HeCBench: CUDA vs native SYCL vs cu2sycl (NVIDIA L4, 610.57.04)

HeCBench commit `4426c9fbdb`; 183 benchmarks selected (self-contained, no CUDA libraries, no input files). Each benchmark's CUDA program was compiled with nvcc; HeCBench's hand-written SYCL port and the cu2sycl translation of the CUDA program were compiled with DPC++ for the same GPU. All three variants of a benchmark run back to back in the same container; best of 2 interleaved rounds (one round for programs over 30 s).

Hosts: NVIDIA L4, 610.57.04, NVIDIA L4, 620.70.06.

| variant | builds | passes |
|---|---|---|
| CUDA (nvcc) | 182/183 | 168/183 |
| native SYCL (HeCBench port) | 178/183 | 158/183 |
| cu2sycl (from the CUDA program) | 182/183 | 168/183 |

On the **157** benchmarks where all three pass (geomean speed, higher = faster):

| | vs CUDA | vs native SYCL |
|---|---|---|
| native SYCL | 0.890× | 1 |
| cu2sycl | 0.992× | 1.115× |

Median speed vs CUDA: native SYCL 0.997×, cu2sycl 0.998×. cu2sycl is within ±10% of CUDA on 123, slower on 22, faster on 12; counting nothing above 1.1× (every win capped), the geomean is 0.964×.

cu2sycl vs native SYCL: faster on 32, within ±3% on 105, slower on 20.

Ratios come from the timing lines each program prints (kernel / region timers); † marks programs without comparable timer output, where whole-process wall time is used.

### Largest cu2sycl deficits vs native SYCL

| benchmark | cu2sycl / SYCL | cu2sycl / CUDA |
|---|---|---|
| quicksort | 0.35 | 0.79 |
| rfs | 0.64 | 1.01 |
| ecdh | 0.64 | 1.03 |
| atomicCAS | 0.68 | 1.40 |
| expdist | 0.79 | 0.99 |
| mandelbrot | 0.80 | 0.99 |
| lfib4 | 0.83 | 0.85 |
| fpc | 0.86 | 1.11 |
| nbnxm | 0.86 | 0.61 |
| score | 0.87 | 0.94 |
| gmm | 0.89 | 0.62 |
| fluidSim | 0.92 | 0.97 |
| rainflow | 0.93 | 1.01 |
| ga | 0.94 | 0.83 |
| threadfence | 0.94 | 0.93 |

### All benchmarks

| benchmark | cuda | native SYCL | cu2sycl | SYCL / CUDA | cu2sycl / CUDA | cu2sycl / SYCL |
|---|---|---|---|---|---|---|
| ace | PASS | PASS | PASS | 1.02 | 1.05 | 1.02 |
| adam | PASS | FAIL | PASS | – | 1.29 | – |
| adv | PASS | PASS | PASS | 0.99 | 0.96 | 0.97 |
| aidw | PASS | PASS | PASS | 0.97 | 0.97 | 1.00 |
| aligned-types | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| asmooth | PASS | PASS | PASS | 0.39 | 0.93 | 2.39 |
| asta | PASS | no-build | PASS | – | 1.00 | – |
| atomicAggregate | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| atomicCAS | PASS | PASS | PASS | 2.06 | 1.40 | 0.68 |
| atomicIntrinsics | PASS | TIMEOUT | PASS | – | 0.84 | – |
| atomicPerf | PASS | TIMEOUT | PASS | – | 0.99 | – |
| atomicReduction | PASS | PASS | PASS | 1.01† | 1.01† | 1.00† |
| axpby | PASS | PASS | PASS | 0.07 | 0.83 | 11.51 |
| babelstream | PASS | PASS | PASS | 1.08† | 1.09† | 1.01† |
| backprop | PASS | PASS | PASS | 0.87 | 27.20 | 31.31 |
| base64e | PASS | PASS | PASS | 0.94 | 0.94 | 1.00 |
| bezier-surface | PASS | PASS | PASS | 0.72 | 0.72 | 1.00 |
| bh | PASS | TIMEOUT | PASS | – | 0.99 | – |
| bilateral | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bincount | PASS | PASS | PASS | 1.00 | 1.00 | 1.02 |
| binomial | PASS | PASS | PASS | 1.09 | 1.09 | 1.01 |
| bitonic-sort | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bitpacking | PASS | PASS | PASS | 0.85 | 0.98 | 1.14 |
| bitpermute | PASS | PASS | PASS | 0.64 | 0.66 | 1.03 |
| blockAccess | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bn | PASS | TIMEOUT | TIMEOUT | – | – | – |
| bspline-vgh | PASS | PASS | PASS | 0.83 | 0.92 | 1.11 |
| btree | PASS | PASS | PASS | 1.02 | 1.01 | 0.99 |
| burger | PASS | PASS | PASS | 1.00 | 1.01 | 1.01 |
| car | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| cbsfil | PASS | PASS | PASS | 1.04 | 1.04 | 1.00 |
| ced | FAIL | FAIL | FAIL | – | – | – |
| chacha20 | PASS | PASS | PASS | 1.03 | 1.03 | 1.00 |
| channelShuffle | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| chemv | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| chi2 | PASS | PASS | PASS | 1.03† | 0.89 | 0.98† |
| clink | FAIL | FAIL | FAIL | – | – | – |
| complex | PASS | PASS | PASS | 1.06 | 1.10 | 1.03 |
| compute-score | PASS | PASS | PASS | 0.82 | 0.82 | 1.00 |
| concat | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| concurrentKernels | PASS | PASS | PASS | 0.59 | 1.17 | 2.00 |
| convolution1D | TIMEOUT | TIMEOUT | no-build | – | – | – |
| convolutionSeparable | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| cooling | PASS | PASS | PASS | 0.85 | 0.85 | 1.00 |
| crc64 | PASS | PASS | PASS | 1.00† | 1.00† | 1.01† |
| cross | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| crs | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| dct8x8 | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| degrid | PASS | PASS | PASS | 1.01 | 0.97 | 0.97 |
| dense-embedding | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| dpid | PASS | PASS | PASS | 1.00 | 0.95 | 0.95 |
| dwconv | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| ecdh | PASS | PASS | PASS | 1.60 | 1.03 | 0.64 |
| eigenvalue | PASS | PASS | PASS | 1.00 | 1.00 | 1.01 |
| entropy | PASS | PASS | PASS | 0.95 | 0.97 | 1.01 |
| epistasis | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| expdist | PASS | PASS | PASS | 1.26 | 0.99 | 0.79 |
| f8cast | PASS | PASS | PASS | 1.00 | 0.98 | 1.00 |
| fft | PASS | PASS | PASS | 0.89 | 0.96 | 1.07 |
| filter | PASS | no-build | PASS | – | 0.98 | – |
| flip | FAIL | FAIL | FAIL | – | – | – |
| floydwarshall | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| fluidSim | PASS | PASS | PASS | 1.05 | 0.97 | 0.92 |
| fpc | PASS | PASS | PASS | 1.30 | 1.11 | 0.86 |
| fresnel | no-build | PASS | PASS | – | – | 1.00 |
| fsm | PASS | PASS | PASS | 0.89† | 1.00† | 1.12† |
| fwt | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| ga | PASS | PASS | PASS | 0.89 | 0.83 | 0.94 |
| gabor | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| gamma-correction | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gaussian | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| geglu | PASS | PASS | PASS | 0.83 | 1.00 | 1.21 |
| glu | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gmm | PASS | PASS | PASS | 0.70† | 0.62† | 0.89† |
| goulash | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gpp | PASS | PASS | PASS | 0.97 | 0.97 | 1.01 |
| gru2 | PASS | PASS | PASS | 0.86 | 0.92 | 1.07 |
| gsplat4d | PASS | PASS | PASS | 0.96 | 0.96 | 1.00 |
| haccmk | PASS | PASS | PASS | 1.09 | 1.09 | 1.00 |
| heat2d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| hellinger | PASS | PASS | PASS | 1.62 | 1.63 | 1.01 |
| histogram | PASS | PASS | PASS | 0.04 | 1.01 | 23.42 |
| hmm | PASS | PASS | PASS | 0.64 | 0.64 | 1.00 |
| hwt1d | PASS | PASS | PASS | 1.13 | 1.13 | 1.00 |
| is | PASS | PASS | PASS | 0.44 | 0.47 | 1.07 |
| iso2dfd | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| jaccard | PASS | PASS | PASS | 1.02 | 1.03 | 1.01 |
| jacobi | PASS | PASS | PASS | 0.52 | 1.01 | 1.94 |
| jenkins-hash | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| kalman | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| keccaktreehash | PASS | PASS | PASS | 0.82 | 0.95 | 1.15 |
| keogh | PASS | PASS | PASS | 0.94 | 0.95 | 1.00 |
| knn | PASS | PASS | PASS | 0.99† | 0.99† | 1.00† |
| layout | PASS | PASS | PASS | 1.04 | 1.04 | 1.00 |
| lfib4 | PASS | PASS | PASS | 1.02† | 0.85† | 0.83† |
| lif | PASS | PASS | PASS | 1.01 | 1.13 | 1.12 |
| linearprobing | PASS | PASS | PASS | 1.29 | 1.28 | 1.00 |
| lombscargle | PASS | PASS | PASS | 0.98 | 1.00 | 1.02 |
| mandelbrot | PASS | PASS | PASS | 1.24 | 0.99 | 0.80 |
| marchingCubes | PASS | TIMEOUT | PASS | – | 1.00 | – |
| mask | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| matern | PASS | PASS | PASS | 0.96 | 0.99 | 1.03 |
| matrix-rotate | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| matrixT | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| maxpool3d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| md5hash | PASS | PASS | PASS | 0.69 | 0.84 | 1.18 |
| mdh | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| merge | PASS | PASS | PASS | 0.60 | 0.87 | 1.45 |
| mergeVS | PASS | PASS | PASS | 0.85 | 0.94 | 1.10 |
| minkowski | PASS | PASS | PASS | 0.23 | 1.04 | 4.53 |
| mixbench | PASS | PASS | PASS | 1.09 | 1.09 | 1.00 |
| mr | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| mrc | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| mt | FAIL | FAIL | FAIL | – | – | – |
| nbnxm | PASS | PASS | PASS | 0.71 | 0.61 | 0.86 |
| nbody | PASS | PASS | PASS | 0.78 | 0.78 | 1.00 |
| nqueen | PASS | PASS | PASS | 0.89 | 0.89 | 1.01 |
| ntt | PASS | no-build | PASS | – | 0.96 | – |
| nw | PASS | PASS | PASS | 0.98 | 0.99 | 1.00 |
| overlap | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| overlay | PASS | PASS | PASS | 0.51 | 0.68 | 1.34 |
| p4 | PASS | PASS | PASS | 1.08 | 1.10 | 1.02 |
| page-rank | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| particle-diffusion | PASS | PASS | PASS | 0.99 | 0.99 | 0.99 |
| pathfinder | PASS | PASS | PASS | 0.90 | 1.53 | 1.69 |
| perlin | PASS | PASS | PASS | 0.90 | 0.95 | 1.05 |
| perplexity | PASS | PASS | PASS | 0.89 | 0.89 | 1.00 |
| pnpoly | PASS | PASS | PASS | 0.97 | 0.97 | 1.00 |
| pointwise | PASS | PASS | PASS | 0.92 | 0.92 | 1.00 |
| pool | PASS | PASS | PASS | 0.96 | 0.95 | 0.99 |
| prefetch | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| present | PASS | PASS | PASS | 0.94 | 0.95 | 1.01 |
| projectile | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| pso | PASS | no-build | PASS | – | 1.06 | – |
| qem | PASS | PASS | PASS | 1.14 | 1.12 | 0.98 |
| qrg | PASS | PASS | PASS | 1.20 | 1.21 | 1.01 |
| quicksort | PASS | PASS | PASS | 2.25 | 0.79 | 0.35 |
| radixsort | PASS | PASS | PASS | 0.94 | 0.97 | 1.03 |
| rainflow | PASS | PASS | PASS | 1.09 | 1.01 | 0.93 |
| randomAccess | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| reverse | PASS | PASS | PASS | 0.55 | 0.92 | 1.66 |
| rfs | PASS | PASS | PASS | 1.57 | 1.01 | 0.64 |
| ring | PASS | PASS | PASS | 0.18 | 0.86 | 4.75 |
| rng-wallace | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| romberg | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| rtm8 | PASS | PASS | PASS | 0.96 | 0.98 | 1.02 |
| s8n | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| scan | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| scan2 | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| scatter | PASS | no-build | PASS | – | 0.99 | – |
| schur-complement | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| score | PASS | PASS | PASS | 1.08 | 0.94 | 0.87 |
| sdma | PASS | PASS | PASS | 1.04† | 1.00† | 0.96† |
| secp256k1 | PASS | PASS | PASS | 1.04 | 1.04 | 1.00 |
| segsort | PASS | PASS | PASS | 0.92 | 0.97 | 1.06 |
| shmembench | PASS | PASS | PASS | 0.32 | 0.68 | 2.09 |
| shuffle | PASS | PASS | PASS | 0.87† | 1.00 | 1.06† |
| sobol | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| sosfil | PASS | PASS | PASS | 1.02 | 1.02 | 1.00 |
| split | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| sssp | FAIL | FAIL | FAIL | – | – | – |
| stddev | PASS | PASS | PASS | 0.08 | 1.00 | 12.05 |
| stencil1d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| stencil3d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| storeKVCache | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| streamPriority | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| svt | PASS | PASS | PASS | 0.88 | 0.85 | 0.97 |
| tensorAccessor | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| tensorT | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| threadcpy | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| threadfence | PASS | PASS | PASS | 1.00 | 0.93 | 0.94 |
| tissue | PASS | PASS | PASS | 0.92 | 0.92 | 1.00 |
| tsa | PASS | PASS | PASS | 1.00 | 0.99 | 0.99 |
| unfold | PASS | PASS | PASS | 1.00 | 1.01 | 1.00 |
| upsample | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| vanGenuchten | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| vol2col | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| wedford | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| wenofv | FAIL | FAIL | FAIL | – | – | – |
| winograd | PASS | PASS | PASS | 1.07 | 1.03 | 0.97 |
| wyllie | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| zeropoint | PASS | PASS | PASS | 0.83 | 0.95 | 1.15 |
| zoom | PASS | PASS | PASS | 0.98 | 0.99 | 1.01 |
