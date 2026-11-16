# HeCBench: CUDA vs native SYCL vs cu2sycl (NVIDIA L4, 610.57.04)

HeCBench commit `4426c9fbdb`; 183 benchmarks selected (self-contained, no CUDA libraries, no input files). Each benchmark's CUDA program was compiled with nvcc; HeCBench's hand-written SYCL port and the cu2sycl translation of the CUDA program were compiled with DPC++ for the same GPU. All three variants of a benchmark run back to back in the same container; best of 2 interleaved rounds (one round for programs over 30 s).

Hosts: NVIDIA L4, 610.57.04, NVIDIA L4, 620.70.06.

| variant | builds | passes |
|---|---|---|
| CUDA (nvcc) | 182/183 | 167/183 |
| native SYCL (HeCBench port) | 178/183 | 158/183 |
| cu2sycl (from the CUDA program) | 182/183 | 168/183 |

On the **157** benchmarks where all three pass (geomean speed, higher = faster):

| | vs CUDA | vs native SYCL |
|---|---|---|
| native SYCL | 0.902× | 1 |
| cu2sycl | 1.000× | 1.109× |

Median speed vs CUDA: native SYCL 0.998×, cu2sycl 0.996×. cu2sycl is within ±10% of CUDA on 119, slower on 27, faster on 11; counting nothing above 1.1× (every win capped), the geomean is 0.960×.

cu2sycl vs native SYCL: faster on 32, within ±3% on 103, slower on 22.

Ratios come from the timing lines each program prints (kernel / region timers); † marks programs without comparable timer output, where whole-process wall time is used.

### Largest cu2sycl deficits vs native SYCL

| benchmark | cu2sycl / SYCL | cu2sycl / CUDA |
|---|---|---|
| quicksort | 0.37 | 0.78 |
| ecdh | 0.64 | 1.02 |
| rfs | 0.65 | 1.00 |
| mandelbrot | 0.66 | 1.02 |
| zoom | 0.82 | 0.80 |
| atomicCAS | 0.87 | 1.78 |
| nbnxm | 0.88 | 0.62 |
| keccaktreehash | 0.89 | 0.88 |
| fluidSim | 0.91 | 0.96 |
| wedford | 0.91 | 1.00 |
| jenkins-hash | 0.92 | 0.98 |
| maxpool3d | 0.92 | 0.93 |
| rainflow | 0.93 | 1.02 |
| ga | 0.93 | 0.83 |
| crs | 0.94 | 0.98 |

### All benchmarks

| benchmark | cuda | native SYCL | cu2sycl | SYCL / CUDA | cu2sycl / CUDA | cu2sycl / SYCL |
|---|---|---|---|---|---|---|
| ace | PASS | PASS | PASS | 1.02 | 1.04 | 1.01 |
| adam | PASS | FAIL | PASS | – | 1.27 | – |
| adv | PASS | PASS | PASS | 1.00 | 0.98 | 0.98 |
| aidw | PASS | PASS | PASS | 0.97 | 0.95 | 0.98 |
| aligned-types | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| asmooth | PASS | PASS | PASS | 0.38 | 0.93 | 2.44 |
| asta | PASS | no-build | PASS | – | 1.00 | – |
| atomicAggregate | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| atomicCAS | PASS | PASS | PASS | 2.04 | 1.78 | 0.87 |
| atomicIntrinsics | PASS | TIMEOUT | PASS | – | 0.84 | – |
| atomicPerf | PASS | TIMEOUT | PASS | – | 0.99 | – |
| atomicReduction | PASS | PASS | PASS | 1.02† | 1.01† | 0.99† |
| axpby | PASS | PASS | PASS | 0.07 | 0.83 | 11.44 |
| babelstream | PASS | PASS | PASS | 1.05† | 1.10† | 1.05† |
| backprop | PASS | PASS | PASS | 1.13 | 24.57 | 21.79 |
| base64e | PASS | PASS | PASS | 0.94 | 0.94 | 1.00 |
| bezier-surface | PASS | PASS | PASS | 0.72 | 0.72 | 1.00 |
| bh | PASS | TIMEOUT | PASS | – | 0.99 | – |
| bilateral | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bincount | PASS | PASS | PASS | 1.00 | 1.00 | 1.01 |
| binomial | PASS | PASS | PASS | 1.08 | 1.09 | 1.01 |
| bitonic-sort | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bitpacking | PASS | PASS | PASS | 0.86 | 0.98 | 1.15 |
| bitpermute | PASS | PASS | PASS | 0.73 | 0.76 | 1.04 |
| blockAccess | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bn | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| bspline-vgh | PASS | PASS | PASS | 0.85 | 0.91 | 1.07 |
| btree | PASS | PASS | PASS | 1.02 | 0.99 | 0.97 |
| burger | PASS | PASS | PASS | 1.00 | 1.01 | 1.01 |
| car | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| cbsfil | PASS | PASS | PASS | 1.04 | 1.04 | 1.00 |
| ced | FAIL | FAIL | FAIL | – | – | – |
| chacha20 | PASS | PASS | PASS | 1.03 | 1.03 | 1.00 |
| channelShuffle | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| chemv | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| chi2 | PASS | PASS | PASS | 1.02† | 0.90 | 0.97† |
| clink | FAIL | FAIL | FAIL | – | – | – |
| complex | PASS | PASS | PASS | 1.06 | 1.10 | 1.03 |
| compute-score | PASS | PASS | PASS | 0.81 | 0.81 | 1.00 |
| concat | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| concurrentKernels | PASS | PASS | PASS | 0.59 | 1.17 | 2.00 |
| convolution1D | TIMEOUT | TIMEOUT | no-build | – | – | – |
| convolutionSeparable | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| cooling | PASS | PASS | PASS | 0.87 | 0.87 | 1.00 |
| crc64 | PASS | PASS | PASS | 1.00† | 1.00† | 1.00† |
| cross | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| crs | PASS | PASS | PASS | 1.04 | 0.98 | 0.94 |
| dct8x8 | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| degrid | PASS | PASS | PASS | 1.01 | 0.97 | 0.96 |
| dense-embedding | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| dpid | PASS | PASS | PASS | 1.01 | 0.96 | 0.95 |
| dwconv | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| ecdh | PASS | PASS | PASS | 1.59 | 1.02 | 0.64 |
| eigenvalue | PASS | PASS | PASS | 1.03 | 1.02 | 0.99 |
| entropy | PASS | PASS | PASS | 0.94 | 0.96 | 1.01 |
| epistasis | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| expdist | PASS | PASS | PASS | 1.02 | 0.98 | 0.95 |
| f8cast | PASS | PASS | PASS | 1.00 | 0.99 | 1.00 |
| fft | PASS | PASS | PASS | 0.90 | 0.96 | 1.07 |
| filter | PASS | no-build | PASS | – | 0.98 | – |
| flip | PASS | PASS | PASS | 0.93 | 0.93 | 1.00 |
| floydwarshall | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| fluidSim | PASS | PASS | PASS | 1.05 | 0.96 | 0.91 |
| fpc | PASS | PASS | PASS | 0.90 | 0.86 | 0.96 |
| fresnel | no-build | PASS | PASS | – | – | 1.00 |
| fsm | PASS | PASS | PASS | 1.00† | 1.00† | 1.00† |
| fwt | PASS | PASS | PASS | 1.00 | 0.99 | 1.00 |
| ga | PASS | PASS | PASS | 0.89 | 0.83 | 0.93 |
| gabor | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| gamma-correction | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gaussian | PASS | PASS | PASS | 0.96 | 0.98 | 1.02 |
| geglu | PASS | PASS | PASS | 0.84 | 1.00 | 1.19 |
| glu | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gmm | PASS | PASS | PASS | 0.70† | 0.70† | 1.00† |
| goulash | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gpp | PASS | PASS | PASS | 2.04 | 2.04 | 1.00 |
| gru2 | PASS | PASS | PASS | 0.86 | 0.92 | 1.07 |
| gsplat4d | PASS | PASS | PASS | 0.97 | 0.96 | 0.99 |
| haccmk | PASS | PASS | PASS | 1.71 | 1.72 | 1.01 |
| heat2d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| hellinger | PASS | PASS | PASS | 1.52 | 1.54 | 1.01 |
| histogram | PASS | PASS | PASS | 1.00 | 1.00 | 0.99 |
| hmm | PASS | PASS | PASS | 0.66 | 0.66 | 1.00 |
| hwt1d | PASS | PASS | PASS | 0.92 | 0.95 | 1.04 |
| is | PASS | PASS | PASS | 0.54 | 0.55 | 1.00 |
| iso2dfd | PASS | PASS | PASS | 1.00 | 1.01 | 1.01 |
| jaccard | PASS | PASS | PASS | 1.01 | 1.03 | 1.02 |
| jacobi | PASS | PASS | PASS | 0.07 | 0.95 | 14.54 |
| jenkins-hash | PASS | PASS | PASS | 1.07 | 0.98 | 0.92 |
| kalman | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| keccaktreehash | PASS | PASS | PASS | 0.99 | 0.88 | 0.89 |
| keogh | PASS | PASS | PASS | 0.95 | 0.95 | 1.00 |
| knn | PASS | PASS | PASS | 0.98† | 1.01† | 1.03† |
| layout | PASS | PASS | PASS | 1.04 | 1.04 | 1.00 |
| lfib4 | PASS | PASS | PASS | 0.76† | 0.83† | 1.09† |
| lif | PASS | PASS | PASS | 1.02 | 1.14 | 1.11 |
| linearprobing | PASS | PASS | PASS | 1.86 | 1.85 | 0.99 |
| lombscargle | PASS | PASS | PASS | 0.94 | 1.00 | 1.06 |
| mandelbrot | PASS | PASS | PASS | 1.53 | 1.02 | 0.66 |
| marchingCubes | PASS | TIMEOUT | PASS | – | 1.00 | – |
| mask | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| matern | PASS | PASS | PASS | 0.97 | 0.99 | 1.03 |
| matrix-rotate | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| matrixT | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| maxpool3d | PASS | PASS | PASS | 1.00 | 0.93 | 0.92 |
| md5hash | PASS | PASS | PASS | 0.50 | 1.06 | 2.13 |
| mdh | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| merge | PASS | PASS | PASS | 0.56 | 0.63 | 1.14 |
| mergeVS | PASS | PASS | PASS | 1.00 | 1.03 | 1.03 |
| minkowski | PASS | PASS | PASS | 0.23 | 1.04 | 4.57 |
| mixbench | PASS | PASS | PASS | 1.09 | 1.09 | 1.00 |
| mr | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| mrc | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| mt | FAIL | FAIL | FAIL | – | – | – |
| nbnxm | PASS | PASS | PASS | 0.71 | 0.62 | 0.88 |
| nbody | PASS | PASS | PASS | 0.78 | 0.78 | 1.00 |
| nqueen | PASS | PASS | PASS | 0.89 | 0.89 | 1.00 |
| ntt | PASS | no-build | PASS | – | 0.96 | – |
| nw | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| overlap | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| overlay | PASS | PASS | PASS | 0.58 | 0.84 | 1.45 |
| p4 | PASS | PASS | PASS | 1.08 | 1.09 | 1.01 |
| page-rank | TIMEOUT | FAIL | TIMEOUT | – | – | – |
| particle-diffusion | PASS | PASS | PASS | 0.80 | 0.82 | 1.03 |
| pathfinder | PASS | PASS | PASS | 0.96 | 2.29 | 2.38 |
| perlin | PASS | PASS | PASS | 0.87 | 0.94 | 1.07 |
| perplexity | PASS | PASS | PASS | 0.90 | 0.90 | 1.00 |
| pnpoly | PASS | PASS | PASS | 0.97 | 0.96 | 1.00 |
| pointwise | PASS | PASS | PASS | 0.82 | 0.88 | 1.07 |
| pool | PASS | PASS | PASS | 0.98 | 0.96 | 0.98 |
| prefetch | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| present | PASS | PASS | PASS | 0.93 | 0.95 | 1.01 |
| projectile | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| pso | PASS | no-build | PASS | – | 1.06 | – |
| qem | PASS | PASS | PASS | 1.07 | 1.09 | 1.02 |
| qrg | PASS | PASS | PASS | 1.20 | 1.21 | 1.01 |
| quicksort | PASS | PASS | PASS | 2.11 | 0.78 | 0.37 |
| radixsort | PASS | PASS | PASS | 0.95 | 0.95 | 1.00 |
| rainflow | PASS | PASS | PASS | 1.10 | 1.02 | 0.93 |
| randomAccess | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| reverse | PASS | PASS | PASS | 0.52 | 0.66 | 1.28 |
| rfs | PASS | PASS | PASS | 1.55 | 1.00 | 0.65 |
| ring | PASS | PASS | PASS | 0.18 | 0.89 | 4.89 |
| rng-wallace | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| romberg | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| rtm8 | PASS | PASS | PASS | 0.95 | 0.97 | 1.03 |
| s8n | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| scan | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| scan2 | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| scatter | PASS | no-build | PASS | – | 0.99 | – |
| schur-complement | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| score | PASS | PASS | PASS | 1.00 | 0.97 | 0.97 |
| sdma | PASS | PASS | PASS | 1.04† | 1.00† | 0.96† |
| secp256k1 | PASS | PASS | PASS | 1.04 | 1.04 | 1.00 |
| segsort | PASS | PASS | PASS | 0.91 | 0.95 | 1.04 |
| shmembench | PASS | PASS | PASS | 0.32 | 0.68 | 2.11 |
| shuffle | PASS | PASS | PASS | 0.86† | 1.00 | 1.12† |
| sobol | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| sosfil | PASS | PASS | PASS | 1.02 | 1.02 | 1.00 |
| split | PASS | PASS | PASS | 0.99 | 1.00 | 1.00 |
| sssp | FAIL | FAIL | FAIL | – | – | – |
| stddev | PASS | PASS | PASS | 0.08 | 1.00 | 11.99 |
| stencil1d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| stencil3d | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| storeKVCache | TIMEOUT | TIMEOUT | FAIL | – | – | – |
| streamPriority | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| svt | PASS | PASS | PASS | 0.88 | 0.83 | 0.95 |
| tensorAccessor | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| tensorT | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| threadcpy | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| threadfence | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| tissue | PASS | PASS | PASS | 0.93 | 0.94 | 1.01 |
| tsa | PASS | PASS | PASS | 0.96 | 0.97 | 1.01 |
| unfold | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| upsample | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| vanGenuchten | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| vol2col | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| wedford | PASS | PASS | PASS | 1.10 | 1.00 | 0.91 |
| wenofv | FAIL | FAIL | FAIL | – | – | – |
| winograd | PASS | PASS | PASS | 1.03 | 1.00 | 0.98 |
| wyllie | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| zeropoint | PASS | PASS | PASS | 0.83 | 0.95 | 1.15 |
| zoom | PASS | PASS | PASS | 0.99 | 0.80 | 0.82 |
