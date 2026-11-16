# HeCBench: CUDA vs native SYCL vs cu2sycl (NVIDIA A100-SXM4-40GB, 610.57.04)

HeCBench commit `4426c9fbdb`; 183 benchmarks selected (self-contained, no CUDA libraries, no input files). Each benchmark's CUDA program was compiled with nvcc; HeCBench's hand-written SYCL port and the cu2sycl translation of the CUDA program were compiled with DPC++ for the same GPU. All three variants of a benchmark run back to back in the same container; best of 2 interleaved rounds (one round for programs over 30 s).

Hosts: NVIDIA A100-SXM4-40GB, 610.57.04, NVIDIA A100-SXM4-40GB, 620.70.06.

| variant | builds | passes |
|---|---|---|
| CUDA (nvcc) | 182/183 | 168/183 |
| native SYCL (HeCBench port) | 178/183 | 159/183 |
| cu2sycl (from the CUDA program) | 182/183 | 169/183 |

On the **158** benchmarks where all three pass (geomean speed, higher = faster):

| | vs CUDA | vs native SYCL |
|---|---|---|
| native SYCL | 0.857× | 1 |
| cu2sycl | 0.998× | 1.167× |

Median speed vs CUDA: native SYCL 0.995×, cu2sycl 0.996×. cu2sycl is within ±10% of CUDA on 110, slower on 30, faster on 18; counting nothing above 1.1× (every win capped), the geomean is 0.958×.

cu2sycl vs native SYCL: faster on 37, within ±3% on 98, slower on 23.

Ratios come from the timing lines each program prints (kernel / region timers); † marks programs without comparable timer output, where whole-process wall time is used.

### Largest cu2sycl deficits vs native SYCL

| benchmark | cu2sycl / SYCL | cu2sycl / CUDA |
|---|---|---|
| quicksort | 0.31 | 0.83 |
| fluidSim | 0.57 | 1.00 |
| ecdh | 0.63 | 1.04 |
| rfs | 0.69 | 1.09 |
| eigenvalue | 0.70 | 0.70 |
| adv | 0.78 | 1.02 |
| atomicCAS | 0.81 | 1.85 |
| md5hash | 0.82 | 1.40 |
| rtm8 | 0.82 | 0.69 |
| keccaktreehash | 0.85 | 0.99 |
| tsa | 0.86 | 0.80 |
| score | 0.87 | 0.88 |
| rainflow | 0.87 | 1.00 |
| stencil1d | 0.88 | 0.86 |
| ga | 0.91 | 0.86 |

### All benchmarks

| benchmark | cuda | native SYCL | cu2sycl | SYCL / CUDA | cu2sycl / CUDA | cu2sycl / SYCL |
|---|---|---|---|---|---|---|
| ace | PASS | PASS | PASS | 1.00 | 1.03 | 1.03 |
| adam | PASS | FAIL | PASS | – | 1.29 | – |
| adv | PASS | PASS | PASS | 1.31 | 1.02 | 0.78 |
| aidw | PASS | PASS | PASS | 0.95 | 0.98 | 1.03 |
| aligned-types | PASS | PASS | PASS | 1.08 | 1.07 | 0.99 |
| asmooth | PASS | PASS | PASS | 0.32 | 0.68 | 2.08 |
| asta | PASS | no-build | PASS | – | 1.01 | – |
| atomicAggregate | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| atomicCAS | PASS | PASS | PASS | 2.28 | 1.85 | 0.81 |
| atomicIntrinsics | PASS | TIMEOUT | PASS | – | 0.88 | – |
| atomicPerf | PASS | TIMEOUT | PASS | – | 0.99 | – |
| atomicReduction | PASS | PASS | PASS | 1.01† | 1.00† | 1.00† |
| axpby | PASS | PASS | PASS | 0.05 | 0.66 | 12.71 |
| babelstream | PASS | PASS | PASS | 1.13† | 1.13† | 1.00† |
| backprop | PASS | PASS | PASS | 1.02 | 42.53 | 41.86 |
| base64e | PASS | PASS | PASS | 0.96 | 0.96 | 1.00 |
| bezier-surface | PASS | PASS | PASS | 0.83 | 0.81 | 0.98 |
| bh | TIMEOUT | TIMEOUT | FAIL | – | – | – |
| bilateral | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bincount | PASS | PASS | PASS | 1.01 | 1.00 | 0.99 |
| binomial | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| bitonic-sort | PASS | PASS | PASS | 1.31 | 1.31 | 1.00 |
| bitpacking | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| bitpermute | PASS | PASS | PASS | 0.58 | 0.59 | 1.02 |
| blockAccess | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bn | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| bspline-vgh | PASS | PASS | PASS | 0.77 | 0.86 | 1.12 |
| btree | PASS | PASS | PASS | 1.04 | 0.99 | 0.95 |
| burger | PASS | PASS | PASS | 1.00 | 1.01 | 1.00 |
| car | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| cbsfil | PASS | PASS | PASS | 1.01 | 1.00 | 0.99 |
| ced | FAIL | FAIL | FAIL | – | – | – |
| chacha20 | PASS | PASS | PASS | 1.09 | 1.09 | 1.00 |
| channelShuffle | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| chemv | PASS | PASS | PASS | 0.96 | 0.96 | 1.00 |
| chi2 | PASS | PASS | PASS | 1.04† | 0.92 | 0.98† |
| clink | FAIL | FAIL | FAIL | – | – | – |
| complex | PASS | PASS | PASS | 1.01 | 1.10 | 1.09 |
| compute-score | PASS | PASS | PASS | 0.86 | 0.86 | 1.00 |
| concat | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| concurrentKernels | PASS | PASS | PASS | 0.58 | 1.17 | 2.00 |
| convolution1D | TIMEOUT | TIMEOUT | no-build | – | – | – |
| convolutionSeparable | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| cooling | PASS | PASS | PASS | 0.55 | 0.57 | 1.02 |
| crc64 | PASS | PASS | PASS | 1.00† | 0.98† | 0.98† |
| cross | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| crs | PASS | PASS | PASS | 1.02 | 1.05 | 1.03 |
| dct8x8 | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| degrid | PASS | PASS | PASS | 0.97 | 0.99 | 1.02 |
| dense-embedding | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| dpid | PASS | PASS | PASS | 0.99 | 0.94 | 0.95 |
| dwconv | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| ecdh | PASS | PASS | PASS | 1.66 | 1.04 | 0.63 |
| eigenvalue | PASS | PASS | PASS | 1.01 | 0.70 | 0.70 |
| entropy | PASS | PASS | PASS | 0.95 | 0.95 | 1.00 |
| epistasis | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| expdist | PASS | PASS | PASS | 0.88 | 0.94 | 1.07 |
| f8cast | PASS | PASS | PASS | 0.81 | 0.82 | 1.23 |
| fft | PASS | PASS | PASS | 0.45 | 0.69 | 1.53 |
| filter | PASS | no-build | PASS | – | 1.00 | – |
| flip | PASS | PASS | PASS | 0.89 | 0.89 | 1.00 |
| floydwarshall | PASS | PASS | PASS | 1.00 | 1.01 | 1.00 |
| fluidSim | PASS | PASS | PASS | 1.77 | 1.00 | 0.57 |
| fpc | PASS | PASS | PASS | 0.73 | 0.80 | 1.09 |
| fresnel | no-build | PASS | PASS | – | – | 1.01 |
| fsm | PASS | PASS | PASS | 0.99† | 0.99† | 1.00† |
| fwt | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| ga | PASS | PASS | PASS | 0.94 | 0.86 | 0.91 |
| gabor | PASS | PASS | PASS | 0.97 | 0.97 | 1.00 |
| gamma-correction | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gaussian | PASS | PASS | PASS | 1.05 | 1.02 | 0.97 |
| geglu | PASS | PASS | PASS | 0.40 | 0.97 | 2.42 |
| glu | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gmm | FAIL | FAIL | FAIL | – | – | – |
| goulash | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gpp | PASS | PASS | PASS | 0.99 | 1.03 | 1.03 |
| gru2 | PASS | PASS | PASS | 0.90 | 0.91 | 1.01 |
| gsplat4d | PASS | PASS | PASS | 0.95 | 0.95 | 1.00 |
| haccmk | PASS | PASS | PASS | 1.10 | 1.14 | 1.03 |
| heat2d | PASS | PASS | PASS | 1.07 | 1.00 | 0.93 |
| hellinger | PASS | PASS | PASS | 1.91 | 1.93 | 1.01 |
| histogram | PASS | PASS | PASS | 1.07 | 1.15 | 1.08 |
| hmm | PASS | PASS | PASS | 0.92 | 1.06 | 1.15 |
| hwt1d | PASS | PASS | PASS | 0.92 | 1.25 | 1.36 |
| is | PASS | PASS | PASS | 0.72 | 0.71 | 0.99 |
| iso2dfd | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| jaccard | PASS | PASS | PASS | 0.83 | 0.84 | 1.01 |
| jacobi | PASS | PASS | PASS | 0.01 | 1.09 | 87.05 |
| jenkins-hash | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| kalman | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| keccaktreehash | PASS | PASS | PASS | 1.16 | 0.99 | 0.85 |
| keogh | PASS | PASS | PASS | 0.92 | 0.94 | 1.03 |
| knn | PASS | PASS | PASS | 1.00† | 1.00† | 1.00† |
| layout | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| lfib4 | PASS | PASS | PASS | 0.75† | 0.88† | 1.18† |
| lif | PASS | PASS | PASS | 0.80 | 0.90 | 1.12 |
| linearprobing | PASS | PASS | PASS | 1.33 | 1.33 | 0.99 |
| lombscargle | PASS | PASS | PASS | 0.93 | 1.05 | 1.13 |
| mandelbrot | PASS | PASS | PASS | 0.98 | 0.97 | 0.99 |
| marchingCubes | PASS | TIMEOUT | PASS | – | 1.00 | – |
| mask | PASS | PASS | PASS | 0.99 | 1.00 | 1.01 |
| matern | PASS | PASS | PASS | 1.01 | 1.11 | 1.10 |
| matrix-rotate | PASS | PASS | PASS | 1.00 | 1.00 | 1.01 |
| matrixT | PASS | PASS | PASS | 1.01 | 1.00 | 1.00 |
| maxpool3d | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| md5hash | PASS | PASS | PASS | 1.72 | 1.40 | 0.82 |
| mdh | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| merge | PASS | PASS | PASS | 0.89 | 0.82 | 0.92 |
| mergeVS | PASS | PASS | PASS | 1.00 | 0.99 | 0.99 |
| minkowski | PASS | PASS | PASS | 0.24 | 1.02 | 4.24 |
| mixbench | PASS | PASS | PASS | 1.09 | 1.09 | 1.00 |
| mr | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| mrc | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| mt | FAIL | FAIL | FAIL | – | – | – |
| nbnxm | PASS | PASS | PASS | 0.47 | 0.59 | 1.27 |
| nbody | PASS | PASS | PASS | 0.94 | 0.94 | 1.00 |
| nqueen | PASS | PASS | PASS | 0.92 | 0.91 | 0.99 |
| ntt | PASS | no-build | PASS | – | 0.97 | – |
| nw | PASS | PASS | PASS | 0.89 | 0.99 | 1.11 |
| overlap | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| overlay | PASS | PASS | PASS | 0.89 | 1.05 | 1.18 |
| p4 | PASS | PASS | PASS | 1.04 | 1.06 | 1.02 |
| page-rank | PASS | TIMEOUT | PASS | – | 0.91 | – |
| particle-diffusion | PASS | PASS | PASS | 1.05 | 1.07 | 1.02 |
| pathfinder | PASS | PASS | PASS | 1.23 | 2.34 | 1.90 |
| perlin | PASS | PASS | PASS | 0.96 | 0.99 | 1.03 |
| perplexity | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| pnpoly | PASS | PASS | PASS | 0.97 | 0.97 | 1.00 |
| pointwise | PASS | PASS | PASS | 0.80 | 0.82 | 1.02 |
| pool | PASS | PASS | PASS | 0.97 | 0.93 | 0.96 |
| prefetch | PASS | PASS | PASS | 0.99 | 0.98 | 1.00 |
| present | PASS | PASS | PASS | 0.99 | 1.01 | 1.02 |
| projectile | PASS | PASS | PASS | 1.00 | 0.99 | 1.00 |
| pso | PASS | no-build | PASS | – | 1.02 | – |
| qem | PASS | PASS | PASS | 1.00 | 0.93 | 0.93 |
| qrg | PASS | PASS | PASS | 1.21 | 1.21 | 1.00 |
| quicksort | PASS | PASS | PASS | 2.66 | 0.83 | 0.31 |
| radixsort | PASS | PASS | PASS | 0.96 | 1.00 | 1.04 |
| rainflow | PASS | PASS | PASS | 1.15 | 1.00 | 0.87 |
| randomAccess | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| reverse | PASS | PASS | PASS | 0.88 | 0.98 | 1.12 |
| rfs | PASS | PASS | PASS | 1.58 | 1.09 | 0.69 |
| ring | PASS | PASS | PASS | 0.00 | 0.93 | 719.15 |
| rng-wallace | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| romberg | PASS | PASS | PASS | 0.95 | 0.94 | 0.99 |
| rtm8 | PASS | PASS | PASS | 0.84 | 0.69 | 0.82 |
| s8n | PASS | PASS | PASS | 0.95 | 0.94 | 1.00 |
| scan | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| scan2 | PASS | PASS | PASS | 0.86 | 0.86 | 1.00 |
| scatter | PASS | no-build | PASS | – | 1.59 | – |
| schur-complement | PASS | PASS | PASS | 1.03 | 1.04 | 1.01 |
| score | PASS | PASS | PASS | 1.02 | 0.88 | 0.87 |
| sdma | PASS | PASS | PASS | 1.05† | 1.08† | 1.03† |
| secp256k1 | PASS | PASS | PASS | 1.03 | 1.03 | 1.00 |
| segsort | PASS | PASS | PASS | 0.72 | 0.81 | 1.12 |
| shmembench | PASS | PASS | PASS | 0.43 | 0.68 | 1.58 |
| shuffle | PASS | PASS | PASS | 0.79† | 1.00 | 1.18† |
| sobol | PASS | PASS | PASS | 0.97 | 0.97 | 1.00 |
| sosfil | PASS | PASS | PASS | 1.03 | 1.03 | 1.00 |
| split | PASS | PASS | PASS | 0.95 | 1.00 | 1.05 |
| sssp | FAIL | FAIL | FAIL | – | – | – |
| stddev | PASS | PASS | PASS | 0.02 | 0.74 | 42.97 |
| stencil1d | PASS | PASS | PASS | 0.98 | 0.86 | 0.88 |
| stencil3d | PASS | PASS | PASS | 0.98 | 1.00 | 1.02 |
| storeKVCache | TIMEOUT | FAIL | TIMEOUT | – | – | – |
| streamPriority | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| svt | PASS | PASS | PASS | 0.91 | 0.91 | 1.00 |
| tensorAccessor | PASS | PASS | PASS | 0.90 | 0.90 | 1.01 |
| tensorT | PASS | PASS | PASS | 1.11 | 1.12 | 1.01 |
| threadcpy | PASS | PASS | PASS | 1.11 | 1.11 | 1.00 |
| threadfence | PASS | PASS | PASS | 1.05 | 1.11 | 1.06 |
| tissue | PASS | PASS | PASS | 0.98 | 0.99 | 1.02 |
| tsa | PASS | PASS | PASS | 0.92 | 0.80 | 0.86 |
| unfold | PASS | PASS | PASS | 0.98 | 0.99 | 1.00 |
| upsample | PASS | PASS | PASS | 1.00 | 0.99 | 1.00 |
| vanGenuchten | PASS | PASS | PASS | 1.02 | 1.02 | 1.00 |
| vol2col | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| wedford | PASS | PASS | PASS | 1.02 | 0.98 | 0.97 |
| wenofv | FAIL | FAIL | FAIL | – | – | – |
| winograd | PASS | PASS | PASS | 1.01 | 1.05 | 1.04 |
| wyllie | PASS | PASS | PASS | 0.99 | 0.99 | 1.01 |
| zeropoint | PASS | PASS | PASS | 0.69 | 0.75 | 1.09 |
| zoom | PASS | PASS | PASS | 0.95 | 0.96 | 1.01 |
