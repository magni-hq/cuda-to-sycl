# HeCBench: CUDA vs native SYCL vs cu2sycl (NVIDIA A10, 610.57.04)

HeCBench commit `4426c9fbdb`; 183 benchmarks selected (self-contained, no CUDA libraries, no input files). Each benchmark's CUDA program was compiled with nvcc; HeCBench's hand-written SYCL port and the cu2sycl translation of the CUDA program were compiled with DPC++ for the same GPU. All three variants of a benchmark run back to back in the same container; best of 2 interleaved rounds (one round for programs over 30 s).

Hosts: NVIDIA A10, 610.57.04.

| variant | builds | passes |
|---|---|---|
| CUDA (nvcc) | 182/183 | 170/183 |
| native SYCL (HeCBench port) | 178/183 | 159/183 |
| cu2sycl (from the CUDA program) | 182/183 | 169/183 |

On the **158** benchmarks where all three pass (geomean speed, higher = faster):

| | vs CUDA | vs native SYCL |
|---|---|---|
| native SYCL | 0.864× | 1 |
| cu2sycl | 1.002× | 1.160× |

Median speed vs CUDA: native SYCL 0.998×, cu2sycl 0.998×. cu2sycl is within ±10% of CUDA on 125, slower on 21, faster on 12; counting nothing above 1.1× (every win capped), the geomean is 0.967×.

cu2sycl vs native SYCL: faster on 30, within ±3% on 112, slower on 16.

Ratios come from the timing lines each program prints (kernel / region timers); † marks programs without comparable timer output, where whole-process wall time is used.

### Largest cu2sycl deficits vs native SYCL

| benchmark | cu2sycl / SYCL | cu2sycl / CUDA |
|---|---|---|
| quicksort | 0.38 | 0.81 |
| ecdh | 0.62 | 1.03 |
| rfs | 0.66 | 1.00 |
| atomicCAS | 0.71 | 1.65 |
| page-rank | 0.81 | 0.80 |
| nbnxm | 0.85 | 0.56 |
| score | 0.90 | 0.91 |
| ga | 0.90 | 0.84 |
| fluidSim | 0.91 | 0.97 |
| svt | 0.93 | 0.87 |
| expdist | 0.94 | 0.98 |
| rainflow | 0.94 | 1.02 |
| dpid | 0.94 | 0.94 |
| crs | 0.95 | 0.99 |
| threadfence | 0.95 | 0.93 |

### All benchmarks

| benchmark | cuda | native SYCL | cu2sycl | SYCL / CUDA | cu2sycl / CUDA | cu2sycl / SYCL |
|---|---|---|---|---|---|---|
| ace | PASS | PASS | PASS | 1.04 | 1.05 | 1.01 |
| adam | PASS | FAIL | PASS | – | 1.29 | – |
| adv | PASS | PASS | PASS | 0.99 | 0.97 | 0.98 |
| aidw | PASS | PASS | PASS | 0.96 | 0.96 | 0.99 |
| aligned-types | PASS | PASS | PASS | 1.12 | 1.11 | 0.99 |
| asmooth | PASS | PASS | PASS | 0.45 | 0.84 | 1.87 |
| asta | PASS | no-build | PASS | – | 1.01 | – |
| atomicAggregate | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| atomicCAS | PASS | PASS | PASS | 2.32 | 1.65 | 0.71 |
| atomicIntrinsics | PASS | TIMEOUT | PASS | – | 0.88 | – |
| atomicPerf | PASS | TIMEOUT | PASS | – | 1.00 | – |
| atomicReduction | PASS | PASS | PASS | 1.01† | 1.00† | 1.00† |
| axpby | PASS | PASS | PASS | 0.07 | 0.80 | 11.61 |
| babelstream | PASS | PASS | PASS | 1.12† | 1.14† | 1.01† |
| backprop | PASS | PASS | PASS | 1.03 | 36.41 | 35.52 |
| base64e | PASS | PASS | PASS | 0.98 | 0.99 | 1.01 |
| bezier-surface | PASS | PASS | PASS | 0.73 | 0.72 | 0.99 |
| bh | PASS | TIMEOUT | PASS | – | 0.99 | – |
| bilateral | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bincount | PASS | PASS | PASS | 0.99 | 1.00 | 1.02 |
| binomial | PASS | PASS | PASS | 1.11 | 1.11 | 1.00 |
| bitonic-sort | PASS | PASS | PASS | 1.01 | 1.02 | 1.00 |
| bitpacking | PASS | PASS | PASS | 0.94 | 1.01 | 1.07 |
| bitpermute | PASS | PASS | PASS | 0.65 | 0.65 | 1.01 |
| blockAccess | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bn | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| bspline-vgh | PASS | PASS | PASS | 0.93 | 0.98 | 1.05 |
| btree | PASS | PASS | PASS | 0.99 | 1.01 | 1.01 |
| burger | PASS | PASS | PASS | 1.00 | 1.02 | 1.02 |
| car | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| cbsfil | PASS | PASS | PASS | 1.06 | 1.06 | 1.00 |
| ced | FAIL | FAIL | FAIL | – | – | – |
| chacha20 | PASS | PASS | PASS | 1.03 | 1.03 | 1.00 |
| channelShuffle | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| chemv | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| chi2 | PASS | PASS | PASS | 0.98† | 0.91 | 0.98† |
| clink | FAIL | FAIL | FAIL | – | – | – |
| complex | PASS | PASS | PASS | 1.06 | 1.09 | 1.03 |
| compute-score | PASS | PASS | PASS | 0.78 | 0.78 | 1.00 |
| concat | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| concurrentKernels | PASS | PASS | PASS | 0.58 | 1.16 | 2.00 |
| convolution1D | TIMEOUT | TIMEOUT | no-build | – | – | – |
| convolutionSeparable | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| cooling | PASS | PASS | PASS | 0.84 | 0.84 | 1.00 |
| crc64 | PASS | PASS | PASS | 0.96† | 0.96† | 1.00† |
| cross | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| crs | PASS | PASS | PASS | 1.05 | 0.99 | 0.95 |
| dct8x8 | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| degrid | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| dense-embedding | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| dpid | PASS | PASS | PASS | 1.00 | 0.94 | 0.94 |
| dwconv | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| ecdh | PASS | PASS | PASS | 1.65 | 1.03 | 0.62 |
| eigenvalue | PASS | PASS | PASS | 1.02 | 1.02 | 1.00 |
| entropy | PASS | PASS | PASS | 0.94 | 0.96 | 1.02 |
| epistasis | PASS | TIMEOUT | TIMEOUT | – | – | – |
| expdist | PASS | PASS | PASS | 1.04 | 0.98 | 0.94 |
| f8cast | PASS | PASS | PASS | 0.97 | 0.89 | 1.03 |
| fft | PASS | PASS | PASS | 0.88 | 0.96 | 1.09 |
| filter | PASS | no-build | PASS | – | 0.98 | – |
| flip | PASS | PASS | PASS | 0.86 | 0.86 | 1.00 |
| floydwarshall | PASS | PASS | PASS | 1.00 | 1.00 | 1.01 |
| fluidSim | PASS | PASS | PASS | 1.07 | 0.97 | 0.91 |
| fpc | PASS | PASS | PASS | 0.91 | 0.91 | 1.01 |
| fresnel | no-build | PASS | PASS | – | – | 1.00 |
| fsm | PASS | PASS | PASS | 1.00† | 1.00† | 1.00† |
| fwt | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| ga | PASS | PASS | PASS | 0.93 | 0.84 | 0.90 |
| gabor | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| gamma-correction | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gaussian | PASS | PASS | PASS | 1.02 | 1.03 | 1.00 |
| geglu | PASS | PASS | PASS | 0.39 | 0.98 | 2.51 |
| glu | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gmm | PASS | PASS | PASS | 0.71† | 0.72† | 1.02† |
| goulash | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gpp | PASS | PASS | PASS | 0.93 | 0.97 | 1.04 |
| gru2 | PASS | PASS | PASS | 0.82 | 0.93 | 1.14 |
| gsplat4d | PASS | PASS | PASS | 0.96 | 0.96 | 1.00 |
| haccmk | PASS | PASS | PASS | 1.09 | 1.09 | 1.00 |
| heat2d | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| hellinger | PASS | PASS | PASS | 2.09 | 2.08 | 1.00 |
| histogram | PASS | PASS | PASS | 1.06 | 1.07 | 1.01 |
| hmm | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| hwt1d | PASS | PASS | PASS | 1.02 | 1.03 | 1.01 |
| is | PASS | PASS | PASS | 0.58 | 0.64 | 1.10 |
| iso2dfd | PASS | PASS | PASS | 1.00 | 0.99 | 0.99 |
| jaccard | PASS | PASS | PASS | 0.84 | 0.84 | 1.00 |
| jacobi | PASS | PASS | PASS | 0.04 | 0.93 | 25.21 |
| jenkins-hash | PASS | PASS | PASS | 1.02 | 1.02 | 1.00 |
| kalman | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| keccaktreehash | PASS | PASS | PASS | 1.06 | 1.05 | 0.99 |
| keogh | PASS | PASS | PASS | 0.95 | 0.95 | 1.00 |
| knn | PASS | PASS | PASS | 1.00† | 1.01† | 1.02† |
| layout | PASS | PASS | PASS | 0.97 | 0.97 | 1.00 |
| lfib4 | PASS | PASS | PASS | 0.85† | 0.85† | 1.00† |
| lif | PASS | PASS | PASS | 1.01 | 1.16 | 1.15 |
| linearprobing | PASS | PASS | PASS | 1.15 | 1.18 | 1.02 |
| lombscargle | PASS | PASS | PASS | 1.07 | 1.09 | 1.02 |
| mandelbrot | PASS | PASS | PASS | 1.00 | 0.96 | 0.95 |
| marchingCubes | PASS | TIMEOUT | PASS | – | 1.01 | – |
| mask | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| matern | PASS | PASS | PASS | 0.97 | 0.99 | 1.02 |
| matrix-rotate | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| matrixT | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| maxpool3d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| md5hash | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| mdh | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| merge | PASS | PASS | PASS | 0.81 | 0.93 | 1.15 |
| mergeVS | PASS | PASS | PASS | 0.98 | 0.99 | 1.01 |
| minkowski | PASS | PASS | PASS | 0.24 | 1.04 | 4.33 |
| mixbench | PASS | PASS | PASS | 1.09 | 1.09 | 1.00 |
| mr | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| mrc | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| mt | FAIL | FAIL | FAIL | – | – | – |
| nbnxm | PASS | PASS | PASS | 0.66 | 0.56 | 0.85 |
| nbody | PASS | PASS | PASS | 0.76 | 0.76 | 1.00 |
| nqueen | PASS | PASS | PASS | 0.90 | 0.91 | 1.01 |
| ntt | PASS | no-build | PASS | – | 1.00 | – |
| nw | PASS | PASS | PASS | 0.95 | 0.95 | 0.99 |
| overlap | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| overlay | PASS | PASS | PASS | 0.64 | 0.93 | 1.45 |
| p4 | PASS | PASS | PASS | 1.01 | 1.03 | 1.01 |
| page-rank | PASS | PASS | PASS | 0.99 | 0.80 | 0.81 |
| particle-diffusion | PASS | PASS | PASS | 0.97 | 1.01 | 1.04 |
| pathfinder | PASS | PASS | PASS | 1.04 | 2.18 | 2.10 |
| perlin | PASS | PASS | PASS | 0.90 | 0.95 | 1.06 |
| perplexity | PASS | PASS | PASS | 0.91 | 0.91 | 1.00 |
| pnpoly | PASS | PASS | PASS | 0.97 | 0.96 | 1.00 |
| pointwise | PASS | PASS | PASS | 0.90 | 0.91 | 1.01 |
| pool | PASS | PASS | PASS | 0.98 | 0.96 | 0.98 |
| prefetch | PASS | PASS | PASS | 0.99 | 1.00 | 1.00 |
| present | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| projectile | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| pso | PASS | no-build | PASS | – | 1.06 | – |
| qem | PASS | PASS | PASS | 1.01 | 0.99 | 0.97 |
| qrg | PASS | PASS | PASS | 1.19 | 1.19 | 1.00 |
| quicksort | PASS | PASS | PASS | 2.12 | 0.81 | 0.38 |
| radixsort | PASS | PASS | PASS | 0.96 | 0.99 | 1.03 |
| rainflow | PASS | PASS | PASS | 1.08 | 1.02 | 0.94 |
| randomAccess | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| reverse | PASS | PASS | PASS | 0.54 | 0.91 | 1.69 |
| rfs | PASS | PASS | PASS | 1.51 | 1.00 | 0.66 |
| ring | PASS | PASS | PASS | 0.00 | 0.77 | 1224.02 |
| rng-wallace | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| romberg | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| rtm8 | PASS | PASS | PASS | 0.92 | 0.99 | 1.07 |
| s8n | PASS | PASS | PASS | 0.98 | 0.97 | 1.00 |
| scan | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| scan2 | PASS | PASS | PASS | 0.90 | 0.90 | 1.00 |
| scatter | PASS | no-build | PASS | – | 1.00 | – |
| schur-complement | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| score | PASS | PASS | PASS | 1.01 | 0.91 | 0.90 |
| sdma | PASS | PASS | PASS | 1.04† | 1.02† | 0.98† |
| secp256k1 | PASS | PASS | PASS | 1.04 | 1.04 | 1.00 |
| segsort | PASS | PASS | PASS | 0.90 | 0.95 | 1.06 |
| shmembench | PASS | PASS | PASS | 0.43 | 0.68 | 1.57 |
| shuffle | PASS | PASS | PASS | 0.74† | 1.00 | 1.23† |
| sobol | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| sosfil | PASS | PASS | PASS | 1.02 | 1.02 | 1.00 |
| split | PASS | PASS | PASS | 0.92 | 0.98 | 1.06 |
| sssp | FAIL | FAIL | FAIL | – | – | – |
| stddev | PASS | PASS | PASS | 0.05 | 0.97 | 20.07 |
| stencil1d | PASS | PASS | PASS | 0.99 | 0.98 | 0.99 |
| stencil3d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| storeKVCache | PASS | TIMEOUT | TIMEOUT | – | – | – |
| streamPriority | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| svt | PASS | PASS | PASS | 0.93 | 0.87 | 0.93 |
| tensorAccessor | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| tensorT | PASS | PASS | PASS | 1.04 | 1.04 | 1.00 |
| threadcpy | PASS | PASS | PASS | 1.20 | 1.20 | 1.00 |
| threadfence | PASS | PASS | PASS | 0.98 | 0.93 | 0.95 |
| tissue | PASS | PASS | PASS | 0.91 | 0.90 | 1.00 |
| tsa | PASS | PASS | PASS | 1.03 | 1.02 | 0.99 |
| unfold | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| upsample | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| vanGenuchten | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| vol2col | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| wedford | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| wenofv | FAIL | FAIL | FAIL | – | – | – |
| winograd | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| wyllie | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| zeropoint | PASS | PASS | PASS | 0.83 | 0.95 | 1.15 |
| zoom | PASS | PASS | PASS | 0.98 | 0.99 | 1.01 |
