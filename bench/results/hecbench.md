# HeCBench: CUDA vs native SYCL vs cu2sycl (NVIDIA L4, 610.57.04)

HeCBench commit `4426c9fbdb`; 181 benchmarks selected (self-contained, no CUDA libraries, no input files). Each benchmark's CUDA program was compiled with nvcc; HeCBench's hand-written SYCL port and the cu2sycl translation of the CUDA program were compiled with DPC++ for the same GPU. All three variants of a benchmark run back to back in the same container; best of 2 interleaved rounds (one round for programs over 30 s).

Hosts: NVIDIA L4, 610.57.04, NVIDIA L4, 620.70.06.

| variant | builds | passes |
|---|---|---|
| CUDA (nvcc) | 180/181 | 167/181 |
| native SYCL (HeCBench port) | 176/181 | 159/181 |
| cu2sycl (from the CUDA program) | 175/181 | 162/181 |

On the **154** benchmarks where all three pass (geomean speed, higher = faster):

| | vs CUDA | vs native SYCL |
|---|---|---|
| native SYCL | 0.892× | 1 |
| cu2sycl | 0.975× | 1.092× |

cu2sycl vs native SYCL: faster on 25, within ±3% on 111, slower on 18.

Ratios come from the timing lines each program prints (kernel / region timers); † marks programs without comparable timer output, where whole-process wall time is used.

### Largest cu2sycl deficits vs native SYCL

| benchmark | cu2sycl / SYCL | cu2sycl / CUDA |
|---|---|---|
| atomicCAS | 0.63 | 1.31 |
| ecdh | 0.64 | 1.03 |
| rfs | 0.64 | 1.00 |
| nbnxm | 0.87 | 0.62 |
| threadfence | 0.87 | 0.86 |
| score | 0.89 | 0.95 |
| crs | 0.91 | 0.94 |
| page-rank | 0.91 | 0.86 |
| fluidSim | 0.91 | 0.97 |
| quicksort | 0.91 | 0.90 |
| ga | 0.93 | 0.83 |
| rainflow | 0.93 | 1.02 |
| expdist | 0.94 | 0.97 |
| svt | 0.95 | 0.87 |
| dpid | 0.95 | 0.96 |

### All benchmarks

| benchmark | cuda | native SYCL | cu2sycl | SYCL / CUDA | cu2sycl / CUDA | cu2sycl / SYCL |
|---|---|---|---|---|---|---|
| ace | PASS | PASS | PASS | 1.04 | 1.05 | 1.00 |
| adam | PASS | PASS | PASS | 0.74 | 1.27 | 1.72 |
| adv | PASS | PASS | PASS | 0.96 | 0.95 | 0.99 |
| aidw | PASS | PASS | PASS | 0.97 | 0.96 | 0.99 |
| aligned-types | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| asmooth | PASS | PASS | PASS | 0.38 | 0.93 | 2.41 |
| asta | PASS | no-build | PASS | – | 1.00 | – |
| atomicAggregate | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| atomicCAS | PASS | PASS | PASS | 2.07 | 1.31 | 0.63 |
| atomicIntrinsics | PASS | TIMEOUT | TIMEOUT | – | – | – |
| atomicPerf | PASS | TIMEOUT | PASS | – | 0.44 | – |
| atomicReduction | PASS | PASS | PASS | 1.00† | 0.99† | 1.00† |
| axpby | PASS | PASS | PASS | 0.07 | 0.07 | 1.00 |
| babelstream | PASS | PASS | PASS | 1.10† | 1.10† | 1.01† |
| backprop | PASS | PASS | PASS | 1.04 | 23.17 | 22.25 |
| base64e | PASS | PASS | PASS | 0.94 | 0.94 | 1.00 |
| bezier-surface | PASS | PASS | PASS | 0.78 | 0.81 | 1.03 |
| bh | PASS | TIMEOUT | PASS | – | 0.47 | – |
| bilateral | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bincount | PASS | PASS | PASS | 1.00 | 1.00 | 1.01 |
| binomial | PASS | PASS | PASS | 1.09 | 1.08 | 0.99 |
| bitonic-sort | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bitpacking | PASS | PASS | PASS | 0.92 | 0.98 | 1.06 |
| bitpermute | PASS | PASS | PASS | 0.73 | 0.73 | 0.99 |
| blockAccess | PASS | PASS | no-build | 1.00 | – | – |
| bn | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| bspline-vgh | PASS | PASS | PASS | 0.83 | 0.88 | 1.06 |
| btree | PASS | PASS | no-build | 1.05 | – | – |
| burger | PASS | PASS | PASS | 1.00 | 1.01 | 1.01 |
| car | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| cbsfil | PASS | PASS | PASS | 1.05 | 1.05 | 1.00 |
| ced | FAIL | FAIL | FAIL | – | – | – |
| chacha20 | PASS | PASS | PASS | 1.03 | 1.03 | 1.00 |
| chemv | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| chi2 | PASS | PASS | PASS | 1.07 | 0.96 | 0.96 |
| clink | FAIL | FAIL | FAIL | – | – | – |
| complex | PASS | PASS | PASS | 1.05 | 1.09 | 1.03 |
| compute-score | PASS | PASS | PASS | 0.81 | 0.81 | 1.00 |
| concat | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| concurrentKernels | PASS | PASS | PASS | 0.59 | 1.17 | 2.00 |
| convolution1D | TIMEOUT | TIMEOUT | no-build | – | – | – |
| convolutionSeparable | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| cooling | PASS | PASS | PASS | 0.84 | 0.84 | 1.00 |
| crc64 | PASS | PASS | PASS | 1.00† | 1.00† | 1.01† |
| cross | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| crs | PASS | PASS | PASS | 1.03 | 0.94 | 0.91 |
| dct8x8 | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| degrid | PASS | PASS | PASS | 1.01 | 0.97 | 0.96 |
| dense-embedding | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| dpid | PASS | PASS | PASS | 1.01 | 0.96 | 0.95 |
| dwconv | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| ecdh | PASS | PASS | PASS | 1.61 | 1.03 | 0.64 |
| eigenvalue | PASS | PASS | PASS | 1.03 | 1.02 | 0.99 |
| entropy | PASS | PASS | PASS | 0.94 | 0.95 | 1.01 |
| epistasis | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| expdist | PASS | PASS | PASS | 1.03 | 0.97 | 0.94 |
| f8cast | PASS | PASS | no-build | 1.49 | – | – |
| fft | PASS | PASS | PASS | 0.91 | 0.90 | 0.99 |
| filter | PASS | no-build | no-build | – | – | – |
| flip | PASS | PASS | PASS | 0.93 | 0.93 | 1.00 |
| floydwarshall | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| fluidSim | PASS | PASS | PASS | 1.07 | 0.97 | 0.91 |
| fpc | PASS | PASS | PASS | 1.29 | 1.71 | 1.33 |
| fresnel | no-build | PASS | PASS | – | – | 1.00 |
| fsm | PASS | PASS | PASS | 1.00† | 1.00† | 1.00† |
| fwt | PASS | PASS | PASS | 0.99 | 0.99 | 1.01 |
| ga | PASS | PASS | PASS | 0.89 | 0.83 | 0.93 |
| gabor | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| gamma-correction | PASS | PASS | PASS | 1.00 | 1.00 | 0.99 |
| gaussian | PASS | PASS | PASS | 0.99 | 0.99 | 1.01 |
| geglu | PASS | PASS | PASS | 0.82 | 0.82 | 1.00 |
| glu | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gmm | PASS | PASS | PASS | 0.73† | 0.83† | 1.14† |
| goulash | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gpp | PASS | PASS | PASS | 0.97 | 0.97 | 1.00 |
| gru2 | PASS | PASS | PASS | 0.83 | 0.85 | 1.02 |
| gsplat4d | PASS | PASS | PASS | 0.96 | 0.96 | 1.00 |
| haccmk | PASS | PASS | PASS | 1.09 | 1.09 | 1.00 |
| heat2d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| hellinger | PASS | PASS | PASS | 1.69 | 1.69 | 1.00 |
| histogram | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| hmm | PASS | PASS | PASS | 0.75 | 0.74 | 1.00 |
| hwt1d | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| is | PASS | PASS | PASS | 0.44 | 0.47 | 1.07 |
| iso2dfd | PASS | PASS | PASS | 1.00 | 1.02 | 1.02 |
| jaccard | PASS | PASS | PASS | 1.01 | 1.03 | 1.02 |
| jacobi | PASS | PASS | PASS | 0.07 | 0.95 | 14.36 |
| jenkins-hash | PASS | PASS | PASS | 0.97 | 0.98 | 1.00 |
| kalman | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| keccaktreehash | PASS | PASS | PASS | 1.04 | 1.03 | 0.99 |
| keogh | PASS | PASS | PASS | 0.95 | 0.95 | 1.01 |
| knn | PASS | PASS | PASS | 1.00† | 0.99† | 1.00† |
| layout | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| lfib4 | PASS | PASS | PASS | 0.56 | 0.58 | 1.04 |
| lif | PASS | PASS | PASS | 1.02 | 1.11 | 1.09 |
| linearprobing | PASS | PASS | PASS | 1.14 | 1.19 | 1.04 |
| lombscargle | PASS | PASS | PASS | 1.02 | 1.02 | 1.00 |
| mandelbrot | PASS | PASS | PASS | 0.84 | 0.80 | 0.96 |
| marchingCubes | PASS | TIMEOUT | PASS | – | 0.46 | – |
| mask | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| matern | PASS | PASS | PASS | 1.57 | 1.60 | 1.02 |
| matrix-rotate | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| matrixT | PASS | PASS | no-build | 1.00 | – | – |
| maxpool3d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| md5hash | PASS | PASS | PASS | 0.87 | 0.96 | 1.09 |
| mdh | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| merge | PASS | PASS | PASS | 0.79 | 0.79 | 1.00 |
| mergeVS | PASS | PASS | PASS | 0.99 | 1.00 | 1.00 |
| minkowski | PASS | PASS | PASS | 0.23 | 1.03 | 4.51 |
| mixbench | PASS | PASS | PASS | 1.09 | 1.09 | 1.00 |
| mr | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| mrc | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| mt | FAIL | FAIL | FAIL | – | – | – |
| nbnxm | PASS | PASS | PASS | 0.71 | 0.62 | 0.87 |
| nbody | PASS | PASS | PASS | 0.78 | 0.77 | 1.00 |
| nqueen | PASS | PASS | PASS | 0.90 | 0.90 | 1.00 |
| ntt | PASS | no-build | PASS | – | 0.95 | – |
| nw | PASS | PASS | PASS | 0.98 | 0.99 | 1.00 |
| overlap | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| overlay | PASS | PASS | PASS | 0.69 | 0.70 | 1.02 |
| p4 | PASS | PASS | PASS | 1.11 | 1.11 | 1.00 |
| page-rank | PASS | PASS | PASS | 0.95 | 0.86 | 0.91 |
| particle-diffusion | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| pathfinder | PASS | PASS | PASS | 0.95 | 1.49 | 1.57 |
| perlin | PASS | PASS | PASS | 0.92 | 5.35 | 5.84 |
| perplexity | PASS | PASS | PASS | 0.89 | 0.89 | 1.00 |
| pnpoly | PASS | PASS | PASS | 0.97 | 0.96 | 1.00 |
| pointwise | PASS | PASS | PASS | 0.79 | 0.88 | 1.12 |
| pool | PASS | PASS | PASS | 0.98 | 0.96 | 0.98 |
| present | PASS | PASS | PASS | 0.94 | 0.94 | 1.01 |
| projectile | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| pso | PASS | no-build | PASS | – | 1.06 | – |
| qem | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| qrg | PASS | PASS | PASS | 1.23 | 1.24 | 1.00 |
| quicksort | PASS | PASS | PASS | 0.98 | 0.90 | 0.91 |
| radixsort | PASS | PASS | PASS | 0.95 | 0.95 | 1.00 |
| rainflow | PASS | PASS | PASS | 1.09 | 1.02 | 0.93 |
| randomAccess | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| reverse | PASS | PASS | PASS | 0.55 | 0.55 | 0.99 |
| rfs | PASS | PASS | PASS | 1.56 | 1.00 | 0.64 |
| ring | PASS | PASS | PASS | 0.18 | 0.18 | 0.99 |
| rng-wallace | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| romberg | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| rtm8 | PASS | PASS | PASS | 0.94 | 0.97 | 1.03 |
| s8n | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| scan | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| scan2 | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| scatter | PASS | no-build | PASS | – | 0.06 | – |
| schur-complement | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| score | PASS | PASS | PASS | 1.08 | 0.95 | 0.89 |
| sdma | PASS | PASS | PASS | 1.04† | 1.03† | 0.99† |
| secp256k1 | PASS | PASS | PASS | 1.04 | 1.04 | 1.00 |
| segsort | PASS | PASS | PASS | 0.88 | 0.94 | 1.07 |
| shmembench | PASS | PASS | PASS | 0.32 | 0.68 | 2.12 |
| shuffle | PASS | PASS | PASS | 0.81† | 1.00 | 1.01† |
| sobol | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| sosfil | PASS | PASS | PASS | 1.02 | 1.02 | 1.00 |
| split | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| sssp | FAIL | FAIL | FAIL | – | – | – |
| stddev | PASS | PASS | PASS | 0.08 | 1.00 | 12.00 |
| stencil1d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| stencil3d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| storeKVCache | TIMEOUT | FAIL | TIMEOUT | – | – | – |
| streamPriority | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| svt | PASS | PASS | PASS | 0.92 | 0.87 | 0.95 |
| tensorAccessor | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| tensorT | PASS | PASS | PASS | 1.01 | 1.00 | 1.00 |
| threadcpy | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| threadfence | PASS | PASS | PASS | 0.99 | 0.86 | 0.87 |
| tissue | PASS | PASS | PASS | 0.93 | 0.94 | 1.00 |
| tsa | PASS | PASS | PASS | 0.97 | 0.97 | 1.00 |
| unfold | PASS | PASS | PASS | 1.00 | 1.01 | 1.00 |
| upsample | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| vanGenuchten | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| vol2col | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| wedford | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| wenofv | FAIL | FAIL | FAIL | – | – | – |
| winograd | PASS | PASS | PASS | 0.99 | 0.96 | 0.97 |
| wyllie | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| zeropoint | PASS | PASS | PASS | 0.83 | 0.95 | 1.15 |
| zoom | PASS | PASS | PASS | 0.99 | 1.00 | 1.01 |
