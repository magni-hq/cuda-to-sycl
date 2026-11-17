# HeCBench: CUDA vs native SYCL vs cu2sycl (NVIDIA L4, 610.57.04)

HeCBench commit `4426c9fbdb`; 183 benchmarks selected (self-contained, no CUDA libraries, no input files). Each benchmark's CUDA program was compiled with nvcc; HeCBench's hand-written SYCL port and the cu2sycl translation of the CUDA program were compiled with DPC++ for the same GPU. All three variants of a benchmark run back to back in the same container; best of 2 interleaved rounds (one round for programs over 30 s).

Hosts: NVIDIA L4, 610.57.04, NVIDIA L4, 620.70.06.

| variant | builds | passes |
|---|---|---|
| CUDA (nvcc) | 182/183 | 169/183 |
| native SYCL (HeCBench port) | 178/183 | 159/183 |
| cu2sycl (from the CUDA program) | 183/183 | 169/183 |

On the **158** benchmarks where all three pass (geomean speed, higher = faster):

| | vs CUDA | vs native SYCL |
|---|---|---|
| native SYCL | 0.902× | 1 |
| cu2sycl | 1.004× | 1.114× |

Median speed vs CUDA: native SYCL 1.000×, cu2sycl 0.999×. cu2sycl is within ±10% of CUDA on 128, slower on 18, faster on 12; counting nothing above 1.1× (every win capped), the geomean is 0.974×.

cu2sycl vs native SYCL: faster on 36, within ±3% on 101, slower on 21.

Ratios come from the timing lines each program prints (kernel / region timers); † marks programs without comparable timer output, where whole-process wall time is used.

### Largest cu2sycl deficits vs native SYCL

| benchmark | cu2sycl / SYCL | cu2sycl / CUDA |
|---|---|---|
| md5hash | 0.50 | 0.84 |
| merge | 0.57 | 0.78 |
| rfs | 0.64 | 1.00 |
| atomicCAS | 0.73 | 1.49 |
| quicksort | 0.77 | 0.84 |
| mandelbrot | 0.89 | 0.99 |
| binomial | 0.90 | 0.99 |
| ecdh | 0.90 | 1.44 |
| keccaktreehash | 0.92 | 1.01 |
| ga | 0.93 | 0.83 |
| winograd | 0.94 | 0.95 |
| haccmk | 0.95 | 1.02 |
| expdist | 0.95 | 0.98 |
| rainflow | 0.95 | 1.02 |
| threadfence | 0.95 | 0.94 |

### All benchmarks

| benchmark | cuda | native SYCL | cu2sycl | SYCL / CUDA | cu2sycl / CUDA | cu2sycl / SYCL |
|---|---|---|---|---|---|---|
| ace | PASS | PASS | PASS | 1.04 | 1.04 | 1.00 |
| adam | PASS | FAIL | PASS | – | 1.23 | – |
| adv | PASS | PASS | PASS | 0.98 | 0.95 | 0.97 |
| aidw | PASS | PASS | PASS | 0.96 | 1.01 | 1.05 |
| aligned-types | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| asmooth | PASS | PASS | PASS | 0.39 | 0.93 | 2.41 |
| asta | PASS | no-build | PASS | – | 1.00 | – |
| atomicAggregate | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| atomicCAS | PASS | PASS | PASS | 2.04 | 1.49 | 0.73 |
| atomicIntrinsics | PASS | TIMEOUT | PASS | – | 0.84 | – |
| atomicPerf | PASS | TIMEOUT | PASS | – | 1.00 | – |
| atomicReduction | PASS | PASS | PASS | 1.02† | 1.00† | 0.98† |
| axpby | PASS | PASS | PASS | 0.07 | 0.83 | 11.40 |
| babelstream | PASS | PASS | PASS | 1.06† | 1.07† | 1.00† |
| backprop | PASS | PASS | PASS | 0.94 | 19.19 | 20.38 |
| base64e | PASS | PASS | PASS | 1.01 | 1.02 | 1.01 |
| bezier-surface | PASS | PASS | PASS | 0.73 | 0.72 | 0.99 |
| bh | PASS | TIMEOUT | PASS | – | 0.99 | – |
| bilateral | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bincount | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| binomial | PASS | PASS | PASS | 1.10 | 0.99 | 0.90 |
| bitonic-sort | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bitpacking | PASS | PASS | PASS | 0.86 | 0.98 | 1.15 |
| bitpermute | PASS | PASS | PASS | 0.61 | 0.84 | 1.37 |
| blockAccess | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| bn | PASS | TIMEOUT | TIMEOUT | – | – | – |
| bspline-vgh | PASS | PASS | PASS | 0.83 | 0.91 | 1.09 |
| btree | PASS | PASS | PASS | 1.05 | 1.01 | 0.96 |
| burger | PASS | PASS | PASS | 1.00 | 1.01 | 1.01 |
| car | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| cbsfil | PASS | PASS | PASS | 1.04 | 1.20 | 1.15 |
| ced | FAIL | FAIL | FAIL | – | – | – |
| chacha20 | PASS | PASS | PASS | 1.03 | 1.02 | 1.00 |
| channelShuffle | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| chemv | PASS | PASS | PASS | 0.98 | 1.00 | 1.01 |
| chi2 | PASS | PASS | PASS | 1.03† | 0.88 | 0.99† |
| clink | FAIL | FAIL | FAIL | – | – | – |
| complex | PASS | PASS | PASS | 1.05 | 1.09 | 1.04 |
| compute-score | PASS | PASS | PASS | 0.81 | 1.00 | 1.23 |
| concat | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| concurrentKernels | PASS | PASS | PASS | 0.59 | 1.17 | 2.00 |
| convolution1D | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| convolutionSeparable | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| cooling | PASS | PASS | PASS | 0.84 | 0.85 | 1.01 |
| crc64 | PASS | PASS | PASS | 1.01† | 1.01† | 1.00† |
| cross | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| crs | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| dct8x8 | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| degrid | PASS | PASS | PASS | 1.01 | 1.02 | 1.01 |
| dense-embedding | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| dpid | PASS | PASS | PASS | 1.00 | 1.01 | 1.02 |
| dwconv | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| ecdh | PASS | PASS | PASS | 1.59 | 1.44 | 0.90 |
| eigenvalue | PASS | PASS | PASS | 1.03 | 1.04 | 1.01 |
| entropy | PASS | PASS | PASS | 0.93 | 0.95 | 1.02 |
| epistasis | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| expdist | PASS | PASS | PASS | 1.03 | 0.98 | 0.95 |
| f8cast | PASS | PASS | PASS | 1.00 | 0.99 | 1.00 |
| fft | PASS | PASS | PASS | 0.91 | 0.98 | 1.08 |
| filter | PASS | no-build | PASS | – | 0.98 | – |
| flip | PASS | PASS | PASS | 0.94 | 0.94 | 1.00 |
| floydwarshall | PASS | PASS | PASS | 1.00 | 0.99 | 1.00 |
| fluidSim | PASS | PASS | PASS | 1.05 | 1.02 | 0.97 |
| fpc | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| fresnel | no-build | PASS | PASS | – | – | 1.00 |
| fsm | PASS | PASS | PASS | 1.00† | 1.00† | 1.00† |
| fwt | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| ga | PASS | PASS | PASS | 0.89 | 0.83 | 0.93 |
| gabor | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| gamma-correction | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gaussian | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| geglu | PASS | PASS | PASS | 0.83 | 1.00 | 1.21 |
| glu | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gmm | FAIL | FAIL | FAIL | – | – | – |
| goulash | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| gpp | PASS | PASS | PASS | 0.97 | 1.00 | 1.03 |
| gru2 | PASS | PASS | PASS | 0.85 | 0.92 | 1.08 |
| gsplat4d | PASS | PASS | PASS | 0.96 | 0.96 | 1.00 |
| haccmk | PASS | PASS | PASS | 1.08 | 1.02 | 0.95 |
| heat2d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| hellinger | PASS | PASS | PASS | 1.51 | 1.55 | 1.03 |
| histogram | PASS | PASS | PASS | 1.01 | 1.02 | 1.02 |
| hmm | PASS | PASS | PASS | 0.69 | 0.69 | 1.00 |
| hwt1d | PASS | PASS | PASS | 1.11 | 1.23 | 1.10 |
| is | PASS | PASS | PASS | 0.42 | 0.49 | 1.16 |
| iso2dfd | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| jaccard | PASS | PASS | PASS | 1.01 | 1.03 | 1.02 |
| jacobi | PASS | PASS | PASS | 0.06 | 0.92 | 14.71 |
| jenkins-hash | PASS | PASS | PASS | 0.98 | 0.97 | 1.00 |
| kalman | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| keccaktreehash | PASS | PASS | PASS | 1.09 | 1.01 | 0.92 |
| keogh | PASS | PASS | PASS | 0.95 | 0.94 | 0.99 |
| knn | PASS | PASS | PASS | 1.01† | 0.98† | 0.97† |
| layout | PASS | PASS | PASS | 1.03 | 1.03 | 1.00 |
| lfib4 | PASS | PASS | PASS | 0.88† | 0.93† | 1.05† |
| lif | PASS | PASS | PASS | 1.00 | 1.15 | 1.15 |
| linearprobing | PASS | PASS | PASS | 1.13 | 1.11 | 0.99 |
| lombscargle | PASS | PASS | PASS | 1.01 | 1.01 | 1.01 |
| mandelbrot | PASS | PASS | PASS | 1.10 | 0.99 | 0.89 |
| marchingCubes | PASS | TIMEOUT | PASS | – | 1.00 | – |
| mask | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| matern | PASS | PASS | PASS | 0.97 | 0.97 | 1.00 |
| matrix-rotate | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| matrixT | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| maxpool3d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| md5hash | PASS | PASS | PASS | 1.70 | 0.84 | 0.50 |
| mdh | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| merge | PASS | PASS | PASS | 1.37 | 0.78 | 0.57 |
| mergeVS | PASS | PASS | PASS | 0.86 | 0.96 | 1.11 |
| minkowski | PASS | PASS | PASS | 0.23 | 1.04 | 4.52 |
| mixbench | PASS | PASS | PASS | 1.09 | 1.06 | 0.97 |
| mr | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| mrc | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| mt | FAIL | FAIL | FAIL | – | – | – |
| nbnxm | PASS | PASS | PASS | 0.71 | 0.82 | 1.16 |
| nbody | PASS | PASS | PASS | 0.78 | 1.08 | 1.39 |
| nqueen | PASS | PASS | PASS | 0.89 | 0.89 | 1.01 |
| ntt | PASS | no-build | PASS | – | 0.95 | – |
| nw | PASS | PASS | PASS | 0.98 | 0.99 | 1.00 |
| overlap | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| overlay | PASS | PASS | PASS | 1.02 | 1.00 | 0.98 |
| p4 | PASS | PASS | PASS | 1.08 | 1.10 | 1.02 |
| page-rank | PASS | PASS | PASS | 1.01 | 0.96 | 0.95 |
| particle-diffusion | PASS | PASS | PASS | 0.93 | 0.92 | 0.99 |
| pathfinder | PASS | PASS | PASS | 1.03 | 1.83 | 1.78 |
| perlin | PASS | PASS | PASS | 0.91 | 0.95 | 1.05 |
| perplexity | PASS | PASS | PASS | 0.89 | 0.89 | 1.00 |
| pnpoly | PASS | PASS | PASS | 0.97 | 0.96 | 1.00 |
| pointwise | PASS | PASS | PASS | 0.78 | 0.90 | 1.16 |
| pool | PASS | PASS | PASS | 0.97 | 0.96 | 0.98 |
| prefetch | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| present | PASS | PASS | PASS | 0.99 | 0.97 | 0.99 |
| projectile | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| pso | PASS | no-build | PASS | – | 1.07 | – |
| qem | PASS | PASS | PASS | 1.06 | 1.06 | 1.00 |
| qrg | PASS | PASS | PASS | 1.23 | 1.23 | 1.00 |
| quicksort | PASS | PASS | PASS | 1.09 | 0.84 | 0.77 |
| radixsort | PASS | PASS | PASS | 0.95 | 0.98 | 1.03 |
| rainflow | PASS | PASS | PASS | 1.08 | 1.02 | 0.95 |
| randomAccess | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| reverse | PASS | PASS | PASS | 0.56 | 0.91 | 1.61 |
| rfs | PASS | PASS | PASS | 1.56 | 1.00 | 0.64 |
| ring | PASS | PASS | PASS | 0.19 | 0.88 | 4.58 |
| rng-wallace | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| romberg | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| rtm8 | PASS | PASS | PASS | 0.96 | 0.96 | 1.00 |
| s8n | PASS | PASS | PASS | 0.98 | 0.98 | 1.00 |
| scan | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| scan2 | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| scatter | PASS | no-build | PASS | – | 0.99 | – |
| schur-complement | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| score | PASS | PASS | PASS | 1.08 | 1.19 | 1.10 |
| sdma | PASS | PASS | PASS | 1.09† | 1.08† | 0.99† |
| secp256k1 | PASS | PASS | PASS | 1.04 | 0.99 | 0.96 |
| segsort | PASS | PASS | PASS | 0.92 | 0.92 | 1.00 |
| shmembench | PASS | PASS | PASS | 0.32 | 0.68 | 2.10 |
| shuffle | PASS | PASS | PASS | 0.76† | 1.00 | 1.26† |
| sobol | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| sosfil | PASS | PASS | PASS | 1.02 | 1.02 | 1.00 |
| split | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| sssp | FAIL | FAIL | FAIL | – | – | – |
| stddev | PASS | PASS | PASS | 0.08 | 1.00 | 11.98 |
| stencil1d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| stencil3d | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| storeKVCache | PASS | PASS | PASS | 0.57 | 0.62 | 1.09 |
| streamPriority | TIMEOUT | TIMEOUT | TIMEOUT | – | – | – |
| svt | PASS | PASS | PASS | 0.91 | 0.94 | 1.03 |
| tensorAccessor | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| tensorT | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| threadcpy | PASS | PASS | PASS | 0.99 | 0.99 | 1.00 |
| threadfence | PASS | PASS | PASS | 0.99 | 0.94 | 0.95 |
| tissue | PASS | PASS | PASS | 0.93 | 0.93 | 1.00 |
| tsa | PASS | PASS | PASS | 0.95 | 0.97 | 1.02 |
| unfold | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| upsample | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| vanGenuchten | PASS | PASS | PASS | 1.01 | 1.01 | 1.00 |
| vol2col | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| wedford | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 |
| wenofv | FAIL | FAIL | FAIL | – | – | – |
| winograd | PASS | PASS | PASS | 1.02 | 0.95 | 0.94 |
| wyllie | PASS | PASS | PASS | 0.99 | 1.00 | 1.00 |
| zeropoint | PASS | PASS | PASS | 0.83 | 1.00 | 1.20 |
| zoom | PASS | PASS | PASS | 0.98 | 0.99 | 1.01 |
