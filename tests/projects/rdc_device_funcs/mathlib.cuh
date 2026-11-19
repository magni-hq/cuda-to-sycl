// __device__ functions defined in mathlib.cu / chain.cu, called from kernels in main.cu (-rdc=true)
#ifndef MATHLIB_CUH
#define MATHLIB_CUH
#include <cuda_runtime.h>

extern __constant__ float c_factor;

__device__ int clampi(int v, int lo, int hi);       // pure
__device__ float scale(float x);                    // reads c_factor (defined in mathlib.cu)
__device__ float block_sum(float v);                // __shared__, __syncthreads, threadIdx
__device__ float twice_scale(float x);              // chain.cu: calls scale() across TUs
__device__ void bump(int *slot);                    // atomics through a pointer
#endif
