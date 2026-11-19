// a header included by several TUs (whole-program compilation, no -rdc):
// inline/template device functions, a kernel, and static device
// variables of which every TU has its own copy
#pragma once
#include <cuda_runtime.h>

static __constant__ int c_tab[4];
static __device__ int hdr_count;

inline __device__ int sq(int x) { return x * x; }
__device__ __forceinline__ int twice(int x) { return 2 * x; }
template <typename T> __device__ T maxv(T a, T b) { return a > b ? a : b; }
__host__ __device__ inline int mix(int a, int b) { return 3 * a + b; }

// a static kernel: each includer has its own, reading its own copies (a
// template kernel instantiated in several TUs would be one kernel for nvcc)
static __global__ void tab_kernel(int *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = maxv(sq(c_tab[i % 4]), twice(i)) + mix(i, 1);
    atomicAdd(&hdr_count, 1);
  }
}

int run1(int *out, int n);
int run2(int *out, int n);
