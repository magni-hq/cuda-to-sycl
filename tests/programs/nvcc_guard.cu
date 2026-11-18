// Code selecting its path by compiler identity (__NVCC__): the translation is
// what nvcc compiles, so the nvcc branch is taken in both passes.
#include <cuda_runtime.h>
#include <cstdio>

#if defined(__NVCC__) || defined(__CUDACC_RTC__)
#define FEATURE_OK 1
#endif

__host__ __device__ int feature() {
#if defined(FEATURE_OK)
  return 7;
#else
  return -1;   // CUTLASS would trap here (CUTE_INVALID_CONTROL_PATH)
#endif
}

#ifndef __NVCC__
#error "__NVCC__ guard not taken"
#endif

__global__ void kern(int *o) { o[threadIdx.x] = feature() + (int)threadIdx.x; }

int main() {
  int *o;
  cudaMalloc(&o, 4 * sizeof(int));
  kern<<<1, 4>>>(o);
  int h[4];
  cudaMemcpy(h, o, sizeof(h), cudaMemcpyDeviceToHost);
  int bad = feature() != 7;
  for (int i = 0; i < 4; ++i) bad += h[i] != 7 + i;
  cudaFree(o);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
