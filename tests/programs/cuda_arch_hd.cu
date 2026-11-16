// __host__ __device__ function with an #ifdef __CUDA_ARCH__ split: the device
// path and the host path must both be taken in the right place.
#include <cuda_runtime.h>
#include <cstdio>

__host__ __device__ int where_am_i() {
#ifdef __CUDA_ARCH__
  return 1;
#else
  return 0;
#endif
}

__host__ __device__ inline float lerp(float a, float b, float t) { return a + t * (b - a); }

__global__ void k(int *o, float *f) {
  o[threadIdx.x] = where_am_i();
  f[threadIdx.x] = lerp(0.0f, 10.0f, threadIdx.x / 4.0f);
}

int main() {
  int *o;
  float *f;
  cudaMalloc(&o, 4 * sizeof(int));
  cudaMalloc(&f, 4 * sizeof(float));
  k<<<1, 4>>>(o, f);
  int h[4];
  float hf[4];
  cudaMemcpy(h, o, sizeof(h), cudaMemcpyDeviceToHost);
  cudaMemcpy(hf, f, sizeof(hf), cudaMemcpyDeviceToHost);
  int bad = 0;
  if (where_am_i() != 0) { printf("host path wrong\n"); bad++; }
  for (int i = 0; i < 4; ++i) {
    if (h[i] != 1) { printf("device path wrong at %d: %d\n", i, h[i]); bad++; }
    if (hf[i] != lerp(0.0f, 10.0f, i / 4.0f)) { printf("lerp %d: %f\n", i, hf[i]); bad++; }
  }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
