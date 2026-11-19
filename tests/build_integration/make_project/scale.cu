#include "kern.cuh"

__constant__ float c_coef[4];

__device__ float weight(int i) { return c_coef[i % 4]; }

__global__ void scale_k(int n, float* y, const float* x) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i] * weight(i);
}

void set_coef(const float* h) { cudaMemcpyToSymbol(c_coef, h, 4 * sizeof(float)); }

void scale(int n, float* y, const float* x) {
  scale_k<<<(n + 127) / 128, 128>>>(n, y, x);
  cudaDeviceSynchronize();
}
