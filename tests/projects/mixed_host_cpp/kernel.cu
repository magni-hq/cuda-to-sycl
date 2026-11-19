#include <cuda_runtime.h>
#include "gpu.h"

__global__ void saxpy(float a, const float *x, float *y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

__global__ void scale(float *d, float s, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) d[i] *= s;
}

__global__ void sum(const int *d, int *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(out, d[i]);
}

extern "C" void launch_saxpy(float a, const float *x, float *y, int n) {
  saxpy<<<(n + 127) / 128, 128>>>(a, x, y, n);
  cudaDeviceSynchronize();
}

void launch_scale(float *d, float s, int n) { scale<<<(n + 127) / 128, 128>>>(d, s, n); }

extern "C" int gpu_sum(const int *h, int n) {
  int *d, *o, r = 0;
  cudaMalloc((void **)&d, n * sizeof(int));
  cudaMalloc((void **)&o, sizeof(int));
  cudaMemcpy(d, h, n * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemset(o, 0, sizeof(int));
  sum<<<(n + 127) / 128, 128>>>(d, o, n);
  cudaMemcpy(&r, o, sizeof(int), cudaMemcpyDeviceToHost);
  cudaFree(d);
  cudaFree(o);
  return r;
}
