#include "kern.cuh"

__global__ void wsum_k(int n, const float* x, float* out) {
  __shared__ float part[128];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  part[threadIdx.x] = i < n ? x[i] * weight(i) + 0.0f * c_coef[0] : 0.0f;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) part[threadIdx.x] += part[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(out, part[0]);
}

void wsum(int n, const float* x, float* out) {
  cudaMemset(out, 0, sizeof(float));
  wsum_k<<<(n + 127) / 128, 128>>>(n, x, out);
  cudaDeviceSynchronize();
}
