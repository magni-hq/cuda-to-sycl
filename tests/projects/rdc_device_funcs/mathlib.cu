#include "mathlib.cuh"

__constant__ float c_factor = 2.0f;

__device__ int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

__device__ float scale(float x) { return x * c_factor; }

__device__ float block_sum(float v) {
  __shared__ float s[64];
  s[threadIdx.x] = v;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o) s[threadIdx.x] += s[threadIdx.x + o];
    __syncthreads();
  }
  float r = s[0];
  __syncthreads();
  return r;
}

__device__ void bump(int *slot) { atomicAdd(slot, 1); }
