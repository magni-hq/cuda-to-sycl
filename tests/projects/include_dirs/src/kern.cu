#include "vec.cuh"

__constant__ float c_gain[2] = {2.0f, 3.0f};

__device__ float gain(int i) { return c_gain[i & 1]; }

__global__ void kscale(V2 *v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    v[i] = scale(v[i], gain(i));
    atomicAdd(&s_hits, 1);
  }
}

int hits_in_kern() {
  int h = -1;
  cudaMemcpyFromSymbol(&h, s_hits, sizeof(int));
  return h;
}
