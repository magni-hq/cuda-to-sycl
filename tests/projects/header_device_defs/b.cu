#include "defs.cuh"

static __device__ int local_f(int x);          // declared ahead, defined below

__global__ void kb(int *out, int n) {
  int i = threadIdx.x;
  if (i < n) {
    out[i] = local_f(bias(i));
    atomicAdd(&plain_count, 3);
  }
}

static __device__ int local_f(int x) { return x + 200; }

int run_b(int *out, int n) {
  kb<<<1, n>>>(out, n);
  int c = -1;
  cudaMemcpyFromSymbol(&c, plain_count, sizeof(int));
  return c;
}
