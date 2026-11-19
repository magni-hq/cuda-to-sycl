#include "defs.cuh"

static __device__ int local_f(int x) { return x + 100; }

__global__ void ka(int *out, int n) {
  int i = threadIdx.x;
  if (i < n) {
    Box b = {i};
    out[i] = local_f(bias(i)) + b.get();
    atomicAdd(&plain_count, 1);
  }
}

int run_a(int *out, int n) {
  ka<<<1, n>>>(out, n);
  int c = -1;
  cudaMemcpyFromSymbol(&c, plain_count, sizeof(int));
  return c;
}
