// file-local device symbols: b.cu has its own variables with the same names
#include "ab.h"

static __device__ int s_count;
namespace {
__constant__ float k_scale[2] = {2.0f, 1.0f};
__device__ float offset() { return 100.0f; }
}

__global__ void kern_a(float *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = k_scale[0] * i + k_scale[1] + offset();
    atomicAdd(&s_count, 1);
  }
}

void run_a(float *out, int n) {
  float k[2] = {3.0f, 0.5f};
  cudaMemcpyToSymbol(k_scale, k, sizeof(k));
  kern_a<<<1, n>>>(out, n);
}

int count_a() {
  int c;
  cudaMemcpyFromSymbol(&c, s_count, sizeof(int));
  return c;
}
