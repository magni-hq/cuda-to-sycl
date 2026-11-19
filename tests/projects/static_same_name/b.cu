#include "ab.h"

static __device__ int s_count = 1000;
namespace {
__constant__ float k_scale[2] = {-1.0f, 7.0f};
__device__ float offset() { return 200.0f; }
}

__global__ void kern_b(float *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = k_scale[0] * i + k_scale[1] + offset();
    atomicAdd(&s_count, 2);
  }
}

void run_b(float *out, int n) { kern_b<<<1, n>>>(out, n); }

int count_b() {
  int c;
  cudaMemcpyFromSymbol(&c, s_count, sizeof(int));
  return c;
}
