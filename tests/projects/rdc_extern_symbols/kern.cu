#include "globals.cuh"

__global__ void fill(int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && i < c_params.n) {
    d_buf[i] = c_coef[i % 4] * i + c_params.bias;
    atomicAdd(&d_counter, 1);
  }
}

void run_fill(int n) { fill<<<2, 8>>>(n); }
