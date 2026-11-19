#include "globals.cuh"

__device__ int d_counter = 5;
__constant__ float c_coef[4];
__device__ float d_buf[16];
__constant__ Params c_params = {16, 0.5f};

void set_coef(const float *h) { cudaMemcpyToSymbol(c_coef, h, 4 * sizeof(float)); }

float read_buf(int i) {
  float v;
  cudaMemcpyFromSymbol(&v, d_buf, sizeof(float), i * sizeof(float));
  return v;
}
