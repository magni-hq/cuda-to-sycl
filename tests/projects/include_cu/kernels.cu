// compiled only as part of main.cu (#include "kernels.cu"), not on its own
#ifndef KERNELS_CU
#define KERNELS_CU

__constant__ float c_scale[2];

__device__ float scaled(float v) { return v * c_scale[0] + c_scale[1]; }

__global__ void apply(float *d, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) d[i] = scaled(d[i]);
}

#endif
