#pragma once
#include <cuda_runtime.h>

extern __constant__ float c_coef[4];          // defined in scale.cu, read in reduce.cu
__device__ float weight(int i);               // defined in scale.cu, called in reduce.cu

void set_coef(const float* h);                // scale.cu
void scale(int n, float* y, const float* x);  // scale.cu: y = x * weight
void wsum(int n, const float* x, float* out); // reduce.cu: *out = sum x * weight
