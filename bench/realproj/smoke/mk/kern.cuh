#pragma once
#include <cuda_runtime.h>
void saxpy(int n, float a, const float* x, float* y);
__device__ inline float twice(float v) { return 2.0f * v; }
