// separate compilation: a __managed__ variable, a __device__ pointer, a
// namespace-qualified __constant__, and device functions with default
// arguments and struct references, defined in state.cu
#pragma once
#include <cuda_runtime.h>

struct Acc { float sum; int n; };

extern __managed__ int m_total;
extern __device__ float *d_ptr;
namespace cfg {
extern __constant__ int c_n;
extern __constant__ float c_w[3];
}

__device__ void acc_add(Acc &a, float v, float w = 1.0f);
__device__ float weight(int i);
