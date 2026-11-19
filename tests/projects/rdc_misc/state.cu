#include "state.cuh"

__managed__ int m_total = 0;
__device__ float *d_ptr;
namespace cfg {
__constant__ int c_n = 8;
__constant__ float c_w[3] = {1.0f, 2.0f, 4.0f};
}

__device__ void acc_add(Acc &a, float v, float w) {
  a.sum += v * w;
  a.n += 1;
}

__device__ float weight(int i) { return cfg::c_w[i % 3]; }
