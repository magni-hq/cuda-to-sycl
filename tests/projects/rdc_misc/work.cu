#include "state.cuh"
#include "work.cuh"

// a file-local helper calling device functions of state.cu
static __device__ float row_value(int t) {
  Acc a = {0.0f, 0};
  for (int j = 0; j < cfg::c_n; ++j) acc_add(a, (float)(t + j), weight(j));
  acc_add(a, 0.5f);                       // default argument
  return a.sum / a.n;
}

__global__ void work(float *out) {
  int t = threadIdx.x;
  out[t] = row_value(t);
  d_ptr[t] = 2.0f * t;
  atomicAdd(&m_total, t);
}
