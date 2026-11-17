// A __device__ symbol declared only under a feature macro (CUTLASS's
// synclog_buf under CUTLASS_ENABLE_SYNCLOG), used by a kernel under the same
// macro, next to an unconditional symbol: with the macro undefined the kernel
// must still build and run, and the unconditional symbol must work.
#include <cstdio>

#if defined(COND_SYMBOL_ENABLE_LOG)
__device__ unsigned *log_buf;
#endif
__device__ float scale_by;

__global__ void k(float *o) {
#if defined(COND_SYMBOL_ENABLE_LOG)
  if (log_buf) log_buf[threadIdx.x] = threadIdx.x;
#endif
  o[threadIdx.x] = scale_by * threadIdx.x;
}

int main() {
  const float s = 2.5f;
  cudaMemcpyToSymbol(scale_by, &s, sizeof s);
  float *d, h[32];
  cudaMalloc(&d, sizeof h);
  k<<<1, 32>>>(d);
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  bool ok = true;
  for (int i = 0; i < 32; ++i) ok &= h[i] == 2.5f * i;
  std::printf(ok ? "OK\n" : "FAIL\n");
  return ok ? 0 : 1;
}
