// Error-check macros around runtime calls, and macros whose bodies use
// device built-ins (threadIdx, __syncthreads, warp shuffles).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                   \
  do {                                                                     \
    cudaError_t err_ = (call);                                             \
    if (err_ != cudaSuccess) {                                             \
      fprintf(stderr, "CUDA error %s: %s\n", #call, cudaGetErrorString(err_)); \
      exit(1);                                                             \
    }                                                                      \
  } while (0)

#define GTID (blockIdx.x * blockDim.x + threadIdx.x)
#define LANE (threadIdx.x & 31)
#define BARRIER() __syncthreads()
#define WARP_BCAST(v) __shfl_sync(0xffffffff, (v), 0)

__global__ void k(int *o, int n) {
  __shared__ int s[64];
  int i = GTID;
  s[threadIdx.x] = i;
  BARRIER();
  int lead = WARP_BCAST(s[threadIdx.x]);
  if (i < n) o[i] = lead * 100 + LANE;
}

int main() {
  const int n = 128;
  int *d;
  CUDA_CHECK(cudaMalloc(&d, n * sizeof(int)));
  CUDA_CHECK(cudaMemset(d, 0, n * sizeof(int)));
  k<<<n / 64, 64>>>(d, n);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  int h[n];
  CUDA_CHECK(cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int i = 0; i < n; ++i)
    if (h[i] != (i - i % 32) * 100 + i % 32) { printf("o[%d]=%d\n", i, h[i]); bad++; }
  CUDA_CHECK(cudaFree(d));
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
