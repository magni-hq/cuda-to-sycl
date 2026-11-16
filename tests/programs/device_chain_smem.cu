// Three-deep device call chain where the innermost and middle functions own
// __shared__ arrays and synchronize; called from a 1-D kernel and a 2-D kernel.
#include <cuda_runtime.h>
#include <cstdio>

__device__ int leaf(int v) {
  __shared__ int buf[64];
  int t = threadIdx.y * blockDim.x + threadIdx.x;
  buf[t] = v;
  __syncthreads();
  int r = buf[(t + 1) % (blockDim.x * blockDim.y)];
  __syncthreads();
  return r;
}

__device__ int middle(int v) {
  __shared__ int tmp[2];
  int t = threadIdx.y * blockDim.x + threadIdx.x;
  if (t == 0) tmp[0] = 1000;
  __syncthreads();
  return leaf(v) + tmp[0];
}

__device__ int top(int v) { return middle(v * 2); }

__global__ void k1d(int *o) { o[threadIdx.x] = top(threadIdx.x); }

__global__ void k2d(int *o) {
  int t = threadIdx.y * blockDim.x + threadIdx.x;
  o[t] = top(t + 100);
}

int main() {
  int *d;
  cudaMalloc(&d, 64 * sizeof(int));
  int h[64];
  int bad = 0;
  k1d<<<1, 64>>>(d);
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  for (int t = 0; t < 64; ++t)
    if (h[t] != ((t + 1) % 64) * 2 + 1000) { printf("1d[%d]=%d\n", t, h[t]); bad++; }
  k2d<<<1, dim3(8, 8)>>>(d);
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  for (int t = 0; t < 64; ++t)
    if (h[t] != ((t + 1) % 64 + 100) * 2 + 1000) { printf("2d[%d]=%d\n", t, h[t]); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
