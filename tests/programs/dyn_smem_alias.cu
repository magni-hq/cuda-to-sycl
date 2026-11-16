// Two extern __shared__ arrays alias the same dynamic buffer; a device
// function also reaches it; the size comes from the launch.
#include <cuda_runtime.h>
#include <cstdio>

__device__ float load_from_dyn(int i) {
  extern __shared__ float dynf[];
  return dynf[i];
}

__global__ void alias(float *out, int *same, int n) {
  extern __shared__ float fbuf[];
  extern __shared__ int ibuf[];
  int *tail = (int *)&fbuf[n];  // second region after n floats
  int t = threadIdx.x;
  fbuf[t] = t * 0.5f;
  tail[t] = t + 1000;
  __syncthreads();
  out[t] = load_from_dyn(n - 1 - t) + (float)ibuf[n + t];
  if (t == 0) *same = ((void *)fbuf == (void *)ibuf);
}

__global__ void dbl(double *out) {
  extern __shared__ double dd[];
  dd[threadIdx.x] = threadIdx.x * 1.5;
  __syncthreads();
  out[threadIdx.x] = dd[blockDim.x - 1 - threadIdx.x];
}

int main() {
  const int n = 64;
  float *out;
  int *same;
  double *dout;
  cudaMalloc(&out, n * sizeof(float));
  cudaMalloc(&same, sizeof(int));
  cudaMalloc(&dout, n * sizeof(double));
  size_t bytes = n * sizeof(float) + n * sizeof(int);
  alias<<<1, n, bytes>>>(out, same, n);
  dbl<<<1, n, n * sizeof(double), 0>>>(dout);
  float h[n];
  int hs;
  double hd[n];
  cudaMemcpy(h, out, sizeof(h), cudaMemcpyDeviceToHost);
  cudaMemcpy(&hs, same, sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(hd, dout, sizeof(hd), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int t = 0; t < n; ++t) {
    float want = (n - 1 - t) * 0.5f + (float)(t + 1000);
    if (h[t] != want) { printf("out[%d]=%f want %f\n", t, h[t], want); bad++; }
    if (hd[t] != (n - 1 - t) * 1.5) { printf("dbl[%d]=%f\n", t, hd[t]); bad++; }
  }
  if (hs != 1) { printf("extern arrays do not alias\n"); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
