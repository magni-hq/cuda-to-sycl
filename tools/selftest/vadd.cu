// Tiny CUDA program used to smoke-test SYCLomatic (c2s) and nvcc.
#include <cstdio>
#include <cuda_runtime.h>

__global__ void vadd(const float *a, const float *b, float *c, int n) {
  __shared__ float tile[256];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  tile[threadIdx.x] = (i < n) ? a[i] : 0.f;
  __syncthreads();
  float v = tile[threadIdx.x];
  v += __shfl_xor_sync(0xffffffff, v, 0) * 0.f;  // exercise a warp intrinsic
  if (i < n) c[i] = v + b[i];
}

int main() {
  const int n = 1000;
  float ha[n], hb[n], hc[n];
  for (int i = 0; i < n; ++i) { ha[i] = i; hb[i] = 2 * i; }
  float *da, *db, *dc;
  cudaMalloc(&da, n * sizeof(float));
  cudaMalloc(&db, n * sizeof(float));
  cudaMalloc(&dc, n * sizeof(float));
  cudaMemcpy(da, ha, n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(db, hb, n * sizeof(float), cudaMemcpyHostToDevice);
  vadd<<<(n + 255) / 256, 256>>>(da, db, dc, n);
  cudaDeviceSynchronize();
  cudaMemcpy(hc, dc, n * sizeof(float), cudaMemcpyDeviceToHost);
  int err = 0;
  for (int i = 0; i < n; ++i) err += hc[i] != 3.f * i;
  printf(err ? "RESULT: FAIL (%d)\n" : "RESULT: PASS\n", err);
  cudaFree(da); cudaFree(db); cudaFree(dc);
  return err != 0;
}
