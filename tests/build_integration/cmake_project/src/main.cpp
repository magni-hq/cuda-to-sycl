// Host C++: CUDA runtime and cuBLAS calls, a C function.
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "kern.cuh"
#include "checksum.h"

int main() {
  const int n = 1000;
  const float coef[4] = {1, 2, 3, 4};
  std::vector<float> x(n), y(n);
  for (int i = 0; i < n; ++i) x[i] = float(1 + i % 7);
  float *dx, *dy, *ds;
  cudaMalloc(&dx, n * sizeof(float));
  cudaMalloc(&dy, n * sizeof(float));
  cudaMalloc(&ds, sizeof(float));
  cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);
  set_coef(coef);
  scale(n, dy, dx);
  wsum(n, dx, ds);
  float s = 0, asum = 0;
  cudaMemcpy(&s, ds, sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(y.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost);
  cublasHandle_t h;
  cublasCreate(&h);
  cublasSasum(h, n, dy, 1, &asum);
  cublasDestroy(h);
  float want = 0;
  for (int i = 0; i < n; ++i) want += x[i] * coef[i % 4];
  int bad = 0;
  for (int i = 0; i < n; ++i) bad += y[i] != x[i] * coef[i % 4];
  unsigned cs = checksum(y.data(), n);
  printf("wsum %.1f asum %.1f checksum %u (want %.1f)\n", s, asum, cs, want);
  bad += s != want || asum != want || cs != (unsigned)want;
  cudaFree(dx);
  cudaFree(dy);
  cudaFree(ds);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
