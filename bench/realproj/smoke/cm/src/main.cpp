#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "kern.cuh"
int main(int argc, char** argv) {
  int n = argc > 1 ? atoi(argv[1]) : 1000;
  std::vector<float> x(n, 1.0f), y(n, 2.0f);
  float *dx, *dy;
  cudaMalloc(&dx, n * sizeof(float)); cudaMalloc(&dy, n * sizeof(float));
  cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dy, y.data(), n * sizeof(float), cudaMemcpyHostToDevice);
  saxpy(n, 3.0f, dx, dy);
  cublasHandle_t h; cublasCreate(&h); float s = 0; cublasSasum(h, n, dy, 1, &s); cublasDestroy(h);
  printf("sum %.1f\n", s);
  return s == 5.0f * n ? 0 : 1;
}
