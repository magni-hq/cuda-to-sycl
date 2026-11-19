// host-compiler C++ that uses the CUDA runtime API and calls launchers
// (extern "C" and C++ linkage) defined in kernel.cu
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include "gpu.h"

int main() {
  const int n = 1000;
  std::vector<float> x(n), y(n);
  for (int i = 0; i < n; ++i) { x[i] = (float)i; y[i] = 1.0f; }
  float *dx, *dy;
  cudaMalloc((void **)&dx, n * sizeof(float));
  cudaMalloc((void **)&dy, n * sizeof(float));
  cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dy, y.data(), n * sizeof(float), cudaMemcpyHostToDevice);
  launch_saxpy(2.0f, dx, dy, n);
  launch_scale(dy, 0.5f, n);
  cudaMemcpy(y.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i)
    if (y[i] != (2.0f * i + 1.0f) * 0.5f) { printf("y[%d]=%f\n", i, y[i]); bad++; break; }
  float m = host_mean(y.data(), n);
  if (m < 499.9f || m > 500.1f) { printf("mean %f\n", m); bad++; }
  std::vector<int> v(n);
  for (int i = 0; i < n; ++i) v[i] = i % 10;
  int s = gpu_sum(v.data(), n);
  if (s != 4500 || c_square(s / 100) != 2025) { printf("sum %d\n", s); bad++; }
  cudaFree(dx);
  cudaFree(dy);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
