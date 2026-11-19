#include <cstdio>
#include "kernels.cuh"

int main() {
  const int n = 256;
  float *a, *b;
  int *d;
  cudaMalloc(&a, n * sizeof(float));
  cudaMalloc(&b, n * sizeof(float));
  cudaMalloc(&d, n * sizeof(int));
  fill<float><<<n / 64, 64>>>(a, 1.5f, n);
  fill<<<n / 64, 64>>>(b, 2.0f, n);              // deduced template argument
  add<<<n / 64, 64>>>(a, b, n);
  set_affine(2.0f, 1.0f);
  affine<<<n / 64, 64>>>(a, n);
  cscale<<<n / 64, 64>>>(a, 0.5f, n);
  float ha[n];
  cudaMemcpy(ha, a, sizeof(ha), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i)
    if (ha[i] != (2.0f * 3.5f + 1.0f) * 0.5f) { printf("a[%d]=%f\n", i, ha[i]); bad++; break; }
  fill<int><<<n / 64, 64>>>(d, 0, n);
  stride_set<int, 3><<<(n + 3 * 64 - 1) / (3 * 64), 64>>>(d, n);
  int hd[n];
  cudaMemcpy(hd, d, sizeof(hd), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (hd[i] != (i % 3 == 0 ? 3 : 0)) { printf("d[%d]=%d\n", i, hd[i]); bad++; break; }
  for (int i = 0; i < n; ++i) hd[i] = i;
  cudaMemcpy(d, hd, sizeof(hd), cudaMemcpyHostToDevice);
  block_rev<<<n / 32, 32, 32 * sizeof(int)>>>(d, n);
  cudaMemcpy(hd, d, sizeof(hd), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (hd[i] != (i / 32) * 32 + 31 - i % 32) { printf("rev[%d]=%d\n", i, hd[i]); bad++; break; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
