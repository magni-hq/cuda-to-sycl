// a .cu file that #includes the kernel .cu file (one translation unit)
#include <cstdio>
#include <cuda_runtime.h>
#include "kernels.cu"

int main() {
  const int n = 100;
  float h[n];
  for (int i = 0; i < n; ++i) h[i] = (float)i;
  float *d;
  cudaMalloc(&d, sizeof(h));
  cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice);
  const float s[2] = {2.0f, -1.0f};
  cudaMemcpyToSymbol(c_scale, s, sizeof(s));
  apply<<<(n + 31) / 32, 32>>>(d, n);
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i)
    if (h[i] != 2.0f * i - 1.0f) { printf("h[%d]=%f\n", i, h[i]); bad++; break; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
