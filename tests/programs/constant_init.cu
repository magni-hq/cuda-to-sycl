// __constant__ arrays/scalars with initializers, partial cudaMemcpyToSymbol
// with an offset, and cudaMemcpyFromSymbol.
#include <cuda_runtime.h>
#include <cstdio>

__constant__ float coef[4] = {1.0f, 2.0f, 3.0f, 4.0f};
__constant__ int scale = 3;
__constant__ int table[2][3] = {{1, 2, 3}, {4, 5, 6}};

__device__ float weight(int i) { return coef[i % 4] * scale; }

__global__ void apply(float *o) {
  int i = threadIdx.x;
  o[i] = weight(i) + table[i % 2][i % 3];
}

int main() {
  float *d;
  cudaMalloc(&d, 8 * sizeof(float));
  apply<<<1, 8>>>(d);
  float h[8];
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  const float c0[4] = {1, 2, 3, 4};
  const int t0[2][3] = {{1, 2, 3}, {4, 5, 6}};
  int bad = 0;
  for (int i = 0; i < 8; ++i)
    if (h[i] != c0[i % 4] * 3 + t0[i % 2][i % 3]) { printf("a[%d]=%f\n", i, h[i]); bad++; }
  // overwrite coef[2] only, and scale
  float nine = 9.0f;
  int two = 2;
  cudaMemcpyToSymbol(coef, &nine, sizeof(float), 2 * sizeof(float));
  cudaMemcpyToSymbol(scale, &two, sizeof(int));
  apply<<<1, 8>>>(d);
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  const float c1[4] = {1, 2, 9, 4};
  for (int i = 0; i < 8; ++i)
    if (h[i] != c1[i % 4] * 2 + t0[i % 2][i % 3]) { printf("b[%d]=%f\n", i, h[i]); bad++; }
  float back[4];
  cudaMemcpyFromSymbol(back, coef, sizeof(back));
  if (back[2] != 9.0f || back[3] != 4.0f) { printf("from symbol %f %f\n", back[2], back[3]); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
