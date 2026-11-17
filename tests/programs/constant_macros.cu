// __constant__ block parameters used only inside macros (ID, IJ, PB), a
// helper reached only through those macros, a kernel declared behind a
// qualifier macro, and log10f in device code.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

__constant__ int c[2];      // row stride, column offset
__constant__ float d[2];    // scale, bias

#define ID(i, j) ((i) * c[0] + (j))
#define IJ(i) ID(i, c[1])
#define PB d[1]
#define KERNEL(n) __global__ __launch_bounds__(n)

__device__ float scaled(const float *m, int i) { return m[IJ(i)] * d[0] + PB; }

KERNEL(64) void k(const float *m, float *o, int rows) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows) o[i] = scaled(m, i) + log10f(100.0f);
}

int main() {
  const int rows = 50, stride = 4, col = 3;
  float hm[rows * stride], ho[rows];
  for (int i = 0; i < rows * stride; ++i) hm[i] = 0.5f * i;
  int hc[2] = {stride, col};
  float hd[2] = {2.0f, 1.0f};
  cudaMemcpyToSymbol(c, hc, sizeof(hc));
  cudaMemcpyToSymbol(d, hd, sizeof(hd));
  float *m, *o;
  cudaMalloc(&m, sizeof(hm));
  cudaMalloc(&o, sizeof(ho));
  cudaMemcpy(m, hm, sizeof(hm), cudaMemcpyHostToDevice);
  k<<<(rows + 63) / 64, 64>>>(m, o, rows);
  cudaMemcpy(ho, o, sizeof(ho), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < rows; ++i) {
    float want = hm[i * stride + col] * 2.0f + 1.0f + 2.0f;
    if (std::fabs(ho[i] - want) > 1e-4f * std::fabs(want)) {
      if (bad < 4) printf("row %d: %f != %f\n", i, ho[i], want);
      ++bad;
    }
  }
  cudaFree(m);
  cudaFree(o);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
