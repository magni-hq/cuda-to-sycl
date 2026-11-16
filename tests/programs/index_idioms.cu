// Global-index idioms in every operand order, with casts and inside
// subscripts, plus grid-range forms.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void idioms(int *o, size_t *wide, int n) {
  int a = blockIdx.x * blockDim.x + threadIdx.x;
  int b = blockDim.x * blockIdx.x + threadIdx.x;
  int c = threadIdx.x + blockIdx.x * blockDim.x;
  int d = threadIdx.x + blockDim.x * blockIdx.x;
  int e = (blockIdx.x * blockDim.x) + threadIdx.x;
  size_t f = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  if (a < n) {
    o[a] = (a == b && b == c && c == d && d == e && (size_t)e == f) ? stride : -1;
    o[n + threadIdx.x + blockIdx.x * blockDim.x] = 2 * c - 1;
    wide[a] = f;
  }
}

int main() {
  const int n = 96;
  int *o;
  size_t *w;
  cudaMalloc(&o, 2 * n * sizeof(int));
  cudaMalloc(&w, n * sizeof(size_t));
  idioms<<<3, 32>>>(o, w, n);
  int h[2 * n];
  size_t hw[n];
  cudaMemcpy(h, o, sizeof(h), cudaMemcpyDeviceToHost);
  cudaMemcpy(hw, w, sizeof(hw), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    if (h[i] != 96) { printf("o[%d]=%d\n", i, h[i]); bad++; }
    if (h[n + i] != 2 * i - 1) { printf("o2[%d]=%d\n", i, h[n + i]); bad++; }
    if (hw[i] != (size_t)i) { printf("w[%d]=%zu\n", i, hw[i]); bad++; }
  }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
