// cudaMemset byte semantics, partial memsets, and managed memory touched
// from host and device.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void inc(int *m, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) m[i] += i;
}

int main() {
  const int n = 100;
  int *d, h[n];
  cudaMalloc(&d, n * sizeof(int));
  cudaMemset(d, 0xFF, n * sizeof(int));
  cudaMemset(d + 10, 0, 5 * sizeof(int));
  cudaMemset(d + 20, 1, sizeof(int));
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    int want = (i >= 10 && i < 15) ? 0 : (i == 20 ? 0x01010101 : -1);
    if (h[i] != want) { printf("memset[%d]=%08x\n", i, h[i]); bad++; }
  }
  int *m;
  cudaMallocManaged(&m, n * sizeof(int));
  for (int i = 0; i < n; ++i) m[i] = 3;
  inc<<<(n + 31) / 32, 32>>>(m, n);
  cudaDeviceSynchronize();
  for (int i = 0; i < n; ++i)
    if (m[i] != 3 + i) { printf("managed[%d]=%d\n", i, m[i]); bad++; }
  cudaFree(m);
  cudaFree(d);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
