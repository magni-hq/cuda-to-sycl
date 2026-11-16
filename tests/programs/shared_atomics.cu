// Shared-memory histogram (atomics on __shared__ arrays and a 2-D shared
// array), merged into global memory with global atomics.
#include <cuda_runtime.h>
#include <cstdio>

#define BINS 16

__global__ void hist(const unsigned char *data, int n, unsigned *out, int *grid2) {
  __shared__ unsigned local[BINS];
  __shared__ int cells[4][4];
  int t = threadIdx.x;
  if (t < BINS) local[t] = 0;
  if (t < 16) cells[t / 4][t % 4] = 0;
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + t; i < n; i += blockDim.x * gridDim.x) {
    atomicAdd(&local[data[i] % BINS], 1u);
    atomicAdd(&cells[data[i] % 4][(data[i] / 4) % 4], 1);
  }
  __syncthreads();
  if (t < BINS) atomicAdd(&out[t], local[t]);
  if (t < 16) atomicAdd(&grid2[t], cells[t / 4][t % 4]);
}

int main() {
  const int n = 5000;
  unsigned char h[n];
  for (int i = 0; i < n; ++i) h[i] = (unsigned char)((i * 7 + 3) & 0xff);
  unsigned char *d;
  unsigned *out;
  int *g2;
  cudaMalloc(&d, n);
  cudaMalloc(&out, BINS * sizeof(unsigned));
  cudaMalloc(&g2, 16 * sizeof(int));
  cudaMemcpy(d, h, n, cudaMemcpyHostToDevice);
  cudaMemset(out, 0, BINS * sizeof(unsigned));
  cudaMemset(g2, 0, 16 * sizeof(int));
  hist<<<5, 64>>>(d, n, out, g2);
  unsigned ho[BINS];
  int hg[16];
  cudaMemcpy(ho, out, sizeof(ho), cudaMemcpyDeviceToHost);
  cudaMemcpy(hg, g2, sizeof(hg), cudaMemcpyDeviceToHost);
  unsigned want[BINS] = {0};
  int wg[16] = {0};
  for (int i = 0; i < n; ++i) { want[h[i] % BINS]++; wg[(h[i] % 4) * 4 + (h[i] / 4) % 4]++; }
  int bad = 0;
  for (int b = 0; b < BINS; ++b)
    if (ho[b] != want[b]) { printf("bin %d: %u want %u\n", b, ho[b], want[b]); bad++; }
  for (int c = 0; c < 16; ++c)
    if (hg[c] != wg[c]) { printf("cell %d: %d want %d\n", c, hg[c], wg[c]); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
