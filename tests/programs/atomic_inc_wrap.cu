// atomicInc / atomicDec wrap-around semantics (in global and shared memory).
#include <cuda_runtime.h>
#include <cstdio>

__global__ void incdec(unsigned *g, unsigned *seen) {
  __shared__ unsigned s_inc, s_dec;
  if (threadIdx.x == 0) { s_inc = 0; s_dec = 0; }
  __syncthreads();
  unsigned old = atomicInc(&g[0], 7u);   // counts 0..7, then wraps to 0
  atomicAdd(&seen[old], 1u);
  atomicDec(&g[1], 7u);                  // 0 -> 7 -> 6 ... wraps
  atomicInc(&s_inc, 4u);
  atomicDec(&s_dec, 4u);
  __syncthreads();
  if (threadIdx.x == 0) { atomicAdd(&g[2], s_inc); atomicAdd(&g[3], s_dec); }
}

int main() {
  unsigned *g, *seen;
  cudaMalloc(&g, 4 * sizeof(unsigned));
  cudaMalloc(&seen, 8 * sizeof(unsigned));
  cudaMemset(g, 0, 4 * sizeof(unsigned));
  cudaMemset(seen, 0, 8 * sizeof(unsigned));
  const int blocks = 3, threads = 100, n = blocks * threads;
  incdec<<<blocks, threads>>>(g, seen);
  unsigned hg[4], hs[8];
  cudaMemcpy(hg, g, sizeof(hg), cudaMemcpyDeviceToHost);
  cudaMemcpy(hs, seen, sizeof(hs), cudaMemcpyDeviceToHost);
  int bad = 0;
  if (hg[0] != n % 8) { printf("inc=%u want %u\n", hg[0], n % 8); bad++; }
  if (hg[1] != (8 - n % 8) % 8) { printf("dec=%u want %u\n", hg[1], (8 - n % 8) % 8); bad++; }
  unsigned per_inc = threads % 5, per_dec = (5 - threads % 5) % 5;
  if (hg[2] != blocks * per_inc) { printf("shared inc sum=%u\n", hg[2]); bad++; }
  if (hg[3] != blocks * per_dec) { printf("shared dec sum=%u\n", hg[3]); bad++; }
  unsigned total = 0;
  for (int i = 0; i < 8; ++i) {
    total += hs[i];
    unsigned want = n / 8 + (i < n % 8 ? 1 : 0);
    if (hs[i] != want) { printf("seen[%d]=%u want %u\n", i, hs[i], want); bad++; }
  }
  if (total != (unsigned)n) { printf("total=%u\n", total); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
