// Sub-warp shuffles with width=16: each half-warp is an independent segment.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void seg(int *o) {
  int t = threadIdx.x;
  int v = 100 + t;
  o[0 * 32 + t] = __shfl_down_sync(0xffffffff, v, 3, 16);
  o[1 * 32 + t] = __shfl_up_sync(0xffffffff, v, 2, 16);
  o[2 * 32 + t] = __shfl_sync(0xffffffff, v, 20, 16);     // 20 % 16 = 4 within segment
  o[3 * 32 + t] = __shfl_xor_sync(0xffffffff, v, 1, 16);
  o[4 * 32 + t] = __shfl_xor_sync(0xffffffff, v, 16, 16);  // later segment -> own value
  // segmented reduction: each half-warp sums its 16 values
  int s = t;
  for (int off = 8; off > 0; off /= 2) s += __shfl_down_sync(0xffffffff, s, off, 16);
  o[5 * 32 + t] = s;
}

int main() {
  int *d;
  cudaMalloc((void **)&d, 6 * 32 * sizeof(int));
  seg<<<1, 32>>>(d);
  int h[6 * 32];
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int t = 0; t < 32; ++t) {
    int base = t & ~15, s = t & 15, v = 100 + t;
    int e[5];
    e[0] = s + 3 < 16 ? v + 3 : v;
    e[1] = s >= 2 ? v - 2 : v;
    e[2] = 100 + base + 4;
    e[3] = 100 + (t ^ 1);
    e[4] = (t ^ 16) < base + 16 ? 100 + (t ^ 16) : v;
    for (int k = 0; k < 5; ++k)
      if (h[k * 32 + t] != e[k]) { printf("op%d lane %d: %d want %d\n", k, t, h[k * 32 + t], e[k]); bad++; }
    if (s == 0) {
      int want = 0;
      for (int j = 0; j < 16; ++j) want += base + j;
      if (h[5 * 32 + t] != want) { printf("segsum lane %d: %d want %d\n", t, h[5 * 32 + t], want); bad++; }
    }
  }
  cudaFree(d);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
