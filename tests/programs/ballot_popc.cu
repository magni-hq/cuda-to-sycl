// __ballot_sync + __popc, __any_sync / __all_sync, per warp of a 96-thread block.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void votes(unsigned *mask, int *cnt, int *any, int *all) {
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x / warpSize;
  unsigned m = __ballot_sync(0xffffffff, lane % 3 == 0);
  int a = __any_sync(0xffffffff, threadIdx.x == 40);
  int b = __all_sync(0xffffffff, threadIdx.x < 64);
  if (lane == 0) {
    mask[warp] = m;
    cnt[warp] = __popc(m);
    any[warp] = a;
    all[warp] = b;
  }
}

int main() {
  unsigned *mask;
  int *cnt, *any, *all;
  cudaMalloc(&mask, 3 * sizeof(unsigned));
  cudaMalloc(&cnt, 3 * sizeof(int));
  cudaMalloc(&any, 3 * sizeof(int));
  cudaMalloc(&all, 3 * sizeof(int));
  votes<<<1, 96>>>(mask, cnt, any, all);
  unsigned hm[3];
  int hc[3], ha[3], hl[3];
  cudaMemcpy(hm, mask, sizeof(hm), cudaMemcpyDeviceToHost);
  cudaMemcpy(hc, cnt, sizeof(hc), cudaMemcpyDeviceToHost);
  cudaMemcpy(ha, any, sizeof(ha), cudaMemcpyDeviceToHost);
  cudaMemcpy(hl, all, sizeof(hl), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int w = 0; w < 3; ++w) {
    if (hm[w] != 0x49249249u) { printf("mask[%d]=%08x\n", w, hm[w]); bad++; }
    if (hc[w] != 11) { printf("popc[%d]=%d\n", w, hc[w]); bad++; }
    if ((ha[w] != 0) != (w == 1)) { printf("any[%d]=%d\n", w, ha[w]); bad++; }
    if ((hl[w] != 0) != (w < 2)) { printf("all[%d]=%d\n", w, hl[w]); bad++; }
  }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
